#!/usr/bin/env python3
"""Minimal carry-target re-PASS: RV24 vs RV30d score tenor on the freeze holdout.

Regime gate design (documented): still keys off DVOL−RV24. This script only
swaps the *score* premium to DVOL−RV≈30d for the carry arm.

CH price_indexes only cover ~5d before the freeze, so the carry panel is built
from public Deribit 1m bars (paged). Books/trades still come from CH.

LIVE untouched. Writes:
  out/dvol_rv24_parity/CARRY_HORIZON_REPASS.md
  out/dvol_rv24_parity/carry_horizon_repass.json
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path("/home/dev/dev/lab/quant/python/strategies/deribit_mm").resolve()
QUANT = Path("/home/dev/dev/lab/quant/python/strategies")
sys.path.insert(0, str(QUANT))
sys.path.insert(0, str(REPO / "research"))

from deribit_mm.strategy.carry_target import (  # noqa: E402
    build_carry_signal_series,
)
from deribit_mm.strategy.carry_target_feed import (  # noqa: E402
    TimedValue,
    fetch_public_dvol_history,
    fetch_public_price_history_paged,
    rv24_series,
    rv30d_series,
)

import run_carry_target_mm_sim as sim  # noqa: E402
import run_layer_step_binance_mid as _LS  # noqa: E402

OUT_DIR = REPO / "research" / "out" / "dvol_rv24_parity"
JSON_OUT = OUT_DIR / "carry_horizon_repass.json"
MD_OUT = REPO / "research" / "CARRY_HORIZON_REPASS.md"
PRIOR_CARRY_ADJ = -0.9344
PRIOR_PHI_ADJ = -1.4867
PASS_SLACK = 0.05


def _align_asof(query_ts_s: np.ndarray, series: list[TimedValue], *, max_lag_s: float) -> np.ndarray:
    if not series:
        return np.full(query_ts_s.shape, np.nan)
    s_ts = np.asarray([tv.ts_s for tv in series], dtype=float)
    s_val = np.asarray([tv.value for tv in series], dtype=float)
    idx = np.searchsorted(s_ts, query_ts_s, side="right") - 1
    out = np.full(query_ts_s.shape, np.nan)
    ok = idx >= 0
    out[ok] = s_val[idx[ok]]
    lag = np.full(query_ts_s.shape, np.inf)
    lag[ok] = query_ts_s[ok] - s_ts[idx[ok]]
    out[lag > max_lag_s] = np.nan
    return out


def load_public_carry_panel(
    t0_ms: int,
    t1_ms: int,
    *,
    tenor: str,
) -> tuple[list, dict]:
    """Build carry signals from public DVOL + PERP RV for [t0, t1]."""
    t1_s = t1_ms / 1000.0
    t0_s = t0_ms / 1000.0
    pad_h = max(sim.Z_LOOKBACK_MIN / 60.0, 30.0 * 24.0 if tenor == "rv30d" else 26.0) + 2.0
    # Causal at freeze end: fetch as-of t1, not wall clock.
    hours = pad_h + (t1_s - t0_s) / 3600.0 + 2.0
    t_fetch = time.time()
    prices = fetch_public_price_history_paged(now_s=t1_s, hours=hours, timeout_s=60.0)
    dvols = fetch_public_dvol_history(now_s=t1_s, hours=hours, timeout_s=60.0)
    fetch_s = time.time() - t_fetch
    rvs24 = rv24_series(prices)
    rvs_score = rv30d_series(prices) if tenor == "rv30d" else rvs24
    if not prices or not dvols or not rvs24 or not rvs_score:
        return [], {
            "status": "empty",
            "tenor": tenor,
            "n_prices": len(prices),
            "n_dvol": len(dvols),
            "n_rv24": len(rvs24),
            "n_rv_score": len(rvs_score),
            "fetch_s": fetch_s,
        }

    dvol_use = [dv for dv in dvols if (t0_s - pad_h * 3600.0) <= dv.ts_s <= t1_s + 60]
    q_ts = np.asarray([dv.ts_s for dv in dvol_use], dtype=float)
    dvol_v = np.asarray([dv.value for dv in dvol_use], dtype=float)
    rv_score_v = _align_asof(q_ts, rvs_score, max_lag_s=3 * 60)
    ok = np.isfinite(rv_score_v) & np.isfinite(dvol_v)
    ts_ms = (q_ts[ok] * 1000.0).astype(np.int64).tolist()
    dvol_list = dvol_v[ok].astype(float).tolist()
    rv_list = rv_score_v[ok].astype(float).tolist()
    signals = build_carry_signal_series(
        ts_ms=ts_ms,
        dvol_pct=dvol_list,
        rv_pct=rv_list,
        z_lookback=sim.Z_LOOKBACK_MIN,
        persist_lookback=sim.PERSIST_LOOKBACK_MIN,
        z_cap=sim.CARRY_Z_CAP,
        tenor=tenor,
    )
    in_win = [s for s in signals if t0_ms <= s.ts_ms <= t1_ms]
    prem = [s.premium_pp for s in in_win]
    rv24_v = _align_asof(q_ts[ok], rvs24, max_lag_s=3 * 60)
    gate_last = None
    if len(dvol_list) and np.isfinite(rv24_v[-1]):
        gate_last = float(dvol_list[-1] - float(rv24_v[-1]))
    meta = {
        "status": "ok",
        "tenor": tenor,
        "fetch_s": fetch_s,
        "n_prices": len(prices),
        "n_dvol": len(dvols),
        "n_signals": len(signals),
        "n_in_window": len(in_win),
        "premium_mean_pp": float(np.mean(prem)) if prem else None,
        "premium_last_pp": in_win[-1].premium_pp if in_win else None,
        "dvol_last": in_win[-1].dvol_pct if in_win else None,
        "rv_last": in_win[-1].rv_pct if in_win else None,
        "gate_premium_last_pp": gate_last,
        "score_mean": float(np.mean([s.score for s in in_win])) if in_win else None,
    }
    return signals, meta


def _verdict_vs_prior(carry_adj: float, phi_adj: float) -> tuple[str, str]:
    vs_phi = carry_adj >= phi_adj - PASS_SLACK
    vs_prior = carry_adj >= PRIOR_CARRY_ADJ - PASS_SLACK
    if vs_phi and vs_prior:
        return "PASS", (
            f"adj={carry_adj:.4f} >= phi-slack ({phi_adj - PASS_SLACK:.4f}) "
            f"and >= prior-slack ({PRIOR_CARRY_ADJ - PASS_SLACK:.4f})"
        )
    if vs_phi:
        return "CONDITIONAL", (
            f"beats phi bar but trails prior carry "
            f"(adj={carry_adj:.4f} vs prior {PRIOR_CARRY_ADJ:.4f})"
        )
    return "FAIL", f"adj={carry_adj:.4f} < phi-slack ({phi_adj - PASS_SLACK:.4f})"


def main() -> int:
    print("=== Carry horizon re-PASS (LIVE untouched) ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    books, trades, dmeta = _LS.load_deribit(sim.WINDOW_HOURS)
    _, _, books_h, trades_h = _LS._split_holdout(books, trades, sim.HOLDOUT_FRAC)
    t0 = int(books_h["ts_ms"].iloc[0])
    t1 = int(books_h["ts_ms"].iloc[-1])
    print(
        f"holdout books={len(books_h)} trades={len(trades_h)} "
        f"t0={datetime.fromtimestamp(t0/1000, timezone.utc).isoformat()} "
        f"t1={datetime.fromtimestamp(t1/1000, timezone.utc).isoformat()}"
    )

    sig24, meta24 = load_public_carry_panel(t0, t1, tenor="rv24")
    sig30, meta30 = load_public_carry_panel(t0, t1, tenor="rv30d")
    print("panel rv24:", json.dumps(meta24, sort_keys=True))
    print("panel rv30d:", json.dumps(meta30, sort_keys=True))
    if meta24.get("status") != "ok" or meta30.get("status") != "ok":
        payload = {
            "status": "fail",
            "reason": "carry panel incomplete",
            "rv24": meta24,
            "rv30d": meta30,
        }
        JSON_OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return 1

    arms = [a for a in sim.ARMS if a.name in ("xs_cont_phi", "carry_target_mm")]
    results_by_tenor: dict[str, list] = {}
    for tenor, signals in (("rv24", sig24), ("rv30d", sig30)):
        print(f"=== run arms tenor={tenor} ===")
        rows = []
        for arm in arms:
            print(f"-- {arm.name}")
            met = sim.run_arm(arm, books_h, trades_h, signals)
            rows.append(met)
        by = {r["arm"]: r for r in rows}
        phi_adj = float(by["xs_cont_phi"]["markout_adj_pnl_usd"])
        carry_adj = float(by["carry_target_mm"]["markout_adj_pnl_usd"])
        v, note = _verdict_vs_prior(carry_adj, phi_adj)
        by["carry_target_mm"]["verdict"] = v
        by["carry_target_mm"]["verdict_note"] = note
        by["xs_cont_phi"]["verdict"] = "REFERENCE"
        by["xs_cont_phi"]["verdict_note"] = "phi baseline"
        results_by_tenor[tenor] = rows
        print(f"tenor={tenor} carry_adj={carry_adj:.4f} phi_adj={phi_adj:.4f} -> {v}: {note}")

    carry30 = next(r for r in results_by_tenor["rv30d"] if r["arm"] == "carry_target_mm")
    carry24 = next(r for r in results_by_tenor["rv24"] if r["arm"] == "carry_target_mm")
    phi30 = next(r for r in results_by_tenor["rv30d"] if r["arm"] == "xs_cont_phi")

    adj30 = float(carry30["markout_adj_pnl_usd"])
    adj24 = float(carry24["markout_adj_pnl_usd"])
    not_worse = adj30 >= adj24 - PASS_SLACK
    paper_ok = (
        carry30["verdict"] in ("PASS", "CONDITIONAL")
        and not_worse
        and adj30 >= PRIOR_PHI_ADJ - PASS_SLACK
    )

    design = {
        "regime_gate": "always DVOL-RV24 (fail-closed when inverted / below MIN)",
        "score_tenor": "DERIBIT_MM_CARRY_HORIZON=rv24|rv30d; rv30d -> DVOL-RV~30d",
        "sign": "CARRY_SIGN=+1 -> rich slow premium -> mild long (unchanged)",
        "why_gate_stays_rv24": (
            "RV24 is the MM-speed spike detector; gating on slow premium would "
            "re-enable tilt during genuine 1d RV spikes while DVOL lags."
        ),
    }

    payload = {
        "run_ts": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "status": "ok",
        "design": design,
        "holdout": {
            "window_hours": sim.WINDOW_HOURS,
            "holdout_frac": sim.HOLDOUT_FRAC,
            "t0_ms": t0,
            "t1_ms": t1,
            "books": len(books_h),
            "trades": len(trades_h),
            "data_note": dmeta,
        },
        "prior_bars": {
            "carry_markout_adj": PRIOR_CARRY_ADJ,
            "phi_markout_adj": PRIOR_PHI_ADJ,
            "slack": PASS_SLACK,
        },
        "panels": {"rv24": meta24, "rv30d": meta30},
        "results": {
            tenor: [{k: v for k, v in r.items() if k != "equity_curve"} for r in rows]
            for tenor, rows in results_by_tenor.items()
        },
        "verdict": {
            "rv24_carry": carry24.get("verdict"),
            "rv30d_carry": carry30.get("verdict"),
            "rv30d_note": carry30.get("verdict_note"),
            "rv30d_adj": adj30,
            "rv24_adj": adj24,
            "phi_adj_rv30d_run": float(phi30["markout_adj_pnl_usd"]),
            "not_worse_than_rv24": not_worse,
            "enable_paper_horizon": paper_ok,
        },
    }
    JSON_OUT.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")

    lines = [
        "# Carry horizon re-PASS (RV24 gate + RV30d score)",
        "",
        f"**Run:** {payload['run_ts']}",
        "**LIVE untouched.** Paper-only env candidate: `DERIBIT_MM_CARRY_HORIZON=rv30d`.",
        "",
        "## Design choice",
        "",
        "- **Regime gate:** always `premium_gate = DVOL − RV24`. Fail-closed when `< 0` (or below `MIN_PREMIUM_PP`).",
        "- **Score / tilt map:** when `DERIBIT_MM_CARRY_HORIZON=rv30d`, `premium_slow = DVOL − RV≈30d` drives z → score → Δ*.",
        "- **Why not gate on RV30d:** RV24 is the MM-speed spike detector; gating on the slow tenor would re-enable tilt during genuine 1d RV spikes while DVOL lags.",
        "- **Sign:** unchanged (`CARRY_SIGN=+1` → rich IV vs score-RV → mild long).",
        "",
        "## Holdout",
        "",
        f"- Same primary freeze as `CARRY_TARGET_MM.md` ({sim.WINDOW_HOURS}h, holdout frac={sim.HOLDOUT_FRAC}).",
        "- Books/trades from CH; carry panel from **public** Deribit 1m (CH indexes only ~5d deep — insufficient for RV30d).",
        f"- Panel last premiums: rv24={meta24.get('premium_last_pp')} · rv30d={meta30.get('premium_last_pp')} · gate(RV24)={meta30.get('gate_premium_last_pp')}",
        "",
        "## Results",
        "",
        "| tenor | arm | markout-adj | equity | fills | max\\|err\\| | verdict |",
        "|-------|-----|------------:|-------:|------:|----------:|---------|",
    ]
    for tenor, rows in results_by_tenor.items():
        for r in rows:
            lines.append(
                f"| {tenor} | `{r['arm']}` | {float(r['markout_adj_pnl_usd']):.4f} | "
                f"{float(r['final_equity_usd']):.4f} | "
                f"{r['n_fills']} | {float(r['max_abs_err_vs_target']):.6g} | "
                f"**{r.get('verdict','')}** |"
            )
    lines += [
        "",
        f"Prior PASS bars: carry adj={PRIOR_CARRY_ADJ}, phi adj={PRIOR_PHI_ADJ}, slack={PASS_SLACK}.",
        "",
        f"## Verdict: **{'ENABLE paper HORIZON' if paper_ok else 'DO NOT enable paper HORIZON'}**",
        "",
        f"- rv30d carry adj={adj30:.4f} ({carry30.get('verdict')}: {carry30.get('verdict_note')})",
        f"- vs rv24 arm adj={adj24:.4f} · not_worse={not_worse}",
        f"- JSON: `research/out/dvol_rv24_parity/carry_horizon_repass.json`",
        "",
    ]
    MD_OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {JSON_OUT}")
    print(f"wrote {MD_OUT}")
    print("enable_paper_horizon=", paper_ok)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
