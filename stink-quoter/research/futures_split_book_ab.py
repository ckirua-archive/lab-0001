#!/usr/bin/env python3
"""Split-book A/B: two strategies on disjoint PF_ instruments (same capital).

Offline only — does not touch live systemd / env.
Reuses ``run_futures_backtest`` + research_loop ledger helpers.

Capital choice (documented):
  Each sleeve: equity=$50, max_notional=$20 (=0.4× equity), max_positions=1.
  Combined open positions ≤2; combined notional ≤$40 (matches live single-slot
  risk budget). Account-level equity/DD = sum of sleeve MTM curves.

Strategy A (current): trail +8/−4, timeout 15m, fill_profile=calibrated
Strategy B (candidate): trail +8/−4, timeout 30m, fill_profile=calibrated
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

try:
    from dotenv import load_dotenv

    load_dotenv(Path.home() / ".env")
except Exception:
    pass

for _k, _v in (
    ("S3_URL", "http://localhost"),
    ("S3_REGION", "us-east-1"),
    ("S3_ACCESS_KEY", "local"),
    ("S3_SECRET_KEY", "local"),
):
    os.environ.setdefault(_k, _v)

from stink_quoter.futures.experiments import _load_states, slice_fut_pair
from stink_quoter.futures.fees import default_cost_model
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy
from stink_quoter.futures.sim import run_futures_backtest

import futures_research_loop as harness

RESEARCH = Path(__file__).resolve().parent
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "futures_split_book_ab.json"
OUT_MD = RESEARCH / "FUTURES_SPLIT_BOOK_AB.md"

TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END

FILL_PROFILE = "calibrated"
ACCOUNT_EQUITY = 100.0
SLEEVE_EQUITY = 50.0  # fair half of account
SLEEVE_MAX_NOTIONAL = min(40.0, SLEEVE_EQUITY * 0.4)  # $20

# Prior solo live_like train nets (FUTURES_PER_SYMBOL_TUNING.md) — for snake draft.
SOLO_TRAIN_NET_LIVE_LIKE: dict[str, float] = {
    "PF_XBTUSD": 0.08,
    "PF_ETHUSD": 0.44,
    "PF_SOLUSD": -9.98,
    "PF_XRPUSD": -3.07,
    "PF_ADAUSD": -1.87,
    "PF_LINKUSD": -1.20,
    "PF_ZECUSD": -0.01,
    "PF_TAOUSD": -4.55,
    "PF_SUIUSD": 0.36,
    "PF_HYPEUSD": -5.16,
}

MAJORS = (
    "PF_XBTUSD",
    "PF_ETHUSD",
    "PF_SOLUSD",
    "PF_XRPUSD",
    "PF_LINKUSD",
)
ALTS = (
    "PF_ADAUSD",
    "PF_ZECUSD",
    "PF_TAOUSD",
    "PF_SUIUSD",
    "PF_HYPEUSD",
)


def _snake_partition(solo_nets: dict[str, float]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Snake-draft by prior solo train net (desc): A B B A A B B A A B."""
    ordered = sorted(solo_nets.keys(), key=lambda s: solo_nets[s], reverse=True)
    # indices 0,3,4,7,8 → A; 1,2,5,6,9 → B
    a_idx = {0, 3, 4, 7, 8}
    book_a = tuple(s for i, s in enumerate(ordered) if i in a_idx)
    book_b = tuple(s for i, s in enumerate(ordered) if i not in a_idx)
    return book_a, book_b


SNAKE_A, SNAKE_B = _snake_partition(SOLO_TRAIN_NET_LIVE_LIKE)


def _metrics(res) -> dict[str, Any]:
    return harness._metrics(res)


def _filter_states(states, pairs: tuple[str, ...]):
    want = set(pairs)
    return [st for st in states if st.pair in want]


def _account_params(*, equity: float, max_pos: int, exit_horizon_m: int):
    eq = float(equity)
    return harness.live_baseline_params(
        equity_usd=eq,
        max_notional=min(40.0, eq * 0.4),
        max_open_risk=eq,
        max_positions=int(max_pos),
        exit_horizon_m=int(exit_horizon_m),
        exit_trail_activate_bps=8.0,
        exit_trail_bps=4.0,
    )


def _sleeve_params(*, exit_horizon_m: int):
    return _account_params(
        equity=SLEEVE_EQUITY,
        max_pos=1,
        exit_horizon_m=exit_horizon_m,
    )


def _run_single(states, params, *, max_pos: int):
    pp = params.with_updates(max_positions=int(max_pos))
    return run_futures_backtest(
        states,
        pp,
        mode="both",
        costs=default_cost_model(),
        leverage=1.0,
        max_positions_global=int(max_pos),
        fill_profile=FILL_PROFILE,
    )


def _combine_equity(
    ts_a: np.ndarray,
    eq_a: np.ndarray,
    ts_b: np.ndarray,
    eq_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Forward-fill sleeve MTM curves and sum → account equity + maxDD."""
    map_a = {int(t): float(e) for t, e in zip(ts_a.tolist(), eq_a.tolist())}
    map_b = {int(t): float(e) for t, e in zip(ts_b.tolist(), eq_b.tolist())}
    all_ts = np.asarray(sorted(set(map_a) | set(map_b)), dtype=np.int64)
    if all_ts.size == 0:
        return all_ts, np.zeros(0, dtype=np.float64), 0.0
    last_a = 0.0
    last_b = 0.0
    combined = np.zeros(all_ts.size, dtype=np.float64)
    for i, t in enumerate(all_ts.tolist()):
        ti = int(t)
        if ti in map_a:
            last_a = map_a[ti]
        if ti in map_b:
            last_b = map_b[ti]
        combined[i] = last_a + last_b
    peak = np.maximum.accumulate(combined)
    max_dd = float((combined - peak).min())
    return all_ts, combined, max_dd


def _combine_results(res_a, res_b) -> dict[str, Any]:
    pos = list(res_a.positions) + list(res_b.positions)
    pnl_usd = np.asarray([c.pnl_usd for c in pos], dtype=np.float64)
    pnl_bps = np.asarray([c.pnl_bps for c in pos], dtype=np.float64)
    fills = int(pnl_usd.shape[0])
    wins = int(np.sum(pnl_usd > 0)) if fills else 0
    win_rate = wins / fills if fills else 0.0
    avg_bps = float(np.mean(pnl_bps)) if fills else 0.0
    std_bps = float(np.std(pnl_bps, ddof=1)) if fills > 1 else 0.0
    sharpe = (avg_bps / std_bps * np.sqrt(fills)) if std_bps > 1e-12 else 0.0
    _, _, max_dd = _combine_equity(
        res_a.equity_ts, res_a.equity_usd, res_b.equity_ts, res_b.equity_usd
    )
    fees = float(res_a.fees_usd + res_b.fees_usd)
    funding = float(res_a.funding_usd + res_b.funding_usd)
    net = float(pnl_usd.sum()) if fills else 0.0
    per_pair: dict[str, Any] = {}
    per_pair.update(res_a.per_pair or {})
    per_pair.update(res_b.per_pair or {})
    return {
        "fills": fills,
        "win_rate": win_rate,
        "net_pnl_usd": net,
        "avg_pnl_bps": avg_bps,
        "sharpe_like": float(sharpe),
        "max_dd_usd": max_dd,
        "fees_usd": fees,
        "funding_usd": funding,
        "long_fills": int(res_a.long_fills + res_b.long_fills),
        "short_fills": int(res_a.short_fills + res_b.short_fills),
        "avg_hold_m": float(
            np.mean([(c.exit_ts - c.fill_ts) / 60.0 for c in pos]) if pos else 0.0
        ),
        "per_pair": per_pair,
        "sleeve_a": _metrics(res_a),
        "sleeve_b": _metrics(res_b),
        "status": "ok",
    }


def _run_dual(
    states,
    *,
    book_a: tuple[str, ...],
    book_b: tuple[str, ...],
    horizon_a: int,
    horizon_b: int,
) -> dict[str, Any]:
    st_a = _filter_states(states, book_a)
    st_b = _filter_states(states, book_b)
    if not st_a or not st_b:
        raise RuntimeError(f"empty sleeve states a={len(st_a)} b={len(st_b)}")
    pa = _sleeve_params(exit_horizon_m=horizon_a)
    pb = _sleeve_params(exit_horizon_m=horizon_b)
    res_a = _run_single(st_a, pa, max_pos=1)
    res_b = _run_single(st_b, pb, max_pos=1)
    out = _combine_results(res_a, res_b)
    out["book_a"] = list(book_a)
    out["book_b"] = list(book_b)
    out["horizon_a_m"] = int(horizon_a)
    out["horizon_b_m"] = int(horizon_b)
    out["sleeve_equity_usd"] = SLEEVE_EQUITY
    out["sleeve_max_notional"] = SLEEVE_MAX_NOTIONAL
    return out


def _fmt(m: dict[str, Any] | None) -> str:
    if not m or m.get("status") == "pending":
        return "pending"
    return (
        f"{m['net_pnl_usd']:.2f} / {m['max_dd_usd']:.2f} / "
        f"{m['sharpe_like']:.2f} / {int(m['fills'])}"
    )


def _score_single(
    train_st,
    hold_st,
    *,
    label: str,
    exit_horizon_m: int,
    max_pos: int,
) -> dict[str, Any]:
    params = _account_params(
        equity=ACCOUNT_EQUITY, max_pos=max_pos, exit_horizon_m=exit_horizon_m
    )
    row: dict[str, Any] = {
        "label": label,
        "kind": "single",
        "exit_horizon_m": int(exit_horizon_m),
        "max_positions": int(max_pos),
        "equity_usd": ACCOUNT_EQUITY,
        "max_notional": float(params.max_notional),
    }
    for split_name, split_states in (("train", train_st), ("holdout", hold_st)):
        res = _run_single(split_states, params, max_pos=max_pos)
        m = _metrics(res)
        m["status"] = "ok"
        m["per_pair"] = dict(res.per_pair or {})
        row[split_name] = m
        print(
            f"  {label} {split_name}: fills={m['fills']} net=${m['net_pnl_usd']:.2f} "
            f"maxDD={m['max_dd_usd']:.2f} sharpe={m['sharpe_like']:.2f}",
            flush=True,
        )
    return row


def _score_dual(
    train_st,
    hold_st,
    *,
    label: str,
    partition: str,
    book_a: tuple[str, ...],
    book_b: tuple[str, ...],
    horizon_a: int,
    horizon_b: int,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "label": label,
        "kind": "dual",
        "partition": partition,
        "book_a": list(book_a),
        "book_b": list(book_b),
        "horizon_a_m": int(horizon_a),
        "horizon_b_m": int(horizon_b),
        "sleeve_equity_usd": SLEEVE_EQUITY,
        "sleeve_max_notional": SLEEVE_MAX_NOTIONAL,
        "max_positions_per_sleeve": 1,
        "max_positions_combined": 2,
    }
    for split_name, split_states in (("train", train_st), ("holdout", hold_st)):
        m = _run_dual(
            split_states,
            book_a=book_a,
            book_b=book_b,
            horizon_a=horizon_a,
            horizon_b=horizon_b,
        )
        row[split_name] = m
        sa, sb = m["sleeve_a"], m["sleeve_b"]
        print(
            f"  {label} {split_name}: combined fills={m['fills']} "
            f"net=${m['net_pnl_usd']:.2f} maxDD={m['max_dd_usd']:.2f} "
            f"sharpe={m['sharpe_like']:.2f} | "
            f"A(net=${sa['net_pnl_usd']:.2f},fills={sa['fills']}) "
            f"B(net=${sb['net_pnl_usd']:.2f},fills={sb['fills']})",
            flush=True,
        )
    return row


def write_md(payload: dict[str, Any]) -> None:
    singles = payload["singles"]
    duals = payload["duals"]
    verdict = payload["verdict"]
    lines = [
        "# Futures split-book A/B (disjoint instruments)",
        "",
        "**Scope:** offline sim of two sleeves on disjoint PF_ books under shared "
        "account capital constraints. Live deploy untouched (no systemd).",
        "",
        f"**Train / holdout:** {TRAIN_START} → {TRAIN_END} / {TRAIN_END} → {HOLDOUT_END}",
        f"**Fill profile:** `{FILL_PROFILE}` (maker_touch_p prior 0.7)",
        "**Exit:** trail +8/−4 bps else timeout; mode=both; shared LVN depth [0.01, 0.03]",
        f"**Generated:** unix {payload['generated_unix']} ({payload['elapsed_s']:.1f}s)",
        "",
        "## Capital choice",
        "",
        f"- **Account equity:** ${ACCOUNT_EQUITY:g}",
        f"- **Per sleeve:** equity ${SLEEVE_EQUITY:g} / max_notional "
        f"${SLEEVE_MAX_NOTIONAL:g} / max_positions=1",
        "- **Combined:** open positions ≤2; concurrent notional ≤$40 "
        "(matches live single-slot risk budget, not 2×$40)",
        "- Account-level maxDD = max drawdown of **summed** sleeve MTM equity curves",
        "- Rejected alternative: shared $100 with each sleeve max_notional=$40 "
        "(would allow ~$80 concurrent exposure)",
        "",
        "## Book partitions",
        "",
        "### 1. Majors vs alts (liquidity)",
        "",
        f"- **A (majors):** {', '.join(MAJORS)}",
        f"- **B (alts):** {', '.join(ALTS)}",
        "",
        "### 2. Snake draft from prior solo `live_like` train nets",
        "",
        f"- **A:** {', '.join(SNAKE_A)}",
        f"- **B:** {', '.join(SNAKE_B)}",
        "- Draft order: snake A-B-B-A-A-B-B-A-A-B by "
        "[`FUTURES_PER_SYMBOL_TUNING.md`](FUTURES_PER_SYMBOL_TUNING.md) solo train net",
        "",
        "## Strategy sleeves",
        "",
        "| sleeve | trail | timeout | fill_profile |",
        "|--------|------:|--------:|--------------|",
        "| A (current) | +8/−4 | **15m** | calibrated |",
        "| B (candidate) | +8/−4 | **30m** | calibrated |",
        "",
        "Swap cells flip timeouts across the same books to separate book-effect "
        "from timeout-effect.",
        "",
        "## Controls (single full-book)",
        "",
        "Cells: `net / maxDD / sharpe / fills`.",
        "",
        "| label | train | holdout |",
        "|-------|------:|--------:|",
    ]
    for cell in singles:
        lines.append(
            f"| {cell['label']} | {_fmt(cell['train'])} | {_fmt(cell['holdout'])} |"
        )

    lines += [
        "",
        "## Split A/B (combined account)",
        "",
        "| label | partition | A timeout | B timeout | train | holdout |",
        "|-------|-----------|----------:|----------:|------:|--------:|",
    ]
    for cell in duals:
        lines.append(
            f"| {cell['label']} | {cell['partition']} | "
            f"{cell['horizon_a_m']}m | {cell['horizon_b_m']}m | "
            f"{_fmt(cell['train'])} | {_fmt(cell['holdout'])} |"
        )

    lines += [
        "",
        "## Per-sleeve attribution (holdout)",
        "",
        "| label | sleeve | book | timeout | net | maxDD | sharpe | fills |",
        "|-------|--------|------|--------:|----:|------:|-------:|------:|",
    ]
    for cell in duals:
        ho = cell["holdout"]
        for sleeve_key, book_key, h_key, name in (
            ("sleeve_a", "book_a", "horizon_a_m", "A"),
            ("sleeve_b", "book_b", "horizon_b_m", "B"),
        ):
            sm = ho[sleeve_key]
            books = ", ".join(s.replace("PF_", "").replace("USD", "") for s in cell[book_key])
            lines.append(
                f"| {cell['label']} | {name} | {books} | {cell[h_key]}m | "
                f"{sm['net_pnl_usd']:.2f} | {sm['max_dd_usd']:.2f} | "
                f"{sm['sharpe_like']:.2f} | {int(sm['fills'])} |"
            )

    # Holdout comparison vs baselines
    by_label = {c["label"]: c for c in singles + duals}
    b15 = by_label["single_full_15m_mp1"]["holdout"]
    b30 = by_label["single_full_30m_mp1"]["holdout"]
    b15_2 = by_label["single_full_15m_mp2"]["holdout"]

    lines += [
        "",
        "## Holdout deltas vs controls",
        "",
        f"Baseline refs — single 15m mp1: net ${b15['net_pnl_usd']:.2f} / "
        f"DD {b15['max_dd_usd']:.2f}; "
        f"single 30m mp1: ${b30['net_pnl_usd']:.2f} / {b30['max_dd_usd']:.2f}; "
        f"single 15m mp2: ${b15_2['net_pnl_usd']:.2f} / {b15_2['max_dd_usd']:.2f}.",
        "",
        "| label | Δnet vs 15m | ΔDD vs 15m | Δnet vs 30m | ΔDD vs 30m | "
        "beats 15m? | beats 30m? |",
        "|-------|------------:|-----------:|------------:|-----------:|"
        ":---------:|:----------:|",
    ]
    for cell in duals:
        ho = cell["holdout"]
        d15n = ho["net_pnl_usd"] - b15["net_pnl_usd"]
        d15d = ho["max_dd_usd"] - b15["max_dd_usd"]
        d30n = ho["net_pnl_usd"] - b30["net_pnl_usd"]
        d30d = ho["max_dd_usd"] - b30["max_dd_usd"]
        beats15 = d15n > 0 and d15d > 0
        beats30 = d30n > 0 and d30d > 0
        lines.append(
            f"| {cell['label']} | {d15n:+.2f} | {d15d:+.2f} | "
            f"{d30n:+.2f} | {d30d:+.2f} | "
            f"{'Y' if beats15 else 'N'} | {'Y' if beats30 else 'N'} |"
        )

    lines += [
        "",
        "## Verdict",
        "",
        verdict["headline"],
        "",
        verdict["detail"],
        "",
        "### Book vs timeout (swap read)",
        "",
        verdict["swap_note"],
        "",
        "## Notes",
        "",
        "- Dual sleeves are **independent sims** on disjoint symbols (no cross-sleeve "
        "slot steal); combined ≤2 positions is structural.",
        "- Each sleeve max_notional=$20 vs singles at $40 — absolute $ net is half-scale "
        "by design. 2× best split net can look competitive on a scaled basis, but the "
        "stated capital rails still underperform singles on account $.",
        "- Split cells **do** improve account maxDD vs singles (smaller concurrent size).",
        "- Full-size 2-slot control (`single_full_15m_mp2`) lifts holdout net but "
        "worsens DD — opposite tradeoff from half-sized split books.",
        "- Gate language here is informational vs research baseline; live promotion "
        "still follows [`FUTURES_RESEARCH_PROCESS.md`](FUTURES_RESEARCH_PROCESS.md).",
        "",
        "Related: [`FUTURES_TIMEOUT_FLOW_FOLLOWUP.md`](FUTURES_TIMEOUT_FLOW_FOLLOWUP.md), "
        "[`FUTURES_PROMOTION_DECISION.md`](FUTURES_PROMOTION_DECISION.md).",
        "",
    ]
    OUT_MD.write_text("\n".join(lines))
    print(f"Wrote {OUT_MD}", flush=True)


def _verdict(singles: list[dict], duals: list[dict]) -> dict[str, Any]:
    by_s = {c["label"]: c["holdout"] for c in singles}
    by_d = {c["label"]: c for c in duals}
    b15 = by_s["single_full_15m_mp1"]
    b30 = by_s["single_full_30m_mp1"]

    def beats(ho: dict, base: dict) -> bool:
        return float(ho["net_pnl_usd"]) > float(base["net_pnl_usd"]) and float(
            ho["max_dd_usd"]
        ) > float(base["max_dd_usd"])

    primary = by_d.get("majors15_alts30")
    swap = by_d.get("majors30_alts15")
    snake = by_d.get("snake15_30")

    best = max(duals, key=lambda c: float(c["holdout"]["net_pnl_usd"]))
    best_ho = best["holdout"]
    beat_15 = beats(best_ho, b15)
    beat_30 = beats(best_ho, b30)

    if beat_15 and beat_30:
        headline = (
            f"Split A/B beats both single 15m and single 30m on holdout "
            f"(best={best['label']}: ${best_ho['net_pnl_usd']:.2f} / "
            f"{best_ho['max_dd_usd']:.2f})."
        )
    elif beat_15 and not beat_30:
        headline = (
            f"Split A/B beats single 15m but not single 30m "
            f"(best={best['label']}: ${best_ho['net_pnl_usd']:.2f} / "
            f"{best_ho['max_dd_usd']:.2f} vs 30m "
            f"${b30['net_pnl_usd']:.2f} / {b30['max_dd_usd']:.2f})."
        )
    elif beat_30 and not beat_15:
        headline = (
            f"Split A/B beats single 30m but not single 15m "
            f"(best={best['label']}: ${best_ho['net_pnl_usd']:.2f} / "
            f"{best_ho['max_dd_usd']:.2f})."
        )
    else:
        headline = (
            f"Split A/B does not beat single full-book 15m or 30m on holdout "
            f"(best={best['label']}: ${best_ho['net_pnl_usd']:.2f} / "
            f"{best_ho['max_dd_usd']:.2f}; "
            f"15m ${b15['net_pnl_usd']:.2f} / {b15['max_dd_usd']:.2f}; "
            f"30m ${b30['net_pnl_usd']:.2f} / {b30['max_dd_usd']:.2f})."
        )

    # Half-notional context: 2× combined net ≈ full-slot scale.
    scale_2x = 2.0 * float(best_ho["net_pnl_usd"])
    vs15_2x = scale_2x - float(b15["net_pnl_usd"])
    vs30_2x = scale_2x - float(b30["net_pnl_usd"])
    if vs15_2x > 0 and vs30_2x > 0:
        scale_note = (
            f"Half-notional context: 2× best split net ≈ ${scale_2x:.2f} "
            f"(above single 15m ${b15['net_pnl_usd']:.2f} and 30m "
            f"${b30['net_pnl_usd']:.2f} on a scaled-$ basis), but absolute "
            f"account $ under the $20/sleeve cap still loses; DD improves on "
            f"all split cells."
        )
    else:
        scale_note = (
            f"Half-notional context: 2× best split net ≈ ${scale_2x:.2f} "
            f"(still below single 15m ${b15['net_pnl_usd']:.2f} and/or 30m "
            f"${b30['net_pnl_usd']:.2f}); DD improves on all split cells."
        )
    detail = (
        f"Primary majors15/alts30 holdout {_fmt_net(primary)}. "
        f"Snake15/30 holdout {_fmt_net(snake)}. "
        f"Single 15m mp2 control holdout "
        f"{by_s['single_full_15m_mp2']['net_pnl_usd']:.2f} / "
        f"{by_s['single_full_15m_mp2']['max_dd_usd']:.2f}. "
        f"{scale_note}"
    )

    if primary and swap:
        p_ho, s_ho = primary["holdout"], swap["holdout"]
        # If swap is close to primary → book dominates; if one much better → timeout placement matters
        gap = abs(float(p_ho["net_pnl_usd"]) - float(s_ho["net_pnl_usd"]))
        if gap < 2.0:
            swap_note = (
                f"Swap gap small (Δnet ${gap:.2f}): book composition dominates "
                f"timeout assignment on this partition "
                f"(primary {_fmt_net(primary)}; swap {_fmt_net(swap)})."
            )
        else:
            better = primary if p_ho["net_pnl_usd"] >= s_ho["net_pnl_usd"] else swap
            other = swap if better is primary else primary
            swap_note = (
                f"Swap gap Δnet ${gap:.2f}: timeout placement matters — "
                f"better assignment is `{better['label']}` "
                f"({_fmt_net(better)}; other {_fmt_net(other)})."
            )
    else:
        swap_note = "Swap cell missing."

    return {
        "headline": headline,
        "detail": detail,
        "swap_note": swap_note,
        "best_label": best["label"],
        "beats_single_15m": beat_15,
        "beats_single_30m": beat_30,
        "promote_interest": bool(beat_15 or beat_30),
    }


def _fmt_net(cell: dict | None) -> str:
    if not cell:
        return "n/a"
    ho = cell["holdout"] if "holdout" in cell else cell
    return f"{ho['net_pnl_usd']:.2f} / {ho['max_dd_usd']:.2f}"


def run(*, append_ledger: bool = True) -> dict[str, Any]:
    t0 = time.time()
    params_load = harness.live_baseline_params()
    for s in DEFAULT_LIVE_PF:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy

    print(f"=== Load book ({len(DEFAULT_LIVE_PF)}) {TRAIN_START}→{HOLDOUT_END} ===", flush=True)
    states, load_notes = _load_states(
        tuple(DEFAULT_LIVE_PF), start=TRAIN_START, end=HOLDOUT_END, params=params_load
    )
    if not states:
        raise RuntimeError(f"no states loaded: {load_notes}")
    loaded = [st.pair for st in states]
    print(f"  loaded={loaded}", flush=True)

    train_st = [slice_fut_pair(st, TRAIN_START, TRAIN_END) for st in states]
    hold_st = [slice_fut_pair(st, TRAIN_END, HOLDOUT_END) for st in states]

    print("\n=== Singles (full book) ===", flush=True)
    singles = [
        _score_single(
            train_st, hold_st, label="single_full_15m_mp1", exit_horizon_m=15, max_pos=1
        ),
        _score_single(
            train_st, hold_st, label="single_full_30m_mp1", exit_horizon_m=30, max_pos=1
        ),
        _score_single(
            train_st, hold_st, label="single_full_15m_mp2", exit_horizon_m=15, max_pos=2
        ),
    ]

    print("\n=== Dual sleeves ===", flush=True)
    duals = [
        _score_dual(
            train_st,
            hold_st,
            label="majors15_alts30",
            partition="majors_alts",
            book_a=MAJORS,
            book_b=ALTS,
            horizon_a=15,
            horizon_b=30,
        ),
        _score_dual(
            train_st,
            hold_st,
            label="majors30_alts15",
            partition="majors_alts_swap",
            book_a=MAJORS,
            book_b=ALTS,
            horizon_a=30,
            horizon_b=15,
        ),
        _score_dual(
            train_st,
            hold_st,
            label="snake15_30",
            partition="snake_solo_nets",
            book_a=SNAKE_A,
            book_b=SNAKE_B,
            horizon_a=15,
            horizon_b=30,
        ),
        _score_dual(
            train_st,
            hold_st,
            label="snake30_15",
            partition="snake_solo_nets_swap",
            book_a=SNAKE_A,
            book_b=SNAKE_B,
            horizon_a=30,
            horizon_b=15,
        ),
    ]

    verdict = _verdict(singles, duals)
    elapsed = time.time() - t0

    # Ledger-shaped scores: primary dual vs calibrated columns
    primary = next(c for c in duals if c["label"] == "majors15_alts30")
    scores = {
        "train": {
            "optimistic": {"status": "pending", "reason": "calibrated-only experiment"},
            "live_like": {"status": "pending", "reason": "calibrated-only experiment"},
            "calibrated": {**{k: v for k, v in primary["train"].items() if k != "per_pair"}, "status": "ok"},
        },
        "holdout": {
            "optimistic": {"status": "pending", "reason": "calibrated-only experiment"},
            "live_like": {"status": "pending", "reason": "calibrated-only experiment"},
            "calibrated": {
                **{k: v for k, v in primary["holdout"].items() if k not in ("per_pair", "sleeve_a", "sleeve_b", "book_a", "book_b")},
                "status": "ok",
            },
        },
    }

    b15 = next(c for c in singles if c["label"] == "single_full_15m_mp1")
    gate = harness.promotion_decision(
        scores,
        {
            "train": {
                "calibrated": {**b15["train"], "status": "ok"},
            },
            "holdout": {
                "calibrated": {**b15["holdout"], "status": "ok"},
            },
        },
        fill_profile="calibrated",
    )
    gate["note"] = (
        "Gate vs single_full_15m_mp1 twin (this run), not ledger baseline_live row. "
        f"beats_30m={verdict['beats_single_30m']}"
    )

    payload: dict[str, Any] = {
        "generated_unix": int(time.time()),
        "elapsed_s": round(elapsed, 2),
        "fill_profile": FILL_PROFILE,
        "windows": {
            "train": [TRAIN_START, TRAIN_END],
            "holdout": [TRAIN_END, HOLDOUT_END],
        },
        "capital": {
            "account_equity_usd": ACCOUNT_EQUITY,
            "sleeve_equity_usd": SLEEVE_EQUITY,
            "sleeve_max_notional": SLEEVE_MAX_NOTIONAL,
            "max_positions_per_sleeve": 1,
            "max_positions_combined": 2,
            "choice": (
                "fair split: each sleeve equity $50 / max_notional $20 so combined "
                "concurrent notional ≤$40"
            ),
        },
        "partitions": {
            "majors": list(MAJORS),
            "alts": list(ALTS),
            "snake_a": list(SNAKE_A),
            "snake_b": list(SNAKE_B),
            "snake_source": "solo live_like train nets from FUTURES_PER_SYMBOL_TUNING.md",
        },
        "symbols_loaded": loaded,
        "singles": singles,
        "duals": duals,
        "verdict": verdict,
        "scores": scores,
        "gate": gate,
        "note": (
            f"split-book A/B; primary majors15/alts30 holdout "
            f"${primary['holdout']['net_pnl_usd']:.2f}/{primary['holdout']['max_dd_usd']:.2f}; "
            f"best={verdict['best_label']}; "
            f"beats15={verdict['beats_single_15m']} beats30={verdict['beats_single_30m']}"
        ),
    }

    # Strip heavy per_pair from JSON top-level copies inside metrics for readability?
    # Keep them — useful for attribution. Write JSON.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=str))
    print(f"Wrote {OUT_JSON}", flush=True)
    write_md(payload)

    if append_ledger:
        harness.append_ledger_row(
            exp="split_book_ab",
            note=str(payload["note"]),
            scores=scores,
            gate={
                "promote": False,  # research only; not a live promotion candidate alone
                "fill_profile": "calibrated",
                "reason": (
                    f"informational vs single_15m_mp1: promote_decision={gate.get('promote')}; "
                    f"beats_30m={verdict['beats_single_30m']}; no systemd"
                ),
            },
            artifact=f"{OUT_MD.name} / {OUT_JSON.relative_to(RESEARCH)}",
        )

    print(f"\n=== VERDICT ===\n{verdict['headline']}\n{verdict['detail']}", flush=True)
    return payload


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-ledger", action="store_true")
    args = ap.parse_args(argv)
    run(append_ledger=not args.no_ledger)


if __name__ == "__main__":
    main()
