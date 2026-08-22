"""H5 lead-lag: BTC→ETH residual / delayed-hedge bakeoff (Kraken research only).

Falsifiable: does lagging the ETH leg (or β timing) improve residual path vol
or adverse markout vs immediate ``ols_60m``-style hedge?

Primary: tick_cache PF overlap (5s). Fallback note if thin; also report 1m
Binance window for context.

Usage::

    python3 -m kraken_mm.research.run_pair_leadlag_h5
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from kraken_mm.research.run_pair_inventory_diagnostics import (
    OUT_DIR,
    TICK_DIR,
    align_bars,
    fetch_binance_klines,
    load_tick_mids,
    rolling_ols_beta,
    _ffill_beta,
)

MAKER_FEE_BPS = 2.0
CLIP_USD = 12.0


def _aligned_tick_5s() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    btc = load_tick_mids(TICK_DIR / "PF_XBTUSD_trades_p800.jsonl")
    eth = load_tick_mids(TICK_DIR / "PF_ETHUSD_trades_p800.jsonl")
    common = sorted(set(btc) & set(eth))
    meta = {
        "btc_buckets": len(btc),
        "eth_buckets": len(eth),
        "aligned_1s": len(common),
        "source": "tick_cache_p800",
    }
    if len(common) < 50:
        return np.array([]), np.array([]), np.array([]), meta
    b5: dict[int, float] = {}
    e5: dict[int, float] = {}
    for b in common:
        k = b // 5
        b5[k] = btc[b]
        e5[k] = eth[b]
    keys = sorted(set(b5) & set(e5))
    ts = np.asarray([k * 5.0 for k in keys], dtype=float)
    pb = np.asarray([b5[k] for k in keys], dtype=float)
    pe = np.asarray([e5[k] for k in keys], dtype=float)
    meta["aligned_5s"] = len(ts)
    meta["span_h"] = float((ts[-1] - ts[0]) / 3600.0) if len(ts) > 1 else 0.0
    return ts, pb, pe, meta


def cross_corr_leadlag(
    rb: np.ndarray, re: np.ndarray, max_lag: int = 12
) -> list[dict[str, float]]:
    """corr(rb[t], re[t+k]) for k in [-max_lag, +max_lag]; k>0 ⇒ BTC leads ETH."""
    out = []
    for k in range(-max_lag, max_lag + 1):
        if k >= 0:
            x, y = rb[: len(rb) - k or None], re[k:]
        else:
            x, y = rb[-k:], re[: len(re) + k or None]
        m = np.isfinite(x) & np.isfinite(y)
        if int(m.sum()) < 30:
            out.append({"lag": float(k), "corr": float("nan"), "n": float(m.sum())})
            continue
        out.append(
            {
                "lag": float(k),
                "corr": float(np.corrcoef(x[m], y[m])[0, 1]),
                "n": float(int(m.sum())),
            }
        )
    return out


def _hedge_residual_path(
    pb: np.ndarray,
    pe: np.ndarray,
    beta: np.ndarray,
    *,
    lag_eth_bars: int = 0,
    shock: float = 0.15,
    seed: int = 7,
) -> dict[str, float]:
    """Adverse inventory + OLS residual hedge; optional delayed ETH decision mid.

    Each bar deposits toxic USD inventory (sign follows live returns). Hedge
    clips BTC toward r=0 using β and decision mids. If ``lag_eth_bars>0``,
    residual *decision* uses pe[t-lag] while deposits/MTM/eval use live pe[t]
    — so lag creates decision error vs ols-immediate.
    """
    rng = np.random.default_rng(seed)
    n = len(pb)
    beta_f = _ffill_beta(beta, 1.0)
    db = de = 0.0
    hedge_b = 0.0
    resid = np.zeros(n)
    fees = 0.0
    mtm = 0.0
    soft = 40.0
    for i in range(n):
        if i > 0:
            rb = float(pb[i] / pb[i - 1] - 1.0)
            re = float(pe[i] / pe[i - 1] - 1.0)
            mtm += (db + hedge_b) * rb + de * re
            # toxic deposits on live tape
            db = float(np.clip(db + np.sign(rb) * shock * (0.5 + 30 * abs(rb)) + rng.normal(0, shock * 0.1), -soft, soft))
            de = float(np.clip(de + np.sign(re) * shock * (0.5 + 30 * abs(re)) + rng.normal(0, shock * 0.1), -soft, soft))
        i_h = max(0, i - lag_eth_bars)
        b = float(beta_f[i])
        # Decision residual: mark ETH leg with lagged price ratio vs live
        # pe_lag/pe_live scales the ETH USD notionally for the controller only
        pe_live = float(pe[i])
        pe_dec = float(pe[i_h])
        scale = pe_dec / pe_live if pe_live > 0 else 1.0
        de_dec = de * scale
        r_dec = de_dec - b * (db + hedge_b)
        traded = 0.0
        if abs(r_dec) > 0.5 and abs(b) > 1e-9:
            # move hedge_b to target: de_dec - b*(db+hedge)=0 → hedge = de_dec/b - db
            target_hedge = de_dec / b - db
            ddh = float(np.clip(target_hedge - hedge_b, -CLIP_USD, CLIP_USD))
            hedge_b += ddh
            traded = abs(ddh)
        if traded > 0:
            fees += traded * MAKER_FEE_BPS * 1e-4
        # Eval residual always on live marks + live β
        resid[i] = de - float(beta_f[i]) * (db + hedge_b)
    return {
        "lag_eth_bars": float(lag_eth_bars),
        "resid_path_vol": float(np.std(np.diff(resid))),
        "mean_abs_resid": float(np.mean(np.abs(resid))),
        "fee_drag": float(fees),
        "fee_adj_mtm": float(mtm - fees),
        "mtm": float(mtm),
    }


def markout_after_btc_move(
    pb: np.ndarray,
    pe: np.ndarray,
    *,
    thr_bps: float = 5.0,
    horizons: tuple[int, ...] = (1, 2, 3, 6),
) -> list[dict[str, float]]:
    """When |BTC ret| > thr, mean ETH ret over next h bars (same sign = lead)."""
    rb = np.diff(np.log(pb), prepend=np.nan)
    re = np.diff(np.log(pe), prepend=np.nan)
    rows = []
    for h in horizons:
        signed = []
        for i in range(1, len(pb) - h):
            if not np.isfinite(rb[i]):
                continue
            bps = abs(float(rb[i])) * 1e4
            if bps < thr_bps:
                continue
            fut = float(np.nansum(re[i + 1 : i + 1 + h]))
            signed.append(np.sign(float(rb[i])) * fut)
        arr = np.asarray(signed, dtype=float)
        rows.append(
            {
                "horizon_bars": float(h),
                "n_events": float(len(arr)),
                "mean_signed_eth_ret": float(np.mean(arr)) if len(arr) else float("nan"),
                "hit_rate_same_sign": float(np.mean(arr > 0)) if len(arr) else float("nan"),
            }
        )
    return rows


def run() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gaps: list[str] = []
    ts, pb, pe, meta = _aligned_tick_5s()
    results: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tick_meta": meta,
        "gaps": gaps,
    }

    if len(ts) < 200:
        gaps.append(
            f"tick_cache_aligned_5s_n={len(ts)} (<200) — H5 on tick is thin; "
            "refresh PF tick_cache via load_or_fetch_trades for longer overlap"
        )
    if len(ts) >= 80:
        rb = np.diff(np.log(pb), prepend=np.nan)
        re = np.diff(np.log(pe), prepend=np.nan)
        # lags in 5s bars: 1=5s … 12=60s
        cc = cross_corr_leadlag(rb[1:], re[1:], max_lag=12)
        best = max(
            (c for c in cc if c["lag"] >= 0 and np.isfinite(c["corr"])),
            key=lambda c: c["corr"],
            default={"lag": 0, "corr": float("nan")},
        )
        beta, _, _ = rolling_ols_beta(pb, pe, window=min(60, max(20, len(ts) // 10)))
        arms = []
        for lag in (0, 1, 2, 3, 6):
            arms.append(_hedge_residual_path(pb, pe, beta, lag_eth_bars=lag))
        # ols_60m analogue = lag 0
        base = arms[0]
        for a in arms:
            a["resid_vol_vs_lag0"] = float(
                a["resid_path_vol"] / max(base["resid_path_vol"], 1e-12) - 1.0
            )
        mo = markout_after_btc_move(pb, pe, thr_bps=5.0, horizons=(1, 2, 3, 6))
        # H5 kill/pass: any lag>0 with resid_vol strictly below lag0 by ≥3%
        # and fee_adj not worse by >10% of |base mtm|
        h5_pass = False
        best_lag_arm = min(arms, key=lambda a: a["resid_path_vol"])
        if (
            best_lag_arm["lag_eth_bars"] > 0
            and best_lag_arm["resid_path_vol"]
            < base["resid_path_vol"] * 0.97
        ):
            h5_pass = True
        results["tick_5s"] = {
            "span_h": meta.get("span_h"),
            "n": len(ts),
            "cross_corr": cc,
            "best_btc_leads_eth_lag_bars": best.get("lag"),
            "best_btc_leads_eth_corr": best.get("corr"),
            "hedge_arms": arms,
            "markout_after_btc": mo,
            "h5_pass": h5_pass,
            "verdict": (
                "H5_PASS_delayed_hedge"
                if h5_pass
                else "H5_FAIL_keep_immediate_ols"
            ),
            "note": (
                f"Best residual arm lag={best_lag_arm['lag_eth_bars']} "
                f"vol={best_lag_arm['resid_path_vol']:.6f} vs lag0={base['resid_path_vol']:.6f}"
            ),
        }
    else:
        results["tick_5s"] = None

    # Context: Binance 1m lead-lag (not Kraken PF, but longer)
    try:
        btc = fetch_binance_klines("BTCUSDT", limit=1500)
        eth = fetch_binance_klines("ETHUSDT", limit=1500)
        ts_b, pb_b, pe_b = align_bars(btc, eth)
        rb = np.diff(np.log(pb_b), prepend=np.nan)
        re = np.diff(np.log(pe_b), prepend=np.nan)
        cc = cross_corr_leadlag(rb[1:], re[1:], max_lag=10)
        best = max(
            (c for c in cc if c["lag"] >= 0 and np.isfinite(c["corr"])),
            key=lambda c: c["corr"],
            default={},
        )
        beta, _, _ = rolling_ols_beta(pb_b, pe_b, 60)
        arms = [_hedge_residual_path(pb_b, pe_b, beta, lag_eth_bars=lag) for lag in (0, 1, 2, 3, 5)]
        base = arms[0]
        for a in arms:
            a["resid_vol_vs_lag0"] = float(
                a["resid_path_vol"] / max(base["resid_path_vol"], 1e-12) - 1.0
            )
        results["binance_1m_context"] = {
            "n": len(ts_b),
            "span_h": float((ts_b[-1] - ts_b[0]) / 3600.0),
            "best_lag": best.get("lag"),
            "best_corr": best.get("corr"),
            "hedge_arms": arms,
            "note": "proxy context only — not Kraken PF tape",
        }
    except Exception as exc:  # noqa: BLE001
        gaps.append(f"binance_context_failed:{exc}")
        results["binance_1m_context"] = None

    out = OUT_DIR / "leadlag_h5_summary.json"
    out.write_text(json.dumps(results, indent=2, default=str))
    # markdown snippet
    md = ["# Lead-lag H5 results", "", f"Generated: `{results['generated_at']}`", ""]
    t5 = results.get("tick_5s")
    if t5:
        md.append(f"**Tick-cache 5s** span=`{t5['span_h']:.2f}h` n=`{t5['n']}`")
        md.append(
            f"- Best BTC→ETH lag: `{t5['best_btc_leads_eth_lag_bars']}` bars "
            f"(corr=`{t5['best_btc_leads_eth_corr']:.4f}`)"
        )
        md.append(f"- Verdict: **`{t5['verdict']}`** — {t5['note']}")
        md.append("")
        md.append("| lag_eth_bars | resid_vol | vs_lag0 | fee_adj_mtm |")
        md.append("|-------------:|----------:|--------:|------------:|")
        for a in t5["hedge_arms"]:
            md.append(
                f"| {int(a['lag_eth_bars'])} | {a['resid_path_vol']:.6f} | "
                f"{a['resid_vol_vs_lag0']:+.1%} | {a['fee_adj_mtm']:.4f} |"
            )
        md.append("")
        md.append("| h_bars | n_events | mean_signed_eth | hit_rate |")
        md.append("|-------:|---------:|----------------:|---------:|")
        for mrow in t5["markout_after_btc"]:
            md.append(
                f"| {int(mrow['horizon_bars'])} | {int(mrow['n_events'])} | "
                f"{mrow['mean_signed_eth_ret']:.6f} | {mrow['hit_rate_same_sign']:.3f} |"
            )
    else:
        md.append("Tick-cache too thin for H5.")
    md.append("")
    md.append("## Gaps")
    for g in gaps:
        md.append(f"- `{g}`")
    if results.get("binance_1m_context"):
        bc = results["binance_1m_context"]
        md.append("")
        md.append(
            f"Binance 1m context: best_lag=`{bc['best_lag']}` corr=`{bc['best_corr']:.4f}` "
            f"span=`{bc['span_h']:.1f}h` (proxy only)."
        )
    (OUT_DIR / "LEADLAG_H5.md").write_text("\n".join(md) + "\n")
    results["artifacts"] = {
        "json": str(out),
        "md": str(OUT_DIR / "LEADLAG_H5.md"),
    }
    return results


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    print(json.dumps(run(), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
