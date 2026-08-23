#!/usr/bin/env python3
"""Inventory MM signal variant sweep — HMA / VWAP / momentum / regime / MTF / toxicity.

Offline research only. Swaps the ``flow_ema`` channel in ``generate_inventory_targets``
(research helper; live runner unchanged).

MVP trio holdout: TRAIN_END → HOLDOUT_END (matches inventory_mm_kraken.py).
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

RESEARCH = Path(__file__).resolve().parent
ROOT = RESEARCH.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

for _k, _v in (
    ("S3_URL", "http://localhost"),
    ("S3_REGION", "us-east-1"),
    ("S3_ACCESS_KEY", "local"),
    ("S3_SECRET_KEY", "local"),
):
    os.environ.setdefault(_k, _v)

from stink_quoter.futures.data import fetch_funding, load_pf_dense_bars
from stink_quoter.futures.inventory_mm.signals import (
    MVP_MM_PAIRS,
    InventoryFeatures,
    build_features_from_ohlcv,
    generate_inventory_targets,
    pf_to_binance_um,
)
from stink_quoter.futures.inventory_mm.sim import InventorySimConfig, run_inventory_rebalance_sim

import futures_research_loop as harness

# Reuse toxicity loader from kraken harness.
from inventory_mm_kraken import _load_bar_toxicity

TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END
FILL_PROFILES = ("calibrated", "live_like")
OUT_JSON = RESEARCH / "out" / "inventory_mm_signal_sweep.json"
OUT_MD = RESEARCH / "INVENTORY_MM_SIGNAL_RESEARCH.md"

# Feature normalization scales (bps → [-1, 1]).
HMA_SCALE_BPS = 2.0
VWAP_SCALE_BPS = 20.0
REGIME_VWAP_THRESH_BPS = 10.0
TOX_SKIP = 0.75
MTF_HMA_PERIODS_M = (15, 60)


def _normalize_hma(hma_slope_bps: np.ndarray, *, scale_bps: float = HMA_SCALE_BPS) -> np.ndarray:
    """Trend-following: positive slope → long bias (same sign as flow_ema)."""
    return np.clip(hma_slope_bps / max(scale_bps, 1e-9), -1.0, 1.0)


def _normalize_vwap(vwap_dev_bps: np.ndarray, *, scale_bps: float = VWAP_SCALE_BPS) -> np.ndarray:
    """Mean-reversion: below VWAP → long bias (invert deviation)."""
    return np.clip(-vwap_dev_bps / max(scale_bps, 1e-9), -1.0, 1.0)


def _with_flow_signal(feats: InventoryFeatures, signal: np.ndarray) -> InventoryFeatures:
    return replace(feats, flow_ema=np.asarray(signal, dtype=np.float64))


def _resample_last(close: np.ndarray, ts: np.ndarray, period_m: int) -> tuple[np.ndarray, np.ndarray]:
    """Downsample 1m close to period_m bars (last close per bucket)."""
    period_s = int(period_m) * 60
    if close.size == 0:
        return close.copy(), ts.copy()
    bucket = (ts.astype(np.int64) // period_s) * period_s
    uniq, first_idx = np.unique(bucket, return_index=True)
    # Last index per bucket
    last_idx = np.empty(len(uniq), dtype=np.int64)
    for j, b in enumerate(uniq):
        mask = bucket == b
        last_idx[j] = int(np.where(mask)[0][-1])
    return close[last_idx].astype(np.float64), uniq.astype(np.int64)


def _align_mtf_to_1m(mtf_ts: np.ndarray, mtf_vals: np.ndarray, bar_ts: np.ndarray) -> np.ndarray:
    """Forward-fill MTF values onto 1m bar timestamps (causal)."""
    n = int(bar_ts.size)
    out = np.zeros(n, dtype=np.float64)
    if mtf_ts.size == 0:
        return out
    idx = np.searchsorted(mtf_ts, bar_ts.astype(np.int64), side="right") - 1
    ok = idx >= 0
    ii = np.clip(idx, 0, mtf_vals.size - 1)
    out[ok] = mtf_vals[ii[ok]]
    return out


def _hma_slope_bps_from_close(close: np.ndarray, *, period: int = 20, lookback: int = 3) -> np.ndarray:
    from stink_quoter.futures.inventory_mm.signals import _hma_slope_bps

    return _hma_slope_bps(close, period=period, lookback=lookback)


def _mtf_hma_signal(close: np.ndarray, ts: np.ndarray, *, periods_m: tuple[int, ...] = MTF_HMA_PERIODS_M) -> np.ndarray:
    """Average normalized HMA slope from HTF resampled bars, aligned to 1m."""
    if close.size == 0:
        return close.copy()
    parts: list[np.ndarray] = []
    for p in periods_m:
        rs_close, rs_ts = _resample_last(close, ts, p)
        slope = _hma_slope_bps_from_close(rs_close, period=20, lookback=3)
        norm = _normalize_hma(slope)
        parts.append(_align_mtf_to_1m(rs_ts, norm, ts))
    if len(parts) == 1:
        return parts[0]
    return np.mean(np.stack(parts, axis=0), axis=0)


def build_strategy_signals(
    feats: InventoryFeatures,
    bars_ts: np.ndarray,
    *,
    toxicity: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Return label → flow_ema override for each research variant."""
    flow = np.asarray(feats.flow_ema, dtype=np.float64)
    hma = _normalize_hma(feats.hma_slope_bps)
    vwap = _normalize_vwap(feats.vwap_dev_bps)
    abs_vwap_raw = np.abs(feats.vwap_dev_bps)

    # Option A: flow confirmed by HMA slope sign agreement.
    same_sign = np.sign(flow) * np.sign(hma) > 0
    hma_confirm = np.where(same_sign, flow * np.abs(hma), 0.0)

    # Regime: low |vwap_dev| → mean-revert; high → trend flow.
    low_vwap = abs_vwap_raw < REGIME_VWAP_THRESH_BPS
    regime = np.where(low_vwap, vwap, flow)

    mtf_hma = _mtf_hma_signal(feats.close, bars_ts)

    tox = toxicity if toxicity is not None else np.zeros(feats.n, dtype=np.float64)
    tox = np.asarray(tox, dtype=np.float64)
    tox_gate = np.clip(1.0 - tox / TOX_SKIP, 0.0, 1.0)
    tox_gate = np.where(tox >= TOX_SKIP, 0.0, tox_gate)
    tox_gated = flow * tox_gate

    return {
        "flow_ema_baseline": flow,
        "hma_slope_confirm": hma_confirm,
        "vwap_dev_skew": vwap,
        "hma_trigger_replace": hma,
        "combo_flow_hma_5050": 0.5 * flow + 0.5 * hma,
        "regime_vwap_switch": regime,
        "mtf_hma": mtf_hma,
        "toxicity_gated_momentum": tox_gated,
    }


STRATEGY_DESCRIPTIONS: dict[str, str] = {
    "flow_ema_baseline": "EMA(buy−sell)/vol, span=20 — production flow channel",
    "hma_slope_confirm": "Option A: flow × |HMA slope| when signs agree, else 0",
    "vwap_dev_skew": "Option B: −VWAP deviation only (mean-revert skew)",
    "hma_trigger_replace": "HMA slope (1m) replaces flow entirely",
    "combo_flow_hma_5050": "0.5×flow + 0.5×HMA slope (trend blend)",
    "regime_vwap_switch": "|vwap_dev|<10bps → VWAP skew; else flow trend",
    "mtf_hma": "Avg HMA slope on 15m+60m resampled bars → 1m",
    "toxicity_gated_momentum": "flow × (1 − tox/0.75); zero when tox≥0.75",
}


def run_variant(
    feats: InventoryFeatures,
    *,
    label: str,
    signal: np.ndarray,
    bars,
    fill_profile: str,
    pair_cap_usd: float = 10.0,
) -> dict[str, Any]:
    patched = _with_flow_signal(feats, signal)
    targets = generate_inventory_targets(patched)
    fund = fetch_funding(bars.pair)
    sim = run_inventory_rebalance_sim(
        bars,
        targets,
        config=InventorySimConfig(pair_cap_usd=pair_cap_usd),
        funding_ts=fund.ts,
        funding_rates=fund.relative_rate,
        profile=fill_profile,
    )
    s = sim.summary()
    return {
        "strategy": label,
        "pair": bars.pair,
        "fill_profile": fill_profile,
        "net_pnl_usd": float(s["net_pnl_usd"]),
        "max_dd_usd": float(s["max_dd_usd"]),
        "fills": int(s["fills"]),
        "turnover_usd": float(s.get("turnover_usd") or 0.0),
        "avg_abs_inventory_usd": float(s.get("avg_abs_inventory_usd") or 0.0),
    }


def _portfolio_aggregate(rows: list[dict[str, Any]], *, fill_profile: str) -> dict[str, Any]:
    sub = [r for r in rows if r["fill_profile"] == fill_profile]
    if not sub:
        return {"net_pnl_usd": 0.0, "max_dd_usd": 0.0, "fills": 0, "turnover_usd": 0.0, "avg_abs_inventory_usd": 0.0}
    return {
        "net_pnl_usd": float(sum(r["net_pnl_usd"] for r in sub)),
        "max_dd_usd": float(sum(r["max_dd_usd"] for r in sub)),
        "fills": int(sum(r["fills"] for r in sub)),
        "turnover_usd": float(sum(r["turnover_usd"] for r in sub)),
        "avg_abs_inventory_usd": float(np.mean([r["avg_abs_inventory_usd"] for r in sub])),
    }


def _recommendation(portfolio_ll: dict[str, Any], baseline_ll: dict[str, Any]) -> str:
    net = float(portfolio_ll.get("net_pnl_usd") or 0.0)
    base = float(baseline_ll.get("net_pnl_usd") or 0.0)
    fills = int(portfolio_ll.get("fills") or 0)
    dd = float(portfolio_ll.get("max_dd_usd") or 0.0)
    delta = net - base
    if net >= 0 and delta >= 1.0 and fills >= 60 and dd <= 20.0:
        return "promote_shadow"
    if net >= 0 and delta >= 0 and fills >= 40:
        return "needs_more_data"
    if delta >= -1.0 and fills >= 40:
        return "needs_more_data"
    return "reject"


def run_sweep(
    symbols: tuple[str, ...] = MVP_MM_PAIRS,
    *,
    pair_cap_usd: float = 10.0,
) -> dict[str, Any]:
    t0 = time.time()
    rows: list[dict[str, Any]] = []

    for pair in symbols:
        print(f"=== {pair} holdout {TRAIN_END} → {HOLDOUT_END} ===", flush=True)
        dense, _ = load_pf_dense_bars(pair, start=TRAIN_END, end=HOLDOUT_END)
        if len(dense) < 50:
            print(f"  skip: only {len(dense)} bars", flush=True)
            continue
        toxicity = _load_bar_toxicity(pair, dense)
        feats = build_features_from_ohlcv(
            open_=dense.open,
            high=dense.high,
            low=dense.low,
            close=dense.close,
            volume=dense.volume,
            buy_vol=dense.buy_vol,
            sell_vol=dense.sell_vol,
            toxicity=toxicity,
        )
        signals = build_strategy_signals(feats, dense.ts, toxicity=toxicity)
        for label, signal in signals.items():
            for fp in FILL_PROFILES:
                row = run_variant(
                    feats,
                    label=label,
                    signal=signal,
                    bars=dense,
                    fill_profile=fp,
                    pair_cap_usd=pair_cap_usd,
                )
                rows.append(row)
                print(
                    f"  {label:28s} {fp:12s} net={row['net_pnl_usd']:8.2f} "
                    f"dd={row['max_dd_usd']:7.2f} fills={row['fills']:4d} "
                    f"|inv|={row['avg_abs_inventory_usd']:.2f}",
                    flush=True,
                )

    portfolio: dict[str, dict[str, Any]] = {}
    for fp in FILL_PROFILES:
        for label in STRATEGY_DESCRIPTIONS:
            sub = [r for r in rows if r["strategy"] == label and r["fill_profile"] == fp]
            portfolio[f"{label}|{fp}"] = _portfolio_aggregate(sub, fill_profile=fp)

    ranked = sorted(
        STRATEGY_DESCRIPTIONS.keys(),
        key=lambda lbl: portfolio.get(f"{lbl}|live_like", {}).get("net_pnl_usd", -1e9),
        reverse=True,
    )
    baseline_ll = portfolio.get("flow_ema_baseline|live_like", {})
    recommendations = {
        lbl: _recommendation(portfolio.get(f"{lbl}|live_like", {}), baseline_ll)
        for lbl in STRATEGY_DESCRIPTIONS
    }

    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "holdout": [TRAIN_END, HOLDOUT_END],
        "symbols": list(symbols),
        "feature_params": {
            "flow_ema_span": 20,
            "hma_period": 20,
            "hma_lookback": 3,
            "hma_scale_bps": HMA_SCALE_BPS,
            "vwap_window": 60,
            "vwap_scale_bps": VWAP_SCALE_BPS,
            "regime_vwap_thresh_bps": REGIME_VWAP_THRESH_BPS,
            "tox_skip": TOX_SKIP,
            "mtf_hma_periods_m": list(MTF_HMA_PERIODS_M),
        },
        "strategies": STRATEGY_DESCRIPTIONS,
        "rows": rows,
        "portfolio": portfolio,
        "ranked_by_live_like_net": ranked,
        "recommendations": recommendations,
    }
    return payload


def write_markdown(payload: dict[str, Any]) -> None:
    ranked = payload.get("ranked_by_live_like_net") or []
    portfolio = payload.get("portfolio") or {}
    baseline_ll = portfolio.get("flow_ema_baseline|live_like") or {}
    recs = payload.get("recommendations") or {}
    fp = payload.get("feature_params") or {}

    lines = [
        "# Inventory MM signal research — HMA / VWAP / momentum",
        "",
        f"Generated: `{payload.get('generated_at')}` · elapsed {payload.get('elapsed_s')}s",
        "",
        "## MVP symbols",
        "",
        ", ".join(f"`{s}`" for s in payload.get("symbols", [])),
        "",
        "## Holdout window",
        "",
        f"- `{payload.get('holdout', ['',''])[0]}` → `{payload.get('holdout', ['',''])[1]}`",
        "",
        "## Feature definitions",
        "",
        "| Feature | Formula | Periods |",
        "|---------|---------|---------|",
        f"| flow_ema | EMA((buy_vol−sell_vol)/tot, span={fp.get('flow_ema_span')}) | 1m bars |",
        f"| hma_slope_bps | (HMA[i]−HMA[i−lb])/HMA[i−lb]×1e4/lb | HMA period={fp.get('hma_period')}, lb={fp.get('hma_lookback')} |",
        f"| vwap_dev_bps | (close−VWAP)/VWAP×1e4 | rolling VWAP window={fp.get('vwap_window')} |",
        f"| mtf_hma | avg normalized HMA slope on {fp.get('mtf_hma_periods_m')} resampled closes | HTF → 1m ff fill |",
        f"| toxicity | composite Binance UM score | gate at {fp.get('tox_skip')} |",
        "",
        "Normalization: HMA slope ÷ {0} bps → [-1,1]; VWAP dev inverted ÷ {1} bps → [-1,1].".format(
            fp.get("hma_scale_bps"), fp.get("vwap_scale_bps")
        ),
        "",
        "## Signal → target mapping",
        "",
        "`generate_inventory_targets` uses `flow_ema` as the momentum channel (`use_flow_quotes=True`, "
        f"thresh=0.05). Research variants **override** `flow_ema` only; OFIF/MTF/toxicity skip unchanged.",
        "",
        "| Strategy | flow_ema override |",
        "|----------|-------------------|",
    ]
    for lbl in STRATEGY_DESCRIPTIONS:
        lines.append(f"| `{lbl}` | {STRATEGY_DESCRIPTIONS[lbl]} |")

    lines.extend(
        [
            "",
            "## Results — portfolio (sum MVP trio, ranked by live_like net)",
            "",
            "| Rank | Strategy | cal net | ll net | ll max_dd | ll fills | ll turnover | ll avg |inv| | vs baseline | Rec |",
            "|------|----------|---------|--------|-----------|----------|-------------|---------------|-------------|-----|",
        ]
    )
    base_net = float(baseline_ll.get("net_pnl_usd") or 0.0)
    for i, lbl in enumerate(ranked, 1):
        cal = portfolio.get(f"{lbl}|calibrated") or {}
        ll = portfolio.get(f"{lbl}|live_like") or {}
        delta = float(ll.get("net_pnl_usd") or 0) - base_net
        lines.append(
            f"| {i} | `{lbl}` | {cal.get('net_pnl_usd', 0):.2f} | {ll.get('net_pnl_usd', 0):.2f} | "
            f"{ll.get('max_dd_usd', 0):.2f} | {ll.get('fills', 0)} | {ll.get('turnover_usd', 0):.0f} | "
            f"{ll.get('avg_abs_inventory_usd', 0):.2f} | {delta:+.2f} | {recs.get(lbl, '?')} |"
        )

    lines.extend(
        [
            "",
            "## Per-pair holdout (live_like)",
            "",
            "| Strategy | Pair | net | max_dd | fills | turnover | avg |inv| |",
            "|----------|------|-----|--------|-------|----------|-------------|",
        ]
    )
    for r in sorted(payload.get("rows") or [], key=lambda x: (-x["net_pnl_usd"])):
        if r["fill_profile"] != "live_like":
            continue
        lines.append(
            f"| `{r['strategy']}` | {r['pair']} | {r['net_pnl_usd']:.2f} | {r['max_dd_usd']:.2f} | "
            f"{r['fills']} | {r['turnover_usd']:.0f} | {r['avg_abs_inventory_usd']:.2f} |"
        )

    top = ranked[0] if ranked else None
    worst = ranked[-1] if ranked else None
    lines.extend(
        [
            "",
            "## Recommendation summary",
            "",
            f"- **Baseline** (`flow_ema_baseline`) live_like portfolio net: **{base_net:.2f}** USD",
        ]
    )
    if top:
        t_ll = portfolio.get(f"{top}|live_like") or {}
        lines.append(
            f"- **Best:** `{top}` net **{t_ll.get('net_pnl_usd', 0):.2f}** → **{recs.get(top, '?')}**"
        )
    if worst and worst != top:
        w_ll = portfolio.get(f"{worst}|live_like") or {}
        lines.append(
            f"- **Worst:** `{worst}` net **{w_ll.get('net_pnl_usd', 0):.2f}** → **{recs.get(worst, '?')}**"
        )
    lines.append(
        "- **Next step:** shadow-log top variant alongside baseline for ≥30d; "
        "do not change live runner until dual-pass holdout + shadow agree."
    )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_ofif_vp_extension(
    symbols: tuple[str, ...],
    *,
    pair_cap_usd: float = 10.0,
    tick_n: int = 300,
) -> list[dict[str, Any]]:
    """Append tick OFIF+VP target variants (requires Binance tickbar cache)."""
    from inventory_mm_ofif_ticks import (
        VARIANT_LABELS,
        build_aligned_tick_features,
        generate_ofif_vp_targets,
    )
    from stink_quoter.futures.data import fetch_funding
    from stink_quoter.futures.inventory_mm.sim import InventorySimConfig, run_inventory_rebalance_sim

    rows: list[dict[str, Any]] = []
    cache: dict[tuple[str, int], Any] = {}
    ofif_variants = [v for v in VARIANT_LABELS if v != "baseline_flow"]

    for pair in symbols:
        dense, _ = load_pf_dense_bars(pair, start=TRAIN_END, end=HOLDOUT_END)
        if len(dense) < 50:
            continue
        key = (pair, int(tick_n))
        try:
            if key not in cache:
                cache[key] = build_aligned_tick_features(pair, dense, tick_n=int(tick_n))
        except Exception as exc:
            print(f"  OFIF+VP skip {pair}: {exc}", flush=True)
            continue
        aligned = cache[key]
        fund = fetch_funding(pair)
        for variant in ofif_variants:
            targets = generate_ofif_vp_targets(aligned, variant)
            for fp in FILL_PROFILES:
                sim = run_inventory_rebalance_sim(
                    dense,
                    targets,
                    config=InventorySimConfig(pair_cap_usd=pair_cap_usd),
                    funding_ts=fund.ts,
                    funding_rates=fund.relative_rate,
                    profile=fp,
                )
                s = sim.summary()
                rows.append(
                    {
                        "strategy": f"ofif_vp_{variant}",
                        "pair": pair,
                        "fill_profile": fp,
                        "net_pnl_usd": float(s["net_pnl_usd"]),
                        "max_dd_usd": float(s["max_dd_usd"]),
                        "fills": int(s["fills"]),
                        "turnover_usd": float(s.get("turnover_usd") or 0.0),
                        "avg_abs_inventory_usd": float(s.get("avg_abs_inventory_usd") or 0.0),
                    }
                )
    return rows


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Inventory MM signal variant sweep")
    ap.add_argument("--ofif-vp", action="store_true", help="Include tick OFIF+VP variants")
    ap.add_argument("--quick", action="store_true", help="XBT only when --ofif-vp")
    args = ap.parse_args()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = run_sweep()
    if args.ofif_vp:
        syms: tuple[str, ...] = ("PF_XBTUSD",) if args.quick else MVP_MM_PAIRS
        extra = run_ofif_vp_extension(syms)
        payload["rows"].extend(extra)
        payload["ofif_vp_included"] = True
        payload["ofif_vp_symbols"] = list(syms)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(payload)
    print(f"\nWrote {OUT_JSON}", flush=True)
    print(f"Wrote {OUT_MD}", flush=True)
    ranked = payload.get("ranked_by_live_like_net") or []
    if ranked:
        print("\nTop 3 (live_like portfolio net):", flush=True)
        for lbl in ranked[:3]:
            net = payload["portfolio"][f"{lbl}|live_like"]["net_pnl_usd"]
            print(f"  {lbl:28s} {net:+.2f}  ({payload['recommendations'][lbl]})", flush=True)
        worst = ranked[-1]
        wnet = payload["portfolio"][f"{worst}|live_like"]["net_pnl_usd"]
        print(f"\nWorst: {worst} {wnet:+.2f}", flush=True)


if __name__ == "__main__":
    main()
