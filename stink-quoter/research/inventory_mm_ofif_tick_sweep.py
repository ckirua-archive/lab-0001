#!/usr/bin/env python3
"""Tick-size sweep for inventory MM OFIF + VP signals.

For each ``tick_n`` in the sweep grid, builds tick bars → MTF OFIF + VP,
runs signal variants on MVP holdout, compares live_like net.

Outputs:
  - ``research/out/inventory_mm_ofif_tick_sweep.json``
  - Updates ``research/INVENTORY_MM_OFIF_TICKS.md``

Offline only — no live MM changes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RESEARCH = Path(__file__).resolve().parent
ROOT = RESEARCH.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

from stink_quoter.futures.data import load_pf_dense_bars
from stink_quoter.futures.inventory_mm.signals import MVP_MM_PAIRS

import futures_research_loop as harness
from inventory_mm_ofif_ticks import (
    FEATURE_DEFINITIONS,
    FILL_PROFILES,
    TICK_SWEEP_DEFAULT,
    TICK_SWEEP_QUICK,
    TRAIN_END,
    HOLDOUT_END,
    VARIANT_LABELS,
    _portfolio,
    build_aligned_tick_features,
    feature_diagnostics,
    run_pair_sim,
)

OUT_JSON = RESEARCH / "out" / "inventory_mm_ofif_tick_sweep.json"
OUT_MD = RESEARCH / "INVENTORY_MM_OFIF_TICKS.md"


def run_sweep(
    symbols: tuple[str, ...],
    tick_sizes: tuple[int, ...],
    *,
    pair_cap_usd: float = 10.0,
    variants: tuple[str, ...] = VARIANT_LABELS,
) -> dict[str, Any]:
    t0 = time.time()
    rows: list[dict[str, Any]] = []
    aligned_cache: dict[tuple[str, int], Any] = {}
    diag_by_key: dict[str, dict[str, Any]] = {}

    for tick_n in tick_sizes:
        print(f"\n=== tick_n={tick_n} ===", flush=True)
        for pair in symbols:
            print(f"  build {pair} …", flush=True)
            dense, _ = load_pf_dense_bars(pair, start=TRAIN_END, end=HOLDOUT_END)
            if len(dense) < 50:
                print(f"    skip {pair}: {len(dense)} bars", flush=True)
                continue
            key = (pair, int(tick_n))
            if key not in aligned_cache:
                aligned_cache[key] = build_aligned_tick_features(pair, dense, tick_n=int(tick_n))
            diag_by_key[f"{pair}|{tick_n}"] = feature_diagnostics(aligned_cache[key])

            for variant in variants:
                for fp in FILL_PROFILES:
                    row = run_pair_sim(
                        pair,
                        TRAIN_END,
                        HOLDOUT_END,
                        tick_n=tick_n,
                        variant=variant,
                        fill_profile=fp,
                        pair_cap_usd=pair_cap_usd,
                        aligned_cache=aligned_cache,
                    )
                    rows.append(row)
                    if row.get("status") == "ok":
                        print(
                            f"    {variant:16s} {fp:12s} net={row['net_pnl_usd']:8.2f} "
                            f"dd={row['max_dd_usd']:7.2f} fills={row['fills']:4d}",
                            flush=True,
                        )

    # Portfolio aggregates per (tick_n, variant)
    portfolio: dict[str, dict[str, Any]] = {}
    for tick_n in tick_sizes:
        for variant in variants:
            sub = [
                r
                for r in rows
                if r.get("tick_n") == tick_n
                and r.get("variant") == variant
                and r.get("status") == "ok"
            ]
            for fp in FILL_PROFILES:
                portfolio[f"n{tick_n}|{variant}|{fp}"] = _portfolio(sub, fill_profile=fp)

    # Best tick_n per pair (live_like net)
    best_by_pair: dict[str, dict[str, Any]] = {}
    for pair in symbols:
        pair_rows = [
            r for r in rows if r.get("pair") == pair and r.get("fill_profile") == "live_like" and r.get("status") == "ok"
        ]
        if not pair_rows:
            continue
        best = max(pair_rows, key=lambda r: float(r.get("net_pnl_usd") or -1e18))
        best_by_pair[pair] = {
            "tick_n": best["tick_n"],
            "variant": best["variant"],
            "live_like_net": float(best["net_pnl_usd"]),
            "live_like_max_dd": float(best["max_dd_usd"]),
            "fills": int(best["fills"]),
        }

    # Per-pair baseline fills (tick_n=300, baseline_flow) for activity floor
    baseline_fills_by_pair: dict[str, int] = {}
    for pair in symbols:
        br = next(
            (
                r
                for r in rows
                if r.get("pair") == pair
                and r.get("tick_n") == 300
                and r.get("variant") == "baseline_flow"
                and r.get("fill_profile") == "live_like"
                and r.get("status") == "ok"
            ),
            None,
        )
        if br:
            baseline_fills_by_pair[pair] = int(br.get("fills") or 0)

    def _pair_fills(tick_n: int, variant: str, pair: str) -> int:
        r = next(
            (
                x
                for x in rows
                if x.get("tick_n") == tick_n
                and x.get("variant") == variant
                and x.get("pair") == pair
                and x.get("fill_profile") == "live_like"
                and x.get("status") == "ok"
            ),
            None,
        )
        return int(r.get("fills") or 0) if r else 0

    def _active_all_pairs(tick_n: int, variant: str, *, min_frac: float = 0.25) -> bool:
        for pair in symbols:
            base = baseline_fills_by_pair.get(pair, 0)
            if base <= 0:
                continue
            if _pair_fills(tick_n, variant, pair) < int(base * min_frac):
                return False
        return True

    # Best overall portfolio (tick_n × variant) — require activity on all pairs
    ranked: list[tuple[str, float, bool]] = []
    for tick_n in tick_sizes:
        for variant in variants:
            key = f"n{tick_n}|{variant}|live_like"
            net = float((portfolio.get(key) or {}).get("net_pnl_usd") or -1e18)
            active = _active_all_pairs(tick_n, variant)
            ranked.append((f"n{tick_n}/{variant}", net, active))
    ranked.sort(key=lambda t: (t[2], t[1]), reverse=True)
    active_ranked = [t for t in ranked if t[2]]
    pick = active_ranked[0] if active_ranked else (ranked[0] if ranked else None)
    top_key = pick[0] if pick else None
    top_net = pick[1] if pick else 0.0

    # Baseline reference (tick_n=300, baseline_flow) if present
    baseline_key = "n300|baseline_flow|live_like"
    baseline_ll = portfolio.get(baseline_key) or {}

    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "holdout": [TRAIN_END, HOLDOUT_END],
        "symbols": list(symbols),
        "tick_sweep": list(tick_sizes),
        "variants": list(variants),
        "feature_definitions": FEATURE_DEFINITIONS,
        "mtf_periods_m": [1, 15, 60],
        "near_bps_defaults": {"lvn": 25.0, "poc": 20.0},
        "rows": rows,
        "portfolio": portfolio,
        "diagnostics": diag_by_key,
        "best_by_pair": best_by_pair,
        "ranked_portfolio_live_like": [
            {"key": k, "net_pnl_usd": v, "active_all_pairs": act} for k, v, act in ranked[:15]
        ],
        "best_overall": {
            "key": top_key,
            "live_like_net": top_net,
            "active_all_pairs": bool(pick[2]) if pick else False,
            "baseline_n300_flow_net": float(baseline_ll.get("net_pnl_usd") or 0),
            "delta_vs_baseline": top_net - float(baseline_ll.get("net_pnl_usd") or 0),
            "note": (
                "Rankings require each pair fills >= 25% of n=300 baseline_flow "
                "(excludes combo configs that zero-trade HYPE)"
            ),
        },
        "promote_live": False,
        "note": "Research-only; compare tick sizes on live_like holdout before shadow",
    }
    return payload


def write_markdown(payload: dict[str, Any]) -> None:
    lines = [
        "# Inventory MM — tick-bar OFIF + volume profile",
        "",
        f"Generated: `{payload.get('generated_at')}` · elapsed {payload.get('elapsed_s')}s",
        "",
        "## MVP symbols",
        "",
        ", ".join(f"`{s}`" for s in payload.get("symbols", [])),
        "",
        "## Holdout",
        "",
        f"- `{payload.get('holdout', ['',''])[0]}` → `{payload.get('holdout', ['',''])[1]}`",
        f"- Fill profiles: {', '.join(FILL_PROFILES)}",
        "",
        "## Pipeline",
        "",
        "1. Binance UM ``aggTrades`` → **N-tick bars** (cached per symbol×N)",
        "2. Bucket tick bars → **1m / 15m / 60m** trade OHLC+flow",
        "3. **OFIF** 3-bar FVG magnets on each MTF bar (`tv_ofif_mtf.compute_ofif_arrays` port)",
        "4. **VP** session POC/VAH/VAL + macro VA + LVN nodes on tick-bar clock",
        "5. Causal **asof** map to Kraken PF_ 1m decision bars",
        "",
        "## Feature definitions",
        "",
        "| Feature | Definition |",
        "|---------|------------|",
    ]
    for k, v in (payload.get("feature_definitions") or FEATURE_DEFINITIONS).items():
        lines.append(f"| `{k}` | {v} |")

    lines.extend(
        [
            "",
            "## Signal variants",
            "",
            "| Variant | Quote logic |",
            "|---------|-------------|",
            "| `baseline_flow` | Production `flow_ema` only (no tick OFIF/VP gates) |",
            "| `ofif_touch` | Flow + require MTF OFIF **touch** on quote side (1m/15m/60m) |",
            "| `lvn_proximity` | Flow + within 25 bps of mapped LVN below (long) / above (short) |",
            "| `poc_distance` | Flow + outside session VA toward POC/VAL (long) or POC/VAH (short) |",
            "| `hvn_support` | Flow + within 25 bps of rolling HVN below POC (long) / above POC (short) |",
            "| `combo` | Flow + OFIF touch + LVN proximity + POC distance (all AND) |",
            "",
            "## Tick-size comparison (portfolio live_like net USD)",
            "",
            "Portfolio = sum of MVP trio holdout. **Best variant** = highest net among configs "
            "with activity on all pairs (each pair fills ≥ 25% of n=300 baseline).",
            "",
            "| tick_n | baseline_flow | ofif_touch | lvn_proximity | poc_distance | hvn_support | combo | best (active) |",
            "|-------:|--------------:|-----------:|--------------:|-------------:|------------:|------:|:--------------|",
        ]
    )

    portfolio = payload.get("portfolio") or {}
    tick_sizes = payload.get("tick_sweep") or []
    variants = payload.get("variants") or list(VARIANT_LABELS)
    table_variants = [v for v in variants if v in VARIANT_LABELS]
    ranked_rows = payload.get("ranked_portfolio_live_like") or []

    def _active_for(tn: int, v: str) -> bool:
        for row in ranked_rows:
            if row.get("key") == f"n{tn}/{v}":
                return bool(row.get("active_all_pairs"))
        return False

    for tn in tick_sizes:
        cells = []
        best_v = None
        best_net = -1e18
        for v in table_variants:
            net = float((portfolio.get(f"n{tn}|{v}|live_like") or {}).get("net_pnl_usd") or 0)
            cells.append(f"{net:.2f}")
            if _active_for(tn, v) and net > best_net:
                best_net = net
                best_v = v
        if best_v is None:
            best_v = "—"
        lines.append(f"| {tn} | {' | '.join(cells)} | `{best_v}` |")

    lines.extend(
        [
            "",
            "## Best tick_n per pair (live_like holdout)",
            "",
            "| Pair | tick_n | variant | net USD | max DD | fills |",
            "|------|-------:|---------|--------:|-------:|------:|",
        ]
    )
    for pair, row in sorted((payload.get("best_by_pair") or {}).items()):
        lines.append(
            f"| `{pair}` | {row['tick_n']} | `{row['variant']}` | "
            f"{row['live_like_net']:.2f} | {row['live_like_max_dd']:.2f} | {row['fills']} |"
        )

    best = payload.get("best_overall") or {}
    lines.extend(
        [
            "",
            "## Top configs (portfolio live_like)",
            "",
            f"- **Best overall (active):** `{best.get('key')}` net **{best.get('live_like_net', 0):.2f}** USD",
            f"- Baseline (n=300, baseline_flow): **{best.get('baseline_n300_flow_net', 0):.2f}** USD",
            f"- Δ vs baseline: **{best.get('delta_vs_baseline', 0):+.2f}** USD",
            f"- {best.get('note', '')}",
            "",
            "| Rank | tick_n / variant | live_like net | active |",
            "|-----:|------------------|-------------:|:------:|",
        ]
    )
    for i, row in enumerate(payload.get("ranked_portfolio_live_like") or [], 1):
        act = "Y" if row.get("active_all_pairs") else "N"
        lines.append(f"| {i} | `{row['key']}` | {row['net_pnl_usd']:.2f} | {act} |")

    lines.extend(
        [
            "",
            "## What existed vs new",
            "",
            "| Component | Status |",
            "|-----------|--------|",
            "| `tv_ofif_mtf.py` | Existing — OFIF on 300-tick trade bars + fill_p gates for stink sim |",
            "| `futures_tickbar_profile.py` | Existing — tick-bar LVN/VA only (no OFIF combo) |",
            "| `inventory_mm/signals.py` | Existing — 1m candle OFIF + stub VP fields |",
            "| **`inventory_mm_ofif_ticks.py`** | **New** — unified tick OFIF+VP → inventory MM targets |",
            "| **`inventory_mm_ofif_tick_sweep.py`** | **New** — multi tick_n sweep + comparison table |",
            "",
            "## Run",
            "",
            "```bash",
            "cd /home/dev/dev/lab/stink-quoter",
            "PYTHONPATH=. /home/dev/.venvs/dev/bin/python research/inventory_mm_ofif_tick_sweep.py --quick",
            "PYTHONPATH=. /home/dev/.venvs/dev/bin/python research/inventory_mm_ofif_tick_sweep.py",
            "```",
            "",
            "**NO LIVE PROMOTE** — research-only; live MM runner unchanged.",
            "",
        ]
    )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="XBT only, tick_n 300/1000/9000")
    ap.add_argument("--pair-cap", type=float, default=10.0)
    args = ap.parse_args()

    symbols: tuple[str, ...] = ("PF_XBTUSD",) if args.quick else MVP_MM_PAIRS
    tick_sizes = TICK_SWEEP_QUICK if args.quick else TICK_SWEEP_DEFAULT

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = run_sweep(symbols, tick_sizes, pair_cap_usd=float(args.pair_cap))
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    write_markdown(payload)
    print(f"\nWrote {OUT_JSON}", flush=True)
    print(f"Wrote {OUT_MD}", flush=True)
    best = payload.get("best_overall") or {}
    print(
        f"BEST={best.get('key')} ll_net={best.get('live_like_net'):.2f} "
        f"delta={best.get('delta_vs_baseline'):+.2f}",
        flush=True,
    )
    for pair, row in (payload.get("best_by_pair") or {}).items():
        print(
            f"  {pair}: n={row['tick_n']} {row['variant']} net={row['live_like_net']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
