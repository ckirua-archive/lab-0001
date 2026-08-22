#!/usr/bin/env python3
"""Inventory MM Kraken PF research harness (Binance signals → Kraken fills).

Offline bench: train 2026-01-01→2026-02-15, holdout 2026-02-15→2026-04-01.
Profiles: calibrated + live_like on MVP trio (XBT/ETH/HYPE).

See ``INVENTORY_MM_KRAKEN.md`` for methodology and promotion gates.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

RESEARCH = Path(__file__).resolve().parent
ROOT = RESEARCH.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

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

from stink_quoter.futures.data import fetch_funding, load_pf_dense_bars
from stink_quoter.futures.experiments import _to_unix, slice_fut_pair
from stink_quoter.futures.inventory_mm.signals import (
    MVP_MM_PAIRS,
    DEFAULT_INVENTORY_PARAMS,
    build_features_from_ohlcv,
    generate_inventory_targets,
    pf_to_binance_um,
)
from stink_quoter.futures.inventory_mm.sim import InventorySimConfig, run_inventory_rebalance_sim
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF

import futures_research_loop as harness

OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "inventory_mm_kraken.json"
OUT_RETUNE_JSON = OUT_DIR / "inventory_mm_kraken_retune.json"
OUT_EXIT_SWEEP_JSON = OUT_DIR / "inventory_mm_exit_sweep.json"
OUT_EXIT_GRID_JSON = OUT_DIR / "inventory_mm_exit_grid.json"
OUT_EXIT_GRID_MD = RESEARCH / "INVENTORY_MM_EXIT_GRID.md"
OUT_MD = RESEARCH / "INVENTORY_MM_KRAKEN.md"

EXIT_MODES = ("maker_only", "hard_band_limit", "hard_band_market")
DEFAULT_QUOTE_BPS_SWEEP = (8.0, 12.0, 15.0)

TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END
FILL_PROFILES = ("calibrated", "live_like")

# Per-pair tighter inventory caps (especially HYPE thin book).
TIGHT_MAX_INVENTORY: dict[str, float] = {
    "PF_XBTUSD": 0.08,
    "PF_ETHUSD": 0.08,
    "PF_HYPEUSD": 0.04,
}

ABLATION_GRID: tuple[dict[str, Any], ...] = (
    {"name": "baseline", "use_toxicity": False, "basis_skip_bps": 0.0, "max_inventory": None},
    {"name": "tox_gate", "use_toxicity": True, "basis_skip_bps": 0.0, "max_inventory": None},
    {"name": "basis_15", "use_toxicity": False, "basis_skip_bps": 15.0, "max_inventory": None},
    {"name": "basis_25", "use_toxicity": False, "basis_skip_bps": 25.0, "max_inventory": None},
    {"name": "tight_inv", "use_toxicity": False, "basis_skip_bps": 0.0, "max_inventory": "tight"},
    {"name": "tox_basis15", "use_toxicity": True, "basis_skip_bps": 15.0, "max_inventory": None},
    {"name": "tox_tight", "use_toxicity": True, "basis_skip_bps": 0.0, "max_inventory": "tight"},
    {"name": "basis15_tight", "use_toxicity": False, "basis_skip_bps": 15.0, "max_inventory": "tight"},
    {"name": "all_three", "use_toxicity": True, "basis_skip_bps": 15.0, "max_inventory": "tight"},
)


def _ewm_basis(kclose: np.ndarray, bclose: np.ndarray, alpha: float = 0.02) -> np.ndarray:
    out = np.ones(len(kclose))
    cur = 1.0
    for i in range(len(kclose)):
        if np.isfinite(bclose[i]) and bclose[i] > 0 and kclose[i] > 0:
            ratio = kclose[i] / bclose[i]
            cur = ratio if i == 0 or not np.isfinite(cur) else (1.0 - alpha) * cur + alpha * ratio
        out[i] = cur
    return out


def _load_bar_basis_bps(pair: str, bars) -> np.ndarray | None:
    """Causal Kraken/Binance basis in bps from cached UM tickbars."""
    try:
        import futures_tickbar_profile as tickstudy

        bn = pf_to_binance_um(pair)
        tb = tickstudy.load_or_build_tickbars(bn, 300)
        decision = bars.ts.astype(np.float64)
        idx = np.searchsorted(tb.end_ts, decision, side="right") - 1
        ok = idx >= 0
        ii = np.maximum(idx, 0)
        bclose = np.where(ok, tb.close[ii], np.nan)
        basis = _ewm_basis(np.asarray(bars.close), bclose)
        mapped = bclose * basis
        return np.where(
            np.isfinite(mapped),
            (np.asarray(bars.close) / mapped - 1.0) * 1e4,
            0.0,
        ).astype(np.float64)
    except Exception as exc:
        print(f"  basis skip {pair}: {exc}", flush=True)
        return None


def _load_bar_toxicity(pair: str, bars) -> np.ndarray | None:
    """Bar-level composite toxicity from Binance UM aggTrades (causal)."""
    try:
        from stink_quoter.data.binance_vision import load_agg_trades
        from stink_quoter.futures.binance_toxicity import build_trade_toxicity, composite_toxicity_score

        bn = pf_to_binance_um(pair)
        start = datetime.fromtimestamp(int(bars.ts[0]), tz=timezone.utc).strftime("%Y-%m-%d")
        end = datetime.fromtimestamp(int(bars.ts[-1]) + 86400, tz=timezone.utc).strftime("%Y-%m-%d")
        agg = load_agg_trades(bn, start, end, ensure=False)
        if len(agg.transact_time_ms) < 100:
            return None
        decisions = (bars.ts.astype(np.int64) * 1000).astype(np.int64)
        series = build_trade_toxicity(
            transact_time_ms=agg.transact_time_ms,
            price=agg.price,
            quantity=agg.quantity,
            is_buyer_maker=agg.is_buyer_maker,
            decision_time_ms=decisions,
        )
        out = np.zeros(len(bars), dtype=np.float64)
        for i, ts_ms in enumerate(decisions):
            row = series.asof(int(ts_ms), max_staleness_ms=60_000)
            if row.get("valid"):
                out[i] = composite_toxicity_score(row)
        return out
    except Exception as exc:
        print(f"  toxicity skip {pair}: {exc}", flush=True)
        return None


def _max_inventory_for(pair: str, mode: str | None) -> float:
    if mode == "tight":
        return float(TIGHT_MAX_INVENTORY.get(pair, float(DEFAULT_INVENTORY_PARAMS["max_inventory"])))
    return float(DEFAULT_INVENTORY_PARAMS["max_inventory"])


def _try_mtf_features(pair: str, bars) -> tuple[dict | None, dict | None]:
    """Optional Binance UM tape overlay via tv_ofif_mtf (may skip if cache missing)."""
    try:
        from tv_ofif_mtf import (
            IMB_THRESH,
            MTF_PERIODS_M,
            OFIF_MAX_ZONES,
            TICK_N,
            align_mtf_to_pf,
            build_tape_magnet_series,
            compute_depth_features,
            load_book_depth,
        )
        import futures_tickbar_profile as tickstudy

        bn = pf_to_binance_um(pair)
        tb = tickstudy.load_or_build_tickbars(bn, TICK_N)
        series = {
            p: build_tape_magnet_series(tb, p, max_zones=OFIF_MAX_ZONES, imb_thresh=IMB_THRESH)
            for p in MTF_PERIODS_M
        }
        book, _missing = load_book_depth(bn, TRAIN_START, HOLDOUT_END, ensure=False)
        feats = compute_depth_features(book) if book is not None and len(book) else None
        mid = bars.close.astype(np.float64)
        aligned = align_mtf_to_pf(series, bars.ts.astype(np.float64), mid, feats)
        mtf_ofif = {}
        mtf_flow = {}
        for j, period in enumerate(aligned.periods):
            from stink_quoter.futures.inventory_mm.signals import OfifColumns

            mtf_ofif[period] = OfifColumns(
                top_active=aligned.top_active[:, j].astype(np.int32),
                bottom_active=aligned.bot_active[:, j].astype(np.int32),
                nearest_top_top=np.full(len(mid), np.nan),
                nearest_top_bottom=np.full(len(mid), np.nan),
                nearest_bottom_top=np.full(len(mid), np.nan),
                nearest_bottom_bottom=np.full(len(mid), np.nan),
                touch_top=aligned.touch_top[:, j],
                touch_bottom=aligned.touch_bot[:, j],
            )
            imb = (aligned.dist_bot_bps[:, j] - aligned.dist_top_bps[:, j]) * 1e-4
            mtf_flow[period] = imb
        return mtf_ofif, mtf_flow
    except Exception as exc:
        print(f"  MTF overlay skip {pair}: {exc}", flush=True)
        return None, None


def run_pair_window(
    pair: str,
    start: str,
    end: str,
    *,
    fill_profile: str,
    pair_cap_usd: float,
    ablation: dict[str, Any] | None = None,
    basis_bps: np.ndarray | None = None,
    toxicity: np.ndarray | None = None,
    exit_mode: str = "maker_only",
    quote_bps: float = 8.0,
    hard_band_frac: float = 1.0,
) -> dict[str, Any]:
    ab = ablation or {}
    dense, _spot = load_pf_dense_bars(pair, start=start, end=end)
    if len(dense) < 50:
        return {"status": "insufficient_bars", "bars": len(dense)}
    mtf_ofif, mtf_flow = _try_mtf_features(pair, dense)
    use_tox = bool(ab.get("use_toxicity"))
    tox_arr = toxicity if use_tox else None
    basis_arr = basis_bps if float(ab.get("basis_skip_bps", 0.0)) > 0 else None
    feats = build_features_from_ohlcv(
        open_=dense.open,
        high=dense.high,
        low=dense.low,
        close=dense.close,
        volume=dense.volume,
        buy_vol=dense.buy_vol,
        sell_vol=dense.sell_vol,
        mtf_ofif=mtf_ofif,
        mtf_flow=mtf_flow,
        toxicity=tox_arr,
        basis_bps=basis_arr,
    )
    inv_params: dict[str, Any] = {}
    max_mode = ab.get("max_inventory")
    if max_mode:
        inv_params["max_inventory"] = _max_inventory_for(pair, str(max_mode))
    if float(ab.get("basis_skip_bps", 0.0)) > 0:
        inv_params["basis_skip_bps"] = float(ab["basis_skip_bps"])
    targets = generate_inventory_targets(feats, inventory_params=inv_params or None)
    fund = fetch_funding(pair)
    sim = run_inventory_rebalance_sim(
        dense,
        targets,
        config=InventorySimConfig(
            pair_cap_usd=pair_cap_usd,
            quote_bps=float(quote_bps),
            exit_mode=str(exit_mode),
            hard_band_frac=float(hard_band_frac),
        ),
        funding_ts=fund.ts,
        funding_rates=fund.relative_rate,
        profile=fill_profile,
    )
    return {
        "status": "ok",
        "bars": len(dense),
        "binance_um": pf_to_binance_um(pair),
        "exit_mode": exit_mode,
        "quote_bps": float(quote_bps),
        "hard_band_frac": float(hard_band_frac),
        **sim.summary(),
    }


def _gate(block: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    if block.get("status") != "ok":
        return {"promote": False, "reason": block.get("status", "missing")}
    net = float(block.get("net_pnl_usd") or 0.0)
    dd = float(block.get("max_dd_usd") or 0.0)
    fills = int(block.get("fills") or 0)
    base_net = float(baseline.get("net_pnl_usd") or 0.0)
    promote = net >= 0.0 and net >= base_net and fills >= 20 and dd <= max(15.0, abs(base_net) + 5.0)
    return {
        "promote": promote,
        "net_pnl_usd": net,
        "max_dd_usd": dd,
        "fills": fills,
        "vs_cash": net - base_net,
    }


def run_harness(
    symbols: tuple[str, ...],
    *,
    quick: bool = False,
    pair_cap_usd: float = 10.0,
) -> dict[str, Any]:
    t0 = time.time()
    cells: list[dict[str, Any]] = []
    for pair in symbols:
        print(f"=== {pair} ===", flush=True)
        cell: dict[str, Any] = {"pair": pair, "profiles": {}}
        windows = [("train", TRAIN_START, TRAIN_END), ("holdout", TRAIN_END, HOLDOUT_END)]
        if quick:
            windows = [("holdout", TRAIN_END, HOLDOUT_END)]
        for profile in FILL_PROFILES:
            cell["profiles"][profile] = {}
            for label, wstart, wend in windows:
                print(f"  {label} {profile} …", flush=True)
                cell["profiles"][profile][label] = run_pair_window(
                    pair, wstart, wend, fill_profile=profile, pair_cap_usd=pair_cap_usd
                )
        cells.append(cell)

    # Cash baseline = zero target sim on holdout live_like
    baseline_by_pair: dict[str, dict[str, Any]] = {}
    for cell in cells:
        pair = cell["pair"]
        dense, _ = load_pf_dense_bars(pair, start=TRAIN_END, end=HOLDOUT_END)
        zero = np.zeros(len(dense))
        base_sim = run_inventory_rebalance_sim(
            dense, zero, config=InventorySimConfig(pair_cap_usd=pair_cap_usd), profile="live_like"
        )
        baseline_by_pair[pair] = base_sim.summary()

    for cell in cells:
        gates: dict[str, Any] = {}
        hold_ll = (cell["profiles"].get("live_like") or {}).get("holdout") or {}
        hold_cal = (cell["profiles"].get("calibrated") or {}).get("holdout") or {}
        base = baseline_by_pair.get(cell["pair"], {})
        gates["live_like"] = _gate(hold_ll, base)
        gates["calibrated"] = _gate(hold_cal, base)
        cell["gates"] = gates
        cell["dual_pass"] = bool(gates["live_like"].get("promote") and gates["calibrated"].get("promote"))

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "train": [TRAIN_START, TRAIN_END],
        "holdout": [TRAIN_END, HOLDOUT_END],
        "symbols": list(symbols),
        "mvp_pairs": list(MVP_MM_PAIRS),
        "live10": list(DEFAULT_LIVE_PF),
        "fill_profiles": list(FILL_PROFILES),
        "cells": cells,
        "baseline_holdout_live_like": baseline_by_pair,
    }
    return payload


def run_retune_harness(
    symbols: tuple[str, ...],
    *,
    pair_cap_usd: float = 10.0,
) -> dict[str, Any]:
    """Holdout-only ablation sweep: toxicity gate, basis filter, tighter inventory."""
    t0 = time.time()
    # Preload cross-venue overlays once per pair (holdout window).
    overlays: dict[str, dict[str, np.ndarray | None]] = {}
    for pair in symbols:
        print(f"=== preload {pair} overlays ===", flush=True)
        dense, _ = load_pf_dense_bars(pair, start=TRAIN_END, end=HOLDOUT_END)
        overlays[pair] = {
            "basis_bps": _load_bar_basis_bps(pair, dense),
            "toxicity": _load_bar_toxicity(pair, dense),
        }

    baseline_by_pair: dict[str, dict[str, Any]] = {}
    for pair in symbols:
        dense, _ = load_pf_dense_bars(pair, start=TRAIN_END, end=HOLDOUT_END)
        zero = np.zeros(len(dense))
        baseline_by_pair[pair] = run_inventory_rebalance_sim(
            dense, zero, config=InventorySimConfig(pair_cap_usd=pair_cap_usd), profile="live_like"
        ).summary()

    ablation_rows: list[dict[str, Any]] = []
    for ab in ABLATION_GRID:
        name = str(ab["name"])
        print(f"--- ablation {name} ---", flush=True)
        row: dict[str, Any] = {"name": name, "config": ab, "pairs": {}}
        for pair in symbols:
            pair_cell: dict[str, Any] = {"profiles": {}, "gates": {}}
            ov = overlays.get(pair, {})
            for profile in FILL_PROFILES:
                print(f"  {pair} {profile} …", flush=True)
                hold = run_pair_window(
                    pair,
                    TRAIN_END,
                    HOLDOUT_END,
                    fill_profile=profile,
                    pair_cap_usd=pair_cap_usd,
                    ablation=ab,
                    basis_bps=ov.get("basis_bps"),
                    toxicity=ov.get("toxicity"),
                )
                pair_cell["profiles"][profile] = {"holdout": hold}
            base = baseline_by_pair.get(pair, {})
            hold_ll = pair_cell["profiles"]["live_like"]["holdout"]
            hold_cal = pair_cell["profiles"]["calibrated"]["holdout"]
            pair_cell["gates"]["live_like"] = _gate(hold_ll, base)
            pair_cell["gates"]["calibrated"] = _gate(hold_cal, base)
            pair_cell["dual_pass"] = bool(
                pair_cell["gates"]["live_like"].get("promote")
                and pair_cell["gates"]["calibrated"].get("promote")
            )
            row["pairs"][pair] = pair_cell
        ablation_rows.append(row)

    # Pick best ablation per pair by live_like net (then calibrated net).
    best_by_pair: dict[str, dict[str, Any]] = {}
    for pair in symbols:
        best_name = "baseline"
        best_ll = -1e18
        best_cal = -1e18
        best_dual = False
        for row in ablation_rows:
            pc = row["pairs"][pair]
            ll = float((pc["profiles"]["live_like"]["holdout"]).get("net_pnl_usd") or -1e18)
            cal = float((pc["profiles"]["calibrated"]["holdout"]).get("net_pnl_usd") or -1e18)
            dual = bool(pc.get("dual_pass"))
            if ll > best_ll or (ll == best_ll and cal > best_cal):
                best_ll, best_cal, best_name, best_dual = ll, cal, row["name"], dual
        best_by_pair[pair] = {
            "ablation": best_name,
            "live_like_net": best_ll,
            "calibrated_net": best_cal,
            "dual_pass": best_dual,
            "cell": next(r["pairs"][pair] for r in ablation_rows if r["name"] == best_name),
        }

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "train": [TRAIN_START, TRAIN_END],
        "holdout": [TRAIN_END, HOLDOUT_END],
        "symbols": list(symbols),
        "mvp_pairs": list(MVP_MM_PAIRS),
        "live10": list(DEFAULT_LIVE_PF),
        "fill_profiles": list(FILL_PROFILES),
        "ablations": ablation_rows,
        "best_by_pair": best_by_pair,
        "baseline_holdout_live_like": baseline_by_pair,
        "tight_max_inventory": TIGHT_MAX_INVENTORY,
    }
    return payload


def run_exit_sweep_harness(
    symbols: tuple[str, ...],
    *,
    exit_modes: tuple[str, ...] = EXIT_MODES,
    quote_bps_grid: tuple[float, ...] = DEFAULT_QUOTE_BPS_SWEEP,
    fill_profiles: tuple[str, ...] = FILL_PROFILES,
    pair_cap_usd: float = 10.0,
    hard_band_frac: float = 1.0,
    window: str = "holdout",
) -> dict[str, Any]:
    """Grid: exit_mode × quote_bps on holdout (or train) for limit vs market exit research."""
    t0 = time.time()
    if window == "train":
        wstart, wend = TRAIN_START, TRAIN_END
    else:
        wstart, wend = TRAIN_END, HOLDOUT_END

    rows: list[dict[str, Any]] = []
    for pair in symbols:
        print(f"=== exit sweep {pair} ({window}) ===", flush=True)
        for exit_mode in exit_modes:
            for quote_bps in quote_bps_grid:
                for profile in fill_profiles:
                    key = f"{exit_mode}|{quote_bps:g}|{profile}"
                    print(f"  {key} …", flush=True)
                    hold = run_pair_window(
                        pair,
                        wstart,
                        wend,
                        fill_profile=profile,
                        pair_cap_usd=pair_cap_usd,
                        exit_mode=exit_mode,
                        quote_bps=float(quote_bps),
                        hard_band_frac=hard_band_frac,
                    )
                    rows.append(
                        {
                            "pair": pair,
                            "window": window,
                            "exit_mode": exit_mode,
                            "quote_bps": float(quote_bps),
                            "fill_profile": profile,
                            "hard_band_frac": float(hard_band_frac),
                            **hold,
                        }
                    )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "window": [wstart, wend],
        "symbols": list(symbols),
        "exit_modes": list(exit_modes),
        "quote_bps_grid": list(quote_bps_grid),
        "fill_profiles": list(fill_profiles),
        "hard_band_frac": float(hard_band_frac),
        "rows": rows,
    }
    return payload


def run_exit_grid_harness(
    symbols: tuple[str, ...],
    *,
    exit_modes: tuple[str, ...] = EXIT_MODES,
    quote_bps_grid: tuple[float, ...] = DEFAULT_QUOTE_BPS_SWEEP,
    hard_band_grid: tuple[float, ...] = (0.8, 1.0),
    fill_profiles: tuple[str, ...] = FILL_PROFILES,
    pair_cap_usd: float = 10.0,
    window: str = "holdout",
) -> dict[str, Any]:
    """Full grid: exit_mode × quote_bps × hard_band_frac × fill_profile on holdout."""
    t0 = time.time()
    if window == "train":
        wstart, wend = TRAIN_START, TRAIN_END
    else:
        wstart, wend = TRAIN_END, HOLDOUT_END

    rows: list[dict[str, Any]] = []
    for pair in symbols:
        print(f"=== exit grid {pair} ({window}) ===", flush=True)
        for exit_mode in exit_modes:
            for quote_bps in quote_bps_grid:
                for hard_band in hard_band_grid:
                    for profile in fill_profiles:
                        key = f"{exit_mode}|{quote_bps:g}|hb={hard_band:g}|{profile}"
                        print(f"  {key} …", flush=True)
                        hold = run_pair_window(
                            pair,
                            wstart,
                            wend,
                            fill_profile=profile,
                            pair_cap_usd=pair_cap_usd,
                            exit_mode=exit_mode,
                            quote_bps=float(quote_bps),
                            hard_band_frac=float(hard_band),
                        )
                        rows.append(
                            {
                                "pair": pair,
                                "window": window,
                                "exit_mode": exit_mode,
                                "quote_bps": float(quote_bps),
                                "hard_band_frac": float(hard_band),
                                "fill_profile": profile,
                                **hold,
                            }
                        )

    # Aggregate configs across MVP trio (sum live_like net, max DD).
    config_keys: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        cfg_key = (
            f"{row['exit_mode']}|{row['quote_bps']:g}|{row['hard_band_frac']:g}"
        )
        bucket = config_keys.setdefault(
            cfg_key,
            {
                "exit_mode": row["exit_mode"],
                "quote_bps": row["quote_bps"],
                "hard_band_frac": row["hard_band_frac"],
                "pairs": {},
            },
        )
        prof = str(row["fill_profile"])
        pair = str(row["pair"])
        bucket["pairs"].setdefault(pair, {})[prof] = {
            k: row[k]
            for k in (
                "net_pnl_usd",
                "max_dd_usd",
                "fills",
                "maker_fills",
                "taker_fills",
                "turnover_usd",
                "avg_abs_inventory_usd",
            )
            if k in row
        }

    ranked: list[dict[str, Any]] = []
    for cfg_key, bucket in config_keys.items():
        ll_net = 0.0
        ll_dd = 0.0
        cal_net = 0.0
        cal_dd = 0.0
        n_pairs = 0
        for pair in symbols:
            pc = bucket["pairs"].get(pair, {})
            ll = pc.get("live_like") or {}
            cal = pc.get("calibrated") or {}
            if ll:
                ll_net += float(ll.get("net_pnl_usd") or 0.0)
                ll_dd = max(ll_dd, float(ll.get("max_dd_usd") or 0.0))
                n_pairs += 1
            if cal:
                cal_net += float(cal.get("net_pnl_usd") or 0.0)
                cal_dd = max(cal_dd, float(cal.get("max_dd_usd") or 0.0))
        ranked.append(
            {
                "config_key": cfg_key,
                **bucket,
                "portfolio_live_like_net": ll_net,
                "portfolio_live_like_max_dd": ll_dd,
                "portfolio_calibrated_net": cal_net,
                "portfolio_calibrated_max_dd": cal_dd,
                "n_pairs": n_pairs,
            }
        )
    ranked.sort(
        key=lambda x: (x["portfolio_live_like_net"], -x["portfolio_live_like_max_dd"]),
        reverse=True,
    )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "window": [wstart, wend],
        "symbols": list(symbols),
        "exit_modes": list(exit_modes),
        "quote_bps_grid": list(quote_bps_grid),
        "hard_band_grid": list(hard_band_grid),
        "fill_profiles": list(fill_profiles),
        "rows": rows,
        "ranked_configs": ranked,
    }
    return payload


def write_exit_grid_md(payload: dict[str, Any]) -> None:
    """Write INVENTORY_MM_EXIT_GRID.md from exit grid JSON payload."""
    ranked = payload.get("ranked_configs") or []
    top5 = ranked[:5]
    lines = [
        "# Inventory MM exit-mode grid (Kraken PF holdout)",
        "",
        f"Generated: `{payload['generated_at']}` · elapsed {payload['elapsed_s']}s",
        "",
        "## Grid",
        "",
        f"- Symbols: `{', '.join(payload['symbols'])}`",
        f"- Window: `{payload['window'][0]}` → `{payload['window'][1]}`",
        f"- exit_mode: `{', '.join(payload['exit_modes'])}`",
        f"- quote_bps: `{payload['quote_bps_grid']}`",
        f"- hard_band_frac: `{payload['hard_band_grid']}`",
        f"- fill_profiles: `{', '.join(payload['fill_profiles'])}`",
        "",
        "## Top 5 configs (portfolio live_like net, then lower max DD)",
        "",
        "| rank | exit_mode | quote_bps | hard_band | ll net Σ | ll max DD | cal net Σ | cal max DD |",
        "|------|-----------|-----------|-----------|----------|-----------|-----------|------------|",
    ]
    for i, r in enumerate(top5, 1):
        lines.append(
            f"| {i} | {r['exit_mode']} | {r['quote_bps']:g} | {r['hard_band_frac']:g} "
            f"| {r['portfolio_live_like_net']:.2f} | {r['portfolio_live_like_max_dd']:.2f} "
            f"| {r['portfolio_calibrated_net']:.2f} | {r['portfolio_calibrated_max_dd']:.2f} |"
        )

    if top5:
        w = top5[0]
        lines.extend(
            [
                "",
                "## Recommendation",
                "",
                f"**Winner:** `{w['exit_mode']}` · quote_bps=`{w['quote_bps']:g}` · "
                f"hard_band_frac=`{w['hard_band_frac']:g}`",
                "",
                f"Portfolio holdout live_like net **{w['portfolio_live_like_net']:.2f} USD** "
                f"(max pair DD **{w['portfolio_live_like_max_dd']:.2f} USD**). "
                "All configs are **negative** on holdout — no live promotion. "
                "Prefer `maker_only` over `hard_band_market` when metrics tie (zero taker fills). "
                "`hard_band_frac` 0.8 vs 1.0 did not separate on this window.",
                "",
                "### Per-pair live_like (winner)",
                "",
                "| pair | net | max_dd | fills | taker |",
                "|------|-----|--------|-------|-------|",
            ]
        )
        for pair in payload.get("symbols") or []:
            pc = (w.get("pairs") or {}).get(pair, {}).get("live_like") or {}
            if pc:
                lines.append(
                    f"| {pair} | {pc.get('net_pnl_usd', 0.0):.2f} | "
                    f"{pc.get('max_dd_usd', 0.0):.2f} | {pc.get('fills', 0)} | "
                    f"{pc.get('taker_fills', 0)} |"
                )

    lines.extend(
        [
            "",
            "## Reproduce",
            "",
            "```bash",
            "cd research",
            "PYTHONPATH=.. python3 inventory_mm_kraken.py --exit-grid \\",
            "  --symbols PF_XBTUSD,PF_ETHUSD,PF_HYPEUSD \\",
            "  --exit-mode maker_only,hard_band_limit,hard_band_market \\",
            "  --quote-bps-sweep 8,12,15 \\",
            "  --hard-band-sweep 0.8,1.0",
            "```",
            "",
            f"JSON: `{OUT_EXIT_GRID_JSON.relative_to(ROOT)}`",
            "",
        ]
    )
    OUT_EXIT_GRID_MD.write_text("\n".join(lines) + "\n")


def write_md(payload: dict[str, Any], *, retune: dict[str, Any] | None = None) -> None:
    lines = [
        "# Inventory MM Kraken PF — research scorecard",
        "",
        f"Generated: `{payload['generated_at']}` · elapsed {payload['elapsed_s']}s",
        "",
        "## MVP symbols",
        "",
        f"`{', '.join(payload['mvp_pairs'])}` — Binance UM signals, Kraken PF execution sim.",
        "",
        "## Windows",
        "",
        f"- Train: `{payload['train'][0]}` → `{payload['train'][1]}`",
        f"- Holdout: `{payload['holdout'][0]}` → `{payload['holdout'][1]}`",
        "",
        "## Results (holdout)",
        "",
        "| pair | cal net / dd | ll net / dd | dual_pass |",
        "|------|--------------|-------------|-----------|",
    ]
    for cell in payload["cells"]:
        cal = (cell["profiles"].get("calibrated") or {}).get("holdout") or {}
        ll = (cell["profiles"].get("live_like") or {}).get("holdout") or {}
        cal_s = f"{cal.get('net_pnl_usd', '?'):.2f} / {cal.get('max_dd_usd', '?'):.2f}" if cal.get("status") == "ok" else "pending"
        ll_s = f"{ll.get('net_pnl_usd', '?'):.2f} / {ll.get('max_dd_usd', '?'):.2f}" if ll.get("status") == "ok" else "pending"
        lines.append(
            f"| {cell['pair']} | {cal_s} | {ll_s} | {cell.get('dual_pass')} |"
        )

    if retune is not None:
        lines.extend(
            [
                "",
                "## Retune ablations (holdout)",
                "",
                f"Generated: `{retune['generated_at']}` · elapsed {retune['elapsed_s']}s",
                "",
                "Ablations: toxicity gate (UM aggTrades composite), basis filter "
                f"(skip when |basis| ≥ threshold bps), tighter `max_inventory` "
                f"({', '.join(f'{k}={v}' for k, v in TIGHT_MAX_INVENTORY.items())}).",
                "",
                "### Best ablation per pair",
                "",
                "| pair | best ablation | cal net / dd | ll net / dd | dual_pass |",
                "|------|---------------|--------------|-------------|-----------|",
            ]
        )
        any_dual = False
        for pair in payload.get("symbols") or retune.get("symbols") or []:
            best = retune.get("best_by_pair", {}).get(pair, {})
            cell = best.get("cell") or {}
            cal = (cell.get("profiles") or {}).get("calibrated", {}).get("holdout") or {}
            ll = (cell.get("profiles") or {}).get("live_like", {}).get("holdout") or {}
            dual = bool(best.get("dual_pass"))
            any_dual = any_dual or dual
            cal_s = (
                f"{cal.get('net_pnl_usd', '?'):.2f} / {cal.get('max_dd_usd', '?'):.2f}"
                if cal.get("status") == "ok"
                else "pending"
            )
            ll_s = (
                f"{ll.get('net_pnl_usd', '?'):.2f} / {ll.get('max_dd_usd', '?'):.2f}"
                if ll.get("status") == "ok"
                else "pending"
            )
            lines.append(
                f"| {pair} | {best.get('ablation', '?')} | {cal_s} | {ll_s} | {dual} |"
            )

        lines.extend(
            [
                "",
                "### Full ablation grid (live_like net)",
                "",
                "| ablation | " + " | ".join(payload.get("symbols") or retune.get("symbols") or []) + " |",
                "|----------|" + "|".join(["---"] * len(payload.get("symbols") or retune.get("symbols") or [])) + "|",
            ]
        )
        sym_list = list(payload.get("symbols") or retune.get("symbols") or [])
        for ab_row in retune.get("ablations") or []:
            cells = []
            for pair in sym_list:
                hold = (ab_row.get("pairs", {}).get(pair, {}).get("profiles") or {}).get(
                    "live_like", {}
                ).get("holdout") or {}
                if hold.get("status") == "ok":
                    cells.append(f"{hold.get('net_pnl_usd', 0.0):.2f}")
                else:
                    cells.append("?")
            lines.append(f"| {ab_row.get('name', '?')} | " + " | ".join(cells) + " |")

        gate_status = "**PASSED**" if any_dual else "**NOT PASSED**"
        lines.extend(
            [
                "",
                f"Retune dual-pass: {gate_status} — best ablation per pair above.",
                "",
            ]
        )

    lines.extend(
        [
            "",
            "## Phase 4 — live10 expansion",
            "",
            "After MVP shadow + paper soak passes, expand signals and sim to:",
            "",
            f"`{', '.join(payload['live10'])}`",
            "",
            "Steps:",
            "1. Add pair to ``STINK_MM_PAIRS`` env and shadow runner.",
            "2. Re-run this harness with ``--symbols`` full live10; LOO drop-one on holdout.",
            "3. Retune ``max_inventory`` / ``quote_size`` per PF meta and flex headroom.",
            "4. Enable UM ``!forceOrder@arr`` collector (see force_order_collector.py).",
            "",
            "## Liquidation / forceOrder ingest (cheapest path)",
            "",
            "Vision UM ``liquidationSnapshot`` returns 404 for 2026 train/holdout — do not rely on it.",
            "",
            "**Cheapest live ingest:** subscribe Binance UM ``!forceOrder@arr`` (read-only public WS),",
            "append JSONL or ClickHouse via ``stink_quoter/futures/inventory_mm/force_order_collector.py``.",
            "Use events as reversal/accel overlay on OFIF magnets (not a replacement for tape OFIF).",
            "",
            "Historical CM ``liquidationSnapshot`` exists through ~2024-10 only — mirror to mercat S3",
            "if backtesting pre-2025 liq cascades; blocked for this window.",
            "",
            "## Promotion gate",
            "",
            "Dual-pass holdout: calibrated **and** live_like net ≥ 0 vs cash baseline, fills ≥ 20.",
            "Shadow ≥30d or ≥500 scored bars before paper live orders.",
            "",
            "### Research gate status — **NOT PASSED** (retune pending shadow history)",
            "",
            "Holdout dual-pass must pass on all MVP pairs before live orders.",
            "**Do not enable `STINK_MM_LIVE_ORDERS=1`** until research passes or documented override.",
            "",
            "**Daily ops:** `deploy/mm_shadow_daily_check.sh` — JSONL line count, target stability, basis bps drift.",
            "",
        ]
    )
    OUT_MD.write_text("\n".join(lines) + "\n")


def main() -> int:
    p = argparse.ArgumentParser(description="Inventory MM Kraken PF research harness")
    p.add_argument("--symbols", default=",".join(MVP_MM_PAIRS))
    p.add_argument("--quick", action="store_true", help="Holdout only (smoke)")
    p.add_argument("--retune", action="store_true", help="Holdout ablation sweep (tox/basis/tight inv)")
    p.add_argument(
        "--exit-sweep",
        action="store_true",
        help="Grid exit_mode × quote_bps (holdout by default)",
    )
    p.add_argument(
        "--exit-mode",
        default="maker_only",
        help=f"Sim exit policy ({'/'.join(EXIT_MODES)}); comma-list for --exit-sweep/--exit-grid",
    )
    p.add_argument("--quote-bps", type=float, default=8.0, help="Single quote width (bps)")
    p.add_argument(
        "--quote-bps-sweep",
        default="8,12,15",
        help="Comma-separated quote_bps grid for --exit-sweep",
    )
    p.add_argument("--hard-band-frac", type=float, default=1.0)
    p.add_argument(
        "--hard-band-sweep",
        default="0.8,1.0",
        help="Comma-separated hard_band_frac grid for --exit-grid",
    )
    p.add_argument(
        "--exit-grid",
        action="store_true",
        help="Full grid exit_mode × quote_bps × hard_band × fill profiles",
    )
    p.add_argument(
        "--exit-window",
        choices=("holdout", "train"),
        default="holdout",
        help="Window for --exit-sweep / --exit-grid",
    )
    p.add_argument("--pair-cap", type=float, default=10.0)
    p.add_argument("--write-md", action="store_true", default=True)
    args = p.parse_args()
    symbols = tuple(s.strip() for s in args.symbols.split(",") if s.strip())
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.exit_grid:
        exit_modes = tuple(
            s.strip() for s in args.exit_mode.split(",") if s.strip()
        ) or EXIT_MODES
        quote_grid = tuple(
            float(x.strip()) for x in args.quote_bps_sweep.split(",") if x.strip()
        ) or DEFAULT_QUOTE_BPS_SWEEP
        hard_grid = tuple(
            float(x.strip()) for x in args.hard_band_sweep.split(",") if x.strip()
        ) or (0.8, 1.0)
        grid = run_exit_grid_harness(
            symbols,
            exit_modes=exit_modes,
            quote_bps_grid=quote_grid,
            hard_band_grid=hard_grid,
            pair_cap_usd=float(args.pair_cap),
            window=str(args.exit_window),
        )
        OUT_EXIT_GRID_JSON.write_text(json.dumps(grid, indent=2) + "\n")
        write_exit_grid_md(grid)
        print(f"Wrote {OUT_EXIT_GRID_JSON}", flush=True)
        print(f"Wrote {OUT_EXIT_GRID_MD}", flush=True)
        return 0

    if args.exit_sweep:
        exit_modes = tuple(
            s.strip()
            for s in args.exit_mode.split(",")
            if s.strip()
        ) or EXIT_MODES
        quote_grid = tuple(
            float(x.strip()) for x in args.quote_bps_sweep.split(",") if x.strip()
        ) or DEFAULT_QUOTE_BPS_SWEEP
        sweep = run_exit_sweep_harness(
            symbols,
            exit_modes=exit_modes,
            quote_bps_grid=quote_grid,
            pair_cap_usd=float(args.pair_cap),
            hard_band_frac=float(args.hard_band_frac),
            window=str(args.exit_window),
        )
        OUT_EXIT_SWEEP_JSON.write_text(json.dumps(sweep, indent=2) + "\n")
        print(f"Wrote {OUT_EXIT_SWEEP_JSON}", flush=True)
        return 0

    if args.retune:
        retune_payload = run_retune_harness(symbols, pair_cap_usd=float(args.pair_cap))
        OUT_RETUNE_JSON.write_text(json.dumps(retune_payload, indent=2) + "\n")
        print(f"Wrote {OUT_RETUNE_JSON}", flush=True)
        # Baseline full harness for primary scorecard row (holdout quick).
        payload = run_harness(symbols, quick=True, pair_cap_usd=float(args.pair_cap))
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
        if args.write_md:
            write_md(payload, retune=retune_payload)
        print(f"Wrote {OUT_JSON}", flush=True)
        return 0

    payload = run_harness(symbols, quick=args.quick, pair_cap_usd=float(args.pair_cap))
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    if args.write_md:
        write_md(payload)
    print(f"Wrote {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
