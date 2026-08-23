#!/usr/bin/env python3
"""Quick holdout bench: flow_ema vs HMA slope vs VWAP deviation for inventory MM.

Offline only — does not touch live MM. Compares momentum substitutes by
swapping the ``flow_ema`` channel in ``generate_inventory_targets`` (research
only; live runner unchanged).
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

RESEARCH = Path(__file__).resolve().parent
ROOT = RESEARCH.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for _k, _v in (
    ("S3_URL", "http://localhost"),
    ("S3_REGION", "us-east-1"),
    ("S3_ACCESS_KEY", "local"),
    ("S3_SECRET_KEY", "local"),
):
    os.environ.setdefault(_k, _v)

from stink_quoter.futures.data import load_pf_dense_bars
from stink_quoter.futures.inventory_mm.signals import (
    InventoryFeatures,
    build_features_from_ohlcv,
    generate_inventory_targets,
)
from stink_quoter.futures.inventory_mm.sim import InventorySimConfig, run_inventory_rebalance_sim

import futures_research_loop as harness

TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END
PAIR = "PF_XBTUSD"
FILL_PROFILES = ("calibrated", "live_like")


def _with_flow_signal(feats: InventoryFeatures, signal: np.ndarray) -> InventoryFeatures:
    """Research helper: override flow_ema while keeping other features intact."""
    return replace(feats, flow_ema=np.asarray(signal, dtype=np.float64))


def _normalize_hma(hma_slope_bps: np.ndarray, *, scale_bps: float = 2.0) -> np.ndarray:
    """Trend-following: positive slope → long bias (same sign as flow_ema)."""
    return np.clip(hma_slope_bps / max(scale_bps, 1e-9), -1.0, 1.0)


def _normalize_vwap(vwap_dev_bps: np.ndarray, *, scale_bps: float = 20.0) -> np.ndarray:
    """Mean-reversion: below VWAP → long bias (invert deviation)."""
    return np.clip(-vwap_dev_bps / max(scale_bps, 1e-9), -1.0, 1.0)


def run_variant(
    feats: InventoryFeatures,
    *,
    label: str,
    signal: np.ndarray,
    bars,
    fill_profile: str,
) -> dict:
    patched = _with_flow_signal(feats, signal)
    targets = generate_inventory_targets(patched)
    sim = run_inventory_rebalance_sim(
        bars,
        targets,
        config=InventorySimConfig(pair_cap_usd=10.0),
        profile=fill_profile,
    )
    s = sim.summary()
    return {
        "label": label,
        "fill_profile": fill_profile,
        "net_pnl_usd": float(s["net_pnl_usd"]),
        "max_dd_usd": float(s["max_dd_usd"]),
        "fills": int(s["fills"]),
        "turnover_usd": float(s.get("turnover_usd") or 0.0),
    }


def main() -> None:
    dense, _ = load_pf_dense_bars(PAIR, start=TRAIN_END, end=HOLDOUT_END)
    print(f"=== {PAIR} holdout {TRAIN_END} → {HOLDOUT_END} ({len(dense)} bars) ===")
    feats = build_features_from_ohlcv(
        open_=dense.open,
        high=dense.high,
        low=dense.low,
        close=dense.close,
        volume=dense.volume,
        buy_vol=dense.buy_vol,
        sell_vol=dense.sell_vol,
    )

    variants = {
        "flow_ema_baseline": feats.flow_ema,
        "hma_slope_trend": _normalize_hma(feats.hma_slope_bps, scale_bps=2.0),
        "vwap_dev_meanrev": _normalize_vwap(feats.vwap_dev_bps, scale_bps=20.0),
        "combo_hma_vwap": 0.5 * _normalize_hma(feats.hma_slope_bps)
        + 0.5 * _normalize_vwap(feats.vwap_dev_bps),
    }

    rows: list[dict] = []
    for label, signal in variants.items():
        for fp in FILL_PROFILES:
            row = run_variant(feats, label=label, signal=signal, bars=dense, fill_profile=fp)
            rows.append(row)
            print(
                f"  {label:22s} {fp:12s} net={row['net_pnl_usd']:8.2f} "
                f"dd={row['max_dd_usd']:7.2f} fills={row['fills']:4d}",
                flush=True,
            )

    base = next(r for r in rows if r["label"] == "flow_ema_baseline" and r["fill_profile"] == "live_like")
    print("\n=== Δ vs flow_ema baseline (live_like) ===")
    for label in ("hma_slope_trend", "vwap_dev_meanrev", "combo_hma_vwap"):
        row = next(r for r in rows if r["label"] == label and r["fill_profile"] == "live_like")
        print(
            f"  {label:22s} Δnet={row['net_pnl_usd'] - base['net_pnl_usd']:+.2f} "
            f"Δdd={row['max_dd_usd'] - base['max_dd_usd']:+.2f} "
            f"fills={row['fills']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
