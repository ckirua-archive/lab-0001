"""Leakage / causality unit tests for the ridge feature panel."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "research"))

from causal_ridge_panel import (  # noqa: E402
    asof_join,
    assert_no_timestamp_inversion,
    assign_split,
    boundary_purge_mask,
    build_causal_panel,
    forward_mid_return_bps,
    reject_stale_binance,
)


def test_asof_join_last_at_or_before() -> None:
    ref_ts = np.array([1000, 2000, 3000], dtype=np.int64)
    ref_v = np.array([10.0, 20.0, 30.0])
    q = np.array([999, 1000, 2500, 5000], dtype=np.int64)
    vals, ages = asof_join(q, ref_ts, ref_v)
    assert math.isnan(vals[0])
    assert ages[0] == math.inf
    assert vals[1] == 10.0
    assert ages[1] == 0.0
    assert vals[2] == 20.0
    assert abs(ages[2] - 0.5) < 1e-12
    assert vals[3] == 30.0


def test_binance_max_age_rejection() -> None:
    mid = np.array([100.0, 101.0, 102.0, np.nan])
    age = np.array([0.0, 4.9, 5.01, 0.0])
    clean, stale = reject_stale_binance(mid, age, max_age_s=5.0)
    assert clean[0] == 100.0 and stale[0] == 0.0
    assert clean[1] == 101.0 and stale[1] == 0.0
    assert math.isnan(clean[2]) and stale[2] == 1.0
    assert math.isnan(clean[3]) and stale[3] == 1.0


def test_boundary_purge_drops_near_and_crossing() -> None:
    b = 1_000.0
    # Crossing label, label-near-boundary, far after, feature-near-boundary
    ft = np.array([b - 2.0, b - 10.0, b + 10.0, b - 1.0])
    lt = np.array([b + 3.0, b - 5.0, b + 15.0, b - 1.0 + 0.5])
    keep = boundary_purge_mask(ft, lt, boundaries_s=(b,), purge_s=6.0)
    # idx0 crosses; idx1 label within 6s of b; idx2 kept; idx3 feature within 6s
    assert keep.tolist() == [False, False, True, False]


def test_no_feature_label_timestamp_inversion() -> None:
    assert_no_timestamp_inversion([1.0, 2.0], [1.0, 3.0])
    with pytest.raises(AssertionError):
        assert_no_timestamp_inversion([1.0, 5.0], [2.0, 4.0])


def test_forward_return_and_panel_causal_timestamps() -> None:
    # Synthetic 10s of rising mid at 200ms stride.
    ts = np.arange(0, 10_000, 200, dtype=np.int64)
    mid = 50_000.0 * (1.0 + np.arange(len(ts)) * 1e-6)
    books = pd.DataFrame(
        {
            "ts_ms": ts,
            "instrument": "BTC-PERPETUAL",
            "bid": mid - 0.5,
            "ask": mid + 0.5,
            "bid_sz": np.full(len(ts), 2.0),
            "ask_sz": np.full(len(ts), 1.0),
            "mid": mid,
        }
    )
    trades = pd.DataFrame(
        {
            "ts_ms": ts[::5],
            "instrument": "BTC-PERPETUAL",
            "price": mid[::5],
            "size": np.ones(len(ts[::5])),
            "side": ["buy" if i % 2 == 0 else "sell" for i in range(len(ts[::5]))],
        }
    )
    bn = pd.DataFrame({"ts_ms": ts, "mid": mid * 1.0001})
    # Disable plan splits so synthetic epoch timestamps are kept.
    panel = build_causal_panel(
        books,
        trades,
        bn,
        decision_stride_ms=1000,
        apply_splits=False,
        purge_s=0.0,
    )
    assert len(panel) > 0
    assert (panel["label_ts_1s_ms"] >= panel["feature_ts_ms"]).all()
    assert (panel["label_ts_5s_ms"] >= panel["feature_ts_ms"]).all()
    assert (panel["label_ts_1s_ms"] - panel["feature_ts_ms"] == 1000).all()
    assert (panel["label_ts_5s_ms"] - panel["feature_ts_ms"] == 5000).all()
    # Stale Binance: age 0 on aligned tape → not stale.
    assert (panel["binance_stale"] == 0.0).all()
    # Forward labels finite for interior rows.
    assert panel["y_ret_1s_bps"].notna().any()


def test_assign_split_plan_windows() -> None:
    from causal_ridge_panel import TRAIN_END, VAL_START, HOLDOUT_START, TAPE_START

    assert assign_split(TAPE_START.timestamp()) == "train"
    assert assign_split(TRAIN_END.timestamp()) == "train"
    assert assign_split(VAL_START.timestamp()) == "validation"
    assert assign_split(HOLDOUT_START.timestamp()) == "holdout"


def test_forward_mid_return_uses_past_mid_only() -> None:
    mid_ts = np.array([0, 1000, 2000, 3000], dtype=np.int64)
    mid = np.array([100.0, 101.0, 102.0, 103.0])
    feat = np.array([1000], dtype=np.int64)
    ret, lab = forward_mid_return_bps(mid_ts, mid, feat, horizon_s=1.0)
    # 1s forward from t=1000 → mid at 2000: 102/101 - 1
    assert abs(ret[0] - ((102.0 / 101.0 - 1.0) / 1e-4)) < 1e-6
    assert int(lab[0]) == 2000
