from __future__ import annotations

import numpy as np

from stink_quoter.futures.binance_depth import (
    BandDepth,
    DepthLadderPolicy,
    asof_feature_row,
    compute_depth_features,
)
from stink_quoter.futures.binance_toxicity import (
    LiveTradeToxicity,
    build_trade_toxicity,
    side_aligned_toxicity,
)


def _book() -> BandDepth:
    ts = np.asarray([1_000, 2_000, 3_000], dtype=np.int64)
    bands = np.asarray([1.0, 2.0, 3.0])
    bid = np.asarray([[100, 150, 180], [90, 130, 160], [120, 180, 240]], dtype=float)
    ask = np.asarray([[80, 140, 170], [100, 160, 200], [80, 120, 150]], dtype=float)
    return BandDepth("TEST", ts, bands, bid, ask, bid, ask)


def test_depth_features_are_causal_and_stale_fail_closed() -> None:
    features = compute_depth_features(_book())
    row = asof_feature_row(features, 2_500, max_staleness_ms=1_000)
    assert row["valid"]
    assert row["timestamp_ms"] == 2_000
    assert row["weighted_imbalance"] < 0
    assert not asof_feature_row(features, 4_500, max_staleness_ms=1_000)["valid"]


def test_depth_policy_only_returns_skip_half_full() -> None:
    policy = DepthLadderPolicy(
        score_weights={"weighted_imbalance": 1.0},
        center={"weighted_imbalance": 0.0},
        scale={"weighted_imbalance": 1.0},
        skip_below=-0.1,
        full_above=0.1,
    )
    assert policy.multiplier({"valid": False}, "long") == 0.0
    assert policy.multiplier({"valid": True, "weighted_imbalance": 0.0}, "long") == 0.5
    assert policy.multiplier({"valid": True, "weighted_imbalance": 0.2}, "long") == 1.0


def test_online_trade_features_match_batch() -> None:
    ts = np.asarray([1_000, 2_000, 3_000, 4_000], dtype=np.int64)
    px = np.asarray([100.0, 100.1, 100.2, 100.3])
    qty = np.asarray([1.0, 2.0, 1.5, 3.0])
    maker = np.asarray([True, False, False, False])
    batch = build_trade_toxicity(
        transact_time_ms=ts,
        price=px,
        quantity=qty,
        is_buyer_maker=maker,
        decision_time_ms=np.asarray([4_000], dtype=np.int64),
    ).asof(4_000)
    online = LiveTradeToxicity()
    for row in zip(ts, px, qty, maker):
        online.on_agg_trade(
            transact_time_ms=int(row[0]),
            price=float(row[1]),
            quantity=float(row[2]),
            is_buyer_maker=bool(row[3]),
        )
    live = online.snapshot(4_000)
    for name in (
        "signed_notional_60",
        "trade_intensity",
        "large_trade_share",
        "side_run",
        "realized_vol_bps",
    ):
        assert np.isclose(batch[name], live[name])


def test_side_alignment_marks_directional_continuation_adverse() -> None:
    row = {"signed_notional_60": 0.5, "binance_lead_bps": 2.0}
    long = side_aligned_toxicity(row, "long")
    short = side_aligned_toxicity(row, "short")
    assert long["signed_notional_60"] == -0.5
    assert short["signed_notional_60"] == 0.5

