"""Tests for rolling/composite profiles, aggressor validation, depth features."""

from __future__ import annotations

import numpy as np

from mm_prof.flow.aggressor import (
    agreement_rate,
    classify_trades,
    tick_rule_sides,
    validate_aggressor,
)
from mm_prof.flow.depth import asof_depth_imbalance, build_depth_features
from mm_prof.flow.footprint import DEFAULT_TICK_SIZES
from mm_prof.materialize import default_bar_specs
from mm_prof.profile.va import profile_histogram_from_trades, session_metrics_from_trades
from mm_prof.profile.windows import (
    annotate_session_histograms,
    build_composite_profiles,
    build_rolling_profiles,
    merge_session_histograms,
)


def _classified(n: int = 200) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    ts0 = 1_720_000_000_000_000  # fixed epoch us
    ts = ts0 + np.arange(n, dtype=np.int64) * 60_000_000  # 1/min
    price = 100.0 + np.cumsum(rng.normal(0, 0.05, size=n))
    qty = rng.uniform(0.1, 2.0, size=n)
    ibm = rng.random(n) > 0.45
    return classify_trades(
        {
            "symbol": np.full(n, "BTCUSDT", dtype=object),
            "trade_id": np.arange(n, dtype=np.int64),
            "ts": ts,
            "price": price.astype(np.float64),
            "quantity": qty.astype(np.float64),
            "is_buyer_maker": ibm.astype(np.bool_),
            "first_trade_id": np.arange(n, dtype=np.int64),
            "last_trade_id": np.arange(n, dtype=np.int64),
            "market": np.full(n, "um", dtype=object),
        }
    )


def test_tick_rule_and_agreement() -> None:
    prices = np.array([100.0, 100.1, 100.1, 99.9, 99.8], dtype=np.float64)
    tick = tick_rule_sides(prices)
    assert list(tick) == [0, 1, 1, -1, -1]
    flag = np.array([1, 1, -1, -1, -1], dtype=np.int8)
    stats = agreement_rate(flag, tick)
    assert stats["n_comparable"] == 4
    assert 0.0 <= stats["agree"] <= 1.0


def test_validate_aggressor_report_keys() -> None:
    c = _classified(50)
    report = validate_aggressor(c)
    assert "flag_vs_tick" in report
    assert "trust_exchange_flag_for_production" in report
    assert report["production_classification_source"] in {
        "exchange_flag",
        "tick_rule_recommended",
    }


def test_depth_features_imbalance() -> None:
    # One snapshot: bid-heavy near band
    book = {
        "symbol": np.array(["BTCUSDT"] * 4, dtype=object),
        "ts": np.array([100, 100, 100, 100], dtype=np.int64),
        "percentage": np.array([-0.5, -2.0, 0.5, 2.0], dtype=np.float64),
        "depth": np.ones(4, dtype=np.float64),
        "notional": np.array([10.0, 1.0, 2.0, 1.0], dtype=np.float64),
    }
    feat = build_depth_features(book, symbol="BTCUSDT", near_band_pct=1.0)
    assert feat["ts"].shape[0] == 1
    assert feat["bid_near"][0] == 10.0
    assert feat["ask_near"][0] == 2.0
    assert feat["imbalance_near"][0] > 0
    joined = asof_depth_imbalance(feat, np.array([50, 100, 200], dtype=np.int64))
    assert np.isnan(joined[0])
    assert np.isfinite(joined[1])


def test_rolling_and_composite_profiles() -> None:
    c = _classified(400)  # ~6.6h at 1/min — enough for 4h lookback
    hist, metrics = build_rolling_profiles(c, symbol="BTCUSDT")
    assert metrics["profile_id"].shape[0] >= 1
    assert set(np.unique(metrics["window_type"].astype(str))) == {"rolling"}

    # Build two fake sessions for composite
    ts = c["ts"]
    mid = int(ts[ts.shape[0] // 2])
    s1 = session_metrics_from_trades(
        c,
        symbol="BTCUSDT",
        session_id="Asia:t0",
        session_name="Asia",
        session_start=int(ts[0]),
        session_end=mid,
    )
    s2 = session_metrics_from_trades(
        c,
        symbol="BTCUSDT",
        session_id="London:t1",
        session_name="London",
        session_start=mid,
        session_end=int(ts[-1]) + 1,
    )
    sessions = {k: np.concatenate([s1[k], s2[k]]) for k in s1}
    h1 = annotate_session_histograms(
        profile_histogram_from_trades(
            c,
            symbol="BTCUSDT",
            profile_id="Asia:t0",
            profile_start=int(ts[0]),
            profile_end=mid,
        )
    )
    h2 = annotate_session_histograms(
        profile_histogram_from_trades(
            c,
            symbol="BTCUSDT",
            profile_id="London:t1",
            profile_start=mid,
            profile_end=int(ts[-1]) + 1,
        )
    )
    sess_hist = {k: np.concatenate([h1[k], h2[k]]) for k in h1}
    ch, cm = build_composite_profiles(sessions, sess_hist, symbol="BTCUSDT")
    assert cm["profile_id"].shape[0] >= 1
    assert "composite" in set(cm["window_type"].astype(str))


def test_merge_histograms_sums_volume() -> None:
    p = [np.array([1.0, 2.0]), np.array([2.0, 3.0])]
    v = [np.array([10.0, 5.0]), np.array([7.0, 1.0])]
    hp, hv = merge_session_histograms(p, v)
    assert list(hp) == [1.0, 2.0, 3.0]
    assert list(hv) == [10.0, 12.0, 1.0]


def test_full_bar_grid_includes_roadmap_ticks() -> None:
    specs = default_bar_specs()
    ticks = {(s.bar_type, s.label()) for s in specs if s.bar_type == "tick"}
    for size in DEFAULT_TICK_SIZES:
        assert ("tick", str(size)) in ticks
    types = {s.bar_type for s in specs}
    assert types == {"tick", "volume", "dollar", "time"}
    assert len(specs) >= 16
