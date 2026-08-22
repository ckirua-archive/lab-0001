"""Wick-tip L1 distances track candle magnitude, not fixed 50/150."""

from __future__ import annotations

from kraken_mm.strategy.engine import EngineConfig, MarketMakerEngine
from kraken_mm.strategy.instruments import InstrumentSpec
from kraken_mm.research.run_stink_wick_sim import Bar, clamp_bps, replay
from kraken_mm.strategy.wick_quote import (
    Candle,
    attach_stink_prices,
    compute_wick_levels,
    parse_candles,
    wick_metrics,
)


def test_parse_and_metrics_use_wick_not_thousands():
    payload = {
        "candles": [
            {"time": 1, "open": "100", "high": "100.5", "low": "99.6", "close": "100.1", "volume": "1"},
            {"time": 2, "open": "100.1", "high": "100.4", "low": "99.8", "close": "100.0", "volume": "1"},
            {"time": 3, "open": "100.0", "high": "100.2", "low": "99.9", "close": "100.1", "volume": "1"},
        ]
    }
    candles = parse_candles(payload)
    high, low, upper, lower, rng, n = wick_metrics(candles, lookback=3)
    assert n == 3
    assert 99.5 < low <= 99.6 + 1e-9
    assert 100.5 - 1e-9 <= high < 100.6
    assert upper < 80.0
    assert lower < 80.0
    assert rng < 150.0


def test_attach_stink_outside_l0():
    wick = compute_wick_levels(
        "PF_XBTUSD",
        mid=100.0,
        candles=[
            Candle(1, 100.0, 100.5, 99.5, 100.0),
            Candle(2, 100.0, 100.4, 99.6, 100.0),
        ],
    )
    assert wick is not None
    bid, ask = attach_stink_prices(
        mid=100.0, l0_bid=99.96, l0_ask=100.04, wick=wick, tick=0.01, min_bps=8.0
    )
    assert bid is not None and bid <= 99.5 + 1e-9
    assert ask is not None and ask >= 100.5 - 1e-9


def test_engine_l1_wick_not_fixed_grid():
    mid = 77_400.0
    # ~20bps envelope
    high = mid * (1.0 + 20e-4)
    low = mid * (1.0 - 15e-4)
    eng = MarketMakerEngine(
        EngineConfig(
            quote_model="join_as",
            max_layers=2,
            maker_fee_bps=2.0,
            fee_buffer_bps=2.0,
            clip_coin=0.0001,
            max_position_coin=0.001,
            max_net_delta_coin=0.001,
            pct_lim_long=2.0,
            pct_lim_short=2.0,
            max_book_spread_bps=55.0,
        )
    )
    intent = eng.compute_quotes(
        InstrumentSpec("PF_XBTUSD", "XBT", "perp", tick_size=1.0),
        bid=mid - 1.0,
        ask=mid + 1.0,
        spot=mid,
        position_size=0.0,
        n_instruments=1,
        portfolio_net_delta=0.0,
        equity_coin=0.01,
        stink_bid_px=low,
        stink_ask_px=high,
    )
    assert len(intent.bids) == 2 and len(intent.asks) == 2
    assert intent.bids[0].price <= mid - 1.0 + 1e-9 or abs(intent.bids[0].price - (mid - mid * 4e-4)) < 2
    ask_l1_bps = (intent.asks[1].price - mid) / mid * 1e4
    bid_l1_bps = (mid - intent.bids[1].price) / mid * 1e4
    assert 10.0 <= ask_l1_bps <= 40.0
    assert 10.0 <= bid_l1_bps <= 40.0
    assert ask_l1_bps < 100.0


def test_research_clamps_are_wide_not_ultra_wide():
    assert clamp_bps(3.0, 8.0, 80.0) == 8.0
    assert clamp_bps(24.0, 8.0, 80.0) == 24.0
    assert clamp_bps(150.0, 8.0, 80.0) == 80.0


def test_research_replay_uses_structure_and_clamps():
    bars = [Bar(i, 100.0, 100.02, 99.98, 100.0) for i in range(20)]
    bars.extend(
        Bar(i, 100.0, 100.5, 99.5, 100.0)
        for i in range(20, 40)
    )
    metrics, events = replay(
        bars,
        lookback=10,
        minimum_bps=8.0,
        maximum_bps=20.0,
        maker_fee_bps=2.0,
    )
    assert metrics["bars"] == 30
    assert metrics["clamps_bps"] == {"min": 8.0, "max": 20.0}
    assert metrics["clamp_activation"]["min_count"] > 0
    assert metrics["clamp_activation"]["max_count"] > 0
    assert all(8.0 <= row["bid_bps"] <= 20.0 for row in events)
    assert all(8.0 <= row["ask_bps"] <= 20.0 for row in events)
