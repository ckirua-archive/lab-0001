"""Unit tests for 1m WS bar aggregation (no live network)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.live.market import OhlcBar, TradeTick
from stink_quoter.live.ws_bars import MinuteBarStore, minute_floor


def test_minute_floor():
    t0 = 1_700_000_040  # divisible by 60
    assert t0 % 60 == 0
    assert minute_floor(t0 + 21) == t0


def test_ohlc_update_then_close_on_next_interval():
    store = MinuteBarStore(max_bars=10)
    t0 = 1_700_000_040
    assert store.apply_ohlc(
        OhlcBar(ts=t0, open=100.0, high=101.0, low=99.0, close=100.5, volume=10.0, n_trades=3),
        now=float(t0 + 10),
    )
    assert store.current is not None
    assert store.current.close == 100.5
    assert store.closed == []

    # Same minute update refreshes in-progress
    store.apply_ohlc(
        OhlcBar(ts=t0, open=100.0, high=102.0, low=99.0, close=101.0, volume=12.0, n_trades=4),
        now=float(t0 + 40),
    )
    assert store.current is not None
    assert store.current.high == 102.0
    assert len(store.closed) == 0

    # Next minute closes prior bar
    t1 = t0 + 60
    store.apply_ohlc(
        OhlcBar(ts=t1, open=101.0, high=101.5, low=100.8, close=101.2, volume=1.0, n_trades=1),
        now=float(t1 + 1),
    )
    assert len(store.closed) == 1
    assert store.closed[0].ts == t0
    assert store.closed[0].close == 101.0
    assert store.current is not None
    assert store.current.ts == t1
    bars = store.bars()
    assert [b.ts for b in bars] == [t0, t1]


def test_trade_aggregation_builds_and_closes_bar():
    store = MinuteBarStore()
    t0 = 1_700_000_040
    store.apply_trade(
        TradeTick(price=50.0, volume=1.0, ts=float(t0 + 5), side="b"),
        now=float(t0 + 5),
    )
    store.apply_trade(
        TradeTick(price=51.0, volume=2.0, ts=float(t0 + 20), side="s"),
        now=float(t0 + 20),
    )
    assert store.current is not None
    assert store.current.open == 50.0
    assert store.current.high == 51.0
    assert store.current.low == 50.0
    assert store.current.close == 51.0
    assert store.current.volume == 3.0
    assert store.current.n_trades == 2

    store.apply_trade(
        TradeTick(price=52.0, volume=1.0, ts=float(t0 + 65), side="b"),
        now=float(t0 + 65),
    )
    assert len(store.closed) == 1
    assert store.closed[0].close == 51.0
    assert store.current is not None
    assert store.current.ts == t0 + 60


def test_finalize_to_closes_stale_current():
    store = MinuteBarStore()
    t0 = 1_700_000_040
    store.apply_ohlc(
        OhlcBar(ts=t0, open=1.0, high=1.0, low=1.0, close=1.0, volume=1.0, n_trades=1),
        now=float(t0 + 1),
    )
    assert store.finalize_to(float(t0 + 30)) is False
    assert store.finalize_to(float(t0 + 60)) is True
    assert store.current is None
    assert len(store.closed) == 1


def test_roll_empty_to_carries_flat_bars_across_quiet_minutes():
    """No trades for 3+ minutes: empty rolls keep bar clock near wall time."""
    store = MinuteBarStore()
    t0 = 1_700_000_040
    store.apply_ohlc(
        OhlcBar(ts=t0, open=10.0, high=11.0, low=9.0, close=10.5, volume=2.0, n_trades=3),
        now=float(t0 + 10),
    )
    # Wall clock 3m20s later with no trades.
    now = float(t0 + 60 * 3 + 20)
    stepped = store.roll_empty_to(now)
    assert stepped == 3
    assert store.current is not None
    assert store.current.ts == t0 + 180
    assert store.current.open == 10.5
    assert store.current.close == 10.5
    assert store.current.volume == 0.0
    assert store.current.n_trades == 0
    assert len(store.closed) == 3
    assert store.closed[-1].ts == t0 + 120
    assert store.closed[-1].close == 10.5
    assert store.bar_clock_lag_s(now) == 0.0


def test_roll_empty_to_caps_huge_gaps():
    store = MinuteBarStore()
    t0 = 1_700_000_040
    store.apply_ohlc(
        OhlcBar(ts=t0, open=1.0, high=1.0, low=1.0, close=1.0, volume=1.0, n_trades=1),
        now=float(t0 + 1),
    )
    now = float(t0 + 60 * 60)  # one hour later
    assert store.roll_empty_to(now, max_steps=5) == 5
    assert store.bar_clock_lag_s(now) == float(60 * 55)
    # Remaining lag is still far beyond a 120s bar-clock allowance.
    assert store.bar_clock_lag_s(now) > 120.0
