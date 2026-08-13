"""Unit tests for Binance Vision tick-bar profile (numba)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.data.binance_vision import AggTrades
from stink_quoter.strategy.market_profile import mp_arm_ok
from stink_quoter.strategy.tickbar_profile import (
    build_tick_bars,
    compute_tickbar_market_profile,
    map_profile_asof,
)


def _synth_trades(n: int = 3000, *, seed: int = 0) -> AggTrades:
    rng = np.random.default_rng(seed)
    t0_ms = 1_767_225_600_000
    price = 100_000.0 + np.cumsum(rng.normal(0, 5, size=n))
    qty = rng.uniform(0.001, 0.05, size=n)
    ts = t0_ms + np.arange(n, dtype=np.int64) * 50  # ~50ms prints
    ibm = rng.random(n) < 0.48
    return AggTrades(
        symbol="BTCUSDT",
        agg_trade_id=np.arange(n, dtype=np.int64),
        price=price.astype(np.float64),
        quantity=qty.astype(np.float64),
        transact_time_ms=ts,
        is_buyer_maker=ibm.astype(np.bool_),
    )


def test_tick_bars_count_and_delta():
    tr = _synth_trades(3050)
    tb = build_tick_bars(tr, 300)
    assert len(tb) == 10
    assert int(tb.n_trades[0]) == 300
    assert np.allclose(tb.delta, tb.buy_vol - tb.sell_vol)
    assert np.allclose(tb.cum_delta, np.cumsum(tb.delta))
    assert np.all(tb.end_ts >= tb.start_ts)


def test_asof_causality():
    tr = _synth_trades(6000)
    tb = build_tick_bars(tr, 300)
    mp = compute_tickbar_market_profile(tb)
    # Decision exactly at a tick-bar end → that bar is visible.
    d0 = np.asarray([tb.end_ts[5]], dtype=np.float64)
    m0 = map_profile_asof(mp, tb.end_ts, d0)
    assert np.isfinite(m0.session_vwap[0])
    # Decision 1µs before bar 5 ends → only bar 4 visible for levels that
    # refresh on bar close; session_vwap still defined from earlier bars.
    d1 = np.asarray([tb.end_ts[5] - 1e-6], dtype=np.float64)
    m1 = map_profile_asof(mp, tb.end_ts, d1)
    # Mapped index should be bar 4's features.
    assert abs(float(m1.session_vwap[0]) - float(mp.session_vwap[4])) < 1e-9


def test_mp_arm_ok_on_mapped():
    tr = _synth_trades(9000)
    tb = build_tick_bars(tr, 300)
    mp = compute_tickbar_market_profile(tb)
    # Force outside VA for a synthetic check via known indices.
    j = int(np.argmax(np.abs(mp.va_pos)))
    if mp.va_pos[j] == -1:
        assert mp_arm_ok(mp, j, side="long", rule="outside_va")
    elif mp.va_pos[j] == 1:
        assert mp_arm_ok(mp, j, side="short", rule="outside_va")
