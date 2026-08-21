"""Unit tests for AS intensity width (fitted κ per bp)."""

from __future__ import annotations

import math

from kraken_mm.strategy.as_quote import (
    FITTED_KAPPA_PER_BP,
    intensity_half_spread_bps,
    join_half_spread_bps,
)
from kraken_mm.strategy.engine import EngineConfig, MarketMakerEngine
from kraken_mm.strategy.instruments import InstrumentSpec


def test_intensity_half_at_fitted_median():
    # Notebook: (1/γ) ln(1 + γ/κ) with γ=0.1, κ=0.17 → ~4.63 bps
    got = intensity_half_spread_bps(kappa=FITTED_KAPPA_PER_BP, gamma=0.1)
    expect = (1.0 / 0.1) * math.log1p(0.1 / 0.17)
    assert abs(got - expect) < 1e-9
    assert 4.5 < got < 4.8


def test_intensity_half_dead_kappa_is_tiny():
    # Old default κ=50 → ~0.02 bps (inert)
    got = intensity_half_spread_bps(kappa=50.0, gamma=0.1)
    assert got < 0.05


def test_intensity_half_kappa_nonpositive_is_zero():
    assert intensity_half_spread_bps(kappa=0.0, gamma=0.1) == 0.0
    assert intensity_half_spread_bps(kappa=-1.0, gamma=0.1) == 0.0


def test_join_half_kappa_width_floors_above_fee():
    # Fee floor 3, tight book → intensity ~4.63 wins when enabled
    half = join_half_spread_bps(
        fee_floor=3.0,
        book_spread_bps=0.2,
        join_buffer_bps=1.0,
        kappa=0.17,
        gamma=0.1,
        use_kappa_width=True,
    )
    expect = intensity_half_spread_bps(kappa=0.17, gamma=0.1)
    assert abs(half - expect) < 1e-9


def test_join_half_kappa_width_kill_switch():
    half = join_half_spread_bps(
        fee_floor=3.0,
        book_spread_bps=0.2,
        join_buffer_bps=1.0,
        kappa=0.17,
        gamma=0.1,
        use_kappa_width=False,
    )
    assert abs(half - 3.0) < 1e-9


def test_join_half_fee_floor_beats_weak_intensity():
    # κ=50 intensity ~0.02; fee floor 5 wins
    half = join_half_spread_bps(
        fee_floor=5.0,
        book_spread_bps=0.2,
        join_buffer_bps=1.0,
        kappa=50.0,
        gamma=0.1,
        use_kappa_width=True,
    )
    assert abs(half - 5.0) < 1e-9


def _perp() -> InstrumentSpec:
    return InstrumentSpec("PF_XBTUSD", "XBT", "perp", tick_size=1.0)


def test_engine_join_as_applies_kappa_width():
    eng = MarketMakerEngine(
        EngineConfig(
            quote_model="join_as",
            maker_fee_bps=2.0,
            fee_buffer_bps=1.0,  # floor=3
            book_join_buffer_bps=1.0,
            max_book_spread_bps=25.0,
            max_net_delta_coin=0.002,
            as_kappa=0.17,
            as_gamma=0.1,
            as_kappa_width=True,
        )
    )
    mid = 72_700.0
    intent = eng.compute_quotes(
        _perp(),
        bid=mid - 1.0,
        ask=mid + 1.0,
        spot=mid,
        position_size=0.0,
        n_instruments=1,
        portfolio_net_delta=0.0,
        equity_coin=0.001,
    )
    expect = intensity_half_spread_bps(kappa=0.17, gamma=0.1)
    assert intent.half_bps is not None
    assert abs(intent.half_bps - expect) < 1e-6


def test_engine_join_as_kappa_width_off_keeps_fee_floor():
    eng = MarketMakerEngine(
        EngineConfig(
            quote_model="join_as",
            maker_fee_bps=2.0,
            fee_buffer_bps=1.0,
            book_join_buffer_bps=1.0,
            max_book_spread_bps=25.0,
            max_net_delta_coin=0.002,
            as_kappa=0.17,
            as_kappa_width=False,
        )
    )
    mid = 72_700.0
    intent = eng.compute_quotes(
        _perp(),
        bid=mid - 1.0,
        ask=mid + 1.0,
        spot=mid,
        position_size=0.0,
        n_instruments=1,
        portfolio_net_delta=0.0,
        equity_coin=0.001,
    )
    assert intent.half_bps is not None
    assert abs(intent.half_bps - 3.0) < 1e-6
