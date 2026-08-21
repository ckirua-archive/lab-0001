"""Reduce-only closing quotes when positioned / at max_position."""

from __future__ import annotations

from kraken_mm.strategy.engine import EngineConfig, MarketMakerEngine
from kraken_mm.strategy.instruments import InstrumentSpec


def _cfg(**kwargs) -> EngineConfig:
    base = dict(
        max_layers=1,
        clip_coin=0.0001,
        quote_model="join_as",
        maker_fee_bps=2.0,
        fee_buffer_bps=2.0,
        max_book_spread_bps=55.0,
        max_net_delta_coin=0.01,
        max_position_coin=0.001,
        pct_lim_long=2.0,
        pct_lim_short=2.0,
    )
    base.update(kwargs)
    return EngineConfig(**base)


def _perp() -> InstrumentSpec:
    return InstrumentSpec("PF_XBTUSD", "XBT", "perp", tick_size=1.0)


def _quotes(eng: MarketMakerEngine, *, pos: float, net: float | None = None):
    mid = 77_000.0
    return eng.compute_quotes(
        _perp(),
        bid=mid - 5.0,
        ask=mid + 5.0,
        spot=mid,
        position_size=pos,
        n_instruments=3,
        portfolio_net_delta=net if net is not None else pos,
        equity_coin=0.01,
    )


def test_flat_neither_side_reduce_only():
    eng = MarketMakerEngine(_cfg())
    intent = _quotes(eng, pos=0.0)
    assert intent.bids and intent.asks
    assert intent.bids[0].reduce_only is False
    assert intent.asks[0].reduce_only is False


def test_long_asks_reduce_only_bids_normal():
    eng = MarketMakerEngine(_cfg())
    intent = _quotes(eng, pos=0.0003)
    assert intent.bids and intent.asks
    assert intent.bids[0].reduce_only is False
    assert intent.asks[0].reduce_only is True
    assert intent.asks[0].size <= 0.0003 + 1e-15


def test_short_bids_reduce_only_asks_normal():
    eng = MarketMakerEngine(_cfg())
    intent = _quotes(eng, pos=-0.0003)
    assert intent.bids and intent.asks
    assert intent.bids[0].reduce_only is True
    assert intent.asks[0].reduce_only is False
    assert intent.bids[0].size <= 0.0003 + 1e-15


def test_ro_size_clamped_to_abs_position():
    eng = MarketMakerEngine(_cfg(clip_coin=0.0005, max_layers=1))
    intent = _quotes(eng, pos=0.0002)
    assert intent.asks
    assert intent.asks[0].reduce_only is True
    assert abs(intent.asks[0].size - 0.0002) < 1e-12


def test_max_position_long_keeps_ro_asks_suppresses_bids():
    """Previously blanked the book; closing side must still join-BBO RO."""
    eng = MarketMakerEngine(_cfg(max_position_coin=0.001, clip_coin=0.0001))
    intent = _quotes(eng, pos=0.0011, net=0.0001)
    assert intent.no_trade is False
    assert intent.cancel_instrument is False
    assert not intent.bids, "no add buys at max long"
    assert intent.asks, "must keep RO asks at max long"
    assert all(a.reduce_only for a in intent.asks)
    assert intent.reason == "max_position_ro"
    # Fee floor may step outside touch; never inside.
    assert intent.asks[0].price >= (77_000.0 + 5.0) - 1e-9
    assert sum(a.size for a in intent.asks) <= 0.0011 + 1e-12


def test_max_position_short_keeps_ro_bids_suppresses_asks():
    eng = MarketMakerEngine(_cfg(max_position_coin=0.001, clip_coin=0.0001))
    intent = _quotes(eng, pos=-0.001, net=0.0001)
    assert intent.no_trade is False
    assert not intent.asks, "no add shorts at max short"
    assert intent.bids, "must keep RO bids at max short"
    assert all(b.reduce_only for b in intent.bids)
    assert intent.reason == "max_position_ro"
    assert intent.bids[0].price <= (77_000.0 - 5.0) + 1e-9


def test_under_max_still_two_sided_with_ro_close():
    eng = MarketMakerEngine(_cfg(max_position_coin=0.001))
    intent = _quotes(eng, pos=0.0004)
    assert intent.bids and intent.asks
    assert intent.bids[0].reduce_only is False
    assert intent.asks[0].reduce_only is True
    assert intent.reason != "max_position_ro"
