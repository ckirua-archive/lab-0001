"""Inventory-aware L0 widen, L0↔L1 separation, early soft withdraw."""

from __future__ import annotations

from kraken_mm.strategy.engine import (
    EngineConfig,
    MarketMakerEngine,
    enforce_layer_sep,
    inventory_soft_progress,
)
from kraken_mm.strategy.instruments import InstrumentSpec


def _cfg(**kwargs) -> EngineConfig:
    base = dict(
        quote_model="join_as",
        max_layers=2,
        maker_fee_bps=2.0,
        fee_buffer_bps=2.0,
        clip_coin=0.0001,
        max_position_coin=0.001,
        max_net_delta_coin=0.001,
        soft_net_delta_coin=0.0006,
        soft_net_delta_frac=0.6,
        pct_lim_long=2.0,
        pct_lim_short=2.0,
        max_book_spread_bps=55.0,
        inventory_skew_bps=5.0,
        portfolio_skew_bps=8.0,
    )
    base.update(kwargs)
    return EngineConfig(**base)


def _perp() -> InstrumentSpec:
    return InstrumentSpec("PF_XBTUSD", "XBT", "perp", tick_size=1.0)


def test_inventory_soft_progress_clips():
    assert inventory_soft_progress(0.0, 0.0006) == 0.0
    assert abs(inventory_soft_progress(0.0003, 0.0006) - 0.5) < 1e-12
    assert inventory_soft_progress(0.001, 0.0006) == 1.0
    assert inventory_soft_progress(0.001, 0.0) == 0.0


def test_min_layer_sep_pushes_shallow_wick():
    mid = 77_000.0
    eng = MarketMakerEngine(
        _cfg(min_layer_sep_bps=12.0, max_same_side_non_ro=2)
    )
    # L0 ~ fee floor (~4bps); wick only ~6bps from mid → must push to ≥12 from L0.
    intent = eng.compute_quotes(
        _perp(),
        bid=mid - 1.0,
        ask=mid + 1.0,
        spot=mid,
        position_size=0.0,
        n_instruments=1,
        portfolio_net_delta=0.0,
        equity_coin=0.01,
        stink_bid_px=mid * (1.0 - 6e-4),
        stink_ask_px=mid * (1.0 + 6e-4),
    )
    assert len(intent.bids) == 2 and len(intent.asks) == 2
    l0_b, l1_b = intent.bids[0].price, intent.bids[1].price
    l0_a, l1_a = intent.asks[0].price, intent.asks[1].price
    sep_b = (l0_b - l1_b) / mid * 1e4
    sep_a = (l1_a - l0_a) / mid * 1e4
    assert sep_b + 1e-6 >= 12.0
    assert sep_a + 1e-6 >= 12.0
    assert l1_b < l0_b < mid < l0_a < l1_a


def test_l0_inv_widen_add_side_only():
    mid = 77_000.0
    hard = 0.001
    soft = 0.0006
    # Half soft — still ok band, but widen add bids.
    net = 0.5 * soft
    eng = MarketMakerEngine(
        _cfg(
            l0_inv_widen_bps=10.0,
            early_soft_frac=0.0,
            max_net_delta_coin=hard,
            soft_net_delta_coin=soft,
        )
    )
    flat = MarketMakerEngine(
        _cfg(
            l0_inv_widen_bps=0.0,
            early_soft_frac=0.0,
            max_net_delta_coin=hard,
            soft_net_delta_coin=soft,
        )
    )
    kwargs = dict(
        bid=mid - 1.0,
        ask=mid + 1.0,
        spot=mid,
        position_size=0.0,
        n_instruments=1,
        portfolio_net_delta=net,
        equity_coin=0.01,
    )
    wide = eng.compute_quotes(_perp(), **kwargs)
    base = flat.compute_quotes(_perp(), **kwargs)
    assert wide.band == "ok" and base.band == "ok"
    assert wide.bids and wide.asks and base.bids and base.asks
    # Add side (bids when long) pushed further from mid; ask (close) stays join.
    assert wide.bids[0].price < base.bids[0].price - 1.0
    assert abs(wide.asks[0].price - base.asks[0].price) <= 1.0 + 1e-9


def test_early_soft_suppresses_add_l0_keeps_close_and_outer():
    mid = 77_000.0
    soft = 0.0006
    net = 0.55 * soft  # past early_soft_frac=0.5, still below soft hedge
    eng = MarketMakerEngine(
        _cfg(
            early_soft_frac=0.5,
            l0_inv_widen_bps=0.0,
            min_layer_sep_bps=12.0,
            soft_net_delta_coin=soft,
            max_net_delta_coin=0.001,
        )
    )
    intent = eng.compute_quotes(
        _perp(),
        bid=mid - 1.0,
        ask=mid + 1.0,
        spot=mid,
        position_size=0.0,
        n_instruments=1,
        portfolio_net_delta=net,
        equity_coin=0.01,
        stink_bid_px=mid * (1.0 - 25e-4),
        stink_ask_px=mid * (1.0 + 25e-4),
    )
    assert intent.band == "ok"
    assert intent.reason == "early_soft"
    # Add-side L0 gone; outer bid may remain; asks (close) keep L0.
    assert all(ly.layer != 0 for ly in intent.bids) or not intent.bids
    assert intent.asks and intent.asks[0].layer == 0
    if intent.bids:
        assert intent.bids[0].layer == 1
        assert (mid - intent.bids[0].price) / mid * 1e4 >= 12.0 - 1e-6


def test_early_soft_prefers_ro_close_not_add():
    mid = 77_000.0
    soft = 0.0006
    net = 0.55 * soft
    eng = MarketMakerEngine(
        _cfg(
            early_soft_frac=0.5,
            soft_net_delta_coin=soft,
            max_net_delta_coin=0.001,
            max_layers=1,
        )
    )
    intent = eng.compute_quotes(
        _perp(),
        bid=mid - 1.0,
        ask=mid + 1.0,
        spot=mid,
        position_size=0.0002,  # local long → ask RO
        n_instruments=1,
        portfolio_net_delta=net,
        equity_coin=0.01,
    )
    assert intent.asks and intent.asks[0].reduce_only is True
    # No non-RO add bid at L0
    assert not any((not ly.reduce_only) and ly.layer == 0 for ly in intent.bids)


def test_max_same_side_non_ro_caps_ladder():
    mid = 73_000.0
    eng = MarketMakerEngine(
        _cfg(
            max_layers=3,
            max_same_side_non_ro=2,
            layer_offset_bps=(0.0, 50.0, 150.0),
            max_net_delta_coin=0.0,
            max_position_coin=0.0,
        )
    )
    intent = eng.compute_quotes(
        _perp(),
        bid=mid - 1.0,
        ask=mid + 1.0,
        spot=mid,
        position_size=0.0,
        n_instruments=1,
        portfolio_net_delta=0.0,
        equity_coin=0.01,
    )
    assert len(intent.bids) == 2
    assert len(intent.asks) == 2
    assert {ly.layer for ly in intent.bids} == {0, 1}


def test_soft_hedge_still_blanks_add_and_antifarm_path_untouched():
    """Soft band still one-sided; spacing knobs must not restore add side."""
    hard = 0.001
    soft = 0.0006
    net = 0.5 * (soft + hard)
    eng = MarketMakerEngine(
        _cfg(
            early_soft_frac=0.5,
            l0_inv_widen_bps=10.0,
            min_layer_sep_bps=12.0,
            soft_net_delta_coin=soft,
            max_net_delta_coin=hard,
        )
    )
    intent = eng.compute_quotes(
        _perp(),
        bid=77_000.0,
        ask=77_002.0,
        spot=77_001.0,
        position_size=0.0,
        n_instruments=1,
        portfolio_net_delta=net,
        equity_coin=0.01,
        stink_bid_px=76_800.0,
        stink_ask_px=77_200.0,
    )
    assert intent.reason == "hedge_mode"
    assert not intent.bids
    assert len(intent.asks) == 1


def test_outer_first_keeps_l0_drops_outer_add():
    """INV_OUTER_FIRST: at early soft, keep add L0; drop outermost first."""
    from kraken_mm.strategy.engine import outer_first_keep_non_ro

    soft = 0.0006
    # Just past early_frac=0.5 → keep max_layers-1 = 3 of 4
    assert outer_first_keep_non_ro(0.5, 0.5, 4) == 3
    assert outer_first_keep_non_ro(1.0, 0.5, 4) == 0
    assert outer_first_keep_non_ro(0.4, 0.5, 4) is None

    mid = 77_000.0
    net = 0.55 * soft
    eng = MarketMakerEngine(
        _cfg(
            max_layers=4,
            layer_offset_bps=(0.0, 25.0, 60.0, 120.0),
            early_soft_frac=0.5,
            inv_outer_first=True,
            max_same_side_non_ro=4,
            min_layer_sep_bps=12.0,
            soft_net_delta_coin=soft,
            max_net_delta_coin=0.001,
            max_position_coin=0.01,
            pct_lim_long=2.0,
            pct_lim_short=2.0,
        )
    )
    flat = MarketMakerEngine(
        _cfg(
            max_layers=4,
            layer_offset_bps=(0.0, 25.0, 60.0, 120.0),
            early_soft_frac=0.0,
            inv_outer_first=False,
            max_same_side_non_ro=4,
            min_layer_sep_bps=12.0,
            soft_net_delta_coin=soft,
            max_net_delta_coin=0.001,
            max_position_coin=0.01,
            pct_lim_long=2.0,
            pct_lim_short=2.0,
        )
    )
    kwargs = dict(
        bid=mid - 1.0,
        ask=mid + 1.0,
        spot=mid,
        position_size=0.0,
        n_instruments=1,
        portfolio_net_delta=net,
        equity_coin=0.05,
    )
    full = flat.compute_quotes(_perp(), **kwargs)
    thinned = eng.compute_quotes(_perp(), **kwargs)
    assert full.band == "ok" and thinned.band == "ok"
    assert len(full.bids) == 4
    # Outer-first: fewer add bids than full grid; L0 still present.
    assert 1 <= len(thinned.bids) < len(full.bids)
    assert thinned.bids[0].layer == 0
    assert thinned.reason == "inv_outer_first"
    # Close side (asks when long) untouched at full depth (capped by max_non_ro).
    assert len(thinned.asks) == len(full.asks)


def test_outer_first_off_preserves_legacy_early_soft_l0_blank():
    mid = 77_000.0
    soft = 0.0006
    net = 0.55 * soft
    eng = MarketMakerEngine(
        _cfg(
            max_layers=4,
            layer_offset_bps=(0.0, 25.0, 60.0, 120.0),
            early_soft_frac=0.5,
            inv_outer_first=False,
            max_same_side_non_ro=4,
            soft_net_delta_coin=soft,
            max_net_delta_coin=0.001,
            max_position_coin=0.01,
            pct_lim_long=2.0,
            pct_lim_short=2.0,
        )
    )
    intent = eng.compute_quotes(
        _perp(),
        bid=mid - 1.0,
        ask=mid + 1.0,
        spot=mid,
        position_size=0.0,
        n_instruments=1,
        portfolio_net_delta=net,
        equity_coin=0.05,
    )
    assert intent.reason == "early_soft"
    assert all(ly.layer != 0 for ly in intent.bids) or not intent.bids


def test_enforce_layer_sep_helper():
    mid = 100_000.0
    out = enforce_layer_sep(
        99_960.0, 99_950.0, side="buy", mid=mid, tick=1.0, min_sep_bps=12.0
    )
    assert out is not None
    assert (99_960.0 - out) / mid * 1e4 + 1e-6 >= 12.0
    ask = enforce_layer_sep(
        100_040.0, 100_050.0, side="sell", mid=mid, tick=1.0, min_sep_bps=12.0
    )
    assert ask is not None
    assert (ask - 100_040.0) / mid * 1e4 + 1e-6 >= 12.0
