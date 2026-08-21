"""Soft/hard band quote policy (Deribit-shaped)."""

from __future__ import annotations

from kraken_mm.strategy.engine import EngineConfig, MarketMakerEngine
from kraken_mm.strategy.instruments import InstrumentSpec
from kraken_mm.strategy.portfolio import band_mode, hedge_side, soft_band_coin


def _cfg(**kwargs) -> EngineConfig:
    base = dict(
        max_layers=1,
        max_position_coin=0.0,
        clip_coin=0.0001,
        quote_bps=8.0,
        maker_fee_bps=2.0,
        fee_buffer_bps=0.5,
        pct_lim_long=1.0,
        pct_lim_short=2.0,
        # Legacy fee/book-floor assertions; κ width covered in test_as_kappa_width.
        as_kappa_width=False,
    )
    base.update(kwargs)
    return EngineConfig(**base)


def _perp() -> InstrumentSpec:
    return InstrumentSpec("PF_XBTUSD", "XBT", "perp", tick_size=1.0)


def test_soft_band_long_asks_only_no_cancel_all():
    hard = 0.0002
    soft = soft_band_coin(hard)
    net = 0.5 * (soft + hard)
    assert band_mode(abs(net), soft, hard) == "soft"
    assert hedge_side(net) == "ask"

    eng = MarketMakerEngine(_cfg(max_net_delta_coin=hard, soft_net_delta_coin=soft))
    intent = eng.compute_quotes(
        _perp(),
        bid=95_000.0,
        ask=95_002.0,
        spot=95_000.0,
        position_size=0.0,
        n_instruments=2,
        portfolio_net_delta=net,
        equity_coin=0.01,
    )
    assert intent.reason == "hedge_mode"
    assert intent.cancel_all is False
    assert intent.flatten_required is False
    assert not intent.bids
    assert intent.asks


def test_soft_band_short_bids_only():
    hard = 0.0002
    soft = soft_band_coin(hard)
    net = -0.5 * (soft + hard)
    eng = MarketMakerEngine(_cfg(max_net_delta_coin=hard, soft_net_delta_coin=soft))
    intent = eng.compute_quotes(
        _perp(),
        bid=95_000.0,
        ask=95_002.0,
        spot=95_000.0,
        position_size=0.0,
        n_instruments=2,
        portfolio_net_delta=net,
        equity_coin=0.01,
    )
    assert intent.reason == "hedge_mode"
    assert intent.cancel_all is False
    assert intent.bids
    assert not intent.asks


def test_soft_hedge_caps_eligible_side_to_one_layer():
    hard = 0.001
    soft = soft_band_coin(hard)
    net = -0.5 * (soft + hard)
    eng = MarketMakerEngine(
        _cfg(
            max_layers=2,
            quote_model="join_as",
            max_net_delta_coin=hard,
            soft_net_delta_coin=soft,
        )
    )
    intent = eng.compute_quotes(
        _perp(),
        bid=95_000.0,
        ask=95_002.0,
        spot=95_001.0,
        position_size=0.0,
        n_instruments=1,
        portfolio_net_delta=net,
        equity_coin=0.01,
        stink_bid_px=94_900.0,
        stink_ask_px=95_100.0,
    )
    assert intent.reason == "hedge_mode"
    assert len(intent.bids) == 1
    assert not intent.asks


def test_normal_mode_restores_two_layers_on_unaffected_sides():
    hard = 0.001
    eng = MarketMakerEngine(
        _cfg(
            max_layers=2,
            quote_model="join_as",
            max_net_delta_coin=hard,
        )
    )
    intent = eng.compute_quotes(
        _perp(),
        bid=95_000.0,
        ask=95_002.0,
        spot=95_001.0,
        position_size=0.0,
        n_instruments=1,
        portfolio_net_delta=0.0,
        equity_coin=0.01,
        stink_bid_px=94_900.0,
        stink_ask_px=95_100.0,
    )
    assert intent.band == "ok"
    assert len(intent.bids) == 2
    assert len(intent.asks) == 2


def test_hard_band_sets_flatten_required():
    hard = 0.0002
    eng = MarketMakerEngine(_cfg(max_net_delta_coin=hard))
    intent = eng.compute_quotes(
        _perp(),
        bid=95_000.0,
        ask=95_002.0,
        spot=95_000.0,
        position_size=0.0,
        n_instruments=2,
        portfolio_net_delta=hard,
        equity_coin=0.01,
    )
    assert intent.flatten_required is True
    assert intent.cancel_all is True
    assert intent.reason == "max_net_delta"
    assert intent.no_trade is True


def test_ok_band_two_sided():
    hard = 0.002
    eng = MarketMakerEngine(_cfg(max_net_delta_coin=hard))
    intent = eng.compute_quotes(
        _perp(),
        bid=95_000.0,
        ask=95_002.0,
        spot=95_000.0,
        position_size=0.0,
        n_instruments=2,
        portfolio_net_delta=0.0,
        equity_coin=0.01,
    )
    assert intent.band == "ok"
    assert intent.bids and intent.asks
    assert intent.flatten_required is False


def test_join_as_joins_bbo_not_inside_spread():
    """join_as L0 joins touch; never mid±tiny inside a wide book."""
    mid = 77_000.0
    book_bps = 40.0
    half = mid * (book_bps / 2.0) * 1e-4
    bid = mid - half
    ask = mid + half
    eng = MarketMakerEngine(
        _cfg(
            quote_model="join_as",
            maker_fee_bps=2.0,
            fee_buffer_bps=2.0,
            max_book_spread_bps=55.0,
            book_join_buffer_bps=1.5,
            max_net_delta_coin=0.002,
            max_position_coin=0.0005,
        )
    )
    intent = eng.compute_quotes(
        _perp(),
        bid=bid,
        ask=ask,
        spot=mid,
        position_size=0.0,
        n_instruments=1,
        portfolio_net_delta=0.0,
    )
    assert intent.no_trade is False
    assert intent.bids and intent.asks
    assert abs(intent.bids[0].price - bid) < 1e-9
    assert abs(intent.asks[0].price - ask) < 1e-9
    # Must not sit inside the spread
    assert intent.bids[0].price <= bid + 1e-9
    assert intent.asks[0].price >= ask - 1e-9


def test_sep_wide_book_allowed_via_per_symbol_cap():
    mid = 77_000.0
    book_bps = 230.0
    half = mid * (book_bps / 2.0) * 1e-4
    bid = mid - half
    ask = mid + half
    eng = MarketMakerEngine(
        _cfg(
            quote_model="join_as",
            maker_fee_bps=2.0,
            fee_buffer_bps=2.0,
            max_book_spread_bps=55.0,
            max_book_spread_bps_by_symbol={"FF_XBTUSD_260925": 280.0},
            wide_book_opportunistic_bps=55.0,
            max_net_delta_coin=0.002,
            max_position_coin=0.0005,
        )
    )
    intent = eng.compute_quotes(
        InstrumentSpec("FF_XBTUSD_260925", "XBT", "future", tick_size=1.0),
        bid=bid,
        ask=ask,
        spot=mid,
        position_size=0.0,
        n_instruments=3,
        portfolio_net_delta=0.0,
    )
    assert intent.no_trade is False
    assert intent.reason == "wide_book_join"
    assert intent.bids[0].price == int(bid)  # tick floor
    assert intent.asks[0].price == int(ask) if ask == int(ask) else int(ask) + 1
    assert intent.bids[0].price <= bid + 1e-9
    assert intent.asks[0].price >= ask - 1e-9


def test_pf_keeps_bid_after_one_clip_long():
    """Equity-share lim must not blank the bid while max_position has room."""
    eng = MarketMakerEngine(
        _cfg(
            quote_model="join_as",
            maker_fee_bps=2.0,
            fee_buffer_bps=2.0,
            clip_coin=0.0001,
            max_position_coin=0.0005,
            max_net_delta_coin=0.0004,
            pct_lim_long=0.5,
            pct_lim_short=1.0,
            max_book_spread_bps=55.0,
        )
    )
    mid = 77_800.0
    intent = eng.compute_quotes(
        _perp(),
        bid=mid - 1.0,
        ask=mid + 1.0,
        spot=mid,
        position_size=0.0001,
        n_instruments=3,
        portfolio_net_delta=0.0001,
        equity_coin=100.0 / mid,  # tiny LIVE equity
    )
    assert intent.no_trade is False
    assert intent.bids, "PF must keep a bid while under max_position"
    assert intent.asks, "PF must keep an ask to lean inventory"


def test_wide_book_skips_when_over_max_book_spread():
    """Dec26-style ~44bps book must not get 10bps inside quotes."""
    mid = 73_586.0
    half_book = mid * 22.15e-4  # ~44.3 bps full
    bid = mid - half_book
    ask = mid + half_book
    eng = MarketMakerEngine(
        _cfg(quote_bps=10.0, max_book_spread_bps=25.0, book_join_buffer_bps=1.0)
    )
    intent = eng.compute_quotes(
        InstrumentSpec("FF_XBTUSD_261225", "XBT", "future", tick_size=1.0),
        bid=bid,
        ask=ask,
        spot=mid,
        position_size=0.0,
        n_instruments=1,
        portfolio_net_delta=0.0,
    )
    assert intent.no_trade is True
    assert intent.reason == "book_too_wide"
    assert intent.bids == [] and intent.asks == []


def test_moderate_book_widens_half_to_touch():
    """When book is wider than quote_bps but under skip cap, widen to book half."""
    mid = 72_800.0
    book_bps = 8.0
    half = mid * (book_bps / 2.0) * 1e-4
    bid = mid - half
    ask = mid + half
    eng = MarketMakerEngine(
        _cfg(
            quote_bps=3.0,
            maker_fee_bps=2.0,
            fee_buffer_bps=0.0,
            max_book_spread_bps=25.0,
            book_join_buffer_bps=1.0,
        )
    )
    intent = eng.compute_quotes(
        _perp(),
        bid=bid,
        ask=ask,
        spot=mid,
        position_size=0.0,
        n_instruments=1,
        portfolio_net_delta=0.0,
    )
    assert intent.no_trade is False
    assert intent.bids and intent.asks
    assert intent.bids[0].price <= bid + 1e-9
    assert intent.asks[0].price >= ask - 1e-9


def test_join_as_fee_floor_on_tight_book():
    """PF-like ~0.14bps book: half = fee_floor (maker+buffer), reason as_join."""
    mid = 72_700.0
    book_bps = 0.14
    half = mid * (book_bps / 2.0) * 1e-4
    bid = mid - half
    ask = mid + half
    eng = MarketMakerEngine(
        _cfg(
            quote_model="join_as",
            quote_bps=10.0,  # must NOT widen join_as above fee floor
            maker_fee_bps=2.0,
            fee_buffer_bps=1.0,
            max_book_spread_bps=25.0,
            book_join_buffer_bps=1.0,
            max_net_delta_coin=0.002,
            as_kappa_width=False,  # isolate fee/book floor from κ intensity
        )
    )
    intent = eng.compute_quotes(
        _perp(),
        bid=bid,
        ask=ask,
        spot=mid,
        position_size=0.0,
        n_instruments=1,
        portfolio_net_delta=0.0,
        equity_coin=0.001,
    )
    assert intent.no_trade is False
    assert intent.reason == "as_join"
    assert intent.quote_model == "join_as"
    assert intent.half_bps is not None
    assert abs(intent.half_bps - 3.0) < 1e-6  # fee floor dominates
    assert intent.bids and intent.asks
    # ~3bps each side from mid
    assert abs((mid - intent.bids[0].price) / mid * 1e4 - 3.0) < 1.5
    assert abs((intent.asks[0].price - mid) / mid * 1e4 - 3.0) < 1.5


def test_join_as_inventory_skew_reason():
    eng = MarketMakerEngine(
        _cfg(
            quote_model="join_as",
            maker_fee_bps=2.0,
            fee_buffer_bps=1.0,
            max_position_coin=0.0005,
            inventory_skew_bps=5.0,
            max_net_delta_coin=0.002,
        )
    )
    mid = 72_700.0
    bid = mid - 1.0
    ask = mid + 1.0
    intent = eng.compute_quotes(
        _perp(),
        bid=bid,
        ask=ask,
        spot=mid,
        position_size=0.0004,  # near max → ~4bps inv skew
        n_instruments=1,
        portfolio_net_delta=0.0,
        equity_coin=0.001,
    )
    assert intent.reason == "as_skew"
    assert intent.skew_bps is not None and abs(intent.skew_bps) >= 0.25
    # Long inventory → fair below mid → skew sign positive
    assert intent.skew_bps > 0
    assert intent.bids[0].price < mid
    assert intent.asks  # still two-sided unless fuse
    # Skew must NOT pull L0 inside the touch
    assert intent.bids[0].price <= bid + 1e-9
    assert intent.asks[0].price >= ask - 1e-9


def test_join_as_dec_skew_never_cuts_inside_wide_book():
    """Dec-like ~45bps book + portfolio skew: join touch, never mid±half inside."""
    mid = 78_731.0
    book_bps = 44.96
    half = mid * (book_bps / 2.0) * 1e-4
    bid = mid - half
    ask = mid + half
    eng = MarketMakerEngine(
        _cfg(
            quote_model="join_as",
            maker_fee_bps=2.0,
            fee_buffer_bps=2.0,
            book_join_buffer_bps=1.5,
            max_book_spread_bps=55.0,
            max_book_spread_bps_by_symbol={"FF_XBTUSD_261225": 80.0},
            inventory_skew_bps=5.0,
            portfolio_skew_bps=8.0,
            max_position_coin=0.0005,
            max_net_delta_coin=0.0004,
            clip_coin=0.0001,
            pct_lim_long=2.0,
            pct_lim_short=2.0,
        )
    )
    intent = eng.compute_quotes(
        InstrumentSpec("FF_XBTUSD_261225", "XBT", "future", tick_size=1.0),
        bid=bid,
        ask=ask,
        spot=mid,
        position_size=0.0001,
        n_instruments=3,
        portfolio_net_delta=0.0001,
        equity_coin=100.0 / mid,
    )
    assert intent.no_trade is False
    assert intent.band == "ok"
    assert intent.half_bps is not None and abs(intent.half_bps - 23.98) < 0.05
    assert intent.skew_bps is not None and intent.skew_bps > 1.0
    assert intent.bids and intent.asks
    assert intent.bids[0].price <= bid + 1e-9
    assert intent.asks[0].price >= ask - 1e-9
    # Must not equal fair±half (which would sit ~2bps inside on this skew)
    fair_ask = mid * (1.0 - float(intent.skew_bps) * 1e-4) * (
        1.0 + float(intent.half_bps) * 1e-4
    )
    assert intent.asks[0].price > fair_ask + 1.0


def test_join_as_requires_bbo():
    eng = MarketMakerEngine(
        _cfg(quote_model="join_as", maker_fee_bps=2.0, fee_buffer_bps=2.0)
    )
    intent = eng.compute_quotes(
        _perp(),
        bid=None,
        ask=None,
        spot=77_000.0,
        position_size=0.0,
        n_instruments=1,
        portfolio_net_delta=0.0,
        equity_coin=0.01,
    )
    assert intent.no_trade is True
    assert intent.reason == "no_bbo"
    assert intent.bids == [] and intent.asks == []


def test_join_as_widens_to_book_when_book_above_fee():
    mid = 72_800.0
    book_bps = 8.0
    half = mid * (book_bps / 2.0) * 1e-4
    bid = mid - half
    ask = mid + half
    eng = MarketMakerEngine(
        _cfg(
            quote_model="join_as",
            maker_fee_bps=2.0,
            fee_buffer_bps=1.0,
            max_book_spread_bps=25.0,
            book_join_buffer_bps=1.0,
            max_net_delta_coin=0.002,
        )
    )
    intent = eng.compute_quotes(
        _perp(),
        bid=bid,
        ask=ask,
        spot=mid,
        position_size=0.0,
        n_instruments=1,
        portfolio_net_delta=0.0,
    )
    assert intent.half_bps is not None
    # max(3, 4+1) = 5
    assert abs(intent.half_bps - 5.0) < 1e-6
    assert intent.bids[0].price <= bid + 1e-9
    assert intent.asks[0].price >= ask - 1e-9


def test_stink_outer_offsets_far_from_mid():
    """L0 near fee floor; L1/L2 at absolute stink distances (not 0.25*half)."""
    eng = MarketMakerEngine(
        _cfg(
            quote_model="join_as",
            max_layers=3,
            max_position_coin=0.0,
            max_net_delta_coin=0.0,
            clip_coin=0.0001,
            layer_offset_bps=(0.0, 50.0, 150.0),
            maker_fee_bps=2.0,
            fee_buffer_bps=2.0,
            book_join_buffer_bps=1.0,
            pct_lim_long=2.0,
            pct_lim_short=2.0,
        )
    )
    mid = 73_000.0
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
    assert len(intent.bids) == 3
    assert len(intent.asks) == 3
    assert intent.half_bps is not None and intent.half_bps <= 5.0

    def _bps(px: float) -> float:
        return abs(px - mid) / mid * 1e4

    # L0 ~ fee floor (~4bps); L1 ~50; L2 ~150
    assert _bps(intent.bids[0].price) < 10.0
    assert 40.0 <= _bps(intent.bids[1].price) <= 60.0
    assert 140.0 <= _bps(intent.bids[2].price) <= 160.0
    assert _bps(intent.asks[1].price) >= 40.0
    assert _bps(intent.asks[2].price) >= 140.0
    # Outer asks above mid; bids below
    assert intent.asks[2].price > intent.asks[0].price > mid
    assert intent.bids[2].price < intent.bids[0].price < mid


def test_legacy_tight_ladder_without_offsets():
    eng = MarketMakerEngine(
        _cfg(
            quote_model="join_as",
            max_layers=3,
            max_position_coin=0.0,
            max_net_delta_coin=0.0,
            clip_coin=0.0001,
            layer_offset_bps=(),
            maker_fee_bps=2.0,
            fee_buffer_bps=2.0,
            pct_lim_long=2.0,
            pct_lim_short=2.0,
        )
    )
    mid = 73_000.0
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
    # join_as without wick/offsets: L0 only (no legacy half*(1+0.25*i) ladder).
    assert len(intent.bids) == 1
    assert len(intent.asks) == 1
    bps0 = abs(intent.bids[0].price - mid) / mid * 1e4
    assert bps0 < 15.0
