"""Unit tests for deribit_mm.strategy — synthetic book/account, no network."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from deribit_mm.strategy import (
    MAX_LAYERS,
    BookLevel,
    BollingerTracker,
    EngineConfig,
    InstrumentMeta,
    MarketMakerEngine,
    OpenOrderView,
    bbo_excluding_own,
    bollinger_width_pct,
    ticksize_ceil,
    ticksize_floor,
)


def _expiry(days: float = 90.0) -> datetime:
    return datetime.now(timezone.utc) + timedelta(days=days)


@pytest.fixture
def instrument() -> InstrumentMeta:
    return InstrumentMeta(
        instrument_name="BTC-27MAR26",
        tick_size=0.5,
        price_precision=1,
        expiration=_expiry(90),
        contract_size=10.0,
    )


@pytest.fixture
def engine() -> MarketMakerEngine:
    # Explicit config — avoid env overrides; roomy limits for unit mechanics.
    return MarketMakerEngine(
        EngineConfig(
            max_layers=5,
            max_position_btc=0.0,
            max_net_delta_btc=0.0,
            inventory_skew_bps=3.0,
        )
    )


def _seed_flat_bb(eng: MarketMakerEngine, name: str, px: float = 50_000.0) -> None:
    eng.ensure_symbols([name])
    for _ in range(25):
        eng._bb[name].update(px)


# ---------------------------------------------------------------------------
# Features / ticks
# ---------------------------------------------------------------------------


def test_max_layers_hard_cap():
    assert MAX_LAYERS == 5
    eng = MarketMakerEngine(EngineConfig(max_layers=99))
    assert eng.config.max_layers == 5


def test_inventory_skew_shifts_prices(instrument):
    flat = MarketMakerEngine(EngineConfig(inventory_skew_bps=10.0, max_position_btc=0.0))
    long = MarketMakerEngine(EngineConfig(inventory_skew_bps=10.0, max_position_btc=0.0))
    _seed_flat_bb(flat, instrument.instrument_name)
    _seed_flat_bb(long, instrument.instrument_name)
    kwargs = dict(
        instrument=instrument,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=2.0,
        n_instruments=1,
    )
    a = flat.compute_quotes(position_size=0.0, **kwargs)
    b = long.compute_quotes(position_size=0.2, **kwargs)
    assert a.reason == "ok" and b.reason == "ok"
    assert a.bids and b.bids and a.asks and b.asks
    # Long inventory → lower fair mid → lower bid and ask layers.
    assert b.bids[0].price <= a.bids[0].price
    assert b.asks[0].price <= a.asks[0].price


def test_max_position_hard_stop(instrument):
    eng = MarketMakerEngine(EngineConfig(max_position_btc=0.1))
    _seed_flat_bb(eng, instrument.instrument_name)
    intent = eng.compute_quotes(
        instrument,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=1.0,
        position_size=0.15,
        n_instruments=1,
    )
    assert intent.no_trade is True
    assert intent.cancel_instrument is True
    assert intent.cancel_all is False
    assert intent.reason == "max_position"


def test_ticksize_floor_ceil():
    assert ticksize_floor(100.7, 0.5) == 100.5
    assert ticksize_ceil(100.1, 0.5) == 100.5


def test_bollinger_tracker_window():
    tr = BollingerTracker(window=5)
    for p in (100.0, 101.0, 99.0, 100.5):
        assert tr.update(p) is None
    snap = tr.update(100.2)
    assert snap is not None
    assert snap.n == 5
    assert snap.width_pct >= 0


def test_bollinger_width_vectorized():
    rng = np.random.default_rng(0)
    prices = 100 + np.cumsum(rng.normal(0, 0.5, size=40))
    width = bollinger_width_pct(prices, window=20)
    assert np.all(np.isnan(width[:19]))
    assert np.isfinite(width[-1])


# ---------------------------------------------------------------------------
# v2 / legacy instrument mapping inside engine
# ---------------------------------------------------------------------------


def test_v2_and_legacy_instrument_fields(engine):
    intent = engine.compute_quotes(
        {
            "instrument_name": "BTC-27MAR26",
            "tick_size": 0.5,
            "expiration_timestamp": int(_expiry(60).timestamp() * 1000),
            "price_precision": 1,
        },
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=1.0,
        position_size=0.0,
        n_instruments=1,
    )
    assert intent.instrument_name == "BTC-27MAR26"

    legacy = engine.compute_quotes(
        {
            "instrumentName": "BTC-27MAR26",
            "tickSize": 0.5,
            "expiration": "2026-03-27 08:00:00 GMT",
            "pricePrecision": 1,
        },
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=1.0,
        position_size=0.0,
        n_instruments=1,
    )
    assert legacy.instrument_name == "BTC-27MAR26"


def test_bbo_excluding_own():
    bids = [BookLevel(50_000, 10), BookLevel(49_999, 20)]
    asks = [BookLevel(50_001, 10), BookLevel(50_002, 20)]
    orders = [
        OpenOrderView("1", "buy", 50_000, 10),
        OpenOrderView("2", "sell", 50_001, 5),
    ]
    bid, ask = bbo_excluding_own(bids, asks, orders, tick_size=0.5)
    assert bid == 49_999
    assert ask == 50_001

    # legacy dict keys
    bid2, ask2 = bbo_excluding_own(
        [{"price": 50_000, "quantity": 10}],
        [{"price": 50_001, "amount": 10}],
        [{"orderId": "x", "direction": "buy", "price": 50_000, "quantity": 10}],
        tick_size=0.5,
    )
    assert bid2 is None
    assert ask2 == 50_001


# ---------------------------------------------------------------------------
# Engine behaviour
# ---------------------------------------------------------------------------


def test_layered_quotes_at_most_five(engine, instrument):
    _seed_flat_bb(engine, instrument.instrument_name)
    # Force flat BB so gate stays open: overwrite last updates with mid
    intent = engine.compute_quotes(
        instrument,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=5.0,
        position_size=0.0,
        n_instruments=1,
    )
    # After seed+one update still near-flat
    assert len(intent.bids) <= MAX_LAYERS
    assert len(intent.asks) <= MAX_LAYERS
    if intent.reason == "ok":
        assert intent.bids or intent.asks
        if len(intent.bids) > 1:
            assert intent.bids[0].price >= intent.bids[-1].price
        if len(intent.asks) > 1:
            assert intent.asks[0].price <= intent.asks[-1].price
        for q in intent.bids:
            assert q.price == ticksize_floor(q.price, instrument.tick_size)
            assert q.amount > 0
        for q in intent.asks:
            assert q.price == ticksize_ceil(q.price, instrument.tick_size)
            assert q.amount > 0


def test_tte_decay_reduces_layers():
    far = InstrumentMeta("BTC-FAR", 0.5, expiration=_expiry(180))
    near = InstrumentMeta("BTC-NEAR", 0.5, expiration=_expiry(0.5))
    roomy = EngineConfig(max_layers=5, max_position_btc=0.0)
    e_far, e_near = MarketMakerEngine(roomy), MarketMakerEngine(roomy)
    _seed_flat_bb(e_far, far.instrument_name)
    _seed_flat_bb(e_near, near.instrument_name)

    kwargs = dict(
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=1.0,
        position_size=0.0,
        n_instruments=1,
    )
    p_far = e_far.compute_quotes(far, **kwargs)
    p_near = e_near.compute_quotes(near, **kwargs)
    assert len(p_far.bids) + len(p_far.asks) >= len(p_near.bids) + len(p_near.asks)


def test_long_inventory_cuts_bids(instrument):
    eng = MarketMakerEngine(EngineConfig(max_layers=5, max_position_btc=0.0))
    _seed_flat_bb(eng, instrument.instrument_name)
    kwargs = dict(
        instrument=instrument,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=1.0,
        n_instruments=1,
    )
    flat = eng.compute_quotes(position_size=0.0, **kwargs)
    # re-seed so BB gate not tripped by path
    _seed_flat_bb(eng, instrument.instrument_name)
    long = eng.compute_quotes(position_size=0.05, **kwargs)
    if flat.reason == "ok" and long.reason == "ok":
        assert len(long.bids) <= len(flat.bids)
        assert len(long.asks) >= len(flat.asks)


def test_bb_cancel_gate(instrument):
    eng = MarketMakerEngine(EngineConfig())
    eng.ensure_symbols([instrument.instrument_name])
    tr = eng._bb[instrument.instrument_name]
    for i in range(20):
        tr.update(40_000.0 if i % 2 == 0 else 60_000.0)
    snap = tr.snapshot()
    assert snap is not None and snap.width_pct >= 0.55

    intent = eng.compute_quotes(
        instrument,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=1.0,
        position_size=0.0,
        n_instruments=1,
    )
    # one more update with 50k may change width slightly; if still cancel:
    if intent.bb_width_pct is not None and intent.bb_width_pct >= 0.55:
        assert intent.cancel_instrument is True
        assert intent.cancel_all is False
        assert intent.no_trade is True
        assert intent.reason == "bb_cancel"
        assert intent.bids == [] and intent.asks == []
    else:
        # Force by setting tracker then calling with update that keeps width high
        eng2 = MarketMakerEngine(EngineConfig())
        eng2.ensure_symbols([instrument.instrument_name])
        for i in range(19):
            eng2._bb[instrument.instrument_name].update(40_000.0 if i % 2 == 0 else 60_000.0)
        intent2 = eng2.compute_quotes(
            instrument,
            bid=40_000.0,
            ask=40_001.0,
            spot=50_000.0,
            equity_btc=1.0,
            position_size=0.0,
            n_instruments=1,
        )
        assert intent2.cancel_instrument or intent2.cancel_all or intent2.no_trade
        assert intent2.bids == [] and intent2.asks == []


def test_bb_soft_gate(instrument):
    eng = MarketMakerEngine(EngineConfig())
    eng.ensure_symbols([instrument.instrument_name])
    tr = eng._bb[instrument.instrument_name]
    # Construct prices so width lands in (0.45, 0.55)
    base = 50_000.0
    found = False
    for amp in range(50, 400, 10):
        tr.clear()
        for i in range(20):
            tr.update(base + (amp if i % 2 else -amp))
        snap = tr.snapshot()
        if snap and 0.45 < snap.width_pct < 0.55:
            found = True
            break
    if not found:
        pytest.skip("could not synthesise soft-gate BB width")

    # Peek width then feed same last price via compute (update appends again —
    # use a fresh engine with pre-filled window ending mid-band)
    eng2 = MarketMakerEngine(EngineConfig())
    eng2.ensure_symbols([instrument.instrument_name])
    # copy prices
    for p in list(tr._prices)[:-1]:
        eng2._bb[instrument.instrument_name].update(p)
    last = list(tr._prices)[-1]
    intent = eng2.compute_quotes(
        instrument,
        bid=last,
        ask=last + 1,
        spot=base,
        equity_btc=1.0,
        position_size=0.0,
        n_instruments=1,
    )
    if intent.bb_width_pct is None:
        pytest.skip("BB not ready")
    if 0.45 < intent.bb_width_pct < 0.55:
        assert intent.no_trade is True
        assert intent.cancel_all is False
        assert intent.reason == "bb_no_trade"
        assert intent.bids == [] and intent.asks == []
    elif intent.bb_width_pct >= 0.55:
        assert intent.cancel_instrument is True
        assert intent.cancel_all is False
    else:
        pytest.skip(f"width drifted to {intent.bb_width_pct}")


def test_ewma_vol_updates(engine):
    now = datetime.now(timezone.utc)
    engine.update_vol_from_mids(
        spot=50_000.0,
        mids={"BTC-27MAR26": 50_100.0},
        now=now - timedelta(seconds=15),
    )
    engine.update_vol_from_mids(
        spot=50_500.0,
        mids={"BTC-27MAR26": 50_600.0},
        now=now,
    )
    assert engine.vols["btc"] > 0
    assert np.isfinite(engine.vols["btc"])
    assert engine.vols["BTC-27MAR26"] > 0


def test_no_capacity_when_flat_limits(instrument):
    eng = MarketMakerEngine(EngineConfig())
    # Near expiry + tiny equity → no layers
    near = InstrumentMeta(
        instrument.instrument_name,
        tick_size=0.5,
        expiration=_expiry(0.01),
        contract_size=10.0,
    )
    intent = eng.compute_quotes(
        near,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=0.001,
        position_size=0.0,
        n_instruments=1,
    )
    assert intent.no_trade is True
    assert intent.reason in ("position_limits", "no_equity_or_spot")


def test_strategy_modules_avoid_pandas_network():
    import deribit_mm.strategy.engine as eng_mod
    import deribit_mm.strategy.features as feat_mod

    for mod in (eng_mod, feat_mod):
        for name in ("pandas", "websockets", "aiohttp", "requests"):
            assert name not in mod.__dict__


# ---------------------------------------------------------------------------
# Quote model: legacy vs AS
# ---------------------------------------------------------------------------


def test_quote_model_default_legacy():
    eng = MarketMakerEngine(EngineConfig())
    assert eng.config.quote_model == "legacy"


def test_quote_model_from_env(monkeypatch):
    monkeypatch.setenv("DERIBIT_MM_QUOTE_MODEL", "as")
    monkeypatch.setenv("DERIBIT_MM_MAX_LAYERS", "1")
    cfg = EngineConfig.from_env()
    assert cfg.quote_model == "as"
    monkeypatch.setenv("DERIBIT_MM_QUOTE_MODEL", "join_as")
    assert EngineConfig.from_env().quote_model == "join_as"
    monkeypatch.setenv("DERIBIT_MM_QUOTE_MODEL", "as_skew_only")
    assert EngineConfig.from_env().quote_model == "join_as"
    monkeypatch.setenv("DERIBIT_MM_QUOTE_MODEL", "bogus")
    assert EngineConfig.from_env().quote_model == "legacy"
    monkeypatch.delenv("DERIBIT_MM_QUOTE_MODEL", raising=False)
    assert EngineConfig.from_env().quote_model == "legacy"


def test_join_as_fee_floor_on_tight_book(instrument, monkeypatch):
    """Tight book ≪ fees → half = fee floor; reason as_join; not AS-optimal."""
    monkeypatch.setenv("DERIBIT_MM_AS_GAMMA", "1.0")  # would blow AS-optimal width
    monkeypatch.setenv("DERIBIT_MM_AS_KAPPA", "5000")
    monkeypatch.setenv("DERIBIT_MM_AS_HORIZON_S", "604800")
    from deribit_mm.strategy.fees import FeeSchedule

    mid = 70_000.0
    book_bps = 0.14
    half = mid * (book_bps / 2.0) * 1e-4
    bid = mid - half
    ask = mid + half
    eng = MarketMakerEngine(
        EngineConfig(
            quote_model="join_as",
            max_layers=1,
            max_position_btc=0.0,
            max_net_delta_btc=0.0,
            book_join_buffer_bps=1.0,
            fees=FeeSchedule(maker_fee_bps=1.5, fee_buffer_bps=1.0),
            mkt_impact=1.0 * 1e-4,
        )
    )
    _seed_flat_bb(eng, instrument.instrument_name, mid)
    intent = eng.compute_quotes(
        instrument,
        bid=bid,
        ask=ask,
        spot=mid,
        equity_btc=0.01,
        position_size=0.0,
        n_instruments=1,
    )
    assert intent.reason == "as_join"
    assert intent.quote_model == "join_as"
    assert intent.half_bps is not None
    # fee floor = 2.5; book½+join = 0.07+1 = 1.07 → floor wins
    assert abs(intent.half_bps - 2.5) < 1e-6
    assert intent.bids and intent.asks
    bid_bps = (mid - intent.bids[0].price) / mid * 1e4
    ask_bps = (intent.asks[0].price - mid) / mid * 1e4
    assert bid_bps >= 2.5 - 1.5  # tick rounding
    assert ask_bps >= 2.5 - 1.5
    # Must not recreate γ=1.0 AS-optimal (~15–18 bps)
    assert intent.half_bps < 6.0


def test_join_as_inventory_skew_reason(instrument, monkeypatch):
    monkeypatch.setenv("DERIBIT_MM_AS_GAMMA", "0.1")
    monkeypatch.setenv("DERIBIT_MM_AS_KAPPA", "5000")
    monkeypatch.setenv("DERIBIT_MM_AS_HORIZON_S", "604800")
    from deribit_mm.strategy.fees import FeeSchedule

    mid = 70_000.0
    eng = MarketMakerEngine(
        EngineConfig(
            quote_model="join_as",
            max_layers=1,
            max_position_btc=0.0,
            max_net_delta_btc=0.0,  # disable hard fuse so portfolio q can skew
            book_join_buffer_bps=1.0,
            fees=FeeSchedule(maker_fee_bps=1.5, fee_buffer_bps=1.0),
            mkt_impact=1.0 * 1e-4,
        )
    )
    _seed_flat_bb(eng, instrument.instrument_name, mid)
    # Seed vol so reservation term is non-trivial with inventory
    eng.vols[instrument.instrument_name] = 0.40
    eng.vols["btc"] = 0.40
    intent = eng.compute_quotes(
        instrument,
        bid=mid - 1.0,
        ask=mid + 1.0,
        spot=mid,
        equity_btc=0.01,
        position_size=0.002,  # q = local/equity = 0.2 → ~0.6 bps skew
        n_instruments=1,
        portfolio_net_delta_btc=0.0,
    )
    assert intent.quote_model == "join_as"
    assert intent.half_bps is not None and intent.half_bps < 6.0
    assert intent.skew_bps is not None and abs(intent.skew_bps) >= 0.25
    assert intent.reason == "as_skew"
    assert intent.bids and intent.asks
    # Long inventory → reservation below mid → both sides shift down
    assert intent.bids[0].price < mid
    assert intent.asks[0].price < mid + mid * intent.half_bps * 1e-4 + 1.0

def test_join_as_widens_to_book_when_book_above_fee(instrument, monkeypatch):
    monkeypatch.delenv("DERIBIT_MM_AS_GAMMA", raising=False)
    from deribit_mm.strategy.fees import FeeSchedule

    mid = 70_000.0
    book_bps = 8.0
    half = mid * (book_bps / 2.0) * 1e-4
    bid = mid - half
    ask = mid + half
    eng = MarketMakerEngine(
        EngineConfig(
            quote_model="join_as",
            max_layers=1,
            max_position_btc=0.0,
            max_net_delta_btc=0.0,
            book_join_buffer_bps=1.0,
            fees=FeeSchedule(maker_fee_bps=1.5, fee_buffer_bps=1.0),
            mkt_impact=1.0 * 1e-4,
        )
    )
    _seed_flat_bb(eng, instrument.instrument_name, mid)
    intent = eng.compute_quotes(
        instrument,
        bid=bid,
        ask=ask,
        spot=mid,
        equity_btc=0.01,
        position_size=0.0,
        n_instruments=1,
    )
    assert intent.half_bps is not None
    # max(2.5, 4+1) = 5
    assert abs(intent.half_bps - 5.0) < 1e-6
    assert intent.bids[0].price <= bid + 1e-9
    assert intent.asks[0].price >= ask - 1e-9


def test_as_optimal_path_unaffected_by_join_helper(instrument, monkeypatch):
    """QUOTE_MODEL=as still uses optimal_half_spread (can exceed fee floor)."""
    monkeypatch.setenv("DERIBIT_MM_AS_GAMMA", "1.0")
    monkeypatch.setenv("DERIBIT_MM_AS_KAPPA", "5000")
    monkeypatch.setenv("DERIBIT_MM_AS_HORIZON_S", "604800")
    from deribit_mm.strategy.fees import FeeSchedule
    from deribit_mm.strategy.inventory import (
        ReservationParams,
        optimal_half_spread,
    )

    mid = 70_000.0
    eng = MarketMakerEngine(
        EngineConfig(
            quote_model="as",
            max_layers=1,
            max_position_btc=0.0,
            max_net_delta_btc=0.0,
            fees=FeeSchedule(maker_fee_bps=1.5, fee_buffer_bps=1.0),
            mkt_impact=1.0 * 1e-4,
        )
    )
    _seed_flat_bb(eng, instrument.instrument_name, mid)
    eng.vols[instrument.instrument_name] = 0.40
    eng.vols["btc"] = 0.40
    intent = eng.compute_quotes(
        instrument,
        bid=mid - 0.5,
        ask=mid + 0.5,
        spot=mid,
        equity_btc=0.01,
        position_size=0.0,
        n_instruments=1,
    )
    params = ReservationParams.from_env()
    expected = optimal_half_spread(0.40, params.horizon_years(), 2.5, params)
    assert intent.half_bps is not None
    assert abs(intent.half_bps - expected) < 1e-6
    assert intent.reason == "ok"
    # At γ=1, T=7d this is the old blow-out regime (~15+ bps)
    assert intent.half_bps > 10.0


def test_as_long_inventory_shifts_reservation(instrument):
    """AS path: long inventory → lower reservation → lower bid/ask vs flat."""
    flat = MarketMakerEngine(
        EngineConfig(quote_model="as", max_layers=1, max_position_btc=0.0)
    )
    long = MarketMakerEngine(
        EngineConfig(quote_model="as", max_layers=1, max_position_btc=0.0)
    )
    _seed_flat_bb(flat, instrument.instrument_name)
    _seed_flat_bb(long, instrument.instrument_name)
    kwargs = dict(
        instrument=instrument,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=2.0,
        n_instruments=1,
    )
    a = flat.compute_quotes(position_size=0.0, **kwargs)
    b = long.compute_quotes(position_size=0.2, **kwargs)
    assert a.reason == "ok" and b.reason == "ok"
    assert a.bids and b.bids and a.asks and b.asks
    assert b.bids[0].price <= a.bids[0].price
    assert b.asks[0].price <= a.asks[0].price


def test_as_three_layers_depth(instrument):
    eng = MarketMakerEngine(
        EngineConfig(
            quote_model="as",
            max_layers=3,
            max_position_btc=0.0,
            max_net_delta_btc=0.0,
            layer_step_bps=2.0,
            size_growth=1.5,
        )
    )
    _seed_flat_bb(eng, instrument.instrument_name)
    intent = eng.compute_quotes(
        instrument,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=5.0,
        position_size=0.0,
        n_instruments=1,
    )
    assert intent.reason == "ok"
    assert 1 <= len(intent.bids) <= 3
    assert 1 <= len(intent.asks) <= 3
    if len(intent.bids) > 1:
        assert intent.bids[0].price > intent.bids[-1].price
    if len(intent.asks) > 1:
        assert intent.asks[0].price < intent.asks[-1].price


def test_legacy_unaffected_by_as_knobs(instrument):
    """Legacy path ignores AS ladder growth (flat size per layer)."""
    eng = MarketMakerEngine(
        EngineConfig(
            quote_model="legacy",
            max_layers=3,
            max_position_btc=0.0,
            size_growth=3.0,
        )
    )
    _seed_flat_bb(eng, instrument.instrument_name)
    intent = eng.compute_quotes(
        instrument,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=5.0,
        position_size=0.0,
        n_instruments=1,
    )
    if intent.reason == "ok" and len(intent.bids) >= 2:
        # Flat qtybtc → same USD clip (within one contract step).
        assert intent.bids[0].amount == intent.bids[1].amount
