"""Tests for cross-sectional delta hedge portfolio engine."""

from __future__ import annotations

from deribit_mm.strategy.engine import (
    EngineConfig,
    InstrumentMeta,
    MarketMakerEngine,
    QuoteLayer,
)
from deribit_mm.strategy.inventory_withdraw import (
    InventoryWithdrawConfig,
    evaluate_inventory_withdraw,
)
from deribit_mm.strategy.xs_delta_hedge import (
    XsDeltaConfig,
    apply_plan_to_clips,
    band_label,
    closes_portfolio_delta,
    correcting_side,
    dust_threshold_btc,
    evaluate_xs_delta,
    inventory_reduce_only_enabled,
    is_dust_position,
    local_reduce_only_flags,
    plan_instrument,
    tag_layers_reduce_only,
)


def test_portfolio_netting_sum():
    d = evaluate_xs_delta(
        {"A": 0.0003, "B": -0.0001, "C": 0.00005},
        equity_btc=0.001,
        hard_btc=0.00035,
        soft_btc=0.0002,
        config=XsDeltaConfig(enabled=True, inventory_withdraw=False),
    )
    assert abs(d.net - 0.00025) < 1e-15
    assert d.band == "soft"
    assert d.hedge == "ask"


def test_ro_close_side_long_asks():
    bid_ro, ask_ro = local_reduce_only_flags(0.0002)
    assert bid_ro is False
    assert ask_ro is True
    bid_ro, ask_ro = local_reduce_only_flags(-0.0002)
    assert bid_ro is True
    assert ask_ro is False
    assert local_reduce_only_flags(0.0) == (False, False)


def test_closes_portfolio_same_sign():
    assert closes_portfolio_delta(local_btc=0.0002, net_delta=0.0003) is True
    assert closes_portfolio_delta(local_btc=-0.0002, net_delta=-0.0003) is True
    assert closes_portfolio_delta(local_btc=0.0002, net_delta=-0.0003) is False
    assert closes_portfolio_delta(local_btc=0.0, net_delta=0.0003) is False


def test_soft_band_hedge_asks_only():
    plan = plan_instrument(
        instrument="BTC-PERPETUAL",
        local_btc=0.0,
        net_delta=0.00025,
        band="soft",
        hedge="ask",
        soft_band=0.0002,
        hard_band=0.00035,
        config=XsDeltaConfig(enabled=True, prefer_close=False, inventory_withdraw=False),
    )
    assert plan.place_bids is False
    assert plan.place_asks is True
    assert plan.reason == "soft_hedge_ask"


def test_hard_band_blanks_both():
    plan = plan_instrument(
        instrument="A",
        local_btc=0.0001,
        net_delta=0.0004,
        band="hard",
        hedge="ask",
        soft_band=0.0002,
        hard_band=0.00035,
        config=XsDeltaConfig(enabled=True),
    )
    assert plan.place_bids is False
    assert plan.place_asks is False
    assert plan.reason == "hard_fuse"


def test_prefer_close_boosts_closing_name():
    cfg = XsDeltaConfig(
        enabled=True, prefer_close=True, inventory_withdraw=False, reduce_only_on_close=True
    )
    close_plan = plan_instrument(
        instrument="long_name",
        local_btc=0.0002,
        net_delta=0.00025,
        band="soft",
        hedge="ask",
        soft_band=0.0002,
        hard_band=0.00035,
        config=cfg,
    )
    assert close_plan.closes_portfolio is True
    assert close_plan.ask_reduce_only is True
    assert close_plan.size_mult >= 1.25
    assert "prefer_close" in close_plan.reason


def test_inventory_withdraw_cancels_adverse_before_hard():
    inv = evaluate_inventory_withdraw(
        0.00018,
        0.0002,
        config=InventoryWithdrawConfig(enabled=True, soft_frac=0.55, hard_frac=0.90),
    )
    assert inv.no_trade_bid is True
    assert inv.no_trade_ask is False
    plan = plan_instrument(
        instrument="A",
        local_btc=0.0,
        net_delta=0.00018,
        band="ok",
        hedge="ask",
        soft_band=0.0002,
        hard_band=0.00035,
        config=XsDeltaConfig(enabled=True, prefer_close=False),
        inv_withdraw=inv,
    )
    assert plan.place_bids is False
    assert plan.place_asks is True


def test_apply_plan_reserve_hedge():
    plan = plan_instrument(
        instrument="A",
        local_btc=0.0,
        net_delta=0.0001,
        band="ok",
        hedge="ask",
        soft_band=0.0002,
        hard_band=0.00035,
        config=XsDeltaConfig(enabled=True, prefer_close=False, inventory_withdraw=False),
        nbids=0,
        nasks=0,
    )
    # Without keep-close (flat), reserve still wants ask when net long — but plan
    # place_asks may be False when nbids=nasks=0. Force place via soft hedge.
    plan = plan_instrument(
        instrument="A",
        local_btc=0.0,
        net_delta=0.00025,
        band="soft",
        hedge="ask",
        soft_band=0.0002,
        hard_band=0.00035,
        config=XsDeltaConfig(enabled=True, prefer_close=False, inventory_withdraw=False),
        nbids=1,
        nasks=1,
    )
    b, a = apply_plan_to_clips(
        plan=plan, nbids=1, nasks=0, net_delta=0.00025, reserve_hedge=True
    )
    assert b == 0
    assert a >= 1


def test_band_label_regions():
    assert band_label(0.0001, 0.0002, 0.00035) == "ok"
    assert band_label(0.00025, 0.0002, 0.00035) == "soft"
    assert band_label(0.0004, 0.0002, 0.00035) == "hard"
    assert correcting_side(0.1) == "ask"
    assert correcting_side(-0.1) == "bid"


def test_engine_xs_tags_reduce_only(monkeypatch):
    monkeypatch.setenv("DERIBIT_MM_XS_DELTA_HEDGE", "1")
    monkeypatch.setenv("DERIBIT_MM_INVENTORY_WITHDRAW", "0")
    monkeypatch.setenv("DERIBIT_MM_QUOTE_MODEL", "join_as")
    eng = MarketMakerEngine(
        EngineConfig(
            max_layers=1,
            max_net_delta_btc=0.0005,
            max_position_btc=0.0,
            pct_lim_long=1.0,
            pct_lim_short=2.0,
            pct_qty_base=1e-6,
            quote_model="join_as",
        )
    )
    meta = InstrumentMeta("BTC-PERPETUAL", 0.5, contract_size=10.0)
    eng.ensure_symbols([meta.instrument_name])
    for _ in range(25):
        eng._bb[meta.instrument_name].update(50_000.0)
    intent = eng.compute_quotes(
        meta,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=0.001,
        position_size=0.0002,
        n_instruments=2,
        portfolio_net_delta_btc=0.00025,
    )
    assert intent.ask_reduce_only is True or any(
        getattr(a, "reduce_only", False) for a in intent.asks
    )
    # Soft band → bids suppressed (hedge asks) unless keep-close keeps bids (we're long → no).
    assert not intent.bids or all(not getattr(b, "reduce_only", False) for b in intent.bids)


def test_inventory_reduce_only_default_on(monkeypatch):
    monkeypatch.delenv("DERIBIT_MM_INVENTORY_REDUCE_ONLY", raising=False)
    assert inventory_reduce_only_enabled() is True
    monkeypatch.setenv("DERIBIT_MM_INVENTORY_REDUCE_ONLY", "0")
    assert inventory_reduce_only_enabled() is False


def test_tag_layers_close_side_only():
    layers = [
        QuoteLayer("sell", 50_000.0, 10.0, 0, reduce_only=False),
        QuoteLayer("sell", 50_010.0, 10.0, 1, reduce_only=False),
    ]
    out = tag_layers_reduce_only(
        layers,
        reduce_only=True,
        local_btc=0.0003,
        spot=50_000.0,
        min_order_usd=10.0,
        contract_size=10.0,
    )
    assert out and all(ly.reduce_only for ly in out)
    add = tag_layers_reduce_only(
        [QuoteLayer("buy", 49_990.0, 10.0, 0)],
        reduce_only=False,
        local_btc=0.0003,
        spot=50_000.0,
    )
    assert add and add[0].reduce_only is False


def test_tag_layers_keeps_one_lot_under_round():
    """size_currency * spot often lands just under 10 USD for a true 1-lot."""
    local = 0.00012962  # LIVE BTC-PERPETUAL residue (USD size=10)
    spot = 77145.0
    assert local * spot < 10.0  # documents the float trap
    out = tag_layers_reduce_only(
        [QuoteLayer("buy", 77140.0, 10.0, 0)],
        reduce_only=True,
        local_btc=local,
        spot=spot,
        min_order_usd=10.0,
        contract_size=10.0,
    )
    assert len(out) == 1
    assert out[0].reduce_only is True
    assert out[0].amount == 10.0


def test_cont_phi_does_not_soft_thin_ro_close():
    from deribit_mm.strategy.hedge_mm_overlays import (
        OverlayDecision,
        apply_overlay_quotes,
    )

    dec = OverlayDecision(bid_size_mult=0.35, ask_size_mult=1.0)
    ob, oa = apply_overlay_quotes(
        [(0, 77140.0, 10.0, True)],  # RO close
        [(0, 77150.0, 10.0, False)],
        decision=dec,
        mid=77145.0,
        tick=0.5,
        best_bid=77140.0,
        best_ask=77150.0,
        contract_step=10.0,
        min_order=10.0,
    )
    assert len(ob) == 1 and ob[0][2] == 10.0 and ob[0][3] is True
    assert len(oa) == 1 and oa[0][2] == 10.0


def test_engine_inventory_ro_without_xs(monkeypatch):
    """Closing asks RO when long even with XS hedge master off."""
    monkeypatch.setenv("DERIBIT_MM_XS_DELTA_HEDGE", "0")
    monkeypatch.setenv("DERIBIT_MM_XS_REDUCE_ONLY", "0")
    monkeypatch.setenv("DERIBIT_MM_INVENTORY_REDUCE_ONLY", "1")
    monkeypatch.setenv("DERIBIT_MM_INVENTORY_WITHDRAW", "0")
    monkeypatch.setenv("DERIBIT_MM_QUOTE_MODEL", "join_as")
    monkeypatch.setenv("DERIBIT_MM_CONT_PHI", "0")
    eng = MarketMakerEngine(
        EngineConfig(
            max_layers=1,
            max_net_delta_btc=0.001,
            max_position_btc=0.0,
            pct_lim_long=1.0,
            pct_lim_short=2.0,
            pct_qty_base=1e-6,
            quote_model="join_as",
        )
    )
    meta = InstrumentMeta("BTC-PERPETUAL", 0.5, contract_size=10.0)
    eng.ensure_symbols([meta.instrument_name])
    for _ in range(25):
        eng._bb[meta.instrument_name].update(50_000.0)
    intent = eng.compute_quotes(
        meta,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=0.001,
        position_size=0.0002,
        n_instruments=1,
        portfolio_net_delta_btc=0.0002,
    )
    assert intent.ask_reduce_only is True
    assert intent.asks and all(a.reduce_only for a in intent.asks)
    assert intent.bids and all(not b.reduce_only for b in intent.bids)


def test_engine_inventory_ro_off_leaves_add_unflagged(monkeypatch):
    monkeypatch.setenv("DERIBIT_MM_XS_DELTA_HEDGE", "0")
    monkeypatch.setenv("DERIBIT_MM_XS_REDUCE_ONLY", "0")
    monkeypatch.setenv("DERIBIT_MM_INVENTORY_REDUCE_ONLY", "0")
    monkeypatch.setenv("DERIBIT_MM_INVENTORY_WITHDRAW", "0")
    monkeypatch.setenv("DERIBIT_MM_QUOTE_MODEL", "join_as")
    monkeypatch.setenv("DERIBIT_MM_CONT_PHI", "0")
    eng = MarketMakerEngine(
        EngineConfig(
            max_layers=1,
            max_net_delta_btc=0.001,
            max_position_btc=0.0,
            pct_lim_long=1.0,
            pct_lim_short=2.0,
            pct_qty_base=1e-6,
            quote_model="join_as",
        )
    )
    meta = InstrumentMeta("BTC-PERPETUAL", 0.5, contract_size=10.0)
    eng.ensure_symbols([meta.instrument_name])
    for _ in range(25):
        eng._bb[meta.instrument_name].update(50_000.0)
    intent = eng.compute_quotes(
        meta,
        bid=50_000.0,
        ask=50_001.0,
        spot=50_000.0,
        equity_btc=0.001,
        position_size=0.0002,
        n_instruments=1,
        portfolio_net_delta_btc=0.0002,
    )
    assert intent.ask_reduce_only is False
    assert intent.asks and all(not a.reduce_only for a in intent.asks)


# --- dust inventory must read as flat -----------------------------------------
#
# Regression: a ~6e-8 BTC (~$0.007) residue tagged the closing side reduce-only,
# tag_layers_reduce_only could not size a clip that small (contract step is
# 10 USD), and the "no naked add side" guard then blanked the other side too —
# NOQUOTE on 88.5% of LIVE quote cycles.


def _ro_engine(*, max_layers: int = 1) -> MarketMakerEngine:
    return MarketMakerEngine(
        EngineConfig(
            max_layers=max_layers,
            max_net_delta_btc=0.001,
            max_position_btc=0.0,
            pct_lim_long=1.0,
            pct_lim_short=2.0,
            pct_qty_base=1e-6,
            quote_model="join_as",
        )
    )


def _quote(eng: MarketMakerEngine, position: float, *, spot: float = 50_000.0):
    meta = InstrumentMeta("BTC-PERPETUAL", 0.5, contract_size=10.0)
    eng.ensure_symbols([meta.instrument_name])
    for _ in range(25):
        eng._bb[meta.instrument_name].update(spot)
    return eng.compute_quotes(
        meta,
        bid=spot,
        ask=spot + 1.0,
        spot=spot,
        equity_btc=0.001,
        position_size=position,
        n_instruments=1,
        portfolio_net_delta_btc=position,
    )


def _live_ro_env(monkeypatch, *, inventory_ro: str = "1") -> None:
    """LIVE fair_tox reduce-only posture (XS master + XS RO both armed)."""
    monkeypatch.setenv("DERIBIT_MM_XS_DELTA_HEDGE", "1")
    monkeypatch.setenv("DERIBIT_MM_XS_REDUCE_ONLY", "1")
    monkeypatch.setenv("DERIBIT_MM_XS_PREFER_CLOSE", "1")
    monkeypatch.setenv("DERIBIT_MM_INVENTORY_REDUCE_ONLY", inventory_ro)
    monkeypatch.setenv("DERIBIT_MM_INVENTORY_WITHDRAW", "0")
    monkeypatch.setenv("DERIBIT_MM_QUOTE_MODEL", "join_as")
    monkeypatch.setenv("DERIBIT_MM_CONT_PHI", "0")


def test_dust_threshold_is_one_contract_step_in_btc():
    # 10 USD lot: 2e-4 BTC at $50k, 8.85e-5 BTC at $113k — holds at any spot.
    assert dust_threshold_btc(spot=50_000.0) == 0.99 * 10.0 / 50_000.0
    assert dust_threshold_btc(spot=113_000.0) < dust_threshold_btc(spot=50_000.0)
    # A 100 USD contract step needs ten times the position to be closable.
    big = dust_threshold_btc(spot=50_000.0, contract_size=100.0, min_order_usd=100.0)
    assert abs(big - 10.0 * dust_threshold_btc(spot=50_000.0)) < 1e-15
    # No usable price → fall back to the old exact-zero epsilon.
    assert dust_threshold_btc(spot=0.0) == 1e-15


def test_is_dust_position_spans_the_live_residues():
    for pos in (6e-8, 2e-8, -6e-8, 2.6e-6):
        assert is_dust_position(pos, spot=113_000.0) is True
    # One whole lot at the same spot is real inventory.
    assert is_dust_position(10.0 / 113_000.0, spot=113_000.0) is False


def test_dust_position_reads_as_flat_for_ro_flags():
    dust = dust_threshold_btc(spot=113_000.0)
    assert local_reduce_only_flags(6e-8, dust_btc=dust) == (False, False)
    assert local_reduce_only_flags(-6e-8, dust_btc=dust) == (False, False)
    assert local_reduce_only_flags(0.0004, dust_btc=dust) == (False, True)
    assert local_reduce_only_flags(-0.0004, dust_btc=dust) == (True, False)


def test_plan_instrument_dust_does_not_commandeer_close_side():
    cfg = XsDeltaConfig(enabled=True, inventory_withdraw=False)
    dust = dust_threshold_btc(spot=113_000.0)
    plan = plan_instrument(
        instrument="BTC-PERPETUAL",
        local_btc=6e-8,
        net_delta=6e-8,
        band="ok",
        hedge=None,
        soft_band=0.0006,
        hard_band=0.001,
        config=cfg,
        nbids=1,
        nasks=1,
        dust_btc=dust,
    )
    assert plan.bid_reduce_only is False
    assert plan.ask_reduce_only is False
    assert plan.closes_portfolio is False
    assert plan.place_bids and plan.place_asks


def test_engine_dust_position_quotes_both_sides(monkeypatch):
    _live_ro_env(monkeypatch)
    intent = _quote(_ro_engine(), 6e-8)
    assert intent.no_trade is False
    assert intent.bids and intent.asks
    assert intent.bid_reduce_only is False
    assert intent.ask_reduce_only is False
    assert all(not ly.reduce_only for ly in intent.bids + intent.asks)


def test_engine_dust_short_position_quotes_both_sides(monkeypatch):
    _live_ro_env(monkeypatch)
    intent = _quote(_ro_engine(), -6e-8)
    assert intent.no_trade is False
    assert intent.bids and intent.asks


def test_engine_real_position_still_gets_ro_close(monkeypatch):
    # 0.00025 BTC at $50k = $12.50 — above one 10 USD lot, so genuinely closable.
    _live_ro_env(monkeypatch)
    intent = _quote(_ro_engine(), 0.00025)
    assert intent.ask_reduce_only is True
    assert intent.asks and all(a.reduce_only for a in intent.asks)
    assert intent.bids and not any(b.reduce_only for b in intent.bids)


def test_engine_real_short_position_still_gets_ro_close(monkeypatch):
    _live_ro_env(monkeypatch)
    intent = _quote(_ro_engine(), -0.00025)
    assert intent.bid_reduce_only is True
    assert intent.bids and all(b.reduce_only for b in intent.bids)


def test_inventory_ro_env_flag_disarms_under_live_xs_posture(monkeypatch):
    """The documented kill switch was a no-op while XS RO was armed."""
    _live_ro_env(monkeypatch, inventory_ro="0")
    intent = _quote(_ro_engine(), 0.00025)
    assert intent.ask_reduce_only is False
    assert intent.bid_reduce_only is False
    assert intent.asks and not any(a.reduce_only for a in intent.asks)
    assert intent.bids and not any(b.reduce_only for b in intent.bids)


def test_inventory_ro_env_flag_reaches_xs_config(monkeypatch):
    monkeypatch.setenv("DERIBIT_MM_XS_DELTA_HEDGE", "1")
    monkeypatch.setenv("DERIBIT_MM_XS_REDUCE_ONLY", "1")
    monkeypatch.setenv("DERIBIT_MM_INVENTORY_REDUCE_ONLY", "0")
    assert XsDeltaConfig.from_env().close_side_ro is False
    monkeypatch.setenv("DERIBIT_MM_INVENTORY_REDUCE_ONLY", "1")
    assert XsDeltaConfig.from_env().close_side_ro is True


def test_cont_phi_soft_size_stays_on_contract_step():
    """Cont-φ must never emit amt=4/5/7/9 (Deribit rejects non-multiples)."""
    from deribit_mm.strategy.hedge_mm_overlays import (
        OverlayDecision,
        apply_overlay_quotes,
    )

    dec = OverlayDecision(bid_size_mult=0.35, ask_size_mult=0.675)
    for amount in (10.0, 15.0, 20.0, 30.0, 45.0, 100.0):
        ob, oa = apply_overlay_quotes(
            [(0, 49_990.0, amount, False)],
            [(0, 50_010.0, amount, False)],
            decision=dec,
            mid=50_000.0,
            tick=0.5,
            best_bid=49_990.0,
            best_ask=50_010.0,
            contract_step=10.0,
            min_order=10.0,
        )
        for _, _, amt, _ in list(ob) + list(oa):
            assert amt % 10.0 == 0.0 and amt >= 10.0
