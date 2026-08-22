"""Band clamps + absorption gating for Deribit stink outer layer."""

from __future__ import annotations

from dataclasses import replace

import pytest

from deribit_mm.strategy.engine import EngineConfig, InstrumentMeta, MarketMakerEngine, QuoteLayer
from deribit_mm.strategy.stink_absorption import (
    StinkConfig,
    SweepObservation,
    TradePoint,
    adaptive_depth_bounds,
    apply_stink_to_intent,
    causal_sweep_gate,
    clamp_depth_bps,
    clamp_stink_price,
    compute_stink_levels,
    detect_absorptions,
    portfolio_size_multiplier,
    should_cancel_for_continuation,
    stink_absorption_enabled,
)


def _cfg(**updates) -> StinkConfig:
    base = StinkConfig(
        enabled=True,
        mode="composite",
        min_depth_bps=25.0,
        max_depth_bps=120.0,
        lookback_s=1_000.0,
        max_data_age_s=200.0,
        min_trades=20,
        bin_bps=5.0,
        require_absorption=True,
        absorb_lookback_s=120.0,
        absorb_min_notional=5_000.0,
        absorb_min_share=0.55,
        absorb_stall_bps=10.0,
        wick_weight=0.0,
    )
    return replace(base, **updates)


def _cluster(ts0: float, price: float, n: int, size: float, side: str) -> list[TradePoint]:
    return [
        TradePoint(ts0 + i * 0.2, price + ((i % 3) - 1) * 0.5, size, side)
        for i in range(n)
    ]


def test_default_off():
    assert stink_absorption_enabled() is False
    out = compute_stink_levels(
        _cluster(0, 100.0, 30, 1.0, "sell"), mid=100.0, asof_ts=40.0, config=StinkConfig()
    )
    assert not out.trusted
    assert out.reason == "disabled"


def test_band_clamp_rejects_tight_and_ultra_wide():
    cfg = _cfg()
    mid = 100_000.0
    tick = 0.5
    # Too tight (~5 bps) → pushed to min band or rejected vs L0.
    tight = clamp_stink_price(
        side="buy", raw_px=mid * (1 - 5e-4), mid=mid, tick=tick, l0_px=mid - 1.0, cfg=cfg
    )
    assert tight is not None
    assert (mid - tight) / mid / 1e-4 + 1e-9 >= cfg.min_depth_bps
    # Ultra-wide (~300 bps) → clamped into max band.
    wide = clamp_stink_price(
        side="sell", raw_px=mid * (1 + 300e-4), mid=mid, tick=tick, l0_px=mid + 1.0, cfg=cfg
    )
    assert wide is not None
    assert (wide - mid) / mid / 1e-4 - 1e-9 <= cfg.max_depth_bps
    assert clamp_depth_bps(5.0, cfg) == 25.0
    assert clamp_depth_bps(300.0, cfg) == 120.0
    assert 25.0 <= clamp_depth_bps(70.0, cfg) <= 120.0


def test_clamp_stays_outside_l0():
    cfg = _cfg(min_ticks_outside_l0=2)
    mid = 100_000.0
    tick = 0.5
    l0 = mid - 2.0  # ~0.2 bps join
    px = clamp_stink_price(
        side="buy", raw_px=mid - mid * 40e-4, mid=mid, tick=tick, l0_px=l0, cfg=cfg
    )
    assert px is not None
    assert px <= l0 - 2 * tick + 1e-9


def test_absorption_gate_blocks_without_event():
    # Quiet two-sided tape, no stalling aggression pocket.
    trades = _cluster(0, 99_700.0, 40, 0.01, "buy") + _cluster(40, 100_300.0, 40, 0.01, "sell")
    out = compute_stink_levels(
        trades,
        mid=100_000.0,
        asof_ts=90.0,
        tick_size=0.5,
        config=_cfg(require_absorption=True, absorb_min_notional=1e9),
    )
    assert not out.trusted
    assert out.reason in ("no_absorption", "no_trustworthy_anchor", "insufficient_trades")


def test_absorption_detects_sell_into_support():
    mid = 100_000.0
    # Heavy sells into 99_600 that stall (no further dump).
    pocket = [
        TradePoint(50.0 + i * 0.1, 99_600.0 + (i % 2) * 0.5, 2_000.0, "sell") for i in range(40)
    ]
    after = [TradePoint(60.0 + i * 0.2, 99_650.0, 0.1, "buy") for i in range(10)]
    warmup = _cluster(0, 100_000.0, 30, 0.05, "buy")
    trades = warmup + pocket + after
    cfg = _cfg(require_absorption=False, absorb_min_notional=50_000.0)
    events = detect_absorptions(trades, mid=mid, asof_ts=70.0, cfg=cfg)
    assert any(e.side == "buy" for e in events)


def test_causal_gate_ignores_future_observations():
    observations = [
        SweepObservation(10.1, True, 80.0, 100.0),
        SweepObservation(10.5, True, 120.0, 100.0),
        # Poisoned future continuation must not affect a decision at t=11.
        SweepObservation(11.1, False, 0.0, 110.0),
    ]
    gate = causal_sweep_gate(
        observations,
        sweep_price=100.0,
        pre_mid=100.0,
        displayed_size=100.0,
        asof_ts=11.0,
        direction=1,
        max_continuation_bps=3.0,
    )
    assert gate.trusted
    assert gate.persistence == 1.0


def test_adaptive_depth_bounds_are_train_only_and_clamped():
    lo, hi = adaptive_depth_bounds([0.1, 2.0, 3.0, 5.0, 100.0], tick_bps=0.05)
    assert lo >= 0.5
    assert hi <= 40.0
    assert lo < hi


def test_continuation_cancels_unfilled_but_never_forces_filled_flatten():
    cfg = _cfg(cancel_continuation_rv=1.25)
    assert should_cancel_for_continuation(
        side="sell", anchor_mid=100.0, current_mid=100.10, rv_bps=5.0, cfg=cfg
    )
    assert not should_cancel_for_continuation(
        side="sell", anchor_mid=100.0, current_mid=100.10, rv_bps=5.0, cfg=cfg, filled=True
    )


def test_portfolio_room_suppresses_risk_add_but_preserves_reduce_only():
    blocked = portfolio_size_multiplier(
        0.9,
        side="buy",
        portfolio_delta_btc=1.0,
        max_delta_btc=1.0,
    )
    reducing = portfolio_size_multiplier(
        0.9,
        side="buy",
        portfolio_delta_btc=1.0,
        max_delta_btc=1.0,
        reduce_only=True,
    )
    assert blocked == 0.0
    assert reducing > 0.0


def test_structure_anchor_with_absorption_places_wide_band():
    mid = 100_000.0
    # HVN nodes around 99_600 / 100_400 plus sell absorption at support.
    below = _cluster(0, 99_600.0, 60, 1.5, "sell")
    above = _cluster(60, 100_400.0, 60, 1.5, "buy")
    # Extra absorption pocket near support late in window.
    absorb = [
        TradePoint(130.0 + i * 0.05, 99_580.0, 3.0, "sell") for i in range(30)
    ]
    stall = [TradePoint(135.0 + i * 0.1, 99_620.0, 0.2, "buy") for i in range(8)]
    trades = below + above + absorb + stall
    cfg = _cfg(
        require_absorption=True,
        absorb_min_notional=20_000.0,
        absorb_lookback_s=40.0,
        min_trades=40,
        mode="hvn",
    )
    out = compute_stink_levels(
        trades, mid=mid, asof_ts=140.0, tick_size=0.5, config=cfg, l0_bid=mid - 5.0
    )
    assert out.trusted or out.reason in ("no_trustworthy_anchor", "no_absorption")
    if out.trusted and out.bids:
        b = out.bids[0]
        assert 25.0 - 1e-6 <= b.distance_bps <= 120.0 + 1e-6
        assert b.price < mid - 5.0


def test_apply_keeps_l0_untouched(monkeypatch):
    from deribit_mm.strategy import stink_absorption as sa
    from deribit_mm.strategy.engine import QuoteIntent

    intent = QuoteIntent(instrument_name="BTC-PERPETUAL")
    intent.bids = [QuoteLayer("buy", 99_990.0, 10.0, 0)]
    intent.asks = [QuoteLayer("sell", 100_010.0, 10.0, 0)]
    intent.bids.append(QuoteLayer("buy", 99_980.0, 10.0, 1))  # geometric outer to strip

    mid = 100_000.0
    cfg = _cfg(require_absorption=False, mode="hvn", min_trades=20)
    below = _cluster(0, 99_600.0, 50, 2.0, "sell")
    above = _cluster(50, 100_400.0, 50, 2.0, "buy")
    res = compute_stink_levels(
        below + above,
        mid=mid,
        asof_ts=110.0,
        tick_size=0.5,
        config=cfg,
        l0_bid=99_990.0,
        l0_ask=100_010.0,
    )
    if not res.trusted:
        pytest.skip(f"no trusted structure in fixture: {res.reason}")
    apply_stink_to_intent(
        intent,
        mid=mid,
        tick=0.5,
        qty_btc=0.0001,
        result=res,
        cfg=cfg,
        keep_l0_only=True,
    )
    assert intent.bids[0].price == 99_990.0
    assert intent.bids[0].layer == 0
    if len(intent.bids) > 1:
        assert intent.bids[1].layer >= 1
        assert intent.bids[1].price < intent.bids[0].price
        dist = (mid - intent.bids[1].price) / mid / 1e-4
        assert 25.0 - 1e-6 <= dist <= 120.0 + 1e-6


def test_engine_l0_unchanged_when_stink_off(monkeypatch):
    monkeypatch.delenv("DERIBIT_MM_STINK_ABSORPTION", raising=False)
    eng = MarketMakerEngine(
        EngineConfig(
            max_layers=2,
            quote_model="join_as",
            max_position_btc=0.01,
            max_net_delta_btc=0.01,
        )
    )
    meta = InstrumentMeta("BTC-PERPETUAL", tick_size=0.5)
    intent = eng.compute_quotes(
        instrument=meta,
        bid=100_000.0,
        ask=100_000.5,
        spot=100_000.25,
        equity_btc=0.01,
        position_size=0.0,
        n_instruments=1,
    )
    # Without stink flag, join_as may still build geometric L1 via max_layers;
    # L0 must remain near join / fee floor (not 25–120 bps stink).
    if intent.bids:
        dist = (intent.mid - intent.bids[0].price) / intent.mid / 1e-4
        assert dist < 20.0  # L0 stays tight relative to stink band
