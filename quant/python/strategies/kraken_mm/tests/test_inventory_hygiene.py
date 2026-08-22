"""Inventory hygiene hooks: toxic withdraw, strict flat, mid-follow thresh."""

from __future__ import annotations

from kraken_mm.event_loop import MmEventLoop, MmEventLoopConfig
from kraken_mm.strategy.engine import EngineConfig, MarketMakerEngine
from kraken_mm.strategy.instruments import InstrumentSpec
from kraken_mm.strategy.inventory_toxicity import (
    ToxicInventoryConfig,
    ToxicInventoryGate,
)


def _cfg(**kwargs) -> EngineConfig:
    base = dict(
        quote_model="join_as",
        max_layers=5,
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
        layer_offset_bps=(0.0, 8.0, 20.0, 40.0, 80.0),
        early_soft_frac=0.5,
        max_same_side_non_ro=5,
        inventory_skew_bps=5.0,
        portfolio_skew_bps=8.0,
    )
    base.update(kwargs)
    return EngineConfig(**base)


def _perp() -> InstrumentSpec:
    return InstrumentSpec("PF_XBTUSD", "XBT", "perp", tick_size=1.0)


def test_toxic_inv_withdraw_blanks_add_keeps_ro():
    soft = 0.0006
    net = 0.4 * soft  # long inventory, still ok band
    eng = MarketMakerEngine(
        _cfg(toxic_inv_withdraw=True, early_soft_frac=0.5, inv_outer_first=True)
    )
    mid = 77_000.0
    kwargs = dict(
        bid=mid - 1.0,
        ask=mid + 1.0,
        spot=mid,
        position_size=net,
        n_instruments=1,
        portfolio_net_delta=net,
        equity_coin=0.01,
    )
    off = eng.compute_quotes(_perp(), toxic_active=False, **kwargs)
    assert any(not ly.reduce_only for ly in off.bids), "add bids present when not toxic"
    on = eng.compute_quotes(_perp(), toxic_active=True, **kwargs)
    assert on.reason == "toxic_inv_withdraw"
    assert all(ly.reduce_only for ly in on.bids) or not on.bids
    assert any(ly.reduce_only for ly in on.asks), "closing asks remain"


def test_strict_flat_early_soft_close_only():
    soft = 0.0006
    net = 0.55 * soft  # above early_soft 0.5
    eng = MarketMakerEngine(
        _cfg(strict_flat_early_soft=True, early_soft_frac=0.5, inv_outer_first=False)
    )
    mid = 77_000.0
    intent = eng.compute_quotes(
        _perp(),
        bid=mid - 1.0,
        ask=mid + 1.0,
        spot=mid,
        position_size=net,
        n_instruments=1,
        portfolio_net_delta=net,
        equity_coin=0.01,
    )
    assert intent.reason == "strict_flat"
    assert not any(not ly.reduce_only for ly in intent.bids)
    assert any(ly.reduce_only for ly in intent.asks)


def test_toxic_gate_arms_on_adverse_markout():
    g = ToxicInventoryGate(
        ToxicInventoryConfig(enabled=True, adverse_markout_bps=2.0, cooldown=3)
    )
    assert not g.active
    g.on_fill(side="buy", notional=100.0, markout_bps=-3.0)
    assert g.active
    assert g.reason == "adverse_markout"


def test_mid_follow_requote_threshold_default_off():
    loop = MmEventLoop(
        config=MmEventLoopConfig(
            mid_drift_bps=1.5, mid_follow_requote_bps=0.0, requote_min_ms=0.0
        )
    )
    loop.mark_quoted("PF_XBTUSD", 100.0)
    # 1.0 bps move — below legacy 1.5 → no requote
    assert not loop.should_requote("PF_XBTUSD", 100.0 * (1 + 1.0e-4), "ticker")
    # 2.0 bps move — above 1.5 → requote
    assert loop.should_requote("PF_XBTUSD", 100.0 * (1 + 2.0e-4), "ticker")


def test_mid_follow_requote_when_enabled():
    loop = MmEventLoop(
        config=MmEventLoopConfig(
            mid_drift_bps=10.0, mid_follow_requote_bps=3.0, requote_min_ms=0.0
        )
    )
    loop.mark_quoted("PF_XBTUSD", 100.0)
    # follow thresh 3bps overrides large mid_drift
    assert not loop.should_requote("PF_XBTUSD", 100.0 * (1 + 2.0e-4), "ticker")
    assert loop.should_requote("PF_XBTUSD", 100.0 * (1 + 3.5e-4), "ticker")


def test_toxic_and_strict_flags_default_off_in_config():
    from kraken_mm.config import MmConfig

    # Clear hygiene flags for this process snapshot via defaults on the dataclass
    cfg = MmConfig()
    assert cfg.toxic_inv_withdraw is False
    assert cfg.strict_flat_early_soft is False
    assert cfg.mid_follow_requote_bps == 0.0
    assert cfg.dense_offsets is False
