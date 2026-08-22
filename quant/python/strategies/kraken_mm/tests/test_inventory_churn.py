"""Inventory flip / PF+FF churn mitigations (pure, no I/O)."""

from __future__ import annotations

from kraken_mm.strategy.engine import EngineConfig, MarketMakerEngine, QuoteIntent, QuoteLayer
from kraken_mm.strategy.instruments import catalog_from_symbols
from kraken_mm.strategy.inventory_churn import (
    FlipCooldownState,
    active_flip_block_side,
    apply_ff_join_stagger,
    apply_ff_skip_add,
    apply_flip_block,
    scale_skew_bps,
    update_flip_cooldown,
)


def test_flip_cooldown_arms_on_through_flat():
    s = FlipCooldownState()
    s = update_flip_cooldown(s, net=0.01, now=0.0, cooldown_s=30.0)
    s = update_flip_cooldown(s, net=0.0, now=1.0, cooldown_s=30.0)
    s = update_flip_cooldown(s, net=-0.01, now=2.0, cooldown_s=30.0)
    assert s.block_add_side == "ask"
    assert active_flip_block_side(s, now=10.0) == "ask"
    assert active_flip_block_side(s, now=40.0) is None


def test_flip_cooldown_direct_sign_flip():
    s = FlipCooldownState(prev_sign=1)
    s = update_flip_cooldown(s, net=-0.02, now=5.0, cooldown_s=20.0)
    assert s.block_add_side == "ask"
    assert s.block_until == 25.0


def test_flip_block_keeps_ro():
    intent = QuoteIntent(
        symbol="PF_ETHUSD",
        bids=[QuoteLayer("buy", 100.0, 0.001, 0, reduce_only=True)],
        asks=[QuoteLayer("sell", 101.0, 0.001, 0, reduce_only=False)],
    )
    out = apply_flip_block(intent, "ask")
    assert out.bids and out.bids[0].reduce_only
    assert not out.asks
    assert out.reason == "flip_cooldown"


def test_ff_stagger_and_skip_add():
    specs = catalog_from_symbols(["PF_ETHUSD", "FF_ETHUSD_260925"])
    eng = MarketMakerEngine(
        EngineConfig(
            pf_first=True,
            ff_join_extra_bps=10.0,
            ff_skip_add=True,
            max_book_spread_bps=100.0,
            clip_coin=0.002,
            max_position_coin=0.05,
            max_net_delta_coin=0.04,
        )
    )
    ff = eng.compute_quotes(
        specs[1],
        bid=2535.0,
        ask=2537.0,
        spot=2536.0,
        position_size=-0.004,
        n_instruments=2,
        portfolio_net_delta=-0.006,
    )
    # Short → add is ask; FF_SKIP_ADD blanks non-RO asks.
    assert not any(not ly.reduce_only for ly in ff.asks)
    assert any(ly.reduce_only for ly in ff.bids)


def test_scale_skew_only_when_invented():
    assert scale_skew_bps(4.0, net=0.0, mult=2.0) == 4.0
    assert scale_skew_bps(4.0, net=-0.01, mult=2.0) == 8.0
