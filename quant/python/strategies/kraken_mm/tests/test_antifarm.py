"""Anti-farm: post-fill same-level avoid."""

from __future__ import annotations

from kraken_mm.strategy import (
    AntifarmConfig,
    LastFill,
    apply_antifarm,
    reverse_cap_price,
    reverse_gross_edge_bps,
    unsafe_reverse,
)
from kraken_mm.strategy.engine import QuoteIntent, QuoteLayer


def test_reverse_cap_after_sell():
    fill = LastFill("PF_XBTUSD", "sell", 73000.0, mono=0.0)
    side, cap = reverse_cap_price(fill, tick=1.0, min_edge_bps=4.0, ban_ticks=2)
    assert side == "buy"
    # min(73000*(1-4e-4)=72970.8, 73000-2)=72970 floor -> 72970
    assert cap <= 72971.0
    assert cap < 73000.0


def test_reverse_cap_after_buy():
    fill = LastFill("PF_XBTUSD", "buy", 73000.0, mono=0.0)
    side, cap = reverse_cap_price(fill, tick=1.0, min_edge_bps=4.0, ban_ticks=2)
    assert side == "sell"
    assert cap >= 73029.0


def test_apply_steps_bid_away_after_sell():
    intent = QuoteIntent(
        symbol="PF_XBTUSD",
        bids=[QuoteLayer("buy", 72995.0, 0.0001, 0)],
        asks=[QuoteLayer("sell", 73040.0, 0.0001, 0)],
        reason="as_join",
    )
    fill = LastFill("PF_XBTUSD", "sell", 73000.0, mono=10.0)
    cfg = AntifarmConfig(
        enabled=True,
        cooldown_s=60.0,
        min_edge_bps=4.0,
        maker_fee_bps=2.0,
        fee_buffer_bps=2.0,
        ban_ticks=2,
    )
    out, tag = apply_antifarm(
        intent, fill, now_mono=15.0, tick=1.0, cfg=cfg, ask=73010.0, bid=72990.0
    )
    assert tag is not None
    assert "antifarm" in out.reason
    assert out.bids == []
    assert out.asks[0].price == 73040.0
    assert "required_edge_bps=6.00" in tag


def test_apply_expired_noop():
    intent = QuoteIntent(
        symbol="PF_XBTUSD",
        bids=[QuoteLayer("buy", 72995.0, 0.0001, 0)],
        reason="as_join",
    )
    fill = LastFill("PF_XBTUSD", "sell", 73000.0, mono=0.0)
    cfg = AntifarmConfig(cooldown_s=5.0, min_edge_bps=4.0, ban_ticks=2)
    out, tag = apply_antifarm(intent, fill, now_mono=30.0, tick=1.0, cfg=cfg)
    assert tag is None
    assert out.bids[0].price == 72995.0


def test_antifarm_preserves_stink_outers():
    """Unsafe L0 is dropped; independently-safe stink rungs stay parked."""
    intent = QuoteIntent(
        symbol="PF_XBTUSD",
        bids=[
            QuoteLayer("buy", 72995.0, 0.0001, 0),
            QuoteLayer("buy", 72635.0, 0.0001, 1),  # ~50bps
            QuoteLayer("buy", 71905.0, 0.0001, 2),  # ~150bps
        ],
        asks=[QuoteLayer("sell", 73040.0, 0.0001, 0)],
        reason="as_join",
    )
    fill = LastFill("PF_XBTUSD", "sell", 73000.0, mono=10.0)
    cfg = AntifarmConfig(enabled=True, cooldown_s=20.0, min_edge_bps=4.0, ban_ticks=2)
    out, tag = apply_antifarm(
        intent, fill, now_mono=15.0, tick=1.0, cfg=cfg, ask=73010.0, bid=72990.0
    )
    assert tag is not None
    assert len(out.bids) == 2
    assert out.bids[0].price == 72635.0
    assert out.bids[1].price == 71905.0


def test_sell_fill_same_price_bid_is_blocked():
    intent = QuoteIntent(
        symbol="PF_XBTUSD",
        bids=[QuoteLayer("buy", 73000.0, 0.0001, 0)],
        asks=[],
        reason="as_join",
    )
    fill = LastFill("PF_XBTUSD", "sell", 73000.0, mono=10.0)
    out, tag = apply_antifarm(
        intent,
        fill,
        now_mono=11.0,
        tick=1.0,
        cfg=AntifarmConfig(maker_fee_bps=2.0, fee_buffer_bps=2.0),
    )
    assert out.bids == []
    assert tag is not None and "fill_side=sell" in tag


def test_buy_fill_same_price_ask_is_blocked():
    intent = QuoteIntent(
        symbol="PF_XBTUSD",
        bids=[],
        asks=[QuoteLayer("sell", 73000.0, 0.0001, 0)],
        reason="as_join",
    )
    fill = LastFill("PF_XBTUSD", "buy", 73000.0, mono=10.0)
    out, tag = apply_antifarm(
        intent,
        fill,
        now_mono=11.0,
        tick=1.0,
        cfg=AntifarmConfig(maker_fee_bps=2.0, fee_buffer_bps=2.0),
    )
    assert out.asks == []
    assert tag is not None and "fill_side=buy" in tag


def test_side_correct_round_trip_edge_equations():
    sell = LastFill("PF_XBTUSD", "sell", 100_000.0, mono=0.0)
    buy = LastFill("PF_XBTUSD", "buy", 100_000.0, mono=0.0)
    assert reverse_gross_edge_bps(sell, "buy", 99_900.0) == 10.0
    assert reverse_gross_edge_bps(sell, "buy", 100_100.0) == -10.0
    assert reverse_gross_edge_bps(buy, "sell", 100_100.0) == 10.0
    assert reverse_gross_edge_bps(buy, "sell", 99_900.0) == -10.0
    assert reverse_gross_edge_bps(sell, "sell", 100_100.0) is None


def test_memory_ttl_extends_beyond_short_cooldown():
    cfg = AntifarmConfig(
        cooldown_s=60.0,
        memory_ttl_s=900.0,
        maker_fee_bps=2.0,
        fee_buffer_bps=2.0,
    )
    fill = LastFill("PF_XBTUSD", "sell", 100_000.0, mono=0.0)
    blocked, edge, _ = unsafe_reverse(
        fill,
        side="buy",
        price=100_000.0,
        now_mono=120.0,
        tick=1.0,
        cfg=cfg,
    )
    assert blocked and edge == 0.0
    expired, _, _ = unsafe_reverse(
        fill,
        side="buy",
        price=100_000.0,
        now_mono=901.0,
        tick=1.0,
        cfg=cfg,
    )
    assert not expired
