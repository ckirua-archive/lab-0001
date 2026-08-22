"""Tests for tick-clock liq-reversal fill / markout helpers."""

from __future__ import annotations

from kraken_mm.research.run_liq_reversal_tick_equity import (
    TradePrint,
    build_second_bars,
    price_at_or_after,
    tick_wick_proxy_prints,
    trade_through_fill,
)
from kraken_mm.strategy.liq_reversal import parse_kraken_liq_trade


def test_trade_through_requires_aggressor():
    bid_hit = TradePrint(ts=1.0, price=99.0, size=1.0, side="sell")
    bid_wrong = TradePrint(ts=1.0, price=99.0, size=1.0, side="buy")
    assert trade_through_fill(quote_side="buy", quote_px=100.0, trade=bid_hit)
    assert not trade_through_fill(quote_side="buy", quote_px=100.0, trade=bid_wrong)

    ask_lift = TradePrint(ts=1.0, price=101.0, size=1.0, side="buy")
    ask_wrong = TradePrint(ts=1.0, price=101.0, size=1.0, side="sell")
    assert trade_through_fill(quote_side="sell", quote_px=100.0, trade=ask_lift)
    assert not trade_through_fill(quote_side="sell", quote_px=100.0, trade=ask_wrong)


def test_trade_through_equality_is_through():
    """Gateway-style: trade at the resting price counts as through."""
    assert trade_through_fill(
        quote_side="buy",
        quote_px=100.0,
        trade=TradePrint(ts=1.0, price=100.0, size=1.0, side="sell"),
    )
    assert trade_through_fill(
        quote_side="sell",
        quote_px=100.0,
        trade=TradePrint(ts=1.0, price=100.0, size=1.0, side="buy"),
    )


def test_trade_through_optional_tick_improvement():
    assert not trade_through_fill(
        quote_side="buy",
        quote_px=100.0,
        trade=TradePrint(ts=1.0, price=100.0, size=1.0, side="sell"),
        tick=0.5,
    )
    assert trade_through_fill(
        quote_side="buy",
        quote_px=100.0,
        trade=TradePrint(ts=1.0, price=99.5, size=1.0, side="sell"),
        tick=0.5,
    )


def test_price_at_or_after_markout():
    ts = [10.0, 11.0, 15.0, 40.0]
    px = [100.0, 101.0, 102.0, 110.0]
    assert price_at_or_after(10.0, ts, px) == 100.0
    assert price_at_or_after(11.5, ts, px) == 102.0  # first at/after → 15s
    assert price_at_or_after(5.0, ts, px) == 100.0
    assert price_at_or_after(50.0, ts, px) == 110.0  # clamp to last
    assert price_at_or_after(1.0, [], []) is None


def test_build_second_bars_skips_empty_seconds():
    trades = [
        TradePrint(ts=1000.2, price=10.0, size=1.0, side="buy"),
        TradePrint(ts=1000.8, price=12.0, size=1.0, side="sell"),
        TradePrint(ts=1002.1, price=11.0, size=2.0, side="buy"),
    ]
    bars = build_second_bars(trades, step_s=1.0)
    assert len(bars) == 2
    assert bars[0].ts == 1000.0
    assert bars[0].open == 10.0 and bars[0].high == 12.0 and bars[0].low == 10.0
    assert bars[0].close == 12.0
    assert bars[1].ts == 1002.0
    assert bars[1].close == 11.0


def test_tick_wick_proxy_not_1m_and_labeled():
    # Synthetic 5s window with a deep lower wick + enough notional.
    trades = []
    base = 1_000_000.0
    for i, (px, sz, side) in enumerate(
        [
            (100.0, 80.0, "sell"),
            (99.5, 80.0, "sell"),
            (98.0, 120.0, "sell"),
            (99.0, 80.0, "buy"),
            (100.0, 80.0, "buy"),
        ]
    ):
        trades.append(TradePrint(ts=base + 0.1 * i, price=px, size=sz, side=side))
    prints = tick_wick_proxy_prints(
        trades, symbol="PF_XBTUSD", underlying="XBT", window_s=5.0
    )
    assert prints, "expected tick wick-proxy prints on deep short-window wick"
    assert all(p.source == "tick_wick_proxy" for p in prints)
    assert all(p.ts - base < 5.0 for p in prints)


def test_parse_kraken_partial_liquidation_iso_ts():
    p = parse_kraken_liq_trade(
        {
            "type": "partial liquidation",
            "symbol": "PF_XBTUSD",
            "side": "sell",
            "price": 70000.0,
            "size": 0.01,
            "time": "2026-08-21T18:50:18.790Z",
            "uid": "abc",
        },
        symbol="PF_XBTUSD",
    )
    assert p is not None
    assert p.source == "kraken"
    assert p.side == "sell"
    assert abs(p.notional - 700.0) < 1e-9
    assert p.ts > 1e9
