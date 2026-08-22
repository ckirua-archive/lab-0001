"""Unit tests for paper fill / BBO cross / trade-through logic."""

from __future__ import annotations

import random

from kraken_mm.sim.gateway import BookSnap, PaperOrder, SimAccount
from kraken_mm.strategy.engine import QuoteIntent, QuoteLayer


def _book(sym: str, bid: float, ask: float, last: float = 0.0) -> BookSnap:
    return BookSnap(sym, bid, ask, 0.5 * (bid + ask), ts=1.0, last=last)


def test_bbo_cross_fills_buy():
    acct = SimAccount()
    acct.orders["1"] = PaperOrder("1", "PF_XBTUSD", "buy", price=100.0, size=0.01)
    fills = acct.match_touch(
        {"PF_XBTUSD": _book("PF_XBTUSD", 99.0, 99.5)},
        ts=1.0,
        fill_prob=0.0,
        rng=random.Random(0),
    )
    assert len(fills) == 1
    assert fills[0].reason == "bbo_cross"
    assert fills[0].side == "buy"
    assert acct.position("PF_XBTUSD") == 0.01
    assert "1" not in acct.orders


def test_bbo_cross_fills_sell():
    acct = SimAccount()
    acct.orders["1"] = PaperOrder("1", "PF_XBTUSD", "sell", price=100.0, size=0.01)
    fills = acct.match_touch(
        {"PF_XBTUSD": _book("PF_XBTUSD", 100.5, 101.0)},
        ts=1.0,
        fill_prob=0.0,
        rng=random.Random(0),
    )
    assert len(fills) == 1
    assert fills[0].reason == "bbo_cross"
    assert acct.position("PF_XBTUSD") == -0.01


def test_trade_through_buy():
    acct = SimAccount()
    acct.orders["1"] = PaperOrder("1", "PF_XBTUSD", "buy", price=100.0, size=0.02)
    # BBO does not cross (ask above quote), but last traded through
    fills = acct.match_touch(
        {"PF_XBTUSD": _book("PF_XBTUSD", 100.5, 101.0, last=99.5)},
        ts=2.0,
        fill_prob=0.0,
        rng=random.Random(0),
        last_trades={"PF_XBTUSD": 99.5},
    )
    assert len(fills) == 1
    assert fills[0].reason == "trade_through"
    assert fills[0].price <= 100.0


def test_no_fill_when_away():
    acct = SimAccount()
    acct.orders["1"] = PaperOrder("1", "PF_XBTUSD", "buy", price=90.0, size=0.01)
    fills = acct.match_touch(
        {"PF_XBTUSD": _book("PF_XBTUSD", 99.0, 100.0, last=99.5)},
        ts=1.0,
        fill_prob=0.0,
        rng=random.Random(0),
        last_trades={"PF_XBTUSD": 99.5},
    )
    assert fills == []
    assert "1" in acct.orders


def test_sticky_book_last_does_not_trade_through() -> None:
    """book.last alone must not arm trade-through (public ticker last is sticky)."""
    acct = SimAccount()
    acct.orders["1"] = PaperOrder("1", "PF_ETHUSD", "buy", price=100.0, size=0.01)
    fills = acct.match_touch(
        {"PF_ETHUSD": _book("PF_ETHUSD", 99.0, 101.0, last=99.0)},
        ts=1.0,
        fill_prob=0.0,
        rng=random.Random(0),
        last_trades={},  # no fresh print this step
    )
    assert fills == []
    assert "1" in acct.orders


def test_replace_quotes_and_near_touch():
    acct = SimAccount()
    intent = QuoteIntent(
        symbol="PF_ETHUSD",
        bids=[QuoteLayer(side="buy", price=2000.0, size=0.001)],
        asks=[QuoteLayer(side="sell", price=2010.0, size=0.001)],
        reason="test",
        band="ok",
    )
    placed = acct.replace_quotes(intent)
    assert len(placed) == 2
    # Force near-touch with fill_prob=1
    fills = acct.match_touch(
        {"PF_ETHUSD": _book("PF_ETHUSD", 2000.0, 2010.0)},
        ts=1.0,
        fill_prob=1.0,
        rng=random.Random(1),
    )
    assert len(fills) >= 1


def test_hybrid_last_trades_are_edge_triggered() -> None:
    """Sticky public last must not re-arm trade-through every poll."""
    from kraken_mm.sim.gateway import HybridBookFeed
    from kraken_mm.sim.public_md import PublicTicker, PublicTrade
    from kraken_mm.strategy.instruments import InstrumentSpec

    class _Md:
        def __init__(self) -> None:
            self.n = 0
            self.trades = [
                PublicTrade("PF_ETHUSD", 100.0, 1.0, "sell", ts=1.0),
            ]

        def tickers(self, symbols: list[str] | None = None) -> dict[str, PublicTicker]:
            del symbols
            return {
                "PF_ETHUSD": PublicTicker(
                    "PF_ETHUSD", bid=99.0, ask=101.0, mid=100.0, last=100.0, mark=100.0, ts=1.0
                )
            }

        def recent_trades(self, symbol: str, **kwargs: object) -> list[PublicTrade]:
            del symbol, kwargs
            self.n += 1
            return list(self.trades)

    md = _Md()
    feed = HybridBookFeed(
        [InstrumentSpec(symbol="PF_ETHUSD", underlying="ETH", kind="perp", tick_size=0.05)],
        md=md,
        require_pf=False,
        poll_trades=True,
    )
    feed.step(0.5)
    assert feed.last_trades() == {}  # bootstrap watermark only
    feed.step(0.5)
    assert feed.last_trades() == {}  # same history, still no new print

    md.trades.append(PublicTrade("PF_ETHUSD", 98.5, 1.0, "sell", ts=2.0))
    feed.step(0.5)
    assert feed.last_trades() == {"PF_ETHUSD": 98.5}
    assert feed.last_trades() == {}  # consumed
