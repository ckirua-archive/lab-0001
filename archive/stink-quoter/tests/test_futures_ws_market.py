"""Unit tests for Futures public WS message parsing / cache (no live socket)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.futures.ws_market import (
    FuturesWsMarketFeed,
    _parse_ticker,
    _parse_trade,
)


def test_parse_ticker_mid():
    snap = _parse_ticker(
        {
            "feed": "ticker",
            "product_id": "PF_XBTUSD",
            "bid": 100.0,
            "ask": 102.0,
            "last": 101.0,
            "markPrice": 101.5,
            "time": 1_700_000_000_000,
        },
        now=time.time(),
    )
    assert snap is not None
    assert snap.pair == "PF_XBTUSD"
    assert snap.mid == pytest.approx(101.0)
    assert snap.ts == pytest.approx(1_700_000_000.0)


def test_parse_trade_side_and_ms_time():
    t = _parse_trade(
        {
            "product_id": "PF_ETHUSD",
            "side": "buy",
            "qty": 1.5,
            "price": 2000.0,
            "time": 1_700_000_000_500,
        }
    )
    assert t is not None
    assert t.side == "b"
    assert t.volume == pytest.approx(1.5)
    assert t.ts == pytest.approx(1_700_000_000.5)


def test_feed_handle_message_updates_cache():
    feed = FuturesWsMarketFeed(["PF_XBTUSD", "PF_ETHUSD"])
    feed._handle_message(
        {"event": "subscribed", "feed": "ticker", "product_ids": ["PF_XBTUSD"]}
    )
    assert feed.connected() is False  # connected flag set only on socket open
    # subscribed latch is set by event; healthy still needs last_msg + connected
    feed._handle_message(
        {
            "feed": "ticker",
            "product_id": "PF_XBTUSD",
            "bid": 10.0,
            "ask": 12.0,
            "last": 11.0,
            "time": time.time() * 1000.0,
        }
    )
    ticks = feed.tickers(["PF_XBTUSD"])
    assert "PF_XBTUSD" in ticks
    assert ticks["PF_XBTUSD"].mid == pytest.approx(11.0)

    feed._handle_message(
        {
            "feed": "trade",
            "product_id": "PF_XBTUSD",
            "side": "sell",
            "qty": 0.25,
            "price": 11.0,
            "time": time.time() * 1000.0,
        }
    )
    drained = feed.drain_trades()
    assert "PF_XBTUSD" in drained
    assert drained["PF_XBTUSD"][0].side == "s"
    assert feed.drain_trades() == {}


def test_wait_wakes_on_ticker():
    feed = FuturesWsMarketFeed(["PF_XBTUSD"])
    t0 = time.monotonic()

    def _push() -> None:
        time.sleep(0.05)
        feed._handle_message(
            {
                "feed": "ticker",
                "product_id": "PF_XBTUSD",
                "bid": 1.0,
                "ask": 2.0,
                "last": 1.5,
                "time": time.time() * 1000.0,
            }
        )

    import threading

    threading.Thread(target=_push, daemon=True).start()
    assert feed.wait(1.0) is True
    assert time.monotonic() - t0 < 0.8
