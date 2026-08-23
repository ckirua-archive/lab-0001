"""Unit tests for Spot public WS message parsing / cache (no live socket)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.live.ws_market import (
    SpotWsMarketFeed,
    _parse_ticker_row,
    rest_altname_to_ws_symbol,
)


def test_rest_altname_to_ws_symbol():
    assert rest_altname_to_ws_symbol("XBTUSDC") == "BTC/USDC"
    assert rest_altname_to_ws_symbol("ETHUSDC") == "ETH/USDC"
    assert rest_altname_to_ws_symbol("XDGUSDC") == "DOGE/USDC"
    assert rest_altname_to_ws_symbol("XBT/USD") == "BTC/USD"


def test_parse_ticker_row_mid():
    snap = _parse_ticker_row(
        {
            "symbol": "BTC/USDC",
            "bid": 100.0,
            "ask": 102.0,
            "last": 101.0,
            "timestamp": "2023-09-25T09:04:31.742648Z",
        },
        now=time.time(),
        pair_key="XBTUSDC",
    )
    assert snap is not None
    assert snap.pair == "XBTUSDC"
    assert snap.mid == pytest.approx(101.0)
    assert snap.bid == pytest.approx(100.0)
    assert snap.ask == pytest.approx(102.0)


def test_feed_handle_ticker_fixture_updates_mid():
    feed = SpotWsMarketFeed(["XBTUSDC", "ETHUSDC"])
    feed._handle_message(
        {
            "method": "subscribe",
            "success": True,
            "result": {"channel": "ticker", "symbol": "BTC/USDC", "snapshot": True},
        }
    )
    assert feed.connected() is False  # socket open sets connected

    feed._handle_message(
        {
            "channel": "ticker",
            "type": "snapshot",
            "data": [
                {
                    "symbol": "BTC/USDC",
                    "bid": 64000.0,
                    "bid_qty": 1.0,
                    "ask": 64010.0,
                    "ask_qty": 1.2,
                    "last": 64005.0,
                    "timestamp": "2023-09-25T09:04:31.742648Z",
                }
            ],
        }
    )
    ticks = feed.tickers(["XBTUSDC"])
    assert "XBTUSDC" in ticks
    assert ticks["XBTUSDC"].mid == pytest.approx(64005.0)
    assert ticks["XBTUSDC"].pair == "XBTUSDC"


def test_feed_handle_book_fixture_updates_mid():
    feed = SpotWsMarketFeed(["ETHUSDC"], channels=("book",))
    feed._handle_message(
        {
            "channel": "book",
            "type": "snapshot",
            "data": [
                {
                    "symbol": "ETH/USDC",
                    "bids": [
                        {"price": 3000.0, "qty": 2.0},
                        {"price": 2999.0, "qty": 1.0},
                    ],
                    "asks": [
                        {"price": 3002.0, "qty": 1.5},
                        {"price": 3003.0, "qty": 2.0},
                    ],
                    "timestamp": "2023-09-25T09:04:31.742648Z",
                }
            ],
        }
    )
    ticks = feed.tickers(["ETHUSDC"])
    assert "ETHUSDC" in ticks
    assert ticks["ETHUSDC"].mid == pytest.approx(3001.0)
    assert ticks["ETHUSDC"].bid == pytest.approx(3000.0)
    assert ticks["ETHUSDC"].ask == pytest.approx(3002.0)

    # Update removes top bid → new mid from 2999 / 3002
    feed._handle_message(
        {
            "channel": "book",
            "type": "update",
            "data": [
                {
                    "symbol": "ETH/USDC",
                    "bids": [{"price": 3000.0, "qty": 0.0}],
                    "asks": [],
                    "timestamp": "2023-09-25T09:04:32.000000Z",
                }
            ],
        }
    )
    ticks = feed.tickers(["ETHUSDC"])
    assert ticks["ETHUSDC"].mid == pytest.approx(3000.5)


def test_wait_wakes_on_ticker():
    feed = SpotWsMarketFeed(["XBTUSDC"])
    t0 = time.monotonic()

    def _push() -> None:
        time.sleep(0.05)
        feed._handle_message(
            {
                "channel": "ticker",
                "type": "update",
                "data": [
                    {
                        "symbol": "BTC/USDC",
                        "bid": 1.0,
                        "ask": 2.0,
                        "last": 1.5,
                        "timestamp": "2023-09-25T09:04:31.742648Z",
                    }
                ],
            }
        )

    import threading

    threading.Thread(target=_push, daemon=True).start()
    assert feed.wait(1.0) is True
    assert time.monotonic() - t0 < 0.8


def _rfc3339(ts: int) -> str:
    from datetime import datetime, timezone

    return (
        datetime.fromtimestamp(int(ts), tz=timezone.utc)
        .strftime("%Y-%m-%dT%H:%M:%S.000000000Z")
    )


def test_feed_ohlc_fixture_closes_bar_on_next_interval():
    """Fixture WS ohlc messages → in-progress then closed 1m bar."""
    from stink_quoter.live.ws_bars import minute_floor

    feed = SpotWsMarketFeed(["XBTUSDC"], channels=("ohlc",))
    # Force connected/subscribed so bars_healthy can pass age checks.
    with feed._lock:
        feed._state.connected = True
        feed._state.subscribed = True

    t0 = int(minute_floor(time.time())) - 60
    t1 = t0 + 60
    feed._handle_message(
        {
            "channel": "ohlc",
            "type": "update",
            "data": [
                {
                    "symbol": "BTC/USDC",
                    "open": 64000.0,
                    "high": 64010.0,
                    "low": 63990.0,
                    "close": 64005.0,
                    "trades": 4,
                    "volume": 1.5,
                    "vwap": 64002.0,
                    "interval_begin": _rfc3339(t0),
                    "interval": 1,
                    "timestamp": _rfc3339(t1),
                }
            ],
        }
    )
    bars = feed.get_ohlc("XBTUSDC")
    # Prior minute may already be closed + empty-rolled into the wall minute.
    by_ts = {b.ts: b for b in bars}
    assert t0 in by_ts
    assert by_ts[t0].open == pytest.approx(64000.0)
    assert by_ts[t0].close == pytest.approx(64005.0)

    feed._handle_message(
        {
            "channel": "ohlc",
            "type": "update",
            "data": [
                {
                    "symbol": "BTC/USDC",
                    "open": 64005.0,
                    "high": 64020.0,
                    "low": 64000.0,
                    "close": 64015.0,
                    "trades": 2,
                    "volume": 0.4,
                    "vwap": 64010.0,
                    "interval_begin": _rfc3339(t1),
                    "interval": 1,
                    "timestamp": _rfc3339(t1 + 60),
                }
            ],
        }
    )
    bars = feed.bars("XBTUSDC")
    by_ts = {b.ts: b for b in bars}
    assert t0 in by_ts and t1 in by_ts
    assert by_ts[t0].close == pytest.approx(64005.0)
    assert by_ts[t1].close == pytest.approx(64015.0)
    assert feed.bars_healthy("XBTUSDC") is True


def test_quiet_pair_empty_roll_keeps_bars_healthy():
    """No trades for 3+ minutes: still healthy if WS up and empty bars roll."""
    from stink_quoter.live.market import OhlcBar
    from stink_quoter.live.ws_bars import minute_floor

    feed = SpotWsMarketFeed(["XRPUSDC"], channels=("ohlc", "trade"))
    with feed._lock:
        feed._state.connected = True
        feed._state.subscribed = True

    # Seed as if last trade was ~3.5 minutes ago; no further WS trade events.
    t_seed = int(minute_floor(time.time())) - 60 * 3
    feed.seed_bars(
        "XRPUSDC",
        [
            OhlcBar(
                ts=t_seed,
                open=0.5,
                high=0.51,
                low=0.49,
                close=0.505,
                volume=10.0,
                n_trades=2,
            )
        ],
    )
    # Stale last-event stamp must not matter — bar clock + empty roll does.
    with feed._lock:
        feed._state.last_bars_ts["XRPUSDC"] = time.time() - 189.0

    assert feed.bars_healthy("XRPUSDC", max_age_s=120.0) is True
    assert feed.bars_age_s("XRPUSDC") <= 120.0
    bars = feed.bars("XRPUSDC")
    assert bars[-1].ts == int(minute_floor(time.time()))
    assert bars[-1].close == pytest.approx(0.505)
    assert bars[-1].n_trades == 0


def test_bars_unhealthy_when_ws_disconnected_or_clock_stale():
    from stink_quoter.live.market import OhlcBar
    from stink_quoter.live.ws_bars import minute_floor

    feed = SpotWsMarketFeed(["XRPUSDC"], channels=("ohlc", "trade"))
    t0 = int(minute_floor(time.time()))
    feed.seed_bars(
        "XRPUSDC",
        [
            OhlcBar(
                ts=t0,
                open=1.0,
                high=1.0,
                low=1.0,
                close=1.0,
                volume=1.0,
                n_trades=1,
            )
        ],
    )
    with feed._lock:
        feed._state.connected = False
        feed._state.subscribed = False
    assert feed.bars_healthy("XRPUSDC") is False

    with feed._lock:
        feed._state.connected = True
        feed._state.subscribed = True
        # Ancient bar far beyond roll_empty_to max_steps → wall-clock stale.
        store = feed._state.bar_stores["XRPUSDC"]
        store.closed = []
        store.current = OhlcBar(
            ts=t0 - 60 * 60,
            open=1.0,
            high=1.0,
            low=1.0,
            close=1.0,
            volume=1.0,
            n_trades=1,
        )
    assert feed.bars_healthy("XRPUSDC", max_age_s=120.0) is False


def test_feed_trade_fixture_drains_and_builds_bar_without_ohlc():
    feed = SpotWsMarketFeed(["ETHUSDC"], channels=("trade",))
    with feed._lock:
        feed._state.connected = True
        feed._state.subscribed = True

    feed._handle_message(
        {
            "channel": "trade",
            "type": "update",
            "data": [
                {
                    "symbol": "ETH/USDC",
                    "side": "buy",
                    "price": 3000.0,
                    "qty": 1.25,
                    "ord_type": "market",
                    "trade_id": 1,
                    "timestamp": "2023-09-25T09:04:10.000000Z",
                },
                {
                    "symbol": "ETH/USDC",
                    "side": "sell",
                    "price": 3001.0,
                    "qty": 0.5,
                    "ord_type": "limit",
                    "trade_id": 2,
                    "timestamp": "2023-09-25T09:04:20.000000Z",
                },
            ],
        }
    )
    drained = feed.drain_trades()
    assert "ETHUSDC" in drained
    assert len(drained["ETHUSDC"]) == 2
    assert drained["ETHUSDC"][0].side == "b"
    assert drained["ETHUSDC"][1].side == "s"
    bars = feed.bars("ETHUSDC")
    assert len(bars) == 1
    assert bars[0].open == pytest.approx(3000.0)
    assert bars[0].high == pytest.approx(3001.0)
    assert bars[0].volume == pytest.approx(1.75)
    assert feed.drain_trades() == {}
