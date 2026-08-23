"""Unit tests: futures WS trade → 1m bars; no steady-state REST OHLC (mocked)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.futures.live_runner import (
    _bars_refresh_due,
    _steady_state_rest_ohlc_allowed,
)
from stink_quoter.futures.ws_market import FuturesWsMarketFeed
from stink_quoter.live.market import OhlcBar, RollingMarket, TradeTick
from stink_quoter.live.ws_bars import minute_floor


def _trade_msg(product_id: str, *, price: float, qty: float, ts_s: float, side: str = "buy"):
    return {
        "feed": "trade",
        "product_id": product_id,
        "side": side,
        "qty": qty,
        "price": price,
        "time": ts_s * 1000.0,
    }


def test_trade_snapshot_and_trade_close_bar():
    feed = FuturesWsMarketFeed(["PF_XBTUSD"])
    # Pretend socket is live so bars_healthy can pass after applies.
    feed._state.connected = True
    feed._state.subscribed = True

    # Use a recent open minute so bar-clock health (not last-trade age) can pass.
    t0 = float(minute_floor(time.time()) - 60)
    feed._handle_message(
        {
            "feed": "trade_snapshot",
            "product_id": "PF_XBTUSD",
            "trades": [
                {
                    "side": "buy",
                    "qty": 1.0,
                    "price": 100.0,
                    "time": (t0 + 5) * 1000.0,
                },
                {
                    "side": "sell",
                    "qty": 2.0,
                    "price": 101.0,
                    "time": (t0 + 20) * 1000.0,
                },
            ],
        }
    )
    bars = feed.bars("PF_XBTUSD")
    # Empty-minute roll may have advanced past t0 toward wall clock.
    assert any(b.ts == int(t0) for b in bars)
    first = next(b for b in bars if b.ts == int(t0))
    assert first.open == 100.0
    assert first.high == 101.0
    assert first.low == 100.0
    assert first.close == 101.0
    assert first.volume == pytest.approx(3.0)
    assert first.n_trades == 2

    # Next-minute trade updates that minute (may already exist via empty roll).
    feed._handle_message(
        _trade_msg("PF_XBTUSD", price=102.0, qty=0.5, ts_s=t0 + 65, side="buy")
    )
    bars = feed.bars("PF_XBTUSD")
    by_ts = {b.ts: b for b in bars}
    assert int(t0) in by_ts
    assert int(t0) + 60 in by_ts
    assert by_ts[int(t0)].close == 101.0
    nxt = by_ts[int(t0) + 60]
    assert nxt.close == 102.0
    assert nxt.high == 102.0
    assert nxt.volume == pytest.approx(0.5)

    drained = feed.drain_trades()
    assert "PF_XBTUSD" in drained
    assert len(drained["PF_XBTUSD"]) == 3
    assert feed.bars_healthy("PF_XBTUSD", max_age_s=120.0) is True


def test_futures_quiet_product_empty_roll_keeps_healthy():
    feed = FuturesWsMarketFeed(["PF_XRPUSD"])
    feed._state.connected = True
    feed._state.subscribed = True
    t_seed = int(minute_floor(time.time())) - 60 * 3
    feed.seed_bars(
        "PF_XRPUSD",
        [
            OhlcBar(
                ts=t_seed,
                open=0.5,
                high=0.51,
                low=0.49,
                close=0.5,
                volume=5.0,
                n_trades=1,
            )
        ],
    )
    feed._state.last_bars_ts["PF_XRPUSD"] = time.time() - 200.0
    assert feed.bars_healthy("PF_XRPUSD", max_age_s=120.0) is True
    assert feed.bars_age_s("PF_XRPUSD") <= 120.0

    feed._state.connected = False
    assert feed.bars_healthy("PF_XRPUSD", max_age_s=120.0) is False


def test_seed_bars_then_trade_updates_store():
    feed = FuturesWsMarketFeed(["PF_ETHUSD"])
    feed._state.connected = True
    feed._state.subscribed = True
    now_open = int(minute_floor(time.time()))
    t0 = now_open - 120
    seed = [
        OhlcBar(
            ts=t0,
            open=2000.0,
            high=2001.0,
            low=1999.0,
            close=2000.5,
            volume=10.0,
            n_trades=5,
        ),
        OhlcBar(
            ts=t0 + 60,
            open=2000.5,
            high=2002.0,
            low=2000.0,
            close=2001.0,
            volume=4.0,
            n_trades=2,
        ),
    ]
    assert feed.seed_bars("PF_ETHUSD", seed) >= 1
    assert len(feed.bars("PF_ETHUSD")) >= 2

    feed._handle_message(
        _trade_msg("PF_ETHUSD", price=2003.0, qty=1.0, ts_s=float(now_open + 1))
    )
    bars = feed.bars("PF_ETHUSD")
    assert bars[-1].ts == now_open
    assert bars[-1].close == 2003.0


def test_steady_state_rest_ohlc_default_off():
    assert (
        _steady_state_rest_ohlc_allowed(
            rest_fallback=False,
            bars_ok=False,
            last_mono=0.0,
            now_mono=100.0,
            interval_s=60.0,
        )
        is False
    )
    assert (
        _steady_state_rest_ohlc_allowed(
            rest_fallback=True,
            bars_ok=True,
            last_mono=0.0,
            now_mono=100.0,
            interval_s=60.0,
        )
        is False
    )
    assert (
        _steady_state_rest_ohlc_allowed(
            rest_fallback=True,
            bars_ok=False,
            last_mono=0.0,
            now_mono=100.0,
            interval_s=60.0,
        )
        is True
    )
    assert _bars_refresh_due(10.0, now_mono=50.0, interval_s=60.0) is False
    assert _bars_refresh_due(10.0, now_mono=80.0, interval_s=60.0) is True


def test_mocked_runner_slice_no_rest_ohlc_after_seed():
    """After REST seed into WS store, healthy-bar cycle must not call ohlc()."""
    pair = "PF_XBTUSD"
    market_client = MagicMock()
    market_client.ohlc = MagicMock(
        side_effect=AssertionError("steady-state futures.ohlc must not run")
    )

    feed = FuturesWsMarketFeed([pair])
    feed._state.connected = True
    feed._state.subscribed = True
    t0 = int(minute_floor(time.time()))
    feed.seed_bars(
        pair,
        [
            OhlcBar(
                ts=t0 - 60,
                open=1.0,
                high=1.1,
                low=0.9,
                close=1.05,
                volume=1.0,
                n_trades=1,
            ),
            OhlcBar(
                ts=t0,
                open=1.05,
                high=1.05,
                low=1.05,
                close=1.05,
                volume=0.0,
                n_trades=0,
            ),
        ],
    )
    feed._handle_message(
        _trade_msg(pair, price=1.06, qty=0.2, ts_s=float(t0 + 5), side="sell")
    )

    market = RollingMarket(pair=pair)
    rest_fallback = False
    bars_stale_s = 120.0
    cycle_started = time.monotonic()
    last_bars_refresh_mono: dict[str, float] = {}

    # Runner slice: ingest WS bars + decide whether REST OHLC is allowed.
    ws_bars = feed.get_ohlc(pair)
    assert ws_bars
    market.ingest_ohlc(ws_bars)
    pair_bars_ok = feed.bars_healthy(pair, max_age_s=bars_stale_s)
    assert pair_bars_ok is True
    use_rest_bars = _steady_state_rest_ohlc_allowed(
        rest_fallback=rest_fallback,
        bars_ok=pair_bars_ok,
        last_mono=last_bars_refresh_mono.get(pair, 0.0),
        now_mono=cycle_started,
        interval_s=60.0,
    )
    assert use_rest_bars is False
    if use_rest_bars:
        market_client.ohlc(pair, lookback_m=5)

    market_client.ohlc.assert_not_called()
    assert market.bars[-1].close == pytest.approx(1.06)
    assert isinstance(market.bars[-1], OhlcBar)
    # Drain still yields the same trade for flow ingest.
    drained = feed.drain_trades()
    assert drained[pair][0].price == pytest.approx(1.06)
    ticks = [TradeTick(price=1.06, volume=0.2, ts=float(t0 + 5), side="s")]
    assert market.ingest_trades(ticks) == 1
