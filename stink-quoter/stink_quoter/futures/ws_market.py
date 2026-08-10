"""Kraken Futures public WebSocket market feed (ticker + trade).

Runs a background asyncio + picows loop. Public data only — private fills /
orders stay on the gateway REST path so nonces and rate limits stay coherent.

1m OHLC is aggregated from ``trade`` / ``trade_snapshot`` into per-product
:class:`~stink_quoter.live.ws_bars.MinuteBarStore` instances (closed +
in-progress). REST charts seed lookback once at runner startup; steady-state
bars do not use ``futures.ohlc``.

Endpoint: ``wss://futures.kraken.com/ws/v1``
"""

from __future__ import annotations

import asyncio
import json
import logging
import ssl
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from picows import WSListener, WSMsgType, WSTransport, ws_connect

from stink_quoter.live.market import OhlcBar, TickerSnap, TradeTick
from stink_quoter.live.ws_bars import MinuteBarStore

log = logging.getLogger("stink_quoter.futures.ws_market")

DEFAULT_WS_URL = "wss://futures.kraken.com/ws/v1"
# Health-check cadence. Keepalive is protocol-level (picows auto_ping) —
# Kraken Futures rejects app JSON ``{"event":"ping"}`` with
# ``Bad websocket message`` (official sample uses websocket ping_interval).
HEALTH_CHECK_S = 25.0
DEFAULT_BARS_STALE_S = 120.0
DEFAULT_MAX_BARS = 400
DEFAULT_MAX_TRADE_BUF = 500


def _parse_trade(row: dict[str, Any]) -> TradeTick | None:
    try:
        price = float(row.get("price") or 0.0)
        qty = float(row.get("qty") or row.get("size") or 0.0)
        ts_raw = row.get("time")
        if isinstance(ts_raw, (int, float)):
            ts = float(ts_raw)
            if ts > 1e12:
                ts /= 1000.0
        else:
            return None
        side_raw = str(row.get("side") or "").lower()
        side = "b" if side_raw.startswith("b") else ("s" if side_raw.startswith("s") else "")
        if price <= 0 or qty <= 0:
            return None
        return TradeTick(price=price, volume=qty, ts=ts, side=side)
    except (TypeError, ValueError):
        return None


def _parse_ticker(msg: dict[str, Any], *, now: float) -> TickerSnap | None:
    try:
        sym = str(msg.get("product_id") or "")
        if not sym:
            return None
        bid = float(msg.get("bid") or 0.0)
        ask = float(msg.get("ask") or 0.0)
        last = float(msg.get("last") or msg.get("markPrice") or 0.0)
        if bid <= 0 or ask <= 0:
            mark = float(msg.get("markPrice") or last)
            bid = bid or mark
            ask = ask or mark
        mid = 0.5 * (bid + ask) if bid > 0 and ask > 0 else last
        if mid <= 0:
            return None
        ts_raw = msg.get("time")
        if isinstance(ts_raw, (int, float)):
            ts = float(ts_raw)
            if ts > 1e12:
                ts /= 1000.0
        else:
            ts = now
        return TickerSnap(pair=sym, mid=mid, bid=bid, ask=ask, last=last, ts=ts)
    except (TypeError, ValueError):
        return None


@dataclass
class _FeedState:
    tickers: dict[str, TickerSnap] = field(default_factory=dict)
    trade_buf: dict[str, list[TradeTick]] = field(default_factory=dict)
    bar_stores: dict[str, MinuteBarStore] = field(default_factory=dict)
    last_bars_ts: dict[str, float] = field(default_factory=dict)
    connected: bool = False
    subscribed: bool = False
    last_msg_ts: float = 0.0
    last_error: str = ""
    connect_count: int = 0


class FuturesWsMarketFeed:
    """Thread-safe public WS cache for PF_ tickers, trades, and trade-built 1m bars."""

    def __init__(
        self,
        product_ids: list[str],
        *,
        url: str = DEFAULT_WS_URL,
        feeds: tuple[str, ...] = ("ticker", "trade"),
        on_update: Callable[[], None] | None = None,
        stale_after_s: float = 8.0,
        bars_stale_after_s: float = DEFAULT_BARS_STALE_S,
        max_bars: int = DEFAULT_MAX_BARS,
        max_trade_buf: int = DEFAULT_MAX_TRADE_BUF,
    ) -> None:
        self.product_ids = list(product_ids)
        self.url = url
        self.feeds = feeds
        self.on_update = on_update
        self.stale_after_s = float(stale_after_s)
        self.bars_stale_after_s = float(bars_stale_after_s)
        self.max_bars = int(max_bars)
        self.max_trade_buf = int(max_trade_buf)
        self._state = _FeedState(
            bar_stores={p: MinuteBarStore(max_bars=self.max_bars) for p in self.product_ids}
        )
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._transport: WSTransport | None = None

    # --- public API -----------------------------------------------------

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._thread_main,
            name="futures-ws-market",
            daemon=True,
        )
        self._thread.start()

    def stop(self, *, timeout: float = 3.0) -> None:
        self._stop.set()
        self._wake.set()
        loop = self._loop
        transport = self._transport
        if loop is not None and transport is not None:
            try:
                loop.call_soon_threadsafe(transport.disconnect)
            except RuntimeError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        self._thread = None
        with self._lock:
            self._state.connected = False
            self._state.subscribed = False

    def wait(self, timeout: float) -> bool:
        """Block until a market update or ``timeout`` seconds. Returns True if woken by data."""
        self._wake.clear()
        return self._wake.wait(timeout=max(0.0, float(timeout)))

    def notify(self) -> None:
        self._wake.set()

    def connected(self) -> bool:
        with self._lock:
            return self._state.connected and self._state.subscribed

    def last_msg_age_s(self) -> float:
        with self._lock:
            if self._state.last_msg_ts <= 0:
                return float("inf")
            return max(0.0, time.time() - self._state.last_msg_ts)

    def is_healthy(self, *, max_age_s: float | None = None) -> bool:
        age_lim = self.stale_after_s if max_age_s is None else float(max_age_s)
        with self._lock:
            if not (self._state.connected and self._state.subscribed):
                return False
            if self._state.last_msg_ts <= 0:
                return False
            return (time.time() - self._state.last_msg_ts) <= age_lim

    def tickers(self, symbols: list[str] | None = None) -> dict[str, TickerSnap]:
        want = set(symbols) if symbols is not None else None
        with self._lock:
            items = list(self._state.tickers.items())
        if want is None:
            return dict(items)
        return {k: v for k, v in items if k in want}

    def drain_trades(self) -> dict[str, list[TradeTick]]:
        with self._lock:
            out = self._state.trade_buf
            self._state.trade_buf = {}
        return out

    def bars(self, product_id: str) -> list[OhlcBar]:
        """Closed + in-progress 1m bars for ``product_id``."""
        with self._lock:
            store = self._state.bar_stores.get(product_id)
            if store is None:
                return []
            now = time.time()
            latest = store.latest_bar_ts()
            if latest is not None and (now - float(latest)) < 3600.0:
                if store.roll_empty_to(now):
                    self._state.last_bars_ts[product_id] = now
            return store.bars()

    def get_ohlc(self, product_id: str) -> list[OhlcBar]:
        """Alias for :meth:`bars` (runner / market-state compatible)."""
        return self.bars(product_id)

    def bars_age_s(self, product_id: str) -> float:
        """Bar-clock lag vs wall minute (not last trade event age)."""
        with self._lock:
            store = self._state.bar_stores.get(product_id)
            if store is None:
                return float("inf")
            return store.bar_clock_lag_s(time.time())

    def bars_healthy(
        self,
        product_id: str | None = None,
        *,
        max_age_s: float | None = None,
        min_bars: int = 1,
    ) -> bool:
        """True when WS is up, bars exist, and the bar clock is near wall time.

        Quiet products without trades stay healthy as long as empty-minute rolls
        keep the latest bar minute within ``max_age_s`` of wall clock.
        """
        age_lim = self.bars_stale_after_s if max_age_s is None else float(max_age_s)
        need = max(1, int(min_bars))
        with self._lock:
            if not (self._state.connected and self._state.subscribed):
                return False
            products = [product_id] if product_id is not None else list(self.product_ids)
            if not products:
                return False
            now = time.time()
            for pid in products:
                store = self._state.bar_stores.get(pid)
                if store is None:
                    return False
                if store.roll_empty_to(now):
                    self._state.last_bars_ts[pid] = now
                if len(store.bars()) < need:
                    return False
                if store.bar_clock_lag_s(now) > age_lim:
                    return False
            return True

    def seed_bars(self, product_id: str, rows: list[OhlcBar]) -> int:
        """Merge REST seed bars into the WS store (startup / optional fallback only)."""
        now = time.time()
        with self._lock:
            store = self._state.bar_stores.setdefault(
                product_id, MinuteBarStore(max_bars=self.max_bars)
            )
            n = store.seed_bars(rows, now=now)
            if n or store.bars():
                self._state.last_bars_ts[product_id] = now
            return n

    def status(self) -> dict[str, Any]:
        with self._lock:
            n_bars = {p: len(s.bars()) for p, s in self._state.bar_stores.items()}
            return {
                "connected": self._state.connected,
                "subscribed": self._state.subscribed,
                "healthy": self.is_healthy(),
                "bars_healthy": self.bars_healthy(),
                "last_msg_age_s": self.last_msg_age_s(),
                "n_tickers": len(self._state.tickers),
                "n_bars": n_bars,
                "connect_count": self._state.connect_count,
                "last_error": self._state.last_error,
                "products": list(self.product_ids),
            }

    # --- thread / asyncio -----------------------------------------------

    def _thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._run_forever())
        except Exception:
            log.exception("futures WS thread crashed")
        finally:
            try:
                loop.close()
            except Exception:
                pass
            self._loop = None
            with self._lock:
                self._state.connected = False
                self._state.subscribed = False

    async def _run_forever(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            try:
                await self._session()
                backoff = 1.0
            except Exception as e:
                with self._lock:
                    self._state.last_error = str(e)
                    self._state.connected = False
                    self._state.subscribed = False
                log.warning("futures WS session ended: %s; reconnect in %.1fs", e, backoff)
            if self._stop.is_set():
                break
            await asyncio.sleep(backoff)
            backoff = min(30.0, backoff * 1.7)

    async def _session(self) -> None:
        feed_self = self

        class _Listener(WSListener):
            def on_ws_connected(self, transport: WSTransport) -> None:
                feed_self._transport = transport
                with feed_self._lock:
                    feed_self._state.connected = True
                    feed_self._state.connect_count += 1
                    feed_self._state.last_error = ""
                log.info(
                    "futures WS connected url=%s products=%d feeds=%s",
                    feed_self.url,
                    len(feed_self.product_ids),
                    ",".join(feed_self.feeds),
                )
                for feed in feed_self.feeds:
                    payload = {
                        "event": "subscribe",
                        "feed": feed,
                        "product_ids": list(feed_self.product_ids),
                    }
                    transport.send(WSMsgType.TEXT, json.dumps(payload).encode("utf-8"))

            def on_ws_frame(self, transport: WSTransport, frame: Any) -> None:
                if frame.msg_type != WSMsgType.TEXT:
                    return
                try:
                    text = frame.get_payload_as_utf8_text()
                    msg = json.loads(text)
                except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
                    return
                feed_self._handle_message(msg)

            def on_ws_disconnected(self, transport: WSTransport) -> None:
                with feed_self._lock:
                    feed_self._state.connected = False
                    feed_self._state.subscribed = False
                feed_self._transport = None
                log.warning("futures WS disconnected")
                feed_self._wake.set()

        ctx = ssl.create_default_context()
        transport, _listener = await ws_connect(
            _Listener,
            self.url,
            ssl_context=ctx,
            enable_auto_ping=True,
            auto_ping_idle_timeout=20.0,
            auto_ping_reply_timeout=10.0,
        )
        self._transport = transport
        try:
            while not self._stop.is_set():
                await asyncio.sleep(HEALTH_CHECK_S)
                if self._stop.is_set():
                    break
                if not self.is_healthy(max_age_s=max(self.stale_after_s * 2, 20.0)):
                    raise RuntimeError("futures WS stale; forcing reconnect")
        finally:
            try:
                transport.disconnect()
            except Exception:
                pass
            self._transport = None
            with self._lock:
                self._state.connected = False
                self._state.subscribed = False

    def _handle_message(self, msg: dict[str, Any]) -> None:
        now = time.time()
        event = msg.get("event")
        if event:
            if event == "subscribed":
                with self._lock:
                    self._state.subscribed = True
                    self._state.last_msg_ts = now
                    self._state.last_error = ""
                log.info(
                    "futures WS subscribed feed=%s products=%s",
                    msg.get("feed"),
                    msg.get("product_ids"),
                )
                self._wake.set()
            elif event in ("subscribed_failed", "error", "alert"):
                log.warning("futures WS event=%s msg=%s", event, msg)
                with self._lock:
                    self._state.last_error = str(msg)
            # Ignore info/pong/etc.; keepalive is protocol-level.
            return

        feed = str(msg.get("feed") or "")
        updated = False

        if feed == "trade_snapshot":
            pid = str(msg.get("product_id") or "")
            trades = []
            for row in msg.get("trades") or []:
                if isinstance(row, dict):
                    t = _parse_trade(row)
                    if t is not None:
                        trades.append(t)
            if pid and trades:
                with self._lock:
                    self._apply_trades_locked(pid, trades, now=now)
                updated = True
        elif feed == "trade":
            pid = str(msg.get("product_id") or "")
            t = _parse_trade(msg)
            if pid and t is not None:
                with self._lock:
                    self._apply_trades_locked(pid, [t], now=now)
                updated = True
        elif feed == "ticker" or (feed == "" and "bid" in msg and "product_id" in msg):
            snap = _parse_ticker(msg, now=now)
            if snap is not None:
                with self._lock:
                    self._state.tickers[snap.pair] = snap
                    self._state.last_msg_ts = now
                    self._state.subscribed = True
                    self._state.last_error = ""
                updated = True

        if updated:
            self._wake.set()
            cb = self.on_update
            if cb is not None:
                try:
                    cb()
                except Exception:
                    log.exception("on_update callback failed")

    def _bar_store_locked(self, product_id: str) -> MinuteBarStore:
        store = self._state.bar_stores.get(product_id)
        if store is None:
            store = MinuteBarStore(max_bars=self.max_bars)
            self._state.bar_stores[product_id] = store
        return store

    def _apply_trades_locked(
        self, product_id: str, trades: list[TradeTick], *, now: float
    ) -> None:
        """Buffer trades for flow ingest and aggregate into 1m bars (lock held)."""
        store = self._bar_store_locked(product_id)
        store.roll_empty_to(now)
        for t in trades:
            store.apply_trade(t, now=now)
        buf = self._state.trade_buf.setdefault(product_id, [])
        buf.extend(trades)
        if len(buf) > self.max_trade_buf:
            self._state.trade_buf[product_id] = buf[-self.max_trade_buf :]
        self._state.last_bars_ts[product_id] = now
        self._state.last_msg_ts = now
        self._state.last_error = ""


__all__ = ["DEFAULT_WS_URL", "FuturesWsMarketFeed"]
