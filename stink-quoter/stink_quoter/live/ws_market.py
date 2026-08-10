"""Kraken Spot public WebSocket market feed (ticker + book + 1m OHLC + trades).

Runs a background asyncio + picows loop. Public data only — private orders /
fills stay on the REST / gateway path.

Endpoint: ``wss://ws.kraken.com/v2``

Channels (default): ``ticker``, ``book``, ``ohlc`` (interval=1), ``trade``.
Steady-state 1m bars come from WS; REST OHLC is seed-only in the runner.

Kill-switch (runner): ``STINK_SPOT_PUBLIC_WS=0``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import ssl
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from picows import WSListener, WSMsgType, WSTransport, ws_connect

from stink_quoter.live.market import OhlcBar, TickerSnap, TradeTick
from stink_quoter.live.ws_bars import MinuteBarStore, minute_floor

log = logging.getLogger("stink_quoter.live.ws_market")

DEFAULT_WS_URL = "wss://ws.kraken.com/v2"
HEALTH_CHECK_S = 25.0
DEFAULT_CHANNELS: tuple[str, ...] = ("ticker", "book", "ohlc", "trade")

# REST altname base → WS v2 symbol base (Kraken renamed a few for v2).
_WS_V2_BASE: dict[str, str] = {
    "XBT": "BTC",
    "XXBT": "BTC",
    "XETH": "ETH",
    "XXDG": "DOGE",
    "XDG": "DOGE",
    "XXRP": "XRP",
    "XXLM": "XLM",
    "ZUSD": "USD",
}


def rest_altname_to_ws_symbol(altname: str) -> str:
    """Map Kraken REST altname (``XBTUSDC``) to WS v2 symbol (``BTC/USDC``)."""
    raw = str(altname or "").strip()
    if not raw:
        return raw
    if "/" in raw:
        base, quote = raw.split("/", 1)
        base_u = base.upper()
        quote_u = quote.upper()
        base_u = _WS_V2_BASE.get(base_u, base_u)
        quote_u = _WS_V2_BASE.get(quote_u, quote_u)
        return f"{base_u}/{quote_u}"
    u = raw.upper()
    for quote in ("USDC", "USDT", "ZUSD", "USD", "EUR", "GBP", "ETH", "BTC", "XBT"):
        if u.endswith(quote) and len(u) > len(quote):
            base = u[: -len(quote)]
            q = "USD" if quote == "ZUSD" else ("BTC" if quote == "XBT" else quote)
            b = _WS_V2_BASE.get(base, base)
            return f"{b}/{q}"
    return raw


def _parse_rfc3339(ts_raw: Any, *, now: float) -> float:
    if isinstance(ts_raw, (int, float)):
        ts = float(ts_raw)
        if ts > 1e12:
            ts /= 1000.0
        return ts
    if isinstance(ts_raw, str) and ts_raw:
        try:
            s = ts_raw.replace("Z", "+00:00")
            return datetime.fromisoformat(s).timestamp()
        except ValueError:
            return now
    return now


def _parse_ticker_row(row: dict[str, Any], *, now: float, pair_key: str) -> TickerSnap | None:
    try:
        bid = float(row.get("bid") or 0.0)
        ask = float(row.get("ask") or 0.0)
        last = float(row.get("last") or 0.0)
        if bid <= 0 or ask <= 0:
            if last <= 0:
                return None
            bid = bid or last
            ask = ask or last
        mid = 0.5 * (bid + ask) if bid > 0 and ask > 0 else last
        if mid <= 0:
            return None
        ts = _parse_rfc3339(row.get("timestamp"), now=now)
        return TickerSnap(pair=pair_key, mid=mid, bid=bid, ask=ask, last=last, ts=ts)
    except (TypeError, ValueError):
        return None


def _level_price(level: Any) -> float | None:
    try:
        if isinstance(level, dict):
            px = float(level.get("price") or 0.0)
        elif isinstance(level, (list, tuple)) and level:
            px = float(level[0])
        else:
            return None
        return px if px > 0 else None
    except (TypeError, ValueError):
        return None


def _level_qty(level: Any) -> float:
    try:
        if isinstance(level, dict):
            return float(level.get("qty") or level.get("quantity") or 0.0)
        if isinstance(level, (list, tuple)) and len(level) > 1:
            return float(level[1])
    except (TypeError, ValueError):
        return 0.0
    return 0.0


@dataclass
class _BboBook:
    """Minimal top-of-book tracker for mid from book channel."""

    bids: dict[float, float] = field(default_factory=dict)
    asks: dict[float, float] = field(default_factory=dict)

    def apply_snapshot(self, bids: list[Any], asks: list[Any]) -> None:
        self.bids.clear()
        self.asks.clear()
        for lv in bids or []:
            px = _level_price(lv)
            if px is None:
                continue
            qty = _level_qty(lv)
            if qty > 0:
                self.bids[px] = qty
        for lv in asks or []:
            px = _level_price(lv)
            if px is None:
                continue
            qty = _level_qty(lv)
            if qty > 0:
                self.asks[px] = qty

    def apply_update(self, bids: list[Any], asks: list[Any]) -> None:
        for lv in bids or []:
            px = _level_price(lv)
            if px is None:
                continue
            qty = _level_qty(lv)
            if qty <= 0:
                self.bids.pop(px, None)
            else:
                self.bids[px] = qty
        for lv in asks or []:
            px = _level_price(lv)
            if px is None:
                continue
            qty = _level_qty(lv)
            if qty <= 0:
                self.asks.pop(px, None)
            else:
                self.asks[px] = qty

    def bbo(self) -> tuple[float, float] | None:
        if not self.bids or not self.asks:
            return None
        bid = max(self.bids)
        ask = min(self.asks)
        if bid <= 0 or ask <= 0:
            return None
        return bid, ask


@dataclass
class _FeedState:
    tickers: dict[str, TickerSnap] = field(default_factory=dict)
    books: dict[str, _BboBook] = field(default_factory=dict)
    bar_stores: dict[str, MinuteBarStore] = field(default_factory=dict)
    trade_buf: dict[str, list[TradeTick]] = field(default_factory=dict)
    last_bars_ts: dict[str, float] = field(default_factory=dict)
    connected: bool = False
    subscribed: bool = False
    last_msg_ts: float = 0.0
    last_error: str = ""
    connect_count: int = 0
    sub_acks: int = 0


def _parse_ohlc_row(row: dict[str, Any], *, now: float) -> OhlcBar | None:
    try:
        begin = row.get("interval_begin") or row.get("timestamp")
        ts = int(minute_floor(_parse_rfc3339(begin, now=now)))
        op = float(row.get("open") or 0.0)
        hi = float(row.get("high") or 0.0)
        lo = float(row.get("low") or 0.0)
        cl = float(row.get("close") or 0.0)
        vol = float(row.get("volume") or 0.0)
        n_tr = int(row.get("trades") or row.get("n_trades") or 0)
        if op <= 0 or cl <= 0:
            return None
        return OhlcBar(
            ts=ts,
            open=op,
            high=hi if hi > 0 else max(op, cl),
            low=lo if lo > 0 else min(op, cl),
            close=cl,
            volume=max(0.0, vol),
            n_trades=max(0, n_tr),
        )
    except (TypeError, ValueError):
        return None


def _parse_trade_row(row: dict[str, Any], *, now: float) -> TradeTick | None:
    try:
        price = float(row.get("price") or 0.0)
        qty = float(row.get("qty") or row.get("quantity") or row.get("volume") or 0.0)
        if price <= 0 or qty <= 0:
            return None
        ts = _parse_rfc3339(row.get("timestamp") or row.get("time"), now=now)
        side_raw = str(row.get("side") or "").lower()
        if side_raw.startswith("b"):
            side = "b"
        elif side_raw.startswith("s"):
            side = "s"
        else:
            side = ""
        return TradeTick(price=price, volume=qty, ts=ts, side=side)
    except (TypeError, ValueError):
        return None


class SpotWsMarketFeed:
    """Thread-safe public WS cache for spot mids + 1m OHLC + trades.

    ``pairs`` are REST execution altnames (e.g. ``XBTUSDC``). Internally we
    subscribe with WS v2 symbols (``BTC/USDC``) and re-key cache entries to
    the REST altname so the live runner can look up by execution pair.
    """

    def __init__(
        self,
        pairs: list[str],
        *,
        url: str = DEFAULT_WS_URL,
        channels: tuple[str, ...] = DEFAULT_CHANNELS,
        on_update: Callable[[], None] | None = None,
        stale_after_s: float = 8.0,
        bars_stale_after_s: float = 120.0,
        book_depth: int = 10,
        ticker_event_trigger: str = "bbo",
        ohlc_interval: int = 1,
        trade_snapshot: bool = True,
        max_bars: int = 400,
        max_trade_buf: int = 2_000,
    ) -> None:
        self.pairs = list(pairs)
        self.url = url
        self.channels = channels
        self.on_update = on_update
        self.stale_after_s = float(stale_after_s)
        self.bars_stale_after_s = float(bars_stale_after_s)
        self.book_depth = int(book_depth)
        self.ticker_event_trigger = ticker_event_trigger
        self.ohlc_interval = int(ohlc_interval)
        self.trade_snapshot = bool(trade_snapshot)
        self.max_bars = int(max_bars)
        self.max_trade_buf = int(max_trade_buf)
        self._pair_by_ws: dict[str, str] = {}
        self._ws_by_pair: dict[str, str] = {}
        for p in self.pairs:
            ws_sym = rest_altname_to_ws_symbol(p)
            self._ws_by_pair[p] = ws_sym
            self._pair_by_ws[ws_sym] = p
            # Also accept identity if exchange echoes alt-style.
            self._pair_by_ws.setdefault(p, p)
        self._ws_symbols = [self._ws_by_pair[p] for p in self.pairs]
        self._state = _FeedState(
            bar_stores={p: MinuteBarStore(max_bars=self.max_bars) for p in self.pairs}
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
            name="spot-ws-market",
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

    def bars(self, pair: str) -> list[OhlcBar]:
        """Closed + in-progress 1m bars for ``pair`` (REST altname)."""
        with self._lock:
            store = self._state.bar_stores.get(pair)
            if store is None:
                return []
            # Roll empty minutes so quiet pairs keep a current bar clock.
            # Only advance stores that are near wall-clock (not historical seeds).
            now = time.time()
            latest = store.latest_bar_ts()
            if latest is not None and (now - float(latest)) < 3600.0:
                if store.roll_empty_to(now):
                    self._state.last_bars_ts[pair] = now
            return store.bars()

    def get_ohlc(self, pair: str) -> list[OhlcBar]:
        """Alias for :meth:`bars` (runner / market-state compatible)."""
        return self.bars(pair)

    def bars_age_s(self, pair: str) -> float:
        """Bar-clock lag vs wall minute (not last trade/ohlc event age)."""
        with self._lock:
            store = self._state.bar_stores.get(pair)
            if store is None:
                return float("inf")
            return store.bar_clock_lag_s(time.time())

    def bars_healthy(
        self,
        pair: str | None = None,
        *,
        max_age_s: float | None = None,
        min_bars: int = 1,
    ) -> bool:
        """True when WS is up, bars exist, and the bar clock is near wall time.

        Quiet pairs without trades stay healthy as long as empty-minute rolls
        keep the latest bar minute within ``max_age_s`` of wall clock.
        """
        age_lim = self.bars_stale_after_s if max_age_s is None else float(max_age_s)
        need = max(1, int(min_bars))
        with self._lock:
            if not (self._state.connected and self._state.subscribed):
                return False
            pairs = [pair] if pair is not None else list(self.pairs)
            if not pairs:
                return False
            now = time.time()
            for p in pairs:
                store = self._state.bar_stores.get(p)
                if store is None:
                    return False
                if store.roll_empty_to(now):
                    self._state.last_bars_ts[p] = now
                if len(store.bars()) < need:
                    return False
                if store.bar_clock_lag_s(now) > age_lim:
                    return False
            return True

    def drain_trades(self) -> dict[str, list[TradeTick]]:
        with self._lock:
            out = self._state.trade_buf
            self._state.trade_buf = {}
        return out

    def seed_bars(self, pair: str, rows: list[OhlcBar]) -> int:
        """Merge REST seed bars into the WS store (startup only)."""
        now = time.time()
        with self._lock:
            store = self._state.bar_stores.setdefault(
                pair, MinuteBarStore(max_bars=self.max_bars)
            )
            n = store.seed_bars(rows, now=now)
            if n or store.bars():
                self._state.last_bars_ts[pair] = now
            return n

    def status(self) -> dict[str, Any]:
        with self._lock:
            n_bars = {
                p: len(s.bars()) for p, s in self._state.bar_stores.items()
            }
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
                "pairs": list(self.pairs),
                "ws_symbols": list(self._ws_symbols),
                "channels": list(self.channels),
            }

    # --- thread / asyncio -----------------------------------------------

    def _thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._run_forever())
        except Exception:
            log.exception("spot WS thread crashed")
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
                log.warning("spot WS session ended: %s; reconnect in %.1fs", e, backoff)
            if self._stop.is_set():
                break
            await asyncio.sleep(backoff)
            backoff = min(30.0, backoff * 1.7)

    def _subscribe_payloads(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        symbols = list(self._ws_symbols)
        if not symbols:
            return out
        for channel in self.channels:
            params: dict[str, Any] = {"channel": channel, "symbol": symbols}
            if channel == "ticker":
                params["event_trigger"] = self.ticker_event_trigger
            elif channel == "book":
                params["depth"] = self.book_depth
            elif channel == "ohlc":
                params["interval"] = self.ohlc_interval
                params["snapshot"] = True
            elif channel == "trade":
                params["snapshot"] = self.trade_snapshot
            out.append({"method": "subscribe", "params": params})
        return out

    async def _session(self) -> None:
        feed_self = self

        class _Listener(WSListener):
            def on_ws_connected(self, transport: WSTransport) -> None:
                feed_self._transport = transport
                with feed_self._lock:
                    feed_self._state.connected = True
                    feed_self._state.connect_count += 1
                    feed_self._state.last_error = ""
                    feed_self._state.sub_acks = 0
                    feed_self._state.subscribed = False
                log.info(
                    "spot WS connected url=%s pairs=%d channels=%s",
                    feed_self.url,
                    len(feed_self.pairs),
                    ",".join(feed_self.channels),
                )
                for payload in feed_self._subscribe_payloads():
                    transport.send(WSMsgType.TEXT, json.dumps(payload).encode("utf-8"))

            def on_ws_frame(self, transport: WSTransport, frame: Any) -> None:
                if frame.msg_type != WSMsgType.TEXT:
                    return
                try:
                    text = frame.get_payload_as_utf8_text()
                    msg = json.loads(text)
                except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
                    return
                if isinstance(msg, dict):
                    feed_self._handle_message(msg)

            def on_ws_disconnected(self, transport: WSTransport) -> None:
                with feed_self._lock:
                    feed_self._state.connected = False
                    feed_self._state.subscribed = False
                feed_self._transport = None
                log.warning("spot WS disconnected")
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
                    raise RuntimeError("spot WS stale; forcing reconnect")
        finally:
            try:
                transport.disconnect()
            except Exception:
                pass
            self._transport = None
            with self._lock:
                self._state.connected = False
                self._state.subscribed = False

    def _resolve_pair_key(self, symbol: str) -> str:
        if not symbol:
            return symbol
        return self._pair_by_ws.get(symbol) or self._pair_by_ws.get(symbol.upper()) or symbol

    def _handle_message(self, msg: dict[str, Any]) -> None:
        now = time.time()
        channel = str(msg.get("channel") or "")
        method = msg.get("method")

        if channel == "heartbeat" or method == "pong":
            with self._lock:
                self._state.last_msg_ts = now
            return

        if method in ("subscribe", "unsubscribe") or "success" in msg:
            ok = msg.get("success")
            if ok is False:
                log.warning("spot WS subscribe failed msg=%s", msg)
                with self._lock:
                    self._state.last_error = str(msg.get("error") or msg)
                return
            if ok is True or method == "subscribe":
                with self._lock:
                    self._state.sub_acks += 1
                    self._state.subscribed = True
                    self._state.last_msg_ts = now
                    self._state.last_error = ""
                result = msg.get("result") or {}
                log.info(
                    "spot WS subscribed channel=%s symbol=%s",
                    result.get("channel") or channel,
                    result.get("symbol"),
                )
                self._wake.set()
            return

        if channel == "status":
            return

        updated = False
        if channel == "ticker":
            updated = self._handle_ticker(msg, now=now)
        elif channel == "book":
            updated = self._handle_book(msg, now=now)
        elif channel == "ohlc":
            updated = self._handle_ohlc(msg, now=now)
        elif channel == "trade":
            updated = self._handle_trade(msg, now=now)

        if updated:
            self._wake.set()
            cb = self.on_update
            if cb is not None:
                try:
                    cb()
                except Exception:
                    log.exception("on_update callback failed")

    def _bar_store(self, pair_key: str) -> MinuteBarStore:
        store = self._state.bar_stores.get(pair_key)
        if store is None:
            store = MinuteBarStore(max_bars=self.max_bars)
            self._state.bar_stores[pair_key] = store
        return store

    def _handle_ohlc(self, msg: dict[str, Any], *, now: float) -> bool:
        data = msg.get("data")
        if not isinstance(data, list):
            return False
        updated = False
        for row in data:
            if not isinstance(row, dict):
                continue
            # Ignore non-1m if exchange echoes another interval.
            iv = row.get("interval")
            if iv is not None and int(iv) != self.ohlc_interval:
                continue
            sym = str(row.get("symbol") or "")
            pair_key = self._resolve_pair_key(sym)
            bar = _parse_ohlc_row(row, now=now)
            if bar is None:
                continue
            with self._lock:
                store = self._bar_store(pair_key)
                if store.apply_ohlc(bar, now=now):
                    updated = True
                self._state.last_bars_ts[pair_key] = now
                self._state.last_msg_ts = now
                self._state.subscribed = True
                self._state.last_error = ""
        return updated

    def _handle_trade(self, msg: dict[str, Any], *, now: float) -> bool:
        data = msg.get("data")
        if not isinstance(data, list):
            return False
        updated = False
        for row in data:
            if not isinstance(row, dict):
                continue
            sym = str(row.get("symbol") or "")
            pair_key = self._resolve_pair_key(sym)
            tick = _parse_trade_row(row, now=now)
            if tick is None:
                continue
            with self._lock:
                store = self._bar_store(pair_key)
                # Prefer native ohlc channel for OHLC fields when subscribed;
                # still aggregate from trades so thin pairs keep a current bar.
                if "ohlc" not in self.channels:
                    store.apply_trade(tick, now=now)
                else:
                    # Keep in-progress minute alive even between ohlc updates.
                    if store.current is None or minute_floor(tick.ts) != store.current.ts:
                        store.apply_trade(tick, now=now)
                buf = self._state.trade_buf.setdefault(pair_key, [])
                buf.append(tick)
                if len(buf) > self.max_trade_buf:
                    self._state.trade_buf[pair_key] = buf[-self.max_trade_buf :]
                self._state.last_bars_ts[pair_key] = now
                self._state.last_msg_ts = now
                self._state.subscribed = True
                self._state.last_error = ""
            updated = True
        return updated

    def _handle_ticker(self, msg: dict[str, Any], *, now: float) -> bool:
        data = msg.get("data")
        if not isinstance(data, list):
            return False
        updated = False
        for row in data:
            if not isinstance(row, dict):
                continue
            sym = str(row.get("symbol") or "")
            pair_key = self._resolve_pair_key(sym)
            snap = _parse_ticker_row(row, now=now, pair_key=pair_key)
            if snap is None:
                continue
            with self._lock:
                self._state.tickers[pair_key] = snap
                self._state.last_msg_ts = now
                self._state.subscribed = True
                self._state.last_error = ""
            updated = True
        return updated

    def _handle_book(self, msg: dict[str, Any], *, now: float) -> bool:
        data = msg.get("data")
        if not isinstance(data, list):
            return False
        msg_type = str(msg.get("type") or "")
        updated = False
        for row in data:
            if not isinstance(row, dict):
                continue
            sym = str(row.get("symbol") or "")
            pair_key = self._resolve_pair_key(sym)
            bids = row.get("bids") or []
            asks = row.get("asks") or []
            with self._lock:
                book = self._state.books.setdefault(pair_key, _BboBook())
                if msg_type == "snapshot":
                    book.apply_snapshot(bids, asks)
                else:
                    book.apply_update(bids, asks)
                bbo = book.bbo()
                if bbo is None:
                    continue
                bid, ask = bbo
                mid = 0.5 * (bid + ask)
                prev = self._state.tickers.get(pair_key)
                last = prev.last if prev is not None else mid
                ts = _parse_rfc3339(row.get("timestamp"), now=now)
                self._state.tickers[pair_key] = TickerSnap(
                    pair=pair_key,
                    mid=mid,
                    bid=bid,
                    ask=ask,
                    last=last,
                    ts=ts,
                )
                self._state.last_msg_ts = now
                self._state.subscribed = True
                self._state.last_error = ""
            updated = True
        return updated


__all__ = [
    "DEFAULT_CHANNELS",
    "DEFAULT_WS_URL",
    "SpotWsMarketFeed",
    "rest_altname_to_ws_symbol",
]
