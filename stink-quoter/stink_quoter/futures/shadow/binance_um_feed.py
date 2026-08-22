"""Binance USD-M combined WS: trade + bookTicker + depth.

Public market data only. Maintains per-symbol L2 books and trade toxicity buffers.

Note: USD-M ``@aggTrade`` can be silent on fstream in this environment; ``@trade``
carries the same ``m`` (buyer-is-maker) aggressor flag and is used instead.
"""

from __future__ import annotations

import asyncio
import json
import logging
import ssl
import threading
import time
import urllib.request
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from picows import WSListener, WSMsgType, WSTransport, ws_connect

from stink_quoter.data.binance_vision import PF_TO_BINANCE_UM
from stink_quoter.futures.binance_toxicity import LiveTradeToxicity
from stink_quoter.futures.shadow.l2_book import LocalL2Book, SnapshotRateLimited

log = logging.getLogger("stink_quoter.futures.shadow.binance_um")

DEFAULT_WS = "wss://fstream.binance.com/stream"
FAPI = "https://fapi.binance.com"
UA = "stink-quoter-shadow/0.1"
# Binance UM depth REST is weighty; keep snapshots serial + spaced.
_SNAPSHOT_MIN_INTERVAL_S = 0.35
_SNAPSHOT_GAP_BACKOFF_S = 5.0
_SNAPSHOT_429_FLOOR_S = 8.0


def pf_to_um(pair: str) -> str:
    return PF_TO_BINANCE_UM.get(pair, pair.replace("PF_", "").replace("USD", "USDT"))


@dataclass
class BookTicker:
    symbol: str
    bid: float
    ask: float
    bid_qty: float
    ask_qty: float
    event_ts_ms: int
    recv_ts_ms: int
    update_id: int = 0

    @property
    def mid(self) -> float:
        if self.bid > 0 and self.ask > 0:
            return 0.5 * (self.bid + self.ask)
        return float("nan")

    @property
    def latency_ms(self) -> float | None:
        if self.event_ts_ms <= 0 or self.recv_ts_ms <= 0:
            return None
        return float(self.recv_ts_ms - self.event_ts_ms)


@dataclass
class _UmState:
    book_tickers: dict[str, BookTicker] = field(default_factory=dict)
    books: dict[str, LocalL2Book] = field(default_factory=dict)
    toxicity: dict[str, LiveTradeToxicity] = field(default_factory=dict)
    depth20: dict[str, dict[str, Any]] = field(default_factory=dict)
    latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=5_000))
    event_counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    connected: bool = False
    last_msg_ts: float = 0.0
    last_error: str = ""
    connect_count: int = 0
    server_time_offset_ms: float = 0.0  # local - server approx
    clock_samples: deque[float] = field(default_factory=lambda: deque(maxlen=200))


class BinanceUmFeed:
    """Thread-safe Binance UM combined-stream cache for live10 proxies."""

    def __init__(
        self,
        pf_pairs: list[str],
        *,
        streams: tuple[str, ...] = ("trade", "bookTicker", "depth@100ms"),
        on_update: Callable[[], None] | None = None,
        stale_after_s: float = 8.0,
    ) -> None:
        self.pf_pairs = list(pf_pairs)
        self.um_symbols = [pf_to_um(p) for p in self.pf_pairs]
        self.um_to_pf = {pf_to_um(p): p for p in self.pf_pairs}
        self.streams = streams
        self.on_update = on_update
        self.stale_after_s = float(stale_after_s)
        self._state = _UmState(
            books={s: LocalL2Book(symbol=s) for s in self.um_symbols},
            toxicity={s: LiveTradeToxicity() for s in self.um_symbols},
        )
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._transport: WSTransport | None = None
        self._resync_needed: set[str] = set(self.um_symbols)
        self._resync_backoff_until: dict[str, float] = {}
        self._global_rest_cooldown_until: float = 0.0
        self._last_snapshot_mono: float = 0.0
        self._snapshot_lock: asyncio.Lock | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._thread_main, name="binance-um-shadow", daemon=True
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

    def wait(self, timeout: float) -> bool:
        self._wake.clear()
        return self._wake.wait(timeout=max(0.0, float(timeout)))

    def is_healthy(self, *, max_age_s: float | None = None) -> bool:
        age_lim = self.stale_after_s if max_age_s is None else float(max_age_s)
        with self._lock:
            if not self._state.connected or self._state.last_msg_ts <= 0:
                return False
            return (time.time() - self._state.last_msg_ts) <= age_lim

    def status(self) -> dict[str, Any]:
        with self._lock:
            lats = list(self._state.latencies_ms)
            synced = {s: b.synced for s, b in self._state.books.items()}
            return {
                "connected": self._state.connected,
                "last_msg_age_s": (
                    time.time() - self._state.last_msg_ts
                    if self._state.last_msg_ts > 0
                    else None
                ),
                "connect_count": self._state.connect_count,
                "last_error": self._state.last_error,
                "event_counts": dict(self._state.event_counts),
                "books_synced": synced,
                "latency_ms_p50": _percentile(lats, 50),
                "latency_ms_p95": _percentile(lats, 95),
                "server_time_offset_ms": self._state.server_time_offset_ms,
                "n_symbols": len(self.um_symbols),
            }

    def book_tickers(self) -> dict[str, BookTicker]:
        with self._lock:
            return dict(self._state.book_tickers)

    def mid(self, um_symbol: str) -> float:
        with self._lock:
            bt = self._state.book_tickers.get(um_symbol)
            if bt is None:
                return float("nan")
            return float(bt.mid)

    def toxicity_snapshot(self, um_symbol: str, decision_time_ms: int) -> dict[str, Any]:
        with self._lock:
            buf = self._state.toxicity.get(um_symbol)
            if buf is None:
                return {"valid": False}
            return buf.snapshot(int(decision_time_ms))

    def bar_aggressor_volumes(self, um_symbol: str, bar_ts_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-bar taker buy/sell qty from the live UM trade tape."""
        with self._lock:
            buf = self._state.toxicity.get(um_symbol)
            if buf is None:
                n = int(np.asarray(bar_ts_s).shape[0])
                return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
            return buf.bar_aggressor_volumes(bar_ts_s)

    def book_top(self, um_symbol: str, n: int = 20) -> dict[str, Any]:
        with self._lock:
            book = self._state.books.get(um_symbol)
            if book is None:
                return {"valid": False}
            return book.top(n)

    def band_depths(self, um_symbol: str) -> dict[str, Any]:
        with self._lock:
            book = self._state.books.get(um_symbol)
            if book is None:
                return {"valid": False}
            return book.band_depths_pct()

    def drain_trades(
        self, um_symbol: str, *, since_index: int = 0
    ) -> tuple[list[tuple[int, float, float, bool]], int]:
        """Return UM trades appended since ``since_index`` and the new cursor."""
        with self._lock:
            tox = self._state.toxicity.get(um_symbol)
            if tox is None:
                return [], int(since_index)
            return tox.recent_trades(since_index=since_index)

    def latency_histogram(self, bins: tuple[float, ...] = (5, 10, 25, 50, 100, 250, 500, 1000)) -> dict[str, int]:
        with self._lock:
            lats = list(self._state.latencies_ms)
        hist = {f"le_{int(b)}": 0 for b in bins}
        hist["gt_max"] = 0
        for x in lats:
            placed = False
            for b in bins:
                if x <= b:
                    hist[f"le_{int(b)}"] += 1
                    placed = True
                    break
            if not placed:
                hist["gt_max"] += 1
        return hist

    def refresh_clock_offset(self) -> float:
        """Probe Binance /time; store local_ms - server_ms."""
        t0 = time.time() * 1000.0
        req = urllib.request.Request(f"{FAPI}/fapi/v1/time", headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            payload = json.loads(resp.read().decode())
        t1 = time.time() * 1000.0
        server = float(payload.get("serverTime") or 0.0)
        local_mid = 0.5 * (t0 + t1)
        offset = local_mid - server
        with self._lock:
            self._state.server_time_offset_ms = offset
            self._state.clock_samples.append(offset)
        return offset

    def _stream_path(self) -> str:
        parts: list[str] = []
        for sym in self.um_symbols:
            s = sym.lower()
            for kind in self.streams:
                parts.append(f"{s}@{kind}")
        return "/".join(parts)

    def _thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._run_forever())
        except Exception:
            log.exception("binance um ws thread crashed")
        finally:
            try:
                loop.close()
            except Exception:
                pass
            self._loop = None
            with self._lock:
                self._state.connected = False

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
                log.warning("binance um session ended: %s; reconnect in %.1fs", e, backoff)
            if self._stop.is_set():
                break
            await asyncio.sleep(backoff)
            backoff = min(30.0, backoff * 1.7)

    async def _session(self) -> None:
        path = self._stream_path()
        url = f"{DEFAULT_WS}?streams={path}"
        ssl_ctx = ssl.create_default_context()
        feed = self

        class Listener(WSListener):
            def on_ws_connected(self, transport: WSTransport) -> None:
                feed._transport = transport
                with feed._lock:
                    feed._state.connected = True
                    feed._state.connect_count += 1
                    feed._state.last_error = ""
                    feed._resync_needed = set(feed.um_symbols)
                log.info("binance um ws connected symbols=%d", len(feed.um_symbols))
                asyncio.get_running_loop().create_task(feed._sync_all_books())

            def on_ws_frame(self, transport: WSTransport, frame) -> None:  # noqa: ANN001
                del transport
                if frame.msg_type != WSMsgType.TEXT:
                    return
                try:
                    msg = json.loads(frame.get_payload_as_utf8_text())
                except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
                    return
                feed._on_message(msg)

            def on_ws_disconnected(self, transport: WSTransport) -> None:
                del transport
                with feed._lock:
                    feed._state.connected = False
                feed._transport = None
                log.warning("binance um ws disconnected")
                feed._wake.set()

        transport, _listener = await ws_connect(
            Listener,
            url,
            ssl_context=ssl_ctx,
            enable_auto_ping=True,
            auto_ping_idle_timeout=20.0,
            auto_ping_reply_timeout=10.0,
        )
        self._transport = transport
        try:
            while not self._stop.is_set():
                await asyncio.sleep(2.0)
                with self._lock:
                    now_m = time.monotonic()
                    if now_m < self._global_rest_cooldown_until:
                        need = []
                    else:
                        need = []
                        for s, b in self._state.books.items():
                            # Healthy book — leave alone.
                            if b.synced and (not b.resync_requested) and s not in self._resync_needed:
                                continue
                            # Snapshot already taken; waiting for depth event to straddle.
                            # Do NOT REST again until a gap sets resync_requested or sync fails.
                            if (
                                (not b.synced)
                                and (not b.resync_requested)
                                and b.last_update_id > 0
                                and s not in self._resync_needed
                            ):
                                continue
                            if now_m < self._resync_backoff_until.get(s, 0.0):
                                continue
                            need.append(s)
                if need:
                    await self._sync_books(need)
                if not self.is_healthy(max_age_s=max(self.stale_after_s * 2, 20.0)):
                    raise RuntimeError("binance um ws stale; forcing reconnect")
        finally:
            try:
                transport.disconnect()
            except Exception:
                pass
            self._transport = None
            with self._lock:
                self._state.connected = False

    async def _sync_all_books(self) -> None:
        await self._sync_books(list(self.um_symbols))

    async def _sync_books(self, symbols: list[str]) -> None:
        """Fetch depth snapshots serially with spacing — never parallel REST.

        Parallel gather was stampeding Binance (HTTP 429) and then re-fetching
        every 1.5s while books waited for the stream to straddle the snapshot.
        An asyncio.Lock also serializes the connect-time create_task vs the
        2s resync loop so the same symbol is not snapped twice concurrently.
        """
        if self._snapshot_lock is None:
            self._snapshot_lock = asyncio.Lock()
        async with self._snapshot_lock:
            loop = asyncio.get_running_loop()
            for sym in symbols:
                if self._stop.is_set():
                    return
                with self._lock:
                    now_m = time.monotonic()
                    if now_m < self._global_rest_cooldown_until:
                        return
                    book = self._state.books[sym]
                    # Re-check — another sync may have finished while we waited.
                    if book.synced and not book.resync_requested:
                        self._resync_needed.discard(sym)
                        continue
                    if (
                        (not book.synced)
                        and (not book.resync_requested)
                        and book.last_update_id > 0
                        and sym not in self._resync_needed
                    ):
                        continue
                    if now_m < self._resync_backoff_until.get(sym, 0.0):
                        continue
                    wait = _SNAPSHOT_MIN_INTERVAL_S - (now_m - self._last_snapshot_mono)
                if wait > 0:
                    await asyncio.sleep(wait)
                try:
                    book = self._state.books[sym]
                    ok = await loop.run_in_executor(None, book.load_snapshot)
                    with self._lock:
                        self._last_snapshot_mono = time.monotonic()
                        if ok and book.synced:
                            self._resync_needed.discard(sym)
                            self._resync_backoff_until.pop(sym, None)
                        elif not book.resync_requested and book.last_update_id > 0:
                            # Snapshot is current; wait for the next depth event.
                            self._resync_needed.discard(sym)
                            self._resync_backoff_until.pop(sym, None)
                        else:
                            # Buffer already ahead — need a fresher snapshot, slowly.
                            self._resync_needed.add(sym)
                            self._resync_backoff_until[sym] = (
                                time.monotonic() + _SNAPSHOT_GAP_BACKOFF_S
                            )
                    log.info(
                        "L2 snapshot %s id=%s synced=%s gaps=%s buf=%s",
                        sym,
                        book.last_update_id,
                        book.synced,
                        book.gap_count,
                        book.top().get("buf_len"),
                    )
                except SnapshotRateLimited as e:
                    cool = max(_SNAPSHOT_429_FLOOR_S, float(e.retry_after_s))
                    log.warning(
                        "L2 snapshot rate-limited %s; global cooldown %.1fs",
                        sym,
                        cool,
                    )
                    with self._lock:
                        self._last_snapshot_mono = time.monotonic()
                        self._global_rest_cooldown_until = time.monotonic() + cool
                        self._resync_needed.add(sym)
                        self._resync_backoff_until[sym] = self._global_rest_cooldown_until
                        for other in self.um_symbols:
                            if other == sym:
                                continue
                            prev = self._resync_backoff_until.get(other, 0.0)
                            self._resync_backoff_until[other] = max(
                                prev, self._global_rest_cooldown_until
                            )
                    return
                except Exception:
                    log.exception("L2 snapshot failed %s", sym)
                    with self._lock:
                        self._last_snapshot_mono = time.monotonic()
                        self._resync_needed.add(sym)
                        self._resync_backoff_until[sym] = (
                            time.monotonic() + _SNAPSHOT_GAP_BACKOFF_S
                        )

    def _on_message(self, msg: dict[str, Any]) -> None:
        recv_ms = int(time.time() * 1000)
        data = msg.get("data") if "data" in msg else msg
        stream = str(msg.get("stream") or "")
        if not isinstance(data, dict):
            return
        event = str(data.get("e") or "")
        symbol = str(data.get("s") or "").upper()
        if not symbol and "@" in stream:
            symbol = stream.split("@", 1)[0].upper()
        with self._lock:
            self._state.last_msg_ts = time.time()
            key = event or stream.split("@")[-1] if stream else "unknown"
            self._state.event_counts[key] += 1

        if event == "trade" or event == "aggTrade" or stream.endswith("@trade") or stream.endswith("@aggTrade"):
            self._on_agg_trade(data, recv_ms)
        elif event == "bookTicker" or stream.endswith("@bookTicker"):
            self._on_book_ticker(data, recv_ms)
        elif event == "depthUpdate" or "@depth@" in stream:
            self._on_depth(data, recv_ms, symbol)
        elif "@depth20" in stream:
            # Partial book: treat as snapshot-like top-N.
            self._on_depth20(data, recv_ms, symbol)
        self._wake.set()
        if self.on_update:
            try:
                self.on_update()
            except Exception:
                log.exception("on_update failed")

    def _on_agg_trade(self, data: dict[str, Any], recv_ms: int) -> None:
        symbol = str(data.get("s") or "").upper()
        try:
            ts = int(data.get("T") or data.get("E") or 0)
            px = float(data.get("p") or 0.0)
            qty = float(data.get("q") or 0.0)
            maker = bool(data.get("m"))
        except (TypeError, ValueError):
            return
        if px <= 0 or qty <= 0 or ts <= 0:
            return
        with self._lock:
            tox = self._state.toxicity.get(symbol)
            if tox is not None:
                tox.on_agg_trade(
                    transact_time_ms=ts, price=px, quantity=qty, is_buyer_maker=maker
                )
            if ts:
                self._state.latencies_ms.append(float(recv_ms - ts))

    def _on_book_ticker(self, data: dict[str, Any], recv_ms: int) -> None:
        symbol = str(data.get("s") or "").upper()
        try:
            bt = BookTicker(
                symbol=symbol,
                bid=float(data.get("b") or 0.0),
                ask=float(data.get("a") or 0.0),
                bid_qty=float(data.get("B") or 0.0),
                ask_qty=float(data.get("A") or 0.0),
                event_ts_ms=int(data.get("E") or data.get("T") or 0),
                recv_ts_ms=recv_ms,
                update_id=int(data.get("u") or 0),
            )
        except (TypeError, ValueError):
            return
        with self._lock:
            self._state.book_tickers[symbol] = bt
            if bt.latency_ms is not None:
                self._state.latencies_ms.append(float(bt.latency_ms))

    def _on_depth(self, data: dict[str, Any], recv_ms: int, symbol: str) -> None:
        symbol = symbol or str(data.get("s") or "").upper()
        data = dict(data)
        data["_recv_ms"] = recv_ms
        with self._lock:
            book = self._state.books.get(symbol)
            if book is None:
                return
            book.on_depth_event(data)
            if book.synced:
                self._resync_needed.discard(symbol)
            elif book.resync_requested:
                # Gap / buffer ahead of snapshot — schedule a fresher REST snap.
                self._resync_needed.add(symbol)
            # else: unsynced but waiting for a straddling depth event — do not REST.
            if data.get("E"):
                self._state.latencies_ms.append(float(recv_ms - int(data["E"])))

    def _on_depth20(self, data: dict[str, Any], recv_ms: int, symbol: str) -> None:
        symbol = symbol or str(data.get("s") or "").upper()
        with self._lock:
            self._state.depth20[symbol] = {
                "bids": data.get("b") or data.get("bids") or [],
                "asks": data.get("a") or data.get("asks") or [],
                "recv_ts_ms": recv_ms,
                "event_ts_ms": int(data.get("E") or 0),
            }


def _percentile(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    arr = sorted(xs)
    if len(arr) == 1:
        return float(arr[0])
    idx = (q / 100.0) * (len(arr) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(arr) - 1)
    frac = idx - lo
    return float(arr[lo] * (1.0 - frac) + arr[hi] * frac)
