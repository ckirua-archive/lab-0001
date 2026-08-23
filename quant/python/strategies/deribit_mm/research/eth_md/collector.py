"""Deribit public WS → ClickHouse ``deribit_eth`` research MD collector.

Subscribes books + trades for the locked ETH future set and ``deribit_price_index.eth_usd``.
Async inserts via native clickhouse_driver + ``~/.env``. Research-only (not PartOf gateway/MM).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import secrets
import signal
import threading
import sys
import time
from decimal import Decimal
from typing import Any

from . import (
    DATABASE,
    DEFAULT_BOOK_INTERVAL,
    ETH_INSTRUMENTS,
    INDEX_NAME,
    WS_URL,
)
from .ch import ch_client, insert_rows, load_dotenv
from .schema import ensure_schema

log = logging.getLogger("eth_md.collector")

BOOK_COLS = (
    "event_id",
    "received_at_ms",
    "exchange_ts_ms",
    "instrument_key",
    "sequence",
    "bids_json",
    "asks_json",
)
TRADE_COLS = (
    "event_id",
    "received_at_ms",
    "exchange_ts_ms",
    "instrument_key",
    "trade_id",
    "price",
    "size",
    "side",
)
INDEX_COLS = (
    "event_id",
    "received_at_ms",
    "exchange_ts_ms",
    "index_name",
    "price",
)
INSTRUMENT_COLS = (
    "instrument_key",
    "symbol_id",
    "asset_id",
    "market_kind",
    "instrument_name",
    "quote",
    "instrument_id",
    "size_decimals",
    "price_decimals",
    "tradeable",
    "delisted",
    "observed_at_ms",
)
SUB_COLS = (
    "event_id",
    "received_at_ms",
    "instrument_key",
    "channel",
    "status",
    "detail",
)
STATUS_COLS = ("event_id", "received_at_ms", "status", "detail")
FEED_EVENT_COLS = (
    "event_id",
    "received_at_ms",
    "exchange_ts_ms",
    "source",
    "market_kind",
    "instrument_name",
    "quote",
    "payload",
)


def instrument_key(name: str) -> str:
    return f"future:{name}"


def _eid(kind: str) -> str:
    return f"eth-md:{kind}:{secrets.token_hex(8)}"


def _now_ms() -> int:
    return int(time.time() * 1000)


def _dec(v: Any) -> Decimal:
    return Decimal(str(v))


def _parse_level(lv: Any) -> tuple[str | None, float | None, str | None]:
    """Return (action|None, price, size) from Deribit book level forms."""
    if isinstance(lv, dict):
        price = lv.get("price")
        size = lv.get("size", lv.get("amount"))
        return None, None if price is None else str(price), None if size is None else float(size)
    if isinstance(lv, (list, tuple)) and len(lv) >= 2:
        if len(lv) >= 3 and isinstance(lv[0], str):
            return str(lv[0]), str(lv[1]), float(lv[2])
        return None, str(lv[0]), float(lv[1])
    return None, None, None


def _book_side_to_json(side: dict[str, float], *, depth: int, reverse: bool) -> str:
    items = sorted(((float(p), s) for p, s in side.items() if s > 0), reverse=reverse)
    out = [{"price": str(p), "size": str(s)} for p, s in items[:depth]]
    return json.dumps(out, separators=(",", ":"))


class BookState:
    """Local L2 book; Deribit ``book.*.100ms`` sends one snapshot then incremental changes."""

    __slots__ = ("bids", "asks", "sequence")

    def __init__(self) -> None:
        self.bids: dict[str, float] = {}
        self.asks: dict[str, float] = {}
        self.sequence = 0

    def apply(self, data: dict[str, Any], *, depth: int = 10) -> tuple[str, str] | None:
        typ = data.get("type")
        if typ == "snapshot":
            self.bids.clear()
            self.asks.clear()
        elif typ not in (None, "change", "snapshot"):
            return None
        for lv in data.get("bids") or []:
            action, price, size = _parse_level(lv)
            if price is None or size is None:
                continue
            if action in (None, "new", "change") and size > 0:
                self.bids[price] = size
            else:
                self.bids.pop(price, None)
        for lv in data.get("asks") or []:
            action, price, size = _parse_level(lv)
            if price is None or size is None:
                continue
            if action in (None, "new", "change") and size > 0:
                self.asks[price] = size
            else:
                self.asks.pop(price, None)
        self.sequence = int(data.get("change_id") or self.sequence or 0)
        return (
            _book_side_to_json(self.bids, depth=depth, reverse=True),
            _book_side_to_json(self.asks, depth=depth, reverse=False),
        )


def _levels_to_json(levels: Any, *, depth: int = 10) -> str:
    """Normalize Deribit book levels to ``[{"price":"..","size":".."}, ...]``."""
    out: list[dict[str, str]] = []
    if not isinstance(levels, list):
        return "[]"
    for lv in levels[:depth]:
        _action, price, size = _parse_level(lv)
        if price is None or size is None:
            continue
        out.append({"price": str(price), "size": str(size)})
    return json.dumps(out, separators=(",", ":"))


class Sink:
    """Batch async inserts on a background thread via the sync driver."""

    def __init__(self, database: str = DATABASE, flush_s: float = 0.5, max_batch: int = 500):
        self.database = database
        self.flush_s = flush_s
        self.max_batch = max_batch
        self._books: list[tuple[Any, ...]] = []
        self._trades: list[tuple[Any, ...]] = []
        self._indexes: list[tuple[Any, ...]] = []
        self._subs: list[tuple[Any, ...]] = []
        self._status: list[tuple[Any, ...]] = []
        self._feed_events: list[tuple[Any, ...]] = []
        self._lock = asyncio.Lock()
        self._ch_lock = threading.Lock()
        self._client = None
        self.n_books = 0
        self.n_trades = 0
        self.n_indexes = 0
        self.n_flush_err = 0

    def connect(self) -> None:
        self._client = ch_client(database=self.database, async_insert=True)

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.disconnect()
            except Exception:  # noqa: BLE001
                pass
            self._client = None

    async def add_book(self, row: tuple[Any, ...]) -> None:
        async with self._lock:
            self._books.append(row)
            self.n_books += 1
            if len(self._books) >= self.max_batch:
                await self._flush_unlocked()

    async def add_trade(self, row: tuple[Any, ...]) -> None:
        async with self._lock:
            self._trades.append(row)
            self.n_trades += 1
            if len(self._trades) >= self.max_batch:
                await self._flush_unlocked()

    async def add_index(self, row: tuple[Any, ...]) -> None:
        async with self._lock:
            self._indexes.append(row)
            self.n_indexes += 1

    async def add_sub(self, row: tuple[Any, ...]) -> None:
        async with self._lock:
            self._subs.append(row)

    async def add_status(self, row: tuple[Any, ...]) -> None:
        async with self._lock:
            self._status.append(row)

    async def add_feed_event(self, row: tuple[Any, ...]) -> None:
        async with self._lock:
            self._feed_events.append(row)

    async def flush(self) -> None:
        async with self._lock:
            await self._flush_unlocked()

    async def _flush_unlocked(self) -> None:
        if self._client is None:
            return
        batches = [
            ("book_snapshots", BOOK_COLS, self._books),
            ("trades", TRADE_COLS, self._trades),
            ("price_indexes", INDEX_COLS, self._indexes),
            ("subscription_events", SUB_COLS, self._subs),
            ("feed_status", STATUS_COLS, self._status),
            ("feed_events", FEED_EVENT_COLS, self._feed_events),
        ]
        for table, cols, buf in batches:
            if not buf:
                continue
            rows = list(buf)
            buf.clear()
            try:
                await asyncio.to_thread(self._insert_locked, table, cols, rows)
            except Exception as exc:  # noqa: BLE001
                self.n_flush_err += 1
                log.warning("insert %s n=%d failed: %s", table, len(rows), exc)

    def _insert_locked(self, table: str, cols: tuple[str, ...], rows: list[tuple[Any, ...]]) -> int:
        with self._ch_lock:
            if self._client is None:
                return 0
            return insert_rows(self._client, table, cols, rows)

    async def flusher(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.flush_s)
            except asyncio.TimeoutError:
                pass
            await self.flush()
        await self.flush()


def market_channels(
    instruments: list[str],
    book_interval: str,
    *,
    trade_interval: str = "100ms",
) -> list[str]:
    # Public WS: use aggregated trades (*.100ms). *.raw requires auth (error 13778).
    chans: list[str] = []
    for name in instruments:
        chans.append(f"book.{name}.{book_interval}")
        chans.append(f"trades.{name}.{trade_interval}")
    chans.append(f"deribit_price_index.{INDEX_NAME}")
    return chans


def _upsert_instruments(client: Any, instruments: list[str]) -> None:
    """Best-effort instruments table populate via public REST-shaped RPC result cache."""
    # Filled from WS get_instruments response in run loop.
    _ = (client, instruments)


async def _rpc(ws: Any, method: str, params: dict[str, Any], req_id: int) -> Any:
    await ws.send(json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}))
    # Caller multiplexes; this helper is only used before the main read loop.


class Collector:
    def __init__(
        self,
        *,
        instruments: list[str] | None = None,
        book_interval: str = DEFAULT_BOOK_INTERVAL,
        database: str = DATABASE,
        ws_url: str = WS_URL,
        depth: int = 10,
    ) -> None:
        self.instruments = list(instruments or ETH_INSTRUMENTS)
        self.book_interval = book_interval
        self.database = database
        self.ws_url = ws_url
        self.depth = depth
        self.sink = Sink(database=database)
        self._books: dict[str, BookState] = {}
        self._req_id = 1
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._stop = asyncio.Event()

    def request_stop(self) -> None:
        self._stop.set()

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    async def _request(self, ws: Any, method: str, params: dict[str, Any]) -> Any:
        """Send JSON-RPC and pump ``ws.recv`` until the matching id (or timeout)."""
        rid = self._next_id()
        await ws.send(
            json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        )
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            timeout = max(0.1, deadline - time.monotonic())
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
            except asyncio.TimeoutError as exc:
                raise TimeoutError(f"RPC timeout method={method} id={rid}") from exc
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue
            if msg.get("id") is not None and int(msg["id"]) == rid:
                if msg.get("error"):
                    raise RuntimeError(str(msg["error"]))
                return msg.get("result")
            # Early subscription noise while awaiting another RPC.
            params_n = msg.get("params")
            if isinstance(params_n, dict) and params_n.get("channel"):
                await self._dispatch_notification(
                    str(params_n.get("channel") or ""), params_n.get("data")
                )
        raise TimeoutError(f"RPC timeout method={method} id={rid}")

    async def _handle_rpc_result(self, msg: dict[str, Any]) -> None:
        # Kept for the main loop; unused when _request pumps recv itself.
        rid = msg.get("id")
        if rid is None or int(rid) not in self._pending:
            return
        fut = self._pending.pop(int(rid))
        if msg.get("error"):
            fut.set_exception(RuntimeError(str(msg["error"])))
        else:
            fut.set_result(msg.get("result"))

    async def _on_book(self, data: dict[str, Any]) -> None:
        name = str(data.get("instrument_name") or "")
        if not name:
            return
        state = self._books.get(name)
        if state is None:
            state = BookState()
            self._books[name] = state
        rendered = state.apply(data, depth=self.depth)
        if rendered is None:
            return
        bids_json, asks_json = rendered
        if bids_json == "[]" and asks_json == "[]":
            return
        recv = _now_ms()
        exch = data.get("timestamp")
        seq = int(state.sequence)
        eid = _eid("books")
        await self.sink.add_book(
            (
                eid,
                recv,
                int(exch) if exch is not None else None,
                instrument_key(name),
                seq,
                bids_json,
                asks_json,
            )
        )
        # Compact feed_events sample (rate-limit: only when sequence ends with 00)
        if seq % 50 == 0:
            payload = json.dumps(
                {
                    "type": "L2BookSnapshot",
                    "data": {
                        "market": {
                            "instrument_name": name,
                            "kind": "future",
                            "quote": "USD",
                        },
                        "bids": json.loads(bids_json),
                        "asks": json.loads(asks_json),
                    },
                },
                separators=(",", ":"),
            )
            await self.sink.add_feed_event(
                (
                    eid,
                    recv,
                    int(exch) if exch is not None else None,
                    "books",
                    "future",
                    name,
                    "USD",
                    payload,
                )
            )

    async def _on_trades(self, data: Any) -> None:
        rows = data if isinstance(data, list) else [data]
        recv = _now_ms()
        for tr in rows:
            if not isinstance(tr, dict):
                continue
            name = str(tr.get("instrument_name") or "")
            if not name:
                continue
            tid = str(tr.get("trade_id") or tr.get("amount") or "")
            if not tid:
                continue
            price = tr.get("price")
            amount = tr.get("amount")
            if price is None or amount is None:
                continue
            side = str(tr.get("direction") or tr.get("side") or "")
            exch = tr.get("timestamp")
            await self.sink.add_trade(
                (
                    _eid("trades"),
                    recv,
                    int(exch) if exch is not None else None,
                    instrument_key(name),
                    tid,
                    _dec(price),
                    _dec(amount),
                    side,
                )
            )

    async def _on_index(self, data: dict[str, Any]) -> None:
        price = data.get("price")
        if price is None:
            price = data.get("index_price")
        if price is None:
            return
        recv = _now_ms()
        exch = data.get("timestamp")
        await self.sink.add_index(
            (
                _eid("price-index"),
                recv,
                int(exch) if exch is not None else None,
                INDEX_NAME,
                _dec(price),
            )
        )

    async def _dispatch_notification(self, channel: str, data: Any) -> None:
        if channel.startswith("book.") and isinstance(data, dict):
            await self._on_book(data)
            return
        if channel.startswith("trades."):
            await self._on_trades(data)
            return
        if channel.startswith("deribit_price_index.") and isinstance(data, dict):
            await self._on_index(data)

    async def _seed_instruments(self, ws: Any) -> None:
        try:
            result = await self._request(
                ws, "public/get_instruments", {"currency": "ETH", "kind": "future", "expired": False}
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("get_instruments failed: %s", exc)
            return
        want = set(self.instruments)
        rows: list[tuple[Any, ...]] = []
        now = _now_ms()
        for inst in result or []:
            if not isinstance(inst, dict):
                continue
            name = str(inst.get("instrument_name") or "")
            if name not in want:
                continue
            iid = int(inst.get("instrument_id") or 0)
            tick = inst.get("tick_size")
            price_decimals = None
            if tick is not None:
                s = f"{float(tick):.10f}".rstrip("0")
                if "." in s:
                    price_decimals = len(s.split(".", 1)[1])
            rows.append(
                (
                    instrument_key(name),
                    iid,
                    iid,
                    "future",
                    name,
                    str(inst.get("quote_currency") or "USD"),
                    iid,
                    0,  # size_decimals (BTC MD uses 0 for USD-sized futures)
                    price_decimals,
                    bool(inst.get("is_active", True)),
                    False,
                    now,
                )
            )
        if not rows or self.sink._client is None:
            return
        try:
            await asyncio.to_thread(self.sink._insert_locked, "instruments", INSTRUMENT_COLS, rows)
            log.info("seeded %d instruments", len(rows))
        except Exception as exc:  # noqa: BLE001
            log.warning("instruments insert failed: %s", exc)

    async def _session(self) -> None:
        import websockets

        channels = market_channels(self.instruments, self.book_interval)
        async with websockets.connect(
            self.ws_url,
            ping_interval=20,
            ping_timeout=20,
            open_timeout=30,
            max_queue=4096,
        ) as ws:
            await self.sink.add_status((_eid("status"), _now_ms(), "connected", self.ws_url))
            await self._seed_instruments(ws)
            result = await self._request(ws, "public/subscribe", {"channels": channels})
            subscribed = list(result) if isinstance(result, list) else channels
            log.info("subscribed %d channels", len(subscribed))
            recv = _now_ms()
            for ch in subscribed:
                # channel like book.ETH-PERPETUAL.100ms / trades.ETH-PERPETUAL.raw / deribit_price_index.eth_usd
                parts = ch.split(".")
                if ch.startswith("deribit_price_index."):
                    ik = f"index:{INDEX_NAME}"
                    kind = "price_index"
                elif len(parts) >= 2:
                    ik = instrument_key(parts[1])
                    kind = parts[0]
                else:
                    ik, kind = "", ch
                await self.sink.add_sub(
                    (_eid("status"), recv, ik, kind, "subscribed", ch)
                )
            await self.sink.add_status(
                (_eid("status"), _now_ms(), "subscribed", f"n={len(subscribed)}")
            )

            while not self._stop.is_set():
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=30.0)
                except asyncio.TimeoutError:
                    continue
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                if msg.get("id") is not None:
                    await self._handle_rpc_result(msg)
                    continue
                params = msg.get("params")
                if not isinstance(params, dict):
                    continue
                channel = str(params.get("channel") or "")
                data = params.get("data")
                if channel:
                    await self._dispatch_notification(channel, data)

    async def run(self) -> None:
        load_dotenv()
        ensure_schema(dest_db=self.database)
        self.sink.connect()
        flusher = asyncio.create_task(self.sink.flusher(self._stop))
        backoff = 1.0
        try:
            while not self._stop.is_set():
                try:
                    log.info(
                        "connecting ws=%s instruments=%d book=%s db=%s",
                        self.ws_url,
                        len(self.instruments),
                        self.book_interval,
                        self.database,
                    )
                    await self._session()
                    backoff = 1.0
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    if self._stop.is_set():
                        break
                    log.warning("session error; reconnect in %.1fs: %s", backoff, exc)
                    await self.sink.add_status(
                        (_eid("status"), _now_ms(), "reconnect", str(exc)[:500])
                    )
                    await self.sink.flush()
                    await asyncio.sleep(backoff)
                    backoff = min(30.0, backoff * 1.5)
        finally:
            self._stop.set()
            await flusher
            await self.sink.add_status((_eid("status"), _now_ms(), "stopped", ""))
            await self.sink.flush()
            self.sink.close()
            log.info(
                "stopped books=%d trades=%d indexes=%d flush_err=%d",
                self.sink.n_books,
                self.sink.n_trades,
                self.sink.n_indexes,
                self.sink.n_flush_err,
            )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Deribit ETH research MD → deribit_eth")
    ap.add_argument("--book-interval", default=os.environ.get("ETH_MD_BOOK_INTERVAL", DEFAULT_BOOK_INTERVAL))
    ap.add_argument("--database", default=os.environ.get("ETH_MD_DATABASE", DATABASE))
    ap.add_argument("--ws-url", default=os.environ.get("ETH_MD_WS_URL", WS_URL))
    ap.add_argument("--depth", type=int, default=int(os.environ.get("ETH_MD_DEPTH", "10")))
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    coll = Collector(
        book_interval=args.book_interval,
        database=args.database,
        ws_url=args.ws_url,
        depth=args.depth,
    )

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def _stop(*_a: Any) -> None:
        coll.request_stop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _stop)
        except NotImplementedError:
            signal.signal(sig, lambda *_: coll.request_stop())

    try:
        loop.run_until_complete(coll.run())
    finally:
        loop.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
