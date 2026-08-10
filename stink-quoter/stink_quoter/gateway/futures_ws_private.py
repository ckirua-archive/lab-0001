"""Kraken Futures private WebSocket (fills + open_orders + open_positions + account_log).

Gateway-owned: challenge auth, thread-safe snapshot caches, fill/account_log rings.
Order entry / cancel / deadman stay on REST. On connect/reconnect, REST ``/fills``
is backfilled into the fill ring (deduped by ``fill_id``).

Endpoint: ``wss://futures.kraken.com/ws/v1``
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import ssl
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from picows import WSListener, WSMsgType, WSTransport, ws_connect

from stink_quoter.futures.rest import load_futures_credentials

log = logging.getLogger("stink_quoter.gateway.futures_ws_private")

DEFAULT_WS_URL = "wss://futures.kraken.com/ws/v1"
# Health-check cadence. Keepalive is protocol-level (picows auto_ping) —
# Futures rejects app JSON ``{"event":"ping"}`` with Bad websocket message.
HEALTH_CHECK_S = 25.0
PRIVATE_FEEDS = ("fills", "open_orders", "open_positions", "account_log")
DEFAULT_FILL_RING = 2000
DEFAULT_ACCT_LOG_RING = 2000
USD_FEE_CCYS = frozenset({"USD", "USDT", "USDC", "EUR"})

RestFillsFn = Callable[[str | None], list[dict[str, Any]]]


def sign_challenge(api_secret_b64: str, challenge: str) -> str:
    """SHA-256(challenge) → HMAC-SHA512(secret) → base64 (Kraken docs vector)."""
    digest = hashlib.sha256(challenge.encode("utf-8")).digest()
    mac = hmac.new(base64.b64decode(api_secret_b64), digest, hashlib.sha512)
    return base64.b64encode(mac.digest()).decode("utf-8")


def private_ws_enabled() -> bool:
    raw = os.environ.get("STINK_FUTURES_PRIVATE_WS", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _ms_to_s(ts: Any) -> float:
    if isinstance(ts, (int, float)):
        v = float(ts)
        return v / 1000.0 if v > 1e12 else v
    return 0.0


def _iso_to_ms(raw: Any) -> int:
    if isinstance(raw, (int, float)):
        v = float(raw)
        return int(v if v > 1e12 else v * 1000.0)
    if not isinstance(raw, str) or not raw:
        return 0
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return 0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _iso_to_s(raw: Any) -> float:
    ms = _iso_to_ms(raw)
    return ms / 1000.0 if ms else 0.0


def rest_fill_to_ws_row(row: dict[str, Any]) -> dict[str, Any]:
    """Map REST ``/fills`` row into the shape expected by ``normalize_fill``."""
    side = str(row.get("side") or "").lower()
    fill_time = row.get("time")
    if fill_time is None:
        fill_time = _iso_to_ms(row.get("fillTime") or row.get("fill_time"))
    return {
        "fill_id": row.get("fill_id") or row.get("fillId"),
        "order_id": row.get("order_id") or row.get("orderId"),
        "instrument": row.get("instrument") or row.get("symbol") or "",
        "symbol": row.get("symbol") or row.get("instrument") or "",
        "price": row.get("price"),
        "qty": row.get("qty") if row.get("qty") is not None else row.get("size"),
        "size": row.get("size") if row.get("size") is not None else row.get("qty"),
        "side": side,
        "buy": True if side.startswith("b") else False if side.startswith("s") else row.get("buy"),
        "fill_type": row.get("fill_type") or row.get("fillType") or "",
        "fee_paid": row.get("fee_paid") if "fee_paid" in row else row.get("fee"),
        "fee_currency": row.get("fee_currency") or row.get("feeCurrency") or "",
        "time": fill_time,
        "cliOrdId": row.get("cliOrdId") or row.get("cli_ord_id") or "",
        "order_type": row.get("order_type") or row.get("orderType") or "",
    }


def normalize_order(row: dict[str, Any]) -> dict[str, Any] | None:
    """Map WS open_orders row → REST-ish shape used by the broker."""
    oid = str(row.get("order_id") or row.get("orderId") or "")
    if not oid:
        return None
    instrument = str(row.get("instrument") or row.get("symbol") or "")
    direction = row.get("direction")
    if direction is None:
        side = str(row.get("side") or "").lower()
    else:
        side = "buy" if int(direction) == 0 else "sell"
    cli = row.get("cliOrdId") or row.get("cli_ord_id") or row.get("clientOrderId")
    qty = float(row.get("qty") or row.get("size") or 0.0)
    filled = float(row.get("filled") or row.get("filledSize") or 0.0)
    limit = float(row.get("limit_price") or row.get("limitPrice") or row.get("price") or 0.0)
    return {
        "order_id": oid,
        "orderId": oid,
        "symbol": instrument,
        "side": side,
        "size": qty,
        "qty": qty,
        "filledSize": filled,
        "filled": filled,
        "limitPrice": limit,
        "price": limit,
        "cliOrdId": str(cli) if cli else "",
        "cli_ord_id": str(cli) if cli else "",
        "reduceOnly": bool(row.get("reduce_only") or row.get("reduceOnly")),
        "type": str(row.get("type") or row.get("orderType") or ""),
        "time": row.get("time") or row.get("last_update_time"),
    }


def normalize_position(row: dict[str, Any]) -> dict[str, Any] | None:
    """Map WS open_positions row → REST-ish shape used by the broker."""
    instrument = str(row.get("instrument") or row.get("symbol") or "")
    if not instrument:
        return None
    bal = float(row.get("balance") or row.get("size") or 0.0)
    side_raw = str(row.get("side") or "").lower()
    if side_raw.startswith("l"):
        side = "long"
        size = abs(bal) if bal else abs(float(row.get("size") or 0.0))
    elif side_raw.startswith("s"):
        side = "short"
        size = abs(bal) if bal else abs(float(row.get("size") or 0.0))
    else:
        side = "long" if bal >= 0 else "short"
        size = abs(bal)
    entry = float(
        row.get("entry_price")
        or row.get("entryPrice")
        or row.get("price")
        or 0.0
    )
    return {
        "symbol": instrument,
        "side": side,
        "size": size,
        "balance": bal,
        "price": entry,
        "entryPrice": entry,
        "pnl": float(row.get("pnl") or 0.0),
        "mark_price": float(row.get("mark_price") or row.get("markPrice") or 0.0),
        "unrealized_funding": float(row.get("unrealized_funding") or 0.0),
    }


def normalize_fill(row: dict[str, Any], *, seq: int) -> dict[str, Any] | None:
    fill_id = str(row.get("fill_id") or row.get("fillId") or "")
    if not fill_id and not row.get("order_id"):
        return None
    buy = row.get("buy")
    if buy is None:
        side = str(row.get("side") or "").lower()
        if side.startswith("b"):
            side = "buy"
        elif side.startswith("s"):
            side = "sell"
        else:
            side = side or ""
    else:
        side = "buy" if bool(buy) else "sell"
    instrument = str(row.get("instrument") or row.get("symbol") or row.get("product_id") or "")
    cli = row.get("cliOrdId") or row.get("cli_ord_id") or ""
    fee_paid = row.get("fee_paid")
    try:
        fee_f = float(fee_paid) if fee_paid is not None else None
    except (TypeError, ValueError):
        fee_f = None
    ts = _ms_to_s(row.get("time"))
    time_raw = row.get("time")
    if isinstance(time_raw, (int, float)):
        time_ms = int(time_raw if float(time_raw) > 1e12 else float(time_raw) * 1000.0)
    else:
        time_ms = 0
    return {
        "seq": int(seq),
        "fill_id": fill_id or f"seq-{seq}",
        "order_id": str(row.get("order_id") or row.get("orderId") or ""),
        "cliOrdId": str(cli) if cli else "",
        "cli_ord_id": str(cli) if cli else "",
        "symbol": instrument,
        "price": float(row.get("price") or 0.0),
        "qty": float(row.get("qty") or row.get("size") or 0.0),
        "side": side,
        "fill_type": str(row.get("fill_type") or row.get("fillType") or ""),
        "fee_paid": fee_f,
        "fee_currency": str(row.get("fee_currency") or row.get("feeCurrency") or ""),
        "time": ts,
        "time_ms": time_ms,
        "order_type": str(row.get("order_type") or row.get("orderType") or ""),
        "fillTime": str(row.get("fillTime") or row.get("fill_time") or ""),
    }


def normalize_account_log(row: dict[str, Any], *, seq: int) -> dict[str, Any] | None:
    """Map account_log snapshot/delta row → ring entry."""
    log_id = row.get("id")
    booking = str(row.get("booking_uid") or row.get("bookingUid") or "")
    if log_id is None and not booking:
        return None
    try:
        realized_funding = float(row.get("realized_funding") or 0.0)
    except (TypeError, ValueError):
        realized_funding = 0.0
    try:
        fee = float(row.get("fee") or 0.0)
    except (TypeError, ValueError):
        fee = 0.0
    date_raw = row.get("date") or ""
    ts = _iso_to_s(date_raw)
    asset = str(row.get("asset") or "")
    contract = str(
        row.get("contract") or row.get("symbol") or row.get("instrument") or ""
    )
    return {
        "seq": int(seq),
        "id": log_id,
        "booking_uid": booking,
        "date": str(date_raw),
        "ts": ts,
        "asset": asset,
        "symbol": contract or asset,
        "info": str(row.get("info") or ""),
        "margin_account": str(row.get("margin_account") or row.get("marginAccount") or ""),
        "realized_pnl": float(row.get("realized_pnl") or 0.0),
        "fee": fee,
        "funding_rate": float(row.get("funding_rate") or 0.0),
        "realized_funding": realized_funding,
        "collateral": str(row.get("collateral") or ""),
        "execution": str(row.get("execution") or ""),
    }


@dataclass
class _PrivState:
    open_orders: dict[str, dict[str, Any]] = field(default_factory=dict)
    open_positions: dict[str, dict[str, Any]] = field(default_factory=dict)
    fills: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=DEFAULT_FILL_RING))
    fill_seq: int = 0
    seen_fill_ids: set[str] = field(default_factory=set)
    account_log: deque[dict[str, Any]] = field(
        default_factory=lambda: deque(maxlen=DEFAULT_ACCT_LOG_RING)
    )
    acct_log_seq: int = 0
    seen_acct_log_keys: set[str] = field(default_factory=set)
    connected: bool = False
    subscribed: set[str] = field(default_factory=set)
    authenticated: bool = False
    challenge: str = ""
    signed: str = ""
    last_msg_ts: float = 0.0
    last_error: str = ""
    connect_count: int = 0
    orders_snapshot_ok: bool = False
    positions_snapshot_ok: bool = False
    last_rest_reconcile_ts: float = 0.0
    last_rest_reconcile_n: int = 0
    rest_reconcile_count: int = 0


class FuturesPrivateWs:
    """Thread-safe private WS cache for gateway RPC."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_secret: str | None = None,
        url: str = DEFAULT_WS_URL,
        feeds: tuple[str, ...] = PRIVATE_FEEDS,
        stale_after_s: float = 90.0,
        fill_ring: int = DEFAULT_FILL_RING,
        acct_log_ring: int = DEFAULT_ACCT_LOG_RING,
        rest_fills_fn: RestFillsFn | None = None,
    ) -> None:
        if api_key is None or api_secret is None:
            api_key, api_secret, src = load_futures_credentials()
            log.info("private WS credentials from %s", src)
        self.api_key = api_key
        self.api_secret = api_secret
        self.url = url
        self.feeds = feeds
        self.stale_after_s = float(stale_after_s)
        ring = max(100, int(fill_ring))
        acct_ring = max(100, int(acct_log_ring))
        self._state = _PrivState(
            fills=deque(maxlen=ring),
            account_log=deque(maxlen=acct_ring),
        )
        self._rest_fills_fn = rest_fills_fn
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._transport: WSTransport | None = None
        self._challenge_fut: asyncio.Future[str] | None = None

    # --- public API -----------------------------------------------------

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._thread_main,
            name="futures-ws-private",
            daemon=True,
        )
        self._thread.start()

    def stop(self, *, timeout: float = 3.0) -> None:
        self._stop.set()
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
            self._state.subscribed.clear()
            self._state.authenticated = False

    def connected(self) -> bool:
        with self._lock:
            return self._state.connected and bool(self._state.subscribed)

    def is_healthy(self, *, max_age_s: float | None = None) -> bool:
        """Healthy when subscribed and either recently active or snapshotted.

        Flat accounts often receive no private deltas for minutes. Treat
        connected + snapshot-complete sockets as healthy so runners do not
        fall back to REST open_orders/positions (and so we do not force
        reconnect storms). Transport liveness is picows auto-ping.
        """
        age_lim = self.stale_after_s if max_age_s is None else float(max_age_s)
        with self._lock:
            if not (self._state.connected and self._state.subscribed):
                return False
            # Need at least orders + positions feeds (fills may be quiet).
            need = {"open_orders", "open_positions"} & set(self.feeds)
            if need and not need.issubset(self._state.subscribed):
                return False
            if self._state.orders_snapshot_ok and self._state.positions_snapshot_ok:
                return True
            if self._state.last_msg_ts <= 0:
                return False
            return (time.time() - self._state.last_msg_ts) <= age_lim

    def last_msg_age_s(self) -> float:
        with self._lock:
            if self._state.last_msg_ts <= 0:
                return float("inf")
            return max(0.0, time.time() - self._state.last_msg_ts)

    def open_orders(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._state.open_orders.values())

    def open_positions(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._state.open_positions.values())

    def fills_since(self, cursor: int | None = None) -> dict[str, Any]:
        """Idempotent drain: return fills with seq > cursor and the new cursor."""
        cur = int(cursor or 0)
        with self._lock:
            fills = [f for f in self._state.fills if int(f.get("seq") or 0) > cur]
            if fills:
                new_cur = max(int(f["seq"]) for f in fills)
            elif self._state.fills:
                new_cur = max(cur, int(self._state.fills[-1]["seq"]))
            else:
                new_cur = cur
            return {"cursor": new_cur, "fills": list(fills)}

    def account_log_since(self, cursor: int | None = None) -> dict[str, Any]:
        """Idempotent drain: account_log entries with seq > cursor."""
        cur = int(cursor or 0)
        with self._lock:
            logs = [e for e in self._state.account_log if int(e.get("seq") or 0) > cur]
            if logs:
                new_cur = max(int(e["seq"]) for e in logs)
            elif self._state.account_log:
                new_cur = max(cur, int(self._state.account_log[-1]["seq"]))
            else:
                new_cur = cur
            return {"cursor": new_cur, "logs": list(logs)}

    def set_rest_fills_fn(self, fn: RestFillsFn | None) -> None:
        self._rest_fills_fn = fn

    def backfill_rest_fills(self, rows: list[dict[str, Any]] | None = None) -> int:
        """Merge REST ``/fills`` into the ring; dedupe by ``fill_id``. Returns new count."""
        if rows is None:
            fn = self._rest_fills_fn
            if fn is None:
                return 0
            try:
                rows = list(fn(None) or [])
            except Exception:
                log.exception("REST fills backfill fetch failed")
                return 0
        added = 0
        for row in rows:
            if not isinstance(row, dict):
                continue
            if self._ingest_fill(rest_fill_to_ws_row(row)):
                added += 1
        with self._lock:
            self._state.last_rest_reconcile_ts = time.time()
            self._state.last_rest_reconcile_n = added
            self._state.rest_reconcile_count += 1
        if added:
            log.info("private WS REST fills backfill added=%d total_rows=%d", added, len(rows))
        return added

    def status(self) -> dict[str, Any]:
        with self._lock:
            fills = self._state.fills
            logs = self._state.account_log
            fill_cursor = int(fills[-1]["seq"]) if fills else 0
            acct_cursor = int(logs[-1]["seq"]) if logs else 0
            healthy = self.is_healthy()
            return {
                "connected": self._state.connected,
                "authenticated": self._state.authenticated,
                "subscribed": sorted(self._state.subscribed),
                "healthy": healthy,
                "last_msg_age_s": self.last_msg_age_s(),
                "n_orders": len(self._state.open_orders),
                "n_positions": len(self._state.open_positions),
                "n_fills_buffered": len(fills),
                "fill_cursor": fill_cursor,
                "n_account_log_buffered": len(logs),
                "account_log_cursor": acct_cursor,
                "connect_count": self._state.connect_count,
                "orders_snapshot_ok": self._state.orders_snapshot_ok,
                "positions_snapshot_ok": self._state.positions_snapshot_ok,
                "rest_reconcile_count": self._state.rest_reconcile_count,
                "last_rest_reconcile_n": self._state.last_rest_reconcile_n,
                "last_rest_reconcile_age_s": (
                    max(0.0, time.time() - self._state.last_rest_reconcile_ts)
                    if self._state.last_rest_reconcile_ts > 0
                    else None
                ),
                "last_error": self._state.last_error,
                "feeds": list(self.feeds),
            }

    # --- thread / asyncio -----------------------------------------------

    def _thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._run_forever())
        except Exception:
            log.exception("futures private WS thread crashed")
        finally:
            try:
                loop.close()
            except Exception:
                pass
            self._loop = None
            with self._lock:
                self._state.connected = False
                self._state.subscribed.clear()
                self._state.authenticated = False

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
                    self._state.subscribed.clear()
                    self._state.authenticated = False
                log.warning(
                    "futures private WS session ended: %s; reconnect in %.1fs",
                    e,
                    backoff,
                )
            if self._stop.is_set():
                break
            await asyncio.sleep(backoff)
            backoff = min(30.0, backoff * 1.7)

    async def _session(self) -> None:
        feed_self = self
        challenge_ready = asyncio.Event()

        class _Listener(WSListener):
            def on_ws_connected(self, transport: WSTransport) -> None:
                feed_self._transport = transport
                with feed_self._lock:
                    feed_self._state.connected = True
                    feed_self._state.connect_count += 1
                    feed_self._state.last_error = ""
                    feed_self._state.subscribed.clear()
                    feed_self._state.authenticated = False
                    feed_self._state.orders_snapshot_ok = False
                    feed_self._state.positions_snapshot_ok = False
                log.info("futures private WS connected url=%s", feed_self.url)
                payload = {"event": "challenge", "api_key": feed_self.api_key}
                transport.send(WSMsgType.TEXT, json.dumps(payload).encode("utf-8"))

            def on_ws_frame(self, transport: WSTransport, frame: Any) -> None:
                if frame.msg_type != WSMsgType.TEXT:
                    return
                try:
                    text = frame.get_payload_as_utf8_text()
                    msg = json.loads(text)
                except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
                    return
                feed_self._handle_message(msg, transport, challenge_ready)

            def on_ws_disconnected(self, transport: WSTransport) -> None:
                with feed_self._lock:
                    feed_self._state.connected = False
                    feed_self._state.subscribed.clear()
                    feed_self._state.authenticated = False
                feed_self._transport = None
                log.warning("futures private WS disconnected")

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
            try:
                await asyncio.wait_for(challenge_ready.wait(), timeout=15.0)
            except asyncio.TimeoutError as e:
                raise RuntimeError("private WS challenge timeout") from e
            self._subscribe_all(transport)
            # Reconnect gap-fill: REST /fills into ring (deduped) so fills_since
            # does not miss events lost while disconnected.
            await self._reconcile_rest_fills_async()
            while not self._stop.is_set():
                await asyncio.sleep(HEALTH_CHECK_S)
                if self._stop.is_set():
                    break
                # Private feeds can be quiet; allow long idle but force reconnect if dead.
                # Keepalive is picows protocol ping (not app JSON ping).
                if not self.is_healthy(max_age_s=max(self.stale_after_s * 2, 120.0)):
                    raise RuntimeError("futures private WS stale; forcing reconnect")
        finally:
            try:
                transport.disconnect()
            except Exception:
                pass
            self._transport = None
            with self._lock:
                self._state.connected = False
                self._state.subscribed.clear()
                self._state.authenticated = False

    def _subscribe_all(self, transport: WSTransport) -> None:
        with self._lock:
            challenge = self._state.challenge
            signed = self._state.signed
        if not challenge or not signed:
            raise RuntimeError("missing signed challenge")
        for feed in self.feeds:
            payload = {
                "event": "subscribe",
                "feed": feed,
                "api_key": self.api_key,
                "original_challenge": challenge,
                "signed_challenge": signed,
            }
            transport.send(WSMsgType.TEXT, json.dumps(payload).encode("utf-8"))
            log.info("futures private WS subscribe feed=%s", feed)

    async def _reconcile_rest_fills_async(self) -> None:
        fn = self._rest_fills_fn
        if fn is None:
            return
        try:
            rows = await asyncio.to_thread(fn, None)
        except Exception:
            log.exception("REST fills reconcile failed")
            return
        try:
            self.backfill_rest_fills(list(rows or []))
        except Exception:
            log.exception("REST fills backfill apply failed")

    def _handle_message(
        self,
        msg: dict[str, Any],
        transport: WSTransport,
        challenge_ready: asyncio.Event,
    ) -> None:
        now = time.time()
        event = msg.get("event")
        if event:
            if event == "challenge":
                challenge = str(msg.get("message") or msg.get("challenge") or "")
                if not challenge:
                    log.warning("private WS empty challenge: %s", msg)
                    return
                signed = sign_challenge(self.api_secret, challenge)
                with self._lock:
                    self._state.challenge = challenge
                    self._state.signed = signed
                    self._state.authenticated = True
                    self._state.last_msg_ts = now
                log.info("futures private WS challenge ok")
                challenge_ready.set()
            elif event == "subscribed":
                feed = str(msg.get("feed") or "")
                with self._lock:
                    if feed:
                        self._state.subscribed.add(feed)
                    self._state.last_msg_ts = now
                    self._state.last_error = ""
                log.info("futures private WS subscribed feed=%s", feed)
            elif event == "pong":
                # App pongs unused (protocol ping only); keep for forward-compat.
                with self._lock:
                    self._state.last_msg_ts = now
                    self._state.last_error = ""
            elif event in ("subscribed_failed", "error", "alert"):
                log.warning("futures private WS event=%s msg=%s", event, msg)
                with self._lock:
                    self._state.last_error = str(msg)
            return

        feed = str(msg.get("feed") or "")
        with self._lock:
            self._state.last_msg_ts = now
            self._state.last_error = ""

        if feed == "fills_snapshot":
            for row in msg.get("fills") or []:
                if isinstance(row, dict):
                    self._ingest_fill(row)
        elif feed == "fills":
            # Delta may be a single fill object or list under "fills"
            if isinstance(msg.get("fills"), list):
                for row in msg["fills"]:
                    if isinstance(row, dict):
                        self._ingest_fill(row)
            elif "order_id" in msg or "fill_id" in msg or "instrument" in msg:
                self._ingest_fill(msg)
        elif feed == "open_orders_snapshot":
            orders: dict[str, dict[str, Any]] = {}
            for row in msg.get("orders") or []:
                if not isinstance(row, dict):
                    continue
                norm = normalize_order(row)
                if norm:
                    orders[norm["order_id"]] = norm
            with self._lock:
                self._state.open_orders = orders
                self._state.orders_snapshot_ok = True
        elif feed == "open_orders":
            if msg.get("is_cancel"):
                oid = str(msg.get("order_id") or (msg.get("order") or {}).get("order_id") or "")
                if oid:
                    with self._lock:
                        self._state.open_orders.pop(oid, None)
            else:
                order = msg.get("order")
                if isinstance(order, dict):
                    norm = normalize_order(order)
                    if norm:
                        with self._lock:
                            if msg.get("is_cancel"):
                                self._state.open_orders.pop(norm["order_id"], None)
                            else:
                                self._state.open_orders[norm["order_id"]] = norm
        elif feed in ("open_positions", "open_positions_snapshot"):
            positions_raw = msg.get("positions")
            if isinstance(positions_raw, list):
                positions: dict[str, dict[str, Any]] = {}
                for row in positions_raw:
                    if not isinstance(row, dict):
                        continue
                    norm = normalize_position(row)
                    if norm and abs(float(norm.get("size") or 0.0)) > 0:
                        positions[norm["symbol"]] = norm
                with self._lock:
                    self._state.open_positions = positions
                    self._state.positions_snapshot_ok = True
        elif feed == "account_log_snapshot":
            for row in msg.get("logs") or []:
                if isinstance(row, dict):
                    self._ingest_account_log(row)
        elif feed == "account_log":
            entry = msg.get("new_entry") or msg.get("entry")
            if isinstance(entry, dict):
                self._ingest_account_log(entry)
            elif isinstance(msg.get("logs"), list):
                for row in msg["logs"]:
                    if isinstance(row, dict):
                        self._ingest_account_log(row)

    def _ingest_fill(self, row: dict[str, Any]) -> bool:
        with self._lock:
            fid = str(row.get("fill_id") or row.get("fillId") or "")
            if fid and fid in self._state.seen_fill_ids:
                return False
            self._state.fill_seq += 1
            seq = self._state.fill_seq
            norm = normalize_fill(row, seq=seq)
            if norm is None:
                self._state.fill_seq -= 1
                return False
            if fid:
                self._state.seen_fill_ids.add(fid)
                # Bound seen set roughly with ring
                if len(self._state.seen_fill_ids) > DEFAULT_FILL_RING * 2:
                    self._state.seen_fill_ids.clear()
                    for f in self._state.fills:
                        if f.get("fill_id"):
                            self._state.seen_fill_ids.add(str(f["fill_id"]))
            self._state.fills.append(norm)
            return True

    def _ingest_account_log(self, row: dict[str, Any]) -> bool:
        with self._lock:
            log_id = row.get("id")
            booking = str(row.get("booking_uid") or row.get("bookingUid") or "")
            key = f"id:{log_id}" if log_id is not None else f"uid:{booking}"
            if key in self._state.seen_acct_log_keys:
                return False
            self._state.acct_log_seq += 1
            seq = self._state.acct_log_seq
            norm = normalize_account_log(row, seq=seq)
            if norm is None:
                self._state.acct_log_seq -= 1
                return False
            self._state.seen_acct_log_keys.add(key)
            if len(self._state.seen_acct_log_keys) > DEFAULT_ACCT_LOG_RING * 2:
                self._state.seen_acct_log_keys.clear()
                for e in self._state.account_log:
                    if e.get("id") is not None:
                        self._state.seen_acct_log_keys.add(f"id:{e['id']}")
                    elif e.get("booking_uid"):
                        self._state.seen_acct_log_keys.add(f"uid:{e['booking_uid']}")
            self._state.account_log.append(norm)
            return True


__all__ = [
    "DEFAULT_WS_URL",
    "FuturesPrivateWs",
    "normalize_account_log",
    "normalize_fill",
    "normalize_order",
    "normalize_position",
    "private_ws_enabled",
    "rest_fill_to_ws_row",
    "sign_challenge",
]
