"""Deribit API v2 JSON-RPC WebSocket client (testnet by default).

Owns market/user subscriptions and thread-safe BBO / open-order / position caches.
Does not place orders. Production URL is gated by ``DERIBIT_USE_PROD=1``.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import time
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

logger = logging.getLogger(__name__)

WS_TESTNET = "wss://test.deribit.com/ws/api/v2"
WS_PROD = "wss://www.deribit.com/ws/api/v2"

DEFAULT_BOOK_INTERVAL = "100ms"
DEFAULT_TICKER_INTERVAL = "100ms"
USER_ORDERS_CHANNEL = "user.orders.future.BTC.raw"
USER_TRADES_CHANNEL = "user.trades.future.BTC.raw"
USER_CHANGES_CHANNEL = "user.changes.future.BTC.raw"

JsonDict = dict[str, Any]
BboCache = dict[str, "BBO"]
OrderCache = dict[str, "OpenOrder"]
PositionCache = dict[str, "Position"]


def env_flag(name: str, default: str = "0") -> bool:
    """True when env var is a common truthy string (1/true/yes/on)."""
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "on"}


def use_prod() -> bool:
    """Kill-switch: production only when ``DERIBIT_USE_PROD=1`` (default off)."""
    return env_flag("DERIBIT_USE_PROD", "0")


def resolve_ws_url(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    return WS_PROD if use_prod() else WS_TESTNET


def _first_env(*names: str) -> str:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def credentials_from_env() -> tuple[str, str]:
    """Resolve API client id/secret from env aliases.

    Preference matches ``/home/dev/.env`` + mercat ``ws_auth`` examples::

        DERIBIT_API_KEY / DERIBIT_API_SECRET
        DERIBIT_CLIENT_ID / DERIBIT_CLIENT_SECRET
        DERIBIT_KEY / DERIBIT_SECRET   # archival example.py
    """
    key = _first_env("DERIBIT_API_KEY", "DERIBIT_CLIENT_ID", "DERIBIT_KEY")
    secret = _first_env(
        "DERIBIT_API_SECRET", "DERIBIT_CLIENT_SECRET", "DERIBIT_SECRET"
    )
    return key, secret


def auth_grant_from_env(default: str = "client_credentials") -> str:
    """``DERIBIT_AUTH_GRANT``: ``client_credentials`` (default) or ``client_signature``."""
    raw = os.environ.get("DERIBIT_AUTH_GRANT", default).strip().lower()
    if raw in {"client_signature", "signature", "sig"}:
        return "client_signature"
    return "client_credentials"


@dataclass(frozen=True)
class AuthTokens:
    access_token: str
    refresh_token: str
    expires_in: int
    token_type: str = "bearer"
    scope: str = ""
    raw: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BBO:
    instrument_name: str
    bid: float | None
    ask: float | None
    bid_amount: float | None = None
    ask_amount: float | None = None
    ts_ms: int | None = None
    source: str = "book"


@dataclass(frozen=True)
class OpenOrder:
    order_id: str
    instrument_name: str
    direction: str
    price: float
    amount: float
    filled_amount: float = 0.0
    order_state: str = "open"
    order_type: str = "limit"
    raw: Mapping[str, Any] = field(default_factory=dict)

    @property
    def is_open(self) -> bool:
        return self.order_state in {"open", "untriggered"}


@dataclass(frozen=True)
class Position:
    instrument_name: str
    size: float
    direction: str | None = None
    average_price: float | None = None
    mark_price: float | None = None
    raw: Mapping[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pure parsers (unit-tested; no network)
# ---------------------------------------------------------------------------


def parse_auth_result(result: Mapping[str, Any]) -> AuthTokens:
    """Parse ``public/auth`` ``result`` object."""
    if not isinstance(result, Mapping):
        raise ValueError("auth result must be an object")
    access = result.get("access_token")
    refresh = result.get("refresh_token")
    if not access or not refresh:
        raise ValueError("auth result missing access_token or refresh_token")
    expires = int(result.get("expires_in") or 0)
    return AuthTokens(
        access_token=str(access),
        refresh_token=str(refresh),
        expires_in=expires,
        token_type=str(result.get("token_type") or "bearer"),
        scope=str(result.get("scope") or ""),
        raw=dict(result),
    )


def parse_subscribe_result(result: Any) -> list[str]:
    """Parse ``public/subscribe`` / ``private/subscribe`` ``result`` (channel list)."""
    if result is None:
        return []
    if isinstance(result, list):
        return [str(c) for c in result]
    if isinstance(result, Mapping) and "channels" in result:
        return [str(c) for c in result["channels"]]
    raise ValueError(f"unexpected subscribe result: {result!r}")


def parse_rpc_error(msg: Mapping[str, Any]) -> str | None:
    err = msg.get("error")
    if not err:
        return None
    if isinstance(err, Mapping):
        code = err.get("code")
        message = err.get("message")
        data = err.get("data")
        return f"{code}: {message}" + (f" ({data})" if data is not None else "")
    return str(err)


def is_subscription_notification(msg: Mapping[str, Any]) -> bool:
    return msg.get("method") == "subscription" and isinstance(msg.get("params"), Mapping)


def subscription_channel(msg: Mapping[str, Any]) -> str:
    params = msg.get("params") or {}
    return str(params.get("channel") or "")


def subscription_data(msg: Mapping[str, Any]) -> Any:
    params = msg.get("params") or {}
    return params.get("data")


def _level_price_amount(level: Any) -> tuple[float | None, float | None]:
    """Parse one book level: ``[price, amount]`` or ``[action, price, amount]``."""
    if isinstance(level, Mapping):
        price = level.get("price")
        amount = level.get("amount")
        return (
            float(price) if price is not None else None,
            float(amount) if amount is not None else None,
        )
    if isinstance(level, (list, tuple)):
        if len(level) >= 3 and isinstance(level[0], str):
            # change-stream form: ["new"|"change"|"delete", price, amount]
            try:
                return float(level[1]), float(level[2])
            except (TypeError, ValueError):
                return None, None
        if len(level) >= 2:
            try:
                return float(level[0]), float(level[1])
            except (TypeError, ValueError):
                return None, None
    return None, None


def _first_level_price_amount(levels: Any) -> tuple[float | None, float | None]:
    if not levels:
        return None, None
    return _level_price_amount(levels[0])


def bbo_from_book_data(data: Mapping[str, Any]) -> BBO | None:
    """Build BBO from a book channel ``data`` payload (snapshot or change)."""
    if not isinstance(data, Mapping):
        return None
    name = data.get("instrument_name")
    if not name:
        return None
    bids = data.get("bids") or []
    asks = data.get("asks") or []
    # change notifications are deltas (action triples), not a sorted book —
    # do not treat the first delta as BBO; ticker channel keeps tops fresh.
    if data.get("type") == "change":
        return None
    bid, bid_amt = _first_level_price_amount(bids)
    ask, ask_amt = _first_level_price_amount(asks)
    if bid is None and ask is None:
        return None
    ts = data.get("timestamp")
    return BBO(
        instrument_name=str(name),
        bid=bid,
        ask=ask,
        bid_amount=bid_amt,
        ask_amount=ask_amt,
        ts_ms=int(ts) if ts is not None else None,
        source="book",
    )


def bbo_from_ticker_data(data: Mapping[str, Any]) -> BBO | None:
    if not isinstance(data, Mapping):
        return None
    name = data.get("instrument_name")
    if not name:
        return None
    bid = data.get("best_bid_price")
    ask = data.get("best_ask_price")
    if bid is None and ask is None:
        return None
    ts = data.get("timestamp")
    return BBO(
        instrument_name=str(name),
        bid=float(bid) if bid is not None else None,
        ask=float(ask) if ask is not None else None,
        bid_amount=float(data["best_bid_amount"]) if data.get("best_bid_amount") is not None else None,
        ask_amount=float(data["best_ask_amount"]) if data.get("best_ask_amount") is not None else None,
        ts_ms=int(ts) if ts is not None else None,
        source="ticker",
    )


def parse_open_order(obj: Mapping[str, Any]) -> OpenOrder | None:
    if not isinstance(obj, Mapping):
        return None
    order_id = obj.get("order_id")
    instrument = obj.get("instrument_name")
    if not order_id or not instrument:
        return None
    price = obj.get("price")
    amount = obj.get("amount")
    if price is None or amount is None:
        return None
    return OpenOrder(
        order_id=str(order_id),
        instrument_name=str(instrument),
        direction=str(obj.get("direction") or ""),
        price=float(price),
        amount=float(amount),
        filled_amount=float(obj.get("filled_amount") or 0.0),
        order_state=str(obj.get("order_state") or "open"),
        order_type=str(obj.get("order_type") or "limit"),
        raw=dict(obj),
    )


def parse_position(obj: Mapping[str, Any]) -> Position | None:
    if not isinstance(obj, Mapping):
        return None
    instrument = obj.get("instrument_name")
    if not instrument:
        return None
    size = obj.get("size")
    if size is None:
        size = obj.get("size_currency")
    if size is None:
        return None
    avg = obj.get("average_price")
    mark = obj.get("mark_price")
    return Position(
        instrument_name=str(instrument),
        size=float(size),
        direction=str(obj["direction"]) if obj.get("direction") is not None else None,
        average_price=float(avg) if avg is not None else None,
        mark_price=float(mark) if mark is not None else None,
        raw=dict(obj),
    )


def market_channels_for_instruments(
    instruments: Sequence[str],
    *,
    book_interval: str = DEFAULT_BOOK_INTERVAL,
    ticker_interval: str = DEFAULT_TICKER_INTERVAL,
) -> list[str]:
    channels: list[str] = []
    for name in instruments:
        channels.append(f"book.{name}.{book_interval}")
        channels.append(f"ticker.{name}.{ticker_interval}")
    return channels


def user_channels() -> list[str]:
    return [USER_ORDERS_CHANNEL, USER_TRADES_CHANNEL, USER_CHANGES_CHANNEL]


def filter_btc_futures(instruments: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return active BTC future instrument names (includes perpetual)."""
    out: list[str] = []
    for inst in instruments:
        if not isinstance(inst, Mapping):
            continue
        if inst.get("kind") != "future":
            continue
        if str(inst.get("base_currency") or "").upper() != "BTC":
            # some payloads only have instrument_name
            name = str(inst.get("instrument_name") or "")
            if not name.upper().startswith("BTC"):
                continue
        if inst.get("is_active") is False:
            continue
        name = inst.get("instrument_name")
        if name:
            out.append(str(name))
    return out


def build_auth_params(client_id: str, client_secret: str) -> JsonDict:
    """``public/auth`` params for ``grant_type=client_credentials``.

    Field order matches mercat ``encode_auth`` / Deribit WS examples
    (``client_id``, ``client_secret``, ``grant_type``).
    """
    return {
        "client_id": client_id,
        "client_secret": client_secret,
        "grant_type": "client_credentials",
    }


def build_refresh_params(refresh_token: str) -> JsonDict:
    """``public/auth`` params for ``grant_type=refresh_token``."""
    return {
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
    }


def sign_ws_auth(
    client_secret: str,
    timestamp_ms: int,
    nonce: str,
    data: str = "",
) -> str:
    """HMAC-SHA256 hex signature for WS ``client_signature`` grant.

    ``StringToSign = Timestamp + "\\n" + Nonce + "\\n" + Data``
    (stdlib ``hmac``; same algorithm as arathi ``hmac_sha256_digest``).
    """
    string_to_sign = f"{timestamp_ms}\n{nonce}\n{data}"
    digest = hmac.new(
        client_secret.encode("utf-8"),
        string_to_sign.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return digest


def build_signature_auth_params(
    client_id: str,
    client_secret: str,
    *,
    timestamp_ms: int | None = None,
    nonce: str | None = None,
    data: str = "",
) -> JsonDict:
    """``public/auth`` params for ``grant_type=client_signature`` (WS formula)."""
    ts = int(timestamp_ms if timestamp_ms is not None else time.time() * 1000)
    n = nonce if nonce is not None else secrets.token_hex(4)
    return {
        "grant_type": "client_signature",
        "client_id": client_id,
        "timestamp": ts,
        "nonce": n,
        "data": data,
        "signature": sign_ws_auth(client_secret, ts, n, data),
    }


def build_rpc(method: str, params: Mapping[str, Any] | None, req_id: int) -> JsonDict:
    msg: JsonDict = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        msg["params"] = dict(params)
    return msg


# ---------------------------------------------------------------------------
# Thread-safe caches
# ---------------------------------------------------------------------------


class MarketState:
    """Thread-safe BBO / open-order / position caches."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._bbo: BboCache = {}
        self._orders: OrderCache = {}
        self._positions: PositionCache = {}
        self._subscribed: set[str] = set()
        self._authed = False
        self._last_msg_ts: float | None = None

    def mark_message(self) -> None:
        with self._lock:
            self._last_msg_ts = time.time()

    def set_authed(self, value: bool) -> None:
        with self._lock:
            self._authed = value

    @property
    def authed(self) -> bool:
        with self._lock:
            return self._authed

    def add_subscribed(self, channels: Sequence[str]) -> None:
        with self._lock:
            self._subscribed.update(channels)

    def subscribed(self) -> set[str]:
        with self._lock:
            return set(self._subscribed)

    def upsert_bbo(self, bbo: BBO) -> None:
        with self._lock:
            prev = self._bbo.get(bbo.instrument_name)
            # Prefer book snapshots; ticker may fill gaps when book change is partial
            if prev is not None and bbo.source == "ticker" and prev.source == "book":
                merged = BBO(
                    instrument_name=bbo.instrument_name,
                    bid=bbo.bid if bbo.bid is not None else prev.bid,
                    ask=bbo.ask if bbo.ask is not None else prev.ask,
                    bid_amount=bbo.bid_amount if bbo.bid_amount is not None else prev.bid_amount,
                    ask_amount=bbo.ask_amount if bbo.ask_amount is not None else prev.ask_amount,
                    ts_ms=bbo.ts_ms or prev.ts_ms,
                    source="book",
                )
                self._bbo[bbo.instrument_name] = merged
            else:
                if prev is not None and bbo.source == "book" and (bbo.bid is None or bbo.ask is None):
                    # partial book change: merge tops
                    self._bbo[bbo.instrument_name] = BBO(
                        instrument_name=bbo.instrument_name,
                        bid=bbo.bid if bbo.bid is not None else prev.bid,
                        ask=bbo.ask if bbo.ask is not None else prev.ask,
                        bid_amount=bbo.bid_amount if bbo.bid_amount is not None else prev.bid_amount,
                        ask_amount=bbo.ask_amount if bbo.ask_amount is not None else prev.ask_amount,
                        ts_ms=bbo.ts_ms or prev.ts_ms,
                        source="book",
                    )
                else:
                    self._bbo[bbo.instrument_name] = bbo

    def get_bbo(self, instrument: str | None = None) -> BBO | dict[str, BBO]:
        with self._lock:
            if instrument is None:
                return deepcopy(self._bbo)
            return deepcopy(self._bbo.get(instrument))  # type: ignore[return-value]

    def upsert_order(self, order: OpenOrder) -> None:
        with self._lock:
            if order.is_open:
                self._orders[order.order_id] = order
            else:
                self._orders.pop(order.order_id, None)

    def replace_orders(self, orders: Sequence[OpenOrder]) -> None:
        with self._lock:
            self._orders = {o.order_id: o for o in orders if o.is_open}

    def get_open_orders(
        self, instrument: str | None = None
    ) -> list[OpenOrder]:
        with self._lock:
            vals = list(self._orders.values())
            if instrument is not None:
                vals = [o for o in vals if o.instrument_name == instrument]
            return deepcopy(vals)

    def upsert_position(self, position: Position) -> None:
        with self._lock:
            if position.size == 0:
                self._positions.pop(position.instrument_name, None)
            else:
                self._positions[position.instrument_name] = position

    def replace_positions(self, positions: Sequence[Position]) -> None:
        with self._lock:
            self._positions = {
                p.instrument_name: p for p in positions if p.size != 0
            }

    def get_positions(self, instrument: str | None = None) -> list[Position] | Position | None:
        with self._lock:
            if instrument is not None:
                return deepcopy(self._positions.get(instrument))
            return deepcopy(list(self._positions.values()))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "authed": self._authed,
                "subscribed": sorted(self._subscribed),
                "bbo": {k: deepcopy(v) for k, v in self._bbo.items()},
                "open_orders": deepcopy(list(self._orders.values())),
                "positions": deepcopy(list(self._positions.values())),
                "last_msg_ts": self._last_msg_ts,
            }


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class DeribitWsClient:
    """Async JSON-RPC WSS client with a sync-friendly threaded runner.

    Typical usage::

        client = DeribitWsClient.from_env()
        client.start()           # background thread
        client.wait_ready(10)
        print(client.get_bbo())
        client.stop()
    """

    def __init__(
        self,
        *,
        ws_url: str | None = None,
        client_id: str = "",
        client_secret: str = "",
        currency: str = "BTC",
        book_interval: str = DEFAULT_BOOK_INTERVAL,
        ticker_interval: str = DEFAULT_TICKER_INTERVAL,
        instruments: Sequence[str] | None = None,
        auto_discover_futures: bool = True,
        ping_interval: float = 20.0,
        auth_grant: str | None = None,
        on_notification: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        self.ws_url = resolve_ws_url(ws_url)
        if use_prod() and self.ws_url == WS_PROD:
            logger.warning("DERIBIT_USE_PROD=1 — connecting to production WSS")
        self.client_id = client_id
        self.client_secret = client_secret
        self.auth_grant = (
            auth_grant.strip().lower()
            if auth_grant
            else auth_grant_from_env()
        )
        if self.auth_grant in {"signature", "sig"}:
            self.auth_grant = "client_signature"
        if self.auth_grant not in {"client_credentials", "client_signature"}:
            self.auth_grant = "client_credentials"
        self.currency = currency
        self.book_interval = book_interval
        self.ticker_interval = ticker_interval
        self._fixed_instruments = list(instruments) if instruments else None
        self.auto_discover_futures = auto_discover_futures
        self.ping_interval = ping_interval
        self.on_notification = on_notification

        self.state = MarketState()
        self.instruments: list[str] = list(self._fixed_instruments or [])
        self._instrument_meta: dict[str, JsonDict] = {}
        self._books: dict[str, JsonDict] = {}
        self._tokens: AuthTokens | None = None
        self._token_expires_at: float | None = None
        self._req_id = 0
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._ws: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self.enable_cancel_on_disconnect = True

    @classmethod
    def from_env(cls, **kwargs: Any) -> DeribitWsClient:
        key, secret = credentials_from_env()
        kwargs.setdefault("auth_grant", auth_grant_from_env())
        return cls(client_id=key, client_secret=secret, **kwargs)

    # -- gateway-facing aliases ----------------------------------------------

    @property
    def url(self) -> str:
        return self.ws_url

    @property
    def connected(self) -> bool:
        return self._ws is not None and self._ready.is_set()

    @property
    def access_token(self) -> str | None:
        return self._tokens.access_token if self._tokens else None

    @property
    def last_error(self) -> str | None:
        return str(self._error) if self._error is not None else None

    # -- sync cache accessors -------------------------------------------------

    def get_bbo(self, instrument: str | None = None) -> BBO | dict[str, BBO] | None:
        return self.state.get_bbo(instrument)

    def get_book(self, instrument: str) -> dict[str, Any] | None:
        with self.state._lock:
            book = self._books.get(instrument)
            return deepcopy(book) if book else None

    def get_open_orders(self, instrument: str | None = None) -> list[OpenOrder]:
        return self.state.get_open_orders(instrument)

    def get_positions(self, instrument: str | None = None) -> list[Position] | Position | None:
        return self.state.get_positions(instrument)

    def list_instruments(self) -> list[dict[str, Any]]:
        if self._instrument_meta:
            return [deepcopy(v) for v in self._instrument_meta.values()]
        return [
            {"instrument_name": n, "kind": "future", "base_currency": self.currency}
            for n in self.instruments
        ]

    def list_open_orders(self, instrument_name: str | None = None) -> list[dict[str, Any]]:
        return [dict(o.raw) if o.raw else {
            "order_id": o.order_id,
            "instrument_name": o.instrument_name,
            "direction": o.direction,
            "price": o.price,
            "amount": o.amount,
            "order_state": o.order_state,
        } for o in self.get_open_orders(instrument_name)]

    def list_positions(self) -> list[dict[str, Any]]:
        pos = self.get_positions()
        if not isinstance(pos, list):
            return []
        return [
            dict(p.raw)
            if p.raw
            else {
                "instrument_name": p.instrument_name,
                "size": p.size,
                "direction": p.direction,
                "average_price": p.average_price,
                "mark_price": p.mark_price,
            }
            for p in pos
        ]

    def refresh_instruments(self) -> list[dict[str, Any]]:
        return self.call("public/get_instruments", {
            "currency": self.currency,
            "kind": "future",
            "expired": False,
        }) or self.list_instruments()

    def fetch_positions(self) -> list[dict[str, Any]]:
        raw = self.call(
            "private/get_positions",
            {"currency": self.currency, "kind": "future"},
        )
        if isinstance(raw, list):
            positions = [
                p for p in (parse_position(x) for x in raw if isinstance(x, Mapping)) if p
            ]
            self.state.replace_positions(positions)
        return self.list_positions()

    def fetch_open_orders(self, instrument_name: str | None = None) -> list[dict[str, Any]]:
        if instrument_name:
            raw = self.call(
                "private/get_open_orders_by_instrument",
                {"instrument_name": instrument_name},
            )
        else:
            raw = self.call(
                "private/get_open_orders_by_currency",
                {"currency": self.currency, "kind": "future"},
            )
        if isinstance(raw, list):
            orders = [
                o for o in (parse_open_order(x) for x in raw if isinstance(x, Mapping)) if o
            ]
            if instrument_name is None:
                self.state.replace_orders(orders)
            else:
                # merge: drop instrument then add
                existing = [
                    o for o in self.get_open_orders() if o.instrument_name != instrument_name
                ]
                self.state.replace_orders(existing + orders)
        return self.list_open_orders(instrument_name)

    def call(self, method: str, params: Mapping[str, Any] | None = None, *, timeout: float = 30.0) -> Any:
        """Thread-safe sync RPC against the background loop."""
        loop = self._loop
        if loop is None or not loop.is_running():
            raise ConnectionError("WebSocket not connected")
        fut = asyncio.run_coroutine_threadsafe(self.request(method, params, timeout=timeout), loop)
        return fut.result(timeout=timeout + 5.0)

    def buy(self, **params: Any) -> Any:
        return self.call("private/buy", params)

    def sell(self, **params: Any) -> Any:
        return self.call("private/sell", params)

    def edit(self, **params: Any) -> Any:
        return self.call("private/edit", params)

    def cancel(self, **params: Any) -> Any:
        return self.call("private/cancel", params)

    def cancel_all(self, **params: Any) -> Any:
        return self.call("private/cancel_all", params or {})

    def enable_cod(self) -> Any:
        try:
            return self.call("private/enable_cancel_on_disconnect", {"scope": "connection"})
        except Exception as exc:  # noqa: BLE001
            logger.warning("enable_cancel_on_disconnect failed: %s", exc)
            return None

    @property
    def is_authed(self) -> bool:
        return self.state.authed

    @property
    def is_ready(self) -> bool:
        return self._ready.is_set()

    def wait_ready(self, timeout: float | None = 30.0) -> bool:
        ok = self._ready.wait(timeout=timeout)
        if self._error is not None:
            raise RuntimeError(f"WS client failed: {self._error}") from self._error
        return ok

    # -- threaded lifecycle ---------------------------------------------------

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._ready.clear()
        self._error = None
        self._thread = threading.Thread(target=self._thread_main, name="deribit-ws", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(lambda: None)
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        self._ready.clear()

    def _thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._run())
        except BaseException as exc:  # noqa: BLE001 — surface to wait_ready
            self._error = exc
            logger.exception("Deribit WS client stopped with error")
        finally:
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            except Exception:  # noqa: BLE001
                pass
            loop.close()
            self._loop = None
            self._ready.clear()

    async def _run(self) -> None:
        try:
            import websockets
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("websockets package required: pip install websockets") from exc

        backoff = 1.0
        while not self._stop.is_set():
            try:
                async with websockets.connect(
                    self.ws_url,
                    ping_interval=self.ping_interval,
                    ping_timeout=self.ping_interval * 2,
                    max_size=8 * 1024 * 1024,
                ) as ws:
                    self._ws = ws
                    await self._on_connected()
                    self._ready.set()
                    backoff = 1.0
                    async for raw in ws:
                        if self._stop.is_set():
                            break
                        try:
                            await self._handle_raw(raw)
                        except Exception:  # noqa: BLE001
                            logger.exception("failed handling WS message")
            except asyncio.CancelledError:
                break
            except Exception as exc:  # noqa: BLE001
                self._ready.clear()
                self.state.set_authed(False)
                self._tokens = None
                self._token_expires_at = None
                if self._stop.is_set():
                    break
                logger.warning("WS disconnected (%s); reconnect in %.1fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30.0)
            finally:
                self._ws = None
                for fut in self._pending.values():
                    if not fut.done():
                        fut.set_exception(ConnectionError("WS disconnected"))
                self._pending.clear()

    async def _on_connected(self) -> None:
        if self.client_id and self.client_secret:
            try:
                await self.authenticate()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "auth failed (%s) — continuing with public channels only",
                    exc,
                )
                self._tokens = None
                self.state.set_authed(False)
            if self.state.authed and self.enable_cancel_on_disconnect:
                try:
                    await self.request(
                        "private/enable_cancel_on_disconnect",
                        {"scope": "connection"},
                    )
                    logger.info("cancel-on-disconnect enabled")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("COD enable failed: %s", exc)
        if self.auto_discover_futures and not self._fixed_instruments:
            self.instruments = await self.fetch_btc_futures()
        elif self._fixed_instruments:
            self.instruments = list(self._fixed_instruments)
        if not self.instruments:
            logger.warning("No BTC futures instruments to subscribe")
        await self.subscribe_market(self.instruments)
        if self.state.authed:
            try:
                await self.subscribe_user()
                await self.refresh_private_snapshots()
            except Exception as exc:  # noqa: BLE001
                logger.warning("user subscribe/snapshot failed: %s", exc)

    async def _handle_raw(self, raw: str | bytes) -> None:
        self.state.mark_message()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        msg = json.loads(raw)
        if not isinstance(msg, dict):
            return
        await self._dispatch(msg)

    async def _dispatch(self, msg: JsonDict) -> None:
        req_id = msg.get("id")
        if req_id is not None and req_id in self._pending:
            fut = self._pending.pop(int(req_id))
            err = parse_rpc_error(msg)
            if err:
                fut.set_exception(RuntimeError(err))
            else:
                fut.set_result(msg.get("result"))
            return

        if is_subscription_notification(msg):
            self._handle_subscription(msg)
            if self.on_notification is not None:
                try:
                    self.on_notification(msg)
                except Exception:  # noqa: BLE001
                    logger.exception("on_notification callback failed")
            return

        err = parse_rpc_error(msg)
        if err:
            logger.error("RPC error notification: %s", err)

    def _handle_subscription(self, msg: Mapping[str, Any]) -> None:
        channel = subscription_channel(msg)
        data = subscription_data(msg)
        if channel.startswith("book."):
            if isinstance(data, Mapping):
                name = str(data.get("instrument_name") or "")
                if name:
                    self._books[name] = dict(data)
                try:
                    bbo = bbo_from_book_data(data)
                except Exception:  # noqa: BLE001
                    logger.exception("book parse failed channel=%s", channel)
                    bbo = None
                if bbo is not None:
                    self.state.upsert_bbo(bbo)
            return
        if channel.startswith("ticker."):
            if isinstance(data, Mapping):
                try:
                    bbo = bbo_from_ticker_data(data)
                except Exception:  # noqa: BLE001
                    logger.exception("ticker parse failed channel=%s", channel)
                    bbo = None
                if bbo is not None:
                    self.state.upsert_bbo(bbo)
            return
        if channel.startswith("user.orders"):
            self._ingest_orders(data)
            return
        if channel.startswith("user.changes"):
            self._ingest_changes(data)
            return
        if channel.startswith("user.trades"):
            # fills stream — positions refreshed via changes / snapshot
            return

    def _ingest_orders(self, data: Any) -> None:
        if isinstance(data, Mapping):
            order = parse_open_order(data)
            if order is not None:
                self.state.upsert_order(order)
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, Mapping):
                    order = parse_open_order(item)
                    if order is not None:
                        self.state.upsert_order(order)

    def _ingest_changes(self, data: Any) -> None:
        if not isinstance(data, Mapping):
            return
        orders = data.get("orders")
        if isinstance(orders, list):
            for item in orders:
                if isinstance(item, Mapping):
                    order = parse_open_order(item)
                    if order is not None:
                        self.state.upsert_order(order)
        positions = data.get("positions")
        if isinstance(positions, list):
            for item in positions:
                if isinstance(item, Mapping):
                    pos = parse_position(item)
                    if pos is not None:
                        self.state.upsert_position(pos)

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    async def request(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout: float = 15.0,
    ) -> Any:
        if self._ws is None or self._loop is None:
            raise ConnectionError("WebSocket not connected")
        req_id = self._next_id()
        payload = build_rpc(method, params, req_id)
        # private methods need access_token in params on WS
        if method.startswith("private/") and self._tokens is not None:
            await self.ensure_fresh_token()
            p = dict(payload.get("params") or {})
            p.setdefault(
                "access_token",
                self._tokens.access_token if self._tokens else "",
            )
            payload["params"] = p
        fut: asyncio.Future[Any] = self._loop.create_future()
        self._pending[req_id] = fut
        await self._ws.send(json.dumps(payload))
        # During bootstrap there is no concurrent reader task yet — drain until
        # our response arrives (also handles interleaved subscription notices).
        deadline = time.monotonic() + timeout
        while not fut.done():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._pending.pop(req_id, None)
                raise TimeoutError(f"RPC timeout method={method}")
            try:
                raw = await asyncio.wait_for(self._ws.recv(), timeout=remaining)
            except TimeoutError as exc:
                self._pending.pop(req_id, None)
                raise TimeoutError(f"RPC timeout method={method}") from exc
            await self._handle_raw(raw)
        return await fut

    async def authenticate(self) -> AuthTokens:
        if not self.client_id or not self.client_secret:
            raise ValueError(
                "Deribit credentials required "
                "(DERIBIT_API_KEY/SECRET or CLIENT_ID/SECRET or KEY/SECRET)"
            )
        if self.auth_grant == "client_signature":
            params = build_signature_auth_params(
                self.client_id, self.client_secret
            )
        else:
            params = build_auth_params(self.client_id, self.client_secret)
        result = await self.request("public/auth", params)
        return self._apply_auth_result(result)

    async def refresh_auth(self) -> AuthTokens:
        """Renew access token via ``grant_type=refresh_token``."""
        if self._tokens is None or not self._tokens.refresh_token:
            raise RuntimeError("no refresh_token; call authenticate() first")
        result = await self.request(
            "public/auth",
            build_refresh_params(self._tokens.refresh_token),
        )
        return self._apply_auth_result(result)

    def _apply_auth_result(self, result: Any) -> AuthTokens:
        tokens = parse_auth_result(result)
        self._tokens = tokens
        self._token_expires_at = time.time() + max(tokens.expires_in, 0)
        self.state.set_authed(True)
        logger.info(
            "Authenticated Deribit WS (grant=%s scope=%s expires_in=%s)",
            self.auth_grant,
            tokens.scope,
            tokens.expires_in,
        )
        return tokens

    async def ensure_fresh_token(self, *, skew_s: float = 60.0) -> AuthTokens | None:
        """Refresh when access token is within ``skew_s`` of expiry."""
        if self._tokens is None or self._token_expires_at is None:
            return None
        if time.time() + skew_s < self._token_expires_at:
            return self._tokens
        return await self.refresh_auth()

    async def fetch_btc_futures(self) -> list[str]:
        result = await self.request(
            "public/get_instruments",
            {"currency": self.currency, "kind": "future", "expired": False},
        )
        if not isinstance(result, list):
            raise RuntimeError("get_instruments did not return a list")
        self._instrument_meta = {
            str(i["instrument_name"]): dict(i)
            for i in result
            if isinstance(i, Mapping) and i.get("instrument_name")
        }
        names = filter_btc_futures(result)
        logger.info("Discovered %d BTC futures: %s", len(names), names)
        return names

    async def subscribe_market(self, instruments: Sequence[str] | None = None) -> list[str]:
        names = list(instruments if instruments is not None else self.instruments)
        channels = market_channels_for_instruments(
            names,
            book_interval=self.book_interval,
            ticker_interval=self.ticker_interval,
        )
        if not channels:
            return []
        result = await self.request("public/subscribe", {"channels": channels})
        subscribed = parse_subscribe_result(result)
        self.state.add_subscribed(subscribed)
        logger.info("Subscribed market channels (%d)", len(subscribed))
        return subscribed

    async def subscribe_user(self) -> list[str]:
        if not self.state.authed:
            raise RuntimeError("authenticate before user subscribe")
        channels = user_channels()
        result = await self.request("private/subscribe", {"channels": channels})
        subscribed = parse_subscribe_result(result)
        self.state.add_subscribed(subscribed)
        logger.info("Subscribed user channels: %s", subscribed)
        return subscribed

    async def refresh_private_snapshots(self) -> None:
        """Pull open orders + positions into caches (after auth)."""
        if not self.state.authed:
            return
        try:
            orders_raw = await self.request(
                "private/get_open_orders_by_currency",
                {"currency": self.currency, "kind": "future"},
            )
            if isinstance(orders_raw, list):
                orders = [o for o in (parse_open_order(x) for x in orders_raw if isinstance(x, Mapping)) if o]
                self.state.replace_orders(orders)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to snapshot open orders")
        try:
            pos_raw = await self.request(
                "private/get_positions",
                {"currency": self.currency, "kind": "future"},
            )
            if isinstance(pos_raw, list):
                positions = [p for p in (parse_position(x) for x in pos_raw if isinstance(x, Mapping)) if p]
                self.state.replace_positions(positions)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to snapshot positions")


def apply_notification_to_state(state: MarketState, msg: Mapping[str, Any]) -> None:
    """Test helper: feed a subscription notification into caches without a socket."""
    client = DeribitWsClient(auto_discover_futures=False, instruments=[])
    client.state = state
    client._handle_subscription(msg)
