"""Strategy-side Unix JSON-RPC client for ``kraken-gateway-cpp`` (futures.*)."""

from __future__ import annotations

import errno
import logging
import os
import threading
import time
from typing import Any

from kraken_mm.gateway.rpc import (
    LineReader,
    RpcError,
    connect,
    default_gateway_url,
    encode_request,
    parse_message,
)

log = logging.getLogger("kraken_mm.gateway.client")

_TRANSIENT_CONNECT_ERRNOS = frozenset(
    {errno.ENOENT, errno.ECONNREFUSED, errno.ECONNRESET}
)
_MAX_TRANSPORT_ATTEMPTS = 3
_TRANSIENT_BACKOFF_S = 0.35


def live_orders_enabled() -> bool:
    """Hard default off — never enable via missing env."""
    return os.environ.get("KRAKEN_MM_LIVE_ORDERS", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


class GatewayClient:
    """Synchronous JSON-RPC client used by the MM live runner.

    Speaks the stink/kraken futures RPC surface:
    ``health``, ``futures.tickers``, ``futures.instrument_meta``,
    ``futures.open_positions``, ``futures.open_orders``, ``futures.fills_since``,
    ``futures.send_order``, ``futures.edit_order``, ``futures.cancel_order``,
    ``futures.cancel_all_orders``,
    ``futures.arm_deadman`` / ``futures.cancel_all_orders_after``.
    """

    def __init__(self, url: str | None = None, *, timeout: float = 60.0) -> None:
        self.url = url or default_gateway_url()
        self.timeout = timeout
        self._sock = None
        self._reader: LineReader | None = None
        self._lock = threading.Lock()
        self._next_id = 1
        self._connect()

    def _connect(self) -> None:
        self._sock = connect(self.url, timeout=min(10.0, self.timeout))
        self._reader = LineReader(self._sock)
        log.info("connected to gateway %s", self.url)

    def close(self) -> None:
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
            self._sock = None
            self._reader = None

    def call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        with self._lock:
            last_err: BaseException | None = None
            for attempt in range(_MAX_TRANSPORT_ATTEMPTS):
                try:
                    if self._sock is None or self._reader is None:
                        self._connect()
                    assert self._sock is not None and self._reader is not None
                    req_id = self._next_id
                    self._next_id += 1
                    self._sock.sendall(encode_request(method, params, req_id))
                    line = self._reader.readline(timeout=self.timeout)
                    if not line:
                        raise RpcError(-32001, "gateway closed connection")
                    obj = parse_message(line.strip())
                    if obj.get("id") != req_id:
                        raise RpcError(
                            -32002,
                            f"response id mismatch want={req_id} got={obj.get('id')}",
                        )
                    if "error" in obj and obj["error"]:
                        err = obj["error"]
                        raise RpcError(
                            int(err.get("code") or -32000),
                            str(err.get("message") or err),
                            err.get("data"),
                        )
                    return obj.get("result")
                except RpcError:
                    raise
                except (OSError, TimeoutError) as e:
                    last_err = e
                    log.warning(
                        "gateway call transport error method=%s attempt=%d/%d: %s",
                        method,
                        attempt + 1,
                        _MAX_TRANSPORT_ATTEMPTS,
                        e,
                    )
                    try:
                        if self._sock is not None:
                            self._sock.close()
                    except OSError:
                        pass
                    self._sock = None
                    self._reader = None
                    if (
                        attempt + 1 < _MAX_TRANSPORT_ATTEMPTS
                        and isinstance(e, OSError)
                        and e.errno in _TRANSIENT_CONNECT_ERRNOS
                    ):
                        time.sleep(_TRANSIENT_BACKOFF_S * (attempt + 1))
            raise RpcError(-32001, f"gateway unreachable: {last_err}")

    def health(self) -> dict[str, Any]:
        return dict(self.call("health") or {})

    def wait_healthy(
        self,
        *,
        timeout_s: float | None = None,
        poll_s: float | None = None,
        require_deadman: bool | None = None,
        require_fut_ws: bool | None = None,
    ) -> dict[str, Any]:
        """Poll ``health`` until ready (or raise).

        Env knobs (``KRAKEN_GATEWAY_HEALTH_*``, with ``STINK_GATEWAY_HEALTH_*`` aliases):
        timeout / poll / require_deadman / require fut private WS.
        """
        timeout_s = float(
            timeout_s
            if timeout_s is not None
            else os.environ.get("KRAKEN_GATEWAY_HEALTH_TIMEOUT_S")
            or os.environ.get("STINK_GATEWAY_HEALTH_TIMEOUT_S")
            or 90
        )
        poll_s = float(
            poll_s
            if poll_s is not None
            else os.environ.get("KRAKEN_GATEWAY_HEALTH_POLL_S")
            or os.environ.get("STINK_GATEWAY_HEALTH_POLL_S")
            or 2
        )
        if require_deadman is None:
            require_deadman = _env_truthy(
                "KRAKEN_GATEWAY_HEALTH_REQUIRE_DEADMAN",
                os.environ.get("STINK_GATEWAY_HEALTH_REQUIRE_DEADMAN", "0"),
            )
        if require_fut_ws is None:
            require_fut_ws = _env_truthy(
                "KRAKEN_GATEWAY_HEALTH_REQUIRE_FUT_WS",
                os.environ.get("STINK_GATEWAY_HEALTH_REQUIRE_FUT_WS", "0"),
            )

        deadline = time.time() + max(1.0, timeout_s)
        last_problems: list[str] = ["not checked"]
        attempt = 0
        while time.time() < deadline:
            attempt += 1
            try:
                h = self.health()
                ok, problems = _health_ok(
                    h,
                    require_deadman=bool(require_deadman),
                    require_fut_ws=bool(require_fut_ws),
                )
                if ok:
                    log.info(
                        "gateway healthy after %d poll(s) uptime_s=%s impl=%s",
                        attempt,
                        h.get("uptime_s"),
                        h.get("impl"),
                    )
                    return h
                last_problems = problems
                log.info("waiting for gateway: %s", "; ".join(problems))
            except Exception as e:
                last_problems = [str(e)]
                log.info("waiting for gateway: %s", e)
            time.sleep(max(0.1, poll_s))
        raise TimeoutError(
            f"gateway not healthy within {timeout_s}s: {'; '.join(last_problems)}"
        )

    # --- futures public / meta ---

    def tickers(self, symbols: list[str] | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if symbols is not None:
            params["symbols"] = list(symbols)
        raw = self.call("futures.tickers", params) or {}
        if isinstance(raw, dict):
            # Already symbol-keyed, or a single envelope.
            if raw and all(isinstance(v, dict) for v in raw.values()):
                return dict(raw)
            sym = str(raw.get("symbol") or raw.get("pair") or "")
            return {sym: raw} if sym else dict(raw)
        if isinstance(raw, list):
            out: dict[str, Any] = {}
            for row in raw:
                if not isinstance(row, dict):
                    continue
                sym = str(row.get("symbol") or row.get("pair") or "")
                if not sym:
                    continue
                if symbols is not None and sym not in symbols:
                    continue
                out[sym] = row
            return out
        return {}

    def instrument_meta(self, symbols: list[str]) -> dict[str, Any]:
        return dict(
            self.call("futures.instrument_meta", {"symbols": list(symbols)}) or {}
        )

    # --- futures private ---

    def open_positions(self) -> list[dict[str, Any]]:
        return list(self.call("futures.open_positions") or [])

    def flex_margin(self) -> dict[str, Any]:
        """Futures flex account margin / portfolio value (USD)."""
        return dict(self.call("futures.flex_margin") or {})


    def open_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
        params: dict[str, Any] = {}
        if symbol:
            params["symbol"] = symbol
        raw = self.call("futures.open_orders", params) or []
        if isinstance(raw, dict):
            raw = raw.get("orders") or raw.get("openOrders") or []
        out = list(raw)
        if symbol:
            sym = str(symbol)
            out = [
                o
                for o in out
                if isinstance(o, dict)
                and str(o.get("symbol") or o.get("instrument") or "") == sym
            ]
        return out

    def fills_since(self, cursor: int | None = None) -> dict[str, Any]:
        return dict(
            self.call("futures.fills_since", {"cursor": cursor})
            or {"cursor": int(cursor or 0), "fills": []}
        )

    def send_order(self, **params: Any) -> dict[str, Any]:
        return dict(self.call("futures.send_order", params) or {})

    def edit_order(
        self,
        *,
        order_id: str | None = None,
        cli_ord_id: str | None = None,
        size: float | None = None,
        limit_price: float | None = None,
        qty_mode: str = "RELATIVE",
        **extra: Any,
    ) -> dict[str, Any]:
        """Amend a resting futures order (venue ``POST /editorder``).

        Identify by ``orderId`` or ``cliOrdId``. ``qtyMode`` defaults to
        RELATIVE (remaining/open size). Edit has no postOnly flag — the
        original order's post-only is inherited; a crossing edit returns
        ``postWouldExecute`` and cancels the order.
        """
        p: dict[str, Any] = dict(extra)
        if order_id:
            p["orderId"] = order_id
            p["order_id"] = order_id
        if cli_ord_id:
            p["cliOrdId"] = cli_ord_id
            p["cli_ord_id"] = cli_ord_id
        if size is not None:
            p["size"] = size
        if limit_price is not None:
            p["limitPrice"] = limit_price
        p["qtyMode"] = qty_mode or "RELATIVE"
        return dict(self.call("futures.edit_order", p) or {})

    def cancel_order(
        self, *, order_id: str | None = None, cli_ord_id: str | None = None
    ) -> dict[str, Any]:
        p: dict[str, Any] = {}
        if order_id:
            p["order_id"] = order_id
        if cli_ord_id:
            p["cli_ord_id"] = cli_ord_id
            p["cliOrdId"] = cli_ord_id
        return dict(self.call("futures.cancel_order", p) or {})

    def cancel_all_orders(self, symbol: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if symbol:
            params["symbol"] = symbol
        return dict(self.call("futures.cancel_all_orders", params) or {})

    def arm_deadman(self, timeout_s: int) -> dict[str, Any]:
        return dict(
            self.call("futures.arm_deadman", {"timeout_s": int(timeout_s)}) or {}
        )

    def disarm_deadman(self) -> dict[str, Any]:
        return dict(self.call("futures.disarm_deadman") or {})

    def cancel_all_orders_after(self, timeout_s: int) -> dict[str, Any]:
        """One-shot deadman poke (gateway may prefer ``arm_deadman`` for renew loop)."""
        if timeout_s and timeout_s > 0:
            return self.arm_deadman(timeout_s)
        return self.disarm_deadman()


def _env_truthy(primary: str, fallback: str | None = None) -> bool:
    raw = os.environ.get(primary, "").strip()
    if not raw and fallback is not None:
        raw = str(fallback).strip()
    return raw.lower() in ("1", "true", "yes", "on")


def _health_ok(
    h: dict[str, Any],
    *,
    require_deadman: bool,
    require_fut_ws: bool,
) -> tuple[bool, list[str]]:
    problems: list[str] = []
    if not (h.get("ok") or h.get("connected") or h.get("ready")):
        problems.append("health.ok is false")
    if require_deadman:
        dm = h.get("deadman") or {}
        if not isinstance(dm, dict) or not dm.get("armed"):
            problems.append("deadman not armed")
    if require_fut_ws and h.get("futures_private_ws_enabled", True):
        priv = h.get("private_ws")
        if not isinstance(priv, dict) or not priv.get("healthy"):
            problems.append("futures private WS not healthy")
    return (not problems), problems


__all__ = [
    "GatewayClient",
    "live_orders_enabled",
]
