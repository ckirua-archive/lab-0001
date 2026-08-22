"""Strategy-side gateway client (Unix JSON-RPC)."""

from __future__ import annotations

import errno
import logging
import os
import threading
import time
from typing import Any

from deribit_mm.gateway.rpc import (
    LineReader,
    RpcError,
    connect,
    encode_request,
    parse_message,
)

log = logging.getLogger("deribit_mm.gateway.client")

_TRANSIENT_CONNECT_ERRNOS = frozenset(
    {errno.ENOENT, errno.ECONNREFUSED, errno.ECONNRESET}
)
_MAX_TRANSPORT_ATTEMPTS = 3
_TRANSIENT_BACKOFF_S = 0.35


# Primary path is C++ deribit-gateway-cpp (same sock name).
_DEFAULT_CPP_GATEWAY_URL = "unix:///tmp/deribit-gateway.sock"

# Mutating RPCs — client must dry-run when process LIVE_ORDERS=0 even if a
# shared gateway has LIVE=1 (paper + live dual-unit soak).
_ORDER_MUTATE_METHODS = frozenset({"buy", "sell", "edit", "cancel", "cancel_all"})


def live_orders_enabled() -> bool:
    """Hard default off — paper units must never mutate via a live gateway."""
    return os.environ.get("DERIBIT_MM_LIVE_ORDERS", "0").strip() in (
        "1",
        "true",
        "True",
    )


def default_gateway_url() -> str:
    return os.environ.get("DERIBIT_GATEWAY_URL", _DEFAULT_CPP_GATEWAY_URL)


def default_strategy_id() -> str:
    return (
        os.environ.get("DERIBIT_MM_STRATEGY_ID")
        or os.environ.get("DERIBIT_OE_STRATEGY_ID")
        or "deribit-mm"
    ).strip() or "deribit-mm"


def via_oe_router() -> bool:
    """True when this process should send OE through deribit-oe-router.

    Set ``DERIBIT_MM_VIA_OE_ROUTER=1`` (paper units) or point
    ``DERIBIT_GATEWAY_URL`` at the oe-router sock.
    """
    flag = os.environ.get("DERIBIT_MM_VIA_OE_ROUTER", "0").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return True
    url = default_gateway_url()
    return "oe-router" in url or "deribit-oe-router" in url


def _maybe_inject_amount_btc(params: dict[str, Any]) -> None:
    """Prefer explicit BTC size for oe-router max-net (Deribit amount is USD)."""
    if params.get("amount_btc") is not None:
        return
    if "amount" not in params and "size" not in params:
        return
    try:
        px = float(params.get("price") or 0.0)
        usd = abs(float(params.get("amount", params.get("size", 0.0)) or 0.0))
    except (TypeError, ValueError):
        return
    if px > 0 and usd > 0:
        params["amount_btc"] = usd / px


def _publish_oe_intent(method: str, params: dict[str, Any], strategy_id: str) -> None:
    """Best-effort SHM wake/intent for oe-router (non-authoritative)."""
    try:
        from deribit_mm.oe_router import intent_ring as ir

        if not ir.shm_enabled():
            return
        ir.publish_intent(
            {
                "method": method,
                "strategy_id": strategy_id,
                "instrument_name": params.get("instrument_name")
                or params.get("instrument"),
                "amount": params.get("amount"),
                "amount_btc": params.get("amount_btc"),
                "price": params.get("price"),
                "dry_run": bool(params.get("dry_run")),
            }
        )
    except Exception:
        log.debug("oe intent SHM publish skipped", exc_info=True)


class GatewayClient:
    """Synchronous JSON-RPC client used by the MM runner.

    Defaults to the C++ gateway Unix socket. Optional SHM notify attach is
    best-effort — see ``deribit_mm.gateway.shm_notify``.
    """

    def __init__(
        self,
        url: str | None = None,
        *,
        timeout: float = 60.0,
        attach_shm_notify: bool | None = None,
        bypass_client_dry_run: bool = False,
        strategy_id: str | None = None,
    ) -> None:
        self.url = url or default_gateway_url()
        self.timeout = timeout
        # Router upstream client must reach gateway-cpp even when the router
        # process itself has LIVE_ORDERS=0 (router owns dry-run gate).
        self.bypass_client_dry_run = bool(bypass_client_dry_run)
        self.strategy_id = (strategy_id or default_strategy_id()).strip() or "deribit-mm"
        self._sock = None
        self._reader: LineReader | None = None
        self._lock = threading.Lock()
        self._next_id = 1
        self._shm_notify = False
        self._connect()
        if attach_shm_notify is None:
            attach_shm_notify = True
        if attach_shm_notify:
            self._try_attach_shm_notify()

    def _try_attach_shm_notify(self) -> bool:
        try:
            from deribit_mm.gateway import shm_notify

            self._shm_notify = bool(shm_notify.open_notify_client())
            if self._shm_notify:
                log.info("gateway SHM notify attached url=%s", self.url)
            return self._shm_notify
        except Exception:
            log.debug("SHM notify attach skipped", exc_info=True)
            self._shm_notify = False
            return False

    def shm_notify_available(self) -> bool:
        if self._shm_notify:
            return True
        try:
            from deribit_mm.gateway import shm_notify

            return bool(shm_notify.notify_ring_available())
        except Exception:
            return False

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
        if self._shm_notify:
            try:
                from deribit_mm.gateway import shm_notify

                shm_notify.close_notify_client()
            except Exception:
                pass
            self._shm_notify = False

    def call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        p = dict(params or {})
        # Paper process on a shared LIVE gateway: never forward order mutates
        # unless OE is routed through deribit-oe-router (which applies fuses +
        # dry-run awareness and must see the intent).
        if (
            method in _ORDER_MUTATE_METHODS
            and not live_orders_enabled()
            and not self.bypass_client_dry_run
        ):
            if via_oe_router():
                p.setdefault("dry_run", True)
                p.setdefault("live_orders", False)
                p.setdefault("strategy_id", self.strategy_id)
                params = p
            else:
                log.debug("client dry_run %s params=%s", method, p)
                return {
                    "dry_run": True,
                    "method": method,
                    "params": p,
                    "live_orders": False,
                }
        elif method in _ORDER_MUTATE_METHODS and via_oe_router():
            p.setdefault("strategy_id", self.strategy_id)
            p.setdefault("live_orders", live_orders_enabled())
            params = p
        if method in _ORDER_MUTATE_METHODS and via_oe_router():
            p = dict(params or {})
            _maybe_inject_amount_btc(p)
            params = p
            _publish_oe_intent(method, p, self.strategy_id)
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
            assert last_err is not None
            raise last_err

    def health(self) -> dict[str, Any]:
        return self.call("health")

    def instruments(self, currency: str = "BTC", kind: str = "future") -> Any:
        return self.call("instruments", {"currency": currency, "kind": kind})

    def bbo(self, instrument_name: str) -> Any:
        return self.call("bbo", {"instrument_name": instrument_name})

    def book(self, instrument_name: str) -> Any:
        return self.call("book", {"instrument_name": instrument_name})

    def positions(self, *, refresh: bool = False) -> Any:
        params: dict[str, Any] = {}
        if refresh:
            params["refresh"] = True
        return self.call("positions", params)

    def account_summary(self, currency: str = "BTC") -> Any:
        return self.call("account_summary", {"currency": currency})

    def open_orders(
        self, instrument_name: str | None = None, *, refresh: bool = False
    ) -> Any:
        params: dict[str, Any] = {}
        if instrument_name is not None:
            params["instrument_name"] = instrument_name
        if refresh:
            params["refresh"] = True
        return self.call("open_orders", params)

    def buy(self, **params: Any) -> Any:
        return self.call("buy", params)

    def sell(self, **params: Any) -> Any:
        return self.call("sell", params)

    def edit(self, **params: Any) -> Any:
        return self.call("edit", params)

    def cancel(self, **params: Any) -> Any:
        return self.call("cancel", params)

    def cancel_all(self, **params: Any) -> Any:
        return self.call("cancel_all", params)
