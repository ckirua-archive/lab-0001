"""Gateway RPC method handlers wrapping DeribitWsClient."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

from deribit_mm.gateway.rpc import RpcError

log = logging.getLogger("deribit_mm.gateway.handlers")


def live_orders_enabled() -> bool:
    return os.environ.get("DERIBIT_MM_LIVE_ORDERS", "0").strip() in (
        "1",
        "true",
        "True",
    )


class GatewayHandlers:
    """Dispatch table for Unix JSON-RPC methods."""

    def __init__(self, ws_client: Any | None = None) -> None:
        self.ws_client = ws_client
        self._started_mono = time.monotonic()

    def start_background(self) -> None:
        if self.ws_client is not None and hasattr(self.ws_client, "start"):
            self.ws_client.start()
            # Do not block the accept loop — wait_gateway_healthy polls until connected.

    def shutdown(self) -> None:
        if self.ws_client is not None and hasattr(self.ws_client, "stop"):
            try:
                if live_orders_enabled():
                    try:
                        self.ws_client.cancel_all()
                    except Exception:
                        log.warning("cancel_all on shutdown failed", exc_info=True)
                self.ws_client.stop()
            except Exception:
                log.exception("ws_client stop failed")

    def dispatch(self, method: str, params: dict[str, Any] | None = None) -> Any:
        params = params or {}
        handler = getattr(self, f"handle_{method}", None)
        if handler is None:
            raise RpcError(-32601, f"Method not found: {method}")
        return handler(params)

    def handle_health(self, params: dict[str, Any]) -> dict[str, Any]:
        ws = self.ws_client
        connected = bool(ws and getattr(ws, "connected", False))
        ready = bool(ws and getattr(ws, "is_ready", False))
        # Prefer ready event — connected alone may lag
        if ws is not None and hasattr(ws, "is_ready"):
            connected = connected or bool(ws.is_ready)
        authed = bool(
            ws
            and (
                getattr(ws, "access_token", None)
                or getattr(getattr(ws, "state", None), "authed", False)
            )
        )
        n_inst = 0
        if ws is not None:
            if hasattr(ws, "list_instruments"):
                try:
                    n_inst = len(ws.list_instruments())
                except Exception:
                    n_inst = len(getattr(ws, "instruments", []) or [])
            elif getattr(ws, "instruments", None):
                n_inst = len(ws.instruments)
        return {
            "ok": connected or ready,
            "connected": connected or ready,
            "authed": authed,
            "live_orders": live_orders_enabled(),
            "instruments": n_inst,
            "uptime_s": round(time.monotonic() - self._started_mono, 3),
            "url": getattr(ws, "url", None) or getattr(ws, "ws_url", None) if ws else None,
            "last_error": getattr(ws, "last_error", None) if ws else None,
        }

    def handle_instruments(self, params: dict[str, Any]) -> Any:
        self._require_ws()
        _ = params
        insts = self.ws_client.list_instruments()
        if not insts:
            try:
                insts = self.ws_client.refresh_instruments()
            except Exception:
                insts = [
                    {"instrument_name": n, "kind": "future"}
                    for n in getattr(self.ws_client, "instruments", [])
                ]
        return insts

    def handle_bbo(self, params: dict[str, Any]) -> Any:
        self._require_ws()
        name = params.get("instrument_name")
        if not name:
            raise RpcError(-32602, "instrument_name required")
        bbo = self.ws_client.get_bbo(name)
        if bbo is None:
            return {"instrument_name": name, "bid": None, "ask": None}
        return {
            "instrument_name": bbo.instrument_name,
            "bid": bbo.bid,
            "ask": bbo.ask,
            "bid_amount": bbo.bid_amount,
            "ask_amount": bbo.ask_amount,
            "timestamp": getattr(bbo, "ts_ms", None),
        }

    def handle_book(self, params: dict[str, Any]) -> Any:
        self._require_ws()
        name = params.get("instrument_name")
        if not name:
            raise RpcError(-32602, "instrument_name required")
        book = None
        if hasattr(self.ws_client, "get_book"):
            book = self.ws_client.get_book(name)
        if book:
            return book
        bbo = self.ws_client.get_bbo(name)
        if bbo is None:
            return {"instrument_name": name, "bids": [], "asks": []}
        bids = [[bbo.bid, bbo.bid_amount]] if bbo.bid is not None else []
        asks = [[bbo.ask, bbo.ask_amount]] if bbo.ask is not None else []
        return {"instrument_name": name, "bids": bids, "asks": asks}

    def handle_positions(self, params: dict[str, Any]) -> Any:
        self._require_ws()
        # Default: WS cache. Opt-in refresh=True hits private/get_positions.
        refresh = bool((params or {}).get("refresh"))
        authed = bool(
            getattr(self.ws_client, "access_token", None)
            or getattr(getattr(self.ws_client, "state", None), "authed", False)
        )
        if refresh and authed:
            try:
                return self.ws_client.fetch_positions()
            except Exception:
                return self.ws_client.list_positions()
        return self.ws_client.list_positions()

    def handle_open_orders(self, params: dict[str, Any]) -> Any:
        self._require_ws()
        name = (params or {}).get("instrument_name")
        refresh = bool((params or {}).get("refresh"))
        authed = bool(
            getattr(self.ws_client, "access_token", None)
            or getattr(getattr(self.ws_client, "state", None), "authed", False)
        )
        if refresh and authed:
            try:
                return self.ws_client.fetch_open_orders(name)
            except Exception:
                return self.ws_client.list_open_orders(name)
        return self.ws_client.list_open_orders(name)

    def handle_buy(self, params: dict[str, Any]) -> Any:
        return self._order_mut("buy", params)

    def handle_sell(self, params: dict[str, Any]) -> Any:
        return self._order_mut("sell", params)

    def handle_edit(self, params: dict[str, Any]) -> Any:
        return self._order_mut("edit", params)

    def handle_cancel(self, params: dict[str, Any]) -> Any:
        return self._order_mut("cancel", params)

    def handle_cancel_all(self, params: dict[str, Any]) -> Any:
        return self._order_mut("cancel_all", params)

    def _order_mut(self, method: str, params: dict[str, Any]) -> Any:
        if not live_orders_enabled():
            log.info("dry-run %s params=%s", method, params)
            return {
                "dry_run": True,
                "method": method,
                "params": params,
                "live_orders": False,
            }
        self._require_ws()
        fn = getattr(self.ws_client, method)
        return fn(**params)

    def _require_ws(self) -> None:
        if self.ws_client is None:
            raise RpcError(-32000, "ws_client not attached")
