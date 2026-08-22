"""Strategy-side GatewayClient + duck-typed spot/futures facades."""

from __future__ import annotations

import errno
import logging
import os
import threading
import time
from typing import Any

from stink_quoter.gateway.rpc import (
    LineReader,
    RpcError,
    connect,
    default_gateway_url,
    encode_request,
    parse_message,
)
from stink_quoter.live.kraken_rest import PairMeta, RateLimitState
from stink_quoter.live.market import OhlcBar, TickerSnap, TradeTick

log = logging.getLogger("stink_quoter.gateway.client")

# Unix socket missing / refused while gateway rebinds during restart.
_TRANSIENT_CONNECT_ERRNOS = frozenset(
    {
        errno.ENOENT,
        errno.ECONNREFUSED,
        errno.ECONNRESET,
    }
)
_MAX_TRANSPORT_ATTEMPTS = 3
_TRANSIENT_BACKOFF_S = 0.35


def _try_shm_open() -> bool:
    try:
        from stink_quoter.gateway import shm_binder

        return shm_binder.open_client()
    except Exception:
        log.debug("shm binder open failed", exc_info=True)
        return False


class GatewayClient:
    """Synchronous JSON-RPC client (one connection, request lock).

    Hot local reads (ping / OO / balance / fills_since) prefer shm+SBE when the
    binder attaches — see ``shm_binder.shm_policy``:

    * unset → auto-attach if ``libstink_gateway_shm.so`` + rings available
    * ``STINK_GATEWAY_SHM=1`` → prefer shm
    * ``STINK_GATEWAY_SHM=0`` → JSON-RPC only

    JSON-RPC remains the cold path (orders, health, OHLC, instrument meta, …)
    and the fallback when a shm call fails.
    """

    def __init__(self, url: str | None = None, *, timeout: float = 60.0) -> None:
        self.url = url or default_gateway_url()
        self.timeout = timeout
        self._sock = None
        self._reader: LineReader | None = None
        self._lock = threading.Lock()
        self._next_id = 1
        self._shm = _try_shm_open()
        self._connect()

    def _connect(self) -> None:
        self._sock = connect(self.url, timeout=min(10.0, self.timeout))
        self._reader = LineReader(self._sock)
        log.info(
            "connected to gateway %s shm=%s",
            self.url,
            "on" if self._shm else "off",
        )

    def close(self) -> None:
        with self._lock:
            if self._shm:
                try:
                    from stink_quoter.gateway import shm_binder

                    shm_binder.close_client()
                except Exception:
                    pass
                self._shm = False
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
                    # Brief wait for unix socket recreation during gateway restart.
                    if (
                        attempt + 1 < _MAX_TRANSPORT_ATTEMPTS
                        and isinstance(e, OSError)
                        and e.errno in _TRANSIENT_CONNECT_ERRNOS
                    ):
                        time.sleep(_TRANSIENT_BACKOFF_S * (attempt + 1))
            raise RpcError(-32001, f"gateway unreachable: {last_err}")

    def ping(self) -> dict[str, Any]:
        if self._shm:
            try:
                from stink_quoter.gateway import shm_binder

                got = shm_binder.ping(int(time.time_ns()))
                if got is not None:
                    return {"ok": bool(got.get("ok")), "ts": time.time()}
            except Exception:
                log.debug("shm ping fallback to json", exc_info=True)
        return self.call("ping")

    def health(self) -> dict[str, Any]:
        return self.call("health")

    def shm_enabled(self) -> bool:
        return bool(self._shm)

class _RemoteRateLimit:
    """Duck-types RateLimitState using gateway venue snapshot."""

    def __init__(self, client: GatewayClient, method: str) -> None:
        self._client = client
        self._method = method
        self._cache: dict[str, Any] = {}
        self._cache_ts = 0.0
        self.hits = 0
        self.last_error = ""
        self.limited_until = 0.0

    def _refresh(self) -> None:
        now = time.time()
        if now - self._cache_ts < 1.0 and self._cache:
            return
        try:
            self._cache = self._client.call(self._method) or {}
            self._cache_ts = now
            self.hits = int(self._cache.get("hits") or 0)
            self.last_error = str(self._cache.get("last_error") or "")
            rem = float(self._cache.get("cooldown_remaining") or 0.0)
            client_cd = float(self._cache.get("client_cooldown") or 0.0)
            rem = max(rem, client_cd)
            self.limited_until = now + rem if rem > 0 else 0.0
        except Exception:
            log.debug("rate_limit refresh failed", exc_info=True)

    def clear_if_expired(self) -> None:
        self._refresh()

    def should_slow_poll(self) -> bool:
        self._refresh()
        return self.cooldown_remaining() > 0.0

    def cooldown_remaining(self) -> float:
        self._refresh()
        return max(0.0, self.limited_until - time.time())

    def poll_delay(self, base_poll_s: float) -> float:
        rem = self.cooldown_remaining()
        if rem <= 0:
            return max(1.0, base_poll_s)
        return max(base_poll_s, min(60.0, rem + 1.0))

    def note(self, message: str, *, cooldown_s: float) -> None:
        # Local hint only — gateway owns real limiter.
        self.last_error = message
        self.limited_until = max(self.limited_until, time.time() + cooldown_s)
        self.hits += 1


class GatewaySpotPrivate:
    """Drop-in for KrakenRestClient methods used by LiveBroker / runner.

    When the C++ gateway spot private WS is healthy, ``balance`` / ``open_orders``
    / ``fills_since`` are served from the gateway cache (WS-first). Kill-switch:
    ``STINK_SPOT_PRIVATE_WS=0`` on the gateway process.

    Spot order entry stays REST unless ``STINK_SPOT_WS_TRADING=1`` (default off).
    When enabled and ``ws_trading_ready``, add/cancel/cancel_after prefer WS with
    REST fallback. Check ``private_ws_status()`` for ``ws_trading_enabled`` /
    ``ws_trading_ready``.
    """

    def __init__(self, client: GatewayClient) -> None:
        self._gw = client
        self.rate_limit: RateLimitState | _RemoteRateLimit = _RemoteRateLimit(
            client, "spot.rate_limit"
        )
        self._ws_status_cache: dict[str, Any] = {}
        self._ws_status_ts = 0.0

    def private_ws_status(self) -> dict[str, Any]:
        """C++ gateway: ``spot.private_ws.status`` (Python gateway may return not_started)."""
        now = time.time()
        if now - self._ws_status_ts < 1.0 and self._ws_status_cache:
            return dict(self._ws_status_cache)
        try:
            self._ws_status_cache = dict(
                self._gw.call("spot.private_ws.status") or {}
            )
            self._ws_status_ts = now
        except RpcError as e:
            # Older Python gateway: method missing — treat as unavailable.
            if e.code == -32601:
                self._ws_status_cache = {
                    "enabled": False,
                    "connected": False,
                    "healthy": False,
                    "reason": "method_unavailable",
                }
                self._ws_status_ts = now
            else:
                raise
        return dict(self._ws_status_cache)

    def private_ws_healthy(self) -> bool:
        st = self.private_ws_status()
        return bool(st.get("healthy"))

    def balance(self) -> dict[str, float]:
        if self._gw.shm_enabled():
            try:
                from stink_quoter.gateway import shm_binder

                got = shm_binder.spot_balance()
                if got is not None:
                    return got
            except Exception:
                log.debug("shm spot.balance fallback", exc_info=True)
        raw = self._gw.call("spot.balance") or {}
        return {str(k): float(v) for k, v in raw.items()}

    def open_orders(self) -> dict[str, dict[str, Any]]:
        if self._gw.shm_enabled():
            try:
                from stink_quoter.gateway import shm_binder

                got = shm_binder.spot_open_orders()
                if got is not None:
                    return got
            except Exception:
                log.debug("shm spot.open_orders fallback", exc_info=True)
        return dict(self._gw.call("spot.open_orders") or {})

    def fills_since(self, cursor: int | None = None) -> dict[str, Any]:
        """Drain spot private WS fill ring (C++ gateway). REST-unavailable otherwise."""
        if self._gw.shm_enabled():
            try:
                from stink_quoter.gateway import shm_binder

                got = shm_binder.spot_fills_since(cursor)
                if got is not None:
                    return got
            except Exception:
                log.debug("shm spot.fills_since fallback", exc_info=True)
        return dict(self._gw.call("spot.fills_since", {"cursor": cursor}) or {})

    def query_orders(self, txids: list[str]) -> dict[str, dict[str, Any]]:
        return dict(self._gw.call("spot.query_orders", {"txids": list(txids)}) or {})

    def add_order(self, **kwargs: Any) -> dict[str, Any]:
        return dict(self._gw.call("spot.add_order", kwargs) or {})

    def add_market_order(self, **kwargs: Any) -> dict[str, Any]:
        return dict(self._gw.call("spot.add_market_order", kwargs) or {})

    def cancel_order(self, txid: str = "", *, cl_ord_id: str | None = None) -> dict[str, Any]:
        return dict(
            self._gw.call("spot.cancel_order", {"txid": txid, "cl_ord_id": cl_ord_id}) or {}
        )

    def cancel_all(self) -> dict[str, Any]:
        return dict(self._gw.call("spot.cancel_all") or {})

    def cancel_after(self, timeout_s: int) -> dict[str, Any]:
        """Spot dead-man (WS ``cancel_all_orders_after`` when enabled, else REST).

        Requires C++ gateway. Prefer WS when ``STINK_SPOT_WS_TRADING=1`` and
        ``private_ws_status()['ws_trading_ready']``; otherwise REST fallback.
        """
        return dict(
            self._gw.call("spot.cancel_after", {"timeout_s": int(timeout_s)}) or {}
        )


class GatewaySpotPublic:
    """Drop-in for KrakenPublicClient."""

    def __init__(self, client: GatewayClient) -> None:
        self._gw = client
        # Local signal so the runner can soft-backoff on public TMR without
        # hammering OHLC while WS mids remain usable.
        self.rate_limit = RateLimitState()

    def ticker(self, pair: str) -> TickerSnap:
        d = self._gw.call("spot.ticker", {"pair": pair})
        return TickerSnap(
            pair=str(d["pair"]),
            mid=float(d["mid"]),
            bid=float(d["bid"]),
            ask=float(d["ask"]),
            last=float(d["last"]),
            ts=float(d["ts"]),
        )

    def ohlc(self, pair: str, *, interval: int = 1, since: int | None = None) -> list[OhlcBar]:
        rows = self._gw.call(
            "spot.ohlc", {"pair": pair, "interval": interval, "since": since}
        ) or []
        return [
            OhlcBar(
                ts=int(r["ts"]),
                open=float(r["open"]),
                high=float(r["high"]),
                low=float(r["low"]),
                close=float(r["close"]),
                volume=float(r["volume"]),
                n_trades=int(r["n_trades"]),
            )
            for r in rows
        ]

    def trades(
        self, pair: str, *, since: int | str | None = None
    ) -> tuple[list[TradeTick], str | None]:
        d = self._gw.call("spot.trades", {"pair": pair, "since": since}) or {}
        ticks = [
            TradeTick(
                price=float(t["price"]),
                volume=float(t["volume"]),
                ts=float(t["ts"]),
                side=str(t.get("side") or ""),
            )
            for t in d.get("trades") or []
        ]
        since_out = d.get("since")
        return ticks, str(since_out) if since_out is not None else None


class GatewayFuturesRest:
    """Drop-in for KrakenFuturesRest methods used by FuturesLiveBroker / runner."""

    def __init__(self, client: GatewayClient, *, gateway_owns_deadman: bool = True) -> None:
        self._gw = client
        self._gateway_owns_deadman = gateway_owns_deadman
        self.rate_limit = _RemoteRateLimit(client, "futures.rate_limit")

    def flex_margin(self) -> dict[str, float]:
        raw = self._gw.call("futures.flex_margin") or {}
        return {str(k): float(v) for k, v in raw.items()}

    def open_positions(self) -> list[dict[str, Any]]:
        return list(self._gw.call("futures.open_positions") or [])

    def open_orders(self) -> list[dict[str, Any]]:
        if self._gw.shm_enabled():
            try:
                from stink_quoter.gateway import shm_binder

                got = shm_binder.futures_open_orders()
                if got is not None:
                    return got
            except Exception:
                log.debug("shm futures.open_orders fallback", exc_info=True)
        return list(self._gw.call("futures.open_orders") or [])

    def send_order(self, **params: Any) -> dict[str, Any]:
        return dict(self._gw.call("futures.send_order", params) or {})

    def cancel_order(
        self, *, order_id: str | None = None, cli_ord_id: str | None = None
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if order_id:
            params["order_id"] = order_id
        if cli_ord_id:
            params["cli_ord_id"] = cli_ord_id
        return dict(self._gw.call("futures.cancel_order", params) or {})

    def cancel_all_orders(self, symbol: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if symbol:
            params["symbol"] = symbol
        return dict(self._gw.call("futures.cancel_all_orders", params) or {})

    def cancel_all_orders_after(self, timeout_s: int) -> dict[str, Any]:
        if self._gateway_owns_deadman:
            if timeout_s and timeout_s > 0:
                return dict(
                    self._gw.call("futures.arm_deadman", {"timeout_s": int(timeout_s)}) or {}
                )
            return dict(self._gw.call("futures.disarm_deadman") or {})
        return dict(
            self._gw.call(
                "futures.cancel_all_orders_after", {"timeout_s": int(timeout_s)}
            )
            or {}
        )

    def instrument_meta(self, symbols: list[str]) -> dict[str, Any]:
        from stink_quoter.futures.rest import FutInstrumentMeta

        raw = self._gw.call("futures.instrument_meta", {"symbols": list(symbols)}) or {}
        out: dict[str, Any] = {}
        for sym, row in raw.items():
            # 0 is valid (integer contracts); do not use `or 4` (falsy).
            sd = row.get("size_decimals")
            out[sym] = FutInstrumentMeta(
                symbol=str(row.get("symbol") or sym),
                tick_size=float(row.get("tick_size") or 0.01),
                size_decimals=int(sd) if sd is not None else 4,
                contract_size=float(row.get("contract_size") or 1.0),
                initial_margin=float(row.get("initial_margin") or 0.01),
                tradeable=bool(row.get("tradeable")),
            )
        return out

    def fills(self, last_fill_time: str | None = None) -> list[dict[str, Any]]:
        return list(
            self._gw.call("futures.fills", {"last_fill_time": last_fill_time}) or []
        )

    def fills_since(self, cursor: int | None = None) -> dict[str, Any]:
        if self._gw.shm_enabled():
            try:
                from stink_quoter.gateway import shm_binder

                got = shm_binder.futures_fills_since(cursor)
                if got is not None:
                    return got
            except Exception:
                log.debug("shm futures.fills_since fallback", exc_info=True)
        return dict(
            self._gw.call("futures.fills_since", {"cursor": cursor})
            or {"cursor": int(cursor or 0), "fills": []}
        )

    def account_log_since(self, cursor: int | None = None) -> dict[str, Any]:
        return dict(
            self._gw.call("futures.account_log_since", {"cursor": cursor})
            or {"cursor": int(cursor or 0), "logs": []}
        )

    def private_ws_status(self) -> dict[str, Any]:
        return dict(self._gw.call("futures.private_ws.status") or {})


class GatewayFuturesPublic:
    """Drop-in for FuturesPublicMarket."""

    def __init__(self, client: GatewayClient) -> None:
        self._gw = client

    def tickers(self, symbols: list[str]) -> dict[str, TickerSnap]:
        raw = self._gw.call("futures.tickers", {"symbols": list(symbols)}) or {}
        out: dict[str, TickerSnap] = {}
        for sym, d in raw.items():
            out[sym] = TickerSnap(
                pair=str(d["pair"]),
                mid=float(d["mid"]),
                bid=float(d["bid"]),
                ask=float(d["ask"]),
                last=float(d["last"]),
                ts=float(d["ts"]),
            )
        return out

    def ohlc(
        self, symbol: str, *, lookback_m: int = 200, resolution: str = "1m"
    ) -> list[OhlcBar]:
        rows = self._gw.call(
            "futures.ohlc",
            {"symbol": symbol, "lookback_m": lookback_m, "resolution": resolution},
        ) or []
        return [
            OhlcBar(
                ts=int(r["ts"]),
                open=float(r["open"]),
                high=float(r["high"]),
                low=float(r["low"]),
                close=float(r["close"]),
                volume=float(r["volume"]),
                n_trades=int(r["n_trades"]),
            )
            for r in rows
        ]

    def recent_futures_trades(self, symbol: str) -> list[TradeTick]:
        rows = self._gw.call("futures.history_trades", {"symbol": symbol}) or []
        return [
            TradeTick(
                price=float(t["price"]),
                volume=float(t["volume"]),
                ts=float(t["ts"]),
                side=str(t.get("side") or ""),
            )
            for t in rows
        ]

    def spot_proxy_trades(
        self, pf_symbol: str, *, since: str | None = None
    ) -> tuple[list[TradeTick], str | None]:
        d = self._gw.call(
            "futures.spot_proxy_trades", {"symbol": pf_symbol, "since": since}
        ) or {}
        ticks = [
            TradeTick(
                price=float(t["price"]),
                volume=float(t["volume"]),
                ts=float(t["ts"]),
                side=str(t.get("side") or ""),
            )
            for t in d.get("trades") or []
        ]
        since_out = d.get("since")
        return ticks, str(since_out) if since_out is not None else None

    def seed_market(self, market: Any, *, warmup_ohlc: int = 200) -> None:
        ohlc = self.ohlc(market.pair, lookback_m=warmup_ohlc)
        market.ingest_ohlc(ohlc)
        fut_ticks = self.recent_futures_trades(market.pair)
        market.ingest_trades(fut_ticks)
        spot_ticks, since = self.spot_proxy_trades(market.pair)
        n = market.ingest_trades(spot_ticks)
        market.last_trade_since = since
        log.info(
            "seeded %s ohlc=%d fut_trades=%d spot_proxy_new=%d (via gateway)",
            market.pair,
            len(ohlc),
            len(fut_ticks),
            n,
        )

    def poll_market(self, market: Any) -> list[TradeTick]:
        ohlc = self.ohlc(market.pair, lookback_m=5)
        market.ingest_ohlc(ohlc)
        new: list[TradeTick] = []
        fut = self.recent_futures_trades(market.pair)
        if market.ingest_trades(fut):
            new.extend(fut[-5:])
        spot, since = self.spot_proxy_trades(market.pair, since=market.last_trade_since)
        n = market.ingest_trades(spot)
        if since is not None:
            market.last_trade_since = since
        if n:
            new.extend(spot[-n:])
        return new


def fetch_asset_pairs_via_gateway(
    client: GatewayClient, pairs: list[str] | None = None
) -> dict[str, PairMeta]:
    raw = client.call("spot.asset_pairs", {"pairs": pairs}) or {}
    out: dict[str, PairMeta] = {}
    for key, row in raw.items():
        meta = PairMeta(
            altname=str(row["altname"]),
            pair_key=str(row["pair_key"]),
            base=str(row["base"]),
            quote=str(row["quote"]),
            ordermin=float(row["ordermin"]),
            costmin=float(row["costmin"]),
            tick_size=float(row["tick_size"]),
            pair_decimals=int(row["pair_decimals"]),
            lot_decimals=int(row["lot_decimals"]),
            status=str(row.get("status") or ""),
        )
        out[key] = meta
    return out


def gateway_enabled() -> bool:
    return bool(os.environ.get("STINK_GATEWAY_URL", "").strip())


__all__ = [
    "GatewayClient",
    "GatewayFuturesPublic",
    "GatewayFuturesRest",
    "GatewaySpotPrivate",
    "GatewaySpotPublic",
    "fetch_asset_pairs_via_gateway",
    "gateway_enabled",
]
