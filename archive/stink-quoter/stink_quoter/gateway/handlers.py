"""Gateway method handlers wrapping existing spot + futures clients."""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import asdict
from typing import Any, Callable

from stink_quoter.gateway.rate_limiter import VenueRateLimiter
from stink_quoter.gateway.rpc import RpcError
from stink_quoter.live.kraken_rest import is_rate_limit_error

log = logging.getLogger("stink_quoter.gateway.handlers")

try:
    from stink_quoter.gateway.futures_ws_private import (
        FuturesPrivateWs,
        private_ws_enabled,
    )
except Exception:  # pragma: no cover - import-time safety
    FuturesPrivateWs = None  # type: ignore[misc, assignment]
    private_ws_enabled = lambda: False  # type: ignore[assignment]


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return float(default)
    try:
        return float(raw)
    except ValueError:
        return float(default)


def _pair_meta_dict(meta: Any) -> dict[str, Any]:
    return {
        "altname": meta.altname,
        "pair_key": meta.pair_key,
        "base": meta.base,
        "quote": meta.quote,
        "ordermin": meta.ordermin,
        "costmin": meta.costmin,
        "tick_size": meta.tick_size,
        "pair_decimals": meta.pair_decimals,
        "lot_decimals": meta.lot_decimals,
        "status": meta.status,
    }


def _ticker_dict(t: Any) -> dict[str, Any]:
    return {
        "pair": t.pair,
        "mid": t.mid,
        "bid": t.bid,
        "ask": t.ask,
        "last": t.last,
        "ts": t.ts,
    }


def _ohlc_row(b: Any) -> dict[str, Any]:
    return {
        "ts": b.ts,
        "open": b.open,
        "high": b.high,
        "low": b.low,
        "close": b.close,
        "volume": b.volume,
        "n_trades": b.n_trades,
    }


def _trade_row(t: Any) -> dict[str, Any]:
    return {"price": t.price, "volume": t.volume, "ts": t.ts, "side": t.side}


class GatewayHandlers:
    """Owns exchange clients + rate limiters; exposes RPC methods."""

    def __init__(
        self,
        *,
        spot_private: Any | None = None,
        spot_public: Any | None = None,
        futures_rest: Any | None = None,
        futures_public: Any | None = None,
        private_ws: Any | None = None,
        enable_private_ws: bool | None = None,
        limiter: VenueRateLimiter | None = None,
        own_deadman: bool = True,
        deadman_default_s: int = 90,
    ) -> None:
        self.limiter = limiter or VenueRateLimiter()
        self.own_deadman = own_deadman
        self.deadman_default_s = int(deadman_default_s)
        self._spot_priv = spot_private
        self._spot_pub = spot_public
        self._fut_rest = futures_rest
        self._fut_pub = futures_public
        self._deadman_s = 0
        self._deadman_armed = False
        self._deadman_lock = threading.Lock()
        self._deadman_stop = threading.Event()
        self._deadman_thread: threading.Thread | None = None
        self._priv_ws: Any | None = private_ws
        self._enable_private_ws = (
            private_ws_enabled() if enable_private_ws is None else bool(enable_private_ws)
        )
        self._started = time.time()
        # Spot OpenOrders TTL cache — coalesce bursty runner syncs (no spot private WS yet).
        self._oo_cache_lock = threading.Lock()
        self._oo_cache: dict[str, Any] | None = None
        self._oo_cache_ts = 0.0
        self._oo_cache_ttl_s = max(0.0, _env_float("STINK_OPEN_ORDERS_CACHE_TTL_S", 3.0))
        # Futures REST OpenOrders fallback cache (WS-healthy path skips REST entirely).
        self._fut_oo_cache_lock = threading.Lock()
        self._fut_oo_cache: list[dict[str, Any]] | None = None
        self._fut_oo_cache_ts = 0.0
        self._fut_oo_cache_ttl_s = max(0.0, _env_float("STINK_FUTURES_OPEN_ORDERS_CACHE_TTL_S", 3.0))

    # --- lazy client construction (credentials only when needed) ----------

    def _pub_acquire(self) -> float:
        return self.limiter.acquire("kraken_public")

    def _pub_note(self, message: str, cooldown_s: float) -> None:
        self.limiter.bucket("kraken_public").note_remote_limit(
            message, cooldown_s=cooldown_s
        )

    def _spot_priv_acquire(self) -> float:
        return self.limiter.acquire("spot_private")

    def _spot_priv_note(self, message: str, cooldown_s: float) -> None:
        self.limiter.bucket("spot_private").note_remote_limit(
            message, cooldown_s=cooldown_s
        )

    def _fut_priv_acquire(self) -> float:
        return self.limiter.acquire("futures_private")

    def _fut_priv_note(self, message: str, cooldown_s: float) -> None:
        self.limiter.bucket("futures_private").note_remote_limit(
            message, cooldown_s=cooldown_s
        )

    def spot_private(self) -> Any:
        if self._spot_priv is None:
            from stink_quoter.live.kraken_rest import KrakenRestClient

            self._spot_priv = KrakenRestClient(
                user_agent="stink-quoter-gateway/0.1",
                acquire_fn=self._spot_priv_acquire,
                on_rate_limit=self._spot_priv_note,
            )
            log.info("spot private client ready (proactive limiter)")
        else:
            self._ensure_spot_priv_limiter(self._spot_priv)
        return self._spot_priv

    def spot_public(self) -> Any:
        if self._spot_pub is None:
            from stink_quoter.live.market import KrakenPublicClient

            self._spot_pub = KrakenPublicClient(
                user_agent="stink-quoter-gateway/0.1",
                acquire_fn=self._pub_acquire,
                on_rate_limit=self._pub_note,
            )
            log.info("spot public client ready (shared public limiter)")
        return self._spot_pub

    def futures_rest(self) -> Any:
        if self._fut_rest is None:
            from stink_quoter.futures.rest import KrakenFuturesRest

            self._fut_rest = KrakenFuturesRest(
                acquire_fn=self._fut_priv_acquire,
                on_rate_limit=self._fut_priv_note,
            )
            log.info("futures private client ready (proactive limiter)")
        else:
            if getattr(self._fut_rest, "_acquire_fn", None) is None and hasattr(
                self._fut_rest, "_acquire"
            ):
                self._fut_rest._acquire_fn = self._fut_priv_acquire
            if getattr(self._fut_rest, "_on_rate_limit", None) is None:
                self._fut_rest._on_rate_limit = self._fut_priv_note
        return self._fut_rest

    def futures_public(self) -> Any:
        if self._fut_pub is None:
            from stink_quoter.futures.live_market import FuturesPublicMarket

            # Futures charts/history + spot-proxy share one public IP bucket.
            self._fut_pub = FuturesPublicMarket(
                acquire_fn=self._pub_acquire,
                spot_acquire_fn=self._pub_acquire,
                on_rate_limit=self._pub_note,
            )
            log.info("futures public client ready (shared public limiter)")
        return self._fut_pub

    def start_background(self) -> None:
        if self.own_deadman and self._deadman_thread is None:
            self._deadman_stop.clear()
            self._deadman_thread = threading.Thread(
                target=self._deadman_loop, name="gw-deadman", daemon=True
            )
            self._deadman_thread.start()
        self._start_private_ws()

    def _start_private_ws(self) -> None:
        if self._priv_ws is not None:
            return
        if FuturesPrivateWs is None or not self._enable_private_ws:
            log.info("futures private WS disabled (env or unavailable)")
            return
        try:
            self._priv_ws = FuturesPrivateWs(
                rest_fills_fn=self._rest_fills_for_reconcile,
            )
            self._priv_ws.start()
            log.info("futures private WS started")
        except Exception:
            log.exception("futures private WS failed to start")
            self._priv_ws = None

    def _rest_fills_for_reconcile(self, last_fill_time: str | None = None) -> list[dict[str, Any]]:
        """REST /fills used by private WS reconnect backfill (deduped into ring)."""
        return list(self._with_fut_priv(lambda: self.futures_rest().fills(last_fill_time)))

    def private_ws(self) -> Any | None:
        return self._priv_ws

    def shutdown(self) -> None:
        log.info("gateway handlers shutdown — cancel-all + disarm deadman")
        self._deadman_stop.set()
        with self._deadman_lock:
            self._deadman_armed = False
            self._deadman_s = 0
        if self._priv_ws is not None:
            try:
                self._priv_ws.stop()
            except Exception:
                log.exception("futures private WS stop failed")
            self._priv_ws = None
        try:
            if self._fut_rest is not None:
                # Client acquire_fn paces each REST call.
                self._fut_rest.cancel_all_orders()
                self._fut_rest.cancel_all_orders_after(0)
        except Exception:
            log.exception("futures cancel-all on shutdown failed")
        try:
            if self._spot_priv is not None:
                self._spot_priv.cancel_all()
        except Exception:
            log.exception("spot cancel-all on shutdown failed")

    def _deadman_loop(self) -> None:
        while not self._deadman_stop.wait(15.0):
            with self._deadman_lock:
                armed = self._deadman_armed
                timeout = self._deadman_s
            if not armed or timeout <= 0:
                continue
            try:
                self.futures_rest().cancel_all_orders_after(timeout)
                log.debug("deadman renewed timeout=%ds", timeout)
            except Exception:
                log.exception("gateway deadman renew failed")

    def dispatch(self, method: str, params: dict[str, Any]) -> Any:
        table: dict[str, Callable[[dict[str, Any]], Any]] = {
            "ping": self._ping,
            "health": self._health,
            "rate_limit.status": self._rate_status,
            # spot private
            "spot.balance": self._spot_balance,
            "spot.open_orders": self._spot_open_orders,
            "spot.query_orders": self._spot_query_orders,
            "spot.add_order": self._spot_add_order,
            "spot.add_market_order": self._spot_add_market_order,
            "spot.cancel_order": self._spot_cancel_order,
            "spot.cancel_all": self._spot_cancel_all,
            "spot.asset_pairs": self._spot_asset_pairs,
            "spot.rate_limit": self._spot_rate_limit,
            # spot public
            "spot.ticker": self._spot_ticker,
            "spot.ohlc": self._spot_ohlc,
            "spot.trades": self._spot_trades,
            # futures private
            "futures.flex_margin": self._fut_flex_margin,
            "futures.open_positions": self._fut_open_positions,
            "futures.open_orders": self._fut_open_orders,
            "futures.send_order": self._fut_send_order,
            "futures.cancel_order": self._fut_cancel_order,
            "futures.cancel_all_orders": self._fut_cancel_all,
            "futures.cancel_all_orders_after": self._fut_deadman_once,
            "futures.arm_deadman": self._fut_arm_deadman,
            "futures.disarm_deadman": self._fut_disarm_deadman,
            "futures.instrument_meta": self._fut_instrument_meta,
            "futures.fills": self._fut_fills,
            "futures.fills_since": self._fut_fills_since,
            "futures.account_log_since": self._fut_account_log_since,
            "futures.private_ws.status": self._fut_private_ws_status,
            "futures.rate_limit": self._fut_rate_limit,
            # futures public
            "futures.tickers": self._fut_tickers,
            "futures.ohlc": self._fut_ohlc,
            "futures.history_trades": self._fut_history,
            "futures.spot_proxy_trades": self._fut_spot_proxy,
        }
        fn = table.get(method)
        if fn is None:
            raise RpcError(-32601, f"Method not found: {method}")
        try:
            return fn(params)
        except RpcError:
            raise
        except Exception as e:
            if is_rate_limit_error(str(e)):
                log.warning("handler rate-limited method=%s err=%s", method, e)
                raise RpcError(-32029, str(e)) from None
            log.exception("handler error method=%s", method)
            raise RpcError(-32000, str(e)) from e

    # --- meta ---

    def _ping(self, _p: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True, "ts": time.time()}

    def _health(self, _p: dict[str, Any]) -> dict[str, Any]:
        with self._deadman_lock:
            dm = {"armed": self._deadman_armed, "timeout_s": self._deadman_s}
        priv = None
        if self._priv_ws is not None:
            try:
                priv = self._priv_ws.status()
            except Exception as e:
                priv = {"error": str(e)}
        return {
            "ok": True,
            "uptime_s": round(time.time() - self._started, 1),
            "spot_private": self._spot_priv is not None,
            "futures_private": self._fut_rest is not None,
            "private_ws": priv,
            "deadman": dm,
            "rate_limit": self.limiter.status(),
        }

    def _rate_status(self, _p: dict[str, Any]) -> dict[str, Any]:
        return self.limiter.status()

    # --- spot private ---

    def _with_spot_priv(self, fn: Callable[[], Any]) -> Any:
        # Per-HTTP acquire is inside KrakenRestClient (wired in spot_private()).
        try:
            return fn()
        except Exception as e:
            if is_rate_limit_error(str(e)):
                self._spot_priv_note(str(e), 5.0)
            raise

    def _ensure_spot_priv_limiter(self, client: Any) -> Any:
        """Attach proactive limiter hooks if an injected client lacks them."""
        if getattr(client, "_acquire_fn", None) is None and hasattr(client, "_acquire"):
            client._acquire_fn = self._spot_priv_acquire
        if getattr(client, "_on_rate_limit", None) is None and hasattr(client, "_note_limit"):
            client._on_rate_limit = self._spot_priv_note
        return client

    def _invalidate_spot_oo_cache(self) -> None:
        with self._oo_cache_lock:
            self._oo_cache = None
            self._oo_cache_ts = 0.0

    def _spot_balance(self, _p: dict[str, Any]) -> dict[str, float]:
        return self._with_spot_priv(lambda: self.spot_private().balance())

    def _spot_open_orders(self, _p: dict[str, Any]) -> dict[str, Any]:
        """OpenOrders with short TTL cache + soft-fail on rate limit (no traceback storm)."""
        ttl = self._oo_cache_ttl_s
        now = time.time()
        if ttl > 0:
            with self._oo_cache_lock:
                if self._oo_cache is not None and (now - self._oo_cache_ts) < ttl:
                    return dict(self._oo_cache)
        try:
            # Soft-fail here (stale/empty) — do not let dispatch raise -32029 storms.
            result = self._with_spot_priv(lambda: self.spot_private().open_orders())
        except Exception as e:
            if is_rate_limit_error(str(e)):
                # _with_spot_priv already noted the remote limit + emptied the bucket.
                with self._oo_cache_lock:
                    if self._oo_cache is not None:
                        age = time.time() - self._oo_cache_ts
                        log.warning(
                            "spot OpenOrders rate-limited; serving stale cache age=%.1fs err=%s",
                            age,
                            e,
                        )
                        return dict(self._oo_cache)
                log.warning(
                    "spot OpenOrders rate-limited; returning empty (no cache) err=%s", e
                )
                return {}
            raise
        out = dict(result or {})
        with self._oo_cache_lock:
            self._oo_cache = dict(out)
            self._oo_cache_ts = time.time()
        return out

    def _spot_query_orders(self, p: dict[str, Any]) -> dict[str, Any]:
        txids = list(p.get("txids") or [])
        return self._with_spot_priv(lambda: self.spot_private().query_orders(txids))

    def _spot_add_order(self, p: dict[str, Any]) -> dict[str, Any]:
        kwargs = dict(p)
        out = self._with_spot_priv(lambda: self.spot_private().add_order(**kwargs))
        self._invalidate_spot_oo_cache()
        return out

    def _spot_add_market_order(self, p: dict[str, Any]) -> dict[str, Any]:
        kwargs = dict(p)
        out = self._with_spot_priv(lambda: self.spot_private().add_market_order(**kwargs))
        self._invalidate_spot_oo_cache()
        return out

    def _spot_cancel_order(self, p: dict[str, Any]) -> dict[str, Any]:
        txid = str(p.get("txid") or "")
        cl = p.get("cl_ord_id")
        out = self._with_spot_priv(
            lambda: self.spot_private().cancel_order(txid, cl_ord_id=cl)
        )
        self._invalidate_spot_oo_cache()
        return out

    def _spot_cancel_all(self, _p: dict[str, Any]) -> dict[str, Any]:
        out = self._with_spot_priv(lambda: self.spot_private().cancel_all())
        self._invalidate_spot_oo_cache()
        return out

    def _spot_asset_pairs(self, p: dict[str, Any]) -> dict[str, Any]:
        from stink_quoter.live.kraken_rest import fetch_asset_pairs

        pairs = p.get("pairs")
        metas = fetch_asset_pairs(
            list(pairs) if pairs else None,
            acquire_fn=self._pub_acquire,
        )
        # Deduplicate by altname for transport size
        out: dict[str, Any] = {}
        for key, meta in metas.items():
            out[key] = _pair_meta_dict(meta)
        return out

    def _spot_rate_limit(self, _p: dict[str, Any]) -> dict[str, Any]:
        b = self.limiter.bucket("spot_private")
        snap = b.snapshot()
        # Merge client-side RateLimitState if present
        client = self._spot_priv
        if client is not None:
            rl = getattr(client, "rate_limit", None)
            if rl is not None:
                snap["client_cooldown"] = float(rl.cooldown_remaining())
                snap["client_hits"] = int(rl.hits)
        return snap

    # --- spot public ---

    def _with_spot_pub(self, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as e:
            if is_rate_limit_error(str(e)):
                self._pub_note(str(e), 15.0)
            raise

    def _spot_ticker(self, p: dict[str, Any]) -> dict[str, Any]:
        return self._with_spot_pub(
            lambda: _ticker_dict(self.spot_public().ticker(str(p["pair"])))
        )

    def _spot_ohlc(self, p: dict[str, Any]) -> list[dict[str, Any]]:
        def _do() -> list[dict[str, Any]]:
            bars = self.spot_public().ohlc(
                str(p["pair"]),
                interval=int(p.get("interval") or 1),
                since=p.get("since"),
            )
            return [_ohlc_row(b) for b in bars]

        return self._with_spot_pub(_do)

    def _spot_trades(self, p: dict[str, Any]) -> dict[str, Any]:
        def _do() -> dict[str, Any]:
            ticks, since = self.spot_public().trades(
                str(p["pair"]), since=p.get("since")
            )
            return {"trades": [_trade_row(t) for t in ticks], "since": since}

        return self._with_spot_pub(_do)

    # --- futures private ---

    def _with_fut_priv(self, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as e:
            msg = str(e).lower()
            if "rate" in msg or "429" in msg or "too many" in msg:
                self._fut_priv_note(str(e), 5.0)
            raise

    def _fut_flex_margin(self, _p: dict[str, Any]) -> dict[str, float]:
        return self._with_fut_priv(lambda: self.futures_rest().flex_margin())

    def _fut_open_positions(self, _p: dict[str, Any]) -> list[dict[str, Any]]:
        ws = self._priv_ws
        if ws is not None and ws.is_healthy():
            return ws.open_positions()
        return self._with_fut_priv(lambda: self.futures_rest().open_positions())

    def _fut_open_orders(self, _p: dict[str, Any]) -> list[dict[str, Any]]:
        ws = self._priv_ws
        if ws is not None and ws.is_healthy():
            return ws.open_orders()
        ttl = self._fut_oo_cache_ttl_s
        now = time.time()
        if ttl > 0:
            with self._fut_oo_cache_lock:
                if self._fut_oo_cache is not None and (now - self._fut_oo_cache_ts) < ttl:
                    return list(self._fut_oo_cache)
        try:
            result = self._with_fut_priv(lambda: self.futures_rest().open_orders())
        except Exception as e:
            msg = str(e).lower()
            if "rate" in msg or "429" in msg or "too many" in msg:
                self._fut_priv_note(str(e), 5.0)
                with self._fut_oo_cache_lock:
                    if self._fut_oo_cache is not None:
                        log.warning(
                            "futures OpenOrders rate-limited; serving stale cache err=%s",
                            e,
                        )
                        return list(self._fut_oo_cache)
                log.warning(
                    "futures OpenOrders rate-limited; returning empty err=%s", e
                )
                return []
            raise
        out = list(result or [])
        with self._fut_oo_cache_lock:
            self._fut_oo_cache = list(out)
            self._fut_oo_cache_ts = time.time()
        return out

    def _fut_fills_since(self, p: dict[str, Any]) -> dict[str, Any]:
        ws = self._priv_ws
        cursor = p.get("cursor")
        if ws is not None and ws.connected():
            return ws.fills_since(int(cursor) if cursor is not None else None)
        # REST fallback: no cursor semantics — return empty drain + note
        return {"cursor": int(cursor or 0), "fills": [], "source": "rest_unavailable"}

    def _fut_account_log_since(self, p: dict[str, Any]) -> dict[str, Any]:
        ws = self._priv_ws
        cursor = p.get("cursor")
        if ws is not None and ws.connected():
            return ws.account_log_since(int(cursor) if cursor is not None else None)
        return {"cursor": int(cursor or 0), "logs": [], "source": "rest_unavailable"}

    def _fut_private_ws_status(self, _p: dict[str, Any]) -> dict[str, Any]:
        ws = self._priv_ws
        if ws is None:
            return {
                "enabled": bool(self._enable_private_ws),
                "connected": False,
                "healthy": False,
                "reason": "not_started",
            }
        st = ws.status()
        st["enabled"] = True
        return st

    def _invalidate_fut_oo_cache(self) -> None:
        with self._fut_oo_cache_lock:
            self._fut_oo_cache = None
            self._fut_oo_cache_ts = 0.0

    def _fut_send_order(self, p: dict[str, Any]) -> dict[str, Any]:
        out = self._with_fut_priv(lambda: self.futures_rest().send_order(**dict(p)))
        self._invalidate_fut_oo_cache()
        return out

    def _fut_cancel_order(self, p: dict[str, Any]) -> dict[str, Any]:
        out = self._with_fut_priv(
            lambda: self.futures_rest().cancel_order(
                order_id=p.get("order_id"),
                cli_ord_id=p.get("cli_ord_id"),
            )
        )
        self._invalidate_fut_oo_cache()
        return out

    def _fut_cancel_all(self, p: dict[str, Any]) -> dict[str, Any]:
        sym = p.get("symbol")
        out = self._with_fut_priv(lambda: self.futures_rest().cancel_all_orders(sym))
        self._invalidate_fut_oo_cache()
        return out

    def _fut_deadman_once(self, p: dict[str, Any]) -> dict[str, Any]:
        timeout = int(p.get("timeout_s") if p.get("timeout_s") is not None else p.get("timeout") or 0)
        return self._with_fut_priv(
            lambda: self.futures_rest().cancel_all_orders_after(timeout)
        )

    def _fut_arm_deadman(self, p: dict[str, Any]) -> dict[str, Any]:
        timeout = int(p.get("timeout_s") or self.deadman_default_s)
        with self._deadman_lock:
            already = self._deadman_armed and self._deadman_s == timeout
            self._deadman_s = timeout
            self._deadman_armed = True
        if already:
            # Runner renews every cycle; gateway loop owns REST renew (~15s).
            return {
                "armed": True,
                "timeout_s": timeout,
                "result": {"status": "already_armed"},
            }
        # Immediate renew only on first arm / timeout change.
        result = self._with_fut_priv(
            lambda: self.futures_rest().cancel_all_orders_after(timeout)
        )
        return {"armed": True, "timeout_s": timeout, "result": result}

    def _fut_disarm_deadman(self, _p: dict[str, Any]) -> dict[str, Any]:
        with self._deadman_lock:
            self._deadman_armed = False
            self._deadman_s = 0
        try:
            result = self._with_fut_priv(
                lambda: self.futures_rest().cancel_all_orders_after(0)
            )
        except Exception as e:
            result = {"error": str(e)}
        return {"armed": False, "result": result}

    def _fut_instrument_meta(self, p: dict[str, Any]) -> dict[str, Any]:
        symbols = list(p.get("symbols") or [])
        metas = self._with_fut_priv(lambda: self.futures_rest().instrument_meta(symbols))
        return {k: asdict(v) for k, v in metas.items()}

    def _fut_fills(self, p: dict[str, Any]) -> list[dict[str, Any]]:
        last = p.get("last_fill_time")
        return self._with_fut_priv(lambda: self.futures_rest().fills(last))

    def _fut_rate_limit(self, _p: dict[str, Any]) -> dict[str, Any]:
        return self.limiter.bucket("futures_private").snapshot()

    # --- futures public ---

    def _fut_tickers(self, p: dict[str, Any]) -> dict[str, Any]:
        symbols = list(p.get("symbols") or [])
        try:
            tickers = self.futures_public().tickers(symbols)
        except Exception as e:
            if is_rate_limit_error(str(e)):
                self._pub_note(str(e), 15.0)
            raise
        return {k: _ticker_dict(v) for k, v in tickers.items()}

    def _fut_ohlc(self, p: dict[str, Any]) -> list[dict[str, Any]]:
        try:
            bars = self.futures_public().ohlc(
                str(p["symbol"]),
                lookback_m=int(p.get("lookback_m") or 200),
                resolution=str(p.get("resolution") or "1m"),
            )
        except Exception as e:
            if is_rate_limit_error(str(e)):
                self._pub_note(str(e), 15.0)
            raise
        return [_ohlc_row(b) for b in bars]

    def _fut_history(self, p: dict[str, Any]) -> list[dict[str, Any]]:
        try:
            ticks = self.futures_public().recent_futures_trades(str(p["symbol"]))
        except Exception as e:
            if is_rate_limit_error(str(e)):
                self._pub_note(str(e), 15.0)
            raise
        return [_trade_row(t) for t in ticks]

    def _fut_spot_proxy(self, p: dict[str, Any]) -> dict[str, Any]:
        try:
            ticks, since = self.futures_public().spot_proxy_trades(
                str(p["symbol"]), since=p.get("since")
            )
        except Exception as e:
            if is_rate_limit_error(str(e)):
                self._pub_note(str(e), 15.0)
            raise
        return {"trades": [_trade_row(t) for t in ticks], "since": since}


__all__ = ["GatewayHandlers"]
