"""Unix JSON-RPC OE proxy server (strategies → gateway-cpp)."""

from __future__ import annotations

import errno
import logging
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any

from deribit_mm.gateway.client import GatewayClient
from deribit_mm.gateway.rpc import (
    LineReader,
    RpcError,
    encode_error,
    encode_result,
    parse_message,
    parse_request,
    parse_url,
)
from deribit_mm.oe_router.config import OeRouterConfig
from deribit_mm.oe_router.risk import OeRiskEngine, is_order_mutate

log = logging.getLogger("deribit_mm.oe_router.server")

_DISCONNECT_ERRNOS = frozenset(
    {errno.EPIPE, errno.ECONNRESET, errno.ECONNABORTED}
)

# Upstream gateway socket gone (unlinked, or listener dead). Reported to the
# client as a specific JSON-RPC code instead of surfacing as an unhandled
# FileNotFoundError traceback per request.
_UPSTREAM_GONE_ERRNOS = frozenset(
    {errno.ENOENT, errno.ECONNREFUSED, errno.ENOTCONN, errno.EHOSTUNREACH}
)
UPSTREAM_UNAVAILABLE = -32010

_PASSTHROUGH = frozenset(
    {
        "health",
        "instruments",
        "bbo",
        "book",
        "positions",
        "account_summary",
        "open_orders",
        "buy",
        "sell",
        "edit",
        "cancel",
        "cancel_all",
    }
)


def _is_client_disconnect(exc: BaseException) -> bool:
    if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
        return True
    return isinstance(exc, OSError) and exc.errno in _DISCONNECT_ERRNOS


def _truthy(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def _label_for(strategy_id: str, params: dict[str, Any]) -> str:
    existing = params.get("label")
    if isinstance(existing, str) and existing.strip():
        return existing.strip()
    # Deribit labels are short; keep stable prefix for cancel-on-stop tracing.
    sid = "".join(c if c.isalnum() or c in "-_" else "_" for c in strategy_id)[:24]
    return f"oe:{sid}"


class OeRouterServer:
    """Accept strategy Unix clients; forward MD/OE to gateway with risk gates."""

    def __init__(
        self,
        cfg: OeRouterConfig | None = None,
        *,
        upstream: GatewayClient | None = None,
        risk: OeRiskEngine | None = None,
    ) -> None:
        self.cfg = cfg or OeRouterConfig.from_env()
        self.risk = risk or OeRiskEngine(self.cfg)
        self._upstream = upstream
        self._owns_upstream = upstream is None
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._unix_path: str | None = None
        self._started_mono = time.monotonic()
        self._up_lock = threading.Lock()
        self._intent_ring = None
        if self.cfg.shm_intent:
            try:
                from deribit_mm.oe_router import intent_ring as ir

                self._intent_ring = ir.open_consumer(create=True)
            except Exception:
                log.warning("oe intent ring create failed", exc_info=True)
                self._intent_ring = None

    @property
    def upstream(self) -> GatewayClient:
        if self._upstream is None:
            self._upstream = GatewayClient(
                url=self.cfg.upstream_url,
                timeout=self.cfg.upstream_timeout_s,
                attach_shm_notify=False,
                bypass_client_dry_run=True,
            )
        return self._upstream

    def bind(self) -> None:
        kind, target = parse_url(self.cfg.listen_url)
        if kind == "unix":
            path = str(target)
            self._unix_path = path
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            if p.exists():
                p.unlink()
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.bind(path)
            try:
                os.chmod(path, 0o660)
            except OSError:
                pass
        else:
            host, port = target  # type: ignore[misc]
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port))
        sock.listen(32)
        sock.settimeout(1.0)
        self._sock = sock
        log.info(
            "oe-router listening on %s upstream=%s",
            self.cfg.listen_url,
            self.cfg.upstream_url,
        )

    def serve_forever(self) -> None:
        if self._sock is None:
            self.bind()
        assert self._sock is not None
        # Eager upstream connect for health visibility.
        try:
            _ = self.upstream
        except Exception:
            log.warning("upstream not ready yet url=%s", self.cfg.upstream_url, exc_info=True)
        while not self._stop.is_set():
            try:
                conn, _addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                if self._stop.is_set():
                    break
                raise
            t = threading.Thread(
                target=self._handle_client,
                args=(conn,),
                name="oe-router-client",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
            self._threads = [x for x in self._threads if x.is_alive()][-128:]

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._unix_path:
            try:
                Path(self._unix_path).unlink(missing_ok=True)
            except OSError:
                pass
        if self._owns_upstream and self._upstream is not None:
            try:
                self._upstream.close()
            except Exception:
                pass
            self._upstream = None
        if self._intent_ring is not None:
            try:
                from deribit_mm.oe_router import intent_ring as ir

                ir.close_consumer(unlink=True)
            except Exception:
                pass
            self._intent_ring = None
        log.info("oe-router stopped")

    def handle_request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        session: dict[str, Any] | None = None,
    ) -> Any:
        params = dict(params or {})
        session = session if session is not None else {}
        if method == "register":
            sid = str(params.get("strategy_id") or "").strip()
            if not sid:
                raise RpcError(-32602, "strategy_id required")
            session["strategy_id"] = sid
            session["live_orders"] = _truthy(params.get("live_orders"))
            return {
                "ok": True,
                "strategy_id": sid,
                "live_orders": session["live_orders"],
                "router": "deribit-oe-router",
            }
        if method == "router_stats":
            return self._router_health(include_upstream=False)

        strategy_id = self._resolve_strategy_id(params, session)
        if strategy_id and not session.get("strategy_id"):
            session["strategy_id"] = strategy_id
        if "live_orders" in params:
            session["live_orders"] = _truthy(params.get("live_orders"))

        if method == "health":
            return self._router_health(include_upstream=True)

        if method not in _PASSTHROUGH:
            raise RpcError(-32601, f"Method not found: {method}")

        if not is_order_mutate(method):
            return self._forward(method, params)

        return self._handle_mutate(method, params, session, strategy_id)

    def _resolve_strategy_id(
        self, params: dict[str, Any], session: dict[str, Any]
    ) -> str:
        for key in ("strategy_id", "strategy"):
            raw = params.get(key)
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
        sid = session.get("strategy_id")
        if isinstance(sid, str) and sid.strip():
            return sid.strip()
        return "anonymous"

    def _is_dry(self, params: dict[str, Any], session: dict[str, Any]) -> bool:
        if self.cfg.force_dry_run:
            return True
        if _truthy(params.get("dry_run")) or _truthy(params.get("_dry_run")):
            return True
        if "live_orders" in params and not _truthy(params.get("live_orders")):
            return True
        if session.get("live_orders") is False:
            return True
        # Default paper-safe: if session never declared live, treat as dry.
        if "live_orders" not in session:
            return True
        return not bool(session.get("live_orders"))

    def _handle_mutate(
        self,
        method: str,
        params: dict[str, Any],
        session: dict[str, Any],
        strategy_id: str,
    ) -> Any:
        ok, reason = self.risk.check_mutate(strategy_id, method, params)
        if not ok:
            log.warning(
                "oe-router reject strategy=%s method=%s reason=%s",
                strategy_id,
                method,
                reason,
            )
            return {
                "result": "error",
                "error": reason,
                "strategy_id": strategy_id,
                "method": method,
                "rejected": True,
            }

        dry = self._is_dry(params, session)
        label = _label_for(strategy_id, params)
        fwd = dict(params)
        fwd["strategy_id"] = strategy_id
        fwd["label"] = label
        # Strip router-only keys before upstream (Deribit rejects unknown fields).
        for k in (
            "dry_run",
            "_dry_run",
            "live_orders",
            "strategy",
            "strategy_id",
            "amount_btc",
        ):
            fwd.pop(k, None)

        if dry:
            result = {
                "dry_run": True,
                "method": method,
                "params": fwd,
                "strategy_id": strategy_id,
                "live_orders": False,
                "router": "deribit-oe-router",
            }
            self.risk.record_submit(strategy_id, method, fwd, dry_run=True, result=result)
            log.debug(
                "oe-router dry_run strategy=%s method=%s",
                strategy_id,
                method,
            )
            return result

        out = self._forward(method, fwd)
        self.risk.record_submit(strategy_id, method, fwd, dry_run=False, result=out)
        return out

    def _forward(self, method: str, params: dict[str, Any]) -> Any:
        try:
            with self._up_lock:
                return self.upstream.call(method, params)
        except OSError as e:
            if e.errno not in _UPSTREAM_GONE_ERRNOS:
                raise
            log.warning(
                "oe-router upstream unavailable method=%s url=%s: %s",
                method,
                self.cfg.upstream_url,
                e,
            )
            raise RpcError(
                UPSTREAM_UNAVAILABLE,
                f"upstream gateway unavailable at {self.cfg.upstream_url}",
                {"method": method, "errno": e.errno, "os_error": str(e)},
            ) from e

    def _router_health(self, *, include_upstream: bool) -> dict[str, Any]:
        # Drain intent wakes for observability (non-authoritative).
        drained = 0
        if self._intent_ring is not None:
            try:
                from deribit_mm.oe_router import intent_ring as ir

                batch = ir.poll_intents(max_n=256)
                drained = len(batch)
            except Exception:
                drained = 0
        out: dict[str, Any] = {
            "ok": True,
            "router": "deribit-oe-router",
            "listen_url": self.cfg.listen_url,
            "upstream_url": self.cfg.upstream_url,
            "uptime_s": round(time.monotonic() - self._started_mono, 3),
            "risk": self.risk.snapshot(),
            "intent_ring_drained": drained,
        }
        try:
            from deribit_mm.oe_router import intent_ring as ir

            snap = ir.ring_snapshot()
            if snap is not None:
                out["intent_ring"] = snap
        except Exception:
            pass
        if include_upstream:
            try:
                with self._up_lock:
                    up = self.upstream.health()
                out["upstream"] = up
                out["ok"] = bool(up.get("ok") or up.get("connected"))
                out["connected"] = out["ok"]
                out["live_orders"] = bool(up.get("live_orders"))
            except Exception as e:
                out["ok"] = False
                out["connected"] = False
                out["upstream_error"] = str(e)
        return out

    def _handle_client(self, conn: socket.socket) -> None:
        conn.settimeout(120.0)
        reader = LineReader(conn)
        session: dict[str, Any] = {}
        try:
            while not self._stop.is_set():
                try:
                    line = reader.readline(timeout=120.0)
                except TimeoutError:
                    continue
                except OSError as e:
                    if _is_client_disconnect(e):
                        break
                    raise
                if not line:
                    break
                try:
                    self._serve_line(conn, line, session)
                except OSError as e:
                    if _is_client_disconnect(e):
                        break
                    raise
        except Exception:
            log.exception("oe-router client handler crashed")
        finally:
            self._on_disconnect(session)
            try:
                conn.close()
            except OSError:
                pass

    def _serve_line(
        self, conn: socket.socket, line: bytes, session: dict[str, Any]
    ) -> None:
        req_id: Any = None
        try:
            obj = parse_message(line.strip())
            if "method" in obj and "id" not in obj:
                return
            req = parse_request(obj)
            req_id = req.id
            result = self.handle_request(req.method, req.params, session=session)
            conn.sendall(encode_result(req_id, result))
        except RpcError as e:
            conn.sendall(encode_error(req_id, e.code, e.message, e.data))
        except OSError as e:
            if _is_client_disconnect(e):
                raise
            log.exception("oe-router request failed")
            try:
                conn.sendall(encode_error(req_id, -32000, str(e)))
            except OSError as send_err:
                if _is_client_disconnect(send_err):
                    raise
        except Exception as e:
            log.exception("oe-router request failed")
            try:
                conn.sendall(encode_error(req_id, -32000, str(e)))
            except OSError as send_err:
                if _is_client_disconnect(send_err):
                    raise

    def _on_disconnect(self, session: dict[str, Any]) -> None:
        sid = session.get("strategy_id")
        if not isinstance(sid, str) or not sid:
            return
        live = bool(session.get("live_orders"))
        order_ids = self.risk.pop_session_orders(sid)
        if not self.cfg.cancel_on_stop:
            log.info(
                "cancel_on_stop skipped (disabled) strategy=%s live=%s orders=%d",
                sid,
                live,
                len(order_ids),
            )
            return
        if not live:
            log.info(
                "cancel_on_stop dry strategy=%s tracked_orders=%d",
                sid,
                len(order_ids),
            )
            return
        # Live only: cancel tracked ids — never book-wide cancel_all on shared gateway.
        for oid in order_ids:
            try:
                with self._up_lock:
                    self.upstream.cancel(order_id=oid)
                log.info("cancel_on_stop strategy=%s order_id=%s", sid, oid)
            except Exception:
                log.warning(
                    "cancel_on_stop failed strategy=%s order_id=%s",
                    sid,
                    oid,
                    exc_info=True,
                )
