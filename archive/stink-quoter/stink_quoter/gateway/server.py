"""Unix / TCP JSON-RPC gateway server process."""

from __future__ import annotations

import errno
import logging
import os
import signal
import socket
import threading
from pathlib import Path
from typing import Any

from stink_quoter.gateway.handlers import GatewayHandlers
from stink_quoter.gateway.rpc import (
    LineReader,
    RpcError,
    default_gateway_url,
    encode_error,
    encode_result,
    parse_message,
    parse_request,
    parse_url,
)

log = logging.getLogger("stink_quoter.gateway.server")

# Client went away mid-request (common during strategy/gateway restart).
_DISCONNECT_ERRNOS = frozenset(
    {
        errno.EPIPE,
        errno.ECONNRESET,
        errno.ECONNABORTED,
    }
)


def _is_client_disconnect(exc: BaseException) -> bool:
    if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
        return True
    return isinstance(exc, OSError) and exc.errno in _DISCONNECT_ERRNOS


class GatewayServer:
    def __init__(
        self,
        url: str | None = None,
        *,
        handlers: GatewayHandlers | None = None,
    ) -> None:
        self.url = url or default_gateway_url()
        self.handlers = handlers or GatewayHandlers(
            own_deadman=os.environ.get("STINK_GATEWAY_OWN_DEADMAN", "1").strip()
            not in ("0", "false", "False"),
            deadman_default_s=int(os.environ.get("STINK_FUTURES_DEADMAN_S", "90") or 90),
        )
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._unix_path: str | None = None

    def bind(self) -> None:
        kind, target = parse_url(self.url)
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
        sock.listen(16)
        sock.settimeout(1.0)
        self._sock = sock
        log.info("gateway listening on %s", self.url)

    def serve_forever(self) -> None:
        if self._sock is None:
            self.bind()
        assert self._sock is not None
        self.handlers.start_background()
        try:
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
                    name="gw-client",
                    daemon=True,
                )
                t.start()
                self._threads.append(t)
                self._threads = [x for x in self._threads if x.is_alive()][-64:]
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop.set()
        self.handlers.shutdown()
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
        log.info("gateway stopped")

    def _handle_client(self, conn: socket.socket) -> None:
        conn.settimeout(120.0)
        reader = LineReader(conn)
        try:
            while not self._stop.is_set():
                try:
                    line = reader.readline(timeout=120.0)
                except TimeoutError:
                    continue
                except OSError as e:
                    if _is_client_disconnect(e):
                        log.debug("client disconnected during read: %s", e)
                        break
                    raise
                if not line:
                    break
                try:
                    self._serve_line(conn, line)
                except OSError as e:
                    if _is_client_disconnect(e):
                        log.debug("client disconnected during response: %s", e)
                        break
                    raise
        except Exception:
            log.exception("client handler crashed")
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _serve_line(self, conn: socket.socket, line: bytes) -> None:
        req_id: Any = None
        try:
            obj = parse_message(line.strip())
            # notifications without id — ignore for now
            if "method" in obj and "id" not in obj:
                return
            req = parse_request(obj)
            req_id = req.id
            result = self.handlers.dispatch(req.method, req.params)
            conn.sendall(encode_result(req_id, result))
        except RpcError as e:
            # May raise disconnect OSError — caller treats as normal hangup.
            conn.sendall(encode_error(req_id, e.code, e.message, e.data))
        except OSError as e:
            if _is_client_disconnect(e):
                # Do not log as request failure / try encode_error on a dead socket.
                raise
            log.exception("request failed")
            try:
                conn.sendall(encode_error(req_id, -32000, str(e)))
            except OSError as send_err:
                if _is_client_disconnect(send_err):
                    raise
                raise
        except Exception as e:
            log.exception("request failed")
            try:
                conn.sendall(encode_error(req_id, -32000, str(e)))
            except OSError as send_err:
                if _is_client_disconnect(send_err):
                    raise
                raise


def install_signal_handlers(server: GatewayServer) -> None:
    def _stop(signum: int, _frame: Any) -> None:
        log.info("signal %s — stopping gateway", signum)
        server.stop()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)


__all__ = ["GatewayServer", "install_signal_handlers"]
