"""Unix JSON-RPC tape bus (gateway-style line protocol)."""

from __future__ import annotations

import errno
import logging
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any, Callable

from deribit_mm.gateway.rpc import (
    LineReader,
    RpcError,
    encode_error,
    encode_result,
    parse_message,
    parse_request,
    parse_url,
)
from deribit_mm.tape.buffer import PrintBuffer

log = logging.getLogger("deribit_mm.tape.bus")

_DISCONNECT_ERRNOS = frozenset(
    {errno.EPIPE, errno.ECONNRESET, errno.ECONNABORTED}
)

DEFAULT_TAPE_URL = "unix:///tmp/deribit-mm-tape.sock"


def default_tape_url() -> str:
    return os.environ.get("DERIBIT_MM_TAPE_URL", DEFAULT_TAPE_URL)


def _is_client_disconnect(exc: BaseException) -> bool:
    if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
        return True
    return isinstance(exc, OSError) and exc.errno in _DISCONNECT_ERRNOS


class TapeBusServer:
    """Serve ``PrintBuffer`` over Unix JSON-RPC for strategy workers."""

    def __init__(
        self,
        buffer: PrintBuffer,
        url: str | None = None,
        *,
        meta: Callable[[], dict[str, Any]] | None = None,
        binance_buffer: Any | None = None,
    ) -> None:
        self.buffer = buffer
        self.url = url or default_tape_url()
        self._meta = meta
        self.binance_buffer = binance_buffer
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._unix_path: str | None = None
        self._started_mono = time.monotonic()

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
        sock.listen(32)
        sock.settimeout(1.0)
        self._sock = sock
        log.info("tape bus listening on %s", self.url)

    def serve_forever(self) -> None:
        if self._sock is None:
            self.bind()
        assert self._sock is not None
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
                target=self._serve_client,
                args=(conn,),
                name="tape-bus-client",
                daemon=True,
            )
            self._threads.append(t)
            t.start()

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

    def _serve_client(self, conn: socket.socket) -> None:
        reader = LineReader(conn)
        try:
            while not self._stop.is_set():
                try:
                    line = reader.readline(timeout=1.0)
                except TimeoutError:
                    continue
                if not line:
                    break
                try:
                    msg = parse_message(line)
                    req = parse_request(msg)
                    result = self._dispatch(req.method, req.params)
                    conn.sendall(encode_result(req.id, result))
                except RpcError as exc:
                    try:
                        conn.sendall(
                            encode_error(
                                msg.get("id") if isinstance(msg, dict) else None,
                                exc.code,
                                exc.message,
                                exc.data,
                            )
                        )
                    except OSError:
                        break
                except Exception as exc:  # noqa: BLE001
                    log.exception("tape bus handler failed")
                    try:
                        conn.sendall(
                            encode_error(
                                msg.get("id") if isinstance(msg, dict) else None,
                                -32603,
                                str(exc),
                            )
                        )
                    except OSError:
                        break
        except Exception as exc:  # noqa: BLE001
            if not _is_client_disconnect(exc):
                log.debug("tape client ended: %s", exc)
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _dispatch(self, method: str, params: dict[str, Any]) -> Any:
        if method in ("health", "ping"):
            meta = self._meta() if self._meta else {}
            out = {
                "ok": True,
                "seq": self.buffer.seq,
                "push_count": self.buffer.push_count,
                "dup_count": self.buffer.dup_count,
                "instruments": self.buffer.instruments(),
                "counts": self.buffer.snapshot_counts(),
                "uptime_s": time.monotonic() - self._started_mono,
                **meta,
            }
            if self.binance_buffer is not None:
                out.update(self.binance_buffer.meta())
                latest = self.binance_buffer.latest("BTCUSDT", max_age_s=1e9)
                out["binance_mid"] = latest.mid if latest is not None else None
            return out
        if method == "instruments":
            return self.buffer.instruments()
        if method in ("recent_prints", "prints"):
            name = str(params.get("instrument") or params.get("name") or "")
            if not name:
                raise RpcError(-32602, "instrument required")
            window_s = params.get("window_s")
            after_seq = int(params.get("after_seq") or params.get("since_seq") or 0)
            now = params.get("now")
            rows = self.buffer.recent(
                name,
                window_s=float(window_s) if window_s is not None else None,
                now=float(now) if now is not None else None,
                after_seq=after_seq,
            )
            return {
                "instrument": name,
                "prints": [p.to_dict() for p in rows],
                "max_seq": rows[-1].seq if rows else after_seq,
                "seq": self.buffer.seq,
            }
        if method == "drain":
            # Alias: only prints newer than after_seq (full window otherwise).
            return self._dispatch("recent_prints", params)
        if method in ("recent_binance_mid", "binance_mid"):
            if self.binance_buffer is None:
                return {
                    "ok": False,
                    "symbol": str(params.get("symbol") or "BTCUSDT"),
                    "mid": None,
                    "error": "binance mid not enabled on this tape",
                }
            symbol = str(params.get("symbol") or "BTCUSDT")
            max_age = params.get("max_age_s")
            row = self.binance_buffer.latest(
                symbol,
                max_age_s=float(max_age) if max_age is not None else None,
                now=float(params["now"]) if params.get("now") is not None else None,
            )
            if row is None:
                return {
                    "ok": False,
                    "symbol": symbol.upper(),
                    "mid": None,
                    "stale": True,
                }
            out = row.to_dict()
            out["ok"] = True
            out["stale"] = False
            return out
        raise RpcError(-32601, f"method not found: {method}")
