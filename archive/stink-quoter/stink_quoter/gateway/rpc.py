"""Boring line-delimited JSON-RPC 2.0 over a stream socket."""

from __future__ import annotations

import json
import socket
import threading
from dataclasses import dataclass
from typing import Any, BinaryIO


class RpcError(RuntimeError):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


@dataclass(frozen=True, slots=True)
class RpcRequest:
    id: int | str | None
    method: str
    params: dict[str, Any]


def encode_request(method: str, params: dict[str, Any] | None, req_id: int | str) -> bytes:
    msg = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
    return (json.dumps(msg, separators=(",", ":"), default=_json_default) + "\n").encode()


def encode_result(req_id: int | str | None, result: Any) -> bytes:
    msg = {"jsonrpc": "2.0", "id": req_id, "result": result}
    return (json.dumps(msg, separators=(",", ":"), default=_json_default) + "\n").encode()


def encode_error(req_id: int | str | None, code: int, message: str, data: Any = None) -> bytes:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    msg = {"jsonrpc": "2.0", "id": req_id, "error": err}
    return (json.dumps(msg, separators=(",", ":"), default=_json_default) + "\n").encode()


def encode_notification(method: str, params: dict[str, Any] | None = None) -> bytes:
    msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
    return (json.dumps(msg, separators=(",", ":"), default=_json_default) + "\n").encode()


def parse_message(raw: bytes | str) -> dict[str, Any]:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise RpcError(-32600, "Invalid Request: not an object")
    return obj


def parse_request(obj: dict[str, Any]) -> RpcRequest:
    method = obj.get("method")
    if not isinstance(method, str) or not method:
        raise RpcError(-32600, "Invalid Request: missing method")
    params = obj.get("params") or {}
    if isinstance(params, list):
        if len(params) == 1 and isinstance(params[0], dict):
            params = params[0]
        else:
            raise RpcError(-32602, "params must be an object")
    if not isinstance(params, dict):
        raise RpcError(-32602, "params must be an object")
    return RpcRequest(id=obj.get("id"), method=method, params=params)


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    return str(obj)


class LineReader:
    """Buffered readline for sockets / files."""

    def __init__(self, sock: socket.socket | BinaryIO, *, max_line: int = 8_000_000) -> None:
        self._sock = sock
        self._buf = bytearray()
        self._max = max_line
        self._lock = threading.Lock()

    def readline(self, *, timeout: float | None = None) -> bytes:
        with self._lock:
            while True:
                idx = self._buf.find(b"\n")
                if idx >= 0:
                    line = bytes(self._buf[: idx + 1])
                    del self._buf[: idx + 1]
                    return line
                if len(self._buf) > self._max:
                    raise RpcError(-32600, "line too long")
                chunk = self._recv(timeout=timeout)
                if not chunk:
                    if self._buf:
                        line = bytes(self._buf)
                        self._buf.clear()
                        return line
                    return b""
                self._buf.extend(chunk)

    def _recv(self, *, timeout: float | None) -> bytes:
        if isinstance(self._sock, socket.socket):
            if timeout is not None:
                self._sock.settimeout(timeout)
            try:
                return self._sock.recv(65536)
            except socket.timeout as e:
                raise TimeoutError("rpc read timeout") from e
        data = self._sock.read(65536)
        return data if isinstance(data, (bytes, bytearray)) else data.encode()


def parse_url(url: str) -> tuple[str, str | tuple[str, int]]:
    """Return (\"unix\", path) or (\"tcp\", (host, port))."""
    u = (url or "").strip()
    if not u:
        raise ValueError("empty gateway URL")
    if u.startswith("unix://"):
        path = u[len("unix://") :]
        if not path:
            raise ValueError("unix:// URL missing path")
        return "unix", path
    if u.startswith("tcp://"):
        rest = u[len("tcp://") :]
        host, _, port_s = rest.rpartition(":")
        if not host or not port_s:
            raise ValueError("tcp:// URL must be tcp://host:port")
        return "tcp", (host, int(port_s))
    # bare path → unix
    if u.startswith("/"):
        return "unix", u
    if ":" in u and not u.startswith("["):
        host, _, port_s = u.rpartition(":")
        return "tcp", (host, int(port_s))
    raise ValueError(f"unsupported gateway URL: {url!r}")


def connect(url: str, *, timeout: float = 10.0) -> socket.socket:
    kind, target = parse_url(url)
    if kind == "unix":
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        sock.connect(str(target))
        return sock
    host, port = target  # type: ignore[misc]
    sock = socket.create_connection((host, port), timeout=timeout)
    sock.settimeout(timeout)
    return sock


def default_gateway_url() -> str:
    import os
    from pathlib import Path

    env = os.environ.get("STINK_GATEWAY_URL", "").strip()
    if env:
        return env
    runtime = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if runtime:
        return f"unix://{runtime}/stink-quoter-gateway.sock"
    return f"unix://{Path('/tmp') / 'stink-quoter-gateway.sock'}"


__all__ = [
    "LineReader",
    "RpcError",
    "RpcRequest",
    "connect",
    "default_gateway_url",
    "encode_error",
    "encode_notification",
    "encode_request",
    "encode_result",
    "parse_message",
    "parse_request",
    "parse_url",
]
