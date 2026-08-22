"""Strategy-side tape client (Unix JSON-RPC)."""

from __future__ import annotations

import errno
import logging
import os
import threading
import time
from typing import Any

from deribit_mm.gateway.rpc import LineReader, RpcError, connect, encode_request, parse_message
from deribit_mm.tape.bus import DEFAULT_TAPE_URL, default_tape_url
from deribit_mm.tape.models import PrintEvent

log = logging.getLogger("deribit_mm.tape.client")

_TRANSIENT = frozenset({errno.ENOENT, errno.ECONNREFUSED, errno.ECONNRESET})


def tape_enabled() -> bool:
    """True when a tape URL is configured (paper Cartea / tox path)."""
    raw = os.environ.get("DERIBIT_MM_TAPE_URL", "").strip()
    if raw:
        return True
    # Explicit opt-in without URL → default sock (tape service must be up).
    flag = os.environ.get("DERIBIT_MM_TAPE", "0").strip().lower()
    return flag in ("1", "true", "yes", "on")


class TapeClient:
    """Synchronous client used by strategy runners."""

    def __init__(self, url: str | None = None, *, timeout: float = 5.0) -> None:
        self.url = url or default_tape_url()
        self.timeout = timeout
        self._sock = None
        self._reader: LineReader | None = None
        self._lock = threading.Lock()
        self._next_id = 1
        self._cursors: dict[str, int] = {}
        self._connect()

    def _connect(self) -> None:
        self._sock = connect(self.url, timeout=min(5.0, self.timeout))
        self._reader = LineReader(self._sock)
        log.info("connected to tape bus %s", self.url)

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
            for attempt in range(3):
                try:
                    if self._sock is None or self._reader is None:
                        self._connect()
                    assert self._sock is not None and self._reader is not None
                    req_id = self._next_id
                    self._next_id += 1
                    self._sock.sendall(encode_request(method, params or {}, req_id))
                    line = self._reader.readline(timeout=self.timeout)
                    if line is None:
                        raise ConnectionError("tape bus closed")
                    msg = parse_message(line)
                    if msg.get("error"):
                        err = msg["error"]
                        raise RpcError(
                            int(err.get("code") or -32000),
                            str(err.get("message") or "tape error"),
                            err.get("data"),
                        )
                    return msg.get("result")
                except OSError as exc:
                    if exc.errno not in _TRANSIENT and attempt >= 2:
                        raise
                    log.warning("tape call retry method=%s err=%s", method, exc)
                    try:
                        if self._sock is not None:
                            self._sock.close()
                    except OSError:
                        pass
                    self._sock = None
                    self._reader = None
                    time.sleep(0.2 * (attempt + 1))
            raise ConnectionError(f"tape call failed method={method}")

    def health(self) -> dict[str, Any]:
        out = self.call("health")
        return out if isinstance(out, dict) else {"ok": False}

    def recent_prints(
        self,
        instrument: str,
        *,
        window_s: float | None = None,
        after_seq: int | None = None,
        advance_cursor: bool = True,
    ) -> list[PrintEvent]:
        """Fetch prints; by default only those newer than the last cursor."""
        name = str(instrument)
        cursor = self._cursors.get(name, 0) if after_seq is None else int(after_seq)
        params: dict[str, Any] = {"instrument": name, "after_seq": cursor}
        if window_s is not None:
            params["window_s"] = float(window_s)
        result = self.call("recent_prints", params)
        if not isinstance(result, dict):
            return []
        rows = result.get("prints") or []
        out: list[PrintEvent] = []
        max_seq = cursor
        for row in rows:
            if not isinstance(row, dict):
                continue
            ev = PrintEvent.from_mapping(row)
            if ev is None:
                continue
            out.append(ev)
            if ev.seq > max_seq:
                max_seq = ev.seq
        if advance_cursor and max_seq > cursor:
            self._cursors[name] = max_seq
        return out

    def recent_window(
        self,
        instrument: str,
        *,
        window_s: float | None = None,
    ) -> list[PrintEvent]:
        """Full TTL window (no cursor) — for toxicity-style evaluators."""
        params: dict[str, Any] = {"instrument": str(instrument), "after_seq": 0}
        if window_s is not None:
            params["window_s"] = float(window_s)
        result = self.call("recent_prints", params)
        if not isinstance(result, dict):
            return []
        out: list[PrintEvent] = []
        for row in result.get("prints") or []:
            if isinstance(row, dict):
                ev = PrintEvent.from_mapping(row)
                if ev is not None:
                    out.append(ev)
        return out



    def binance_mid(
        self,
        symbol: str = "BTCUSDT",
        *,
        max_age_s: float | None = None,
    ) -> dict[str, Any] | None:
        """Latest Binance USDM mid from the tape bus (or None if stale/missing)."""
        params: dict[str, Any] = {"symbol": str(symbol)}
        if max_age_s is not None:
            params["max_age_s"] = float(max_age_s)
        try:
            result = self.call("recent_binance_mid", params)
        except Exception:
            log.debug("binance_mid rpc failed", exc_info=True)
            return None
        if not isinstance(result, dict) or not result.get("ok"):
            return None
        mid = result.get("mid")
        if mid is None:
            return None
        try:
            if not (float(mid) > 0.0):
                return None
        except (TypeError, ValueError):
            return None
        return result


__all__ = [
    "DEFAULT_TAPE_URL",
    "TapeClient",
    "default_tape_url",
    "tape_enabled",
]
