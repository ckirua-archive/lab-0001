"""Gateway SHM notify consumer — prefer Agent-S binder, else seq stub.

Consumes C++ notify ABI only (no TLS/SHM publisher changes). When
``deribit_mm.shm_binder`` is present it is used; otherwise attach to the
Phase-1 seq SHM (``/deribit_gateway_notify``) and poll for wakes.
"""

from __future__ import annotations

import ctypes
import logging
import mmap
import os
import time
from typing import Any

log = logging.getLogger("deribit_mm.gateway.shm_notify")

# C++ stub kinds (deribit_ws.cpp) — binder may also emit string kinds.
_KIND_MAP = {
    1: "book",
    2: "ticker",
    3: "order",
    4: "fill",
}

_SEQ_SHM_NAME = "deribit_gateway_notify"
_NOTIFY_OPEN = False
_seq_mm: mmap.mmap | None = None
_seq_fd: int | None = None
_last_seq: int = 0
_binder: Any = None
_attach_attempted = False


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def notify_enabled() -> bool:
    """True when SHM notify is requested (default on for C++ gateway path)."""
    return _env_bool("DERIBIT_GATEWAY_SHM_NOTIFY", True) or _env_bool(
        "DERIBIT_GATEWAY_SHM", False
    )


def _try_binder() -> Any | None:
    global _binder
    if _binder is not None:
        return _binder if _binder is not False else None
    try:
        from deribit_mm import shm_binder as mod  # type: ignore[attr-defined]

        _binder = mod
        return mod
    except ImportError:
        pass
    try:
        from deribit_mm.gateway import shm_binder as mod  # type: ignore[attr-defined]

        _binder = mod
        return mod
    except ImportError:
        _binder = False
        return None


def _posix_name(name: str) -> str:
    n = name.strip() or _SEQ_SHM_NAME
    return n if n.startswith("/") else f"/{n}"


def open_notify_client() -> bool:
    """Attach to notify ring / seq SHM when enabled."""
    global _NOTIFY_OPEN, _seq_mm, _seq_fd, _last_seq, _attach_attempted
    if not notify_enabled():
        return False

    binder = _try_binder()
    if binder is not None and hasattr(binder, "open_notify_client"):
        ok = bool(binder.open_notify_client())
        _NOTIFY_OPEN = ok
        _attach_attempted = True
        return ok

    if _NOTIFY_OPEN and _seq_mm is not None:
        return True
    if _attach_attempted and not _NOTIFY_OPEN:
        return False

    _attach_attempted = True
    name = _posix_name(
        os.environ.get("DERIBIT_GATEWAY_SHM_NOTIFY_NAME", _SEQ_SHM_NAME)
    )
    try:
        libc = ctypes.CDLL("librt.so.1", use_errno=True)
        libc.shm_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint]
        libc.shm_open.restype = ctypes.c_int
        fd = libc.shm_open(name.encode(), os.O_RDONLY, 0o660)
        if fd < 0:
            raise OSError(ctypes.get_errno(), f"shm_open({name})")
        mm = mmap.mmap(fd, 8, mmap.MAP_SHARED, mmap.PROT_READ)
        _last_seq = int.from_bytes(mm[:8], "little", signed=False)
        _seq_fd = fd
        _seq_mm = mm
        _NOTIFY_OPEN = True
        log.info("shm notify seq attached name=%s seq=%d", name, _last_seq)
        return True
    except OSError as e:
        log.debug("shm notify seq attach failed: %s", e)
        _NOTIFY_OPEN = False
        return False


def close_notify_client() -> None:
    global _NOTIFY_OPEN, _seq_mm, _seq_fd, _last_seq, _attach_attempted
    binder = _try_binder()
    if binder is not None and hasattr(binder, "close_notify_client"):
        binder.close_notify_client()
    if _seq_mm is not None:
        try:
            _seq_mm.close()
        except BufferError:
            pass
        _seq_mm = None
    if _seq_fd is not None:
        try:
            os.close(_seq_fd)
        except OSError:
            pass
        _seq_fd = None
    _last_seq = 0
    _NOTIFY_OPEN = False
    _attach_attempted = False


def notify_ring_available() -> bool:
    if not notify_enabled():
        return False
    binder = _try_binder()
    if binder is not None and hasattr(binder, "notify_ring_available"):
        return bool(binder.notify_ring_available())
    if not _NOTIFY_OPEN:
        open_notify_client()
    return bool(_NOTIFY_OPEN and _seq_mm is not None)


def _read_seq() -> int:
    assert _seq_mm is not None
    return int.from_bytes(_seq_mm[:8], "little", signed=False)


def poll_notifications(*, max_n: int = 64) -> list[dict[str, Any]]:
    """Drain wake hints. Seq stub returns a single ticker event on bump."""
    del max_n  # seq stub yields at most one synthetic event
    binder = _try_binder()
    if binder is not None and hasattr(binder, "poll_notifications"):
        if not _NOTIFY_OPEN and notify_enabled():
            open_notify_client()
        return list(binder.poll_notifications(max_n=64))

    global _last_seq
    if not _NOTIFY_OPEN and notify_enabled():
        open_notify_client()
    if _seq_mm is None:
        return []
    seq = _read_seq()
    if seq == _last_seq:
        return []
    _last_seq = seq
    # Stub has no packed kind — treat as ticker wake (BBO/book path).
    return [{"kind": "ticker", "seq": seq}]


def drain_notifications(*, max_burst: int = 256) -> list[dict[str, Any]]:
    binder = _try_binder()
    if binder is not None and hasattr(binder, "drain_notifications"):
        if not _NOTIFY_OPEN and notify_enabled():
            open_notify_client()
        return list(binder.drain_notifications(max_burst=max_burst))

    out: list[dict[str, Any]] = []
    cap = max(1, int(max_burst))
    while len(out) < cap:
        batch = poll_notifications(max_n=min(64, cap - len(out)))
        if not batch:
            break
        out.extend(batch)
    return out


def wait_notifications(*, timeout_ms: int = 50) -> bool:
    """Block up to timeout for a seq bump / binder wake."""
    binder = _try_binder()
    if binder is not None and hasattr(binder, "wait_notifications"):
        if not _NOTIFY_OPEN and notify_enabled():
            open_notify_client()
        return bool(binder.wait_notifications(timeout_ms=timeout_ms))

    if not _NOTIFY_OPEN and notify_enabled():
        open_notify_client()
    if _seq_mm is None:
        return False
    deadline = time.monotonic() + max(0.0, timeout_ms / 1000.0)
    while time.monotonic() < deadline:
        if _read_seq() != _last_seq:
            return True
        time.sleep(0.001)
    return _read_seq() != _last_seq


def wait_cycle_notifications(*, remain: float) -> bool:
    """Clear stale hints, wait up to *remain*, drain on wake. True if woken.

    Caller should ``drain_notifications()`` before and after for classification.
    """
    binder = _try_binder()
    if binder is not None and hasattr(binder, "wait_cycle_notifications"):
        if not _NOTIFY_OPEN and notify_enabled():
            open_notify_client()
        return bool(binder.wait_cycle_notifications(remain=remain))

    if remain <= 0:
        return False
    if not notify_ring_available():
        time.sleep(remain)
        return False
    # Drop anything already observed so we block for a fresh wake.
    drain_notifications()
    deadline = time.monotonic() + remain
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            break
        chunk_ms = max(1, int(min(0.05, left) * 1000))
        if wait_notifications(timeout_ms=chunk_ms):
            drain_notifications()
            return True
    return False


def classify_kind(ev: dict[str, Any]) -> str:
    kind = ev.get("kind", "ticker")
    if isinstance(kind, int):
        return _KIND_MAP.get(kind, "ticker")
    return str(kind).lower() or "ticker"


__all__ = [
    "classify_kind",
    "close_notify_client",
    "drain_notifications",
    "notify_enabled",
    "notify_ring_available",
    "open_notify_client",
    "poll_notifications",
    "wait_cycle_notifications",
    "wait_notifications",
]
