"""Thin ctypes binder to gateway-cpp ``libstink_gateway_shm.so`` (shm+SBE hot path).

Policy (Phase 6)
----------------
* ``STINK_GATEWAY_SHM`` unset / empty → **auto**: attach when the ``.so`` is
  found and gateway rings exist; otherwise JSON-RPC only.
* ``STINK_GATEWAY_SHM=1`` (true/yes/on) → prefer shm; warn if lib/rings missing.
* ``STINK_GATEWAY_SHM=0`` (false/no/off) → force JSON-RPC (opt-out).

Gateway must publish rings with ``STINK_GATEWAY_SHM=1``. Hot reads
(ping / OO / balance / fills_since) go through this binder; cold methods stay
on Unix JSON-RPC.

Looks for the shared library under ``gateway-cpp/build/`` relative to the repo,
or ``STINK_GATEWAY_SHM_LIB`` absolute path.

Cross-process note: request/response rings are SPSC. Spot + futures live share
them under a POSIX flock (``STINK_GATEWAY_SHM_LOCK``) so concurrent strategies
serialize hot RPCs instead of corrupting the ring.
"""

from __future__ import annotations

import ctypes
import fcntl
import json
import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Literal

log = logging.getLogger("stink_quoter.gateway.shm_binder")

_LIB: ctypes.CDLL | None = None
_OPEN = False
_NOTIFY_OPEN = False
_MD_OPEN = False
_LOCK_FD: int | None = None

ShmPolicy = Literal["auto", "on", "off"]


def _candidate_libs() -> list[Path]:
    env = os.environ.get("STINK_GATEWAY_SHM_LIB", "").strip()
    out: list[Path] = []
    if env:
        out.append(Path(env))
    here = Path(__file__).resolve()
    # stink_quoter/gateway/shm_binder.py -> repo root
    repo = here.parents[2]
    out.append(repo / "gateway-cpp" / "build" / "libstink_gateway_shm.so")
    out.append(Path("/usr/local/lib/libstink_gateway_shm.so"))
    return out


def lib_present() -> bool:
    """True when ``libstink_gateway_shm.so`` is discoverable on disk."""
    return any(p.is_file() for p in _candidate_libs())


def shm_policy() -> ShmPolicy:
    """Parse ``STINK_GATEWAY_SHM`` → auto | on | off."""
    v = os.environ.get("STINK_GATEWAY_SHM", "").strip().lower()
    if not v:
        return "auto"
    if v in ("0", "false", "no", "off"):
        return "off"
    if v in ("1", "true", "yes", "on"):
        return "on"
    log.warning("STINK_GATEWAY_SHM=%r unrecognized; treating as auto", v)
    return "auto"


def shm_enabled() -> bool:
    """Whether the binder should *attempt* shm attach (not whether rings are up).

    Backward-compatible name: True for ``on`` and for ``auto`` when the ``.so``
    is present. Explicit ``off`` is always False.
    """
    policy = shm_policy()
    if policy == "off":
        return False
    if policy == "on":
        return True
    return lib_present()


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    last_err: Exception | None = None
    for path in _candidate_libs():
        if not path.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(path))
            lib.stink_shm_last_error.restype = ctypes.c_char_p
            lib.stink_shm_open.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_uint,
                ctypes.c_uint,
            ]
            lib.stink_shm_open.restype = ctypes.c_int
            lib.stink_shm_close.argtypes = []
            lib.stink_shm_ping.argtypes = [
                ctypes.c_ulonglong,
                ctypes.POINTER(ctypes.c_ulonglong),
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.stink_shm_ping.restype = ctypes.c_int
            for name in (
                "stink_shm_spot_balance_json",
                "stink_shm_futures_open_orders_json",
                "stink_shm_spot_open_orders_json",
            ):
                fn = getattr(lib, name)
                fn.argtypes = [ctypes.c_char_p, ctypes.c_uint]
                fn.restype = ctypes.c_int
            for name in (
                "stink_shm_futures_fills_since_json",
                "stink_shm_spot_fills_since_json",
            ):
                fn = getattr(lib, name)
                fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
                fn.restype = ctypes.c_int
            lib.stink_shm_notify_open.argtypes = [ctypes.c_char_p]
            lib.stink_shm_notify_open.restype = ctypes.c_int
            lib.stink_shm_notify_close.argtypes = []
            lib.stink_shm_notify_attached.argtypes = []
            lib.stink_shm_notify_attached.restype = ctypes.c_int
            lib.stink_shm_notify_poll_json.argtypes = [
                ctypes.c_char_p,
                ctypes.c_uint,
                ctypes.c_uint,
            ]
            lib.stink_shm_notify_poll_json.restype = ctypes.c_int
            lib.stink_shm_notify_wait.argtypes = [ctypes.c_int]
            lib.stink_shm_notify_wait.restype = ctypes.c_int
            for name, argtypes, restype in (
                ("stink_shm_md_open", [ctypes.c_char_p], ctypes.c_int),
                ("stink_shm_md_close", [], None),
                ("stink_shm_md_attached", [], ctypes.c_int),
                (
                    "stink_shm_md_poll_json",
                    [ctypes.c_char_p, ctypes.c_uint, ctypes.c_uint],
                    ctypes.c_int,
                ),
            ):
                try:
                    fn = getattr(lib, name)
                except AttributeError:
                    continue
                if argtypes:
                    fn.argtypes = argtypes
                if restype is not None:
                    fn.restype = restype
            _LIB = lib
            log.info("loaded shm binder %s", path)
            return lib
        except OSError as e:
            last_err = e
    raise RuntimeError(f"libstink_gateway_shm.so not found ({last_err})")


def _notify_enabled() -> bool:
    v = os.environ.get("STINK_GATEWAY_SHM_NOTIFY", "").strip().lower()
    return v in ("1", "true", "yes", "on")


def _md_via_gateway() -> bool:
    v = os.environ.get("STINK_MD_VIA_GATEWAY", "").strip().lower()
    return v in ("1", "true", "yes", "on")


def _md_shadow() -> bool:
    v = os.environ.get("STINK_MD_SHADOW", "").strip().lower()
    return v in ("1", "true", "yes", "on")


def _md_attach_allowed() -> bool:
    """Attach to gateway MD shm when prod MD flip or shadow compare is enabled."""
    return _md_via_gateway() or _md_shadow()


def notify_drain_aggressive() -> bool:
    """Burst-drain notify ring in live runners when armed/holding.

    Default **on** when ``STINK_GATEWAY_SHM_NOTIFY=1``; set
    ``STINK_GATEWAY_NOTIFY_DRAIN_AGGRESSIVE=0`` to disable shorter wait slices
    and post-timeout drains.
    """
    v = os.environ.get("STINK_GATEWAY_NOTIFY_DRAIN_AGGRESSIVE", "").strip().lower()
    if v in ("0", "false", "no", "off"):
        return False
    if v in ("1", "true", "yes", "on"):
        return True
    return _notify_enabled()


def open_notify_client() -> bool:
    """Attach to the per-strategy notify ring when ``STINK_GATEWAY_SHM_NOTIFY=1``."""
    global _NOTIFY_OPEN
    if not _notify_enabled():
        return False
    try:
        lib = _load_lib()
    except RuntimeError as e:
        log.debug("notify binder unavailable: %s", e)
        return False
    name = os.environ.get("STINK_GATEWAY_SHM_NOTIFY_NAME", "stink_gateway_notify").encode()
    if lib.stink_shm_notify_open(name) != 0:
        log.debug("notify open failed: %s", _err(lib))
        _NOTIFY_OPEN = False
        return False
    _NOTIFY_OPEN = True
    log.info("shm notify attached name=%s", name.decode())
    return True


def close_notify_client() -> None:
    global _NOTIFY_OPEN
    if _LIB is not None:
        _LIB.stink_shm_notify_close()
    _NOTIFY_OPEN = False


def _err(lib: ctypes.CDLL) -> str:
    raw = lib.stink_shm_last_error()
    return raw.decode() if raw else "unknown shm error"


def _lock_path() -> Path:
    env = os.environ.get("STINK_GATEWAY_SHM_LOCK", "").strip()
    if env:
        return Path(env)
    runtime = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if runtime:
        return Path(runtime) / "stink_gateway_shm.lock"
    return Path("/tmp") / f"stink_gateway_shm.{os.getuid()}.lock"


def _ensure_lock_fd() -> int:
    global _LOCK_FD
    if _LOCK_FD is not None:
        return _LOCK_FD
    path = _lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    _LOCK_FD = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o600)
    return _LOCK_FD


@contextmanager
def _ipc_lock() -> Iterator[None]:
    """Serialize shm RPCs across spot + futures strategy processes."""
    fd = _ensure_lock_fd()
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)


def open_client() -> bool:
    """Attach to gateway shm rings. Returns False if unavailable / opted out."""
    global _OPEN
    policy = shm_policy()
    if policy == "off":
        return False
    if policy == "auto" and not lib_present():
        log.debug("shm auto: lib not present; JSON-RPC only")
        return False
    try:
        lib = _load_lib()
    except RuntimeError as e:
        if policy == "on":
            log.warning("shm binder unavailable: %s", e)
        else:
            log.debug("shm binder unavailable: %s", e)
        return False
    req = os.environ.get("STINK_GATEWAY_SHM_REQ", "stink_gateway_req").encode()
    resp = os.environ.get("STINK_GATEWAY_SHM_RESP", "stink_gateway_resp").encode()
    slots = int(os.environ.get("STINK_GATEWAY_SHM_SLOTS", "64"))
    slot_size = int(os.environ.get("STINK_GATEWAY_SHM_SLOT_SIZE", "8192"))
    with _ipc_lock():
        if lib.stink_shm_open(req, resp, slots, slot_size) != 0:
            msg = _err(lib)
            if policy == "on":
                log.warning("shm open failed: %s", msg)
            else:
                log.debug("shm open failed (auto): %s", msg)
            return False
    _OPEN = True
    log.info("shm client attached policy=%s", policy)
    open_notify_client()
    return True


def close_client() -> None:
    global _OPEN
    close_notify_client()
    close_md_client()
    if _LIB is not None:
        with _ipc_lock():
            _LIB.stink_shm_close()
    _OPEN = False


def _buf(cap: int = 1 << 20) -> ctypes.Array[ctypes.c_char]:
    return (ctypes.c_char * cap)()


def ping(timestamp_ns: int = 0) -> dict[str, Any] | None:
    if not _OPEN:
        return None
    lib = _load_lib()
    out_ts = ctypes.c_ulonglong(0)
    out_ok = ctypes.c_int(0)
    with _ipc_lock():
        if lib.stink_shm_ping(timestamp_ns, ctypes.byref(out_ts), ctypes.byref(out_ok)) != 0:
            log.debug("shm ping failed: %s", _err(lib))
            return None
    return {"ok": bool(out_ok.value), "ts_ns": int(out_ts.value)}


def spot_balance() -> dict[str, float] | None:
    if not _OPEN:
        return None
    lib = _load_lib()
    buf = _buf()
    with _ipc_lock():
        if lib.stink_shm_spot_balance_json(buf, len(buf)) != 0:
            log.debug("shm spot.balance failed: %s", _err(lib))
            return None
    raw = json.loads(buf.value.decode())
    return {str(k): float(v) for k, v in raw.items()}


def futures_open_orders() -> list[dict[str, Any]] | None:
    if not _OPEN:
        return None
    lib = _load_lib()
    buf = _buf()
    with _ipc_lock():
        if lib.stink_shm_futures_open_orders_json(buf, len(buf)) < 0:
            log.debug("shm futures.open_orders failed: %s", _err(lib))
            return None
    return list(json.loads(buf.value.decode()))


def spot_open_orders() -> dict[str, dict[str, Any]] | None:
    if not _OPEN:
        return None
    lib = _load_lib()
    buf = _buf()
    with _ipc_lock():
        if lib.stink_shm_spot_open_orders_json(buf, len(buf)) < 0:
            log.debug("shm spot.open_orders failed: %s", _err(lib))
            return None
    return dict(json.loads(buf.value.decode()))


def futures_fills_since(cursor: int | None = None) -> dict[str, Any] | None:
    if not _OPEN:
        return None
    lib = _load_lib()
    buf = _buf()
    with _ipc_lock():
        if lib.stink_shm_futures_fills_since_json(int(cursor or 0), buf, len(buf)) != 0:
            log.debug("shm futures.fills_since failed: %s", _err(lib))
            return None
    return dict(json.loads(buf.value.decode()))


def spot_fills_since(cursor: int | None = None) -> dict[str, Any] | None:
    if not _OPEN:
        return None
    lib = _load_lib()
    buf = _buf()
    with _ipc_lock():
        if lib.stink_shm_spot_fills_since_json(int(cursor or 0), buf, len(buf)) != 0:
            log.debug("shm spot.fills_since failed: %s", _err(lib))
            return None
    return dict(json.loads(buf.value.decode()))


def poll_notifications(*, max_n: int = 64) -> list[dict[str, Any]]:
    """Drain gateway→strategy notify events (fill / OO / balance).

    Wake hints only — follow with ``fills_since`` / ``open_orders`` for state.
    Returns ``[]`` when notify is off or the ring is not attached.
    """
    if not _NOTIFY_OPEN and _notify_enabled():
        open_notify_client()
    if not _NOTIFY_OPEN:
        return []
    try:
        lib = _load_lib()
    except RuntimeError:
        return []
    buf = _buf(1 << 16)
    n = lib.stink_shm_notify_poll_json(buf, len(buf), int(max_n))
    if n < 0:
        log.debug("notify poll failed: %s", _err(lib))
        return []
    try:
        return list(json.loads(buf.value.decode()))
    except json.JSONDecodeError:
        return []


def drain_notifications(*, max_burst: int = 256) -> list[dict[str, Any]]:
    """Burst-drain notify events until the ring is empty or *max_burst* reached."""
    if not _NOTIFY_OPEN and _notify_enabled():
        open_notify_client()
    if not _NOTIFY_OPEN:
        return []
    out: list[dict[str, Any]] = []
    cap = max(1, int(max_burst))
    while len(out) < cap:
        batch = poll_notifications(max_n=min(64, cap - len(out)))
        if not batch:
            break
        out.extend(batch)
    return out


def _notify_wait_chunk_s(*, armed: bool, holding: bool) -> float:
    if notify_drain_aggressive() and (armed or holding):
        return 0.005
    return 0.05


def wait_cycle_notifications(
    *,
    remain: float,
    armed: bool = False,
    holding: bool = False,
    ws: Any = None,
    ws_ok: bool = False,
) -> bool:
    """Drain pending hints, futex-wait up to *remain*, drain again on wake.

    Returns True when notify or WS wake cut the wait short.
    """
    if remain <= 0:
        return False
    if not notify_ring_available():
        if ws_ok and ws is not None:
            return bool(ws.wait(remain))
        time.sleep(remain)
        return False

    drain_notifications()
    deadline = time.monotonic() + remain
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            break
        chunk = min(_notify_wait_chunk_s(armed=armed, holding=holding), left)
        if wait_notifications(timeout_ms=max(1, int(chunk * 1000))):
            drain_notifications()
            return True
        if notify_drain_aggressive() and (armed or holding):
            if drain_notifications():
                return True
        if ws_ok and ws is not None and ws.wait(chunk):
            return True
    return False


def wait_notifications(*, timeout_ms: int = 50) -> bool:
    """Futex-wait for a notify slot. Returns True if the ring may have data."""
    if not _NOTIFY_OPEN and _notify_enabled():
        open_notify_client()
    if not _NOTIFY_OPEN:
        return False
    try:
        lib = _load_lib()
    except RuntimeError:
        return False
    rc = lib.stink_shm_notify_wait(int(timeout_ms))
    return rc == 1


def open_md_client() -> bool:
    """Attach to gateway MD shm ring when MD flip or shadow compare is enabled."""
    global _MD_OPEN
    if not _md_attach_allowed():
        return False
    try:
        lib = _load_lib()
    except RuntimeError as e:
        log.debug("md binder unavailable: %s", e)
        return False
    if not hasattr(lib, "stink_shm_md_open"):
        log.debug("md shm symbols missing in libstink_gateway_shm.so")
        return False
    name = os.environ.get(
        "STINK_GATEWAY_MD_RING_NAME",
        os.environ.get("STINK_GATEWAY_MD_SHM_NAME", "stink_gateway_md"),
    ).encode()
    if lib.stink_shm_md_open(name) != 0:
        log.debug("md open failed: %s", _err(lib))
        _MD_OPEN = False
        return False
    _MD_OPEN = True
    log.info("shm md attached name=%s", name.decode())
    return True


def close_md_client() -> None:
    global _MD_OPEN
    if _LIB is not None and hasattr(_LIB, "stink_shm_md_close"):
        _LIB.stink_shm_md_close()
    _MD_OPEN = False


def poll_md_ticks(*, max_n: int = 64) -> list[dict[str, Any]]:
    """Drain gateway MD ticker snapshots from shm (Phase 13)."""
    if not _MD_OPEN and _md_attach_allowed():
        open_md_client()
    if not _MD_OPEN:
        return []
    try:
        lib = _load_lib()
    except RuntimeError:
        return []
    if not hasattr(lib, "stink_shm_md_poll_json"):
        return []
    buf = _buf(1 << 20)
    n = lib.stink_shm_md_poll_json(buf, len(buf), int(max_n))
    if n < 0:
        log.debug("md poll failed: %s", _err(lib))
        return []
    try:
        return list(json.loads(buf.value.decode()))
    except json.JSONDecodeError:
        return []


def notify_ring_available() -> bool:
    """True when a live notify ring is attached."""
    if not _NOTIFY_OPEN and _notify_enabled():
        open_notify_client()
    if not _NOTIFY_OPEN:
        return False
    try:
        lib = _load_lib()
        return bool(lib.stink_shm_notify_attached())
    except RuntimeError:
        return False


__all__ = [
    "close_client",
    "close_md_client",
    "close_notify_client",
    "drain_notifications",
    "futures_fills_since",
    "futures_open_orders",
    "lib_present",
    "notify_drain_aggressive",
    "notify_ring_available",
    "open_client",
    "open_md_client",
    "open_notify_client",
    "ping",
    "poll_md_ticks",
    "poll_notifications",
    "shm_enabled",
    "shm_policy",
    "spot_balance",
    "spot_fills_since",
    "spot_open_orders",
    "wait_cycle_notifications",
    "wait_notifications",
]
