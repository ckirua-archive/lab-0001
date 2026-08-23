"""ctypes binder to libkraken_gateway_shm.so (notify + MD rings).

Kraken C ABI uses 0 for open-success (unlike Deribit/ull 1).
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
from pathlib import Path
from typing import Any

log = logging.getLogger("kraken_mm.shm_binder")

_HERE = Path(__file__).resolve()
_QUANT = _HERE.parents[3]  # .../quant
_SO_NAME = "libkraken_gateway_shm.so"
_DEFAULT_NOTIFY = "kraken_gateway_notify"
_DEFAULT_MD = "kraken_gateway_md"

_lib: ctypes.CDLL | None = None
_notify_open = False
_md_open = False


def _ring_name(env_key: str, default: str, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    return os.environ.get(env_key, default)


def _shm_map_deleted(ring_name: str) -> bool:
    """True when this process still maps an unlinked gateway SHM segment."""
    needle = f"/dev/shm/{ring_name}"
    try:
        with open("/proc/self/maps", encoding="ascii", errors="ignore") as maps:
            for line in maps:
                if needle in line and "(deleted)" in line:
                    return True
    except OSError:
        pass
    return False


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _feat_bool(suffix: str, default: bool = False) -> bool:
    for prefix in ("KRAKEN_GATEWAY_", "KRAKEN_", "STINK_"):
        key = prefix + suffix
        if key in os.environ:
            return _env_bool(key, default)
    return default


def candidate_libs() -> list[Path]:
    env = os.environ.get("KRAKEN_GATEWAY_SHM_LIB", "").strip()
    out: list[Path] = []
    if env:
        out.append(Path(env))
    out.append(_QUANT / "cpp" / "venues" / "kraken" / "gateway" / "build" / _SO_NAME)
    out.append(Path("/usr/local/lib") / _SO_NAME)
    return out


def lib_present() -> bool:
    return any(p.is_file() for p in candidate_libs())


def shm_enabled() -> bool:
    return _env_bool("KRAKEN_GATEWAY_SHM", True) and lib_present()


def notify_enabled() -> bool:
    if not shm_enabled():
        return False
    if "KRAKEN_GATEWAY_SHM_NOTIFY" in os.environ:
        return _env_bool("KRAKEN_GATEWAY_SHM_NOTIFY", True)
    return True


def md_attach_allowed() -> bool:
    if not shm_enabled():
        return False
    return (
        _feat_bool("MD_VIA_GATEWAY", False)
        or _env_bool("KRAKEN_GATEWAY_MD_SHADOW", False)
        or _env_bool("STINK_MD_SHADOW", False)
    )


def _load_lib() -> ctypes.CDLL | None:
    global _lib
    if _lib is not None:
        return _lib
    for path in candidate_libs():
        if not path.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(path))
            lib.kraken_shm_last_error.restype = ctypes.c_char_p
            lib.kraken_shm_notify_open.argtypes = [ctypes.c_char_p]
            lib.kraken_shm_notify_open.restype = ctypes.c_int
            lib.kraken_shm_notify_close.argtypes = []
            lib.kraken_shm_notify_attached.argtypes = []
            lib.kraken_shm_notify_attached.restype = ctypes.c_int
            lib.kraken_shm_notify_wait.argtypes = [ctypes.c_int]
            lib.kraken_shm_notify_wait.restype = ctypes.c_int
            lib.kraken_shm_notify_poll_json.argtypes = [
                ctypes.c_char_p,
                ctypes.c_uint,
                ctypes.c_uint,
            ]
            lib.kraken_shm_notify_poll_json.restype = ctypes.c_int
            lib.kraken_shm_md_open.argtypes = [ctypes.c_char_p]
            lib.kraken_shm_md_open.restype = ctypes.c_int
            lib.kraken_shm_md_close.argtypes = []
            lib.kraken_shm_md_attached.argtypes = []
            lib.kraken_shm_md_attached.restype = ctypes.c_int
            lib.kraken_shm_md_poll_json.argtypes = [
                ctypes.c_char_p,
                ctypes.c_uint,
                ctypes.c_uint,
            ]
            lib.kraken_shm_md_poll_json.restype = ctypes.c_int
            if hasattr(lib, "kraken_shm_md_wait"):
                lib.kraken_shm_md_wait.argtypes = [ctypes.c_int]
                lib.kraken_shm_md_wait.restype = ctypes.c_int
            _lib = lib
            log.info("loaded SHM binder %s", path)
            return _lib
        except OSError as e:
            log.warning("failed to load %s: %s", path, e)
    return None


def _err(lib: ctypes.CDLL) -> str:
    raw = lib.kraken_shm_last_error()
    return raw.decode() if raw else "?"


def open_notify_client(name: str | None = None) -> bool:
    global _notify_open
    if not notify_enabled():
        return False
    lib = _load_lib()
    if lib is None:
        return False
    ring = (
        name or os.environ.get("KRAKEN_GATEWAY_SHM_NOTIFY_NAME", _DEFAULT_NOTIFY)
    ).encode()
    # Kraken ABI: 0 = success
    if lib.kraken_shm_notify_open(ring) != 0:
        log.warning("notify open failed: %s", _err(lib))
        _notify_open = False
        return False
    _notify_open = True
    log.info("shm notify attached name=%s", ring.decode())
    return True


def close_notify_client() -> None:
    global _notify_open
    lib = _lib
    if lib is not None:
        lib.kraken_shm_notify_close()
    _notify_open = False


def ensure_notify_client(name: str | None = None) -> bool:
    if not notify_enabled():
        return False
    ring = _ring_name("KRAKEN_GATEWAY_SHM_NOTIFY_NAME", _DEFAULT_NOTIFY, name)
    if _notify_open and _shm_map_deleted(ring):
        log.warning(
            "notify ring mmap stale (gateway recreated); re-attaching name=%s",
            ring,
        )
        close_notify_client()
    if not _notify_open:
        return open_notify_client(name)
    lib = _lib
    return bool(lib and lib.kraken_shm_notify_attached() == 1)


def notify_ring_available() -> bool:
    return ensure_notify_client()


def drain_notifications(max_n: int = 64, max_burst: int | None = None) -> list[dict[str, Any]]:
    if not notify_ring_available():
        return []
    assert _lib is not None
    cap = int(max_burst if max_burst is not None else max_n)
    out: list[dict[str, Any]] = []
    while len(out) < cap:
        buf = ctypes.create_string_buffer(65536)
        n = _lib.kraken_shm_notify_poll_json(
            buf, len(buf), max(1, min(64, cap - len(out)))
        )
        if n < 0:
            break
        try:
            batch = list(json.loads(buf.value.decode() or "[]"))
        except json.JSONDecodeError:
            break
        if not batch:
            break
        out.extend(batch)
    return out


def poll_notifications(max_n: int = 64) -> list[dict[str, Any]]:
    return drain_notifications(max_n=max_n)


def wait_notifications(timeout_ms: int = 50) -> bool:
    if not notify_ring_available():
        return False
    assert _lib is not None
    return _lib.kraken_shm_notify_wait(int(timeout_ms)) == 1


def wait_cycle_notifications(
    timeout_ms: int | None = None,
    max_n: int = 64,
    *,
    remain: float | None = None,
) -> bool | list[dict[str, Any]]:
    if remain is not None:
        drain_notifications(max_n=max_n)
        ms = (
            max(1, int(float(remain) * 1000.0))
            if timeout_ms is None
            else int(timeout_ms)
        )
        woken = wait_notifications(timeout_ms=ms)
        if woken:
            drain_notifications(max_n=max_n)
        return bool(woken)

    pending = drain_notifications(max_n=max_n)
    if pending:
        return pending
    ms = 50 if timeout_ms is None else int(timeout_ms)
    wait_notifications(timeout_ms=ms)
    return drain_notifications(max_n=max_n)


def open_md_client(name: str | None = None) -> bool:
    global _md_open
    if not md_attach_allowed():
        return False
    lib = _load_lib()
    if lib is None:
        return False
    ring = (
        name or os.environ.get("KRAKEN_GATEWAY_MD_RING_NAME", _DEFAULT_MD)
    ).encode()
    if lib.kraken_shm_md_open(ring) != 0:
        log.warning("md open failed: %s", _err(lib))
        _md_open = False
        return False
    _md_open = True
    log.info("shm md attached name=%s", ring.decode())
    return True


def close_md_client() -> None:
    global _md_open
    lib = _lib
    if lib is not None:
        lib.kraken_shm_md_close()
    _md_open = False


def ensure_md_client(name: str | None = None) -> bool:
    if not md_attach_allowed():
        return False
    ring = _ring_name("KRAKEN_GATEWAY_MD_RING_NAME", _DEFAULT_MD, name)
    if _md_open and _shm_map_deleted(ring):
        log.warning(
            "md ring mmap stale (gateway recreated); re-attaching name=%s",
            ring,
        )
        close_md_client()
        try:
            from kraken_mm import mid_source

            mid_source.clear_md_cache()
        except Exception:
            log.debug("md cache clear after reattach failed", exc_info=True)
    if not _md_open:
        return open_md_client(name)
    lib = _lib
    return bool(lib and lib.kraken_shm_md_attached() == 1)


def md_ring_available() -> bool:
    return ensure_md_client()


def poll_md_ticks(max_n: int = 64) -> list[dict[str, Any]]:
    if not md_ring_available():
        return []
    assert _lib is not None
    buf = ctypes.create_string_buffer(131072)
    n = _lib.kraken_shm_md_poll_json(buf, len(buf), int(max_n))
    if n < 0:
        return []
    try:
        return list(json.loads(buf.value.decode() or "[]"))
    except json.JSONDecodeError:
        return []


def poll_md(max_n: int = 64) -> list[dict[str, Any]]:
    return poll_md_ticks(max_n=max_n)


def wait_md(timeout_ms: int = 50) -> bool:
    if not md_ring_available():
        return False
    assert _lib is not None
    if not hasattr(_lib, "kraken_shm_md_wait"):
        return False
    return _lib.kraken_shm_md_wait(int(timeout_ms)) == 1
