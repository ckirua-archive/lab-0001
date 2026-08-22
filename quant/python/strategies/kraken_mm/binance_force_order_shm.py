"""ctypes consumer for binance-md-cpp forceOrder SHM ring."""

from __future__ import annotations

import ctypes
import json
import logging
import os
from pathlib import Path
from typing import Any

log = logging.getLogger("kraken_mm.binance_force_order_shm")

_HERE = Path(__file__).resolve()
_QUANT = _HERE.parents[3]
_SO = "libbinance_md_shm.so"
_DEFAULT_RING = "binance_force_order"

_lib: ctypes.CDLL | None = None
_open = False


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def candidate_libs() -> list[Path]:
    env = os.environ.get("BINANCE_MD_SHM_LIB", "").strip()
    out: list[Path] = []
    if env:
        out.append(Path(env))
    out.append(_QUANT / "cpp" / "venues" / "binance" / "md" / "build" / _SO)
    out.append(Path("/usr/local/lib") / _SO)
    return out


def lib_present() -> bool:
    return any(p.is_file() for p in candidate_libs())


def shm_enabled() -> bool:
    return _env_bool("BINANCE_MD_SHM", True) and lib_present()


def _load() -> ctypes.CDLL | None:
    global _lib
    if _lib is not None:
        return _lib
    for path in candidate_libs():
        if not path.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(path))
            lib.binance_md_shm_force_order_open.argtypes = [ctypes.c_char_p]
            lib.binance_md_shm_force_order_open.restype = ctypes.c_int
            lib.binance_md_shm_force_order_close.argtypes = []
            lib.binance_md_shm_force_order_attached.argtypes = []
            lib.binance_md_shm_force_order_attached.restype = ctypes.c_int
            lib.binance_md_shm_force_order_wait.argtypes = [ctypes.c_int]
            lib.binance_md_shm_force_order_wait.restype = ctypes.c_int
            lib.binance_md_shm_force_order_poll_json.argtypes = [
                ctypes.c_char_p,
                ctypes.c_uint,
                ctypes.c_uint,
            ]
            lib.binance_md_shm_force_order_poll_json.restype = ctypes.c_int
            _lib = lib
            log.info("loaded %s", path)
            return _lib
        except OSError as exc:
            log.warning("failed to load %s: %s", path, exc)
    return None


def open_client(name: str | None = None) -> bool:
    global _open
    if not shm_enabled():
        return False
    lib = _load()
    if lib is None:
        return False
    ring = (name or os.environ.get("BINANCE_MD_MD_RING_NAME", _DEFAULT_RING)).encode()
    if lib.binance_md_shm_force_order_open(ring) != 1:
        log.warning("force_order open failed for %s", ring.decode())
        _open = False
        return False
    _open = True
    return True


def close_client() -> None:
    global _open
    if _lib is not None:
        _lib.binance_md_shm_force_order_close()
    _open = False


def available() -> bool:
    if not _open:
        return open_client()
    return bool(_lib and _lib.binance_md_shm_force_order_attached() == 1)


def wait(timeout_ms: int = 50) -> bool:
    if not available():
        return False
    assert _lib is not None
    return _lib.binance_md_shm_force_order_wait(int(timeout_ms)) == 1


def poll(max_n: int = 64) -> list[dict[str, Any]]:
    if not available():
        return []
    assert _lib is not None
    buf = ctypes.create_string_buffer(131072)
    n = _lib.binance_md_shm_force_order_poll_json(buf, len(buf), int(max_n))
    if n < 0:
        return []
    try:
        return list(json.loads(buf.value.decode() or "[]"))
    except json.JSONDecodeError:
        return []


def drain(timeout_ms: int = 1000, max_n: int = 64) -> list[dict[str, Any]]:
    pending = poll(max_n=max_n)
    if pending:
        return pending
    wait(timeout_ms=timeout_ms)
    return poll(max_n=max_n)


def events_to_liq_prints(rows: list[dict[str, Any]]) -> list[Any]:
    """Convert SHM JSON rows into LiqPrint via the shared parser shape."""
    from kraken_mm.strategy.liq_reversal import parse_binance_force_order

    out: list[Any] = []
    for row in rows:
        # Rebuild a minimal forceOrder payload for the existing parser.
        side = str(row.get("side", "")).upper()
        payload = {
            "e": "forceOrder",
            "E": int(row.get("ts_ns", 0)) // 1_000_000,
            "o": {
                "s": row.get("symbol", ""),
                "S": side,
                "ap": str(row.get("price", 0)),
                "z": str(row.get("qty", 0)),
                "T": int(row.get("ts_ns", 0)) // 1_000_000,
            },
        }
        src = "cm" if str(row.get("source", "um")).lower() == "cm" else "um"
        out.extend(parse_binance_force_order(payload, source=src))
    return out


__all__ = [
    "available",
    "close_client",
    "drain",
    "events_to_liq_prints",
    "lib_present",
    "open_client",
    "poll",
    "shm_enabled",
    "wait",
]
