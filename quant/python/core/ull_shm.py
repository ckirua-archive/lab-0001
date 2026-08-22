"""Generic ctypes loader for venue gateway SHM binders (notify + MD rings).

Venue packages (`deribit_mm`, `hip3_mm`, `okx_mm`) pass env-prefix, C ABI symbol
prefix, ``.so`` name, and default ring names. Public module APIs of those
wrappers stay stable; this module holds the shared attach/poll/wait logic.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class ShmVenueConfig:
    """Per-venue knobs; ring names / env prefixes stay venue-owned."""

    log_name: str
    env_prefix: str
    """e.g. ``DERIBIT_GATEWAY`` → ``{prefix}_SHM``, ``{prefix}_SHM_LIB``, …"""

    sym_prefix: str
    """C ABI prefix, e.g. ``deribit_shm`` → ``deribit_shm_notify_open``."""

    so_name: str
    """Shared library basename, e.g. ``libderibit_gateway_shm.so``."""

    default_notify_ring: str
    default_md_ring: str
    extra_lib_candidates: Sequence[Path] = field(default_factory=tuple)


class ShmBinder:
    """Stateful notify + MD consumer for one venue ``.so``."""

    def __init__(self, cfg: ShmVenueConfig) -> None:
        self.cfg = cfg
        self.log = logging.getLogger(cfg.log_name)
        self._lib: ctypes.CDLL | None = None
        self._notify_open = False
        self._md_open = False

    def _env(self, suffix: str) -> str:
        return f"{self.cfg.env_prefix}_{suffix}"

    def candidate_libs(self) -> list[Path]:
        env = os.environ.get(self._env("SHM_LIB"), "").strip()
        out: list[Path] = []
        if env:
            out.append(Path(env))
        out.extend(self.cfg.extra_lib_candidates)
        out.append(Path("/usr/local/lib") / self.cfg.so_name)
        return out

    def lib_present(self) -> bool:
        return any(p.is_file() for p in self.candidate_libs())

    def shm_enabled(self) -> bool:
        return env_bool(self._env("SHM"), True) and self.lib_present()

    def notify_enabled(self) -> bool:
        if not self.shm_enabled():
            return False
        if self._env("SHM_NOTIFY") in os.environ:
            return env_bool(self._env("SHM_NOTIFY"), True)
        return True

    def _sym(self, lib: ctypes.CDLL, name: str) -> Any:
        return getattr(lib, f"{self.cfg.sym_prefix}_{name}")

    def _load_lib(self) -> ctypes.CDLL | None:
        if self._lib is not None:
            return self._lib
        for path in self.candidate_libs():
            if not path.is_file():
                continue
            try:
                lib = ctypes.CDLL(str(path))
                self._sym(lib, "last_error").restype = ctypes.c_char_p
                self._sym(lib, "notify_open").argtypes = [ctypes.c_char_p]
                self._sym(lib, "notify_open").restype = ctypes.c_int
                self._sym(lib, "notify_close").argtypes = []
                self._sym(lib, "notify_attached").argtypes = []
                self._sym(lib, "notify_attached").restype = ctypes.c_int
                self._sym(lib, "notify_wait").argtypes = [ctypes.c_int]
                self._sym(lib, "notify_wait").restype = ctypes.c_int
                self._sym(lib, "notify_poll_json").argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_uint,
                    ctypes.c_uint,
                ]
                self._sym(lib, "notify_poll_json").restype = ctypes.c_int
                self._sym(lib, "md_open").argtypes = [ctypes.c_char_p]
                self._sym(lib, "md_open").restype = ctypes.c_int
                self._sym(lib, "md_close").argtypes = []
                self._sym(lib, "md_attached").argtypes = []
                self._sym(lib, "md_attached").restype = ctypes.c_int
                self._sym(lib, "md_wait").argtypes = [ctypes.c_int]
                self._sym(lib, "md_wait").restype = ctypes.c_int
                self._sym(lib, "md_poll_json").argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_uint,
                    ctypes.c_uint,
                ]
                self._sym(lib, "md_poll_json").restype = ctypes.c_int
                self._lib = lib
                self.log.info("loaded SHM binder %s", path)
                return self._lib
            except OSError as e:
                self.log.warning("failed to load %s: %s", path, e)
        return None

    def open_notify_client(self, name: str | None = None) -> bool:
        if not self.notify_enabled():
            return False
        lib = self._load_lib()
        if lib is None:
            return False
        ring = (
            name
            or os.environ.get(self._env("SHM_NOTIFY_NAME"), self.cfg.default_notify_ring)
        ).encode()
        if self._sym(lib, "notify_open")(ring) != 1:
            err = self._sym(lib, "last_error")()
            self.log.warning("notify open failed: %s", err.decode() if err else "?")
            self._notify_open = False
            return False
        self._notify_open = True
        return True

    def close_notify_client(self) -> None:
        lib = self._lib
        if lib is not None:
            self._sym(lib, "notify_close")()
        self._notify_open = False

    def notify_ring_available(self) -> bool:
        if not self._notify_open:
            return self.open_notify_client()
        lib = self._lib
        return bool(lib and self._sym(lib, "notify_attached")() == 1)

    def poll_notifications(self, max_n: int = 64) -> list[dict[str, Any]]:
        return self.drain_notifications(max_n=max_n)

    def drain_notifications(
        self, max_n: int = 64, max_burst: int | None = None
    ) -> list[dict[str, Any]]:
        if not self.notify_ring_available():
            return []
        assert self._lib is not None
        cap = int(max_burst if max_burst is not None else max_n)
        buf = ctypes.create_string_buffer(65536)
        n = self._sym(self._lib, "notify_poll_json")(buf, len(buf), max(1, cap))
        if n < 0:
            return []
        try:
            return list(json.loads(buf.value.decode() or "[]"))
        except json.JSONDecodeError:
            return []

    def wait_notifications(self, timeout_ms: int = 50) -> bool:
        if not self.notify_ring_available():
            return False
        assert self._lib is not None
        return self._sym(self._lib, "notify_wait")(int(timeout_ms)) == 1

    def wait_cycle_notifications(
        self,
        timeout_ms: int | None = None,
        max_n: int = 64,
        *,
        remain: float | None = None,
    ) -> bool | list[dict[str, Any]]:
        """Drain / wait / drain.

        * If ``remain`` is set (Agent-R shm_notify path): return bool woken.
        * Else: return drained event list (orchestrator bench path).
        """
        if remain is not None:
            self.drain_notifications(max_n=max_n)
            ms = (
                max(1, int(float(remain) * 1000.0))
                if timeout_ms is None
                else int(timeout_ms)
            )
            woken = self.wait_notifications(timeout_ms=ms)
            if woken:
                self.drain_notifications(max_n=max_n)
            return bool(woken)

        pending = self.drain_notifications(max_n=max_n)
        if pending:
            return pending
        ms = 50 if timeout_ms is None else int(timeout_ms)
        self.wait_notifications(timeout_ms=ms)
        return self.drain_notifications(max_n=max_n)

    def open_md_client(self, name: str | None = None) -> bool:
        if not self.shm_enabled():
            return False
        lib = self._load_lib()
        if lib is None:
            return False
        ring = (
            name or os.environ.get(self._env("MD_RING_NAME"), self.cfg.default_md_ring)
        ).encode()
        if self._sym(lib, "md_open")(ring) != 1:
            err = self._sym(lib, "last_error")()
            self.log.warning("md open failed: %s", err.decode() if err else "?")
            self._md_open = False
            return False
        self._md_open = True
        return True

    def close_md_client(self) -> None:
        lib = self._lib
        if lib is not None:
            self._sym(lib, "md_close")()
        self._md_open = False

    def md_ring_available(self) -> bool:
        if not self._md_open:
            return self.open_md_client()
        lib = self._lib
        return bool(lib and self._sym(lib, "md_attached")() == 1)

    def poll_md_ticks(self, max_n: int = 64) -> list[dict[str, Any]]:
        if not self.md_ring_available():
            return []
        assert self._lib is not None
        buf = ctypes.create_string_buffer(131072)
        n = self._sym(self._lib, "md_poll_json")(buf, len(buf), int(max_n))
        if n < 0:
            return []
        try:
            return list(json.loads(buf.value.decode() or "[]"))
        except json.JSONDecodeError:
            return []

    def poll_md(self, max_n: int = 64) -> list[dict[str, Any]]:
        """Drain BBO / MD ticks from the MD SPSC ring."""
        return self.poll_md_ticks(max_n=max_n)


def install_core_path(core_dir: Path) -> None:
    """Ensure ``ull_shm`` is importable when only ``python/strategies`` is on PYTHONPATH."""
    import sys

    s = str(core_dir.resolve())
    if s not in sys.path:
        sys.path.insert(0, s)


__all__ = [
    "ShmBinder",
    "ShmVenueConfig",
    "env_bool",
    "install_core_path",
]
