"""Thin ctypes binder to gateway-cpp ``libokx_gateway_shm.so`` (notify + MD rings).

Policy
------
* ``OKX_GATEWAY_SHM`` unset → **on** (default): attach when ``.so`` + rings exist.
* ``OKX_GATEWAY_SHM=0`` → force RPC-only (no SHM wakes).
* ``OKX_GATEWAY_SHM_NOTIFY=0`` → skip notify attach (MD may still attach).

Shared logic: ``quant/python/core/ull_shm.py``. C ABI symbols remain ``okx_shm_*``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
_LAB = _HERE.parents[4]  # …/lab/archive/venues/okx/okx_mm
_CORE = str((_LAB / "quant" / "python" / "core").resolve())
if _CORE not in sys.path:
    sys.path.insert(0, _CORE)

from ull_shm import ShmBinder, ShmVenueConfig  # noqa: E402

_binder = ShmBinder(
    ShmVenueConfig(
        log_name="okx_mm.shm_binder",
        env_prefix="OKX_GATEWAY",
        sym_prefix="okx_shm",
        so_name="libokx_gateway_shm.so",
        default_notify_ring="okx_gateway_notify",
        default_md_ring="okx_gateway_md",
        extra_lib_candidates=(
            _LAB
            / "quant"
            / "cpp"
            / "venues"
            / "okx"
            / "gateway"
            / "build"
            / "libokx_gateway_shm.so",
            _HERE.parents[1] / "gateway-cpp" / "build" / "libokx_gateway_shm.so",
            _HERE.parents[1] / "gateway-cpp" / "build-shm" / "libokx_gateway_shm.so",
        ),
    )
)

lib_present = _binder.lib_present
shm_enabled = _binder.shm_enabled
notify_enabled = _binder.notify_enabled
open_notify_client = _binder.open_notify_client
close_notify_client = _binder.close_notify_client
notify_ring_available = _binder.notify_ring_available
poll_notifications = _binder.poll_notifications
drain_notifications = _binder.drain_notifications
wait_notifications = _binder.wait_notifications
wait_cycle_notifications = _binder.wait_cycle_notifications
open_md_client = _binder.open_md_client
close_md_client = _binder.close_md_client
md_ring_available = _binder.md_ring_available
poll_md_ticks = _binder.poll_md_ticks
poll_md = _binder.poll_md

__all__ = [
    "close_md_client",
    "close_notify_client",
    "drain_notifications",
    "lib_present",
    "md_ring_available",
    "notify_enabled",
    "notify_ring_available",
    "open_md_client",
    "open_notify_client",
    "poll_md",
    "poll_md_ticks",
    "poll_notifications",
    "shm_enabled",
    "wait_cycle_notifications",
    "wait_notifications",
]
