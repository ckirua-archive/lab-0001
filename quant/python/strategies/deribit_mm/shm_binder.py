"""Thin ctypes binder to gateway-cpp ``libderibit_gateway_shm.so`` (notify + MD rings).

Policy
------
* ``DERIBIT_GATEWAY_SHM`` unset → **on** (default): attach when ``.so`` + rings exist.
* ``DERIBIT_GATEWAY_SHM=0`` → force RPC-only (no SHM wakes).
* ``DERIBIT_GATEWAY_SHM_NOTIFY=0`` → skip notify attach (MD may still attach).

Implementation lives in ``quant/python/core/ull_shm.py``; this module keeps the
stable ``deribit_mm.shm_binder`` API for ``runner`` / ``event_loop`` / benches.
"""

from __future__ import annotations

from pathlib import Path

_HERE = Path(__file__).resolve()
_QUANT = _HERE.parents[3]  # …/quant/python/strategies/deribit_mm

# systemd PYTHONPATH is often only ``python/strategies`` — bootstrap core.
import sys

_CORE = str((_HERE.parents[2] / "core").resolve())
if _CORE not in sys.path:
    sys.path.insert(0, _CORE)

from ull_shm import ShmBinder, ShmVenueConfig  # noqa: E402

_binder = ShmBinder(
    ShmVenueConfig(
        log_name="deribit_mm.shm_binder",
        env_prefix="DERIBIT_GATEWAY",
        sym_prefix="deribit_shm",
        so_name="libderibit_gateway_shm.so",
        default_notify_ring="deribit_gateway_notify",
        default_md_ring="deribit_gateway_md",
        extra_lib_candidates=(
            _QUANT
            / "cpp"
            / "venues"
            / "deribit"
            / "gateway"
            / "build"
            / "libderibit_gateway_shm.so",
            _HERE.parents[1] / "gateway-cpp" / "build" / "libderibit_gateway_shm.so",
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
