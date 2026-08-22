"""ctypes binder → libhip3_gateway_shm.so for native HYPE rings.

Defaults attach hype_gateway_notify / hype_gateway_md (see
hype-gateway-cpp.service). Env prefix remains HL_GATEWAY so the C++
gateway and this consumer share one knob set.
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
_STRATEGIES = _HERE.parents[1]
_CORE = str((_STRATEGIES.parent / "core").resolve())
if _CORE not in sys.path:
    sys.path.insert(0, _CORE)

from ull_shm import ShmBinder, ShmVenueConfig  # noqa: E402

_binder = ShmBinder(
    ShmVenueConfig(
        log_name="hype_mm.shm_binder",
        env_prefix="HL_GATEWAY",
        sym_prefix="hip3_shm",
        so_name="libhip3_gateway_shm.so",
        default_notify_ring="hype_gateway_notify",
        default_md_ring="hype_gateway_md",
        extra_lib_candidates=(
            _STRATEGIES.parents[1]
            / "cpp"
            / "venues"
            / "hip3"
            / "gateway"
            / "build"
            / "libhip3_gateway_shm.so",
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
