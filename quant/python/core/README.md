# python/core

Shared Python helpers for venue gateways / strategies.

| Module | Role |
|--------|------|
| [`ull_shm.py`](ull_shm.py) | Generic ctypes SHM notify + MD binder (`ShmBinder` / `ShmVenueConfig`) |

Venue thin wrappers (public API + C ABI unchanged):

| Package | Path |
|---------|------|
| Deribit MM (live) | [`../strategies/deribit_mm/shm_binder.py`](../strategies/deribit_mm/shm_binder.py) |
| HIP-3 sketch | [`../../../hip3/hip3_mm/shm_binder.py`](../../../hip3/hip3_mm/shm_binder.py) |
| OKX sketch | [`../../../okx/okx_mm/shm_binder.py`](../../../okx/okx_mm/shm_binder.py) |

Import: wrappers bootstrap this directory onto `sys.path` when systemd only sets
`PYTHONPATH=…/python/strategies`. Prefer also exporting `…/python/core` in new
units / shells.
