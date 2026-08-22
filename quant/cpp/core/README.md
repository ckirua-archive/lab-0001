# cpp/core — libull

Shared ultra-low-latency gateway infrastructure (`namespace ull`, C++26, g++-16):
io_uring TLS readiness waits, WS framing, SPSC SHM rings (notify + MD), Unix
JSON-RPC codec/server, keep-alive HTTPS pool, and the C-ABI SHM binder template.

No per-venue `#ifdef`: venues install a runtime `ull::CoreConfig` (env-var
prefix, ring names, SHM magic, user-agent, log tag) via `ull::set_core_config`
from `main()` / the Python-binder TU. See
[`include/ull/config.hpp`](include/ull/config.hpp).

Build + tests:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-16
cmake --build build -j && ctest --test-dir build
```

Consumers (via `add_subdirectory`):

- [`../venues/deribit/gateway`](../venues/deribit/gateway) — links libull
- [`../venues/hip3/gateway`](../venues/hip3/gateway) — links libull
- [`../venues/okx/gateway`](../venues/okx/gateway) — links libull

Python consumers use [`../../python/core/ull_shm.py`](../../python/core/ull_shm.py)
with venue-prefixed `.so` ABIs (`deribit_shm_*` / `hip3_shm_*` / `okx_shm_*`).
