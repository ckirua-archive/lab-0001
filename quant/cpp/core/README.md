# cpp/core — libull

Shared ultra-low-latency gateway infrastructure (`namespace ull`, C++26, g++-16):
io_uring TLS readiness waits, WS framing, optional mercat WSS client, SPSC SHM
rings (notify + MD), Unix JSON-RPC codec/server, keep-alive HTTPS pool, and the
C-ABI SHM binder template.

### WebSocket backend (`QUANT_WS_BACKEND`)

Bakeoff (`rnd/stack_bakeoff`): **mercat wins WSS** (epoll + `TCP_NODELAY`);
**keep ull for HTTP** (mercat reconnects every request; ull keep-alives).

| CMake | Default | Effect |
|-------|---------|--------|
| `QUANT_WS_BACKEND=mercat` | yes | Builds `ull::MercatWsSession` over `mercat::adapters::ws::WsClient`. Defines `ULL_HAS_MERCAT_WS`. |
| `QUANT_WS_BACKEND=ull` | | Nuclear leftover: adapter TU omitted. Live venues require mercat. |
| `MERCAT_ROOT` | `../../../../mercat` from this dir (`/home/dev/dev/mercat` in the usual layout) | Repo root that contains `cpp/CMakeLists.txt`. |

Mercat is `add_subdirectory`'d (examples/tests off). Do **not** run mercat
`epoll_wait` on the same thread as `io_uring_enter`.

All venue WSS (Deribit, OKX, Binance MD, HIP-3/HYPE, Kraken) uses
`ull::MercatWsSession`. HTTP/REST stays on ull keep-alive. Kraken compiles the
adapter TU and links `mercat::adapters` without pulling the rest of libull
(it already has its own `http_iouring`).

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
