# Architecture

Hybrid stack under `lab/quant`: C++ venue gateways + Python strategies.

## Planes

```text
┌─────────────────────────────────────────────────────────────┐
│  Python strategies (control plane)                          │
│  event loop · quoting · risk · kill · portfolio               │
└───────────────────────────┬───────────────────────────────────┘
                            │ Unix JSON-RPC
                            │ (attach + control + OE)
┌───────────────────────────▼───────────────────────────────────┐
│  C++ venue gateway (data + order plane)                       │
│  WSS · auth · MD fan-in · OE · cancel-on-disconnect          │
│  optional SHM market snapshot + notify                       │
└───────────────────────────┬───────────────────────────────────┘
                            │ venue WSS / REST
                            ▼
                         Exchange
```

| Plane | Role |
|-------|------|
| **Data** | Venue WSS → gateway → SHM (and/or RPC poll) for BBO / book / trades |
| **Control** | Strategy → Unix JSON-RPC for subscribe, place/edit/cancel, account |
| **Ops** | systemd user units, ClickHouse telemetry, Grafana (portable JSON) |

## Shared IPC

- **Unix socket JSON-RPC** — strategy attaches to `unix:///tmp/<venue>-gateway.sock`.
- **SHM + notify** — low-latency MD path when `*_GATEWAY_SHM=1` and
  `*_GATEWAY_SHM_NOTIFY=1` (Deribit live; same pattern on hip3/okx gateways).
- Strategies must tolerate RPC-only fallback if SHM is disabled.

## cpp/core (libull)

Shared ULL gateway infra under [`cpp/core`](../cpp/core) (`namespace ull`, static
`libull`): io_uring TLS waits, WS framing, optional mercat WSS adapter
(`ull::MercatWsSession` — all venue WSS), SPSC notify/MD rings,
Unix JSON-RPC, HTTPS keep-alive pool, C-ABI SHM binder template. **No venue
`#ifdef` in the HTTP/SHM/RPC path** — each gateway installs a runtime
`ull::CoreConfig` (env prefix, ring names, SHM magic). WSS may use mercat on a
dedicated thread; HTTP stays on ull.

Consumers: `cpp/venues/{deribit,hip3,okx}/gateway` (all link `ull`).

## python/core (ull_shm)

[`python/core/ull_shm.py`](../python/core/ull_shm.py) — generic ctypes notify/MD
loader. Venue wrappers stay thin and preserve public APIs + C ABI symbols:

| Wrapper | `.so` / symbols | Env prefix |
|---------|-----------------|------------|
| `deribit_mm.shm_binder` | `libderibit_gateway_shm.so` / `deribit_shm_*` | `DERIBIT_GATEWAY` |
| `hip3_mm.shm_binder` | `libhip3_gateway_shm.so` / `hip3_shm_*` | `HL_GATEWAY` |
| `okx_mm.shm_binder` | `libokx_gateway_shm.so` / `okx_shm_*` | `OKX_GATEWAY` |

Live strategy package: `python/strategies/deribit_mm`. Archived sketches:
`lab/archive/venues/hip3/hip3_mm`, `lab/archive/venues/okx/okx_mm`.

## Packaging

| Piece | Path |
|-------|------|
| Deribit gateway | `cpp/venues/deribit/gateway` |
| HIP-3 gateway | `cpp/venues/hip3/gateway` |
| OKX gateway | `cpp/venues/okx/gateway` |
| Deribit MM | `python/strategies/deribit_mm` |
| Shared C++ | `cpp/core` (libull) |
| Shared Python | `python/core/ull_shm.py` |
| Grafana JSON | `data/grafana/` (+ copy under strategy `grafana/`) |
