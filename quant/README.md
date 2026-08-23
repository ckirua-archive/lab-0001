# lab/quant

Hybrid **C++ / Python** monorepo for ultra-low-latency venue gateways and strategies.
**Code lives here** — gateways under `cpp/venues/*/gateway`, live MM under
`python/strategies/deribit_mm`. Old gateway-cpp stub is under
`lab/archive/venues/deribit/`. Leftover hip3/okx stubs are under `lab/archive/venues/`.

## Status

| Concern | Today |
|---------|--------|
| Live strategy | **Deribit MM only** (`deribit-mm` + `deribit-gateway-cpp`) |
| Gateways | `cpp/venues/{deribit,hip3,okx}/gateway` — all link **libull** |
| Shared C++ | `cpp/core` (`ull::`, runtime `CoreConfig`) |
| Shared Python | `python/core/ull_shm.py` (venue binder wrappers) |
| Strategy | `python/strategies/deribit_mm` (only allowlisted live) |

Do **not** enable hip3/okx xyz strategy units. Native HYPE uses `hype-gateway-cpp` + `hype-mm-paper` (paper only). Do **not** unmask Kraken.

## Layout

```text
quant/
├── README.md
├── docs/                 # architecture, venues, runbook
├── cpp/
│   ├── core/            # libull (shared ULL infra)
│   └── venues/
│       ├── deribit/gateway/
│       ├── hip3/gateway/
│       ├── okx/gateway/
│       └── binance/     # MD-only placeholder
├── python/
│   ├── core/            # ull_shm + shared helpers
│   ├── strategies/
│   │   ├── deribit_mm/        # ONLY live strategy
│   │   ├── kraken_mm/         # gateway dry + sim
│   │   └── hip3_kraken_arb/   # research/sim; LIVE off
│   └── research/
├── data/
│   ├── clickhouse/
│   └── grafana/         # portable dashboard JSON
├── deploy/
│   └── POLICY.md        # allowlist: deribit-gateway-cpp + deribit-mm
└── tools/
```

## Canonical paths

| Venue / piece | Path |
|---------------|------|
| Shared C++ (libull) | [`cpp/core`](cpp/core) |
| Shared Python SHM | [`python/core/ull_shm.py`](python/core/ull_shm.py) |
| Deribit C++ gateway | [`cpp/venues/deribit/gateway`](cpp/venues/deribit/gateway) |
| Deribit MM (live) | [`python/strategies/deribit_mm`](python/strategies/deribit_mm) |
| HIP-3 / HL gateway | [`cpp/venues/hip3/gateway`](cpp/venues/hip3/gateway) |
| OKX gateway | [`cpp/venues/okx/gateway`](cpp/venues/okx/gateway) |
| Deploy policy | [`deploy/POLICY.md`](deploy/POLICY.md) |
| HIP-3 × Kraken TradFi arb (research) | [`python/strategies/hip3_kraken_arb`](python/strategies/hip3_kraken_arb) |
| Native HYPE paper MM (`LIVE=0`) | [`python/strategies/hype_mm`](python/strategies/hype_mm) + `hype-gateway-cpp` |
| RWA research (Tardis / WAL) | [`../rwa`](../rwa) |
| TV research | [`../../tv_research`](../../tv_research) |

## Docs

- [Architecture](docs/ARCHITECTURE.md) — control/data planes, SHM + Unix RPC, ull-core
- [Venues](docs/VENUES.md) — deribit / hip3 / okx / binance / kraken
- [Runbook](docs/RUNBOOK.md) — build / systemd / health
- [Deploy policy](deploy/POLICY.md) — **only** Deribit MM enabled
