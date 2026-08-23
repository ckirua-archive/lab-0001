# Runbook

Commands below run from **`lab/quant`**. The old `lab/deribit/gateway-cpp` stub is
under `lab/archive/venues/deribit/`; leftover hip3/okx stubs are under
`lab/archive/venues/`. Top-level `lab/deribit` is a compatibility symlink for
live systemd units.

## Policy reminder

Per [deploy/POLICY.md](../deploy/POLICY.md): **only** `deribit-gateway-cpp` and
`deribit-mm` are allowed live. Do not enable hip3/okx/binance strategy units.

## Deribit (live path)

### Build gateway

```bash
cd /home/dev/dev/lab/quant/cpp/venues/deribit/gateway
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
# binary: build/deribit-gateway-cpp
```

### Install / edit user units

Templates: `python/strategies/deribit_mm/deploy/` and `quant/cpp/venues/deribit/gateway/deploy/`.
Active user copies:

- `~/.config/systemd/user/deribit-gateway-cpp.service`
- `~/.config/systemd/user/deribit-mm.service`

```bash
systemctl --user daemon-reload
systemctl --user restart deribit-gateway-cpp
systemctl --user start deribit-mm
systemctl --user status deribit-gateway-cpp deribit-mm
```

### Manual runner (paper default)

```bash
# strategies required; core optional (shm_binder bootstraps python/core onto sys.path)
export PYTHONPATH=/home/dev/dev/lab/quant/python/strategies:/home/dev/dev/lab/quant/python/core
export DERIBIT_GATEWAY_URL=unix:///tmp/deribit-gateway.sock
export DERIBIT_USE_PROD=1
export DERIBIT_MM_LIVE_ORDERS=0    # keep off unless deliberate live flip
cd /home/dev/dev/lab/quant/python/strategies
python -m deribit_mm.runner
```

Health wait helper (used by systemd `ExecStartPre`):
`python/strategies/deribit_mm/deploy/wait_gateway_healthy.sh` (needs `PYTHONPATH` as above).

Env details: [`deribit_mm/docs/ENV.md`](../python/strategies/deribit_mm/docs/ENV.md).

## Shared libull

```bash
cd /home/dev/dev/lab/quant/cpp/core
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-16
cmake --build build -j && ctest --test-dir build --output-on-failure
```

Venue gateways `add_subdirectory` this tree; clean Release builds under each
`cpp/venues/*/gateway/build`.

## HIP-3 (not enabled)

```bash
cd /home/dev/dev/lab/quant/cpp/venues/hip3/gateway
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-16
cmake --build build -j && ctest --test-dir build --output-on-failure
# unit reference: deploy/hip3-gateway-cpp.service
# HL_LIVE_ORDERS=0 — do not enable strategy units from quant POLICY
```

## OKX (not enabled)

```bash
cd /home/dev/dev/lab/quant/cpp/venues/okx/gateway
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-16
cmake --build build -j && ctest --test-dir build --output-on-failure
# unit reference: deploy/okx-gateway-cpp.service
# OKX_LIVE_ORDERS=0 — do not enable strategy units from quant POLICY
```

## Binance / Kraken

No run targets in this wave. Binance = MD placeholder only. Kraken stays masked /
research-only.

## Observability

- Portable Grafana dashboard: [`data/grafana/deribit-mm-ops.json`](../data/grafana/deribit-mm-ops.json)
- Also shipped with strategy: `python/strategies/deribit_mm/grafana/deribit-mm-ops.json`
- ClickHouse notes: [`data/clickhouse/README.md`](../data/clickhouse/README.md)
