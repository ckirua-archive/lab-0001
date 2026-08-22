# deribit-mm

> **Moved:** C++ gateway → [`lab/quant/cpp/venues/deribit/gateway`](../quant/cpp/venues/deribit/gateway);
> strategy package → [`lab/quant/python/strategies/deribit_mm`](../quant/python/strategies/deribit_mm).
> This lab dir keeps docs, deploy helpers, tests, and stubs at the old paths.

Python package for Deribit **BTC futures** market-making: a process-owned WS gateway
(Unix JSON-RPC) plus an event-driven MM runner.

**Prefer the C++ gateway** (`../quant/cpp/venues/deribit/gateway`) when available — same Unix socket RPC surface,
lower latency. Point the runner at it with `DERIBIT_GATEWAY_URL`.

Python defaults remain **testnet** + **paper** (`DERIBIT_MM_LIVE_ORDERS=0`). Production URL
requires `DERIBIT_USE_PROD=1`. The C++ binary defaults `DERIBIT_USE_PROD=1` (prod keys in
`~/.env`); keep `DERIBIT_MM_LIVE_ORDERS=0` unless intentionally flipping live.

`example.py` is an **archival** REST/poll sample — do not run it; the ported engine
lives under `quant/python/strategies/deribit_mm/strategy/`.

## Layout

```
deribit/                     # docs + deploy helpers + stubs
  example.py                 # archival reference only
  pyproject.toml             # package root note — code in quant/
  README.md
  docs/
  deploy/                    # systemd templates + wait_gateway_healthy.sh
  tests/
  gateway-cpp/README.md      # stub → quant
  deribit_mm/README.md       # stub → quant

quant/cpp/venues/deribit/gateway/     # C++ gateway (preferred)
quant/python/strategies/deribit_mm/   # strategy package
```

## Install

```bash
export PYTHONPATH=/home/dev/dev/lab/quant/python/strategies
# optional editable: adjust pyproject packages to quant path, or rely on PYTHONPATH
cd /home/dev/dev/lab/deribit
pip install -e ".[dev]"   # may need package path update; prefer PYTHONPATH for systemd
```

## C++ gateway (preferred)

```bash
cd /home/dev/dev/lab/quant/cpp/venues/deribit/gateway
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
# binary: build/deribit-gateway-cpp
# unit:   lab/deribit/deploy/deribit-gateway-cpp.service
```

See [quant gateway README](../quant/cpp/venues/deribit/gateway/README.md). Runner:

```bash
export PYTHONPATH=/home/dev/dev/lab/quant/python/strategies
export DERIBIT_GATEWAY_URL=unix:///tmp/deribit-gateway.sock
export DERIBIT_USE_PROD=1          # match C++ / prod keys
export DERIBIT_MM_LIVE_ORDERS=0    # never flip casually on prod
python -m deribit_mm.runner
```

## Environment

See [docs/ENV.md](docs/ENV.md). Required for authenticated channels (aliases accepted):

| Variable | Default | Meaning |
|----------|---------|---------|
| `DERIBIT_API_KEY` / `DERIBIT_API_SECRET` | _(empty)_ | Preferred API credentials (matches `.env`) |
| `DERIBIT_CLIENT_ID` / `DERIBIT_CLIENT_SECRET` | _(empty)_ | Alias pair |
| `DERIBIT_KEY` / `DERIBIT_SECRET` | _(empty)_ | Alias pair (`example.py`) |
| `DERIBIT_GATEWAY_URL` | `unix:///tmp/deribit-gateway.sock` | Gateway listen / client URL |
| `DERIBIT_MM_LIVE_ORDERS` | `0` | `1` enables real order RPCs |
| `DERIBIT_USE_PROD` | `0` (Python) / `1` (C++ binary) | Production Deribit WSS |

## Entry points

```bash
deribit-gateway              # Python owns WS + Unix RPC
../quant/cpp/venues/deribit/gateway/build/deribit-gateway-cpp   # C++ (preferred)
deribit-mm                   # strategy runner (paper by default)
```

## Safety

- Never commit secrets.
- Keep `DERIBIT_MM_LIVE_ORDERS=0` until a deliberate live flip (testnet first if possible).
- With prod keys, set `DERIBIT_USE_PROD=1` for the Python path; C++ already defaults on.
- **Do not** enable live orders in systemd by default.
