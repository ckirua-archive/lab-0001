# stink-gateway (C++26)

Wire-compatible replacement for `python -m stink_quoter.gateway`:
JSON-RPC over Unix/TCP, shared rate limiter, spot+futures REST, futures private WS,
and **new** spot private WS v2 (`executions` + `balances`).

## Build

```bash
cd gateway-cpp
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-16
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Binary: `build/stink-gateway`

Toolchain: `g++-16 -std=c++26 -freflection`, liburing, OpenSSL, libcurl, nlohmann_json.

## Run

```bash
# Isolated smoke (no live WS / deadman)
STINK_FUTURES_PRIVATE_WS=0 STINK_SPOT_PRIVATE_WS=0 STINK_GATEWAY_OWN_DEADMAN=0 \
  ./build/stink-gateway --url unix:///tmp/stink-gw.sock

# Production-shaped (credentials from ~/.env)
./build/stink-gateway --url unix://$XDG_RUNTIME_DIR/stink-quoter-gateway.sock \
  --log-file ../logs/stink-gateway-cpp.log
```

Env kill-switches:

| Variable | Default | Role |
|----------|---------|------|
| `STINK_FUTURES_PRIVATE_WS` | on | Futures private WSS caches |
| `STINK_SPOT_PRIVATE_WS` | on | Spot auth WSS v2 |
| `STINK_GATEWAY_OWN_DEADMAN` | on | Futures cancel-after renew loop |
| `STINK_GATEWAY_METRICS` | off | TSC/chrono latency histograms |

## systemd

- Stock Python unit: `deploy/stink-quoter-gateway.service` (unchanged ExecStart).
- C++ shadow unit: `deploy/stink-quoter-gateway-cpp.service` (`Conflicts=` Python).
- Drop-in override: `deploy/stink-quoter-gateway-cpp.drop-in.conf`.

Do **not** run both on the same socket.

## Bench

```bash
STINK_GATEWAY_METRICS=1 ./build/bench_local_ping 2000
```

Targets (from migration plan): JSON-RPC ping p99 &lt; 100µs; shm+SBE ping p99 &lt; 5–10µs.

## Layout

- `src/rpc` — JSON-RPC + io_uring accept loop
- `src/rest` — spot/futures HTTPS (libcurl)
- `src/ws` — RFC6455 + TLS; futures + spot private feeds
- `src/handlers` — method table parity with Python `handlers.py`
- `src/shm` + `include/.../sbe_ping.hpp` — phase-2 SPSC ring + SBE ping codecs
- `sbe/stink-gateway.xml` — schema sketch (hand-written flyweights used in-tree)

## Deferred vs plan

- Spot/futures **WS order entry** (Phase 3) — REST writes only.
- Full futures OHLC chart path parity (returns empty; history/tickers wired).
- Python cffi binder for SBE rings (hooks + ring exist; binder thin wrapper TBD).
- OpenSSL readiness-mode on io_uring for HTTPS (REST uses curl; WSS uses blocking TLS threads).
