# OKX C++26 ULL gateway

Greenfield scaffold (Agent S). Patterns from `lab/hip3` / `lab/deribit` — not a Kraken fork.

## Defaults

| Env | Default |
|-----|---------|
| `OKX_GATEWAY_IO_URING` | `1` |
| `OKX_LIVE_ORDERS` | `0` (dry-run) |
| `OKX_GATEWAY_URL` | `unix:///tmp/okx-gateway.sock` |

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Binary: `build/okx-gateway-cpp`
