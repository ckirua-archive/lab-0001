# Phase handoff — hip3 gateway-cpp

Living notes for multi-wave build. Defaults: **prod MD read-only**, **`HL_LIVE_ORDERS=0`**.

---

## Wave 1 — parallel modules

**Status:** complete (merged in Wave 2).

| Agent | Deliverable |
|-------|-------------|
| S | C++26 CMake, io_uring TLS, Unix RPC `ping`, `hip3-gateway-cpp` |
| A | `hl_sign` L1 EIP-712 (msgpack→Keccak→secp256k1); offline mercat parity `test_hl_sign` |
| W | HIP-3 WSS `xyz` `l2Book(fast)` + `trades`; market cache; parse tests |
| H | HTTPS `/info` + `/exchange` (io_uring keep-alive); dry `place`/`cancel` |
| M | SHM notify + MD SPSC rings; `libhip3_gateway_shm.so`; `hip3_mm.shm_binder` |

---

## Wave 2 — orchestrator integrate

**Status:** complete.

1. Merged CMake Release + full ctest
2. MD publish → SHM (`try_publish_md` + `NotifyKind::Book/Ticker`); WS wired in `main`; dry OE via Unix RPC
3. `deploy/hip3-gateway-cpp.service`, `docs/PHASE_HANDOFF.md`, `docs/ENV.md`
4. Prod **read-only** soak 60–120s (`HL_LIVE_ORDERS=0`)
5. Local notify wake bench (`bench/bench_wake_to_rpc.py`); note submit is HTTPS-bound

### Binary

`/home/dev/dev/lab/quant/cpp/venues/hip3/gateway/build/hip3-gateway-cpp`

### Start (foreground)

```bash
export HL_LIVE_ORDERS=0
export HL_GATEWAY_URL=unix:///tmp/hip3-gateway.sock
/home/dev/dev/lab/quant/cpp/venues/hip3/gateway/build/hip3-gateway-cpp
```

### Start (systemd user)

```bash
systemctl --user enable --now /home/dev/dev/lab/quant/cpp/venues/hip3/gateway/deploy/hip3-gateway-cpp.service
# or: cp deploy/hip3-gateway-cpp.service ~/.config/systemd/user/ && systemctl --user daemon-reload && systemctl --user start hip3-gateway-cpp
```

### LIVE warning

**Do not set `HL_LIVE_ORDERS=1` unless you intentionally want real Hyperliquid `/exchange` posts.** Default and systemd unit keep LIVE=0 (dry-run signed payloads only).

### Non-goals (still)

- Forking Kraken/`stink-gateway` venue wire
- Enabling live orders in CI/units
- Full RWA cross-venue strategy inside the gateway
- ClickHouse MCP

### Prod read-only soak (2026-08-20)

- ~88s on `unix:///tmp/hip3-gateway-w2-soak.sock`; `HL_LIVE_ORDERS=0`
- HIP-3 `xyz` universe **115** coins; `ws_connected=true`; book_updates≈16k
- BBO sample `xyz:XYZ100` ok; dry `place`/`cancel` returned `dry_run=true`, `posted=false`
- io_backend=`io_uring`, http_backend=`iouring`

### Local wake bench (2026-08-20)

- `python3 gateway-cpp/bench/bench_wake_to_rpc.py` (self notify ring)
- post_wake_drain_ms n=400 **p50≈0.005 ms p99≈0.04 ms** (PASS < 1 ms)
- wait→drain includes publish cadence (~1 ms); `/exchange` submit is HTTPS-bound

---

## ull-core Phase 3 — python/core ull_shm (2026-08-20)

**Status:** complete.

- Shared ctypes binder: `lab/quant/python/core/ull_shm.py` (`ShmBinder` / `ShmVenueConfig`)
- Thin venue wrappers: `deribit_mm.shm_binder`, `hip3_mm.shm_binder`, `okx_mm.shm_binder`
- Public APIs + C ABI (`deribit_shm_*` / `hip3_shm_*` / `okx_shm_*`) + env prefixes unchanged
- Obsolete venue `cmake/*Shm.cmake` / okx `shm/` standalone stubs fatal-error → use libull via root CMake
- Docs: `quant/docs/ARCHITECTURE.md`, venue READMEs, `quant/python/core/README.md`, `cpp/core/README.md`
