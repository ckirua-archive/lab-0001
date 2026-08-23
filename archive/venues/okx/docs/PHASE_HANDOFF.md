# Phase handoff — OKX gateway-cpp

Living notes for multi-wave build. Defaults: **prod MD read-only**, **`OKX_LIVE_ORDERS=0`**.

Hyperliquid MD already lives in `lab/quant/cpp/venues/hip3/gateway` — Wave-2 only smoke-verifies; no HL rebuild.

---

## Wave 1 — parallel modules

**Status:** complete (merged in Wave 2).

| Agent | Deliverable |
|-------|-------------|
| S | C++26 CMake, io_uring TLS, Unix RPC `ping`/`health`, `okx-gateway-cpp` |
| A | `okx_auth` HMAC-SHA256 + passphrase (REST + WS login); offline `test_okx_auth` |
| W | Public WSS `bbo-tbt` + `trades`; `market_cache`; parse/smoke tests |
| H | Private WS login + dry place/amend/cancel; REST instruments/time (`http_iouring`) |
| M | SHM notify + MD SPSC; `libokx_gateway_shm.so`; `okx_mm.shm_binder` |

---

## Wave 2 — orchestrator integrate

**Status:** complete.

1. Merged CMake Release + full ctest
2. MD publish → SHM (`try_publish_md` + `NotifyKind::Book/Ticker`); dry OE via Unix RPC
3. `deploy/okx-gateway-cpp.service`, `docs/PHASE_HANDOFF.md`, `docs/ENV.md`
4. Prod **read-only** MD soak 60–120s (`OKX_LIVE_ORDERS=0`)
5. Local notify wake bench; note OE is WS/REST network-bound
6. HL MD smoke-only (hip3 ctest / binary present) — no HL rebuild

### Binary

`/home/dev/dev/lab/quant/cpp/venues/okx/gateway/build/okx-gateway-cpp`

### Start (foreground)

```bash
export OKX_LIVE_ORDERS=0
export OKX_GATEWAY_URL=unix:///tmp/okx-gateway.sock
export OKX_INST_IDS=BTC-USDT-SWAP
/home/dev/dev/lab/quant/cpp/venues/okx/gateway/build/okx-gateway-cpp
```

### Start (systemd user)

```bash
systemctl --user enable --now /home/dev/dev/lab/quant/cpp/venues/okx/gateway/deploy/okx-gateway-cpp.service
# or: cp deploy/okx-gateway-cpp.service ~/.config/systemd/user/ && systemctl --user daemon-reload && systemctl --user start okx-gateway-cpp
```

### LIVE warning

**Do not set `OKX_LIVE_ORDERS=1` unless you intentionally want real OKX private-WS order posts.** Default and systemd unit keep LIVE=0 (dry-run only).

### Non-goals (still)

- Forking Kraken/`stink-gateway` venue wire
- Enabling live orders in CI/units
- Rebuilding Hyperliquid MD
- OKX FIX
- ClickHouse MCP / strategy MM inside gateway

### Prod read-only soak (2026-08-20)

- ~140s on `unix:///tmp/okx-gateway-w2-soak.sock`; `OKX_LIVE_ORDERS=0`
- `OKX_INST_IDS=BTC-USDT-SWAP`; `ws_public_connected=true`; book_updates≈3.2k; trade_updates≈1.6k
- BBO sample BTC-USDT-SWAP ok (`bbo-tbt`); dry `place`/`cancel` returned `dry_run=true`, `posted=false`
- io_backend=`io_uring`, http_backend=`iouring`, shm/notify on
- Private WSS connect skipped for soak (`OKX_WS_PRIVATE_CONNECT=0`); dry OE still via Unix RPC

### Local wake bench (2026-08-20)

- `python3 gateway-cpp/bench/bench_wake_to_rpc.py` (self notify ring)
- post_wake_drain_ms n=400 **p50≈0.005 ms p99≈0.03 ms** (PASS < 1 ms)
- wait→drain includes publish cadence (~1 ms); OE place/cancel is private-WS / REST network-bound

### HL MD smoke (2026-08-20)

- Existing `hip3-gateway-cpp` binary + `test_hl_ws_smoke` (offline skip/pass); MD sources + SHM publish path present
- **No HL rebuild**

---

## ull-core Phase 3 — python/core ull_shm (2026-08-20)

**Status:** complete.

- Shared ctypes binder: `lab/quant/python/core/ull_shm.py` (`ShmBinder` / `ShmVenueConfig`)
- Thin venue wrappers: `deribit_mm.shm_binder`, `hip3_mm.shm_binder`, `okx_mm.shm_binder`
- Public APIs + C ABI (`deribit_shm_*` / `hip3_shm_*` / `okx_shm_*`) + env prefixes unchanged
- Obsolete venue `cmake/*Shm.cmake` / okx `shm/` standalone stubs fatal-error → use libull via root CMake
- Docs: `quant/docs/ARCHITECTURE.md`, venue READMEs, `quant/python/core/README.md`, `cpp/core/README.md`
