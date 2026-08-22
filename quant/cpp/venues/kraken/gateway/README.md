# kraken-gateway-cpp

Kraken Futures (and Spot) Unix JSON-RPC gateway relocated from `lab/stink-quoter/gateway-cpp`.

**Binary:** `build/kraken-gateway-cpp`  
**Default socket:** `$XDG_RUNTIME_DIR/kraken-gateway.sock` (`unix://…`)  
**SHM binder:** `build/libkraken_gateway_shm.so` (C ABI `kraken_shm_*`; legacy `stink_shm_*` aliases retained)  
Override binder path via `KRAKEN_GATEWAY_SHM_LIB`.

Internal C++ namespace/include path remains `stink_gateway` / `stink::gateway` pending a later libull re-port (deferred).

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-16
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

## Run (smoke)

```bash
# Credentials: KRAKEN_KEY / KRAKEN_SECRET (or FUTURES_* variants) from ~/.env
KRAKEN_GATEWAY_OWN_DEADMAN=0 KRAKEN_GATEWAY_FUTURES_PRIVATE_WS=0 \
  ./build/kraken-gateway-cpp --url "unix://${XDG_RUNTIME_DIR}/kraken-gateway.sock"
```

## Env knobs

Prefer **`KRAKEN_GATEWAY_*`**. Each knob also accepts the legacy **`STINK_GATEWAY_*`** alias.

| Knob (suffix) | Default | Notes |
|---|---|---|
| `URL` | `$XDG_RUNTIME_DIR/kraken-gateway.sock` | Also `--url` |
| `SHM` / `SHM_NOTIFY` | off | POSIX RPC + notify rings |
| `OWN_DEADMAN` | on | Futures cancel-after renew |
| `HTTP_BACKEND` | `iouring` | curl rejected |
| `RPC_IOURING` | on | Unix RPC reactor |
| `METRICS` | off | TSC histograms |
| `WS_IOURING` | on | Private WSS readiness |
| `SHM_REQ` / `SHM_RESP` | `kraken_gateway_req` / `_resp` | |

Feature flags (`FUTURES_PRIVATE_WS`, `SPOT_PRIVATE_WS`, `MD_VIA_GATEWAY`, `FUTURES_DEADMAN_S`, …) prefer `KRAKEN_GATEWAY_*`, then `KRAKEN_*`, then `STINK_*`.

API keys stay **`KRAKEN_*`** only (loaded from `~/.env`).

## Systemd (user)

Unit source: `deploy/kraken-gateway-cpp.service`

```bash
install -m 644 deploy/kraken-gateway-cpp.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now kraken-gateway-cpp.service
journalctl --user -u kraken-gateway-cpp -f
```

Pairs with `kraken-mm.service` (`KRAKEN_MM_LIVE_ORDERS=0` by default). Do not
unmask `stink-quoter-*`. See `quant/deploy/POLICY.md`.

## Futures RPC surface (preserved)

`health`, tickers / instrument meta, `futures.open_positions`, `futures.open_orders`, `futures.fills_since`, `futures.send_order`, `futures.edit_order`, `futures.cancel_order`, `futures.cancel_all_orders`, `futures.arm_deadman` / `futures.cancel_all_orders_after`.
