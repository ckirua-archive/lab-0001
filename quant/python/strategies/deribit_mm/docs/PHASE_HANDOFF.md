# Phase handoff — deribit-mm

Living notes for multi-wave build. Defaults: **testnet**, **`DERIBIT_MM_LIVE_ORDERS=0`**.

---

## Wave 1 — Scaffold (Agent 3)

**Status:** complete.

- Installable package (`pyproject.toml`), `README.md`, `docs/ENV.md`
- Gateway / runner stubs → filled in Waves 2–3
- `example.py` left archival

---

## Wave 1 — WS client (Agent 1 + orchestrator fixes)

**Status:** complete (`w1-ws-client`).

- `deribit_mm/ws_client.py` — Deribit v2 WSS; testnet default; `DERIBIT_USE_PROD=0`
- Auth env (prefer `.env` names): `DERIBIT_API_KEY`/`SECRET` → `DERIBIT_CLIENT_*` → `DERIBIT_KEY`/`SECRET`
- `public/auth`: `client_credentials` (default, mercat-shaped), optional `client_signature`, `refresh_token`
- Auth failure is non-fatal (public BTC futures still subscribe)
- Cancel-on-disconnect enabled when authed
- Orchestrator fixes: bootstrap RPC drain, book change-stream parse (`["new", px, amt]`), message-handler isolation
- Tests: `tests/test_ws_client.py` (+ parse smoke)

### Auth reference note

- Searched `/home/dev/dev/arathi/python` — no Deribit RestClient; HMAC at `src/arathi/crypto/hashes/hmac.pyx`
- Deribit WS auth pattern: `dev/mercat/python/src/mercat/adapters/deribit/auth.pyx`, `examples/exchange/deribit/ws_auth.py`

---

## Wave 1 — Strategy (Agent 2 + orchestrator)

**Status:** complete (`w1-strategy`).

- `deribit_mm/strategy/features.py` — Bollinger without pandas
- `deribit_mm/strategy/engine.py` — layered quotes ≤5/side, EWMA vol, TTE limits, BB gate
- `tests/test_strategy_engine.py` — synthetic book/account (no network)

---

## Wave 2a — Unix JSON-RPC gateway

**Status:** complete.

- `deribit_mm/gateway/{rpc,server,handlers,client}.py`
- Methods: `health`, `instruments`, `bbo`, `book`, `positions`, `open_orders`,
  `buy` / `sell` / `edit` / `cancel` / `cancel_all`
- When `DERIBIT_MM_LIVE_ORDERS=0` (default): order mutators return `{dry_run: true}`
- Entry: `python -m deribit_mm.gateway.server` / `deribit-gateway`

---

## Wave 2b — Event loop + runner

**Status:** complete.

- `deribit_mm/event_loop.py` — wake/coalesce; mid-drift + fill/idle requote gates
- `deribit_mm/runner.py` — wires `GatewayClient` + `MarketMakerEngine`; paper default
- `DERIBIT_MM_RUN_SECONDS` for timed smoke; cancel-all on stop (dry when paper)

---

## Wave 3 — Deploy / ops

**Status:** complete.

- `deploy/deribit-gateway.service`, `deploy/deribit-mm.service` (PartOf gateway)
- `deploy/wait_gateway_healthy.sh`
- COD on WS session open (when authed); cancel-all on MM stop / unit ExecStop

### Testnet paper smoke (2026-08-20)

- Gateway up on `unix:///tmp/deribit-gateway-smoke.sock`; health OK; 13 BTC futures
- MM paper ~60s with dry-run buy/sell layers; `mm_exit=0`
- **Auth note:** env keys returned `13004 invalid_credentials` on testnet (likely prod keys).
  Public MD + paper path still worked. For private channels / live, use **testnet** API keys.

---

## Wave 4 — Verify

**Status:** complete.

- `pytest` — **42 passed** (ws parse, strategy, event_loop coalesce, gateway RPC)
- `DERIBIT_MM_LIVE_ORDERS` left at **0**

### Flip live orders on testnet

```bash
# 1) Testnet API keys (not prod) — prefer .env names
export DERIBIT_USE_PROD=0
export DERIBIT_API_KEY="…testnet client id…"
export DERIBIT_API_SECRET="…testnet secret…"
# Aliases also work: DERIBIT_CLIENT_ID/SECRET or DERIBIT_KEY/SECRET

# 2) Start gateway, confirm health.authed=true
python -m deribit_mm.gateway.server

# 3) Enable live order RPCs (still testnet)
export DERIBIT_MM_LIVE_ORDERS=1
python -m deribit_mm.runner
# or: systemctl --user start deribit-gateway.service deribit-mm.service
```

Production URL still requires `DERIBIT_USE_PROD=1` **and** an explicit later go-ahead — not enabled by this plan.

---

## Tree (final)

```
deribit/
  example.py
  pyproject.toml
  README.md
  docs/{ENV.md,PHASE_HANDOFF.md}
  deribit_mm/
    ws_client.py
    event_loop.py
    runner.py
    gateway/{rpc,server,handlers,client}.py
    strategy/{engine,features}.py
  gateway-cpp/                 # Phase 1 C++ (preferred)
  deploy/{deribit-gateway.service,deribit-gateway-cpp.service,deribit-mm.service,wait_gateway_healthy.sh}
  tests/
```

---

## Phase 1 — C++ gateway (`gateway-cpp/`)

**Status:** complete (2026-08-20).

- OpenSSL TLS + RFC6455 WSS + Unix JSON-RPC (poll wait; not a Kraken `gateway-cpp` fork)
- Prod WSS default for this binary (`DERIBIT_USE_PROD` default **1**); testnet with `=0`
- Auth: `public/auth` `client_credentials` via `DERIBIT_API_KEY`/`SECRET` (+ aliases)
- Public MD: BTC futures book/ticker → in-process cache; private orders/fills/positions when authed
- RPC methods match Python: health, instruments, bbo, book, positions, open_orders, buy/sell/edit/cancel/cancel_all
- `DERIBIT_MM_LIVE_ORDERS=0` dry-run default; systemd unit keeps live **off**
- Cancel-on-disconnect on auth; cancel_all on stop only if live
- Optional `DERIBIT_GATEWAY_SHM_NOTIFY=1` (eventfd + seq); full packed notify ring deferred
- Unit: `deploy/deribit-gateway-cpp.service`
- Build: `gateway-cpp/build/deribit-gateway-cpp`; unit tests for auth/RPC/book parse

### How Python points at C++

```bash
export DERIBIT_GATEWAY_URL=unix:///tmp/deribit-gateway.sock
export DERIBIT_USE_PROD=1
export DERIBIT_MM_LIVE_ORDERS=0
# start C++ gateway, then:
python -m deribit_mm.runner
```

### Live-order warning

Setting `DERIBIT_MM_LIVE_ORDERS=1` with prod keys sends **real** Deribit orders.
Do not flip in systemd. Keep dry-run unless deliberately trading.

---

## ULL Wave 1–2 — io_uring + SHM + runner pin (2026-08-20)

**Status:** complete (`w1-iouring`, `w1-shm`, `w1-runner`, `w2-orch`).

### Delivered

| Piece | Detail |
|-------|--------|
| io_uring | `IoUringReactor` + `TlsSocket` wait; `DERIBIT_GATEWAY_IO_URING=1` default; poll fallback |
| SHM notify | Packed SPSC + futex (`deribit_gateway_notify`); kinds book/ticker/order/fill/position |
| SHM MD | BBO tick ring (`deribit_gateway_md`); publish on book/ticker upsert |
| Binder | `libderibit_gateway_shm.so` + `deribit_mm/shm_binder.py`; `gateway/shm_notify.py` prefers binder |
| Runner | Default `unix:///tmp/deribit-gateway.sock`; SHM wake in `event_loop`; `LIVE_ORDERS=0` |
| Systemd | `deribit-gateway-cpp.service`: PROD + IO_URING + SHM + SHM_NOTIFY + LIVE=0 + `EnvironmentFile=-/home/dev/.env`; `deribit-mm.service` PartOf cpp unit |

### Verify

- `ctest` (Release): **5/5 passed** (auth, rpc, market, io_uring, shm_rings)
- `pytest`: **51 passed**
- Prod soak ~90s (`DERIBIT_MM_LIVE_ORDERS=0`): health `authed=true`, 13 BTC futures, BBO live, SHM wakes+MD ticks, ~470 dry-run requotes, `cancel_all` dry on stop
- Wake bench (`gateway-cpp/bench/bench_wake_to_rpc.py`, live): **post-wake drain p50=0.019 ms, p99=0.070 ms** (PASS &lt; 1 ms). Full wait→drain p99 includes venue tick spacing (~100–200 ms) — not a processing regression.

### Binary / start

```bash
# Build
cmake -S gateway-cpp -B gateway-cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build gateway-cpp/build -j
ctest --test-dir gateway-cpp/build --output-on-failure

# User units (after linking deploy/*.service into ~/.config/systemd/user/)
systemctl --user daemon-reload
systemctl --user start deribit-gateway-cpp.service
systemctl --user start deribit-mm.service
# or foreground:
# ./gateway-cpp/build/deribit-gateway-cpp
# DERIBIT_USE_PROD=1 DERIBIT_MM_LIVE_ORDERS=0 python -m deribit_mm.runner
```

### Live-order flip (warning only — do **not** enable in this wave)

```bash
# DANGER: prod keys + LIVE_ORDERS=1 → real Deribit orders
export DERIBIT_MM_LIVE_ORDERS=1
# Prefer editing a one-shot override, never the committed unit defaults.
```

---

## ull-core Phase 3 — python/core ull_shm (2026-08-20)

**Status:** complete.

- Shared ctypes binder: `lab/quant/python/core/ull_shm.py` (`ShmBinder` / `ShmVenueConfig`)
- Thin venue wrappers: `deribit_mm.shm_binder`, `hip3_mm.shm_binder`, `okx_mm.shm_binder`
- Public APIs + C ABI (`deribit_shm_*` / `hip3_shm_*` / `okx_shm_*`) + env prefixes unchanged
- Obsolete venue `cmake/*Shm.cmake` / okx `shm/` standalone stubs fatal-error → use libull via root CMake
- Docs: `quant/docs/ARCHITECTURE.md`, venue READMEs, `quant/python/core/README.md`, `cpp/core/README.md`
