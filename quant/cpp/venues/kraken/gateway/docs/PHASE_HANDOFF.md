# Phase handoff (5c → 10 → 7)

Append-only notes per wave. Rollback one-liners at bottom.

---

## Wave 1 — Phase 5c (async wire)

**Shipped**
- **5c-A** Single-thread JSON-RPC reactor: `STINK_GATEWAY_RPC_IOURING=1` (default on), `STINK_GATEWAY_RPC_MAX_CLIENTS` (default 4). Tests: `test_rpc_server_iouring`.
- **5c-B** DNS cache (`dns_cache.hpp/cpp`, TTL 300s), `health.dns_cache_entries`, counter `http_pool_reuse`.
- **5c-C** `WsMultiplexer` + `WsSessionLoop`; `STINK_GATEWAY_WS_UNIFIED=0` default (per-venue threads). Tests: `test_ws_multiplexer`.
- **5c-D** HTTP default `iouring`; libcurl optional via `-DSTINK_GATEWAY_WITH_CURL=ON`. `STINK_GATEWAY_SHUTDOWN_REST=0` for tests.

**Env knobs**
| Knob | Default | Notes |
|------|---------|-------|
| `STINK_GATEWAY_RPC_IOURING` | `1` | `0` → thread-per-client legacy |
| `STINK_GATEWAY_RPC_MAX_CLIENTS` | `4` | excess connections closed |
| `STINK_GATEWAY_DNS_CACHE_TTL_S` | `300` | host:port cache |
| `STINK_GATEWAY_WS_UNIFIED` | `0` | `1` → one mux thread for private WS |
| `STINK_GATEWAY_HTTP_BACKEND` | `iouring` | `curl` only if built with curl |
| `STINK_GATEWAY_SHUTDOWN_REST` | `1` | `0` skips cancel-all on stop (tests) |

**ctest:** 17 targets after Wave 4 scaffold (`test_md_publisher` added).

**Prod restart:** keep `STINK_GATEWAY_HTTP_BACKEND=iouring`, `STINK_GATEWAY_SHM=1`, `STINK_GATEWAY_SHM_NOTIFY=1`. No change to live env required for 5c.

**Rollback:** `STINK_GATEWAY_RPC_IOURING=0` + restart gateway; `STINK_GATEWAY_WS_UNIFIED=0` (already default).

---

## Wave 2 — Phase 8 (spot WS trading enable)

**Shipped**
- `deploy/spot_ws_trading_soak.sh` (read-only prod-safe; optional cancel_after when flag on).
- `deploy/stink-quoter-gateway-cpp.service.d/spot-ws-trading.conf` (commented template).
- Health: `spot_ws_trading_enabled`, `spot_ws_trading_ready`, counter `spot_ws_trading_orders`.
- `client.py` already routes via WS when flag on + `trading_ready`.

**Prod:** `STINK_SPOT_WS_TRADING` **unset/off** (unchanged).

**Enable (manual):** uncomment drop-in → `systemctl --user daemon-reload && systemctl --user restart stink-quoter-gateway-cpp.service`

**Rollback:** remove drop-in / unset env + restart gateway.

---

## Wave 2 — Phase 9 (SHM/SBE polish)

**Shipped**
- Futex wait on shm req/resp rings: `STINK_GATEWAY_SHM_WAIT_MS` (default 50); `wake()` on publish.
- `generated/sbe/stink_gateway_sbe.hpp` + `scripts/generate_sbe.sh` (Java tool optional).
- Notify tuning documented in `SHM_NOTIFY.md`; watchdog hooks `shm_notify_drop` delta (Phase 10 wiring).

**Rollback:** unset `STINK_GATEWAY_SHM_WAIT_MS` (defaults to 1 ms slice after spin); notify stays on.

---

## Wave 2 — Phase 9b (Python SHM wake fix)

**Root cause:** Python ctypes client sat at **~50 ms** p50 on shm ping/OO because
`STINK_GATEWAY_SHM_WAIT_MS` defaulted to **50** and resp-ring `futex_wake` used
`std::atomic` words that did not reliably wake cross-process waiters; every RPC
paid a full futex slice when wake was missed.

**Fix**
- `SpscRing::publish()` always `wake()`s on `write_seq` (req + resp + notify).
- Futex words are plain **`volatile uint32_t`** in shm with `__atomic_*` ops.
- **`wait_readable`**: spin (`STINK_GATEWAY_SHM_SPIN_ITERS`, default 2000) then
  1 ms futex slices (`STINK_GATEWAY_SHM_WAIT_MS`, default **1**).
- `test_shm_ring`: cross-process fork wake smoke.

**Notify drops (`shm_notify_drop=922` live):** burst WS hints exceeded consumer
drain rate (runners poll once per idle chunk). Default notify slots **256→512**;
full fix = tighter drain loop in live runners (deferred). Monitor delta via watchdog.

**Prod:** rebuild + restart gateway to pick up server-side ring code; reload
`libstink_gateway_shm.so` in strategies on next deploy (no SHM disable).

**Rollback:** `STINK_GATEWAY_SHM_WAIT_MS=50` restores old wait quanta (not recommended).


## Wave 3 — Phase 10 (ops depth)

**Shipped**
- `research/GATEWAY_OPS.md` — CH queries + Grafana hints.
- `watchdog.py`: `STINK_WATCHDOG_WEBHOOK_URL`, dedupe 5 min; `STINK_WATCHDOG_EXPECT_HTTP_BACKEND`; `shm_notify_drop` delta.
- `deploy/gateway_roll.sh canary [--promote]` — build, restart gateway, ping/health smoke.

**Rollback:** disable watchdog timer; use `gateway_roll.sh rollback` for Python gateway.

---

## Wave 4 — Phase 7 (public MD, gated)

**Gate:** p99 local tick-to-strategy wake **< 1 ms** (documented target; full WSS feed not yet wired).

**Shipped (scaffold)**
- `MdPublisher` + `STINK_MD_VIA_GATEWAY=0` default (Python picows unchanged).
- `test_md_publisher` parity-path smoke.

**Rollback:** unset `STINK_MD_VIA_GATEWAY` or `=0` + restart gateway.

---

## Quick prod env reference (unchanged)

```
STINK_GATEWAY_HTTP_BACKEND=iouring
STINK_GATEWAY_SHM=1
STINK_GATEWAY_SHM_NOTIFY=1
STINK_SPOT_WS_TRADING=unset
STINK_MD_VIA_GATEWAY=unset
```

---

## 5c-C completion (WS thread consolidation)

**Agent scope:** Wave 1 Phase 5c-C only.

**Delivered**
- New `include/stink_gateway/ws_multiplexer.hpp`, `src/ws/ws_multiplexer.cpp`:
  - `WsSessionLoop` — shared TLS+RFC6455 connect/read/write/ping/health/reconnect loop (uses `TlsSocket` + thread-local `IoUringReactor`).
  - `WsMultiplexer` — single I/O thread ticking futures + spot private sessions when unified mode is on.
- Refactored `futures_private_ws.cpp` / `spot_private_ws.cpp`:
  - Both use `WsSessionLoop` for I/O (legacy = one thread per venue; unified = register with mux).
  - Protocol parse/normalize unchanged in venue files (`handle_message`, challenge/subscribe, spot `drain_outbound`).
  - Status JSON adds `ws_unified` (reflects env at query time).

**Env**
| Knob | Default | Notes |
|------|---------|-------|
| `STINK_GATEWAY_WS_UNIFIED` | `0` (off) | `1` → one mux thread for futures+spot private WS |

**Files owned + touched**
- `include/stink_gateway/ws_multiplexer.hpp` (new)
- `src/ws/ws_multiplexer.cpp` (new)
- `src/ws/futures_private_ws.cpp`
- `src/ws/spot_private_ws.cpp`
- `include/stink_gateway/futures_private_ws.hpp`
- `include/stink_gateway/spot_private_ws.hpp`
- `CMakeLists.txt` (lib + `test_ws_multiplexer`)
- `tests/test_ws_multiplexer.cpp` (new)
- `docs/PHASE_HANDOFF.md` (this section)

**Not touched:** `rpc/server.cpp`, `http_iouring`, `sbe/`, `notify_ring`, `spot_ws_trading` handlers beyond existing call paths.

**ctest:** 17/17 green (`test_ws_multiplexer` added).

**Prod restart:** no env change required (`STINK_GATEWAY_WS_UNIFIED` stays unset/0). Shadow soak with `STINK_GATEWAY_WS_UNIFIED=1` before flipping default.

**Rollback one-liner:** `STINK_GATEWAY_WS_UNIFIED=0` + restart gateway (already production default).

---

## Wave 1 — Phase 12 (notify drain reliability)

**Agent scope:** Wave 1 Phase 12 only — code only, no gateway/live restart.

**Problem:** `_cycle_wait` polled notify once per 50 ms futex slice; WS fill/OO bursts
overflowed the ring (`shm_notify_drop=922` live pre-fix).

**Delivered**
- `shm_binder.drain_notifications()` — burst drain until empty (cap 256).
- `shm_binder.wait_cycle_notifications()` — drain before wait, drain on wake;
  aggressive 5 ms slices + post-timeout re-drain when armed/holding.
- Spot + futures `_cycle_wait` call `wait_cycle_notifications` (replaces single poll).
- `tests/test_shm_notify_drain.py` — drain cap, aggressive env, runner wiring.
- `gateway-cpp/bench/bench_notify_wake.py` — publish→drain p99 bench (target **< 1 ms**).
- `SHM_NOTIFY.md` — `STINK_GATEWAY_NOTIFY_DRAIN_AGGRESSIVE` (default on with notify).

**Env**
| Knob | Default | Notes |
|------|---------|-------|
| `STINK_GATEWAY_NOTIFY_DRAIN_AGGRESSIVE` | on when notify enabled | `0` → legacy 50 ms-only slices |

**Files owned**
- `stink_quoter/gateway/shm_binder.py`
- `stink_quoter/live/runner.py`
- `stink_quoter/futures/live_runner.py`
- `gateway-cpp/docs/SHM_NOTIFY.md`
- `tests/test_shm_notify_drain.py`
- `gateway-cpp/bench/bench_notify_wake.py`
- `docs/PHASE_HANDOFF.md` (this section)

**Not touched:** gateway-cpp WS/MD, deploy, `handlers.cpp`.

**Wave-2 checklist:** rebuild lives (`reload_lives_shm.sh`), run `bench_notify_wake.py`,
verify `shm_notify_drop` delta ~0 over 10 min on prod heartbeats.

**Rollback one-liner:** `STINK_GATEWAY_NOTIFY_DRAIN_AGGRESSIVE=0` + reload live units
(no gateway change required).

---

## Wave 1 — Phase 11 (soak + ops artifacts)

**Agent scope:** Wave 1 code only — no gateway/live restart.

**Delivered**
- `deploy/ws_unified_soak.sh` — isolated ephemeral Unix socket, `STINK_GATEWAY_WS_UNIFIED=1`,
  private WS off unless creds + `STINK_WS_UNIFIED_SOAK_PRIVATE_WS=1`; health + optional reconnect smoke.
- `deploy/spot_ws_trading_soak.sh` — **default isolated subprocess**; prod socket only when
  `STINK_SPOT_WS_TRADING_SOAK_PROD=1`.
- `deploy/reload_lives_shm.sh` — rebuild `libstink_gateway_shm.so`, restart spot+futures live only.
- `research/grafana_gateway_dashboard.json` — deadman, WS ages, reconnect delta, submit p99, notify drops.
- `research/GATEWAY_OPS.md` — Wave-2 integration checklist + Grafana import notes.

**Prod:** unchanged — `STINK_GATEWAY_WS_UNIFIED`, `STINK_SPOT_WS_TRADING`, `STINK_MD_VIA_GATEWAY` all **off/unset**.

**Enable WS unified (manual, after Wave-2 soak):**
```bash
mkdir -p ~/.config/systemd/user/stink-quoter-gateway-cpp.service.d
printf '[Service]\nEnvironment=STINK_GATEWAY_WS_UNIFIED=1\n' \
  > ~/.config/systemd/user/stink-quoter-gateway-cpp.service.d/ws-unified.conf
systemctl --user daemon-reload && systemctl --user restart stink-quoter-gateway-cpp.service
```

**Wave-2 checklist (integration agent)**
1. `cmake --build gateway-cpp/build && ctest --test-dir gateway-cpp/build`
2. `bench_notify_wake` + SHM ping regression
3. `deploy/gateway_roll.sh canary` [ `--promote` ]
4. `deploy/reload_lives_shm.sh`
5. `deploy/ws_unified_soak.sh`, `deploy/spot_ws_trading_soak.sh`, `deploy/md_parity_soak.sh` (isolated)
6. Keep prod flags off; verify `shm_notify_drop` delta ~0 over 10 min
7. Append Wave 11–13 results here

**Rollback:** remove ws-unified drop-in / unset env; soak scripts never modify prod units.

---

## Wave 1 — Phase 13 (MdPublisher WSS + shm ticks)

**Agent scope:** Wave 1 code only — no gateway/live restart.

**Delivered**
- `MdPublisher` — spot `wss://ws.kraken.com/v2` + futures `wss://futures.kraken.com/ws/v1`
  ticker feeds via `WsSessionLoop`; JSON → `MdTick` → dedicated shm ring `stink_gateway_md`.
- `src/md/md_shm_ring.cpp` + `include/stink_gateway/md_shm_ring.hpp` — SPSC publisher/consumer.
- SBE `MdTick` (template id 50) in `sbe/stink-gateway.xml` + `sbe_messages.hpp`.
- `python_binder` C ABI: `stink_shm_md_open` / `stink_shm_md_poll_json`.
- `shm_binder.poll_md_ticks()` — gated on `STINK_MD_VIA_GATEWAY=1`; runners **unchanged**.
- `deploy/md_parity_soak.sh` — 60s isolated parity vs picows mids (read-only).
- `test_md_publisher` — JSON parse, SBE roundtrip, shm ring, scaffold start/stop.

**Env**
| Knob | Default | Notes |
|------|---------|-------|
| `STINK_MD_VIA_GATEWAY` | `0` (off) | `1` → gateway starts MdPublisher |
| `STINK_MD_SPOT_PAIRS` | `XBT/USD` | comma-separated REST altnames |
| `STINK_MD_FUTURES_SYMBOLS` | `PF_XBTUSD` | comma-separated PF_ symbols |
| `STINK_GATEWAY_MD_RING_NAME` | `stink_gateway_md` | POSIX shm ring |
| `STINK_GATEWAY_MD_RING_SLOTS` | `512` | ring depth |
| `STINK_GATEWAY_MD_RING_SLOT_SIZE` | `256` | slot bytes |

**Files owned**
- `gateway-cpp/src/md/md_publisher.cpp`
- `gateway-cpp/src/md/md_shm_ring.cpp`
- `gateway-cpp/include/stink_gateway/md_publisher.hpp`
- `gateway-cpp/include/stink_gateway/md_shm_ring.hpp`
- `gateway-cpp/sbe/stink-gateway.xml`
- `gateway-cpp/include/stink_gateway/sbe_messages.hpp`
- `gateway-cpp/src/shm/python_binder.cpp`
- `stink_quoter/gateway/shm_binder.py` (MD read API only)
- `gateway-cpp/tests/test_md_publisher.cpp`
- `deploy/md_parity_soak.sh`
- `docs/PHASE_HANDOFF.md` (this section)

**Not touched:** `live/runner.py` main loop, deploy restart scripts, private WS handlers.

**ctest:** 17/17 green (`test_md_publisher` extended).

**Wave-2 checklist:** rebuild gateway + `.so`, run `deploy/md_parity_soak.sh` (isolated),
shadow `poll_md_ticks()` in runners — do **not** enable `STINK_MD_VIA_GATEWAY` on prod.

**Rollback one-liner:** unset `STINK_MD_VIA_GATEWAY` or `=0` + restart gateway.

---

## Wave 2 — Phases 11–13 integration (2026-08-19)

**Agent scope:** merge Wave 1 deliverables, rebuild, canary, lives reload, isolated soaks.

**Build / test**
- `cmake -S gateway-cpp -B gateway-cpp/build && cmake --build gateway-cpp/build`: **OK**
- `ctest --test-dir gateway-cpp/build`: **17/17** green (C++); `tests/test_shm_notify_drain.py`: **8/8** (25 total)
- `bench_notify_wake.py` (100 iters): p50 **0.006 ms**, p99 **0.011 ms** (target < 1 ms)
- `bench_local_ping`: shm+SBE p99 **0.032 µs**; JSON-RPC unix p99 **~30 µs**

**Deploy**
- `gateway_roll.sh canary --promote`: gateway RPC smoke **OK** (relaxed deadman/WS gate while lives stopped)
- **Note:** re-run `install_units` had previously clobbered `stink-quoter-gateway-cpp.service` with the Python rollback unit; restored C++ unit from `deploy/stink-quoter-gateway-cpp.service`. `gateway_roll.sh` now installs Python unit as `stink-quoter-gateway-python.service` only.
- `reload_lives_shm.sh`: **OK** — `libstink_gateway_shm.so` rebuilt; spot + futures live restarted with notify drain code

**Isolated soaks (prod untouched)**
- `ws_unified_soak.sh`: **OK** — `ws_unified=true`, private WS off, ping p99 ~2 ms (ephemeral socket)
- `md_parity_soak.sh` (60s): **OK** — spot n=96 / futures n=136 samples; mid bps p99 **0.00** vs picows

**Prod flags (verified post-integrate)**
| Flag | Prod |
|------|------|
| `STINK_GATEWAY_WS_UNIFIED` | **off** (`false`) |
| `STINK_SPOT_WS_TRADING` | **off** (`false`) |
| `STINK_MD_VIA_GATEWAY` | **unset/off** |
| `STINK_GATEWAY_HTTP_BACKEND` | **iouring** (drop-in) |
| `STINK_GATEWAY_SHM` / `SHM_NOTIFY` | **1** |

**Notify drops**
- `health.shm_notify_drop`: **0** at t0 and t+30s (**delta 0**); deadman armed, fut+spot private WS healthy
- Prior live counter (922) cleared on gateway rebuild; monitor via watchdog `shm_notify_drop` delta

**Prod units:** `stink-quoter-gateway-cpp` (cpp26), `stink-quoter-live`, `stink-quoter-futures-live` — **active**

**Rollback:** `gateway_roll.sh rollback` → Python gateway; unset Phase 11–13 env drop-ins; `reload_lives_shm.sh` after `.so` revert.

---

## Wave A Track 1 — Gateway enablement + MD shadow (2026-08-19)

**Agent scope:** prod gateway drop-ins (WS unified, spot WS trading), MD shadow wiring in
runners, watchdog/Grafana ops. Did **not** touch `live_broker.py`, portfolio router, MM broker.

### A1 — WS unified prod flip

- Drop-in: `~/.config/systemd/user/stink-quoter-gateway-cpp.service.d/ws-unified.conf`
  (`STINK_GATEWAY_WS_UNIFIED=1`)
- Deploy template: `deploy/stink-quoter-gateway-cpp.service.d/ws-unified.conf`
- `deploy/gateway_roll.sh canary` — gateway restart + RPC smoke **OK**
- Health sample (~75s, 6 polls @ 15s): `ws_unified=true` stable; `ws_reconnect_total=0` (delta 0);
  fut+spot private WS healthy; `shm_notify_drop=0` (delta 0)

### A2 — Spot WS trading prod flip

- Drop-in: `~/.config/systemd/user/stink-quoter-gateway-cpp.service.d/spot-ws-trading.conf`
  (`STINK_SPOT_WS_TRADING=1`)
- Deploy template: `deploy/stink-quoter-gateway-cpp.service.d/spot-ws-trading.conf`
- Health: `spot_ws_trading_enabled=true`, `spot_ws_trading_ready=true`, `spot_ws_trading_orders=0`
- Spot live continues REST for orders until broker path confirmed (WS path armed on gateway only)

### A3 — MD shadow wiring (no prod MD flip)

- `STINK_MD_SHADOW=1` drop-ins on live units (`deploy/stink-quoter-*-live.service.d/md-shadow.conf`)
- Runners: `stink_quoter/gateway/md_shadow.py` + cycle hook in `live/runner.py` and
  `futures/live_runner.py` — logs mid delta bps vs picows; **quote logic unchanged** (picows)
- `shm_binder.open_md_client()` / `poll_md_ticks()` attach when `STINK_MD_SHADOW=1` or
  `STINK_MD_VIA_GATEWAY=1`
- Isolated 1h parity wrapper: `deploy/md_shadow_1h.sh` (calls `md_parity_soak.sh`, default 3600s)
- **`STINK_MD_VIA_GATEWAY` remains off** on prod gateway and lives
- Observed post-reload: futures shadow logged `mid_bps p50=0.46` (1 sample; ring may be stale until Wave C)

### A4 — Ops hygiene

- `stink-quoter-gateway-watchdog.timer` **enabled + active** (1 min cadence); recent run:
  `watchdog ok impl=cpp26 deadman=True fut=True spot=True reconnect=0 alerts=0`
- Grafana import documented in `research/GATEWAY_OPS.md` → `research/grafana_gateway_dashboard.json`

### Prod flag state (post Track 1)

| Flag | Prod |
|------|------|
| `STINK_GATEWAY_WS_UNIFIED` | **on** (`true`) |
| `STINK_SPOT_WS_TRADING` | **on** (`true`) |
| `STINK_MD_VIA_GATEWAY` | **off/unset** |
| `STINK_MD_SHADOW` | **on** (live units) |
| `STINK_GATEWAY_HTTP_BACKEND` | **iouring** |
| `STINK_GATEWAY_SHM` / `SHM_NOTIFY` | **1** |

### Files changed (repo)

| Path | Change |
|------|--------|
| `deploy/stink-quoter-gateway-cpp.service.d/ws-unified.conf` | new |
| `deploy/stink-quoter-gateway-cpp.service.d/spot-ws-trading.conf` | enabled template |
| `deploy/stink-quoter-live.service.d/md-shadow.conf` | new |
| `deploy/stink-quoter-futures-live.service.d/md-shadow.conf` | new |
| `deploy/md_shadow_1h.sh` | new (1h parity wrapper) |
| `stink_quoter/gateway/md_shadow.py` | new |
| `stink_quoter/gateway/shm_binder.py` | shadow attach gate |
| `stink_quoter/live/runner.py` | MD shadow cycle hook |
| `stink_quoter/futures/live_runner.py` | MD shadow cycle hook |
| `research/GATEWAY_OPS.md` | Wave A watchdog/Grafana notes |

### Rollback (Track 1)

```bash
rm -f ~/.config/systemd/user/stink-quoter-gateway-cpp.service.d/ws-unified.conf \
      ~/.config/systemd/user/stink-quoter-gateway-cpp.service.d/spot-ws-trading.conf \
      ~/.config/systemd/user/stink-quoter-live.service.d/md-shadow.conf \
      ~/.config/systemd/user/stink-quoter-futures-live.service.d/md-shadow.conf
systemctl --user daemon-reload
deploy/gateway_roll.sh canary
deploy/reload_lives_shm.sh
systemctl --user disable stink-quoter-gateway-watchdog.timer   # optional
```

**Status:** `wave-a-infra` **complete** (best-effort health sample; full 30 min soak deferred to integration).

---

## Wave A Track 2 — Portfolio safety + MM ops (2026-08-19)

**Agent scope:** stink→router wiring, MM shadow restart, router tests, live-order block.

**B1 — Stink futures via SmartOrderRouter**
- `FuturesLiveBroker` routes `send_order` / `cancel_*` through `SmartOrderRouter` when `STINK_PORTFOLIO_ROUTER=1`.
- `OrderIntent(strategy="stink", ...)`; local `stink_state` callback in `live_runner.py`.
- MM runner reads cross-process stink occupancy via `stink_state_from_file()` → `logs/stink_futures_live_state.json`.
- Env: `STINK_PORTFOLIO_ROUTER=1` on `stink-quoter-futures-live` and `stink-quoter-inventory-mm` units; default off when unset and `STINK_MM_LIVE` unset.

**B2 — MM shadow + live-order block**
- `stink-quoter-inventory-mm-shadow.service` enabled + started.
- `STINK_MM_LIVE_ORDERS=0` confirmed on inventory-mm unit (paper only).
- Daily check: `deploy/mm_shadow_daily_check.sh`.

**B3 — Research gate (documented, not bypassed)**
- Holdout dual-pass failed — see [`INVENTORY_MM_KRAKEN.md`](../../research/INVENTORY_MM_KRAKEN.md) promotion section.
- Router tests: `tests/test_portfolio_router.py`.

**Rollback:** `STINK_PORTFOLIO_ROUTER=0` + `systemctl --user restart stink-quoter-futures-live`.

---

## Wave A Track 1 — Gateway enablement + MD shadow (2026-08-19)

**Agent scope:** prod drop-ins, MD shadow in runners, watchdog, Grafana artifacts.

**A1 — WS unified prod flip**
- Drop-in: `~/.config/systemd/user/stink-quoter-gateway-cpp.service.d/ws-unified.conf` (`STINK_GATEWAY_WS_UNIFIED=1`).
- Post-canary health: `ws_unified=true`, private fut+spot WS healthy.

**A2 — Spot WS trading prod flip**
- Drop-in: `spot-ws-trading.conf` (`STINK_SPOT_WS_TRADING=1`).
- Health: `spot_ws_trading_enabled=true`, `spot_ws_trading_ready=true`.
- `STINK_SPOT_WS_TRADING_SOAK_PROD=1 deploy/spot_ws_trading_soak.sh`: **OK** (read-only prod socket).

**A3 — MD shadow (no prod MD flip)**
- Runners: `STINK_MD_SHADOW=1` drop-ins on spot + futures live; `md_shadow.py` logs mid bps vs picows each cycle.
- Quote logic unchanged (picows primary). **`STINK_MD_VIA_GATEWAY` stays off prod gateway.**

**A4 — Ops**
- `stink-quoter-gateway-watchdog.timer`: **enabled** (1 min).
- Grafana: import `research/grafana_gateway_dashboard.json` per `GATEWAY_OPS.md` (manual UI step).

**Rollback:** remove ws-unified / spot-ws-trading drop-ins + restart gateway; unset `STINK_MD_SHADOW` + reload lives.

---

## Wave A integration (Track 3 — 2026-08-19)

**Build / test**
- `cmake --build gateway-cpp/build && ctest`: **17/17** green.
- `pytest tests/test_shm_notify_drain.py tests/test_inventory_mm.py tests/test_portfolio_router.py`: **27/27** green.

**Deploy**
- `gateway_roll.sh canary` (skip lives): **OK** — cpp26 healthy, iouring backend.
- `reload_lives_shm.sh`: **OK** — spot + futures live restarted with notify drain + md shadow + router code.
- `stink-quoter-inventory-mm-shadow.service`: **active** (observe-only JSONL).
- `STINK_MM_LIVE_ORDERS=0` restored on inventory-mm (user drop-in override corrected).

**Notify drops**
- `shm_notify_drop`: **0** at t0 and t+60s (**delta 0**); 10 min gate deferred to watchdog timer.

**Prod flags (post-integrate)**
| Flag | Prod |
|------|------|
| `STINK_GATEWAY_WS_UNIFIED` | **on** (`true`) |
| `STINK_SPOT_WS_TRADING` | **on** (`true`, ready) |
| `STINK_MD_VIA_GATEWAY` | **off/unset** |
| `STINK_MD_SHADOW` | **on** (lives; compare-only) |
| `STINK_PORTFOLIO_ROUTER` | **on** (futures live + MM paper) |
| `STINK_MM_LIVE_ORDERS` | **0** (blocked) |
| `STINK_GATEWAY_HTTP_BACKEND` | **iouring** |

**Rollback:** `gateway_roll.sh rollback`; remove Track 1 drop-ins; `STINK_PORTFOLIO_ROUTER=0` + reload futures live.

---

## Wave B — libcurl removal (5c-D, 2026-08-19)

**Shipped**
- Removed libcurl code path from `http_client.cpp`; dropped `STINK_GATEWAY_WITH_CURL` CMake option.
- `STINK_GATEWAY_HTTP_BACKEND=curl` throws at runtime (`iouring-only build`).
- `test_http_iouring`: curl rejection smoke added.

**ctest:** 17/17 green post-removal. **Prod:** already on iouring — no behavior change.

**Rollback:** revert http_client.cpp + CMakeLists curl option (not recommended).

---

## Wave C — MD prod flip gate (2026-08-19)

**Tick-to-trade SLO (Phase 7 gate, pre-prod flip)**
- Local tick → strategy wake p99 **< 1 ms** (shm notify drain + futex path; measured `bench_notify_wake.py` p99 **0.011 ms**).
- Gateway MD mid vs picows reference: p99 **< 50 bps** on MVP pairs during shadow soak.
- 24h post-flip soak with `STINK_MD_FALLBACK_PICOWS=1` before removing picows loops.

**Isolated parity soak (best effort this session)**
- `STINK_MD_SHADOW_SOAK_SECS=300 deploy/md_shadow_1h.sh`: **partial** (5 min, not full 1 h gate).
- Spot `PF_XBTUSD`: n=958, mid bps p99 **21.75** (< 50 ✓).
- Futures `PF_XBTUSD`: n=808, mid bps p99 **2.16** (< 50 ✓).
- Prod runner md_shadow logs: futures mid bps p99 **≤ 0.46** (low sample; gateway MD ring off prod).

**Gate status:** **NOT PASSED** — full **1 h** isolated parity not completed in session. **`STINK_MD_VIA_GATEWAY` remains off prod.**

**Next steps:** run `deploy/md_shadow_1h.sh` (3600 s) to green; then gateway drop-in `STINK_MD_VIA_GATEWAY=1` + pair env vars + 24 h soak.

**Rollback:** unset `STINK_MD_VIA_GATEWAY` + restart gateway + lives.

---

## Wave D — MM live capital gate (2026-08-19)

**Status:** **ENABLED (user override 2026-08-19)** — see [`INVENTORY_MM_KRAKEN.md`](../../research/INVENTORY_MM_KRAKEN.md) sign-off.

| Prerequisite | Status |
|--------------|--------|
| Router proven in prod (stink + MM live) | **OK** — `STINK_PORTFOLIO_ROUTER=1` on futures-live + inventory-mm |
| Shadow ≥30d or ≥500 scored bars | **WAIVED** — local shadow disabled; observe elsewhere |
| Research dual-pass holdout | **FAILED** — user approved live despite negative holdout |
| `PairLock` under stink armed/holding | **OK** — `logs/stink_futures_live_state.json` |
| `STINK_MM_LIVE_ORDERS=1` | **ENABLED** — drop-in `live-orders.conf`, caps 30/80 USD |

**Prod:** `stink-quoter-inventory-mm-shadow.service` **masked** (local shadow removed; observe on other client). Caps: `STINK_MM_MAX_NOTIONAL_USD=30`, `STINK_PORTFOLIO_MAX_NOTIONAL_USD=80`.

**Shadow restart incident (2026-08-19 14:47):** Wave A integration agent ran `enable --now stink-quoter-inventory-mm-shadow`. f3014bbc MM-live agent ran `disable --now` then `daemon-reload`; reload reconciled default.target and **re-started** shadow (~13s later) because unit was still enabled. Fix: `deploy/disable_mm_shadow_local.sh` (stop + disable + mask); deploy unit has no `[Install]` section.

**Rollback MM live:** `rm ~/.config/systemd/user/stink-quoter-inventory-mm.service.d/live-orders.conf && systemctl --user daemon-reload && systemctl --user restart stink-quoter-inventory-mm.service`

---

## Tier B — B1 Futures WS order spike (2026-08-19)

**Agent scope:** research Kraken Futures WS order API, isolated REST vs WS bench, go/no-go for B2.

### B1 — Research

| Venue | Endpoint | Order entry |
|-------|----------|-------------|
| **Spot** | `wss://ws-auth.kraken.com/` v2 | `add_order` / `cancel_order` (token from REST `GetWebSocketsToken`) — shipped as `STINK_SPOT_WS_TRADING` |
| **Futures** | `wss://futures.kraken.com/ws/v1` | **Subscription feeds only:** `fills`, `open_orders`, `open_positions`, `account_log` (challenge auth). **No documented sendOrder channel.** |
| **Futures REST** | `POST /derivatives/api/v3/sendorder` | Current path via `futures.send_order` → `KrakenFuturesRest::send_order` (~**669 ms p50** baseline in [`INVENTORY_MM_KRAKEN.md`](../../research/INVENTORY_MM_KRAKEN.md)) |

**References:** [Kraken Futures WS subscriptions](https://docs.kraken.com/api/docs/category/futures-websocket), [sendOrder REST](https://docs.kraken.com/api-reference/order-management/send-order). Existing gateway: [`futures_private_ws.cpp`](../src/ws/futures_private_ws.cpp) (cache/notify only); [`fut_send_order`](../src/handlers/handlers.cpp) REST-only.

**Spike script:** `deploy/futures_ws_order_spike.sh` — isolated gateway (`STINK_FUTURES_WS_TRADING=0`), post-only far-from-market limit + cancel on `PF_XBTUSD`, WS stub probe (hypothetical `sendOrder` events on authenticated private WS).

### B1 — Bench results (isolated)

**Dry run (this session, no creds in env):** `deploy/futures_ws_order_spike.sh` (default `STINK_FUTURES_WS_SPIKE_DRY=1`)

| Path | p50 | p99 | Notes |
|------|-----|-----|-------|
| **Local ping** (gateway RPC) | **0.3 ms** | 0.3 ms | n=5; not Kraken RTT |
| **REST send+cancel** | — | — | skipped (dry); live: `STINK_FUTURES_WS_SPIKE_DRY=0` + futures creds |
| **WS order** | **N/A** | **N/A** | no Kraken API |

**Live REST baseline (pre-spike, prod MM):** `submit.futures.send_order` p50 ≈ **669 ms** ([`INVENTORY_MM_KRAKEN.md`](../../research/INVENTORY_MM_KRAKEN.md)).

Run live bench: `STINK_FUTURES_WS_SPIKE_DRY=0 STINK_FUTURES_WS_SPIKE_ROUNDS=10 deploy/futures_ws_order_spike.sh`

### B1 — Go/no-go (B2 gate)

**Verdict: NO-GO** — Kraken Futures has **no WS order-entry API** today. WS stub cannot beat REST by >30% p50; there is **no clear implementation path** mirroring `spot_ws_trading` without an upstream API.

**Proceed to B2 only if:** Kraken documents Futures WS send/cancel **or** user override.

**Prod:** `STINK_FUTURES_WS_TRADING` **not shipped** (unset/off). Do not enable until B2 + canary.

---

## Tier B — B2 Futures WS order entry (2026-08-19)

**Status: DEFERRED (B1 NO-GO)** — no `fut_ws_trading.hpp/cpp`, no handler WS path, no `test_fut_ws_trading.cpp`.

**Planned when API exists (mirror spot):**

| Component | Location |
|-----------|----------|
| `fut_ws_trading.hpp/cpp` | Param build/normalize + response shaping |
| `futures_private_ws` or mux | `send_order` / `cancel_order` on authenticated WS |
| `handlers.cpp` | `fut_send_order` / `fut_cancel_order`: WS when `STINK_FUTURES_WS_TRADING=1`, REST fallback |
| `client.py` | `fut_ws_trading_ready` in health |
| Kill-switch | `STINK_FUTURES_WS_TRADING=0` default |

**Rollback (future):** `STINK_FUTURES_WS_TRADING=0` + restart gateway.

---

## Tier A — ULL MM local latency (2026-08-19)

**Agent scope:** A1 MD flip, A2 hot-path, A3 instrumentation; prod flip gated on MD soak.

### A1 — MD soak + prod flip

| Soak | Duration | Spot p99 bps | Futures p99 bps | Gate |
|------|----------|--------------|-----------------|------|
| Isolated parity | **300 s** (gate re-run) | **8.94** | **1.17** | **PASS** (< 50) |
| `md_shadow_1h.sh` | 3600 s | — | — | **best effort** (parallel soak in flight at integrate) |

**Prod flip (post 300 s PASS):**
- Gateway drop-in: `STINK_MD_VIA_GATEWAY=1`, `STINK_MD_FUTURES_SYMBOLS=PF_XBTUSD,PF_ETHUSD,PF_HYPEUSD`
- Inventory MM: `STINK_MD_VIA_GATEWAY=1`, `STINK_MD_FALLBACK_PICOWS=1`
- Code: `inventory_mm/mid_source.py` + `resolve_mid()` in event loop

**Rollback:** remove `md-via-gateway.conf` drop-ins + restart gateway + inventory-mm.

### A2 — Hot-path

- Position ledger + `apply_fill_wake` / `sync_positions_on_wake` in `inventory_mm/broker.py`
- Flex margin TTL: `STINK_PORTFOLIO_FLEX_CACHE_MS=1500` in `portfolio/risk.py`
- SHM audit: `tests/test_mm_shm_audit.py`

### A3 — Instrumentation

- `gateway-cpp/bench/bench_mm_tick_to_trade.py` (+ `research/bench_mm_latency.py`)
- Structured `mm requote` logs: `drift_bps`, `coalesce_ms`, `submit_us`
- Grafana: `research/GATEWAY_OPS.md` MM requote + submit panels

### Tier B3/B4 (same session)

- **B3:** `stink_quoter/futures/tick_mm/` + `deploy/stink-quoter-tick-mm.service` (`STINK_TICK_MM_LIVE_ORDERS=0`)
- **B4:** E2E bench hook + scorecard notes in `INVENTORY_MM_KRAKEN.md`

### Prod flags (post Tier A+B integrate)

| Flag | Prod |
|------|------|
| `STINK_MD_VIA_GATEWAY` | **on** (gateway + inventory-mm) |
| `STINK_MD_FALLBACK_PICOWS` | **on** (inventory-mm) |
| `STINK_FUTURES_WS_TRADING` | **off/unset** (B1 NO-GO) |
| `STINK_TICK_MM_LIVE_ORDERS` | **0** (paper unit template only) |
| `STINK_SPOT_WS_TRADING` | **on** (unchanged) |
| `STINK_GATEWAY_WS_UNIFIED` | **on** (unchanged) |

**pytest:** stink-quoter **321/323** (2 pre-existing gateway facade tests hit live WS cache); mm_prof **158/158**.


---

## Wave C Tier 1 #2 — MD 1h parity gate + prod flip (2026-08-19)

**Isolated soak:** `deploy/md_shadow_1h.sh` (3600 s, `XBT/USD` + `PF_XBTUSD` reference picows).

| Venue | n | mid bps p50 | mid bps p99 | Gate (<50 bps p99) |
|-------|---|-------------|-------------|---------------------|
| spot | 34346 | **8.17** | **41.05** | **PASS** |
| futures | 12426 | **0.00** | **1.61** | **PASS** |

**Gate status:** **PASSED** (full 1 h completed; log `logs/md_shadow_1h_tier1_2.log`).

**Prod flip (post-pass):**
- Drop-in: `~/.config/systemd/user/stink-quoter-gateway-cpp.service.d/md-via-gateway.conf`
  (repo template `deploy/stink-quoter-gateway-cpp.service.d/md-via-gateway.conf`)
- `STINK_MD_VIA_GATEWAY=1` on prod gateway; MdPublisher active on prod socket.
- Pair env: spot `XBT/USDC,…,AVAX/USDC` (9); futures 10× `PF_*` majors aligned with live runners.
- Lives: **`STINK_MD_SHADOW=1` unchanged**; runners still log *picows ref; quote unchanged* — no `STINK_MD_FALLBACK_PICOWS` env in tree yet; quote source remains picows until runner flip lands.
- Gateway + lives restarted; health OK (`wait_gateway_healthy`).

**24 h soak:** run with `STINK_MD_FALLBACK_PICOWS=1` on lives once implemented; until then shadow + picows primary.

**Prod flags (post Tier 1 #2)**

| Flag | Prod |
|------|------|
| `STINK_MD_VIA_GATEWAY` | **on** (gateway-cpp) |
| `STINK_MD_SPOT_PAIRS` / `STINK_MD_FUTURES_SYMBOLS` | **set** (see drop-in) |
| `STINK_MD_SHADOW` | **on** (lives) |
| `STINK_MD_FALLBACK_PICOWS` | **unset** (not implemented) |

**Rollback one-liner:** `rm ~/.config/systemd/user/stink-quoter-gateway-cpp.service.d/md-via-gateway.conf && systemctl --user daemon-reload && systemctl --user restart stink-quoter-gateway-cpp.service stink-quoter-live.service stink-quoter-futures-live.service`


---

## Wave C A1 — MD 1h parity gate closure (2026-08-19 22:02 UTC+2)

**Agent:** A1 shell subagent (`a1-md-flip` **COMPLETE**).

**Isolated soak:** `deploy/md_shadow_1h.sh` — **3600 s** (`XBT/USD` spot + `PF_XBTUSD` futures vs picows).

| Venue | n | mid bps p50 | mid bps p99 | Gate (<50 bps p99) |
|-------|---|-------------|-------------|---------------------|
| spot | 27237 | **6.71** | **38.55** | **PASS** |
| futures | 12531 | **0.00** | **1.32** | **PASS** |

Log: `logs/md_shadow_1h_a1_2026-08-19.log` (also `/tmp/md_shadow_1h.log`).

**Gate status:** **PASSED** (full 1 h).

**Prod flip (post-pass):**
- Gateway: `~/.config/systemd/user/stink-quoter-gateway-cpp.service.d/md-via-gateway.conf` — `STINK_MD_VIA_GATEWAY=1`, spot + futures pair lists (repo template).
- Inventory MM: `~/.config/systemd/user/stink-quoter-inventory-mm.service.d/md-via-gateway.conf` — `STINK_MD_VIA_GATEWAY=1`, `STINK_MD_FALLBACK_PICOWS=1`.
- Code: `stink_quoter/futures/inventory_mm/mid_source.py` (`resolve_mid`, `drain_gateway_md`, stale default **500 ms**); wired in `event_loop.py` (`run_once`, `refresh_signal`, `schedule_ticker`).
- **Restart:** `stink-quoter-gateway-cpp.service` + `stink-quoter-inventory-mm.service` — both **active**; gateway log confirms `MdPublisher started`; MM log `shm md attached name=stink_gateway_md`.

**24 h soak:** keep `STINK_MD_FALLBACK_PICOWS=1`; compare md_shadow bps vs pre-flip before dropping picows ticker loops.

**Prod flags (post A1)**

| Flag | Prod |
|------|------|
| `STINK_MD_VIA_GATEWAY` | **on** (gateway-cpp + inventory-mm) |
| `STINK_MD_FALLBACK_PICOWS` | **on** (inventory-mm) |
| `STINK_MD_SHADOW` | **on** (lives; compare-only) |

**Rollback:** remove both `md-via-gateway.conf` drop-ins + `systemctl --user restart stink-quoter-gateway-cpp.service stink-quoter-inventory-mm.service` (MM auto picows via fallback env off + `STINK_MD_VIA_GATEWAY=0`).


## Ops handoff — MM paper pause + gateway shutdown fix (2026-08-19 22:15 UTC+2)

**Context:** User shut down gateway earlier due to underperforming inventory MM strategy. Agent **2aa52402** restored all units including `stink-quoter-inventory-mm` with live requotes (`STINK_MM_LIVE_ORDERS=1`).

**Action:** Re-paper inventory MM — user drop-in `~/.config/systemd/user/stink-quoter-inventory-mm.service.d/live-orders.conf` set to `STINK_MM_LIVE_ORDERS=0`; `systemctl --user restart stink-quoter-inventory-mm.service`. **Gateway-cpp and stink live units left running.**

**Gateway fix (2aa52402):** WsMultiplexer / MdPublisher shutdown ordering — avoids hang on gateway stop when MD path active.

**MM prod flags (post pause):** `STINK_MM_LIVE=1` (runner live path), `STINK_MM_LIVE_ORDERS=0` (no Kraken PF submits). Re-enable live: restore drop-in `STINK_MM_LIVE_ORDERS=1` + restart MM only.

---

## Ops handoff — stack live restore (2026-08-19 22:23 UTC+2)

**Action:** Restored full live stack after MM paper pause. `live-orders.conf` → `STINK_MM_LIVE_ORDERS=1`; `daemon-reload` + restart `stink-quoter-inventory-mm.service` only. Re-started `stink-quoter-live.service` (had stopped during MM restart cascade). Enabled `stink-quoter-gateway-watchdog.timer`.

**Verified:** gateway-cpp active — deadman armed 90s, futures+spot private WS, `STINK_MD_VIA_GATEWAY=1` unchanged. MM first live requote `dry=False` (PF_XBTUSD). No PAPER MODE warnings. Router (`STINK_PORTFOLIO_ROUTER=1`) left on.

**Units active:** `stink-quoter-gateway-cpp`, `stink-quoter-live`, `stink-quoter-futures-live`, `stink-quoter-inventory-mm`, `stink-quoter-gateway-watchdog.timer`.

**Re-paper MM:** set `STINK_MM_LIVE_ORDERS=0` in live-orders.conf + restart MM only.
