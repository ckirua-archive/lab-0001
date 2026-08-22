# SHM notify ring (Phase 6b)

## Status

**Shipped (default off).** Gateway can fan out wake hints to per-strategy SPSC
rings; strategies treat them as hints and still poll shm `fills_since` /
`open_orders` for authoritative state.

| Piece | Path | Behavior |
|-------|------|----------|
| C++ API | `include/stink_gateway/shm_notify.hpp` | `NotifyPublisher` / `NotifyConsumer` |
| Impl | `src/shm/notify_ring.cpp` | Create rings + encode events when enabled |
| WS hooks | `futures_private_ws.cpp` / `spot_private_ws.cpp` | Publish on fill / OO / balance mutation |
| Python | `stink_quoter.gateway.shm_binder` | `drain_notifications` / `wait_cycle_notifications` |
| Test | `tests/test_shm_notify.cpp` | In-process publish/consume + fan-out |

## Design

```text
  [Futures/Spot private WS] --update--> [Gateway caches]
                                            |
                                            v
                                   NotifyPublisher.try_publish
                                            |
                     +----------------------+----------------------+
                     v                                             v
              /stink_gateway_notify_spot                 /stink_gateway_notify_futures
                     |                                             |
                     v                                             v
              spot-live binder                              futures-live binder
              poll/wait_notifications()                     same
                     |                                             |
                     v                                             v
              wake cycle → fills_since / open_orders (authoritative)
```

Notify is best-effort: full rings drop + increment `shm_notify_drop` (exposed on
`health` / `metrics`). Never blocks the WS thread.

### Event payload

Fixed 88-byte slot body:

| Field | Type | Notes |
|-------|------|-------|
| `kind` | u8 | fill / OO / balance (`NotifyKind`) |
| `seq` | u64 | monotonic per publisher |
| `ts_ns` | u64 | `CLOCK_REALTIME`-ish via `chrono_now_ns` |
| `hint` | char[64] | fill id / order id / empty |

### Env knobs

| Variable | Default | Role |
|----------|---------|------|
| `STINK_GATEWAY_SHM_NOTIFY` | **off** | Gateway create/publish; client attach |
| `STINK_GATEWAY_SHM_NOTIFY_NAMES` | (single) | Comma list e.g. `spot,futures` → `stink_gateway_notify_spot`, … |
| `STINK_GATEWAY_SHM_NOTIFY_NAME` | `stink_gateway_notify` | Consumer ring (per live unit) |
| `STINK_GATEWAY_SHM_NOTIFY_SLOTS` | `512` | Slot count |
| `STINK_GATEWAY_SHM_NOTIFY_SLOT_SIZE` | `256` | Slot bytes (≥ event size) |
| `STINK_GATEWAY_NOTIFY_DRAIN_AGGRESSIVE` | **on** when notify enabled | Burst drain + 5 ms futex slices when armed/holding |

### Consumer drain (Phase 12)

Runners call ``drain_notifications()`` (burst cap 256) before futex wait and again
on wake. ``wait_cycle_notifications()`` centralizes the idle-wait loop in
``shm_binder``.

When ``STINK_GATEWAY_NOTIFY_DRAIN_AGGRESSIVE`` is on (default with notify enabled)
and the book is armed or holding inventory:

- Futex wait slices shrink from 50 ms → **5 ms** so bursts do not overflow the ring.
- Each timed-out slice re-drains the ring (catches wake hints missed by futex).

Set ``STINK_GATEWAY_NOTIFY_DRAIN_AGGRESSIVE=0`` to restore legacy 50 ms-only polling.

Lab bench: ``gateway-cpp/bench/bench_notify_wake.py`` — publish→consume p99 target
**< 1 ms** on idle cores.

Watchdog (Phase 10): alerts when ``shm_notify_drop`` delta increases between
heartbeats; after Phase 12 deploy, sustained delta should stay ~0 under burst load.

### Lab enable

```bash
# Gateway (fan-out both strategies)
Environment=STINK_GATEWAY_SHM_NOTIFY=1
Environment=STINK_GATEWAY_SHM_NOTIFY_NAMES=spot,futures

# Spot live
Environment=STINK_GATEWAY_SHM_NOTIFY=1
Environment=STINK_GATEWAY_SHM_NOTIFY_NAME=spot

# Futures live
Environment=STINK_GATEWAY_SHM_NOTIFY=1
Environment=STINK_GATEWAY_SHM_NOTIFY_NAME=futures
```

Leave unset / `=0` for poll-only (identical to Phase 6a).

### Wake latency (lab)

Measure with a local publisher + `wait_notifications` loop; target p99 &lt; ~1 ms
on idle cores. Production units stay off until that soak passes.

### Acceptance

- `SHM_NOTIFY=0`: poll-only, no rings, runners unchanged aside from no-op checks
- `=1`: gateway publishes; binder drains; `shm_notify_drop` visible on overflow
- No Spot WS trading enable required; SHM RPC unchanged
