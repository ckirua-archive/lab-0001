# Gateway latency targets vs Python baseline

Measured with `bench_local_ping` on this host (no Kraken RTT — local only).

| Path | Plan target | Observed (n=500) |
|------|-------------|------------------|
| SBE PingReq encode/decode | — | p99 ≈ 0.02µs |
| shm SPSC + SBE ping | p99 &lt; 5–10µs | p99 ≈ 0.02µs |
| JSON-RPC Unix `ping` | p99 &lt; 100µs | p50 ≈ 19µs, p99 ≈ 100µs (cold max spikes on first connect) |

REST / WS order submit remains network-bound (unchanged vs Python RTT floor).

## Enable

```bash
STINK_GATEWAY_METRICS=1 ./build/stink-gateway ...
```

JSON-RPC:

- `metrics` — full histogram snapshot
- `health.metrics` — same nested object

## Ops recorded

| Op | Path |
|----|------|
| `ping` | JSON / shm ping |
| `open_orders` | spot/futures OO reads |
| `shm_rpc` | shm dispatch wrapper |
| `submit.futures.send_order` | `futures.send_order` end-to-end (REST) |
| `submit.spot.add_order` | `spot.add_order` / `add_market_order` (WS trading or REST) |

Each op reports `count`, `p50_us`, `p99_us`, `max_us` (TSC-calibrated when available, else `steady_clock`).

## Always-on counters

Independent of `STINK_GATEWAY_METRICS` (exposed on `metrics` + top-level `health`):

| Counter | When incremented |
|---------|------------------|
| `ws_reconnect_total` | Private WS session ends and the feed thread schedules another connect |
| `deadman_renew_fail` | Futures cancel-after renew REST throws |
| `rpc_handler_error` | Handler dispatch catches a non-`RpcError` exception |

`shm_notify_drop` is owned by Phase 6b notify rings (absent until notify is enabled).

## Phase 5 wire

Private WSS TLS readiness defaults to io_uring (`STINK_GATEWAY_WS_IOURING=1`).

HTTPS REST uses io_uring by default (`STINK_GATEWAY_HTTP_BACKEND=iouring`).
Optional libcurl when built with `-DSTINK_GATEWAY_WITH_CURL=ON`.
Submit histograms (`submit.*`) share the same op names; `health.http_backend` /
`metrics.http_backend` label which path is live. Counter `http_pool_reuse` tracks
keep-alive reuse on the iouring pool.

## Phase 9 shm RPC wait

| Env | Default | Effect |
|-----|---------|--------|
| `STINK_GATEWAY_SHM_WAIT_MS` | `1` | Futex slice after spin on req/resp rings |
| `STINK_GATEWAY_SHM_SPIN_ITERS` | `2000` | Bounded spin before futex (hot path) |

Notify publish→consume target: **p99 wake < 1 ms** (lab); size rings via
`STINK_GATEWAY_NOTIFY_SLOTS` (default 64). Watchdog alerts on sustained
`shm_notify_drop` delta when Phase 10 webhook is configured.
