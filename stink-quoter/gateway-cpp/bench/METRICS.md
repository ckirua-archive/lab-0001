# Gateway latency targets vs Python baseline

Measured with `bench_local_ping` on this host (no Kraken RTT — local only).

| Path | Plan target | Observed (n=500) |
|------|-------------|------------------|
| SBE PingReq encode/decode | — | p99 ≈ 0.02µs |
| shm SPSC + SBE ping | p99 &lt; 5–10µs | p99 ≈ 0.02µs |
| JSON-RPC Unix `ping` | p99 &lt; 100µs | p50 ≈ 19µs, p99 ≈ 100µs (cold max spikes on first connect) |

REST order submit remains network-bound (unchanged vs Python).

Enable process metrics: `STINK_GATEWAY_METRICS=1` — `ScopedTimer` records `ping`, `open_orders`, `send_order`.
