# Gateway ops (ClickHouse / Grafana)

Heartbeats land in `stink.gateway_heartbeats` (see `research/CLICKHOUSE.md`).

## Sample queries

### Deadman armed (should be 1 while gateway owns deadman)

```sql
SELECT ts, deadman_armed, uptime_s
FROM stink.gateway_heartbeats
WHERE ts > now() - INTERVAL 1 HOUR
ORDER BY ts DESC
LIMIT 50;
```

### Private WS health + message age

```sql
SELECT
  ts,
  fut_ws_healthy,
  spot_ws_healthy,
  fut_last_msg_age_s,
  spot_last_msg_age_s,
  ws_reconnect_total
FROM stink.gateway_heartbeats
WHERE ts > now() - INTERVAL 6 HOUR
ORDER BY ts DESC;
```

### WS reconnect rate (10 min delta)

```sql
SELECT
  ts,
  ws_reconnect_total,
  ws_reconnect_total - neighbor(ws_reconnect_total, 1) AS delta
FROM stink.gateway_heartbeats
WHERE ts > now() - INTERVAL 1 DAY
ORDER BY ts DESC
LIMIT 200;
```

### Submit path p99 (µs)

```sql
SELECT ts, submit_p99_us, http_backend
FROM stink.gateway_heartbeats
WHERE submit_p99_us > 0
ORDER BY ts DESC
LIMIT 100;
```

### SHM notify drops

```sql
SELECT ts, shm_notify_drop, shm_on
FROM stink.gateway_heartbeats
WHERE shm_notify_drop > 0
ORDER BY ts DESC;
```

## Watchdog alerts

User timer: `stink-quoter-gateway-watchdog.timer` → `python -m stink_quoter.gateway.watchdog`.

| Env | Purpose |
|-----|---------|
| `STINK_WATCHDOG_WEBHOOK_URL` | Slack-compatible JSON `{"text":...}` POST (5 min dedupe) |
| `STINK_WATCHDOG_EXPECT_HTTP_BACKEND` | Default `iouring`; alert if health differs |
| `STINK_WATCHDOG_REQUIRE_SHM` | Alert when SHM attach fails |

Dry run: `python -m stink_quoter.gateway.watchdog --dry-run-alert`

## Deploy

```bash
deploy/gateway_roll.sh build-only    # cmake + ctest
deploy/gateway_roll.sh canary        # restart gateway + ping/health smoke
deploy/gateway_roll.sh canary --promote   # + restart live units
deploy/gateway_roll.sh rollback      # Python gateway
deploy/reload_lives_shm.sh           # rebuild libstink_gateway_shm.so + restart lives only
```

### Wave-2 integration checklist (Phases 11–13)

Run sequentially after Wave-1 agents merge (no prod flag flips):

1. `cmake --build gateway-cpp/build && ctest --test-dir gateway-cpp/build` (expect **18+** tests)
2. `gateway-cpp/bench/bench_notify_wake.py` (or pytest) + SHM ping regression
3. `deploy/gateway_roll.sh canary` — gateway restart, ping/health smoke (lives stopped)
4. `deploy/reload_lives_shm.sh` — lives pick up new `.so` + notify drain code
5. Isolated soaks (never prod socket by default):
   - `deploy/ws_unified_soak.sh`
   - `deploy/spot_ws_trading_soak.sh`
   - `deploy/md_parity_soak.sh` (Phase 13)
6. **Wave A Track 1 (2026-08-19):** prod gateway drop-ins enabled:
   `STINK_GATEWAY_WS_UNIFIED=1`, `STINK_SPOT_WS_TRADING=1`.
   **`STINK_MD_VIA_GATEWAY` stays off** on prod gateway; lives use `STINK_MD_SHADOW=1`
   (picows quote source unchanged). Isolated parity: `deploy/md_shadow_1h.sh`.
7. Verify watchdog `shm_notify_drop` delta ~0 over 10 min; append results to `PHASE_HANDOFF.md`

Optional prod read-only spot WS soak: `STINK_SPOT_WS_TRADING_SOAK_PROD=1 deploy/spot_ws_trading_soak.sh`

### Watchdog + Grafana (Wave A)

Enable alerts (if not already):

```bash
systemctl --user enable --now stink-quoter-gateway-watchdog.timer
```

Import dashboard: Grafana UI → Dashboards → Import → `research/grafana_gateway_dashboard.json`
(ClickHouse datasource `stink` required — see panels in **Grafana** section below).

## Grafana

Import dashboard JSON (ClickHouse datasource required):

```bash
# Grafana UI → Dashboards → Import → upload research/grafana_gateway_dashboard.json
```

### Submit path latency (MM / gateway)

Gateway metrics expose per-op p50/p99 in µs on `health.metrics.ops`:

```sql
-- Latest submit p50/p99 from gateway heartbeats (watchdog flattens p99 only today)
SELECT ts, submit_p99_us, http_backend
FROM stink.gateway_heartbeats
WHERE submit_p99_us > 0
ORDER BY ts DESC
LIMIT 50;
```

For full histogram, query gateway directly: `curl --unix-socket … /health | jq '.metrics.ops["submit.futures.send_order"]'`.

**Target (Tier A):** `submit.futures.send_order` p50 ≈ **669 ms** (Kraken REST ceiling); track regression after coalesce tuning.

### MM requote rate by reason

Inventory MM logs structured requote lines:

```
mm requote PF_XBTUSD reason=ticker … drift_bps=… coalesce_ms=… submit_us=… reconcile_us=…
```

Journal scrape (local):

```bash
journalctl -u stink-quoter-inventory-mm --since '1 hour ago' \
  | grep -oP 'reason=\K\w+' | sort | uniq -c | sort -rn
```

Expected rate per pair ≤ `1000 / STINK_MM_REQUOTE_MIN_MS` (~1.3/min at 750 ms coalesce).

Lab bench (local path, mocked submit):

```bash
python3 research/bench_mm_latency.py --bursts 50 --requote-min-ms 0
```

SLO (local, ex-REST): wake→reconcile p99 **< 5 ms**; mid→submit p99 **< 100 ms**.

Panels:

- **Stat**: `deadman_armed` (last value)
- **Time series**: `fut_last_msg_age_s`, `spot_last_msg_age_s` (60s threshold)
- **Bar series**: `ws_reconnect_total` neighbor delta
- **Bar gauge**: latest `submit_p99_us`
- **Time series**: `shm_notify_drop` + `shm_on`

Schema matches heartbeat columns emitted by `watchdog.py` → `stink.gateway_heartbeats`.
