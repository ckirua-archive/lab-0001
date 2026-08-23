# Deribit MM ClickHouse sink

Best-effort ops sink for live MM (mirrors Kraken `stink_quoter.futures.clickhouse`).
Uses native protocol + `async_insert=1` / `wait_for_async_insert=0`. Failures never raise
into the trading path.

**Database:** `deribit_mm` (strategy/ops). Do **not** write into `deribit_btc` market-data tables.

## Tables

| Table | Contents |
|-------|----------|
| `deribit_mm.fills` | Our fills / size-delta trades (`trade_id` from SHM notify hint when present) |
| `deribit_mm.account_snapshots` | Equity / session_upl / session_pnl / **daily_pnl** / day_open_equity / available / fees_est / net_delta |
| `deribit_mm.heartbeats` | Gateway + MM heartbeats (`health` RPC + shm flag) |
| `deribit_mm.quote_snapshots` | Optional quote legs (API ready; runner does not emit by default) |

## Env

| Name | Default | Description |
|------|---------|-------------|
| `CLICKHOUSE_HOST` | _(empty)_ | Required to enable (from `~/.env`) |
| `CLICKHOUSE_PORT` | `9000` | Native TCP |
| `CLICKHOUSE_USER` / `CLICKHOUSE_PASSWORD` | `default` / empty | Auth |
| `DERIBIT_MM_CLICKHOUSE` | on when host set | Set `0` / `false` to disable |
| `DERIBIT_MM_CLICKHOUSE_DATABASE` | `deribit_mm` | Ops DB name |
| `DERIBIT_MM_CLICKHOUSE_SNAPSHOT_S` | `30` | Min seconds between account snapshot inserts |
| `DERIBIT_MM_CLICKHOUSE_HB_S` | `30` | Heartbeat emit cadence (`0` disables) |
| `DERIBIT_MM_DAILY_PNL` | `1` | Persist UTC day-open equity; write `daily_pnl` on snapshots |

Shared host/user/password with other labs; **database defaults to `deribit_mm`**, not `CLICKHOUSE_DATABASE` (avoids colliding with `stink`).

## Daily PnL (UTC)

Same idea as Kraken/stink `day_pnl` on `account_snapshots`, but Deribit uses **equity mark**:

- `day_open_equity` = first equity observed on the UTC calendar day (state file under `DERIBIT_MM_DAILY_PNL_STATE`)
- `daily_pnl = equity − day_open_equity` (fee-inclusive via equity; survives MM restarts)
- Journal: `daily_pnl=…` on each `pnl …` line; CH columns `daily_pnl`, `day_open_equity`, `day_key`

`session_pnl` remains process-lifetime (`equity − equity_init` at MM start).
## Ops

```bash
cd /home/dev/dev/lab/deribit
PY=/home/dev/.venvs/dev/bin/python
PYTHONPATH=. $PY -m deribit_mm.clickhouse --ensure-schema --smoke
```

Disable: `DERIBIT_MM_CLICKHOUSE=0` (or unset `CLICKHOUSE_HOST`).

## Useful queries

Recent equity / session PnL:

```sql
SELECT
  ts,
  equity,
  session_upl,
  session_pnl,
  daily_pnl,
  day_open_equity,
  day_key,
  available,
  fees_est,
  net_delta
FROM deribit_mm.account_snapshots
WHERE src != 'smoke'
ORDER BY ts DESC
LIMIT 50
```

Recent fills:

```sql
SELECT
  ts,
  instrument,
  side,
  amount_btc,
  fee,
  fee_est_btc,
  trade_id,
  liquidity,
  src
FROM deribit_mm.fills
WHERE src != 'smoke'
ORDER BY ts DESC
LIMIT 100
```

Heartbeats:

```sql
SELECT ts, impl, component, ok, connected, authed, shm_notify, live_orders, uptime_s
FROM deribit_mm.heartbeats
ORDER BY ts DESC
LIMIT 50
```

## Grafana

Importable dashboard JSON (no local Grafana on this host): [GRAFANA_MM.md](GRAFANA_MM.md)
(`deribit_mm/grafana/deribit-mm-ops.json`, UID `deribit-mm-ops`).