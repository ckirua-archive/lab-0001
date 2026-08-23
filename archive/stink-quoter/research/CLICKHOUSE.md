# Futures trades + account equity in ClickHouse

Live closed trades land in **`stink.futures_trades`** (native protocol, `async_insert=1`).
Local mirror: `logs/futures_trades.jsonl`.

Account / inventory snapshots land in **`stink.account_snapshots`** (~every 45s from
the live runners; override with `STINK_CLICKHOUSE_SNAPSHOT_S`).

Gateway health samples land in **`stink.gateway_heartbeats`** from the user timer
`stink-quoter-gateway-watchdog.timer` (`python -m stink_quoter.gateway.watchdog`).
Best-effort — CH failures never block trading or the timer.

| venue | rows |
|-------|------|
| `futures_flex` | one account-level row (`asset=''`) from `flex_margin` + open pos/orders |
| `spot` | account summary (`asset=''`, quote-balance total) + legs for USDC / notable assets |

Disable: `STINK_CLICKHOUSE=0` (or unset `CLICKHOUSE_HOST`).

## Ops

```bash
cd /home/dev/dev/lab/stink-quoter
PY=/home/dev/.venvs/dev/bin/python
$PY -m stink_quoter.futures.clickhouse --ensure-schema --backfill --smoke
# one-shot live equity snapshot (futures + spot balances)
$PY -m stink_quoter.futures.clickhouse --ensure-schema --snapshot-now
```

## Grafana

**Preferred equity** — real portfolio value over time (futures flex):

```sql
SELECT
  ts,
  portfolio_value AS equity_usd
FROM stink.account_snapshots
WHERE venue = 'futures_flex' AND asset = ''
ORDER BY ts
```

Spot USDC (and other quote legs):

```sql
SELECT ts, asset, amount, usd_value
FROM stink.account_snapshots
WHERE venue = 'spot' AND asset != ''
ORDER BY ts
```

Gateway heartbeats (reconnect / deadman / WS age):

```sql
SELECT
  ts,
  impl,
  deadman_armed,
  fut_ws_healthy,
  spot_ws_healthy,
  fut_last_msg_age_s,
  ws_reconnect_total,
  deadman_renew_fail,
  rpc_handler_error,
  http_backend
FROM stink.gateway_heartbeats
ORDER BY ts DESC
LIMIT 50
```

Legacy cumulative PnL from a $100 start (trades only):

```sql
SELECT
  ts,
  100 + sum(net_pnl) OVER (ORDER BY ts ASC) AS equity_usd
FROM stink.futures_trades
WHERE src != 'smoke'
ORDER BY ts
```
