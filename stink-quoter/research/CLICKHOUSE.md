# Futures trades + account equity in ClickHouse

Live closed trades land in **`stink.futures_trades`** (native protocol, `async_insert=1`).
Local mirror: `logs/futures_trades.jsonl`.

Account / inventory snapshots land in **`stink.account_snapshots`** (~every 45s from
the live runners; override with `STINK_CLICKHOUSE_SNAPSHOT_S`).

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

Legacy cumulative PnL from a $100 start (trades only):

```sql
SELECT
  ts,
  100 + sum(net_pnl) OVER (ORDER BY ts ASC) AS equity_usd
FROM stink.futures_trades
WHERE src != 'smoke'
ORDER BY ts
```
