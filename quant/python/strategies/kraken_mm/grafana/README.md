# Kraken MM Grafana ops

Dashboard over ClickHouse DB `kraken_mm` (fills / account_snapshots / quote_snapshots / leg_snapshots / heartbeats).

| Item | Value |
|------|-------|
| Dashboard UID | `kraken-mm-ops` |
| JSON (strategy) | [`kraken-mm-ops.json`](kraken-mm-ops.json) |
| JSON (portable) | [`../../../../data/grafana/kraken-mm-ops.json`](../../../../data/grafana/kraken-mm-ops.json) |
| Datasource UID | `kraken-clickhouse` → CH HTTP `${CLICKHOUSE_HOST}:8123`, DB `kraken_mm` |

## Import

1. Connections → Data sources → Add **ClickHouse** (`grafana-clickhouse-datasource`)
2. Host = `CLICKHOUSE_HOST`, port **8123** (HTTP; MM sink uses native **9000**), default DB `kraken_mm`
3. Dashboards → Import → upload `kraken-mm-ops.json`
4. Map datasource when prompted (`__inputs` / UID `kraken-clickhouse`)

## Ensure schema / smoke

```bash
cd /home/dev/dev/lab/quant/python/strategies
PYTHONPATH=. /home/dev/.venvs/dev/bin/python -m kraken_mm.clickhouse --ensure-schema --smoke
```

Disable sink: `KRAKEN_MM_CLICKHOUSE=0`.

## PnL (stink-style)

Runner polls gateway `futures.flex_margin` → `account_snapshots`:

| Column | Source |
|--------|--------|
| `equity` | `portfolio_value` |
| `balance` | `balance_value` |
| `available` | `available_margin` |
| `session_upl` | flex `pnl` (unrealized) |
| `session_pnl` | equity − process equity_init |
| `daily_pnl` | equity − UTC day-open equity |
| `net_delta` | sum of selected XBT leg sizes |

Journal: `pnl equity=… upl=… session_pnl=… daily_pnl=… net_delta=…`

## Book / quote panels

`quote_snapshots` (emitted each requote, including `book_too_wide`):

| Series | Meaning |
|--------|---------|
| `mid`, `touch_bid`, `touch_ask` | Exchange mid / BBO |
| `bid_px` / `ask_px` | Our resting quote |
| `bid_dist_bps` / `ask_dist_bps` | Distance to touch (>0 behind, 0 join, <0 improve) |
| `bid_mode` / `ask_mode` | `join` / `improve` / `behind` / `empty` |

Select leg with dashboard variable `$instrument` (default `PF_XBTUSD`; Sep/Dec FF options). XBT only — no ETH.

## Units

- `kraken-mm` (LIVE tiny XBT) emits into CH
- `kraken-gateway-cpp` provides health + flex_margin + fills
