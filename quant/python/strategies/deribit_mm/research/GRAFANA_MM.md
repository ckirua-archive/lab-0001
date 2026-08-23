# Deribit MM Grafana

Ops dashboard over ClickHouse DB `deribit_mm` (fills / account_snapshots / heartbeats).

## Status on this host

**No local Grafana.** The former user-local service (`grafana-deribit-mm`), binary under
`~/opt/grafana`, and `deploy/grafana` provisioning were removed. Keep the dashboard JSON in
the strategy tree and import it into a Grafana instance elsewhere.

| Item | Value |
|------|-------|
| Dashboard UID | `deribit-mm-ops` |
| Dashboard JSON | [`deribit_mm/grafana/deribit-mm-ops.json`](../deribit_mm/grafana/deribit-mm-ops.json) |
| Datasource UID | `deribit-clickhouse` → CH HTTP `${CLICKHOUSE_HOST}:8123`, DB `deribit_mm` |

## Import on another Grafana

1. Connections → Data sources → Add **ClickHouse** (`grafana-clickhouse-datasource`)
2. Host = `CLICKHOUSE_HOST`, port **8123** (HTTP; native 9000 is for the MM sink), DB `deribit_mm`
3. Dashboards → Import → upload `deribit_mm/grafana/deribit-mm-ops.json`
4. Pick the ClickHouse datasource when prompted (`__inputs` / UID `deribit-clickhouse`)

SSH tunnel example if Grafana (or ClickHouse HTTP) is only reachable on a remote host:

```bash
ssh -L 3000:127.0.0.1:3000 USER@GRAFANA_HOST
# or, if only CH is remote:
ssh -L 8123:127.0.0.1:8123 USER@CLICKHOUSE_HOST
```

## Panels

| Panel | Source |
|-------|--------|
| Heartbeat ok / live_orders / Equity / session_pnl / net_delta / Fills in range | stats from `heartbeats` / `account_snapshots` / `fills` |
| Equity / session_pnl / session_upl | `account_snapshots` time series |
| fees_est / available | `account_snapshots` |
| net_delta vs max_delta band | `account_snapshots` + dashboard var `max_delta` (default **0.00055** = `DERIBIT_MM_MAX_NET_DELTA_BTC` in `deploy/deribit-mm.service`) |
| Fills rate (notify vs sized) | `fills` bucketed counts |
| Heartbeats flags + uptime/instruments | `heartbeats` |
| Fill markers | sized fills (`amount_btc`/`amount` ≠ 0) |
| Fill annotations | all non-smoke fills on the time axis |

`quote_snapshots` is empty today — no quote panel yet.

## Notes

- MM sink uses **native** TCP (`CLICKHOUSE_PORT=9000`); Grafana plugin uses **HTTP** `:8123` on the same host.
- Do not restart `deribit-mm` / `deribit-gateway-cpp` for Grafana work.
