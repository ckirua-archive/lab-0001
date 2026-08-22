# data/grafana

Portable MM ops dashboard JSON (no secrets).

| Dashboard | Path | ClickHouse DB |
|-----------|------|---------------|
| Deribit MM Ops | [`deribit-mm-ops.json`](deribit-mm-ops.json) | `deribit_mm` |
| Kraken MM Ops | [`kraken-mm-ops.json`](kraken-mm-ops.json) | `kraken_mm` |

Strategy copies:

- Deribit: `../../python/strategies/deribit_mm/grafana/deribit-mm-ops.json`
- Kraken: `../../python/strategies/kraken_mm/grafana/kraken-mm-ops.json`

Grafana plugin uses HTTP `:8123`; MM sinks use native TCP `:9000`.
