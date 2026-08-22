# stink-quoter

Research → **live** multipair stink buyer on Kraken spot (plus PF_ futures live).

Promote config: profile **`vol5_lb48_lvn`**, research pairs mapped to **USDC**
markets where possible, **$100** risk sizing, **global `max_positions=1`**.

## Layout

```
stink-quoter/
  README.md                 # ops + this map
  deploy/                   # systemd user units + cancel-on-stop helpers
  logs/                     # runtime logs + live state (gitignored)
  stink_quoter/             # package (strategy / live / futures / gateway)
  tests/
  research/
    STRATEGY.md             # flow + sizing / live rules
    RESULTS.md              # spot research summary
    FUTURES_*.md SPOT_*.md  # stress / viability reports
    notebooks/              # exploratory notebooks
    out/                    # regenerated experiment dumps (*_out.json)
```

## 24/7 live (systemd user)

Three user units (gateway owns all Kraken I/O; strategies talk JSON-RPC over a Unix socket):

| unit | role |
|------|------|
| `stink-quoter-gateway.service` | spot + futures REST, rate limit, futures dead-man |
| `stink-quoter-live.service` | spot strategy (`STINK_GATEWAY_URL`) |
| `stink-quoter-futures-live.service` | PF_ futures strategy (`STINK_GATEWAY_URL`) |

```bash
# install / refresh units
cp deploy/stink-quoter-*.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now stink-quoter-gateway.service
systemctl --user restart stink-quoter-live.service stink-quoter-futures-live.service

# follow all three
journalctl --user -u stink-quoter-gateway.service -u stink-quoter-live.service -u stink-quoter-futures-live.service -f
# also: logs/stink-gateway.log logs/stink-live.log logs/stink-futures-live.log
```

`STINK_GATEWAY_URL` default: `unix:///run/user/$UID/stink-quoter-gateway.sock`.
Unset it to fall back to direct Kraken clients (debug only — risks nonce races).

### Gateway client + shm hot path

Strategies use `stink_quoter.gateway.client.GatewayClient` (via `factory.py`).
With the C++ gateway and shm rings up, hot reads prefer **shm+SBE**; JSON-RPC
is the cold path and fallback.

| knob | role |
|------|------|
| `STINK_GATEWAY_SHM` (gateway) | `1` creates POSIX req/resp rings |
| `STINK_GATEWAY_SHM` (strategy) | unset=auto if `.so`+rings; `1`=prefer; `0`=JSON only |
| `STINK_GATEWAY_SHM_LIB` | optional absolute path to `libstink_gateway_shm.so` |
| `STINK_GATEWAY_SHM_LOCK` | cross-process flock for shared SPSC RPC |

Live units ship `STINK_GATEWAY_SHM=1` in the unit file and
`deploy/*.shm.drop-in.conf`. Details: [`gateway-cpp/README.md`](gateway-cpp/README.md).
Notify push is available but default off ([`gateway-cpp/docs/SHM_NOTIFY.md`](gateway-cpp/docs/SHM_NOTIFY.md)).

Stop / kill:

```bash
systemctl --user stop stink-quoter-live.service stink-quoter-futures-live.service
# then gateway (cancel-all on gateway stop)
systemctl --user stop stink-quoter-gateway.service
# emergency: STINK_KILL=1 / STINK_FUTURES_KILL=1 — strategy cancels and idles
```

### Live gates (all required)

| latch | meaning |
|-------|---------|
| `--live` | CLI requests live |
| `STINK_LIVE=1` | env allow |
| `STINK_LIVE_ORDERS=1` | place real orders |

Credentials (from `~/.env`): prefers `KRAKEN_SPOT_KEY` / `KRAKEN_SPOT_SECRET`.

### Safety

- `STINK_KILL=1` — cancel all, idle
- `STINK_MAX_DAILY_LOSS_USD` (default 15) — kill on day PnL breach
- `STINK_MAX_OPEN_ORDERS` (default 7)
- Post-only (`oflags=post`) GTC buys; market sells on trail (+12/−6 bps) or 15m timeout
- Size bumped to `ordermin`/`costmin` when needed; **skipped** if that exceeds `max_notional` ($40) / equity

### ClickHouse (trades + equity snapshots → Grafana)

Closed PF_ trades are appended to `logs/futures_trades.jsonl` and, when enabled,
async-inserted into ClickHouse (best-effort — CH failures never block trading).
Live runners also emit **`stink.account_snapshots`** (~45s) from `flex_margin` /
spot balances so Grafana can plot real portfolio value.

| env | role |
|-----|------|
| `CLICKHOUSE_HOST` | required to enable |
| `CLICKHOUSE_PORT` | native TCP (default `9000`) |
| `CLICKHOUSE_USER` / `CLICKHOUSE_PASSWORD` | auth |
| `CLICKHOUSE_DATABASE` | default `stink` |
| `STINK_CLICKHOUSE=0` | kill-switch |
| `STINK_CLICKHOUSE_SNAPSHOT_S` | snapshot cadence seconds (default `45`) |

Tables: `stink.futures_trades`, `stink.account_snapshots`, `stink.gateway_heartbeats`
(see `research/CLICKHOUSE.md`).

```bash
# ensure schema + backfill jsonl + smoke
$PY -m stink_quoter.futures.clickhouse --ensure-schema --backfill --smoke
# one-shot live equity snapshot
$PY -m stink_quoter.futures.clickhouse --ensure-schema --snapshot-now
```

### Gateway watchdog + roll

```bash
# heartbeats → CH + journal ALERT lines (every 1 min)
cp deploy/stink-quoter-gateway-watchdog.* ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now stink-quoter-gateway-watchdog.timer
$PY -m stink_quoter.gateway.watchdog --dry-run-alert

# cutover / rollback C++ gateway (build→ctest→restart→health-gate→lives)
deploy/gateway_roll.sh          # or: roll / rollback / build-only
```

Details: [`gateway-cpp/README.md`](gateway-cpp/README.md) (ops / watchdog section).

Grafana equity (real portfolio value):

```sql
SELECT ts, portfolio_value AS equity_usd
FROM stink.account_snapshots
WHERE venue = 'futures_flex' AND asset = ''
ORDER BY ts
```

### Quote currency

Account is **USDC**-funded. Live defaults to `XBTUSDC`, `ETHUSDC`, `SOLUSDC`,
`XRPUSDC`, `ADAUSDC`, `LINKUSDC`. **HYPEUSD** needs **ZUSD** (no HYPEUSDC) and is
skipped until funded.

## Manual runs

```bash
cd /home/dev/dev/lab/stink-quoter
PY=/home/dev/.venvs/dev/bin/python

# paper
$PY -m stink_quoter.live.runner --paper --cycles 3

# live validate (no place)
STINK_LIVE=1 STINK_LIVE_ORDERS=1 $PY -m stink_quoter.live.runner --live --validate-only --cycles 2

# live for real
STINK_LIVE=1 STINK_LIVE_ORDERS=1 $PY -m stink_quoter.live.runner --live

# tests
$PY -m pytest tests/ -q
```

## Research

Experiment modules write markdown under `research/` and JSON under `research/out/`:

```bash
cd /home/dev/dev/lab/stink-quoter
PY=/home/dev/.venvs/dev/bin/python

$PY -m stink_quoter.strategy.experiments
$PY -m stink_quoter.futures.experiments
$PY -m stink_quoter.futures.trail_stress
$PY -m stink_quoter.strategy.spot_expand_trail
```

Notebooks: `research/notebooks/` (repo root still on `sys.path` via absolute `ROOT`).

**Risk:** live posts real limit buys and market-sells exits. Optimistic research
fills ≠ live EV. Cap equity at $100 for sizing; you can lose more than day-loss
limit on a bad fill+exit path before the kill fires.

See [research/STRATEGY.md](research/STRATEGY.md) and [research/RESULTS.md](research/RESULTS.md).
