# Environment variables

Deribit MM reads configuration from the process environment. Do not commit secrets.

## Credentials

Preference matches `/home/dev/.env` and mercat Deribit `ws_auth` examples. First
non-empty pair wins:

| Priority | Client id | Client secret |
|----------|-----------|---------------|
| 1 (preferred) | `DERIBIT_API_KEY` | `DERIBIT_API_SECRET` |
| 2 | `DERIBIT_CLIENT_ID` | `DERIBIT_CLIENT_SECRET` |
| 3 (archival) | `DERIBIT_KEY` | `DERIBIT_SECRET` |

| Name | Required | Default | Description |
|------|----------|---------|-------------|
| `DERIBIT_API_KEY` | For private channels / orders | _(empty)_ | Deribit API client id (`.env` name) |
| `DERIBIT_API_SECRET` | For private channels / orders | _(empty)_ | Deribit API client secret |
| `DERIBIT_CLIENT_ID` / `DERIBIT_CLIENT_SECRET` | No | _(empty)_ | Alias pair (mercat fallback) |
| `DERIBIT_KEY` / `DERIBIT_SECRET` | No | _(empty)_ | Alias pair (`example.py`) |
| `DERIBIT_AUTH_GRANT` | No | `client_credentials` | `client_credentials` (default) or `client_signature` |

Export in the shell or a local untracked `.env` (never committed):

```bash
export DERIBIT_API_KEY="…"
export DERIBIT_API_SECRET="…"
```

## Gateway

| Name | Required | Default | Description |
|------|----------|---------|-------------|
| `DERIBIT_GATEWAY_URL` | No | `unix:///tmp/deribit-gateway.sock` | Unix socket URL for gateway server bind and strategy client connect |

Prefer the **C++** gateway (`gateway-cpp/build/deribit-gateway-cpp` /
`deploy/deribit-gateway-cpp.service`) on this socket when running latency-sensitive MM.
Python `deribit-gateway` remains available as a fallback.

Example:

```bash
export DERIBIT_GATEWAY_URL="unix:///tmp/deribit-gateway.sock"
```

## Safety switches

| Name | Required | Default | Description |
|------|----------|---------|-------------|
| `DERIBIT_MM_LIVE_ORDERS` | No | `0` | When `0`, order mutators (buy/sell/edit/cancel) are dry-run. Set `1` only for intentional live orders. **Never** enable casually with prod keys. |
| `DERIBIT_USE_PROD` | No | Python: `0` / **C++ binary: `1`** | Selects production (`wss://www.deribit.com/ws/api/v2`) vs testnet. C++ defaults on because `.env` credentials are prod; Python still defaults testnet. Set explicitly when mixing. |
| `DERIBIT_MM_KILL` | No | `0` | When `1`, runner cancels all and pauses quoting. |

Venue wire for MD and private OE is **JSON-RPC over authenticated WSS** (not REST, not FIX). See `research/TRANSPORT_MD_PRIVATE.md`.

| `DERIBIT_MM_REQUOTE_MIN_MS` | No | `400` | Min ms between reconciles per instrument (SHM-path default). |
| `DERIBIT_MM_MID_DRIFT_BPS` | No | `1.5` | Requote on book/ticker when mid moved ≥ N bps. |
| `DERIBIT_MM_MD_STALE_MS` | No | `2000` | Local SHM MD age gate; stale → skip + cancel_all once. |
| `DERIBIT_MM_INVENTORY_SKEW_BPS` | No | `5` | Fair-mid skew at full long capacity. |
| `DERIBIT_MM_MAX_POSITION_BTC` | No | `0.0008` | Hard position stop (cancel + no_trade). Tuned for ~1e-3 BTC equity. |
| `DERIBIT_MM_EQUITY_BTC` | No | `1.0` | Equity base for inventory limits (set to wallet BTC). |
| `DERIBIT_MM_INSTRUMENTS` | No | _(none)_ | Optional hard filter before portfolio select. |
| `DERIBIT_MM_PORTFOLIO` | No | `auto` | `auto` / `all` / CSV names. Multi-future delta-neutral book. |
| `DERIBIT_MM_MAX_NET_DELTA_BTC` | No | `0.00035` | Hard fuse: \|net futures delta\| ≥ this → cancel + reduce-only flatten. |
| `DERIBIT_MM_AUTO_FLATTEN` | No | `1` | On hard fuse, place reduce-only market closes until \|net\| < soft band. Set `0` to cancel-only. |
| `DERIBIT_MM_FLATTEN_COOLDOWN_S` | No | `5` | Min seconds between flatten bursts. |
| `DERIBIT_MM_FLATTEN_TIMEOUT_S` | No | `30` | Max seconds for one flatten burst. |
| `DERIBIT_MM_MAX_SIDE_CLIPS` | No | `4` | Hard cap on concurrent resting clips per side (book-wide) in one cycle; hedge side always reserved ≥1 when \|net\|>0. |
| `DERIBIT_MM_PORTFOLIO_SKEW_BPS` | No | `8` | Extra mid skew from net delta / equity. |
| `DERIBIT_MM_MAX_LAYERS` | No | `1` | Quote layers per side (hard-capped at 5). |
| `DERIBIT_MM_RV_WIDEN` | No | `0` | Short-horizon mid/print RV→AS widen + size (default **off**). See `research/RV_WIDEN_AS.md`. |
| `DERIBIT_MM_RV_WIDEN_WINDOW_S` | No | `15` | Lookback seconds; clamped to `[5, 30]`. |
| `DERIBIT_MM_RV_WIDEN_BPS` | No | `2` | Half-spread widen scale on `risk_z` (selector `vol_widen_bps`). |
| `DERIBIT_MM_RV_WIDEN_Z_CAP` | No | `4` | Cap on short-horizon `risk_z`. |
| `DERIBIT_MM_RV_WIDEN_SIZE_FLOOR` | No | `0.25` | Min size multiplier under elevated RV. |
| `DERIBIT_MM_BASIS_FEATURES` | No | `0` | Master switch for Binance basis/microprice fair. **Keep off for LIVE** until a feed is wired; see `research/BINANCE_BASIS_HVN_FEATURES.md`. |
| `DERIBIT_MM_BASIS_FAIR_ALPHA` | No | `0` | α in `α·binance + (1−α)·deribit` when basis features on. |
| `DERIBIT_MM_BASIS_SKEW_SCALE` | No | `0` | Scale on EWMA basis_bps → additive mid skew. |
| `DERIBIT_MM_BASIS_EWMA_HALFLIFE_S` | No | `30` | Half-life for basis EWMA. |
| `DERIBIT_MM_BASIS_MICROPRICE_ALPHA` | No | `0` | Blend Binance microprice into ref mid. |
| `DERIBIT_MM_BASIS_IMBALANCE_SKEW_SCALE` | No | `0` | Scale on L1 imbalance → mid skew. |
| `DERIBIT_MM_MO_ALPHA` | No | `0` | Cartea MO-alpha master switch (reservation skew / one-side pause). **Keep off for LIVE**; see `research/CARTEA_ALPHA.md`. |
| `DERIBIT_MM_MO_ALPHA_KAPPA` | No | `1.0` | α mean-reversion κ (1/s). |
| `DERIBIT_MM_MO_ALPHA_ETA_POS` / `_ETA_NEG` | No | `1.0` | Shock per buy / sell aggressor count. |
| `DERIBIT_MM_MO_ALPHA_SKEW_SCALE` | No | `0.5` | Reservation skew bps per unit α. |
| `DERIBIT_MM_MO_ALPHA_MAX_SKEW_BPS` | No | `8` | Clip abs(skew_bps). |
| `DERIBIT_MM_MO_ALPHA_NO_TRADE_ABS` | No | `3` | Abs(α) threshold to suppress adverse side. |
| `DERIBIT_MM_MO_ALPHA_MIN_EVENTS` | No | `1` | Min last-bin MO events for no_trade. |
| `DERIBIT_MM_TAPE` / `DERIBIT_MM_TAPE_URL` | No | unset / `unix:///tmp/deribit-mm-tape.sock` | Attach strategy to public-print tape bus (paper Cartea). LIVE stays unset. |
| `DERIBIT_MM_TAPE_WINDOW_S` | No | `30` | Print TTL window on tape + client pull. |
| `DERIBIT_MM_TAPE_CHANNELS` | No | `trades.future.BTC.raw` | Deribit public trade channels for tape service. |
| `DERIBIT_MM_PNL_EVERY_S` | No | `30` | Journal `pnl …` equity/UPL/delta line cadence (`0` disables). |
| `DERIBIT_MM_DAILY_PNL` | No | `1` | UTC calendar-day equity PnL (`daily_pnl = equity − day_open_equity`). Set `0` to disable. |
| `DERIBIT_MM_DAILY_PNL_STATE` | No | `…/strategies/logs/deribit_mm_daily_pnl.json` | Persisted day-open equity so restarts keep the same UTC baseline. |
| `DERIBIT_MM_MAKER_FEE_BPS` | No | `1.5` | Deribit standard-tier futures/perp maker (Aug 2026 schedule). |
| `DERIBIT_MM_TAKER_FEE_BPS` | No | `3.5` | Standard-tier taker; used for fee-aware PnL / take paths. |
| `DERIBIT_MM_FEE_BUFFER_BPS` | No | `0.5` | Extra edge on top of maker for half-spread floor. |
| `DERIBIT_GATEWAY_SHM` / `DERIBIT_GATEWAY_SHM_NOTIFY` | No | `1` | Prefer C++ notify/MD rings for wakes and BBO. |

## ClickHouse ops sink

Best-effort async inserts for fills, account snapshots, and heartbeats. Soft-fail when
ClickHouse is down (never blocks quoting). See [research/CLICKHOUSE_SINK.md](../research/CLICKHOUSE_SINK.md).

| Name | Required | Default | Description |
|------|----------|---------|-------------|
| `CLICKHOUSE_HOST` | To enable | _(empty)_ | Native protocol host (from `~/.env`) |
| `CLICKHOUSE_PORT` | No | `9000` | Native TCP port |
| `CLICKHOUSE_USER` / `CLICKHOUSE_PASSWORD` | No | `default` / empty | Auth |
| `DERIBIT_MM_CLICKHOUSE` | No | on when host set | Set `0`/`false` to disable |
| `DERIBIT_MM_CLICKHOUSE_DATABASE` | No | `deribit_mm` | Ops DB (not `deribit_btc` MD) |
| `DERIBIT_MM_CLICKHOUSE_SNAPSHOT_S` | No | `30` | Account snapshot min interval (s) |
| `DERIBIT_MM_CLICKHOUSE_HB_S` | No | `30` | Heartbeat emit cadence (`0` off) |

Tables: `deribit_mm.fills`, `deribit_mm.account_snapshots`, `deribit_mm.heartbeats`,
`deribit_mm.quote_snapshots` (optional).

```bash
cd /home/dev/dev/lab/quant/python/strategies
PYTHONPATH=. /home/dev/.venvs/dev/bin/python -m deribit_mm.clickhouse --ensure-schema --smoke
```

### Watching PnL (live session)

Runner logs a structured line every `DERIBIT_MM_PNL_EVERY_S` (default 30s):

```text
pnl equity=… session_upl=… total_pl=… session_pnl=… daily_pnl=… fees_est=… maker_bps=… taker_bps=… pos_upl=… pos_rpnl=… delta=… acct_delta=…
```

- **equity / session_upl / total_pl / acct_delta** — Deribit `private/get_account_summary` (BTC) via gateway `account_summary` (**fee-inclusive**)
- **session_pnl** — `equity - equity_init` (init captured at MM **process** start; already net of fees)
- **daily_pnl** — `equity - day_open_equity` for the current **UTC** calendar day (first equity seen that day, persisted under `DERIBIT_MM_DAILY_PNL_STATE`; survives restarts). Disable with `DERIBIT_MM_DAILY_PNL=0`.
- **fees_est** — cumulative estimated maker fee on `|Δ size_currency|` between PnL polls (separate drag view; do not double-subtract from equity)
- **pos_upl / pos_rpnl / delta** — sum of futures `positions()` floating/realized PnL and `size_currency`

### Fee-aware spreads

Half-spread (`mkt_impact`) is floored at **`maker_bps + fee_buffer_bps`** (default **2.0 bps**) so post_only maker fills stay non-negative EV after fees. Taker bps is logged for flatten/cross awareness; quotes remain `post_only`.

```bash
# Tail only PnL lines from the MM unit
journalctl --user -u deribit-mm.service -f | grep --line-buffered ' pnl '

# One-shot / live helper (uses gateway; no secrets printed)
cd /home/dev/dev/lab/quant/python/strategies
PYTHONPATH=. /home/dev/.venvs/dev/bin/python -m deribit_mm.tools.pnl_watch --once
PYTHONPATH=. /home/dev/.venvs/dev/bin/python -m deribit_mm.tools.pnl_watch --every 15
```

Paper checklist (prod MD/account read-only, no orders):

```bash
export DERIBIT_USE_PROD=1
export DERIBIT_MM_LIVE_ORDERS=0
```

Testnet live (separate testnet keys):

```bash
export DERIBIT_USE_PROD=0
export DERIBIT_MM_LIVE_ORDERS=1
```

Use **testnet** API keys when `DERIBIT_USE_PROD=0`. Prod keys return `13004 invalid_credentials`
on testnet; the gateway continues on public channels only (paper still works).

## Wave 3 — C++ hot requote

| Variable | Default | Notes |
|----------|---------|--------|
| `DERIBIT_GATEWAY_HOT_REQUOTE` | `0` | In-gateway MD→quote thread |
| `DERIBIT_GATEWAY_HOT_REQUOTE_LIVE` | `0` | C++ real OE (needs `LIVE_ORDERS=1`); keep 0 until dry compare proven |
| `DERIBIT_GATEWAY_HOT_REQUOTE_VERBOSE` | `0` | Log every dry edit/place |
| `DERIBIT_MM_HOT_CTRL_PUBLISH` | `0` | Python publishes control SHM |
| `DERIBIT_MM_HOT_CTRL_SHADOW_LOG` | `0` | Log each control publish |
| `DERIBIT_MM_HOT_CTRL_SHM` | `deribit_mm_hot_ctrl` | SHM name |
