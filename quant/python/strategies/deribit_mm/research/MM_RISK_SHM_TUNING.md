# MM / risk tuning — event+SHM path (2026-08-20)

Evidence-backed parameter pass for `deribit_mm` on the C++ gateway SHM notify/MD
path. **No ClickHouse MCP** — queried via native `clickhouse_driver` using
`~/.env` credentials (secrets not recorded here).

## Data inventory

| Source | Location | What |
|--------|----------|------|
| ClickHouse | DB `deribit_btc` (native port from `CLICKHOUSE_*`) | `book_snapshots` (~6.1M), `trades` (~198k), `volatility_indexes` (`btc_usd`), `perpetuals`, `price_indexes`, `feed_events`, instruments |
| Local parquet | `~/.data/deribit-historical/trades/BTC-PERPETUAL/` | ~30k trades (2018-08-14→18); checkpoint DB alongside |
| Hetzner S3 | bucket `S3_DERIBIT_BUCKET` (`mercat-deribit`), prefix `historical/data/trade/BTC/…` | Daily `*.parquet.zstd` (e.g. 2019, 2024, 2025-11) |
| Live path | C++ SHM rings `deribit_gateway_notify` / `deribit_gateway_md` | Event wakes + BBO ticks for runner |

## Evidence snapshots (CH, recent BTC-PERPETUAL)

- **DVOL** (`btc_usd`): ~**35.9%**
- **Realized** (1s / 15s trade mid): ~**19–20%** ann.
- **Top-of-book spread**: ~**0.078 bps** (1 tick at ~64k)
- **Book mid moves**: `|dmid|≥5 bps` ≈ **0** in 20k updates; `≥1 bps` ≈ **0.45%**
- **Trade size USD**: p50 ~140, p90 ~9.5k
- **Approx signed markout**: ~**+0.45 bps** mean (mild adverse)

Local 2018 tape: higher vol (~60–70% ann.), mark–index basis p50 ~6 bps — used only as secondary stress context.

## Parameter changes (SHM-first)

| Knob | Was | Now | Why |
|------|-----|-----|-----|
| `mkt_impact` | 0.5 bp | **1.0 bp** | 1-tick books + mild adverse markout → slightly wider base |
| `vol_prior` | 100% | **40%** | Align above DVOL ~36%, not archival 100% |
| `risk_charge_vol` | 0.25 | **0.35** | Wider layer spacing under vol |
| `pct_lim_long/short` | 100% / 200% | **50% / 100%** | Defensive inventory caps |
| `pct_qty_base` | 1% equity | **0.5%** | Smaller clip size |
| `inventory_skew_bps` | _(none)_ | **5.0** | Price skew with inventory (not only layer count) |
| `max_position_btc` | _(none)_ | **0.0008** | Hard cancel/no-trade stop (~1e-3 BTC equity lab) |
| `max_layers` default | 5 | **1** | Micro equity; raise via env for larger books |
| `requote_min_ms` | 750 | **400** | SHM wake ≪1 ms; still coalesce |
| `mid_drift_bps` | 5.0 | **1.5** | 5 bps almost never fires on CH book sample |
| Kill | — | `DERIBIT_MM_KILL` | Cancel + pause |
| Stale MD | — | `DERIBIT_MM_MD_STALE_MS` (default 2000) | Skip quote + cancel_all once |

Runner prefers **fresh SHM MD** for BBO; RPC fallback when SHM missing/stale.
Position size normalized via `size_currency` or USD→BTC (`size/spot`).

## Safety

Deploy units keep **`DERIBIT_MM_LIVE_ORDERS=0`**. Do **not** flip live with prod keys
without an explicit go-ahead. Kill switch: `DERIBIT_MM_KILL=1`.

See also **`research/LIVE_SIZING.md`** for ~0.001 BTC equity live params
(`BTC-PERPETUAL` only, 10 USD min clip, `max_position_btc=0.0008`).

## Files

- `deribit_mm/strategy/engine.py` — spread / limits / skew / max position / `from_env`
- `deribit_mm/strategy/risk.py` — kill, MD freshness cache, position units
- `deribit_mm/event_loop.py` — cadence defaults
- `deribit_mm/runner.py` — SHM MD path + kill/stale guards
- `tests/test_risk_guards.py`, `tests/test_strategy_engine.py`
