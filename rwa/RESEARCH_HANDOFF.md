# Kraken Futures × Hyperliquid HIP-3 Research Handoff

## Objective

Determine whether a cross-venue, market-neutral strategy on matched tokenized-stock perpetuals is profitable **after executable costs**. Do not treat a same-ticker mapping as proven identity: confirm price-source methodology, funding/index definition, corporate-action treatment, trading hours, and halts before enabling an instrument.

## Candidate map

| Underlying | Kraken Futures | Hyperliquid HIP-3 |
|---|---|---|
| AAPL | `PF_AAPLXUSD` | `xyz:AAPL` |
| AMZN | `PF_AMZNXUSD` | `xyz:AMZN` |
| COIN | `PF_COINXUSD` | `xyz:COIN` |
| CRCL | `PF_CRCLXUSD` | `xyz:CRCL` |
| EUR | `PF_EURUSD` | `xyz:EUR` |
| GBP | `PF_GBPUSD` | `xyz:GBP` |
| GOOGL | `PF_GOOGLXUSD` | `xyz:GOOGL` |
| HOOD | `PF_HOODXUSD` | `xyz:HOOD` |
| META | `PF_METAXUSD` | `xyz:META` |
| MSTR | `PF_MSTRXUSD` | `xyz:MSTR` |
| NVDA | `PF_NVDAXUSD` | `xyz:NVDA` |
| SPCX | `PF_SPCXXUSD` | `xyz:SPCX` |
| TSLA | `PF_TSLAXUSD` | `xyz:TSLA` |

Kraken contract size and tick size must be queried from the live instrument registry at startup. Never hard-code them.

## Current evidence

- Taker/taker BBO crosses do not survive conservative costs OOS. AAPL was negative; NVDA’s in-sample result disappeared OOS; TSLA showed no signal.
- Maker-on-Kraken had no modeled fills under conservative queue assumptions.
- Maker-on-HIP-3 / taker-hedge-on-Kraken is a hypothesis only: 1–4 AAPL OOS modeled fills across queue-position scenarios. This is insufficient to infer profitability.
- Public first-day-of-month samples are useful for schema validation, not deployment. Continuous history needs a data-provider subscription or self-collected data.

## Costs

Use account-specific values at runtime. Conservative research defaults:

| Venue | Maker | Taker |
|---|---:|---:|
| Kraken Futures tier zero, `MTF Linear Rebate Fees` | 2 bps | 5 bps |
| HIP-3 non-growth, Tier 0, deployer scale 1 | 3 bps | 9 bps |

HIP-3 growth mode and account discounts can reduce costs. They are not safe assumptions until `userFees` and live asset metadata are captured for the trading account.

## Collection and storage

### Production collector: Rust WAL

Use the data-only Rust collector in `rwa/collector-rs` for all new collection. It subscribes only to public market-data feeds; it does **not** submit orders, use private credentials, or have authenticated trading capability.

Run these commands from `rwa/collector-rs`:

```bash
# Collect AAPL from both venues until Ctrl-C.
cargo run -- --underlying AAPL

# Collect multiple underlyings; repeat --underlying once per symbol.
cargo run -- --underlying AAPL --underlying MSFT --underlying NVDA

# Bounded ten-second smoke run. It is safe to remove after inspection.
cargo run -- --data-dir /tmp/rwa-smoke --underlying AAPL --run-for-seconds 10
```

`--data-dir` defaults to `/var/rwa/raw`. The collector derives `PF_<SYMBOL>XUSD` for Kraken Futures and `xyz:<SYMBOL>` for Hyperliquid. `Ctrl-C` and `--run-for-seconds` both stop the feeds, drain the dispatcher and WAL writer, finalize completed segments, and write `<data-dir>/session-manifest.json`.

The default operational durability settings are:

- `--max-segment-bytes 268435456` (256 MiB before compression);
- `--sync-interval-seconds 1`;
- UTC-hour partitioning, with an additional rotation before a record would exceed the size limit.

The raw root is partitioned by venue, UTC date, instrument, and channel:

```text
/var/rwa/raw/
  <venue>/<YYYY-MM-DD>/<instrument>/<channel>/
    <utc-hour>-<suffix>.wal.zst
  session-manifest.json
```

Completed files are **binary** WAL records, Zstandard-compressed as `.wal.zst`; they are not NDJSON. Conceptually, an uncompressed segment starts with a WAL magic/version header and then appends records as `length | encoded event | CRC32`. An encoded event carries venue, channel, instrument, the venue event timestamp, the local receive timestamp, optional venue sequence, and the unmodified raw payload bytes. The raw payload bytes plus event and receive timestamps are the source of truth; normalized tables and derived datasets are reproducible views, not replacements.

An active segment is written as `.partial`. On rotation or clean shutdown the writer flushes/syncs it, compresses it to a temporary Zstandard file, syncs that file, and atomically renames it to `.wal.zst`. Only completed `.wal.zst` files are ready for downstream ingestion. The session manifest records lifecycle and integrity facts, including stream message counts, reconnects, and sequence gaps.

#### Interrupted-run recovery

An unclean exit may leave one or more `.partial` files. Do not rename, ingest, or discard them blindly. The collector currently has **no automatic recovery and no recovery CLI subcommand**; a new run leaves old partials untouched and opens a new segment suffix.

Recover a partial with the public Rust helper `rwa_collector::wal::recover_partial_segment(path)`. It validates the header and scans length-delimited records in order, checking each record's CRC32. Its result provides the checksum-valid events, `valid_bytes` (the safe truncation boundary), and a `Complete`, `Truncated`, or `Corrupt` tail classification. Preserve the original until the valid events have been re-emitted into a newly finalized WAL segment and verified; never promote a `.partial` by merely renaming it.

Write derived analytical datasets, including Parquet, to a separate derived-output tree (for example, `/var/rwa/derived`). Derived Parquet must never overwrite, replace, or be mistaken for the raw WAL archive.

### Retired research collector: Python NDJSON

`rwa/collect_feeds.py` is the retired research collector. Its `rwa/data/raw/<venue>/<YYYY-MM-DD>/<instrument>/<channel>.jsonl` normalized NDJSON layout is historical only and is not the production storage contract. Do not start new production captures with it or mix its NDJSON files with Rust WAL data.

### Required collection feeds

Collect raw messages plus a local UTC receive timestamp. Do not replace raw data with candles.

#### Kraken Futures

- Endpoint: `wss://futures.kraken.com/ws/v1`
- Book subscribe:
  ```json
  {"event":"subscribe","feed":"book","product_ids":["PF_AAPLXUSD"]}
  ```
- Trades subscribe:
  ```json
  {"event":"subscribe","feed":"trade","product_ids":["PF_AAPLXUSD"]}
  ```
- Persist book snapshots and deltas, including `seq`; a sequence gap invalidates the reconstructed book and requires resubscription.
- Ping at least every 60 seconds; reconnect and obtain a new snapshot before accepting deltas.

#### Hyperliquid HIP-3

- Endpoint: `wss://api.hyperliquid.xyz/ws`
- Book subscribe:
  ```json
  {"method":"subscribe","subscription":{"type":"l2Book","coin":"xyz:AAPL","fast":true}}
  ```
- Trades subscribe:
  ```json
  {"method":"subscribe","subscription":{"type":"trades","coin":"xyz:AAPL"}}
  ```
- `fast: true` provides five book levels. Use regular `l2Book` for 20 levels when depth-walk simulation requires it.
- Record channel, server event time, the full raw payload, and local receive time.

## Simulation requirements

1. Replay book snapshots/deltas in sequence and reject any gap interval.
2. Use empirical local-receive latency distributions from collector data.
3. Calibrate queue-position/fill distributions with actual passive paper fills; historical public trades do not reveal our queue rank.
4. Simulate partial fills, cancels, acknowledgements, hedge depth, funding, and exposure during hedging.
5. Walk-forward tune only on prior data. Require positive results on untouched data under pessimistic fees, latency, and queue assumptions.

## Deployment gates

No live trading until all pass:

1. Contract identity and corporate-action treatment verified for the chosen pair.
2. At least 20–60 complete trading days of continuous synchronized data.
3. At least several hundred OOS simulated fills, positive after pessimistic stress.
4. Paper execution reconciles modelled vs actual fill/latency statistics.
5. Hard risk controls: one instrument, one order, bounded notional, bounded unhedged time, cancel-on-stale-hedge, daily loss cap, circuit breaker, and durable audit log.

## Quant-lab package (2026-08-21; frame update)

Package:
[`lab/quant/python/strategies/hip3_kraken_arb`](../quant/python/strategies/hip3_kraken_arb).

**Operating frame:** long-timeframe **portfolio MM** across venues; take
**cross/arb legs only when risk-free / locked** (displayed cross clears
conservative RT costs with fresh quotes + verified identity). Statistical
basis / CarryMM fade stays **research-only**. **LIVE off.** Pre-OE gates:
`hip3_kraken_arb/research/PRE_OE_GATES.md`.

This RWA tree remains the production WAL collector + Tardis signal-study
home. Prefer continuous `/var/rwa` receive-timestamp WAL over more Tardis
first-day samples. User systemd template (MD only):
`collector-rs/deploy/rwa-collector@.service`.

## Existing utilities

- `market_audit.py`: live candidate discovery.
- `cross_venue_bbo_study.py`: taker/taker BBO signal study.
- `maker_hedge_study.py`: maker/taker queue-position sensitivity study.

## Sources

- Kraken Futures WebSocket: https://docs.kraken.com/exchange/api-reference/futures-websocket/
- Kraken Futures book feed: https://docs.kraken.com/exchange/api-reference/futures-websocket/book
- Kraken Futures trade feed: https://docs.kraken.com/exchange/api-reference/futures-websocket/trade
- Hyperliquid subscriptions: https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/websocket/subscriptions
- Kraken Futures instruments: https://futures.kraken.com/derivatives/api/v3/instruments
- Kraken Futures fees: https://futures.kraken.com/derivatives/api/v3/feeschedules
