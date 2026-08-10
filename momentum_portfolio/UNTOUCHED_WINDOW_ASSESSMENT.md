# Untouched Raw-Trade Window Assessment

Assessment as of **2026-08-10 UTC**. This runner queried object/file metadata and bounded schema prefixes only. **No strategy returns, signals, positions, or outcome statistics were constructed or inspected.**

## Decision

**Yes.** A complete untouched post-2026-03-31 four-symbol window exists in Binance Vision USD-M futures daily `aggTrades`. The existing Kraken local/private-S3 source does not currently contain Q2 or Q3 2026 raw trades for the full universe.

The frozen scored window is **2026-05-01 00:00:00 UTC through 2026-08-01 00:00:00 UTC (end exclusive)**. April 2026 is acquisition/warmup only. Folds are fixed as May, June, and July; they may not be moved after outcomes are seen.

## Availability actually queried

### Kraken local/private S3

- `/home/dev/.data/kraken-historical/zips/trades/2026Q1_Kraken_Trading_History_Q1_2026.zip`: 1,449,313,915 bytes; pair members present: XBTUSD, ETHUSD, SOLUSD, HYPEUSD.
- Private-S3 `2026Q1` metadata: BTC=present, 55110120 bytes, ETH=present, 27772667 bytes, SOL=present, 21479286 bytes, HYPE=present, 3802780 bytes.
- Private-S3 `2026Q2` metadata: BTC=not found, ETH=not found, SOL=not found, HYPE=not found.
- Private-S3 `2026Q3` metadata: BTC=not found, ETH=not found, SOL=not found, HYPE=not found.

Only the Q1 local archive and Q1 S3 parquet objects are present. Therefore the existing Kraken loader cannot supply any all-four-symbol raw-trade interval after 2026-03-31.

### Binance Vision USD-M futures daily aggTrades

The public bucket listing was queried independently for every symbol. Exact object dates are serialized in `binance_vision.availability_by_symbol[*].available_dates`; the common exact list is in `binance_vision.common_available_dates`.

| Symbol | Exact contiguous availability | Missing dates through 2026-08-09 | Daily ZIPs | Compressed bytes |
|---|---|---:|---:|---:|
| BTCUSDT | 2026-04-01 through 2026-08-08 | 2026-08-09 | 130 | 2,109,572,819 (1.965 GiB) |
| ETHUSDT | 2026-04-01 through 2026-08-08 | 2026-08-09 | 130 | 2,036,445,707 (1.897 GiB) |
| SOLUSDT | 2026-04-01 through 2026-08-08 | 2026-08-09 | 130 | 480,996,287 (0.448 GiB) |
| HYPEUSDT | 2026-04-01 through 2026-08-08 | 2026-08-09 | 130 | 1,084,916,197 (1.010 GiB) |

Common exact coverage is **2026-04-01 through 2026-08-08**, with missing common dates: **2026-08-09**.

Each symbol's 2026-04-01 ZIP was probed with a bounded HTTP range. All four exposed the expected seven-column schema: `agg_trade_id, price, quantity, first_trade_id, last_trade_id, transact_time, is_buyer_maker`; each first retained timestamp fell on 2026-04-01 UTC. No sampled price or quantity was retained.

## Frozen loader manifest and volume

The JSON `loader_manifest` is the reusable acquisition contract. It pins every required daily object key, byte size, ETag, timestamp/side semantics, schema, and the 2026-04-01 through 2026-08-01-exclusive acquisition interval. Full downloads must verify Binance's adjacent `.CHECKSUM` before parsing.

| Symbol | Warmup + scored ZIPs | Warmup + scored compressed | Scored ZIPs | Scored compressed |
|---|---:|---:|---:|---:|
| BTCUSDT | 122 | 2,040,590,729 (1.900 GiB) | 92 | 1,532,373,995 (1.427 GiB) |
| ETHUSDT | 122 | 1,966,675,639 (1.832 GiB) | 92 | 1,444,024,236 (1.345 GiB) |
| SOLUSDT | 122 | 461,292,642 (0.430 GiB) | 92 | 337,815,713 (0.315 GiB) |
| HYPEUSDT | 122 | 1,051,894,652 (0.980 GiB) | 92 | 923,560,752 (0.860 GiB) |
| **Total** | **488** | **5,520,453,662 (5.141 GiB)** | **368** | **4,237,774,696 (3.947 GiB)** |

## Construction compatibility

- **Five-minute VWAP/flow: compatible.** Use Unix-aligned five-minute buckets; compute `sum(price*quantity)/sum(quantity)`, base volume `sum(quantity)`, and signed aggressor volume with `is_buyer_maker=false` positive and `true` negative.
- **300-count profiles: mechanically compatible but not semantically identical.** Stable-sort by `(transact_time, agg_trade_id)`, form only complete sequential groups of 300 aggTrades, drop the trailing partial group, and expose a group only after its final timestamp. One Binance aggTrade may combine multiple fills from one taker order at one price, so this must be called a **300-aggTrade profile**, not a replication of the prior 300-Kraken-print profile.
- **Instrument caveat:** these are Binance USD-M futures, whereas the completed studies used Kraken spot USD. Venue, contract, basis, and flow population change. This is usable as a frozen external replay, not a source-identical extension.

## Outcome-sealing rule

The assessment intentionally stops at metadata/schema/coverage. The scored window remains `UNSEEN`: no bars, returns, strategy states, trade counts, or P&L were produced. The May/June/July boundaries and all object keys are fixed before any full archive is downloaded for replay.
