# Phase 0 data contract

This document freezes the Phase 0 storage and semantic contract.  Implementations MUST
use these names and MUST NOT introduce a parallel UM/CM schema.  The durable tables may
be DuckDB tables; numeric columnar processing is NumPy-based.  There is no pandas
representation in this contract.

## Identity, time, units, and lineage

Every row has the identity prefix below (derived rows retain it from their inputs):

| Column | Meaning |
| --- | --- |
| `venue` | Exchange identifier.  Phase 0 value is exactly `binance`. |
| `market_type` | Exactly `um` (USDⓈ-M) or `cm` (COIN-M).  It is never inferred from a symbol string. |
| `symbol` | Binance's uppercase contract symbol, for example `BTCUSDT` or `BTCUSD_PERP`. |
| `event_time_ms` | UTC Unix epoch milliseconds for the event or observation. |
| `source_file` | Binance Vision archive URL/path for a raw row; for a derived row, the immutable input-manifest URI. |
| `source_sha256` | SHA-256 of the raw ZIP archive; for a derived row, the deterministic SHA-256 of its sorted input manifest. |
| `ingest_version` | Immutable ingestion/derivation version that wrote the row. |

`event_time_ms` is the sole internal time representation.  Dates in source paths and
partitions are UTC dates.  All time windows are half-open, `[start_time_ms,
end_time_ms)`; a point event belongs at its own `event_time_ms`.  An input timestamp in
another unit is a parse error until explicitly converted at the input boundary.  Do not
store local timestamps, naïve datetimes, or a mixture of milliseconds and microseconds.

The identity prefix is part of **every** primary key and index described below.  A query,
join, cache key, session identifier, bar identifier, and derived-data lookup MUST include
`venue`, `market_type`, and `symbol`.  `BTCUSDT` in UM and a CM contract are different
instruments even when their text happens to resemble one another; they MUST NOT be
combined without an explicit, later cross-market analysis.

Quantities are decimal values (not binary float values in durable storage).  The three
named quantity columns have fixed meanings:

- `contracts_qty`: exchange contract count;
- `base_qty`: underlying/base-asset amount;
- `quote_qty`: quote-currency notional.

`NULL` means the source did not report that unit.  It does **not** mean zero and it must
not be synthesized merely to make UM and CM look alike.  For UM Vision `trades`, `qty`
maps to `base_qty` and source `quote_qty` maps to `quote_qty`; `contracts_qty` remains
`NULL` unless separately reported by an instrument-aware source.  For CM Vision `trades`,
`qty` maps to `contracts_qty` and `baseQty` maps to `base_qty`; `quote_qty` remains
`NULL` when not reported.  The same rule applies to depth, liquidation, and OI fields.
A derived quote notional MAY be calculated in a separately named derived column, but it
MUST NOT overwrite a native quantity column.

## Binance Vision source hierarchy

Binance Vision is the historical source.  Ingest USDⓈ-M first (`um`), then run the same
pipeline for COIN-M (`cm`).  This is an ordering and coverage priority, not a fallback
that permits rows from one market type to fill a gap in the other.  The base URL is
`https://data.binance.vision/`.

For each market type, use daily archives before their corresponding monthly archives;
use daily files for incremental/recent recovery and monthly files for backfill only when
the same content is not also selected from daily files.  An overlapping archive is not a
second event source.  Raw archive names and sidecar checksums are:

```text
# D is YYYY-MM-DD and M is YYYY-MM; T is um first, then cm.
data/futures/T/daily/trades/SYMBOL/SYMBOL-trades-D.zip
data/futures/T/daily/aggTrades/SYMBOL/SYMBOL-aggTrades-D.zip
data/futures/T/daily/bookDepth/SYMBOL/SYMBOL-bookDepth-D.zip
data/futures/T/daily/liquidationSnapshot/SYMBOL/SYMBOL-liquidationSnapshot-D.zip
data/futures/T/daily/metrics/SYMBOL/SYMBOL-metrics-D.zip
data/futures/T/monthly/fundingRate/SYMBOL/SYMBOL-fundingRate-M.zip

# Where available, the same event archives can have monthly backfill archives.
data/futures/T/monthly/DATASET/SYMBOL/SYMBOL-DATASET-M.zip

# The archive checksum is its sibling, not an inferred hash.
<archive-path>.CHECKSUM
```

`trades` is the execution source for `raw_trades` and is preferred because it has native
trade IDs.  `aggTrades` is only an explicit, documented fallback when `trades` is
unavailable for that `(market_type, symbol, UTC date)`; it MUST be marked
`source_dataset = 'aggTrades'`, with `trade_id` set to the aggregate trade ID.  An
aggregate trade is not expanded into invented constituent trades, and trade and aggregate
trade rows are never co-mingled in the same calculation unless that calculation explicitly
requests one dataset.  The normal path uses `source_dataset = 'trades'`.

### UM `trades` archive header

The source-verified header in
`BTCUSDT-trades-2023-08-07.zip` is exactly:

```text
id,price,qty,quote_qty,time,is_buyer_maker
```

The ingestion boundary deliberately normalizes exactly one complete header mapping at a
time; it does not guess individual field aliases.  The source form above maps directly to
`id`, `price`, `qty`, `quote_qty`, `time`, and `is_buyer_maker`.  The only supported
canonical alias form is the complete camelCase mapping:

```text
id,price,qty,quoteQty,time,isBuyerMaker
```

Both forms have identical field semantics.  A mixed, unknown, duplicated, or incomplete
header is rejected.

`metrics` supplies native-granularity UM open-interest observations.  An
`open_interest` observation MUST contain `open_interest_base_qty`, sourced from
`sum_open_interest`; `open_interest_quote_qty`, sourced from
`sum_open_interest_value`, is optional and MUST NOT stand in for a missing base
quantity.  `fundingRate` supplies funding-only observations: they contain a funding
rate and no open-interest quantities.  Funding MUST remain at its exchange
publication cadence.  Do not forward-fill it into bars or trade ticks.  `bookDepth`
and `liquidationSnapshot` are independent optional data products; their absence
cannot be substituted by a REST, websocket, or another market type in a historical
run governed by this contract.

## Raw tables

All listed key columns are `NOT NULL` except where the field semantics explicitly permit
`NULL`.  In addition to the identity prefix, each raw table stores `source_dataset` using
the exact Vision dataset directory name.

### `raw_trades`

| Column | Meaning |
| --- | --- |
| `trade_id` | Native trade ID for `trades`, or aggregate trade ID for the explicit `aggTrades` fallback. |
| `price` | Execution price. |
| `contracts_qty`, `base_qty`, `quote_qty` | Native quantities under the unit rules above. |
| `is_buyer_maker` | Native Binance flag. |
| `aggressor_side` | Derived, exactly `buy` or `sell`. |

Primary key: `(venue, market_type, symbol, source_dataset, trade_id)`.

Indexes: `(venue, market_type, symbol, event_time_ms, trade_id)` and `(venue,
market_type, symbol, source_dataset, event_time_ms)`.

Aggressor mapping is frozen: `is_buyer_maker = true` means the buyer supplied resting
liquidity, therefore `aggressor_side = 'sell'`; `false` means the seller was passive,
therefore `aggressor_side = 'buy'`.  Missing or unparsable flags are rejected, not guessed
with a tick rule.  Buy volume and sell volume in every downstream table mean aggressive
buy and aggressive sell volume respectively.

### `raw_depth_samples`

| Column | Meaning |
| --- | --- |
| `book_depth` | Signed percentage-from-reference band exactly as reported by Vision; its sign is semantically significant. |
| `aggregate_contracts_qty`, `aggregate_base_qty`, `aggregate_quote_qty` | Side-less aggregate quantity at the reported band.  For UM `bookDepth`, source `depth` maps to `aggregate_base_qty` and source `notional` maps to `aggregate_quote_qty`; `aggregate_contracts_qty` is `NULL`. |
| `depth_kind` | Exactly `sampled_aggregate`. |

Primary key: `(venue, market_type, symbol, event_time_ms, book_depth)`.

Index: `(venue, market_type, symbol, event_time_ms)`.

`bookDepth` is a sampled aggregate-depth observation.  Its `percentage` value is a
signed distance from Vision's reference: a negative band is below that reference and a
positive band is above it.  The sign MUST be preserved losslessly; it is not a magnitude
to normalize with an absolute-value conversion, and opposite-signed bands are distinct
observations.  Vision does not identify those bands as bid or ask sides.

`bookDepth` is **not** an L2 event stream, a reconstructable order book, price-level
ladder, or BBO feed.  No consumer may infer queue position, individual price levels,
additions/cancels, spread, or contemporaneous best bid/ask from this table.  The
`depth_kind` literal makes this limitation queryable.

### `raw_liquidations` and `raw_source_availability`

`raw_liquidations` columns are `liquidation_id`, `side`, `price`, and
`contracts_qty`/`base_qty`/`quote_qty`.  `side` is the liquidated order side (`buy` or
`sell`), not trade aggressor side.  Its primary key is `(venue, market_type, symbol,
liquidation_id)` and its time index is `(venue, market_type, symbol, event_time_ms,
liquidation_id)`.

Liquidation coverage is represented independently in `raw_source_availability`:
`venue`, `market_type`, `symbol`, `source_dataset`, `utc_date`, `availability_status`,
`checked_time_ms`, `source_file`, `source_sha256`, and `ingest_version`.  Its primary key
is `(venue, market_type, symbol, source_dataset, utc_date)` and its index is `(venue,
market_type, symbol, source_dataset, availability_status, utc_date)`.
`availability_status` is exactly one of `available`, `unavailable`, `invalid`, or
`not_checked`.  A missing archive, archive gap, parse failure, or unqueried date MUST be
recorded here.  It MUST NOT produce zero-valued liquidation rows or be interpreted as no
liquidations occurred.

### `raw_open_interest_funding`

This table holds source-rate observations only; it does not align them to bars.
Columns are `observation_kind` (`open_interest` or `funding`),
`open_interest_contracts_qty`, `open_interest_base_qty`, `open_interest_quote_qty`,
`funding_rate`, and `funding_time_ms`.  An `open_interest` row MUST provide
`open_interest_base_qty`; its quote quantity is optional.  A `funding` row MUST
provide `funding_rate` and has no open-interest quantities, so it remains a valid
funding-only observation.  Fields irrelevant to the observation kind are `NULL`.
`event_time_ms` is the source observation/publication time; a funding row also
records its specified `funding_time_ms` when supplied.

Primary key: `(venue, market_type, symbol, observation_kind, event_time_ms)`.

Indexes: `(venue, market_type, symbol, event_time_ms)` and `(venue, market_type,
symbol, observation_kind, funding_time_ms)`.

## Derived tables

A derived row's `source_file` and `source_sha256` identify the immutable input manifest,
not a fictitious Binance archive.  Its `ingest_version` identifies the derivation version.
All aggregates retain native quantity columns using the same `contracts_qty`, `base_qty`,
and `quote_qty` suffix convention; a computation must choose and record its `volume_unit`
(`contracts`, `base`, or `quote`) rather than silently compare incompatible volumes.

### `footprint_bars`

Columns beyond the identity prefix: `bar_id`, `bar_kind` (`time`, `tick`, `volume`, or
`dollar`), `bar_parameter`, `volume_unit`, `start_time_ms`, `end_time_ms`, `open_price`,
`high_price`, `low_price`, `close_price`, `trade_count`, `buy_volume`, `sell_volume`,
`delta_volume`, `cumulative_delta_volume`, and `session_id`.

Primary key: `(venue, market_type, symbol, bar_id)`.

Indexes: `(venue, market_type, symbol, bar_kind, bar_parameter, start_time_ms)` and
`(venue, market_type, symbol, session_id, start_time_ms)`.

`bar_id` is deterministic from the identity prefix, bar definition, and its ordered input
range.  `delta_volume = buy_volume - sell_volume`; the three volume columns use
`volume_unit`.  Time, tick, volume, and dollar bars are separate parameterized series and
must not share a `bar_id` namespace.

### `footprint_cells`

Columns: `bar_id`, `price`, `volume_unit`, `buy_volume`, `sell_volume`, `delta_volume`,
`imbalance_ratio`, `imbalance_side` (`buy`, `sell`, or `none`), `stack_length`, and
`stack_side` (`buy`, `sell`, or `none`).

Primary key: `(venue, market_type, symbol, bar_id, price)`.

Indexes: `(venue, market_type, symbol, bar_id, price)` and `(venue, market_type, symbol,
bar_id, imbalance_side)`.

Cells inherit the parent bar's time range and session.  Thresholds used to produce
imbalance and stack fields are part of the bar derivation manifest; they are not implicit
global constants.

### `profiles` and `profile_cells`

`profiles` represents a session, rolling, or composite histogram.  Its columns are
`profile_id`, `profile_kind` (`session`, `rolling`, or `composite`), `session_id` (NULL
for a non-session profile), `start_time_ms`, `end_time_ms`, `volume_unit`,
`value_area_fraction`, `poc_price`, `vah_price`, `val_price`, and `total_volume`.

Primary key: `(venue, market_type, symbol, profile_id)`.

Indexes: `(venue, market_type, symbol, profile_kind, start_time_ms)` and `(venue,
market_type, symbol, session_id)`.

`profile_cells` stores the required raw price-volume histogram with `profile_id`, `price`,
`volume`, and `volume_unit`.  Its primary key is `(venue, market_type, symbol,
profile_id, price)` and its index is `(venue, market_type, symbol, profile_id, price)`.
`value_area_fraction` is recorded on every profile (the standard default is `0.70`, never
assumed by readers).  `poc_price`, `vah_price`, and `val_price` are computed only from
that profile's cells and interval.

### `vwap_bands`

Columns: `vwap_id`, `vwap_kind` (`session` or `rolling`), `session_id` (NULL for rolling),
`start_time_ms`, `end_time_ms`, `volume_unit`, `vwap_price`, `weighted_stddev`,
`band_multiplier`, `lower_band_price`, and `upper_band_price`.

Primary key: `(venue, market_type, symbol, vwap_id)`.

Indexes: `(venue, market_type, symbol, vwap_kind, end_time_ms)` and `(venue,
market_type, symbol, session_id, end_time_ms)`.

Bands are volume-weighted standard-deviation bands around `vwap_price`; the multiplier is
stored, never assumed.  A session VWAP is anchored at that session's `start_time_ms`.

### `untested_zones`

Columns: `zone_id`, `zone_type` (`npoc`, `gap`, or `tail`), `origin_session_id`,
`created_time_ms`, `lower_price`, `upper_price`, `reference_price`, `status`
(`untested`, `partially_filled`, or `filled`), `first_revisit_time_ms`, `filled_time_ms`,
`time_to_fill_ms`, and `fill_fraction`.

Primary key: `(venue, market_type, symbol, zone_id)`.

Indexes: `(venue, market_type, symbol, status, created_time_ms)` and `(venue,
market_type, symbol, zone_type, origin_session_id)`.

A naked POC has `lower_price = upper_price = reference_price`.  A gap/tail records its
range in `lower_price` and `upper_price`; `reference_price` is its canonical level.  A
zone is created only after the originating session/window closes.  While still untested,
the fill fields are `NULL`; they are not zero.  A revisit records partial versus full fill
explicitly.

## Required quality gates

An ingestion or derivation run is invalid unless all applicable gates pass:

1. **Checksum and lineage.** Download the sibling `.CHECKSUM`, verify the ZIP's SHA-256
   before parsing, and persist the verified digest in `source_sha256`.  Do not ingest an
   archive with a missing, mismatched, or unverified checksum as valid data.
2. **Duplicate IDs.** Reject duplicate primary keys and conflicting repetitions of native
   IDs.  Reprocessing the same archive is idempotent; overlapping daily/monthly coverage
   must deduplicate by the frozen primary key, never double-count volume.
3. **Monotonic time.** Within each source file and ordered entity stream, timestamps must
   be nondecreasing.  Out-of-order rows, timestamps outside the file's UTC partition, and
   incompatible timestamp units are quarantined rather than silently sorted away.
4. **Volume reconciliation.** For every footprint bar, sum of cells equals the bar's buy,
   sell, and delta volumes in its declared `volume_unit`; bar buy plus sell volume equals
   the accepted input trade volume for the bar.  Profile-cell volume sums equal
   `profiles.total_volume`.  A `NULL` native quantity is not converted to zero to satisfy a
   reconciliation.
5. **Session boundaries.** Sessions are assigned by the reusable Asia/London/CME/NY
   calendar, including DST rules, with every event in exactly one applicable half-open
   session interval.  Session definitions and version are part of the derivation manifest;
   no process may use host-local time.
6. **No future leakage.** A derived row at its `end_time_ms` may use only raw events with
   `event_time_ms < end_time_ms` and source observations published no later than that
   instant.  Profiles, final session VWAPs, zones, fills, and OI/funding values are not
   backdated into an earlier decision timestamp.  A zone may enter live state only after
   its origin closes, and its filled status changes only at its recorded revisit time.
