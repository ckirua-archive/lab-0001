# PROFILE_DATA_SPEC (Phase 0 — frozen)

Field contract for `mm_prof` derived tables. Downstream phases must use these
exact table and column names. Timestamps are **UTC microseconds since epoch**
(`int64`) unless noted. Aggressor side codes: `+1` = buy, `-1` = sell.

**Compute stack:** NumPy + Numba kernels for transforms. Polars is used only for
Parquet read/write. No pandas.

**Storage root:** `data/`

```
data/raw/market={um|cm}/dataset={aggTrades|bookDepth|liquidationSnapshot|metrics|fundingRate}/symbol=.../date=.../part.parquet
data/derived/table={table_name}/symbol=.../part.parquet
data/derived/table={footprint_levels|bar_delta|imbalance_levels}/symbol=.../bar_type=.../bar_size=.../part.parquet
```

Large footprint tables are hive-partitioned by `bar_type`/`bar_size` so the full
bar grid materializes without holding every spec in RAM. Research loaders scan
the table directory (single `part.parquet` or nested partitions).

Every raw row includes `market` (`um` | `cm`).

---

## Raw tables (Vision)

### `aggTrades`

| column | type | notes |
|--------|------|-------|
| market | str | `um` or `cm` |
| symbol | str | archive symbol |
| trade_id | int64 | agg_trade_id |
| ts | int64 us UTC | transact_time |
| price | float64 | |
| quantity | float64 | |
| first_trade_id | int64 | |
| last_trade_id | int64 | |
| is_buyer_maker | bool | buy aggressor when `false` |

### `bookDepth`

| column | type | notes |
|--------|------|-------|
| market | str | |
| symbol | str | |
| ts | int64 us UTC | |
| percentage | float64 | relative % band (neg=bid, pos=ask) |
| depth | float64 | |
| notional | float64 | |

Consumed into derived `depth_features` (not left unused).

### `liquidationSnapshot`

| column | type | notes |
|--------|------|-------|
| market | str | |
| symbol | str | |
| ts | int64 us UTC | |
| side | str | `BUY` / `SELL` |
| price | float64 | |
| quantity | float64 | |
| source_* | str | verbatim archive fields |

UM vs CM Vision CSV headers differ on fill-quantity column names
(`last_filled_quantity` / `filled_accumulated_quantity` vs
`last_fill_quantity` / `accumulated_fill_quantity`); both are accepted.

### `metrics` (open interest, native cadence)

| column | type | notes |
|--------|------|-------|
| market | str | |
| symbol | str | |
| ts | int64 us UTC | create_time |
| sum_open_interest | float64 | |
| sum_open_interest_value | float64 | |
| count_toptrader_long_short_ratio | float64 | nullable |
| sum_toptrader_long_short_ratio | float64 | nullable |
| count_long_short_ratio | float64 | nullable |
| sum_taker_long_short_vol_ratio | float64 | nullable |

Do **not** resample OI to tick/footprint resolution.

### `fundingRate` (monthly archive; native funding cadence)

| column | type | notes |
|--------|------|-------|
| market | str | |
| symbol | str | |
| ts | int64 us UTC | calc_time |
| funding_interval_hours | float64 | |
| funding_rate | float64 | last_funding_rate |

---

## Derived tables

### `classified_trades`

Raw aggTrades columns plus:

| column | type | notes |
|--------|------|-------|
| aggressor_side | int8 | `+1` buy / `-1` sell |
| classification_source | str | `exchange_flag` when validation supports it |

**Aggressor validation:** materialize runs a reliability study comparing the
exchange flag vs the tick rule (and quote rule if bid/ask exist). Report:
`AGGRESSOR_VALIDATION.md` (+ `.json`). Vision aggTrades have no top-of-book
quotes, so quote rule is typically skipped; `bookDepth` is relative-% bands,
not BBO. Production keeps `exchange_flag` only if flag↔tick agreement ≥ 0.85
on comparable trades; otherwise the report recommends `tick_rule` and the
spec `classification_source` note is updated accordingly.

### `footprint_levels`

| column | type | notes |
|--------|------|-------|
| symbol | str | |
| bar_type | str | `tick` \| `volume` \| `dollar` \| `time` |
| bar_size | str | e.g. `500`, `50.0`, `60s` |
| bar_index | int64 | dense per symbol/spec |
| bar_start | int64 us UTC | first trade in bar |
| bar_end | int64 us UTC | last trade in bar |
| price | float64 | |
| buy_volume | float64 | |
| sell_volume | float64 | |
| total_volume | float64 | buy+sell |
| delta | float64 | buy−sell |

**Full bar grid (materialize always; no smoke subset):**

| bar_type | sizes |
|----------|-------|
| tick | `500, 1000, 2500, 5000, 15000, 25000` |
| volume | `25, 50, 100, 200, 500, 1000` (BTC qty; rough tick ladder equivalents) |
| dollar | `5e5, 1e6, 2.5e6, 5e6, 1.5e7, 2.5e7` (notional USD) |
| time | `60s, 300s, 900s, 3600s` |

Volume/dollar sizes are activity-adaptive stand-ins for the tick ladder under
typical BTCUSDT UM participation (thin Asia vs busy CME/NY), not exact
duration matches.

### `bar_delta`

| column | type | notes |
|--------|------|-------|
| symbol | str | |
| bar_type | str | |
| bar_size | str | |
| bar_index | int64 | |
| bar_start | int64 us UTC | |
| bar_end | int64 us UTC | |
| bar_delta | float64 | |
| cum_delta | float64 | running within symbol/bar_type/bar_size |
| buy_volume | float64 | |
| sell_volume | float64 | |
| total_volume | float64 | |

### `imbalance_levels`

Footprint level keys plus:

| column | type | notes |
|--------|------|-------|
| imbalance_ratio | float64 | max(buy/sell, sell/buy) |
| imbalance_flag | bool | ratio ≥ threshold |
| imbalance_direction | str\|null | `buy` / `sell` |
| stack_id | str\|null | set when stack_length ≥ min |
| stack_length | int32 | 0 if below min_stack_length |
| stack_direction | str\|null | `buy` / `sell` |

Default params: `ratio_threshold=3.0`, `min_stack_length=3` (Phase 2 sweepable).

### `session_metrics`

Sessions: `Asia`, `London`, `CME`, `NY` (DST-aware, half-open UTC).

| column | type | notes |
|--------|------|-------|
| symbol | str | |
| session_id | str | `{name}:{UTC ISO start}` |
| session_name | str | |
| session_start | int64 us UTC | inclusive |
| session_end | int64 us UTC | exclusive |
| poc | float64 | lowest-price tie-break |
| vah | float64 | |
| val | float64 | |
| value_area_fraction | float64 | default `0.70` |
| total_volume | float64 | |
| session_delta | float64 | |
| vwap | float64 | volume-weighted |
| vwap_std | float64 | volume-weighted σ |
| vwap_upper_1 | float64 | vwap + σ |
| vwap_lower_1 | float64 | vwap − σ |

VA algorithm: contiguous POC-anchored expand; equal adjacent volume prefers the **lower** price.

### `profile_histogram`

Covers **session**, **rolling**, and **composite** windows (not session-only).

| column | type | notes |
|--------|------|-------|
| symbol | str | |
| profile_id | str | session_id, `rolling:{name}:{end_us}`, or `composite:{name}:{session_id}` |
| window_type | str | `session` \| `rolling` \| `composite` |
| window_name | str | `session`, `4h@15m`, `24h@1h`, `last4`, `last8`, … |
| profile_start | int64 us UTC | |
| profile_end | int64 us UTC | |
| price | float64 | |
| volume | float64 | |

**Rolling windows (parameterized):**

| name | lookback | refresh cadence |
|------|----------|-----------------|
| `4h@15m` | 4 hours | every 15 minutes |
| `24h@1h` | 24 hours | every 1 hour |

First snapshot emits only after a full lookback is available.

**Composite windows:** volume-weighted merge (sum volumes at shared prices) of
the last N **completed** sessions at each session close:

| name | N sessions |
|------|------------|
| `last4` | 4 |
| `last8` | 8 |

### `window_metrics`

POC/VAH/VAL/VWAP for rolling and composite profiles (session metrics stay in
`session_metrics`).

| column | type | notes |
|--------|------|-------|
| symbol | str | |
| profile_id | str | matches `profile_histogram.profile_id` |
| window_type | str | `rolling` \| `composite` |
| window_name | str | |
| profile_start | int64 us UTC | |
| profile_end | int64 us UTC | |
| poc / vah / val | float64 | |
| value_area_fraction | float64 | |
| total_volume | float64 | |
| window_delta | float64 | signed delta for rolling (nan for composite histogram merge) |
| vwap / vwap_std / vwap_upper_1 / vwap_lower_1 | float64 | |
| n_sessions_merged | int32 | 0 for rolling; N used for composite |

### `depth_features`

Derived from raw `bookDepth` (must be consumed by research).

| column | type | notes |
|--------|------|-------|
| symbol | str | |
| ts | int64 us UTC | snapshot timestamp |
| near_band_pct | float64 | default `1.0` (% band) |
| bid_near / ask_near | float64 | notional with \|pct\| ≤ near_band_pct |
| bid_far / ask_far | float64 | notional with \|pct\| > near_band_pct |
| bid_all / ask_all | float64 | |
| imbalance_near | float64 | (bid_near−ask_near)/(bid_near+ask_near) |
| imbalance_all | float64 | (bid_all−ask_all)/(bid_all+ask_all) |
| near_share | float64 | near / all notional |

### `untested_zones`

| column | type | notes |
|--------|------|-------|
| symbol | str | |
| zone_type | str | `npoc` \| `gap` \| `tail` |
| zone_id | str | durable key |
| origin_session_id | str | |
| origin_session_name | str | |
| create_ts | int64 us UTC | |
| price_low | float64 | |
| price_high | float64 | |
| fill_ts | int64 | `-1` if untested |
| fill_status | str | `untested` \| `partial` \| `full` |
| fill_fraction | float64 | `[0, 1]` |

### `open_interest` / `funding` (derived copies)

Same columns as raw `metrics` / `fundingRate`; native cadence preserved.

---

## Ingest rules

1. Prefer **UM**; on HTTP 404 fall back to **CM** (mapped symbol, e.g. `BTCUSDT` → `BTCUSD_PERP`).
2. Record `market` on every raw row.
3. Verify `.CHECKSUM` when present.
4. Day ingest is idempotent (partition overwrite).
5. `fundingRate` is monthly; partition `date=` key is `YYYY-MM`.
6. Research windows target **≥30 available UTC days** of BTCUSDT (skip 404 days;
   keep going until enough days land). CLI: `--start` / `--end` and optional
   `--min-available-days`.

**Default research symbol:** `BTCUSDT`.

**Status:** FROZEN for Phase 0 (updated for rolling/composite, depth, full bar grid, aggressor validation).
