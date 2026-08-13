# Profile data contract

All timestamps are UTC, `datetime64[us, UTC]`; prices and volumes are `Float64`.

## Inputs

`trades`: `symbol`, `trade_id`, `ts`, `price`, `quantity`, `is_buyer_maker` (nullable), `best_bid` (nullable), `best_ask` (nullable).

## Derived data

- `classified_trades`: input fields plus `aggressor_side` (`buy` or `sell`) and `classification_source` (`exchange_flag`, `quote`, `tick`).
- `footprint_levels`: `symbol`, `bar_start`, `bar_end`, `price`, `buy_volume`, `sell_volume`, `total_volume`, `delta`.
- `session_metrics`: `symbol`, `session_id`, `session_name`, `session_start`, `session_end`, `poc`, `vah`, `val`, `total_volume`, `session_delta`, `vwap`, `vwap_std`, `vwap_upper_1`, `vwap_lower_1`.
- `profile_histogram`: `symbol`, `profile_id`, `profile_start`, `profile_end`, `price`, `volume`.

Bars are half-open `[bar_start, bar_end)`. Value area is the smallest POC-anchored contiguous range containing at least `value_area_fraction` (default 0.70) of volume. Session IDs are `name:UTC-session-start-ISO8601`.

## Storage

`sql/clickhouse.sql` is the durable ClickHouse table/primary-key contract. Python transforms emit the same field names and must not reinterpret timestamps as local time.
