-- Durable storage contract for PROFILE_DATA_SPEC.md.
-- All DateTime64 values are normalized to UTC before insertion.

CREATE TABLE IF NOT EXISTS raw_trades
(
    symbol String,
    trade_id String,
    ts DateTime64(6, 'UTC'),
    price Float64,
    quantity Float64,
    is_buyer_maker Nullable(Bool),
    best_bid Nullable(Float64),
    best_ask Nullable(Float64)
)
ENGINE = MergeTree
ORDER BY (symbol, ts, trade_id);

CREATE TABLE IF NOT EXISTS classified_trades
(
    symbol String,
    trade_id String,
    ts DateTime64(6, 'UTC'),
    price Float64,
    quantity Float64,
    is_buyer_maker Nullable(Bool),
    best_bid Nullable(Float64),
    best_ask Nullable(Float64),
    aggressor_side Enum8('buy' = 1, 'sell' = 2),
    classification_source Enum8('exchange_flag' = 1, 'quote' = 2, 'tick' = 3)
)
ENGINE = MergeTree
ORDER BY (symbol, ts, trade_id);

CREATE TABLE IF NOT EXISTS footprint_levels
(
    symbol String,
    bar_start DateTime64(6, 'UTC'),
    bar_end DateTime64(6, 'UTC'),
    price Float64,
    buy_volume Float64,
    sell_volume Float64,
    total_volume Float64,
    delta Float64
)
ENGINE = MergeTree
ORDER BY (symbol, bar_start, price);

CREATE TABLE IF NOT EXISTS session_metrics
(
    symbol String,
    session_id String,
    session_name String,
    session_start DateTime64(6, 'UTC'),
    session_end DateTime64(6, 'UTC'),
    poc Float64,
    vah Float64,
    val Float64,
    total_volume Float64,
    session_delta Float64,
    vwap Float64,
    vwap_std Float64,
    vwap_upper_1 Float64,
    vwap_lower_1 Float64
)
ENGINE = MergeTree
ORDER BY (symbol, session_start, session_id);

CREATE TABLE IF NOT EXISTS profile_histogram
(
    symbol String,
    profile_id String,
    profile_start DateTime64(6, 'UTC'),
    profile_end DateTime64(6, 'UTC'),
    price Float64,
    volume Float64
)
ENGINE = MergeTree
ORDER BY (symbol, profile_start, price, profile_id);
