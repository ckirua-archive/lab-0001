#!/usr/bin/env python3
"""Read-only coverage, timing, lifecycle, and funding audit for Deribit BTC data."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import requests

DATABASE = "deribit_btc"
OUT_ROOT = Path(__file__).resolve().parent / "out"
DEFAULT_OUT = OUT_ROOT / "deribit_feed_funding_audit.json"
AUDITED_EVENT_TABLES = (
    "feed_events",
    "book_snapshots",
    "trades",
    "asset_contexts",
    "perpetuals",
    "price_indexes",
    "estimated_expiration_prices",
    "instrument_states",
)
TIMING_STREAMS = {
    "book": ("book_snapshots", "instrument_key", None),
    "trade": ("trades", "instrument_key", None),
    "context": ("asset_contexts", "instrument_key", None),
    "perpetual": ("perpetuals", "instrument_key", None),
    "price_index": ("price_indexes", "index_name", None),
    "expiration_price": ("estimated_expiration_prices", "index_name", None),
    "future_state": ("instrument_states", "instrument_name", "kind = 'future' AND currency IN ('BTC', 'USDC')"),
}


def load_env() -> None:
    """Load missing ClickHouse settings from ~/.env without overwriting the process."""
    path = Path.home() / ".env"
    if not path.is_file():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def ch(sql: str) -> list[dict[str, Any]]:
    """Execute one read-only ClickHouse query and return JSON rows."""
    load_env()
    response = requests.post(
        f"http://{os.environ['CLICKHOUSE_HOST']}:8123/",
        params={"query": f"{sql} FORMAT JSON", "readonly": "1"},
        auth=(os.environ.get("CLICKHOUSE_USER", "default"), os.environ.get("CLICKHOUSE_PASSWORD", "")),
        timeout=300,
    )
    response.raise_for_status()
    return response.json()["data"]


def _percentiles(values: pd.Series) -> dict[str, float] | None:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty:
        return None
    return {
        name: float(clean.quantile(quantile))
        for name, quantile in (("p50", 0.50), ("p95", 0.95), ("p99", 0.99), ("max", 1.0))
    }


def timing_statistics(
    frame: pd.DataFrame,
    *,
    entity_cols: Iterable[str] = ("instrument_key",),
    received_col: str = "received_at_ms",
    exchange_col: str = "exchange_ts_ms",
) -> dict[str, Any]:
    """Calculate missingness, receive gaps, and nonnegative exchange-to-receive lag.

    Negative lags are integrity exceptions and are excluded from the lag distribution.
    Update gaps are calculated only within an entity after stable receive-time sorting.
    """
    entities = list(entity_cols)
    rows = int(len(frame))
    received = pd.to_numeric(frame.get(received_col, pd.Series(index=frame.index, dtype=float)), errors="coerce")
    exchange = pd.to_numeric(frame.get(exchange_col, pd.Series(index=frame.index, dtype=float)), errors="coerce")
    received_missing = int(received.isna().sum())
    exchange_missing = int(exchange.isna().sum())

    work = frame.loc[received.notna(), entities].copy() if entities else pd.DataFrame(index=frame.index[received.notna()])
    work[received_col] = received.loc[received.notna()].astype("int64")
    if work.empty:
        gaps = pd.Series(dtype=float)
    elif entities:
        work = work.sort_values([*entities, received_col], kind="stable")
        grouping: str | list[str] = entities[0] if len(entities) == 1 else entities
        gaps = work.groupby(grouping, dropna=False, sort=False)[received_col].diff().dropna()
    else:
        gaps = work.sort_values(received_col, kind="stable")[received_col].diff().dropna()

    latency = received - exchange
    negative_latency = int((latency < 0).fillna(False).sum())
    valid_latency = latency[(latency >= 0) & latency.notna()]
    positive_gaps = gaps[gaps > 0]
    return {
        "rows": rows,
        "received_timestamp_missing": {
            "rows": received_missing,
            "ratio": received_missing / rows if rows else None,
        },
        "exchange_timestamp_missing": {
            "rows": exchange_missing,
            "ratio": exchange_missing / rows if rows else None,
        },
        "negative_exchange_to_receive_lag_rows": negative_latency,
        "exchange_to_receive_lag_ms": _percentiles(valid_latency),
        "update_gap_ms": _percentiles(positive_gaps),
        "same_receive_timestamp_updates": int((gaps == 0).sum()),
        "negative_receive_gap_rows": int((gaps < 0).sum()),
        "positive_gap_observations": int(len(positive_gaps)),
    }


def classify_funding_usability(
    asset_contexts: pd.DataFrame, perpetuals: pd.DataFrame
) -> dict[str, Any]:
    """Conservatively classify whether stored funding fields support cash PnL.

    Observed regularity or numeric magnitude is not semantic metadata.  The current
    stored columns do not state a funding interval, rate unit, accrual convention,
    position/notional basis, settlement currency, or actual cash-flow amount.
    """
    if "funding" in asset_contexts:
        funding = pd.to_numeric(asset_contexts["funding"], errors="coerce")
    else:
        funding = pd.Series(dtype=float)
    if "interest" in perpetuals:
        interest = pd.to_numeric(perpetuals["interest"], errors="coerce")
    else:
        interest = pd.Series(dtype=float)
    if "index_price" in perpetuals:
        index_price = pd.to_numeric(perpetuals["index_price"], errors="coerce")
    else:
        index_price = pd.Series(dtype=float)
    observed = {
        "asset_context_rows": int(len(asset_contexts)),
        "funding_non_null_rows": int(funding.notna().sum()),
        "funding_distinct_values": int(funding.dropna().nunique()),
        "perpetual_rows": int(len(perpetuals)),
        "interest_non_null_rows": int(interest.notna().sum()),
        "index_price_non_null_rows": int(index_price.notna().sum()),
    }
    has_funding = observed["funding_non_null_rows"] > 0
    return {
        "classification": (
            "not_interpretable_as_rate_or_cash_accrual"
            if has_funding
            else "not_observed_and_not_interpretable"
        ),
        "usable_for_funding_cash_pnl": False,
        "usable_as_uninterpreted_numeric_feature": has_funding,
        "observed": observed,
        "missing_semantics": [
            "funding interval or effective period",
            "rate unit and scaling",
            "accrual/compounding convention",
            "position and notional definition",
            "settlement currency and conversion rule",
            "actual funding cash-flow amount or payment event",
        ],
        "reason": (
            "asset_contexts.funding and perpetuals.interest/index_price are numeric observations only; "
            "neither column names nor empirical cadence establish rate units, cadence, or cash-accrual math."
        ),
    }


def fetch_schema_and_inventory() -> tuple[dict[str, list[dict[str, str]]], list[dict[str, Any]]]:
    columns = ch(f"""
        SELECT table, name, type
        FROM system.columns
        WHERE database = '{DATABASE}'
        ORDER BY table, position
    """)
    schema: dict[str, list[dict[str, str]]] = {}
    for row in columns:
        schema.setdefault(str(row["table"]), []).append({"name": str(row["name"]), "type": str(row["type"])})
    inventory = ch(f"""
        SELECT name AS table, engine, total_rows AS rows, total_bytes AS bytes,
               sorting_key, primary_key
        FROM system.tables
        WHERE database = '{DATABASE}'
        ORDER BY name
    """)
    return schema, inventory


def fetch_instruments() -> list[dict[str, Any]]:
    return ch(f"""
        SELECT instrument_key,
               argMax(market_kind, observed_at_ms) AS market_kind,
               argMax(instrument_name, observed_at_ms) AS instrument_name,
               argMax(quote, observed_at_ms) AS quote,
               argMax(size_decimals, observed_at_ms) AS size_decimals,
               argMax(price_decimals, observed_at_ms) AS price_decimals,
               argMax(tradeable, observed_at_ms) AS tradeable,
               argMax(delisted, observed_at_ms) AS delisted,
               count() AS metadata_versions,
               min(observed_at_ms) AS first_observed_at_ms,
               max(observed_at_ms) AS latest_observed_at_ms
        FROM {DATABASE}.instruments
        WHERE instrument_key LIKE 'future:BTC%' OR instrument_key LIKE 'spot:BTC%'
        GROUP BY instrument_key
        ORDER BY instrument_key
    """)


def fetch_table_integrity() -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for table in AUDITED_EVENT_TABLES:
        rows = ch(f"""
            SELECT count() AS rows,
                   uniqExact(event_id) AS unique_event_ids,
                   countIf(event_id = '') AS empty_event_ids,
                   countIf(exchange_ts_ms IS NULL) AS missing_exchange_ts,
                   countIf(exchange_ts_ms IS NOT NULL AND exchange_ts_ms > received_at_ms) AS negative_lag_rows,
                   min(received_at_ms) AS first_received_at_ms,
                   max(received_at_ms) AS last_received_at_ms,
                   quantilesExactIf(0.50, 0.95, 0.99)(
                       received_at_ms - assumeNotNull(exchange_ts_ms),
                       exchange_ts_ms IS NOT NULL AND exchange_ts_ms <= received_at_ms
                   ) AS exchange_to_receive_lag_quantiles_ms
            FROM {DATABASE}.{table}
        """)
        row = rows[0]
        row["table"] = table
        row["rows_beyond_unique_event_ids"] = int(row["rows"]) - int(row["unique_event_ids"])
        quantiles = row.pop("exchange_to_receive_lag_quantiles_ms")
        row["exchange_to_receive_lag_ms"] = (
            {"p50": quantiles[0], "p95": quantiles[1], "p99": quantiles[2]}
            if int(row["rows"]) - int(row["missing_exchange_ts"]) - int(row["negative_lag_rows"]) > 0
            else None
        )
        output.append(row)
    identities = {
        "book_snapshots": "tuple(instrument_key, sequence)",
        "trades": "tuple(instrument_key, trade_id)",
    }
    identity_results: dict[str, int] = {}
    for table, identity in identities.items():
        row = ch(f"SELECT count() - uniqExact({identity}) AS duplicate_identity_rows FROM {DATABASE}.{table}")[0]
        identity_results[table] = int(row["duplicate_identity_rows"])
    for row in output:
        if row["table"] in identity_results:
            row["duplicate_logical_identity_rows"] = identity_results[row["table"]]
    return output


def fetch_entity_timing() -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = {}
    for stream, (table, entity_column, condition) in TIMING_STREAMS.items():
        where = f"WHERE {condition}" if condition else ""
        rows = ch(f"""
            WITH timed AS (
                SELECT {entity_column} AS entity,
                       received_at_ms,
                       exchange_ts_ms,
                       row_number() OVER (
                           PARTITION BY {entity_column}
                           ORDER BY received_at_ms, event_id
                       ) AS entity_row,
                       toInt64(received_at_ms) - lagInFrame(
                           toInt64(received_at_ms), 1, toInt64(received_at_ms)
                       ) OVER (
                           PARTITION BY {entity_column}
                           ORDER BY received_at_ms, event_id
                           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                       ) AS gap_ms,
                       toInt64(received_at_ms) - toInt64(assumeNotNull(exchange_ts_ms)) AS latency_ms
                FROM {DATABASE}.{table}
                {where}
            )
            SELECT entity,
                   count() AS rows,
                   min(received_at_ms) AS first_received_at_ms,
                   max(received_at_ms) AS last_received_at_ms,
                   countIf(exchange_ts_ms IS NULL) AS missing_exchange_ts,
                   countIf(exchange_ts_ms IS NOT NULL AND latency_ms < 0) AS negative_lag_rows,
                   countIf(entity_row > 1 AND gap_ms = 0) AS same_receive_timestamp_updates,
                   quantilesExactIf(0.50, 0.95, 0.99)(gap_ms, entity_row > 1 AND gap_ms > 0) AS gap_quantiles_ms,
                   maxIf(gap_ms, entity_row > 1) AS max_gap_ms,
                   quantilesExactIf(0.50, 0.95, 0.99)(
                       latency_ms, exchange_ts_ms IS NOT NULL AND latency_ms >= 0
                   ) AS latency_quantiles_ms
            FROM timed
            GROUP BY entity
            ORDER BY entity
        """)
        for row in rows:
            gaps = row.pop("gap_quantiles_ms")
            lags = row.pop("latency_quantiles_ms")
            row["update_gap_ms"] = {"p50": gaps[0], "p95": gaps[1], "p99": gaps[2], "max": row.pop("max_gap_ms")}
            valid_lags = int(row["rows"]) - int(row["missing_exchange_ts"]) - int(row["negative_lag_rows"])
            row["exchange_to_receive_lag_ms"] = (
                {"p50": lags[0], "p95": lags[1], "p99": lags[2]} if valid_lags else None
            )
            row["missing_exchange_ts_ratio"] = int(row["missing_exchange_ts"]) / int(row["rows"])
        output[stream] = rows
    return output


def fetch_daily_stream_coverage() -> list[dict[str, Any]]:
    streams = (
        ("book", "book_snapshots"),
        ("trade", "trades"),
        ("context", "asset_contexts"),
        ("perpetual", "perpetuals"),
    )
    unions = []
    for stream, table in streams:
        unions.append(f"""
            SELECT '{stream}' AS stream, instrument_key,
                   toString(toDate(fromUnixTimestamp64Milli(received_at_ms), 'UTC')) AS day,
                   count() AS rows,
                   min(received_at_ms) AS first_ms,
                   max(received_at_ms) AS last_ms,
                   countIf(exchange_ts_ms IS NULL) AS missing_exchange_ts
            FROM {DATABASE}.{table}
            WHERE instrument_key LIKE 'future:BTC%' OR instrument_key LIKE 'spot:BTC%'
            GROUP BY instrument_key, day
        """)
    return ch(" UNION ALL ".join(unions) + " ORDER BY instrument_key, day, stream")


def _span_overlap(left: dict[str, Any] | None, right: dict[str, Any] | None) -> int:
    if not left or not right:
        return 0
    return max(0, min(int(left["last_ms"]), int(right["last_ms"])) - max(int(left["first_ms"]), int(right["first_ms"])))


def build_overlap_coverage(
    daily_rows: list[dict[str, Any]], instruments: list[dict[str, Any]]
) -> dict[str, Any]:
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for row in daily_rows:
        key = (str(row["instrument_key"]), str(row["day"]))
        grouped.setdefault(key, {})[str(row["stream"])] = {
            "rows": int(row["rows"]),
            "first_ms": int(row["first_ms"]),
            "last_ms": int(row["last_ms"]),
            "missing_exchange_ts": int(row["missing_exchange_ts"]),
        }
    instrument_days = []
    for (instrument, day), streams in sorted(grouped.items()):
        instrument_days.append({
            "instrument": instrument,
            "day": day,
            "streams": streams,
            "observed_span_overlap_ms": {
                "book_trade": _span_overlap(streams.get("book"), streams.get("trade")),
                "book_context": _span_overlap(streams.get("book"), streams.get("context")),
                "book_perpetual": _span_overlap(streams.get("book"), streams.get("perpetual")),
            },
        })

    metadata = {str(row["instrument_key"]): row for row in instruments}
    spots_by_quote: dict[str, list[str]] = {}
    for key, row in metadata.items():
        if row["market_kind"] == "spot":
            spots_by_quote.setdefault(str(row["quote"]), []).append(key)
    basis_daily = []
    for (future, day), future_streams in sorted(grouped.items()):
        meta = metadata.get(future)
        if not meta or meta["market_kind"] != "future" or "PERPETUAL" in future:
            continue
        for spot in sorted(spots_by_quote.get(str(meta["quote"]), [])):
            spot_streams = grouped.get((spot, day), {})
            overlap = _span_overlap(future_streams.get("book"), spot_streams.get("book"))
            if overlap > 0:
                basis_daily.append({
                    "day": day,
                    "future": future,
                    "spot": spot,
                    "quote": meta["quote"],
                    "book_span_overlap_ms": overlap,
                    "future_book_rows": future_streams["book"]["rows"],
                    "spot_book_rows": spot_streams["book"]["rows"],
                })

    curve_groups: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = {}
    for (key, day), streams in grouped.items():
        meta = metadata.get(key)
        if meta and meta["market_kind"] == "future" and "PERPETUAL" not in key and "book" in streams:
            curve_groups.setdefault((day, str(meta["quote"])), []).append((key, streams["book"]))
    curve_daily = []
    for (day, quote), members in sorted(curve_groups.items()):
        if len(members) < 2:
            continue
        common = max(0, min(int(v["last_ms"]) for _, v in members) - max(int(v["first_ms"]) for _, v in members))
        curve_daily.append({
            "day": day,
            "quote": quote,
            "dated_futures": sorted(key for key, _ in members),
            "all_contract_book_span_overlap_ms": common,
        })
    return {
        "instrument_day": instrument_days,
        "same_quote_spot_dated_future_book_overlap_by_day": basis_daily,
        "same_quote_dated_futures_curve_book_overlap_by_day": curve_daily,
        "interpretation": (
            "Overlap is intersection of first/last receive-time spans, not proof of synchronous quotes, "
            "executable size, contract-unit compatibility, or continuity inside the span."
        ),
    }


def fetch_lifecycle_and_expiration() -> dict[str, Any]:
    state_summary = ch(f"""
        SELECT kind, currency, state, count() AS rows,
               uniqExact(instrument_name) AS instruments,
               min(received_at_ms) AS first_received_at_ms,
               max(received_at_ms) AS last_received_at_ms,
               countIf(exchange_ts_ms IS NULL) AS missing_exchange_ts
        FROM {DATABASE}.instrument_states
        WHERE kind IN ('future', 'spot') AND currency IN ('BTC', 'USDC')
        GROUP BY kind, currency, state
        ORDER BY kind, currency, state
    """)
    delivered = ch(f"""
        SELECT instrument_name, currency, count() AS delivered_events,
               min(received_at_ms) AS first_delivered_received_at_ms,
               max(received_at_ms) AS last_delivered_received_at_ms,
               countIf(exchange_ts_ms IS NULL) AS missing_exchange_ts
        FROM {DATABASE}.instrument_states
        WHERE kind = 'future' AND currency IN ('BTC', 'USDC') AND state = 'delivered'
        GROUP BY instrument_name, currency
        ORDER BY currency, instrument_name
    """)
    expiration = ch(f"""
        SELECT index_name, is_estimated, count() AS rows,
               min(received_at_ms) AS first_received_at_ms,
               max(received_at_ms) AS last_received_at_ms,
               min(seconds) AS min_seconds,
               max(seconds) AS max_seconds,
               countIf(left_ticks IS NULL) AS missing_left_ticks,
               countIf(total_ticks IS NULL) AS missing_total_ticks,
               countIf(exchange_ts_ms IS NULL) AS missing_exchange_ts,
               uniqExact(event_id) AS unique_event_ids
        FROM {DATABASE}.estimated_expiration_prices
        GROUP BY index_name, is_estimated
        ORDER BY index_name, is_estimated
    """)
    return {
        "state_summary": state_summary,
        "delivered_future_observations": delivered,
        "estimated_expiration_price_observations": expiration,
        "delivery_linkage": {
            "classification": "not_joinable_to_delivery_cashflow_from_stored_schema",
            "reason": (
                "estimated_expiration_prices is keyed by index_name and has no instrument_name, expiry, "
                "settlement currency, contract multiplier, delivery price, or cash-flow field; state events "
                "identify lifecycle transitions but not delivery math."
            ),
        },
    }


def fetch_funding_and_indexes() -> dict[str, Any]:
    funding = ch(f"""
        SELECT instrument_key, count() AS rows,
               countIf(funding IS NOT NULL) AS funding_non_null_rows,
               uniqExactIf(funding, funding IS NOT NULL) AS funding_distinct_values,
               minIf(funding, funding IS NOT NULL) AS funding_min,
               maxIf(funding, funding IS NOT NULL) AS funding_max,
               min(received_at_ms) AS first_received_at_ms,
               max(received_at_ms) AS last_received_at_ms
        FROM {DATABASE}.asset_contexts
        WHERE instrument_key LIKE 'future:BTC%' OR instrument_key LIKE 'spot:BTC%'
        GROUP BY instrument_key
        ORDER BY instrument_key
    """)
    perpetuals = ch(f"""
        SELECT instrument_key, count() AS rows,
               uniqExact(interest) AS interest_distinct_values,
               min(interest) AS interest_min, max(interest) AS interest_max,
               uniqExact(index_price) AS index_price_distinct_values,
               min(index_price) AS index_price_min, max(index_price) AS index_price_max,
               min(received_at_ms) AS first_received_at_ms,
               max(received_at_ms) AS last_received_at_ms
        FROM {DATABASE}.perpetuals
        WHERE instrument_key LIKE 'future:BTC%'
        GROUP BY instrument_key
        ORDER BY instrument_key
    """)
    indexes = ch(f"""
        SELECT index_name, count() AS rows, uniqExact(price) AS distinct_prices,
               min(price) AS price_min, max(price) AS price_max,
               min(received_at_ms) AS first_received_at_ms,
               max(received_at_ms) AS last_received_at_ms,
               countIf(exchange_ts_ms IS NULL) AS missing_exchange_ts
        FROM {DATABASE}.price_indexes
        WHERE index_name LIKE 'btc%'
        GROUP BY index_name
        ORDER BY index_name
    """)
    synthetic_context = pd.DataFrame({
        "funding": [row["funding_min"] for row in funding if int(row["funding_non_null_rows"]) > 0]
    })
    synthetic_perpetual = pd.DataFrame({
        "interest": [row["interest_min"] for row in perpetuals],
        "index_price": [row["index_price_min"] for row in perpetuals],
    })
    classification = classify_funding_usability(synthetic_context, synthetic_perpetual)
    classification["observed"] = {
        "asset_context_rows": sum(int(row["rows"]) for row in funding),
        "funding_non_null_rows": sum(int(row["funding_non_null_rows"]) for row in funding),
        "funding_instruments": sum(int(row["funding_non_null_rows"]) > 0 for row in funding),
        "perpetual_rows": sum(int(row["rows"]) for row in perpetuals),
        "perpetual_instruments": len(perpetuals),
    }
    return {
        "asset_context_funding_by_instrument": funding,
        "perpetual_interest_and_index_price_by_instrument": perpetuals,
        "btc_price_indexes": indexes,
        "funding_usability": classification,
    }


def fetch_feed_distribution() -> list[dict[str, Any]]:
    return ch(f"""
        SELECT source, market_kind, quote, count() AS rows,
               uniqExact(instrument_name) AS instruments,
               min(received_at_ms) AS first_received_at_ms,
               max(received_at_ms) AS last_received_at_ms,
               countIf(exchange_ts_ms IS NULL) AS missing_exchange_ts
        FROM {DATABASE}.feed_events
        WHERE instrument_name LIKE 'BTC%' AND market_kind IN ('future', 'spot')
        GROUP BY source, market_kind, quote
        ORDER BY source, market_kind, quote
    """)


def strategy_assessment(overlaps: dict[str, Any], funding: dict[str, Any]) -> dict[str, Any]:
    basis_days = len(overlaps["same_quote_spot_dated_future_book_overlap_by_day"])
    curve_days = len(overlaps["same_quote_dated_futures_curve_book_overlap_by_day"])
    return {
        "simulatable_now": [
            {
                "family": "same-quote spot/dated-future price-basis signal and top-of-book replay",
                "scope": "USDC price series on instrument-days with observed book-span overlap",
                "overlap_rows": basis_days,
                "caveat": "Raw future displayed size cannot be converted to BTC or cash capacity from stored metadata.",
            },
            {
                "family": "dated-futures curve relative-value signal and quote replay",
                "scope": "Price-only comparisons within one stored quote currency",
                "overlap_rows": curve_days,
                "caveat": "This supports signal/quote replay, not contract-normalized PnL or executable sizing.",
            },
            {
                "family": "Deribit market-making state/quote/trade replay",
                "scope": "Observed books, trades, receive/exchange timestamps, and lifecycle gates",
                "caveat": "Fill realism is limited because queue position, own orders, and order acknowledgements are absent.",
            },
        ],
        "blocked": [
            {
                "family": "perpetual funding carry and funding cash-accrual PnL",
                "reason": funding["funding_usability"]["reason"],
            },
            {
                "family": "delivery/expiration cash-settlement PnL",
                "reason": "No stored instrument-to-expiration-index linkage, contract multiplier, settlement convention, or delivery cash flow.",
            },
            {
                "family": "contract-normalized hedge sizing and capacity",
                "reason": "Current instrument metadata stores decimal precision, not amount unit, contract multiplier, inverse/linear convention, or settlement conversion.",
            },
            {
                "family": "queue-position or order-level market-making fill simulation",
                "reason": "Snapshots and trades do not identify queue position, incremental order-book deltas, own-order state, or fills.",
            },
        ],
    }


def build_report() -> dict[str, Any]:
    schema, inventory = fetch_schema_and_inventory()
    instruments = fetch_instruments()
    integrity = fetch_table_integrity()
    timing = fetch_entity_timing()
    daily = fetch_daily_stream_coverage()
    overlaps = build_overlap_coverage(daily, instruments)
    lifecycle = fetch_lifecycle_and_expiration()
    funding = fetch_funding_and_indexes()
    feed_distribution = fetch_feed_distribution()
    strategies = strategy_assessment(overlaps, funding)
    inventory_rows = {str(row["table"]): int(row["rows"] or 0) for row in inventory}
    return {
        "method": {
            "database": DATABASE,
            "access": "read-only ClickHouse HTTP queries",
            "time_basis": "milliseconds since epoch; daily groups use UTC receive time",
            "cadence": "positive within-entity receive-time gaps; p50/p95/p99/max",
            "staleness": "received_at_ms - exchange_ts_ms for non-null, nonnegative observations",
            "event_integrity": "exact event_id cardinality/reuse is descriptive because one source event may normalize to multiple rows; books additionally check (instrument_key, sequence), trades check (instrument_key, trade_id)",
            "overlap": "intersection of daily receive-time first/last spans; descriptive, not continuity or synchronization",
            "metadata_scope": "instruments uses latest observed values and reports version/horizon; it is current metadata, not reconstructed historical specification",
            "semantic_policy": "numeric regularity never establishes funding cadence, rate units, contract units, or delivery math",
        },
        "coverage": {
            "table_inventory": inventory,
            "schemas": {table: schema.get(table, []) for table in sorted(set(AUDITED_EVENT_TABLES) | {"instruments"})},
            "instruments_latest_observed": instruments,
            "feed_distribution_btc_future_spot": feed_distribution,
            "daily_overlaps": overlaps,
        },
        "timing_and_integrity": {
            "table_event_integrity": integrity,
            "entity_cadence_and_staleness": timing,
            "event_id_interpretation": (
                "rows_beyond_unique_event_ids measures event-id reuse, not duplicate normalized rows. "
                "Batched source events can legitimately produce multiple trades or index records; "
                "duplicate_logical_identity_rows is the stricter book/trade integrity diagnostic."
            ),
        },
        "lifecycle_and_expiration": lifecycle,
        "funding_perpetuals_and_indexes": funding,
        "summary": {
            "audited_table_rows": {table: inventory_rows.get(table, 0) for table in AUDITED_EVENT_TABLES},
            "btc_future_spot_instruments": len(instruments),
            "instrument_days": len(overlaps["instrument_day"]),
            "same_quote_spot_dated_future_overlap_instrument_days": len(overlaps["same_quote_spot_dated_future_book_overlap_by_day"]),
            "same_quote_curve_overlap_quote_days": len(overlaps["same_quote_dated_futures_curve_book_overlap_by_day"]),
            "funding_cash_pnl_usable": funding["funding_usability"]["usable_for_funding_cash_pnl"],
            "simulatable_strategy_families": [row["family"] for row in strategies["simulatable_now"]],
            "blocked_strategy_families": [row["family"] for row in strategies["blocked"]],
        },
        "strategy_assessment": strategies,
        "limitations": [
            "Queries are individually consistent but not a transactionally frozen snapshot while ingestion continues.",
            "First/last span overlap does not measure holes inside the span or guarantee simultaneous executable quotes.",
            "Latest observed instrument metadata is not evidence of a historical contract specification.",
            "No linear/inverse amount-unit interpretation is inferred from instrument names.",
            "Funding cadence, units, accrual, and cash-flow math are absent from the stored schema and are not guessed.",
            "Estimated expiration prices cannot be assigned to a delivered instrument or converted to delivery PnL from stored keys alone.",
            "Books are snapshots; queue position, order acknowledgements, and own fills are unavailable.",
            "Binance is not queried by this audit and is never treated as an execution or hedge venue.",
        ],
    }


def _validated_out(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if resolved != OUT_ROOT and OUT_ROOT not in resolved.parents:
        raise ValueError(f"Output must be under {OUT_ROOT}")
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    output = _validated_out(args.out)
    report = build_report()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
