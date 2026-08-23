#!/usr/bin/env python3
"""Read-only lifecycle and one-level executable-capacity audit for Deribit BTC.

The study deliberately treats the last book update in each fixed decision bucket
as the only contemporaneously observable quote.  It sends no orders and does
not use Binance prices or execution assumptions.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

BUCKET_MS = 10_000
NOTIONAL_SIZES_USDC = (1_000.0, 10_000.0, 25_000.0, 50_000.0, 100_000.0)
SPOT_KEY = "spot:BTC_USDC"
_RESEARCH_MODULE: Any | None = None



@dataclass(frozen=True)
class TopLevel:
    price: float
    displayed_size: float


def load_research_module() -> Any:
    """Dynamically load the shared read-only query and expiry helpers once."""
    global _RESEARCH_MODULE
    if _RESEARCH_MODULE is not None:
        return _RESEARCH_MODULE
    path = Path(__file__).with_name("deribit_btc_basis_research.py")
    spec = importlib.util.spec_from_file_location("deribit_btc_basis_research", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load shared research module at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _RESEARCH_MODULE = module
    return module


def parse_top_level(raw_levels: str | list[dict[str, Any]] | None) -> TopLevel | None:
    """Parse exactly the displayed best level; malformed/empty levels are unusable."""
    try:
        levels = json.loads(raw_levels) if isinstance(raw_levels, str) else raw_levels
        level = levels[0] if isinstance(levels, list) and levels else None
        if not isinstance(level, dict):
            return None
        price = float(level["price"])
        size = float(level["size"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    if not (math.isfinite(price) and math.isfinite(size) and price > 0 and size > 0):
        return None
    return TopLevel(price=price, displayed_size=size)


def instrument_name(instrument_key: str) -> str:
    """Translate the database key into the name used by instrument_states."""
    return instrument_key.split(":", 1)[-1]


def state_at_or_before(
    states: dict[str, dict[str, Any]], name: str, reference_ms: int | None,
) -> str | None:
    """Return the latest lifecycle state known at a selected book observation."""
    state = states.get(name)
    if reference_ms is None or state is None or int(state["received_at_ms"]) > reference_ms:
        return None
    return str(state["state"])


def lifecycle_classification(
    instrument: dict[str, Any], *, reference_ms: int | None, states: dict[str, dict[str, Any]],
    paired_pre_expiry_buckets: int, spot_coverage_buckets: int,
) -> str:
    """Classify an instrument at the selected full-book observation horizon."""
    key = str(instrument["instrument_key"])
    kind = str(instrument.get("market_kind", ""))
    name = str(instrument.get("instrument_name") or instrument_name(key))
    state = state_at_or_before(states, name, reference_ms)
    expiry = load_research_module().expiry_ms(key)

    if bool(instrument.get("delisted", False)) or state in {"delivered", "expired", "settled"}:
        return "expired/delivered"
    if kind == "future" and expiry is not None and reference_ms is not None and expiry <= reference_ms:
        return "expired/delivered"
    if kind == "future" and "PERPETUAL" in key:
        return "perpetual funding-required"
    if key == SPOT_KEY:
        return "deployable USDC dated pair" if spot_coverage_buckets else "insufficient coverage"
    if key.startswith("future:BTC_USDC-") and expiry is not None:
        return "contract-unit-unverified" if paired_pre_expiry_buckets else "insufficient coverage"
    if kind in {"spot", "future"}:
        return "cross-quote/spec-required"
    return "insufficient coverage"


def one_level_paired_rows(
    spot_depth: pd.DataFrame, future_depth: pd.DataFrame, *, expiry_ms: int,
) -> pd.DataFrame:
    """Pair valid top levels without converting an unverified future amount unit.

    The spot book's displayed size is BTC.  The future book's displayed amount
    unit and multiplier are not persisted, so it is retained only as raw
    displayed data and is never compared with spot BTC or converted to USDC.
    """
    columns = (
        "ts_ms", "spot_received_ms", "future_received_ms", "spot_ask",
        "spot_ask_size_btc", "future_bid", "future_bid_size_raw",
        "entry_basis_bps",
    )

    def prepared(frame: pd.DataFrame, side: str, prefix: str) -> pd.DataFrame:
        rows: list[dict[str, float | int]] = []
        for row in frame.to_dict("records"):
            level = parse_top_level(row.get(f"{side}s_json"))
            if level is not None:
                size_key = (
                    f"{prefix}_{side}_size_btc" if prefix == "spot"
                    else f"{prefix}_{side}_size_raw"
                )
                rows.append({
                    "ts_ms": int(row["ts_ms"]),
                    f"{prefix}_received_ms": int(row["received_at_ms"]),
                    f"{prefix}_{side}": level.price,
                    size_key: level.displayed_size,
                })
        return pd.DataFrame(rows)

    spot = prepared(spot_depth, "ask", "spot")
    future = prepared(future_depth, "bid", "future")
    if spot.empty or future.empty:
        return pd.DataFrame(columns=columns)
    joined = spot.merge(future, on="ts_ms", how="inner", validate="one_to_one")
    joined = joined[joined["ts_ms"] < expiry_ms].copy()
    if joined.empty:
        return pd.DataFrame(columns=columns)
    joined["entry_basis_bps"] = (joined["future_bid"] / joined["spot_ask"] - 1.0) * 10_000.0
    return joined.loc[:, columns].sort_values("ts_ms", kind="stable").reset_index(drop=True)


def notional_diagnostics(
    paired_levels: pd.DataFrame, notionals: tuple[float, ...] = NOTIONAL_SIZES_USDC,
) -> list[dict[str, Any]]:
    """Report that USDC-sized future fills are unavailable without unit metadata."""
    observations = len(paired_levels)
    reason = (
        "Future displayed amount units and contract multiplier are not persisted; "
        "raw future size cannot be compared with BTC spot quantity or converted to USDC."
    )
    return [{
        "requested_notional_usdc": notional,
        "same_bucket_pre_expiry_observations": observations,
        "fully_executable_observations": None,
        "full_fill_rate": None,
        "spot_buy_one_level_vwap": None,
        "future_sell_one_level_vwap": None,
        "locked_entry_basis_bps_on_full_fills": None,
        "availability": "unavailable",
        "reason": reason,
    } for notional in notionals]


def paired_depth_summary(paired_levels: pd.DataFrame) -> dict[str, Any]:
    """Summarize paired observations without claiming future hedge capacity."""
    unavailable_reason = (
        "Future displayed amount units and contract multiplier are not persisted; "
        "no BTC or USDC executable hedge capacity is reported."
    )
    if paired_levels.empty:
        return {
            "same_bucket_pre_expiry_valid_top_levels": 0,
            "spot_one_level_size_btc": None,
            "future_one_level_displayed_size_raw": None,
            "future_contract_unit_status": {"availability": "unavailable", "reason": unavailable_reason},
            "max_same_bucket_receive_skew_ms": None,
            "max_spot_age_to_bucket_close_ms": None,
            "max_future_age_to_bucket_close_ms": None,
            "notional_diagnostics": notional_diagnostics(paired_levels),
        }
    skew = (paired_levels["spot_received_ms"] - paired_levels["future_received_ms"]).abs()
    bucket_close = paired_levels["ts_ms"] + BUCKET_MS

    def quantiles(values: pd.Series) -> dict[str, float]:
        return {name: float(values.quantile(q)) for name, q in (("p01", .01), ("p50", .50), ("p99", .99), ("max", 1.0))}

    return {
        "same_bucket_pre_expiry_valid_top_levels": int(len(paired_levels)),
        "spot_one_level_size_btc": quantiles(paired_levels["spot_ask_size_btc"]),
        "future_one_level_displayed_size_raw": quantiles(paired_levels["future_bid_size_raw"]),
        "future_contract_unit_status": {"availability": "unavailable", "reason": unavailable_reason},
        "max_same_bucket_receive_skew_ms": int(skew.max()),
        "max_spot_age_to_bucket_close_ms": int((bucket_close - paired_levels["spot_received_ms"]).max()),
        "max_future_age_to_bucket_close_ms": int((bucket_close - paired_levels["future_received_ms"]).max()),
        "notional_diagnostics": notional_diagnostics(paired_levels),
    }


def fetch_instruments(research: Any) -> pd.DataFrame:
    """Fetch latest metadata for every observed BTC spot/future instrument."""
    sql = f"""
    SELECT instrument_key,
           argMax(market_kind, observed_at_ms) AS market_kind,
           argMax(instrument_name, observed_at_ms) AS instrument_name,
           argMax(quote, observed_at_ms) AS quote,
           argMax(size_decimals, observed_at_ms) AS size_decimals,
           argMax(price_decimals, observed_at_ms) AS price_decimals,
           argMax(tradeable, observed_at_ms) AS tradeable,
           argMax(delisted, observed_at_ms) AS delisted,
           max(observed_at_ms) AS latest_observed_at_ms
    FROM {research.DATABASE}.instruments
    WHERE instrument_key LIKE 'spot:BTC%' OR instrument_key LIKE 'future:BTC%'
    GROUP BY instrument_key
    ORDER BY instrument_key
    """
    return pd.DataFrame(research.ch(sql))


def fetch_states(research: Any, *, reference_ms: int) -> dict[str, dict[str, Any]]:
    """Fetch each BTC instrument's final lifecycle transition at the data horizon."""
    sql = f"""
    SELECT instrument_name, argMax(state, received_at_ms) AS state, max(received_at_ms) AS latest_received_at_ms
    FROM {research.DATABASE}.instrument_states
    WHERE currency = 'BTC' AND received_at_ms <= {int(reference_ms)}
    GROUP BY instrument_name
    """
    rows = research.ch(sql)
    return {
        str(row["instrument_name"]): {"state": row["state"], "received_at_ms": row["latest_received_at_ms"]}
        for row in rows
    }


def fetch_depth_buckets(research: Any, keys: list[str]) -> pd.DataFrame:
    """Fetch final full books per instrument per fixed bucket for top-level parsing."""
    if not keys:
        return pd.DataFrame(columns=("ts_ms", "instrument_key", "received_at_ms", "bids_json", "asks_json"))
    escaped = ", ".join("'" + key.replace("'", "''") + "'" for key in sorted(set(keys)))
    sql = f"""
    WITH {BUCKET_MS} AS bucket_ms
    SELECT intDiv(received_at_ms, bucket_ms) * bucket_ms AS ts_ms,
           instrument_key,
           argMax(received_at_ms, received_at_ms) AS selected_received_at_ms,
           argMax(bids_json, received_at_ms) AS bids_json,
           argMax(asks_json, received_at_ms) AS asks_json
    FROM {research.DATABASE}.book_snapshots
    WHERE instrument_key IN ({escaped})
    GROUP BY ts_ms, instrument_key
    ORDER BY ts_ms, instrument_key
    """
    return pd.DataFrame(research.ch(sql)).rename(columns={"selected_received_at_ms": "received_at_ms"})


def build_report(research: Any) -> dict[str, Any]:
    """Build the complete audit from metadata, lifecycle events, and executable books."""
    instruments = fetch_instruments(research)
    quotes = research.fetch_quotes(bucket_ms=BUCKET_MS)
    quote_coverage = {
        str(key): {"buckets": int(len(group)), "first_ms": int(group.ts_ms.min()), "last_ms": int(group.ts_ms.max())}
        for key, group in quotes.groupby("instrument_key", sort=True)
    }
    observed = set(instruments.get("instrument_key", pd.Series(dtype=str)).astype(str)) | set(quote_coverage)
    by_key = {str(row["instrument_key"]): row for row in instruments.to_dict("records")}
    normalized: list[dict[str, Any]] = []
    for key in sorted(observed):
        row = dict(by_key.get(key, {"instrument_key": key, "market_kind": key.split(":", 1)[0], "instrument_name": instrument_name(key)}))
        row.setdefault("instrument_name", instrument_name(key))
        row["coverage"] = quote_coverage.get(key, {"buckets": 0, "first_ms": None, "last_ms": None})
        normalized.append(row)

    candidate_keys = [str(row["instrument_key"]) for row in normalized
                      if str(row["instrument_key"]).startswith("future:BTC_USDC-")
                      and research.expiry_ms(str(row["instrument_key"])) is not None]
    depth = fetch_depth_buckets(research, [SPOT_KEY, *candidate_keys])
    reference_ms = int(depth["received_at_ms"].max()) if not depth.empty else None
    states = fetch_states(research, reference_ms=reference_ms) if reference_ms is not None else {}
    spot_depth = depth[depth.instrument_key.eq(SPOT_KEY)] if not depth.empty else depth
    paired_levels_by_future: dict[str, pd.DataFrame] = {}
    for future in candidate_keys:
        expiry = research.expiry_ms(future)
        assert expiry is not None
        paired_levels_by_future[future] = one_level_paired_rows(
            spot_depth, depth[depth.instrument_key.eq(future)], expiry_ms=expiry,
        )

    instruments_report: list[dict[str, Any]] = []
    for row in normalized:
        key = str(row["instrument_key"])
        expiry = research.expiry_ms(key)
        pair_count = int(len(paired_levels_by_future[key])) if key in paired_levels_by_future else 0
        classification = lifecycle_classification(
            row, reference_ms=reference_ms, states=states, paired_pre_expiry_buckets=pair_count,
            spot_coverage_buckets=int(quote_coverage.get(SPOT_KEY, {}).get("buckets", 0)),
        )
        instruments_report.append({
            "instrument_key": key,
            "market_kind": str(row.get("market_kind", "unknown")),
            "instrument_name": str(row.get("instrument_name", instrument_name(key))),
            "quote": str(row.get("quote", "unknown")),
            "tradeable": bool(row.get("tradeable", False)),
            "delisted": bool(row.get("delisted", False)),
            "expiry_ms": expiry,
            "lifecycle_state_at_selected_book_observation": state_at_or_before(
                states, str(row.get("instrument_name", instrument_name(key))), reference_ms,
            ),
            "classification": classification,
            "quote_coverage": row["coverage"],
            "same_bucket_pre_expiry_valid_top_levels": pair_count if key in paired_levels_by_future else None,
        })

    candidate_raw_depth = []
    for future in sorted(paired_levels_by_future):
        entry = next(item for item in instruments_report if item["instrument_key"] == future)
        candidate_raw_depth.append({
            "future": future,
            "classification": entry["classification"],
            "expiry_ms": entry["expiry_ms"],
            **paired_depth_summary(paired_levels_by_future[future]),
        })
    counts = pd.Series([row["classification"] for row in instruments_report]).value_counts().to_dict()
    return {
        "method": {
            "venue": "Deribit only; no orders, hedges, or executable assumptions on Binance or another venue.",
            "decision_bucket_ms": BUCKET_MS,
            "book_selection": "Last received full book per instrument in each bucket; lifecycle is resolved at the latest selected full-book received time. Entry pairs use an inner join on the identical bucket and only ts_ms < scheduled future expiry.",
            "capacity": "Spot displayed size is BTC. Future displayed size is retained as raw venue units because no persisted multiplier/unit metadata verifies a BTC or USDC conversion; no future hedge capacity or executable USDC notional is claimed.",
            "notional_sizes_usdc": list(NOTIONAL_SIZES_USDC),
        },
        "coverage": {
            "selected_book_observation_horizon_ms": reference_ms,
            "bucketed_quote_instruments": len(quote_coverage),
            "instrument_metadata_instruments": int(len(instruments)),
            "observed_btc_spot_future_instruments": len(instruments_report),
            "per_instrument": instruments_report,
        },
        "result": {"dated_usdc_pair_raw_displayed_depth": candidate_raw_depth},
        "summary": {
            "classification_counts": {str(key): int(value) for key, value in counts.items()},
            "deployable_dated_usdc_pairs": 0,
            "raw_displayed_depth_reports": len(candidate_raw_depth),
        },
        "limitations": [
            "This is a historical data-quality audit, not a live availability check. Lifecycle is evaluated at the latest selected full-book received time, not the bucket-start label or wall-clock time.",
            "Same-bucket pairing limits the receive-time mismatch to reported diagnostics but does not eliminate exchange timestamp, transport, or decision-latency risk.",
            "Only the displayed first level is parsed. A rejected requested size is not a statement that deeper liquidity is absent; no depth-VWAP beyond level one is claimed.",
            "Future contract multiplier and displayed amount units are not persisted in the available instrument metadata. Future raw displayed size is therefore non-comparable to BTC and is never presented as BTC, USDC, or deployable hedge capacity.",
            "A delivered/expired classification at the selected observation takes precedence over metadata tradeable flags. Lifecycle events after that observation are intentionally not used to relabel historical decisions.",
            "Perpetuals are excluded from deployability because their carry requires realized and forecast funding; cross-quote instruments require explicit cash, conversion, collateral, and contract-spec models.",
            "Snapshots show displayed liquidity only and do not prove fill probability, queue priority, cancellations, hidden liquidity, fees, liquidation capacity, or settlement execution.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("basis/out/deribit_lifecycle_capacity_study.json"))
    args = parser.parse_args()
    report = build_report(load_research_module())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
