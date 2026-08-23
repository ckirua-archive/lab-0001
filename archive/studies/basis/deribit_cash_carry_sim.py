#!/usr/bin/env python3
"""Point-in-time Deribit BTC/USDC cash-and-carry depth study.

Trade-like results are deliberately labelled sensitivity results because the current
metadata snapshot does not verify the BTC_USDC spot book amount unit historically.
Current dated-future economics are used only at or after their capture timestamp.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any, Iterable

import requests

DATABASE = "deribit_btc"
BOOK_BUCKET_MS = 60_000
MAX_STALENESS_MS = 120_000
MAX_PAIR_SOURCE_SKEW_MS = 2_000
MIN_ENTRY_TO_EXPIRY_MS = 6 * 60 * 60 * 1000
NEAR_EXPIRY_WINDOW_MS = 60 * 60 * 1000
SIZES_BTC = (0.001, 0.01, 0.05, 0.10, 0.25, 0.50)
ENTRY_THRESHOLDS_BPS = (0.0, 10.0, 25.0)
SLIPPAGE_GRID_BPS = (0.0, 1.0, 2.0)
ENTRY_ANNUALIZED_THRESHOLD = 0.10
COMPRESSION_BPS = 5.0
MIN_HOLD_MS = 5 * 60 * 1000
HOLDOUT_FRACTION = 0.30
SPEC_PATH = Path("basis/out/deribit_instrument_specs.json")
OUT_PATH = Path("basis/out/deribit_cash_carry_sim.json")
DATED_USDC_RE = re.compile(r"^BTC_USDC-(\d{1,2}[A-Z]{3}\d{2})$")


def _finite_positive(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def parse_levels(raw: str | list[dict[str, Any]]) -> list[tuple[float, float]]:
    """Parse a stored full-depth side; malformed levels fail closed."""
    try:
        values = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(values, list):
        return []
    levels: list[tuple[float, float]] = []
    for item in values:
        if not isinstance(item, dict):
            return []
        price = _finite_positive(item.get("price"))
        size = _finite_positive(item.get("size"))
        if price is None or size is None:
            return []
        levels.append((price, size))
    return levels


def depth_vwap(raw: str | list[dict[str, Any]], size: float, side: str) -> dict[str, Any]:
    """Walk a full book side for a market buy or sell without partial-fill claims."""
    if side not in {"buy", "sell"}:
        raise ValueError("side must be buy or sell")
    requested = _finite_positive(size)
    levels = parse_levels(raw)
    if requested is None:
        raise ValueError("size must be finite and positive")
    levels.sort(key=lambda level: level[0], reverse=side == "sell")
    remaining = requested
    filled = 0.0
    notional = 0.0
    used = 0
    worst: float | None = None
    for price, available in levels:
        take = min(remaining, available)
        if take <= 0:
            continue
        filled += take
        notional += take * price
        remaining -= take
        used += 1
        worst = price
        if remaining <= max(1e-12, requested * 1e-12):
            remaining = 0.0
            break
    full = remaining == 0.0
    return {
        "requested_size": requested,
        "filled_size": filled,
        "full_fill": full,
        "vwap": notional / filled if full and filled else None,
        "partial_vwap": notional / filled if filled else None,
        "worst_price": worst,
        "levels_used": used,
        "displayed_size": sum(level[1] for level in levels),
    }


def fee_cost(notional: float, commission_rate: float) -> float:
    """Commission in quote currency; a negative maker rate is a rebate."""
    if not math.isfinite(notional) or not math.isfinite(commission_rate):
        raise ValueError("fee inputs must be finite")
    return abs(notional) * commission_rate


def cost_breakdown(
    *,
    size: float,
    spot_entry: float,
    future_entry: float,
    spot_rate_entry: float,
    future_rate_entry: float,
    slippage_bps: float,
    spot_exit: float | None = None,
    future_exit: float | None = None,
    spot_rate_exit: float | None = None,
    future_rate_exit: float | None = None,
) -> dict[str, float]:
    """Return explicit quote-currency fees and extra slippage for known fills."""
    prices = (spot_entry, future_entry)
    if any(_finite_positive(value) is None for value in prices) or _finite_positive(size) is None:
        raise ValueError("size and prices must be finite and positive")
    if not math.isfinite(slippage_bps) or slippage_bps < 0:
        raise ValueError("slippage_bps must be finite and non-negative")
    notionals = {
        "spot_entry_fee": size * spot_entry,
        "future_entry_fee": size * future_entry,
    }
    rates = {
        "spot_entry_fee": spot_rate_entry,
        "future_entry_fee": future_rate_entry,
    }
    if (spot_exit is None) != (future_exit is None):
        raise ValueError("both exit prices are required together")
    if spot_exit is not None and future_exit is not None:
        if _finite_positive(spot_exit) is None or _finite_positive(future_exit) is None:
            raise ValueError("exit prices must be finite and positive")
        if spot_rate_exit is None or future_rate_exit is None:
            raise ValueError("exit rates are required with exit prices")
        notionals.update({"spot_exit_fee": size * spot_exit, "future_exit_fee": size * future_exit})
        rates.update({"spot_exit_fee": spot_rate_exit, "future_exit_fee": future_rate_exit})
    output = {name: fee_cost(notional, rates[name]) for name, notional in notionals.items()}
    output["commission_total"] = sum(output.values())
    output["extra_slippage"] = sum(notionals.values()) * slippage_bps / 10_000
    output["total"] = output["commission_total"] + output["extra_slippage"]
    return output


def reverse_carry_status(borrow_data_available: bool) -> dict[str, Any]:
    if not borrow_data_available:
        return {
            "availability": "unavailable",
            "direction": "short_spot_long_future",
            "opportunities": None,
            "reason": "No point-in-time BTC borrow availability, rate, limits, and recall data are stored.",
        }
    return {"availability": "not_implemented", "direction": "short_spot_long_future", "opportunities": None}


def lifecycle_gate(
    spec: dict[str, Any],
    decision_ms: int,
    metadata_capture_ms: int,
    *,
    observed_state: str | None = None,
    min_entry_to_expiry_ms: int = MIN_ENTRY_TO_EXPIRY_MS,
) -> tuple[bool, list[str]]:
    """Fail closed on provenance, contract economics, creation, and expiry."""
    reasons: list[str] = []
    if decision_ms < metadata_capture_ms:
        reasons.append("before_current_metadata_capture")
    if spec.get("instrument_type") != "dated_future":
        reasons.append("not_dated_future")
    if spec.get("contract_orientation") != "linear":
        reasons.append("not_verified_linear")
    if spec.get("amount_unit") != "BTC" or spec.get("quantity_unit") != "BTC":
        reasons.append("future_amount_unit_not_verified_btc")
    if spec.get("contract_size_unit") != "BTC" or _finite_positive(spec.get("contract_size")) is None:
        reasons.append("future_contract_size_not_verified")
    if spec.get("quote_currency") != "USDC" or spec.get("settlement_currency") != "USDC":
        reasons.append("not_usdc_linear_settlement")
    if not spec.get("is_active") or spec.get("state") != "open":
        reasons.append("metadata_not_open")
    provenance = spec.get("provenance") or {}
    if provenance.get("scope") != "current_metadata_snapshot" or provenance.get("source") != "official_deribit_public/get_instruments":
        reasons.append("metadata_provenance_not_verified")
    creation = int(spec.get("creation_timestamp_ms") or 0)
    expiry = int(spec.get("expiration_timestamp_ms") or 0)
    if decision_ms < creation:
        reasons.append("before_creation")
    if expiry <= 0 or decision_ms >= expiry:
        reasons.append("at_or_after_expiry")
    elif expiry - decision_ms < min_entry_to_expiry_ms:
        reasons.append("inside_expiry_entry_blackout")
    normalized_state = str(observed_state).strip().lower() if observed_state is not None else None
    if normalized_state in {"delivered", "closed", "inactive"}:
        reasons.append(f"observed_state_{normalized_state}")
    return not reasons, reasons


def point_in_time_pairs(
    spot_rows: Iterable[dict[str, Any]],
    future_rows: Iterable[dict[str, Any]],
    *,
    max_staleness_ms: int = MAX_STALENESS_MS,
    max_source_skew_ms: int = MAX_PAIR_SOURCE_SKEW_MS,
) -> list[dict[str, Any]]:
    """Backward-only as-of alignment with an explicit cross-leg receive skew."""
    if max_staleness_ms < 0 or max_source_skew_ms < 0:
        raise ValueError("alignment thresholds must be non-negative")
    spots = sorted(
        (row for row in spot_rows if int(row["source_ms"]) <= int(row["decision_ms"])),
        key=lambda row: (int(row["source_ms"]), int(row["decision_ms"])),
    )
    spot_times = [int(row["source_ms"]) for row in spots]
    output: list[dict[str, Any]] = []
    for future in sorted(future_rows, key=lambda row: (int(row["decision_ms"]), int(row["source_ms"]))):
        decision = int(future["decision_ms"])
        future_source = int(future["source_ms"])
        if future_source > decision or decision - future_source > max_staleness_ms:
            continue
        index = bisect.bisect_right(spot_times, decision) - 1
        if index < 0:
            continue
        spot = spots[index]
        spot_source = int(spot["source_ms"])
        source_skew = abs(spot_source - future_source)
        if decision - spot_source > max_staleness_ms or source_skew > max_source_skew_ms:
            continue
        output.append({
            "decision_ms": decision,
            "spot_source_ms": spot_source,
            "future_source_ms": future_source,
            "source_skew_ms": source_skew,
            "spot_bids_json": spot["bids_json"],
            "spot_asks_json": spot["asks_json"],
            "future_bids_json": future["bids_json"],
            "future_asks_json": future["asks_json"],
        })
    return output


def _load_env() -> None:
    env_path = Path.home() / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text().splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def ch(sql: str) -> list[dict[str, Any]]:
    _load_env()
    response = requests.post(
        f"http://{os.environ['CLICKHOUSE_HOST']}:8123/",
        params={"query": f"{sql} FORMAT JSON"},
        auth=(os.environ.get("CLICKHOUSE_USER", "default"), os.environ.get("CLICKHOUSE_PASSWORD", "")),
        timeout=180,
    )
    response.raise_for_status()
    return response.json()["data"]


def fetch_observation_cutoff(bucket_ms: int = BOOK_BUCKET_MS) -> int:
    rows = ch(f"""
        SELECT intDiv(max(received_at_ms), {int(bucket_ms)}) * {int(bucket_ms)} AS cutoff_ms
        FROM {DATABASE}.book_snapshots
        WHERE instrument_key = 'spot:BTC_USDC'
           OR instrument_key LIKE 'future:BTC_USDC-%'
    """)
    if not rows or int(rows[0]["cutoff_ms"]) <= 0:
        raise RuntimeError("No BTC_USDC book observation cutoff available")
    return int(rows[0]["cutoff_ms"])


def fetch_books(bucket_ms: int = BOOK_BUCKET_MS, *, as_of_ms: int | None = None) -> list[dict[str, Any]]:
    """Select the last received full book in each completed bucket."""
    cutoff = f"AND received_at_ms < {int(as_of_ms)}" if as_of_ms is not None else ""
    sql = f"""
    WITH {int(bucket_ms)} AS bucket_ms
    SELECT
        (intDiv(received_at_ms, bucket_ms) + 1) * bucket_ms AS decision_ms,
        instrument_key,
        argMax(received_at_ms, tuple(received_at_ms, event_id)) AS source_ms,
        argMax(bids_json, tuple(received_at_ms, event_id)) AS bids_json,
        argMax(asks_json, tuple(received_at_ms, event_id)) AS asks_json
    FROM {DATABASE}.book_snapshots
    WHERE (instrument_key = 'spot:BTC_USDC'
       OR instrument_key LIKE 'future:BTC_USDC-%')
       {cutoff}
    GROUP BY decision_ms, instrument_key
    ORDER BY decision_ms, instrument_key
    """
    return ch(sql)


def fetch_lifecycle(*, as_of_ms: int | None = None) -> list[dict[str, Any]]:
    cutoff = f"AND received_at_ms < {int(as_of_ms)}" if as_of_ms is not None else ""
    return ch(f"""
        SELECT instrument_name, state, received_at_ms
        FROM {DATABASE}.instrument_states
        WHERE match(instrument_name, '^BTC_USDC-[0-9]{{1,2}}[A-Z]{{3}}[0-9]{{2}}$')
        {cutoff}
        ORDER BY received_at_ms, instrument_name
    """)


def fetch_expiration_observations(*, as_of_ms: int | None = None) -> list[dict[str, Any]]:
    cutoff = f"AND received_at_ms < {int(as_of_ms)}" if as_of_ms is not None else ""
    return ch(f"""
        SELECT received_at_ms, exchange_ts_ms, index_name, toFloat64(price) AS price,
               seconds, is_estimated, toFloat64(left_ticks) AS left_ticks,
               toFloat64(total_ticks) AS total_ticks
        FROM {DATABASE}.estimated_expiration_prices
        WHERE index_name = 'btc_usdc'
        {cutoff}
        ORDER BY received_at_ms
    """)


def _iso_to_ms(value: str) -> int:
    return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1000)


def _quantiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    ordered = sorted(values)
    def pick(q: float) -> float:
        return ordered[round((len(ordered) - 1) * q)]
    return {"min": ordered[0], "p25": pick(.25), "p50": median(ordered), "p75": pick(.75), "max": ordered[-1]}


def _fee_rates(spot_spec: dict[str, Any], future_spec: dict[str, Any], mode: str) -> tuple[float, float, float, float]:
    spot_fees = spot_spec.get("fees") or {}
    future_fees = future_spec.get("fees") or {}
    if mode == "all_taker":
        return tuple(float(value) for value in (
            spot_fees["taker_commission"], future_fees["taker_commission"],
            spot_fees["taker_commission"], future_fees["taker_commission"],
        ))
    if mode == "maker_entry_taker_exit":
        return tuple(float(value) for value in (
            spot_fees["maker_commission"], future_fees["maker_commission"],
            spot_fees["taker_commission"], future_fees["taker_commission"],
        ))
    raise ValueError(mode)


def _entry_fill(pair: dict[str, Any], size: float) -> dict[str, Any] | None:
    spot = depth_vwap(pair["spot_asks_json"], size, "buy")
    future = depth_vwap(pair["future_bids_json"], size, "sell")
    if not spot["full_fill"] or not future["full_fill"]:
        return None
    return {"spot": spot, "future": future}


def _exit_fill(pair: dict[str, Any], size: float) -> dict[str, Any] | None:
    spot = depth_vwap(pair["spot_bids_json"], size, "sell")
    future = depth_vwap(pair["future_asks_json"], size, "buy")
    if not spot["full_fill"] or not future["full_fill"]:
        return None
    return {"spot": spot, "future": future}


def _top_price(raw: str, side: str) -> float | None:
    levels = parse_levels(raw)
    if not levels:
        return None
    return (min if side == "buy" else max)(price for price, _ in levels)


def _raw_diagnostics(books: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in books:
        grouped[str(row["instrument_key"])].append(row)
    spot = grouped.get("spot:BTC_USDC", [])
    output: list[dict[str, Any]] = []
    for key in sorted(name for name in grouped if name.startswith("future:BTC_USDC-") and name != "future:BTC_USDC-PERPETUAL"):
        paired = point_in_time_pairs(spot, grouped[key])
        values: list[float] = []
        for pair in paired:
            spot_ask = _top_price(pair["spot_asks_json"], "buy")
            future_bid = _top_price(pair["future_bids_json"], "sell")
            if spot_ask and future_bid:
                values.append((future_bid / spot_ask - 1) * 10_000)
        output.append({
            "future": key,
            "aligned_observations": len(paired),
            "two_sided_entry_price_observations": len(values),
            "top_of_book_entry_basis_bps": _quantiles(values),
            "evidence_class": "raw_price_diagnostic_only",
            "size_or_pnl_claim": False,
        })
    return output


def _current_specs(spec_artifact: dict[str, Any]) -> tuple[int, dict[str, Any], list[dict[str, Any]]]:
    capture_ms = _iso_to_ms(spec_artifact["method"]["captured_at"])
    normalized = spec_artifact["normalized_instruments"]
    spot = next(item for item in normalized if item.get("instrument_name") == "BTC_USDC" and item.get("instrument_type") == "spot")
    futures = [
        item for item in normalized
        if item.get("instrument_type") == "dated_future"
        and DATED_USDC_RE.match(str(item.get("instrument_name", "")))
    ]
    return capture_ms, spot, sorted(futures, key=lambda item: int(item["expiration_timestamp_ms"]))


def _entry_observation(
    pair: dict[str, Any], size: float, spot_spec: dict[str, Any], future_spec: dict[str, Any],
    *, mode: str, slippage_bps: float,
) -> dict[str, Any] | None:
    fill = _entry_fill(pair, size)
    if fill is None:
        return None
    spot_price = float(fill["spot"]["vwap"])
    future_price = float(fill["future"]["vwap"])
    sr, fr, _, _ = _fee_rates(spot_spec, future_spec, mode)
    costs = cost_breakdown(
        size=size, spot_entry=spot_price, future_entry=future_price,
        spot_rate_entry=sr, future_rate_entry=fr, slippage_bps=slippage_bps,
    )
    gross = size * (future_price - spot_price)
    spot_top = _top_price(pair["spot_asks_json"], "buy")
    future_top = _top_price(pair["future_bids_json"], "sell")
    depth_impact = size * ((future_top or future_price) - future_price + spot_price - (spot_top or spot_price))
    spot_cash = size * spot_price
    return {
        "decision_ms": int(pair["decision_ms"]),
        "spot_vwap": spot_price,
        "future_vwap": future_price,
        "gross_locked_spread_usdc": gross,
        "known_entry_cost_usdc": costs["total"],
        "known_entry_commission_usdc": costs["commission_total"],
        "spot_entry_commission_usdc": costs["spot_entry_fee"],
        "future_entry_commission_usdc": costs["future_entry_fee"],
        "extra_slippage_usdc": costs["extra_slippage"],
        "depth_impact_vs_top_usdc": depth_impact,
        "known_entry_net_bps": (gross - costs["total"]) / spot_cash * 10_000,
        "gross_basis_bps": gross / spot_cash * 10_000,
    }


def _opportunity_grid(
    pairs_by_future: dict[str, list[dict[str, Any]]],
    spot_spec: dict[str, Any], futures: list[dict[str, Any]], capture_ms: int,
    lifecycle_by_name: dict[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base: list[dict[str, Any]] = []
    grid: list[dict[str, Any]] = []
    for spec in futures:
        name = str(spec["instrument_name"])
        key = f"future:{name}"
        expiry = int(spec["expiration_timestamp_ms"])
        state_events = lifecycle_by_name.get(name, [])
        rows: list[dict[str, Any]] = []
        for pair in pairs_by_future.get(key, []):
            prior_states = [event for event in state_events if int(event["received_at_ms"]) <= int(pair["decision_ms"])]
            state = str(prior_states[-1]["state"]) if prior_states else None
            allowed, _ = lifecycle_gate(spec, int(pair["decision_ms"]), capture_ms, observed_state=state)
            if allowed:
                rows.append(pair)
        for size in SIZES_BTC:
            eligible = len(rows)
            base_obs = [_entry_observation(pair, size, spot_spec, spec, mode="all_taker", slippage_bps=0) for pair in rows]
            filled = [item for item in base_obs if item is not None]
            base.append({
                "future": key,
                "expiry_ms": expiry,
                "size_btc_assumption": size,
                "eligible_aligned_observations": eligible,
                "full_entry_fills": len(filled),
                "full_fill_rate": len(filled) / eligible if eligible else None,
                "gross_locked_basis_bps": _quantiles([float(item["gross_basis_bps"]) for item in filled]),
                "all_taker_known_entry_net_bps": _quantiles([float(item["known_entry_net_bps"]) for item in filled]),
                "mean_cost_breakdown_usdc": {
                    "spot_entry_commission": sum(float(item["spot_entry_commission_usdc"]) for item in filled) / len(filled),
                    "future_entry_commission": sum(float(item["future_entry_commission_usdc"]) for item in filled) / len(filled),
                    "extra_slippage": sum(float(item["extra_slippage_usdc"]) for item in filled) / len(filled),
                    "total_known_entry_cost": sum(float(item["known_entry_cost_usdc"]) for item in filled) / len(filled),
                    "depth_impact_vs_top": sum(float(item["depth_impact_vs_top_usdc"]) for item in filled) / len(filled),
                } if filled else None,
                "delivery_cost_included": False,
                "evidence_class": "spot_size_unit_sensitivity",
            })
            for mode in ("all_taker", "maker_entry_taker_exit"):
                for slippage in SLIPPAGE_GRID_BPS:
                    observations = [
                        _entry_observation(pair, size, spot_spec, spec, mode=mode, slippage_bps=slippage)
                        for pair in rows
                    ]
                    full = [item for item in observations if item is not None]
                    for threshold in ENTRY_THRESHOLDS_BPS:
                        qualifying = [item for item in full if float(item["known_entry_net_bps"]) >= threshold]
                        fee_rates = _fee_rates(spot_spec, spec, mode)
                        grid.append({
                            "future": key,
                            "size_btc_assumption": size,
                            "fee_scenario": mode,
                            "extra_slippage_bps_per_known_fill": slippage,
                            "known_entry_net_threshold_bps": threshold,
                            "commission_rates": {
                                "spot_entry": fee_rates[0],
                                "future_entry": fee_rates[1],
                                "spot_exit_if_crossed": fee_rates[2],
                                "future_exit_if_crossed": fee_rates[3],
                            },
                            "eligible_observations": eligible,
                            "full_entry_fills": len(full),
                            "qualifying_opportunities": len(qualifying),
                            "qualifying_rate_of_full_fills": len(qualifying) / len(full) if full else None,
                            "qualifying_mean_cost_breakdown_usdc": {
                                "spot_entry_commission": sum(float(item["spot_entry_commission_usdc"]) for item in qualifying) / len(qualifying),
                                "future_entry_commission": sum(float(item["future_entry_commission_usdc"]) for item in qualifying) / len(qualifying),
                                "extra_slippage": sum(float(item["extra_slippage_usdc"]) for item in qualifying) / len(qualifying),
                                "total_known_entry_cost": sum(float(item["known_entry_cost_usdc"]) for item in qualifying) / len(qualifying),
                                "depth_impact_vs_top": sum(float(item["depth_impact_vs_top_usdc"]) for item in qualifying) / len(qualifying),
                            } if qualifying else None,
                            "delivery_and_unwind_cost_status": "not_included_unknown_at_entry",
                        })
    return base, grid


def _partition_cutoff(pairs_by_future: dict[str, list[dict[str, Any]]], capture_ms: int) -> int | None:
    times = sorted({int(pair["decision_ms"]) for pairs in pairs_by_future.values() for pair in pairs if int(pair["decision_ms"]) >= capture_ms})
    if len(times) < 2:
        return None
    index = min(len(times) - 1, max(1, int(len(times) * (1 - HOLDOUT_FRACTION))))
    return times[index]


def simulate_early_compression(
    pairs: list[dict[str, Any]], spec: dict[str, Any], spot_spec: dict[str, Any], capture_ms: int,
    *, size: float, start_ms: int, end_ms: int | None,
    lifecycle_events: Iterable[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Chronological replay using the latest lifecycle state observed by each decision."""
    expiry = int(spec["expiration_timestamp_ms"])
    filtered = [pair for pair in pairs if int(pair["decision_ms"]) >= start_ms and (end_ms is None or int(pair["decision_ms"]) < end_ms)]
    state_events = sorted(
        (
            event for event in lifecycle_events
            if event.get("instrument_name") in {None, spec.get("instrument_name")}
        ),
        key=lambda event: int(event["received_at_ms"]),
    )
    state_index = 0
    observed_state: str | None = None
    open_trade: dict[str, Any] | None = None
    trades: list[dict[str, Any]] = []
    skipped = defaultdict(int)
    sr_in, fr_in, sr_out, fr_out = _fee_rates(spot_spec, spec, "all_taker")
    for pair in sorted(filtered, key=lambda item: int(item["decision_ms"])):
        ts = int(pair["decision_ms"])
        while state_index < len(state_events) and int(state_events[state_index]["received_at_ms"]) <= ts:
            observed_state = str(state_events[state_index]["state"])
            state_index += 1
        allowed, reasons = lifecycle_gate(
            spec, ts, capture_ms, observed_state=observed_state,
            min_entry_to_expiry_ms=MIN_ENTRY_TO_EXPIRY_MS if open_trade is None else 0,
        )
        if not allowed:
            for reason in reasons:
                skipped[reason] += 1
            continue
        if open_trade is None:
            entry = _entry_fill(pair, size)
            if entry is None:
                skipped["entry_not_full_fill"] += 1
                continue
            spot_entry = float(entry["spot"]["vwap"])
            future_entry = float(entry["future"]["vwap"])
            basis_bps = (future_entry / spot_entry - 1) * 10_000
            days = (expiry - ts) / 86_400_000
            annualized = basis_bps / 10_000 * 365 / days
            projected = cost_breakdown(
                size=size, spot_entry=spot_entry, future_entry=future_entry,
                spot_exit=spot_entry, future_exit=future_entry,
                spot_rate_entry=sr_in, future_rate_entry=fr_in,
                spot_rate_exit=sr_out, future_rate_exit=fr_out,
                slippage_bps=1.0,
            )
            projected_net_bps = (size * (future_entry - spot_entry) - projected["total"]) / (size * spot_entry) * 10_000
            if annualized < ENTRY_ANNUALIZED_THRESHOLD or projected_net_bps <= 0:
                skipped["entry_threshold"] += 1
                continue
            open_trade = {
                "entry_ms": ts, "spot_entry": spot_entry, "future_entry": future_entry,
                "entry_basis_bps": basis_bps, "entry_annualized": annualized,
            }
            continue
        if ts - int(open_trade["entry_ms"]) < MIN_HOLD_MS:
            continue
        exit_fill = _exit_fill(pair, size)
        if exit_fill is None:
            skipped["exit_not_full_fill"] += 1
            continue
        spot_exit = float(exit_fill["spot"]["vwap"])
        future_exit = float(exit_fill["future"]["vwap"])
        exit_basis_bps = (future_exit / spot_exit - 1) * 10_000
        reason: str | None = None
        if exit_basis_bps <= float(open_trade["entry_basis_bps"]) - COMPRESSION_BPS:
            reason = "basis_compressed"
        elif expiry - ts <= NEAR_EXPIRY_WINDOW_MS:
            reason = "near_expiry_executable_unwind"
        if reason is None:
            continue
        costs = cost_breakdown(
            size=size, spot_entry=float(open_trade["spot_entry"]), future_entry=float(open_trade["future_entry"]),
            spot_exit=spot_exit, future_exit=future_exit,
            spot_rate_entry=sr_in, future_rate_entry=fr_in,
            spot_rate_exit=sr_out, future_rate_exit=fr_out,
            slippage_bps=1.0,
        )
        gross = size * (
            float(open_trade["future_entry"]) - future_exit + spot_exit - float(open_trade["spot_entry"])
        )
        net = gross - costs["total"]
        spot_cash = size * float(open_trade["spot_entry"])
        future_notional = size * float(open_trade["future_entry"])
        trades.append({
            **open_trade,
            "exit_ms": ts,
            "exit_reason": reason,
            "exit_basis_bps": exit_basis_bps,
            "size_btc_assumption": size,
            "spot_exit_vwap": spot_exit,
            "future_exit_vwap": future_exit,
            "gross_pnl_usdc": gross,
            "cost_breakdown_usdc": costs,
            "net_pnl_usdc": net,
            "return_on_spot_cash_bps": net / spot_cash * 10_000,
            "capital_sensitivity": [
                {
                    "future_initial_margin_fraction_assumption": fraction,
                    "capital_usdc": spot_cash + fraction * future_notional,
                    "return_bps": net / (spot_cash + fraction * future_notional) * 10_000,
                }
                for fraction in (0.10, 0.20, 0.50)
            ],
            "evidence_class": "spot_size_unit_and_margin_sensitivity",
        })
        open_trade = None
    net_values = [float(trade["net_pnl_usdc"]) for trade in trades]
    return {
        "trades": trades,
        "summary": {
            "closed_trades": len(trades),
            "wins": sum(value > 0 for value in net_values),
            "net_pnl_usdc_sum": sum(net_values),
            "open_position_at_partition_end": open_trade is not None,
            "equity_curve_available": False,
            "equity_curve_blocker": "Spot book size unit and future margin/collateral rules are not historically verified.",
            "skipped_gates": dict(sorted(skipped.items())),
        },
    }


def build_report(
    spec_artifact: dict[str, Any],
    books: list[dict[str, Any]],
    lifecycle: list[dict[str, Any]],
    expiration: list[dict[str, Any]],
    *,
    observation_cutoff_ms: int | None = None,
) -> dict[str, Any]:
    capture_ms, spot_spec, futures = _current_specs(spec_artifact)
    if observation_cutoff_ms is None:
        observation_cutoff_ms = max((int(row["source_ms"]) for row in books), default=0)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in books:
        normalized = dict(row)
        normalized["decision_ms"] = int(normalized["decision_ms"])
        normalized["source_ms"] = int(normalized["source_ms"])
        grouped[str(normalized["instrument_key"])].append(normalized)
    pairs_by_future = {
        f"future:{spec['instrument_name']}": point_in_time_pairs(
            grouped.get("spot:BTC_USDC", []), grouped.get(f"future:{spec['instrument_name']}", [])
        )
        for spec in futures
    }
    lifecycle_by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in lifecycle:
        lifecycle_by_name[str(event["instrument_name"])].append(event)
    for events in lifecycle_by_name.values():
        events.sort(key=lambda item: int(item["received_at_ms"]))
    base, grid = _opportunity_grid(pairs_by_future, spot_spec, futures, capture_ms, lifecycle_by_name)
    cutoff = _partition_cutoff(pairs_by_future, capture_ms)
    replay: list[dict[str, Any]] = []
    for spec in futures:
        key = f"future:{spec['instrument_name']}"
        for size in SIZES_BTC:
            partitions = []
            if cutoff is not None:
                partitions.append(("calibration", capture_ms, cutoff))
                partitions.append(("chronological_holdout", cutoff, None))
            else:
                partitions.append(("insufficient_for_holdout", capture_ms, None))
            for partition, start, end in partitions:
                result = simulate_early_compression(
                    pairs_by_future.get(key, []), spec, spot_spec, capture_ms,
                    size=size, start_ms=start, end_ms=end,
                    lifecycle_events=lifecycle_by_name.get(str(spec["instrument_name"]), []),
                )
                replay.append({"future": key, "size_btc_assumption": size, "partition": partition, **result})
    book_coverage = [
        {
            "instrument": key,
            "selected_full_book_rows": len(rows),
            "first_source_ms": min(int(row["source_ms"]) for row in rows),
            "last_source_ms": max(int(row["source_ms"]) for row in rows),
        }
        for key, rows in sorted(grouped.items()) if rows
    ]
    delivered = [event for event in lifecycle if event.get("state") == "delivered"]
    closed_trades = sum(item["summary"]["closed_trades"] for item in replay if item["partition"] == "chronological_holdout")
    eligible_records = sum(item["eligible_aligned_observations"] for item in base)
    full_entries = sum(item["full_entry_fills"] for item in base)
    limitations = [
        "BTC_USDC spot quantity_unit is null in the official current metadata artifact; all BTC-size depth and replay output is an explicit BTC-size-unit sensitivity, not trade evidence.",
        "Current metadata is never backfilled before capture. Its persistence from capture through the recorded observation cutoff is an explicit sensitivity rather than asserted historical truth.",
        "Delivery and settlement commissions are null in metadata, and no btc_usdc expiration-price observations are stored; hold-through-delivery net PnL therefore fails closed.",
        "Maker-entry scenarios use posted commission rates but do not claim fills, queue priority, or latency; only all-taker depth crossing is replayed.",
        "Future initial/maintenance margin, portfolio offsets, liquidation, USDC financing, and spot custody costs are not stored; equity returns are unavailable except as explicit margin-fraction sensitivities.",
        "Book depth is displayed depth at selected observations, not guaranteed simultaneous paired execution; latency and impact beyond displayed levels are not inferred.",
        "The short post-metadata sample cannot establish profitability; Binance is not used as a venue or hedge.",
    ]
    return {
        "method": {
            "description": "Deribit-only long-spot/short-linear-dated-future point-in-time depth study.",
            "database": DATABASE,
            "observation_cutoff_ms_exclusive": observation_cutoff_ms,
            "book_selection": {
                "bucket_ms": BOOK_BUCKET_MS,
                "decision_timestamp": "exclusive bucket end",
                "selected_snapshot": "argMax full bids_json/asks_json by (received_at_ms,event_id)",
                "asof_alignment": "backward only; both source timestamps <= decision timestamp and their absolute source-time skew is bounded",
                "max_staleness_ms": MAX_STALENESS_MS,
                "max_pair_source_skew_ms": MAX_PAIR_SOURCE_SKEW_MS,
            },
            "metadata_capture_ms": capture_ms,
            "sizes_btc_assumption": list(SIZES_BTC),
            "fee_scenarios": ["all_taker", "maker_entry_taker_exit_sensitivity"],
            "metadata_fee_rates": {
                "spot:BTC_USDC": spot_spec.get("fees"),
                **{f"future:{spec['instrument_name']}": spec.get("fees") for spec in futures},
            },
            "metadata_provenance": {
                "artifact": str(SPEC_PATH),
                "snapshot_scope": "current only; historical validity not asserted",
                "official_source": "official_deribit_public/get_instruments",
            },
            "slippage_grid_bps_per_known_fill": list(SLIPPAGE_GRID_BPS),
            "known_entry_net_threshold_grid_bps": list(ENTRY_THRESHOLDS_BPS),
            "replay_rule": {
                "entry_annualized_threshold": ENTRY_ANNUALIZED_THRESHOLD,
                "projected_round_trip_known_cost_must_be_positive": True,
                "compression_bps": COMPRESSION_BPS,
                "minimum_hold_ms": MIN_HOLD_MS,
                "near_expiry_window_ms": NEAR_EXPIRY_WINDOW_MS,
                "entry_blackout_ms": MIN_ENTRY_TO_EXPIRY_MS,
                "extra_slippage_bps_per_fill": 1.0,
                "lifecycle_state_rule": "latest state received at or before each entry/exit decision; terminal states suppress that replay observation",
            },
            "holdout": {
                "fraction": HOLDOUT_FRACTION,
                "cutoff_ms": cutoff,
                "parameters_fixed_before_holdout": True,
                "positions_reset_at_boundary": True,
            },
        },
        "coverage": {
            "books": book_coverage,
            "current_metadata_futures": [str(spec["instrument_name"]) for spec in futures],
            "current_metadata_capture_ms": capture_ms,
            "aligned_rows_by_current_future": {key: len(value) for key, value in sorted(pairs_by_future.items())},
            "lifecycle_exact_future_events": lifecycle,
            "observed_deliveries": delivered,
            "btc_usdc_expiration_price_observations": len(expiration),
            "chronological_holdout_cutoff_ms": cutoff,
        },
        "summary": {
            "direction": "long_spot_short_dated_future_only",
            "current_maturities": len(futures),
            "maturity_size_records": len(base),
            "eligible_aligned_size_observations": eligible_records,
            "full_entry_fills": full_entries,
            "holdout_closed_sensitivity_trades": closed_trades,
            "defensible_realized_trades": 0,
            "defensible_equity_curve_available": False,
            "hold_to_near_expiry_status": "unavailable_no_post_metadata_contract_reaches_near_expiry_with_sufficient_delivery_semantics",
            "reverse_carry_status": "unavailable_no_borrow_data",
        },
        "results": {
            "raw_opportunity_diagnostics": _raw_diagnostics(books),
            "locked_entry_carry_by_maturity_size": base,
            "fee_slippage_size_threshold_grid": grid,
            "early_basis_compression_replay": replay,
            "hold_to_near_expiry": {
                "availability": "unavailable",
                "trades": None,
                "reason": "Expired books predate verified current economics; current contracts do not have post-capture executable books inside the near-expiry window, and delivery commission/expiration semantics are incomplete.",
            },
            "realized_historical_trade_and_equity_summary": {
                "availability": "unavailable",
                "trades": 0,
                "equity_curve": None,
                "reason": "Spot size units and capital/margin inputs are not historically verified. Replay rows are sensitivities only.",
            },
            "reverse_carry": reverse_carry_status(False),
            "observed_delivery_expiration_evidence": {
                "delivery_events": delivered,
                "btc_usdc_expiration_prices": expiration,
                "sufficient_for_hold_through_pnl": False,
            },
        },
        "scenarios": {
            "spot_book_size_unit": {
                "assumption": "stored BTC_USDC size fields are BTC",
                "status": "explicit_unverified_sensitivity",
            },
            "metadata_forward_persistence": {
                "assumption": "captured future amount semantics and commission rates remain unchanged from metadata capture through observation cutoff",
                "from_ms": capture_ms,
                "through_ms_exclusive": observation_cutoff_ms,
                "status": "explicit_unverified_sensitivity",
            },
            "capital_and_margin": {
                "spot_cash": "size_btc * spot_entry_vwap",
                "future_margin_fraction_grid": [0.10, 0.20, 0.50],
                "status": "sensitivity_only; no historical margin schedule or portfolio offsets",
            },
            "financing": {
                "usdc_borrow_or_opportunity_cost": None,
                "status": "not_included_unavailable",
            },
        },
        "limitations": limitations,
        "fail_closed_blockers": {
            "spot_quantity_unit": "unverified",
            "historical_future_multiplier_and_fees_before_metadata_capture": "not_backfilled",
            "future_metadata_persistence_after_capture": "sensitivity_only",
            "delivery_commission_and_usdc_expiration_price": "unavailable",
            "reverse_carry_borrow": "unavailable",
            "future_margin_and_collateral": "unavailable",
            "maker_fill_queue_latency": "unavailable",
        },
    }



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--specs", type=Path, default=SPEC_PATH)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--as-of-ms", type=int, default=None)
    args = parser.parse_args()
    as_of_ms = fetch_observation_cutoff() if args.as_of_ms is None else int(args.as_of_ms)
    as_of_ms = (as_of_ms // BOOK_BUCKET_MS) * BOOK_BUCKET_MS
    if as_of_ms <= 0:
        raise ValueError("--as-of-ms must be a positive millisecond timestamp")
    specs = json.loads(args.specs.read_text())
    report = build_report(
        specs,
        fetch_books(as_of_ms=as_of_ms),
        fetch_lifecycle(as_of_ms=as_of_ms),
        fetch_expiration_observations(as_of_ms=as_of_ms),
        observation_cutoff_ms=as_of_ms,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
