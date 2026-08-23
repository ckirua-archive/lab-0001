#!/usr/bin/env python3
"""Maker-first, two-leg Deribit execution sensitivity simulation.

The replay is deliberately conservative: a passive first leg fills only after
strictly later Deribit prints consume modeled queue ahead plus the full order,
and the hedge uses the first Deribit full-depth snapshot strictly after the
configured latency.  It never reads or models Binance.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

OUT_PATH = Path("basis/out/deribit_paired_execution_sim.json")
SPEC_PATH = Path("basis/out/deribit_instrument_specs.json")
CANDIDATE_FAMILY = (
    "future:BTC_USDC-PERPETUAL",
    "future:BTC_USDC-25SEP26",
)
QUEUE_AHEAD_FRACTIONS = (0.0, 0.5, 1.0)
LATENCY_MS = (0, 100, 500, 1_000, 2_000)
ORDER_SIZES_NATIVE = (0.0001, 0.001, 0.005)
DECISION_CADENCE_MS = 5_000
SIGNAL_LOOKBACK = 60
SIGNAL_MIN_PERIODS = 20
SIGNAL_THRESHOLD_BPS = 3.0
MAX_DECISION_BOOK_AGE_MS = 2_000
CANCEL_REQUEST_MS = 9_900
CANCEL_LATENCY_MS = 100
MAX_HEDGE_BOOK_WAIT_MS = 2_000
MARKOUT_HORIZON_MS = 5_000
DELTA_CAP_BTC = 0.01
NATIVE_ORDER_CAP = 0.01
MAX_OPPORTUNITIES = 500
MAX_DETAIL_ROWS = 10
EPSILON = 1e-15


@dataclass(frozen=True)
class InstrumentSpec:
    instrument: str
    btc_per_native_unit: float | None
    maker_fee_rate: float | None
    taker_fee_rate: float | None
    metadata_known_ms: int | None
    evidence: str

    def sizing_verified_at(self, ts_ms: int) -> bool:
        return (
            self.btc_per_native_unit is not None
            and self.btc_per_native_unit > 0
            and self.metadata_known_ms is not None
            and self.metadata_known_ms <= ts_ms
        )

    def fees_verified_at(self, ts_ms: int) -> bool:
        return (
            self.maker_fee_rate is not None
            and self.taker_fee_rate is not None
            and self.metadata_known_ms is not None
            and self.metadata_known_ms <= ts_ms
        )


@dataclass(frozen=True)
class Opportunity:
    placed_ms: int
    first_instrument: str
    second_instrument: str
    first_side: str
    first_price: float
    displayed_first_size: float
    first_mid: float
    second_mid: float
    second_bid: float
    second_ask: float
    calendar_spread_bps: float
    residual_bps: float
    first_liquidity_native: float
    second_liquidity_native: float


@dataclass(frozen=True)
class RestingOrder:
    instrument: str
    side: str
    price: float
    size_native: float
    placed_ms: int
    cancel_requested_ms: int
    cancel_effective_ms: int
    displayed_size_native: float
    queue_ahead_native: float

    @property
    def required_print_volume_native(self) -> float:
        return self.queue_ahead_native + self.size_native


@dataclass(frozen=True)
class FirstLegFill:
    fill_ms: int
    price: float
    size_native: float
    cumulative_print_volume_native: float
    queue_ahead_native: float
    cancel_race: bool


@dataclass(frozen=True)
class DepthFill:
    status: str
    requested_native: float
    executed_native: float
    vwap: float | None
    top_price: float | None
    levels_consumed: int


@dataclass(frozen=True)
class HedgeExecution:
    status: str
    earliest_hedge_ms: int
    book_ms: int | None
    side: str
    depth: DepthFill


def load_research_module() -> Any:
    path = Path(__file__).with_name("deribit_btc_basis_research.py")
    spec = importlib.util.spec_from_file_location("_paired_execution_research", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load shared read-only helper at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_utc_ms(value: str) -> int:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return int(parsed.timestamp() * 1_000)


def instrument_name(instrument_key: str) -> str:
    return instrument_key.split(":", 1)[-1]


def load_point_in_time_specs(path: Path = SPEC_PATH) -> tuple[dict[str, InstrumentSpec], dict[str, Any]]:
    """Load current metadata without treating it as historical truth.

    A BTC amount unit means one native order-amount unit is one BTC.  The
    contract_size field is intentionally never used as a multiplier.  Evidence
    is usable only at or after the artifact capture timestamp.
    """
    payload = json.loads(path.read_text())
    known_ms = parse_utc_ms(str(payload["method"]["captured_at"]))
    by_name = {row["instrument_name"]: row for row in payload["normalized_instruments"]}
    output: dict[str, InstrumentSpec] = {}
    for key in CANDIDATE_FAMILY:
        row = by_name.get(instrument_name(key))
        amount_unit = None if row is None else row.get("amount_unit")
        fees = {} if row is None else row.get("fees", {})
        output[key] = InstrumentSpec(
            instrument=key,
            btc_per_native_unit=1.0 if amount_unit == "BTC" else None,
            maker_fee_rate=_optional_float(fees.get("maker_commission")),
            taker_fee_rate=_optional_float(fees.get("taker_commission")),
            metadata_known_ms=known_ms if row is not None else None,
            evidence=(
                "Current official snapshot says order amount_unit=BTC; usable only from capture time"
                if amount_unit == "BTC"
                else "No verified BTC conversion"
            ),
        )
    return output, {
        "path": str(path),
        "captured_at": payload["method"]["captured_at"],
        "captured_at_ms": known_ms,
        "scope": "current snapshot only; never backfilled into earlier observations",
    }


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def parse_levels(raw: Any) -> list[tuple[float, float]]:
    try:
        levels = json.loads(raw) if isinstance(raw, str) else raw
        parsed = [
            (float(level["price"]), float(level["size"]))
            if isinstance(level, dict)
            else (float(level[0]), float(level[1]))
            for level in levels
        ]
    except (TypeError, ValueError, KeyError, IndexError, json.JSONDecodeError):
        return []
    return [(price, size) for price, size in parsed if price > 0 and size > 0]


def normalize_books(frame: pd.DataFrame) -> pd.DataFrame:
    required = ("instrument", "ts_ms", "sequence", "bids", "asks")
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError(f"book columns missing: {sorted(missing)}")
    books = frame.loc[:, required].copy()
    books["instrument"] = books["instrument"].astype(str)
    books["ts_ms"] = pd.to_numeric(books["ts_ms"], errors="raise").astype("int64")
    books["sequence"] = pd.to_numeric(books["sequence"], errors="raise").astype("int64")
    books["bids"] = books["bids"].map(parse_levels)
    books["asks"] = books["asks"].map(parse_levels)
    books = books[books.bids.map(bool) & books.asks.map(bool)]
    books = books.sort_values(["instrument", "ts_ms", "sequence"], kind="stable")
    return books.drop_duplicates(["instrument", "ts_ms"], keep="last").reset_index(drop=True)


def normalize_prints(frame: pd.DataFrame) -> pd.DataFrame:
    required = ("instrument", "ts_ms", "trade_id", "price", "size", "side")
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError(f"print columns missing: {sorted(missing)}")
    tape = frame.loc[:, required].copy()
    tape["instrument"] = tape["instrument"].astype(str)
    tape["ts_ms"] = pd.to_numeric(tape["ts_ms"], errors="raise").astype("int64")
    tape["price"] = pd.to_numeric(tape["price"], errors="raise")
    tape["size"] = pd.to_numeric(tape["size"], errors="raise")
    tape["side"] = tape["side"].astype(str).str.lower()
    tape = tape[(tape.price > 0) & (tape["size"] > 0) & tape.side.isin(("buy", "sell"))]
    return tape.sort_values(["instrument", "ts_ms", "trade_id"], kind="stable").reset_index(drop=True)


def fetch_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    research = load_research_module()
    quoted = ",".join(f"'{key}'" for key in CANDIDATE_FAMILY)
    books_sql = f"""
    SELECT instrument_key AS instrument, received_at_ms AS ts_ms, sequence,
           bids_json AS bids, asks_json AS asks
    FROM deribit_btc.book_snapshots
    WHERE instrument_key IN ({quoted})
    ORDER BY instrument_key, received_at_ms, sequence
    """
    prints_sql = f"""
    SELECT instrument_key AS instrument, received_at_ms AS ts_ms, trade_id,
           toFloat64(price) AS price, toFloat64(size) AS size, side
    FROM deribit_btc.trades
    WHERE instrument_key IN ({quoted})
      AND toFloat64(price) > 0 AND toFloat64(size) > 0
    ORDER BY instrument_key, received_at_ms, trade_id
    """
    return normalize_books(pd.DataFrame(research.ch(books_sql))), normalize_prints(pd.DataFrame(research.ch(prints_sql)))


def model_first_leg_fill(order: RestingOrder, prints: pd.DataFrame) -> FirstLegFill | None:
    """Apply the later-print queue-consumption rule to one resting order."""
    consumed = 0.0
    expected_aggressor = "sell" if order.side == "bid" else "buy"
    for event in prints.itertuples(index=False):
        event_ms = int(event.ts_ms)
        if event_ms <= order.placed_ms:
            continue
        if event_ms >= order.cancel_effective_ms:
            break
        price = float(event.price)
        crosses = price <= order.price if order.side == "bid" else price >= order.price
        if str(event.side).lower() != expected_aggressor or not crosses:
            continue
        consumed += float(event.size)
        if consumed + EPSILON >= order.required_print_volume_native:
            return FirstLegFill(
                fill_ms=event_ms,
                price=order.price,
                size_native=order.size_native,
                cumulative_print_volume_native=consumed,
                queue_ahead_native=order.queue_ahead_native,
                cancel_race=event_ms >= order.cancel_requested_ms,
            )
    return None


def first_fresh_book_after(books: pd.DataFrame, target_ms: int, *, max_wait_ms: int) -> pd.Series | None:
    """Return the first book strictly after target; never skip an earlier book."""
    if books.empty:
        return None
    times = books.ts_ms.to_numpy(dtype=np.int64)
    index = int(np.searchsorted(times, target_ms, side="right"))
    if index >= len(books):
        return None
    row = books.iloc[index]
    return row if int(row.ts_ms) - target_ms <= max_wait_ms else None


def cross_depth(book: pd.Series | dict[str, Any], side: str, amount_native: float) -> DepthFill:
    """Cross a full Deribit depth snapshot and expose partial/failed outcomes."""
    if amount_native <= 0:
        raise ValueError("amount_native must be positive")
    if side not in ("buy", "sell"):
        raise ValueError("side must be buy or sell")
    levels = parse_levels(book["asks"] if side == "buy" else book["bids"])
    remaining = amount_native
    executed = 0.0
    value = 0.0
    consumed_levels = 0
    for price, available in levels:
        take = min(remaining, available)
        if take <= 0:
            continue
        executed += take
        value += take * price
        remaining -= take
        consumed_levels += 1
        if remaining <= EPSILON:
            break
    if executed <= EPSILON:
        status = "failed"
        vwap = None
    elif remaining > EPSILON:
        status = "partial"
        vwap = value / executed
    else:
        status = "complete"
        executed = amount_native
        vwap = value / amount_native
    return DepthFill(
        status=status,
        requested_native=amount_native,
        executed_native=executed,
        vwap=vwap,
        top_price=None if not levels else levels[0][0],
        levels_consumed=consumed_levels,
    )


def execute_hedge(
    fill: FirstLegFill,
    *,
    first_side: str,
    hedge_books: pd.DataFrame,
    hedge_amount_native: float,
    latency_ms: int,
    max_wait_ms: int,
) -> HedgeExecution:
    hedge_side = "sell" if first_side == "bid" else "buy"
    earliest = fill.fill_ms + latency_ms
    book = first_fresh_book_after(hedge_books, earliest, max_wait_ms=max_wait_ms)
    if book is None:
        return HedgeExecution(
            status="unavailable_book",
            earliest_hedge_ms=earliest,
            book_ms=None,
            side=hedge_side,
            depth=DepthFill("failed", hedge_amount_native, 0.0, None, None, 0),
        )
    depth = cross_depth(book, hedge_side, hedge_amount_native)
    return HedgeExecution(depth.status, earliest, int(book.ts_ms), hedge_side, depth)


def _book_features(books: pd.DataFrame, prefix: str) -> pd.DataFrame:
    output = books.loc[:, ["ts_ms", "bids", "asks"]].copy()
    output[f"{prefix}_source_ms"] = output.ts_ms
    output[f"{prefix}_bid"] = output.bids.map(lambda levels: levels[0][0])
    output[f"{prefix}_ask"] = output.asks.map(lambda levels: levels[0][0])
    output[f"{prefix}_bid_size"] = output.bids.map(lambda levels: levels[0][1])
    output[f"{prefix}_ask_size"] = output.asks.map(lambda levels: levels[0][1])
    return output.drop(columns=["bids", "asks"])


def build_calendar_opportunities(
    books: pd.DataFrame,
    *,
    candidate_family: tuple[str, str] = CANDIDATE_FAMILY,
    cadence_ms: int = DECISION_CADENCE_MS,
    max_book_age_ms: int = MAX_DECISION_BOOK_AGE_MS,
    signal_threshold_bps: float = SIGNAL_THRESHOLD_BPS,
    lookback: int = SIGNAL_LOOKBACK,
    min_periods: int = SIGNAL_MIN_PERIODS,
    max_opportunities: int = MAX_OPPORTUNITIES,
) -> list[Opportunity]:
    """Create point-in-time calendar residual signals from prior observations."""
    first_key, second_key = candidate_family
    first_books = books[books.instrument.eq(first_key)].reset_index(drop=True)
    second_books = books[books.instrument.eq(second_key)].reset_index(drop=True)
    if first_books.empty or second_books.empty:
        return []
    start = int(math.ceil(max(first_books.ts_ms.min(), second_books.ts_ms.min()) / cadence_ms) * cadence_ms)
    end = int(min(first_books.ts_ms.max(), second_books.ts_ms.max()))
    if start > end:
        return []
    grid = pd.DataFrame({"ts_ms": np.arange(start, end + 1, cadence_ms, dtype=np.int64)})
    paired = pd.merge_asof(
        grid, _book_features(first_books, "a"), on="ts_ms", direction="backward", tolerance=max_book_age_ms,
    )
    paired = pd.merge_asof(
        paired, _book_features(second_books, "b"), on="ts_ms", direction="backward", tolerance=max_book_age_ms,
    ).dropna()
    if paired.empty:
        return []
    paired["a_mid"] = (paired.a_bid + paired.a_ask) / 2
    paired["b_mid"] = (paired.b_bid + paired.b_ask) / 2
    paired["spread_bps"] = (paired.b_mid - paired.a_mid) / ((paired.a_mid + paired.b_mid) / 2) * 10_000
    paired["prior_median_bps"] = paired.spread_bps.rolling(lookback, min_periods=min_periods).median().shift(1)
    paired["residual_bps"] = paired.spread_bps - paired.prior_median_bps
    paired = paired[paired.residual_bps.abs() >= signal_threshold_bps]
    opportunities: list[Opportunity] = []
    for row in paired.itertuples(index=False):
        residual = float(row.residual_bps)
        if residual > 0:
            a_side, b_side = "bid", "ask"  # Buy cheap A or sell rich B.
            a_liquidity = float(row.a_bid_size)
            b_liquidity = float(row.b_ask_size)
        else:
            a_side, b_side = "ask", "bid"  # Sell rich A or buy cheap B.
            a_liquidity = float(row.a_ask_size)
            b_liquidity = float(row.b_bid_size)
        if a_liquidity <= b_liquidity:
            first_instrument, second_instrument = first_key, second_key
            first_side = a_side
            bid, ask = float(row.a_bid), float(row.a_ask)
            first_mid, second_mid = float(row.a_mid), float(row.b_mid)
            second_bid, second_ask = float(row.b_bid), float(row.b_ask)
            first_liquidity, second_liquidity = a_liquidity, b_liquidity
            displayed = a_liquidity
        else:
            first_instrument, second_instrument = second_key, first_key
            first_side = b_side
            bid, ask = float(row.b_bid), float(row.b_ask)
            first_mid, second_mid = float(row.b_mid), float(row.a_mid)
            second_bid, second_ask = float(row.a_bid), float(row.a_ask)
            first_liquidity, second_liquidity = b_liquidity, a_liquidity
            displayed = b_liquidity
        opportunities.append(Opportunity(
            placed_ms=int(row.ts_ms),
            first_instrument=first_instrument,
            second_instrument=second_instrument,
            first_side=first_side,
            first_price=bid if first_side == "bid" else ask,
            displayed_first_size=displayed,
            first_mid=first_mid,
            second_mid=second_mid,
            second_bid=second_bid,
            second_ask=second_ask,
            calendar_spread_bps=float(row.spread_bps),
            residual_bps=residual,
            first_liquidity_native=first_liquidity,
            second_liquidity_native=second_liquidity,
        ))
        if len(opportunities) >= max_opportunities:
            break
    return opportunities


def _signed_native(side: str, amount: float) -> float:
    return amount if side in ("bid", "buy") else -amount


def _adverse_slippage_bps(depth: DepthFill, side: str) -> float | None:
    if depth.vwap is None or depth.top_price is None:
        return None
    sign = 1.0 if side == "buy" else -1.0
    return sign * (depth.vwap - depth.top_price) / depth.top_price * 10_000


def _latency_slippage_bps(depth: DepthFill, side: str, decision_bid: float, decision_ask: float) -> float | None:
    if depth.vwap is None:
        return None
    reference = decision_ask if side == "buy" else decision_bid
    sign = 1.0 if side == "buy" else -1.0
    return sign * (depth.vwap - reference) / reference * 10_000


def executable_pair_markout(
    *,
    opportunity: Opportunity,
    first_fill: FirstLegFill,
    hedge: HedgeExecution,
    first_books: pd.DataFrame,
    second_books: pd.DataFrame,
    first_spec: InstrumentSpec,
    second_spec: InstrumentSpec,
    hedge_amount_native: float,
    horizon_ms: int,
    max_wait_ms: int,
) -> dict[str, Any]:
    unavailable = {
        "status": "unavailable",
        "markout_ms": None,
        "first_unwind_vwap": None,
        "second_unwind_vwap": None,
        "first_executable_markout_bps": None,
        "second_executable_markout_bps": None,
        "gross_pnl_usdc": None,
        "entry_fees_usdc": None,
        "exit_fees_usdc": None,
        "net_pnl_usdc": None,
        "current_snapshot_assumption": None,
        "reason": None,
    }
    if hedge.status != "complete" or hedge.book_ms is None or hedge.depth.vwap is None:
        return {**unavailable, "reason": "paired markout requires a complete hedge"}
    target = hedge.book_ms + horizon_ms
    first_book = first_fresh_book_after(first_books, target, max_wait_ms=max_wait_ms)
    second_book = first_fresh_book_after(second_books, target, max_wait_ms=max_wait_ms)
    if first_book is None or second_book is None:
        return {**unavailable, "reason": "fresh executable markout book unavailable"}
    first_close_side = "sell" if opportunity.first_side == "bid" else "buy"
    second_close_side = "buy" if hedge.side == "sell" else "sell"
    first_close = cross_depth(first_book, first_close_side, first_fill.size_native)
    second_close = cross_depth(second_book, second_close_side, hedge_amount_native)
    if first_close.status != "complete" or second_close.status != "complete":
        return {**unavailable, "reason": "insufficient depth to unwind both legs"}
    assert first_close.vwap is not None and second_close.vwap is not None
    first_sign = 1.0 if opportunity.first_side == "bid" else -1.0
    second_sign = 1.0 if hedge.side == "buy" else -1.0
    output = {
        **unavailable,
        "markout_ms": max(int(first_book.ts_ms), int(second_book.ts_ms)),
        "first_unwind_vwap": first_close.vwap,
        "second_unwind_vwap": second_close.vwap,
        "first_executable_markout_bps": first_sign * (first_close.vwap - first_fill.price) / first_fill.price * 10_000,
        "second_executable_markout_bps": second_sign * (second_close.vwap - hedge.depth.vwap) / hedge.depth.vwap * 10_000,
    }
    sizing_available = first_spec.btc_per_native_unit is not None and second_spec.btc_per_native_unit is not None
    fees_available = (
        first_spec.maker_fee_rate is not None
        and first_spec.taker_fee_rate is not None
        and second_spec.taker_fee_rate is not None
    )
    if not sizing_available or not fees_available:
        return {**output, "status": "diagnostic_prices_only", "reason": "no sizing/fee conversion even as an explicit sensitivity"}
    first_btc = _signed_native(opportunity.first_side, first_fill.size_native) * float(first_spec.btc_per_native_unit)
    second_btc = _signed_native(hedge.side, hedge_amount_native) * float(second_spec.btc_per_native_unit)
    gross = first_btc * (first_close.vwap - first_fill.price) + second_btc * (second_close.vwap - hedge.depth.vwap)
    entry_fees = (
        abs(first_btc * first_fill.price) * float(first_spec.maker_fee_rate)
        + abs(second_btc * hedge.depth.vwap) * float(second_spec.taker_fee_rate)
    )
    exit_fees = (
        abs(first_btc * first_close.vwap) * float(first_spec.taker_fee_rate)
        + abs(second_btc * second_close.vwap) * float(second_spec.taker_fee_rate)
    )
    economics = {
        "gross_pnl_usdc": gross,
        "entry_fees_usdc": entry_fees,
        "exit_fees_usdc": exit_fees,
        "net_pnl_usdc": gross - entry_fees - exit_fees,
    }
    point_in_time_verified = (
        first_spec.sizing_verified_at(opportunity.placed_ms)
        and second_spec.sizing_verified_at(opportunity.placed_ms)
        and first_spec.fees_verified_at(opportunity.placed_ms)
        and second_spec.fees_verified_at(opportunity.placed_ms)
    )
    if not point_in_time_verified:
        return {
            **output,
            "status": "diagnostic_prices_only",
            "current_snapshot_assumption": economics,
            "reason": "USDC economics use future-known current metadata and are sensitivity only",
        }
    return {
        **output,
        "status": "available",
        **economics,
        "reason": None,
    }


def run_scenario(
    opportunities: Iterable[Opportunity],
    books: pd.DataFrame,
    prints: pd.DataFrame,
    specs: dict[str, InstrumentSpec],
    *,
    queue_ahead_fraction: float,
    latency_ms: int,
    order_size_native: float,
    delta_cap_btc: float = DELTA_CAP_BTC,
    native_order_cap: float = NATIVE_ORDER_CAP,
    cancel_request_ms: int = CANCEL_REQUEST_MS,
    cancel_latency_ms: int = CANCEL_LATENCY_MS,
    max_hedge_wait_ms: int = MAX_HEDGE_BOOK_WAIT_MS,
    markout_horizon_ms: int = MARKOUT_HORIZON_MS,
    max_detail_rows: int = MAX_DETAIL_ROWS,
) -> dict[str, Any]:
    if not 0 <= queue_ahead_fraction <= 1:
        raise ValueError("queue_ahead_fraction must be in [0, 1]")
    if latency_ms < 0 or order_size_native <= 0 or delta_cap_btc <= 0 or native_order_cap <= 0:
        raise ValueError("latency must be nonnegative and size/caps positive")
    if order_size_native > native_order_cap + EPSILON:
        return {
            "summary": _empty_scenario_summary("native_order_cap"),
            "modeled_first_leg_fills": [],
            "detail_rows_truncated": 0,
        }

    books_by = {key: group.reset_index(drop=True) for key, group in books.groupby("instrument", sort=False)}
    prints_by = {key: group.reset_index(drop=True) for key, group in prints.groupby("instrument", sort=False)}
    empty_prints = pd.DataFrame(columns=("instrument", "ts_ms", "trade_id", "price", "size", "side"))
    active_until_ms = -1
    inventory_btc = 0.0
    orders = fills = complete = partial = failed = unavailable = cancel_races = 0
    delta_blocks = native_cap_blocks = 0
    details: list[dict[str, Any]] = []
    sizing_verified_fills = 0
    net_pnls: list[float] = []
    max_abs_inventory_btc = 0.0
    btc_conversion_available_for_all_fills = True

    for opportunity in opportunities:
        if opportunity.placed_ms < active_until_ms:
            continue
        first_spec = specs[opportunity.first_instrument]
        second_spec = specs[opportunity.second_instrument]
        sizing_verified = first_spec.sizing_verified_at(opportunity.placed_ms) and second_spec.sizing_verified_at(opportunity.placed_ms)
        sizing_assumption_available = (
            first_spec.btc_per_native_unit is not None and second_spec.btc_per_native_unit is not None
        )
        signed_first_native = _signed_native(opportunity.first_side, order_size_native)
        if sizing_assumption_available:
            projected = inventory_btc + signed_first_native * float(first_spec.btc_per_native_unit)
            if abs(projected) > delta_cap_btc + EPSILON:
                delta_blocks += 1
                continue
        elif order_size_native > native_order_cap + EPSILON:
            native_cap_blocks += 1
            continue

        order = RestingOrder(
            instrument=opportunity.first_instrument,
            side=opportunity.first_side,
            price=opportunity.first_price,
            size_native=order_size_native,
            placed_ms=opportunity.placed_ms,
            cancel_requested_ms=opportunity.placed_ms + cancel_request_ms,
            cancel_effective_ms=opportunity.placed_ms + cancel_request_ms + cancel_latency_ms,
            displayed_size_native=opportunity.displayed_first_size,
            queue_ahead_native=queue_ahead_fraction * opportunity.displayed_first_size,
        )
        orders += 1
        instrument_prints = prints_by.get(order.instrument, empty_prints)
        fill = model_first_leg_fill(order, instrument_prints)
        if fill is None:
            active_until_ms = order.cancel_effective_ms
            continue
        fills += 1
        cancel_races += int(fill.cancel_race)
        if sizing_verified:
            sizing_verified_fills += 1
        if sizing_assumption_available:
            first_delta_btc = signed_first_native * float(first_spec.btc_per_native_unit)
            inventory_btc += first_delta_btc
            hedge_amount_native = abs(first_delta_btc) / float(second_spec.btc_per_native_unit)
        else:
            btc_conversion_available_for_all_fills = False
            first_delta_btc = None
            hedge_amount_native = order_size_native  # Raw-native depth sensitivity only, not a delta hedge claim.

        hedge_books = books_by.get(opportunity.second_instrument, pd.DataFrame(columns=books.columns))
        hedge = execute_hedge(
            fill,
            first_side=opportunity.first_side,
            hedge_books=hedge_books,
            hedge_amount_native=hedge_amount_native,
            latency_ms=latency_ms,
            max_wait_ms=max_hedge_wait_ms,
        )
        if hedge.status == "complete":
            complete += 1
        elif hedge.status == "partial":
            partial += 1
        elif hedge.status == "failed":
            failed += 1
        else:
            unavailable += 1
        if sizing_assumption_available:
            inventory_btc += _signed_native(hedge.side, hedge.depth.executed_native) * float(second_spec.btc_per_native_unit)
            max_abs_inventory_btc = max(max_abs_inventory_btc, abs(inventory_btc))
            residual_btc_assumption: float | None = inventory_btc
        else:
            residual_btc_assumption = None
        residual_btc = inventory_btc if sizing_verified else None

        if hedge.book_ms is None:
            active_until_ms = fill.fill_ms + latency_ms + max_hedge_wait_ms
        else:
            active_until_ms = hedge.book_ms
        first_books = books_by.get(opportunity.first_instrument, pd.DataFrame(columns=books.columns))
        markout = executable_pair_markout(
            opportunity=opportunity,
            first_fill=fill,
            hedge=hedge,
            first_books=first_books,
            second_books=hedge_books,
            first_spec=first_spec,
            second_spec=second_spec,
            hedge_amount_native=hedge_amount_native,
            horizon_ms=markout_horizon_ms,
            max_wait_ms=max_hedge_wait_ms,
        )
        if markout["net_pnl_usdc"] is not None:
            net_pnls.append(float(markout["net_pnl_usdc"]))
        if len(details) < max_detail_rows:
            details.append({
                "signal": asdict(opportunity),
                "first_leg": {
                    "instrument": order.instrument,
                    "side": order.side,
                    "order_size_native": order.size_native,
                    "queue_ahead_native": order.queue_ahead_native,
                    "required_print_volume_native": order.required_print_volume_native,
                    **asdict(fill),
                },
                "hedge": {
                    "instrument": opportunity.second_instrument,
                    **asdict(hedge),
                    "depth": asdict(hedge.depth),
                    "depth_slippage_bps": _adverse_slippage_bps(hedge.depth, hedge.side),
                    "latency_plus_depth_slippage_bps": _latency_slippage_bps(
                        hedge.depth, hedge.side, opportunity.second_bid, opportunity.second_ask,
                    ),
                },
                "sizing": {
                    "point_in_time_verified": sizing_verified,
                    "current_snapshot_assumption_available": sizing_assumption_available and not sizing_verified,
                    "requested_hedge_native": hedge_amount_native,
                    "unhedged_hedge_native": hedge_amount_native - hedge.depth.executed_native,
                    "residual_btc_after": residual_btc,
                    "residual_btc_under_current_snapshot_assumption": residual_btc_assumption,
                    "unverified_native_amounts_are_not_delta_equated": not sizing_assumption_available,
                },
                "executable_pair_markout": markout,
            })

    promotion = "research_only" if sizing_verified_fills == fills and fills > 0 else "diagnostic_only"
    return {
        "summary": {
            "orders_rested": orders,
            "modeled_first_leg_fills": fills,
            "first_leg_fill_rate": None if orders == 0 else fills / orders,
            "cancel_race_fills": cancel_races,
            "hedges_complete": complete,
            "hedges_partial": partial,
            "hedges_failed": failed,
            "hedges_unavailable_book": unavailable,
            "hedge_completion_rate": None if fills == 0 else complete / fills,
            "point_in_time_sizing_verified_fills": sizing_verified_fills,
            "final_residual_inventory_btc": inventory_btc if sizing_verified_fills == fills else None,
            "max_abs_inventory_btc": max_abs_inventory_btc if sizing_verified_fills == fills else None,
            "final_residual_btc_under_current_snapshot_assumption": (
                inventory_btc if btc_conversion_available_for_all_fills else None
            ),
            "max_abs_inventory_btc_under_current_snapshot_assumption": (
                max_abs_inventory_btc if btc_conversion_available_for_all_fills else None
            ),
            "delta_cap_blocks": delta_blocks,
            "delta_cap_interpretation": "verified when sizing is point-in-time; otherwise explicit current-snapshot sensitivity",
            "native_cap_blocks": native_cap_blocks,
            "markouts_with_defensible_pnl": len(net_pnls),
            "mean_net_markout_pnl_usdc": None if not net_pnls else float(np.mean(net_pnls)),
            "promotion_status": promotion,
        },
        "modeled_first_leg_fills": details,
        "detail_rows_truncated": max(0, fills - len(details)),
    }


def _empty_scenario_summary(reason: str) -> dict[str, Any]:
    return {
        "orders_rested": 0,
        "modeled_first_leg_fills": 0,
        "hedges_complete": 0,
        "hedges_partial": 0,
        "hedges_failed": 0,
        "hedges_unavailable_book": 0,
        "promotion_status": "unavailable",
        "unavailable_reason": reason,
    }


def _bounds(frame: pd.DataFrame) -> dict[str, int | None]:
    return {
        "rows": int(len(frame)),
        "first_ms": None if frame.empty else int(frame.ts_ms.min()),
        "last_ms": None if frame.empty else int(frame.ts_ms.max()),
    }


def build_report(
    books: pd.DataFrame,
    prints: pd.DataFrame,
    specs: dict[str, InstrumentSpec],
    metadata_scope: dict[str, Any],
    *,
    queues: Iterable[float] = QUEUE_AHEAD_FRACTIONS,
    latencies_ms: Iterable[int] = LATENCY_MS,
    sizes_native: Iterable[float] = ORDER_SIZES_NATIVE,
) -> dict[str, Any]:
    books = normalize_books(books)
    prints = normalize_prints(prints)
    queue_grid = tuple(float(value) for value in queues)
    latency_grid = tuple(int(value) for value in latencies_ms)
    size_grid = tuple(float(value) for value in sizes_native)
    all_opportunities = build_calendar_opportunities(books, max_opportunities=sys.maxsize)
    opportunities = all_opportunities[:MAX_OPPORTUNITIES]
    scenarios: list[dict[str, Any]] = []
    for queue in queue_grid:
        for latency in latency_grid:
            for size in size_grid:
                scenarios.append({
                    "queue_ahead_fraction": queue,
                    "latency_ms": latency,
                    "order_size_native": size,
                    **run_scenario(
                        opportunities, books, prints, specs,
                        queue_ahead_fraction=queue,
                        latency_ms=latency,
                        order_size_native=size,
                    ),
                })
    all_decisions_before_metadata = bool(
        opportunities and max(item.placed_ms for item in opportunities) < int(metadata_scope["captured_at_ms"])
    )
    total_fills = sum(item["summary"]["modeled_first_leg_fills"] for item in scenarios)
    total_complete = sum(item["summary"]["hedges_complete"] for item in scenarios)
    return {
        "method": {
            "label": "Deribit-only maker-first paired-execution sensitivity; not actual fills or profitability evidence",
            "execution_venue": "Deribit only for both legs; Binance is not read and is neither execution nor hedge venue.",
            "candidate_family": list(CANDIDATE_FAMILY),
            "candidate_signal": "Point-in-time 25SEP26-minus-perpetual executable-mid USDC basis residual versus the strictly prior 60-observation rolling median; rest the less-liquid top-depth leg on the rich/cheap side.",
            "modeled_first_leg_fill_rule": "Only prints strictly later than placement and before cancel effectiveness, on the aggressor side at/crossing the quote, consume queue ahead plus the entire order size.",
            "hedge_rule": "Cross the second Deribit leg using depth VWAP from the first snapshot strictly after fill time plus configured latency; do not skip the first snapshot; expose insufficient depth as partial or failed.",
            "cancel_race_rule": "Cancel requested after 9900 ms and effective after a 100 ms sensitivity latency; qualifying fills in that interval are labeled cancel races.",
            "one_active_pair": True,
            "queue_ahead_fractions": list(queue_grid),
            "latency_grid_ms": list(latency_grid),
            "order_sizes_native": list(size_grid),
            "decision_cadence_ms": DECISION_CADENCE_MS,
            "opportunity_replay_cap": MAX_OPPORTUNITIES,
            "signal_threshold_bps": SIGNAL_THRESHOLD_BPS,
            "max_decision_book_age_ms": MAX_DECISION_BOOK_AGE_MS,
            "max_hedge_book_wait_ms": MAX_HEDGE_BOOK_WAIT_MS,
            "markout_horizon_ms": MARKOUT_HORIZON_MS,
            "delta_cap_btc": DELTA_CAP_BTC,
            "delta_cap_policy": "Use point-in-time sizing when known. Before the metadata snapshot, apply its amount_unit only as an explicit current-snapshot sensitivity and never as historical truth.",
            "native_order_cap_without_any_conversion": NATIVE_ORDER_CAP,
            "fees": "Executable price/slippage markouts do not require multiplier conversion. USDC fees and PnL are primary only with point-in-time sizing/fees; future-known current rates appear solely in a nested sensitivity field.",
            "multiplier_policy": "Never use contract_size as a BTC conversion. amount_unit=BTC supplies 1 native order-amount unit = 1 BTC, but before snapshot capture it is explicitly labeled a current-snapshot sensitivity.",
            "metadata_scope": metadata_scope,
        },
        "coverage": {
            "books": {key: _bounds(books[books.instrument.eq(key)]) for key in CANDIDATE_FAMILY},
            "prints": {key: _bounds(prints[prints.instrument.eq(key)]) for key in CANDIDATE_FAMILY},
            "eligible_basis_opportunities": len(all_opportunities),
            "replayed_opportunities": len(opportunities),
            "opportunities_truncated": len(all_opportunities) > len(opportunities),
            "first_replayed_opportunity_ms": None if not opportunities else opportunities[0].placed_ms,
            "last_replayed_opportunity_ms": None if not opportunities else opportunities[-1].placed_ms,
            "all_replayed_opportunities_precede_current_metadata_snapshot": all_decisions_before_metadata,
        },
        "summary": {
            "scenario_count": len(scenarios),
            "matrix_dimensions": {
                "queue": len(queue_grid), "latency": len(latency_grid), "size": len(size_grid),
            },
            "total_modeled_first_leg_fills_across_sensitivities": total_fills,
            "total_complete_hedges_across_sensitivities": total_complete,
            "promotion_status": "diagnostic_only" if all_decisions_before_metadata else "research_only_not_promoted",
            "promotion_reasons": [
                "Current sizing/fee metadata was captured after the replay opportunities and is not backfilled historically."
                if all_decisions_before_metadata else "Modeled queue fills are not actual executions.",
                "Queue position, acknowledgements, matching priority, hidden liquidity, and actual cancel latency are unobserved.",
                "No scenario is profitability evidence or production-ready.",
            ],
            "diagnostic_signal_evidence_is_separate_from_trade_pnl": True,
        },
        "scenarios": scenarios,
        "limitations": [
            "The first-leg fill is a deterministic queue sensitivity, not a claim that an order received a fill.",
            "Trade side is treated as aggressor side as stored by the Deribit feed; queue cancellations, hidden size, priority, rejects, self-trades, and acknowledgements are unavailable.",
            "The first post-latency book is observable full depth, but websocket receipt time is not an order round-trip or guaranteed executable state.",
            "Current official instrument metadata is snapshot-scoped. Earlier scenarios keep primary BTC delta, USDC fee cost, residual BTC, and PnL unavailable; any converted values are nested and labeled as future-known current-snapshot sensitivities.",
            "Without even a snapshot conversion, equal numeric native amounts are only a depth sensitivity and explicitly are not asserted to be delta-equivalent.",
            "Partial or failed hedges remain residual inventory. Executable unwind VWAPs and price markouts require sufficient later depth; primary PnL additionally requires point-in-time sizing and fees.",
            "For deterministic runtime and readable output, every matrix cell replays the earliest configured opportunity cap; coverage reports the full eligible count and whether truncation occurred.",
            "Signal residuals are diagnostic and sampled from one USDC dated-future/perpetual basis family; they are not independent evidence of post-cost predictiveness.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()
    books, prints = fetch_inputs()
    specs, metadata_scope = load_point_in_time_specs()
    report = build_report(books, prints, specs, metadata_scope)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "out": str(args.out),
        "scenarios": report["summary"]["scenario_count"],
        "opportunities": report["coverage"]["replayed_opportunities"],
        "modeled_first_leg_fills": report["summary"]["total_modeled_first_leg_fills_across_sensitivities"],
        "promotion_status": report["summary"]["promotion_status"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
