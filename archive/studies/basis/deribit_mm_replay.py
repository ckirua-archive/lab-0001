#!/usr/bin/env python3
"""Conservative Deribit-only BTC_USDC passive-quote sensitivity replay.

A reported fill is a deterministic *modeled fill*: later Deribit trade prints
must consume configured displayed queue ahead plus the quoted size.  This is not
an execution backtest and does not claim an actual order fill.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

INSTRUMENT = "spot:BTC_USDC"
DECISION_CADENCE_MS = 1_000
CANCEL_REPRICE_MS = 2_000
MAX_BOOK_AGE_MS = 1_000
MAX_MARKOUT_BOOK_AGE_MS = 2_000
ORDER_SIZE_BTC = 0.001
INVENTORY_CAP_BTC = 0.002
MARKOUT_HORIZONS_SECONDS = (1, 5, 10, 30)
QUEUE_AHEAD_FRACTIONS = (0.0, 0.5)


@dataclass
class RestingQuote:
    side: str
    price: float
    displayed_size: float
    placed_ms: int
    expires_ms: int
    queue_ahead_btc: float
    required_print_volume_btc: float
    consumed_print_volume_btc: float = 0.0


@dataclass(frozen=True)
class ModeledFill:
    side: str
    fill_ms: int
    price: float
    size_btc: float
    queue_ahead_btc: float
    cumulative_print_volume_btc: float
    inventory_before_btc: float
    inventory_after_btc: float
    immediate_executable_unwind_bps: float | None
    markouts: dict[str, dict[str, float | None]]


def load_research_module() -> Any:
    """Load the existing shared data-access layer without changing it."""
    path = Path(__file__).with_name("deribit_btc_basis_research.py")
    spec = importlib.util.spec_from_file_location("_deribit_basis_research", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load shared data layer at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def fetch_replay_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read raw Deribit BTC_USDC top-of-book snapshots and trade prints."""
    research = load_research_module()
    snapshots_sql = f"""
    SELECT
        received_at_ms AS ts_ms,
        toFloat64OrZero(JSONExtractString(JSONExtractArrayRaw(bids_json)[1], 'price')) AS bid,
        toFloat64OrZero(JSONExtractString(JSONExtractArrayRaw(bids_json)[1], 'size')) AS bid_size,
        toFloat64OrZero(JSONExtractString(JSONExtractArrayRaw(asks_json)[1], 'price')) AS ask,
        toFloat64OrZero(JSONExtractString(JSONExtractArrayRaw(asks_json)[1], 'size')) AS ask_size
    FROM deribit_btc.book_snapshots
    WHERE instrument_key = '{INSTRUMENT}'
      AND toFloat64OrZero(JSONExtractString(JSONExtractArrayRaw(bids_json)[1], 'price')) > 0
      AND toFloat64OrZero(JSONExtractString(JSONExtractArrayRaw(bids_json)[1], 'size')) > 0
      AND toFloat64OrZero(JSONExtractString(JSONExtractArrayRaw(asks_json)[1], 'price')) > 0
      AND toFloat64OrZero(JSONExtractString(JSONExtractArrayRaw(asks_json)[1], 'size')) > 0
    ORDER BY received_at_ms
    """
    prints_sql = f"""
    SELECT received_at_ms AS ts_ms, toFloat64(price) AS price, toFloat64(size) AS size, side
    FROM deribit_btc.trades
    WHERE instrument_key = '{INSTRUMENT}'
      AND toFloat64(price) > 0 AND toFloat64(size) > 0
    ORDER BY received_at_ms, trade_id
    """
    snapshots = pd.DataFrame(research.ch(snapshots_sql))
    prints = pd.DataFrame(research.ch(prints_sql))
    return normalize_snapshots(snapshots), normalize_prints(prints)


def normalize_snapshots(snapshots: pd.DataFrame) -> pd.DataFrame:
    required = ("ts_ms", "bid", "bid_size", "ask", "ask_size")
    missing = set(required).difference(snapshots.columns)
    if missing:
        raise ValueError(f"snapshot columns missing: {sorted(missing)}")
    frame = snapshots.loc[:, required].copy()
    for column in required:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame = frame[(frame.bid > 0) & (frame.ask > 0) & (frame.bid_size > 0) & (frame.ask_size > 0)]
    return frame.sort_values("ts_ms", kind="stable").drop_duplicates("ts_ms", keep="last").reset_index(drop=True)


def normalize_prints(prints: pd.DataFrame) -> pd.DataFrame:
    required = ("ts_ms", "price", "size", "side")
    missing = set(required).difference(prints.columns)
    if missing:
        raise ValueError(f"print columns missing: {sorted(missing)}")
    frame = prints.loc[:, required].copy()
    for column in ("ts_ms", "price", "size"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame["side"] = frame["side"].astype(str).str.lower()
    frame = frame[(frame.price > 0) & (frame.size > 0) & frame.side.isin(("buy", "sell"))]
    return frame.sort_values("ts_ms", kind="stable").reset_index(drop=True)


def print_crosses_quote(quote: RestingQuote, print_event: pd.Series | dict[str, Any]) -> bool:
    """Whether an aggressive Deribit print touches or crosses this passive quote."""
    side = str(print_event["side"]).lower()
    price = float(print_event["price"])
    if quote.side == "bid":
        return side == "sell" and price <= quote.price
    return side == "buy" and price >= quote.price


def is_fill_eligible(quote: RestingQuote, print_event: pd.Series | dict[str, Any]) -> bool:
    """Reject earlier/simultaneous/expired prints before applying the fill rule."""
    print_ms = int(print_event["ts_ms"])
    return quote.placed_ms < print_ms < quote.expires_ms and print_crosses_quote(quote, print_event)


def executable_book_at(snapshots: pd.DataFrame, ts_ms: int, *, max_age_ms: int) -> pd.Series | None:
    """Return only the last snapshot observable at ``ts_ms`` within the age gate."""
    index = int(np.searchsorted(snapshots.ts_ms.to_numpy(dtype=np.int64), ts_ms, side="right")) - 1
    if index < 0:
        return None
    row = snapshots.iloc[index]
    return row if ts_ms - int(row.ts_ms) <= max_age_ms else None


def executable_book_after(snapshots: pd.DataFrame, ts_ms: int, *, max_age_ms: int) -> pd.Series | None:
    """Return the first sufficiently fresh snapshot strictly after ``ts_ms``."""
    index = int(np.searchsorted(snapshots.ts_ms.to_numpy(dtype=np.int64), ts_ms, side="right"))
    if index >= len(snapshots):
        return None
    row = snapshots.iloc[index]
    return row if int(row.ts_ms) - ts_ms <= max_age_ms else None


def quote_for_side(side: str, book: pd.Series, placed_ms: int, *, queue_ahead_fraction: float,
                   order_size_btc: float, cancel_reprice_ms: int) -> RestingQuote:
    price_column, size_column = ("bid", "bid_size") if side == "bid" else ("ask", "ask_size")
    displayed_size = float(book[size_column])
    queue_ahead = queue_ahead_fraction * displayed_size
    return RestingQuote(
        side=side,
        price=float(book[price_column]),
        displayed_size=displayed_size,
        placed_ms=placed_ms,
        expires_ms=placed_ms + cancel_reprice_ms,
        queue_ahead_btc=queue_ahead,
        required_print_volume_btc=queue_ahead + order_size_btc,
    )


def fill_markouts(fill_side: str, fill_price: float, fill_ms: int, snapshots: pd.DataFrame,
                  *, order_size_btc: float, horizons_seconds: Iterable[int], max_book_age_ms: int) -> tuple[float | None, dict[str, dict[str, float | None]]]:
    """Value a filled inventory only at later executable Deribit opposite quotes."""
    sign = 1.0 if fill_side == "bid" else -1.0
    unwind_size_column = "bid_size" if fill_side == "bid" else "ask_size"

    def executable_unwind_book_after(ts_ms: int) -> pd.Series | None:
        book = executable_book_after(snapshots, ts_ms, max_age_ms=max_book_age_ms)
        if book is None or float(book[unwind_size_column]) + 1e-15 < order_size_btc:
            return None
        return book

    def unwind_bps(book: pd.Series | None) -> float | None:
        if book is None:
            return None
        unwind = float(book.bid) if fill_side == "bid" else float(book.ask)
        return sign * (unwind - fill_price) / fill_price * 10_000

    immediate = unwind_bps(executable_unwind_book_after(fill_ms))
    output: dict[str, dict[str, float | None]] = {}
    for horizon in horizons_seconds:
        book = executable_unwind_book_after(fill_ms + horizon * 1_000)
        markout = unwind_bps(book)
        realized_proxy = None if markout is None or immediate is None else markout - immediate
        output[str(horizon)] = {
            "executable_unwind_price": None if book is None else float(book.bid if fill_side == "bid" else book.ask),
            "executable_markout_bps": markout,
            "realized_spread_proxy_bps": realized_proxy,
            "adverse_selection_bps": None if realized_proxy is None else -realized_proxy,
            "executable_pnl_usdc": None if markout is None else markout / 10_000 * fill_price * order_size_btc,
        }
    return immediate, output


def replay(snapshots: pd.DataFrame, prints: pd.DataFrame, *, queue_ahead_fraction: float,
           decision_cadence_ms: int = DECISION_CADENCE_MS, cancel_reprice_ms: int = CANCEL_REPRICE_MS,
           max_book_age_ms: int = MAX_BOOK_AGE_MS, max_markout_book_age_ms: int = MAX_MARKOUT_BOOK_AGE_MS,
           order_size_btc: float = ORDER_SIZE_BTC, inventory_cap_btc: float = INVENTORY_CAP_BTC,
           horizons_seconds: Iterable[int] = MARKOUT_HORIZONS_SECONDS) -> dict[str, Any]:
    """Replay one active passive quote per side using only event-time information."""
    if not 0 <= queue_ahead_fraction <= 1:
        raise ValueError("queue_ahead_fraction must be between zero and one")
    if order_size_btc <= 0 or inventory_cap_btc < order_size_btc:
        raise ValueError("order size must be positive and no greater than inventory cap")
    if decision_cadence_ms <= 0 or cancel_reprice_ms <= 0:
        raise ValueError("decision and cancel/reprice cadences must be positive")
    configured_horizons = tuple(horizons_seconds)
    books = normalize_snapshots(snapshots)
    tape = normalize_prints(prints)
    if books.empty:
        return {"fills": [], "summary": {"modeled_fills": 0, "final_inventory_btc": 0.0, "mean_executable_markout_bps": {str(horizon): None for horizon in configured_horizons}}, "diagnostics": {"decision_times": 0, "fresh_decisions": 0, "stale_decisions": 0, "quotes_placed": {"bid": 0, "ask": 0}, "quotes_cancelled": {"bid": 0, "ask": 0}}}

    start_ms = int(math.ceil(int(books.ts_ms.iloc[0]) / decision_cadence_ms) * decision_cadence_ms)
    end_ms = int(books.ts_ms.iloc[-1])
    decision_times = range(start_ms, end_ms + 1, decision_cadence_ms)
    print_rows = tape.to_dict("records")
    print_index = 0
    active: dict[str, RestingQuote | None] = {"bid": None, "ask": None}
    inventory = 0.0
    fills: list[ModeledFill] = []
    quote_count = {"bid": 0, "ask": 0}
    cancel_count = {"bid": 0, "ask": 0}
    fresh_decisions = 0
    stale_decisions = 0

    def process_print(event: dict[str, Any]) -> None:
        nonlocal inventory
        event_ms = int(event["ts_ms"])
        for side in ("bid", "ask"):
            quote = active[side]
            if quote is None or not is_fill_eligible(quote, event):
                continue
            quote.consumed_print_volume_btc += float(event["size"])
            if quote.consumed_print_volume_btc + 1e-15 < quote.required_print_volume_btc:
                continue
            inventory_before = inventory
            inventory += order_size_btc if side == "bid" else -order_size_btc
            immediate, markouts = fill_markouts(side, quote.price, event_ms, books, order_size_btc=order_size_btc,
                                                horizons_seconds=configured_horizons, max_book_age_ms=max_markout_book_age_ms)
            fills.append(ModeledFill(side, event_ms, quote.price, order_size_btc, quote.queue_ahead_btc,
                                     quote.consumed_print_volume_btc, inventory_before, inventory, immediate, markouts))
            active[side] = None

    for decision_ms in decision_times:
        while print_index < len(print_rows) and int(print_rows[print_index]["ts_ms"]) <= decision_ms:
            process_print(print_rows[print_index])
            print_index += 1
        book = executable_book_at(books, decision_ms, max_age_ms=max_book_age_ms)
        if book is None:
            stale_decisions += 1
            continue
        fresh_decisions += 1
        for side in ("bid", "ask"):
            quote = active[side]
            if quote is not None and quote.expires_ms <= decision_ms:
                active[side] = None
                cancel_count[side] += 1
            if active[side] is not None:
                continue
            inventory_after_fill = inventory + (order_size_btc if side == "bid" else -order_size_btc)
            if -inventory_cap_btc - 1e-15 <= inventory_after_fill <= inventory_cap_btc + 1e-15:
                active[side] = quote_for_side(side, book, decision_ms, queue_ahead_fraction=queue_ahead_fraction,
                                              order_size_btc=order_size_btc, cancel_reprice_ms=cancel_reprice_ms)
                quote_count[side] += 1

    while print_index < len(print_rows) and int(print_rows[print_index]["ts_ms"]) <= end_ms:
        process_print(print_rows[print_index])
        print_index += 1

    fill_rows = [asdict(fill) for fill in fills]
    markout_values = {
        str(h): [fill.markouts[str(h)]["executable_markout_bps"] for fill in fills if fill.markouts[str(h)]["executable_markout_bps"] is not None]
        for h in configured_horizons
    }
    return {
        "fills": fill_rows,
        "summary": {
            "modeled_fills": len(fills),
            "modeled_buy_fills": sum(fill.side == "bid" for fill in fills),
            "modeled_sell_fills": sum(fill.side == "ask" for fill in fills),
            "final_inventory_btc": inventory,
            "max_abs_inventory_btc": max((abs(fill.inventory_after_btc) for fill in fills), default=0.0),
            "mean_executable_markout_bps": {h: (float(np.mean(values)) if values else None) for h, values in markout_values.items()},
        },
        "diagnostics": {
            "decision_times": fresh_decisions + stale_decisions,
            "fresh_decisions": fresh_decisions,
            "stale_decisions": stale_decisions,
            "unprocessed_prints_after_last_book": len(print_rows) - print_index,
            "quotes_placed": quote_count,
            "quotes_cancelled": cancel_count,
        },
    }


def coverage(snapshots: pd.DataFrame, prints: pd.DataFrame) -> dict[str, Any]:
    def bounds(frame: pd.DataFrame) -> dict[str, int | None]:
        return {"rows": int(len(frame)), "first_ms": None if frame.empty else int(frame.ts_ms.min()), "last_ms": None if frame.empty else int(frame.ts_ms.max())}
    return {"instrument": INSTRUMENT, "book_snapshots": bounds(snapshots), "trade_prints": bounds(prints)}


def build_report(snapshots: pd.DataFrame, prints: pd.DataFrame,
                 queue_ahead_fractions: Iterable[float] = QUEUE_AHEAD_FRACTIONS) -> dict[str, Any]:
    books = normalize_snapshots(snapshots)
    tape = normalize_prints(prints)
    scenarios = []
    for fraction in queue_ahead_fractions:
        result = replay(books, tape, queue_ahead_fraction=float(fraction))
        scenarios.append({"queue_ahead_fraction": float(fraction), **result})
    return {
        "method": {
            "label": "Deribit-only passive quoting sensitivity replay; not an actual execution backtest",
            "instrument": INSTRUMENT,
            "decision_rule": "At each one-second decision time, use only the latest already-received Deribit book snapshot within the freshness gate; quote its displayed best bid and best ask.",
            "modeled_fill_rule": "A later (strictly later than placement and before cancel) Deribit sell print at/below a bid, or buy print at/above an ask, cumulatively consumes queue_ahead_fraction * displayed top size plus quoted size. This is a conservative sensitivity rule, not a claim of a fill.",
            "execution_venue": "Deribit only; Binance is neither read nor modeled as an execution or hedge venue.",
            "decision_cadence_ms": DECISION_CADENCE_MS,
            "cancel_reprice_ms": CANCEL_REPRICE_MS,
            "max_book_age_ms": MAX_BOOK_AGE_MS,
            "max_markout_book_age_ms": MAX_MARKOUT_BOOK_AGE_MS,
            "order_size_btc": ORDER_SIZE_BTC,
            "inventory_cap_btc": INVENTORY_CAP_BTC,
            "markout_horizons_seconds": list(MARKOUT_HORIZONS_SECONDS),
            "one_active_quote_per_side": True,
        },
        "coverage": coverage(books, tape),
        "summary": {"scenarios": len(scenarios), "queue_ahead_fractions": [scenario["queue_ahead_fraction"] for scenario in scenarios], "all_results_are_modeled_sensitivity_fills": True},
        "limitations": [
            "Trade prints do not identify queue position, hidden liquidity, order cancellations, matching priority, latency, or whether the observed print traded against this model's quote.",
            "Displayed top-of-book size is only a queue-ahead proxy; the configured fraction is intentionally a sensitivity parameter, not a calibrated fill probability.",
            "Quotes are modeled at displayed top prices and markouts use later Deribit executable opposite BBOs, but fees, order acknowledgements, partial fills, rejects, and self-trade prevention are not modeled.",
            "Inventory is unhedged and is not converted into realized strategy PnL; no Binance order, hedge, or executable price is assumed.",
        ],
        "scenarios": scenarios,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("basis/out/deribit_mm_replay.json"))
    parser.add_argument("--queue-ahead-fractions", type=float, nargs="+", default=list(QUEUE_AHEAD_FRACTIONS))
    args = parser.parse_args()
    snapshots, prints = fetch_replay_inputs()
    report = build_report(snapshots, prints, args.queue_ahead_fractions)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
