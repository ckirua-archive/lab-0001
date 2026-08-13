"""Deterministic aggregate-trade-through market-maker simulation.

This module deliberately models only a conservative trade-through proxy. It
has no best bid/ask, queue, order-book, latency, or maker-fill information, so
its output must not be interpreted as realized execution quality.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from typing import Final

import polars as pl

UTC_DATETIME: Final = pl.Datetime("us", time_zone="UTC")
QUOTE_INTERVAL: Final = timedelta(minutes=1)
TRADE_COLUMNS: Final = ("symbol", "ts", "price", "quantity")
DECISION_SCHEMA: Final[dict[str, pl.DataType]] = {
    "symbol": pl.String,
    "ts": UTC_DATETIME,
    "bid_offset": pl.Float64,
    "ask_offset": pl.Float64,
}
LEDGER_SCHEMA: Final[dict[str, pl.DataType]] = {
    "symbol": pl.String,
    "ts": UTC_DATETIME,
    "interval_end": UTC_DATETIME,
    "fair_price": pl.Float64,
    "bid_price": pl.Float64,
    "ask_price": pl.Float64,
    "bid_filled": pl.Boolean,
    "ask_filled": pl.Boolean,
    "bid_fill_ts": UTC_DATETIME,
    "ask_fill_ts": UTC_DATETIME,
    "bid_fill_price": pl.Float64,
    "ask_fill_price": pl.Float64,
    "bid_fill_quantity": pl.Float64,
    "ask_fill_quantity": pl.Float64,
    "bid_maker_fee": pl.Float64,
    "ask_maker_fee": pl.Float64,
    "inventory_before": pl.Float64,
    "cash_before": pl.Float64,
    "inventory_after_fills": pl.Float64,
    "cash_after_fills": pl.Float64,
    "terminal_close_side": pl.String,
    "terminal_close_quantity": pl.Float64,
    "terminal_close_price": pl.Float64,
    "terminal_taker_cost": pl.Float64,
    "inventory_after": pl.Float64,
    "cash_after": pl.Float64,
}
LIMITATIONS: Final = (
    "Simulated proxy result only. Aggregate trades can show a trade-through, "
    "not a maker fill, queue priority, latency, BBO, or execution quality."
)


@dataclass(frozen=True, slots=True)
class MmSimulationConfig:
    """Fixed economic assumptions for one simulation run.

    Rates are fractional notional costs. ``quote_size`` is the quantity assumed
    for each inferred side fill; aggregate-trade quantity is intentionally not
    treated as available queue liquidity.
    """

    maker_fee_rate: float
    terminal_taker_cost_rate: float
    max_inventory: float
    quote_size: float = 1.0


@dataclass(frozen=True, slots=True)
class MmSimulationResult:
    """Auditable interval ledger and aggregate simulated-proxy accounting."""

    ledger: pl.DataFrame
    summary: dict[str, object]


def _require_utc_datetime(frame: pl.DataFrame, column: str, name: str) -> None:
    dtype = frame.schema[column]
    if not isinstance(dtype, pl.datatypes.Datetime) or dtype.time_zone != "UTC":
        raise ValueError(f"{name}[{column!r}] must be a UTC Datetime column")


def _validate_frame_type(frame: object, name: str) -> pl.DataFrame:
    if not isinstance(frame, pl.DataFrame):
        raise TypeError(f"{name} must be a polars.DataFrame")
    return frame


def _validate_single_symbol(frame: pl.DataFrame, name: str) -> str:
    if frame.height == 0:
        raise ValueError(f"{name} must not be empty")
    if frame.schema["symbol"] != pl.String:
        raise ValueError(f"{name}['symbol'] must have dtype String")
    if frame.get_column("symbol").null_count():
        raise ValueError(f"{name}['symbol'] must not contain null values")
    values = frame.get_column("symbol").unique().to_list()
    if len(values) != 1 or not isinstance(values[0], str) or not values[0]:
        raise ValueError(f"{name} must contain one non-empty symbol")
    return values[0]


def _validate_sorted_timestamps(frame: pl.DataFrame, name: str) -> None:
    timestamps = frame.get_column("ts")
    if timestamps.null_count():
        raise ValueError(f"{name}['ts'] must not contain null values")
    if not timestamps.is_sorted():
        raise ValueError(f"{name} must be sorted ascending by ts")


def _finite_positive(value: object, label: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not isfinite(value):
        raise ValueError(f"{label} must be finite")
    numeric = float(value)
    if numeric <= 0.0:
        raise ValueError(f"{label} must be positive")
    return numeric


def _finite_rate(value: object, label: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not isfinite(value):
        raise ValueError(f"{label} must be finite")
    numeric = float(value)
    if not 0.0 <= numeric < 1.0:
        raise ValueError(f"{label} must be in [0, 1)")
    return numeric


def _validate_config(config: object) -> MmSimulationConfig:
    if not isinstance(config, MmSimulationConfig):
        raise TypeError("config must be an MmSimulationConfig")
    _finite_rate(config.maker_fee_rate, "maker_fee_rate")
    _finite_rate(config.terminal_taker_cost_rate, "terminal_taker_cost_rate")
    _finite_positive(config.max_inventory, "max_inventory")
    _finite_positive(config.quote_size, "quote_size")
    return config


def _validate_trades(trades: object) -> tuple[pl.DataFrame, str]:
    frame = _validate_frame_type(trades, "trades")
    missing = [column for column in TRADE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError("trades must contain columns: " + ", ".join(TRADE_COLUMNS))
    symbol = _validate_single_symbol(frame, "trades")
    _require_utc_datetime(frame, "ts", "trades")
    for column in ("price", "quantity"):
        if frame.schema[column] != pl.Float64:
            raise ValueError(f"trades[{column!r}] must have dtype Float64")
        invalid = frame.select(
            (
                pl.col(column).is_null()
                | ~pl.col(column).is_finite()
                | (pl.col(column) <= 0.0)
            ).any()
        ).item()
        if invalid:
            raise ValueError(f"trades[{column!r}] must contain finite positive values")
    _validate_sorted_timestamps(frame, "trades")
    return frame, symbol


def _validate_decisions(decisions: object, symbol: str) -> tuple[pl.DataFrame, list[datetime]]:
    frame = _validate_frame_type(decisions, "decisions")
    if set(frame.columns) != set(DECISION_SCHEMA) or len(frame.columns) != len(DECISION_SCHEMA):
        raise ValueError("decisions must contain exactly: " + ", ".join(DECISION_SCHEMA))
    for column, dtype in DECISION_SCHEMA.items():
        if frame.schema[column] != dtype:
            raise ValueError(
                f"decisions[{column!r}] must have dtype {dtype}; received {frame.schema[column]}"
            )
    decision_symbol = _validate_single_symbol(frame, "decisions")
    if decision_symbol != symbol:
        raise ValueError("trades and decisions must have the same symbol")
    _validate_sorted_timestamps(frame, "decisions")
    timestamps = frame.get_column("ts").to_list()
    if any(later == earlier for earlier, later in zip(timestamps, timestamps[1:])):
        raise ValueError("decisions must not contain duplicate timestamps")
    if any(later - earlier != QUOTE_INTERVAL for earlier, later in zip(timestamps, timestamps[1:])):
        raise ValueError("decisions must be consecutive one-minute intervals")
    for column in ("bid_offset", "ask_offset"):
        values = frame.get_column(column).to_list()
        if any(value is None or not isfinite(value) or not 0.0 <= value < 1.0 for value in values):
            raise ValueError(f"decisions[{column!r}] must contain finite offsets in [0, 1)")
    return frame, timestamps


def _ledger_frame(rows: list[dict[str, object]]) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame(schema=LEDGER_SCHEMA)
    return pl.DataFrame(rows, schema=LEDGER_SCHEMA, strict=True)


def _interval_candidates(
    trades: pl.DataFrame, decisions: pl.DataFrame
) -> list[dict[str, object]]:
    """Vectorize tape-to-quote matching while leaving accounting sequential."""

    fair_trades = trades.select(
        pl.col("ts").alias("fair_trade_ts"), pl.col("price").alias("fair_price")
    )
    fair_quotes = (
        decisions.with_row_index("decision_index")
        .join_asof(
            fair_trades,
            left_on="ts",
            right_on="fair_trade_ts",
            strategy="backward",
            allow_exact_matches=False,
        )
        .select("decision_index", "ts", "bid_offset", "ask_offset", "fair_price")
    )
    quote_rows: list[dict[str, object]] = []
    for quote in fair_quotes.iter_rows(named=True):
        fair_price = quote["fair_price"]
        bid_price = (
            None
            if fair_price is None
            else float(fair_price) * (1.0 - float(quote["bid_offset"]))
        )
        ask_price = (
            None
            if fair_price is None
            else float(fair_price) * (1.0 + float(quote["ask_offset"]))
        )
        quote_rows.append(
            {
                "decision_index": quote["decision_index"],
                "ts": quote["ts"],
                "interval_end": quote["ts"] + QUOTE_INTERVAL,
                "bid_offset": quote["bid_offset"],
                "ask_offset": quote["ask_offset"],
                "fair_price": fair_price,
                "bid_price": bid_price,
                "ask_price": ask_price,
            }
        )
    quotes = pl.DataFrame(
        quote_rows,
        schema={
            "decision_index": pl.UInt32,
            "ts": UTC_DATETIME,
            "interval_end": UTC_DATETIME,
            "bid_offset": pl.Float64,
            "ask_offset": pl.Float64,
            "fair_price": pl.Float64,
            "bid_price": pl.Float64,
            "ask_price": pl.Float64,
        },
        strict=True,
    )
    tape = trades.select("ts", "price").with_row_index("trade_index")
    eligible = (
        tape.join_asof(
            quotes.select(
                "decision_index",
                pl.col("ts").alias("decision_ts"),
                "interval_end",
                "bid_price",
                "ask_price",
            ),
            left_on="ts",
            right_on="decision_ts",
            strategy="backward",
        )
        .filter(
            (pl.col("ts") > pl.col("decision_ts"))
            & (pl.col("ts") < pl.col("interval_end"))
            & pl.col("bid_price").is_not_null()
        )
        .select("decision_index", "trade_index", "ts", "price", "bid_price", "ask_price")
    )
    bid_match = pl.col("price") <= pl.col("bid_price")
    ask_match = pl.col("price") >= pl.col("ask_price")
    firsts = eligible.group_by("decision_index").agg(
        pl.col("trade_index").filter(bid_match).min().alias("bid_candidate_index"),
        pl.col("ts").filter(bid_match).min().alias("bid_candidate_ts"),
        pl.col("trade_index").filter(ask_match).min().alias("ask_candidate_index"),
        pl.col("ts").filter(ask_match).min().alias("ask_candidate_ts"),
    )
    retries = eligible.join(firsts, on="decision_index", how="left").group_by(
        "decision_index"
    ).agg(
        pl.col("trade_index")
        .filter(bid_match & (pl.col("trade_index") > pl.col("ask_candidate_index")))
        .min()
        .alias("bid_retry_index"),
        pl.col("ts")
        .filter(bid_match & (pl.col("trade_index") > pl.col("ask_candidate_index")))
        .min()
        .alias("bid_retry_ts"),
        pl.col("trade_index")
        .filter(ask_match & (pl.col("trade_index") > pl.col("bid_candidate_index")))
        .min()
        .alias("ask_retry_index"),
        pl.col("ts")
        .filter(ask_match & (pl.col("trade_index") > pl.col("bid_candidate_index")))
        .min()
        .alias("ask_retry_ts"),
    )
    return list(
        quotes.join(firsts, on="decision_index", how="left")
        .join(retries, on="decision_index", how="left")
        .sort("decision_index")
        .iter_rows(named=True)
    )


def simulate_mm(
    trades: pl.DataFrame, decisions: pl.DataFrame, config: MmSimulationConfig
) -> MmSimulationResult:
    """Simulate one-minute trade-through quotes without using future prices.

    Fair for a decision is the latest trade with ``trade.ts < decision.ts``.
    A quote is active on ``(decision.ts, decision.ts + 1 minute)``: boundary
    trades are excluded so neither fair nor fill inference can use information
    concurrent with the decision or a subsequent decision. The first later
    trade through each side produces at most one inferred fill, subject to the
    inventory cap. Fills transact at the posted quote, not at the tape price.
    """

    clean_config = _validate_config(config)
    trade_frame, symbol = _validate_trades(trades)
    decision_frame, _ = _validate_decisions(decisions, symbol)
    decision_rows = _interval_candidates(trade_frame, decision_frame)

    maker_fee_rate = float(clean_config.maker_fee_rate)
    terminal_rate = float(clean_config.terminal_taker_cost_rate)
    max_inventory = float(clean_config.max_inventory)
    quote_size = float(clean_config.quote_size)
    inventory = 0.0
    cash = 0.0
    rows: list[dict[str, object]] = []
    maker_fees = 0.0
    bid_fills = 0
    ask_fills = 0

    for decision in decision_rows:
        decision_ts = decision["ts"]
        interval_end = decision["interval_end"]
        fair_price = (
            None if decision["fair_price"] is None else float(decision["fair_price"])
        )
        bid_price = None if fair_price is None else float(decision["bid_price"])
        ask_price = None if fair_price is None else float(decision["ask_price"])
        inventory_before = inventory
        cash_before = cash
        bid_filled = False
        ask_filled = False
        bid_fill_ts: datetime | None = None
        ask_fill_ts: datetime | None = None
        bid_fee = 0.0
        ask_fee = 0.0
        candidates: dict[str, tuple[int, datetime] | None] = {
            "bid": (
                None
                if decision["bid_candidate_index"] is None
                else (
                    int(decision["bid_candidate_index"]),
                    decision["bid_candidate_ts"],
                )
            ),
            "ask": (
                None
                if decision["ask_candidate_index"] is None
                else (
                    int(decision["ask_candidate_index"]),
                    decision["ask_candidate_ts"],
                )
            ),
        }
        retries: dict[str, tuple[int, datetime] | None] = {
            "bid": (
                None
                if decision["bid_retry_index"] is None
                else (int(decision["bid_retry_index"]), decision["bid_retry_ts"])
            ),
            "ask": (
                None
                if decision["ask_retry_index"] is None
                else (int(decision["ask_retry_index"]), decision["ask_retry_ts"])
            ),
        }

        # Process only candidate trade-throughs in tape order.  A blocked side
        # can retry only after a later opposite-side fill changes inventory.
        while candidates["bid"] is not None or candidates["ask"] is not None:
            bid_candidate = candidates["bid"]
            ask_candidate = candidates["ask"]
            if ask_candidate is None or (
                bid_candidate is not None
                and (bid_candidate[0], 0) <= (ask_candidate[0], 1)
            ):
                side = "bid"
                candidate = bid_candidate
            else:
                side = "ask"
                candidate = ask_candidate
            assert candidate is not None
            candidates[side] = None

            filled = False
            if side == "bid" and inventory + quote_size <= max_inventory:
                bid_filled = True
                bid_fill_ts = candidate[1]
                bid_fee = bid_price * quote_size * maker_fee_rate
                cash -= bid_price * quote_size + bid_fee
                inventory += quote_size
                maker_fees += bid_fee
                bid_fills += 1
                filled = True
            elif side == "ask" and inventory - quote_size >= -max_inventory:
                ask_filled = True
                ask_fill_ts = candidate[1]
                ask_fee = ask_price * quote_size * maker_fee_rate
                cash += ask_price * quote_size - ask_fee
                inventory -= quote_size
                maker_fees += ask_fee
                ask_fills += 1
                filled = True

            if filled:
                other_side = "ask" if side == "bid" else "bid"
                other_filled = ask_filled if other_side == "ask" else bid_filled
                if candidates[other_side] is None and not other_filled:
                    candidates[other_side] = retries[other_side]

        rows.append(
            {
                "symbol": symbol,
                "ts": decision_ts,
                "interval_end": interval_end,
                "fair_price": fair_price,
                "bid_price": bid_price,
                "ask_price": ask_price,
                "bid_filled": bid_filled,
                "ask_filled": ask_filled,
                "bid_fill_ts": bid_fill_ts,
                "ask_fill_ts": ask_fill_ts,
                "bid_fill_price": bid_price if bid_filled else None,
                "ask_fill_price": ask_price if ask_filled else None,
                "bid_fill_quantity": quote_size if bid_filled else 0.0,
                "ask_fill_quantity": quote_size if ask_filled else 0.0,
                "bid_maker_fee": bid_fee,
                "ask_maker_fee": ask_fee,
                "inventory_before": inventory_before,
                "cash_before": cash_before,
                "inventory_after_fills": inventory,
                "cash_after_fills": cash,
                "terminal_close_side": None,
                "terminal_close_quantity": 0.0,
                "terminal_close_price": None,
                "terminal_taker_cost": 0.0,
                "inventory_after": inventory,
                "cash_after": cash,
            }
        )
    terminal_mark = trade_frame.select("ts", "price").tail(1).row(0, named=True)
    terminal_mark_price = float(terminal_mark["price"])
    terminal_mark_ts = terminal_mark["ts"]
    terminal_inventory = inventory
    terminal_close_quantity = abs(inventory)
    terminal_taker_cost = terminal_close_quantity * terminal_mark_price * terminal_rate
    terminal_close_side: str | None = None
    if inventory > 0.0:
        terminal_close_side = "sell"
        cash += terminal_close_quantity * terminal_mark_price - terminal_taker_cost
    elif inventory < 0.0:
        terminal_close_side = "buy"
        cash -= terminal_close_quantity * terminal_mark_price + terminal_taker_cost
    inventory = 0.0

    # Surface the mandatory close in the final decision row rather than hiding
    # it in summary-only accounting.
    rows[-1]["terminal_close_side"] = terminal_close_side
    rows[-1]["terminal_close_quantity"] = terminal_close_quantity
    rows[-1]["terminal_close_price"] = terminal_mark_price if terminal_close_side else None
    rows[-1]["terminal_taker_cost"] = terminal_taker_cost
    rows[-1]["inventory_after"] = inventory
    rows[-1]["cash_after"] = cash

    mark_to_market_pnl = float(rows[-1]["cash_after_fills"]) + terminal_inventory * terminal_mark_price
    net_pnl = cash
    conservation_error = net_pnl - (mark_to_market_pnl - terminal_taker_cost)
    summary: dict[str, object] = {
        "symbol": symbol,
        "interval_count": len(rows),
        "quoted_intervals": sum(row["fair_price"] is not None for row in rows),
        "bid_fills": bid_fills,
        "ask_fills": ask_fills,
        "fill_count": bid_fills + ask_fills,
        "filled_quantity": (bid_fills + ask_fills) * quote_size,
        "maker_fees": maker_fees,
        "terminal_mark_ts": terminal_mark_ts,
        "terminal_mark_price": terminal_mark_price,
        "terminal_inventory_before_close": terminal_inventory,
        "terminal_close_side": terminal_close_side,
        "terminal_close_quantity": terminal_close_quantity,
        "terminal_taker_cost": terminal_taker_cost,
        "cash_before_terminal": float(rows[-1]["cash_after_fills"]),
        "mark_to_market_pnl": mark_to_market_pnl,
        "gross_pnl": net_pnl + maker_fees + terminal_taker_cost,
        "net_pnl": net_pnl,
        "conservation_error": conservation_error,
        "limitations": LIMITATIONS,
    }
    return MmSimulationResult(ledger=_ledger_frame(rows), summary=summary)


simulate_market_maker = simulate_mm
