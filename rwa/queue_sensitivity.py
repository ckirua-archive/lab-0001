#!/usr/bin/env python3
"""Historical queue-assumption sensitivity study for maker HIP-3 / taker Kraken.

This is a historical signal/simulation study, not live execution proof or a calibrated
fill model. It deliberately assumes displayed queue is not reduced by cancellations.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import urllib.request
from dataclasses import asdict, dataclass
from datetime import date


SAMPLE_DATES = tuple(date.fromisoformat(day) for day in ("2026-04-01", "2026-05-01", "2026-06-01", "2026-07-01"))
KRAKEN_EXCHANGE = "cryptofacilities"
HIP3_EXCHANGE = "hyperliquid"
QUEUE_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
HIP3_MAKER_FEE_BPS = 3.0
KRAKEN_TAKER_FEE_BPS = 5.0
ORDER_LIFETIME_MS = 100
HEDGE_FRESHNESS_MS = 500
RESIDUAL_EDGE_BPS = 0.0
SIZE = 1.0


@dataclass(frozen=True)
class Quote:
    time_us: int
    ask_size: float
    ask: float
    bid: float
    bid_size: float


@dataclass(frozen=True)
class Trade:
    time_us: int
    side: str
    price: float
    amount: float


@dataclass
class Order:
    side: str
    price: float
    remaining_to_fill: float
    opened_at_us: int


@dataclass(frozen=True)
class DailyResult:
    day: str
    fills: int
    notional: float
    pnl: float
    bps: float


def dataset_url(exchange: str, channel: str, symbol: str, day: date) -> str:
    return f"https://datasets.tardis.dev/v1/{exchange}/{channel}/{day:%Y}/{day:%m}/{day:%d}/{symbol}.csv.gz"


def read_rows(exchange: str, channel: str, symbol: str, day: date) -> list[dict[str, str]]:
    with urllib.request.urlopen(dataset_url(exchange, channel, symbol, day), timeout=90) as response:
        payload = gzip.decompress(response.read()).decode()
    return list(csv.DictReader(io.StringIO(payload)))


def read_quotes(exchange: str, symbol: str, day: date) -> list[Quote]:
    return [
        Quote(
            time_us=int(row["timestamp"]),
            ask_size=float(row["ask_amount"]),
            ask=float(row["ask_price"]),
            bid=float(row["bid_price"]),
            bid_size=float(row["bid_amount"]),
        )
        for row in read_rows(exchange, "book_ticker", symbol, day)
        if float(row["ask_amount"]) > 0
        and float(row["bid_amount"]) > 0
        and float(row["ask_price"]) > 0
        and float(row["bid_price"]) > 0
    ]


def read_trades(exchange: str, symbol: str, day: date) -> list[Trade]:
    return [
        Trade(int(row["timestamp"]), row["side"], float(row["price"]), float(row["amount"]))
        for row in read_rows(exchange, "trades", symbol, day)
    ]


def eligible_aggressor(order: Order, trade: Trade) -> bool:
    """Return whether the trade can consume the posted HIP-3 touch order."""
    if order.side == "buy":
        return trade.side == "sell" and trade.price <= order.price
    return trade.side == "buy" and trade.price >= order.price


def simulate_day(
    day: date,
    kraken_quotes: list[Quote],
    hip3_quotes: list[Quote],
    hip3_trades: list[Trade],
    queue_fraction: float,
) -> DailyResult:
    """Run the fixed maker-HIP-3 historical queue simulation for one sample day."""
    events: list[tuple[int, str, int, Quote | Trade]] = []
    events.extend((quote.time_us, "q", 0, quote) for quote in kraken_quotes)
    events.extend((quote.time_us, "q", 1, quote) for quote in hip3_quotes)
    events.extend((trade.time_us, "t", 1, trade) for trade in hip3_trades)
    # At a shared exchange timestamp, process BBO updates before trades, matching the
    # conservative maker_hedge_study event semantics.
    events.sort(key=lambda event: (event[0], event[1]))

    latest: list[Quote | None] = [None, None]
    order: Order | None = None
    fills = 0
    notional = pnl = 0.0
    lifetime_us = ORDER_LIFETIME_MS * 1_000
    freshness_us = HEDGE_FRESHNESS_MS * 1_000

    for now, kind, venue, payload in events:
        if kind == "q":
            quote = payload
            assert isinstance(quote, Quote)
            latest[venue] = quote
            # A changed HIP-3 touch loses our assumed queue priority and cancels.
            if order is not None and venue == 1:
                touch = quote.bid if order.side == "buy" else quote.ask
                if touch != order.price:
                    order = None

        if order is not None and now - order.opened_at_us > lifetime_us:
            order = None

        if kind == "t" and order is not None and venue == 1:
            trade = payload
            assert isinstance(trade, Trade)
            if eligible_aggressor(order, trade):
                order.remaining_to_fill -= trade.amount
                if order.remaining_to_fill <= 0:
                    hedge = latest[0]
                    # A filled HIP-3 order is counted only when the opposite Kraken
                    # BBO is fresh enough to form the immediate taker hedge.
                    if hedge is not None and now - hedge.time_us <= freshness_us:
                        hedge_price = hedge.bid if order.side == "buy" else hedge.ask
                        gross = hedge_price - order.price if order.side == "buy" else order.price - hedge_price
                        gross_bps = 10_000 * gross / order.price
                        if gross_bps >= RESIDUAL_EDGE_BPS:
                            fees = SIZE * order.price * HIP3_MAKER_FEE_BPS / 10_000
                            fees += SIZE * hedge_price * KRAKEN_TAKER_FEE_BPS / 10_000
                            pnl += SIZE * gross - fees
                            notional += SIZE * order.price
                            fills += 1
                    order = None

        # One order at a time. Post at the current HIP-3 touch only when a fresh
        # Kraken opposite BBO clears the fixed maker+taker fee hurdle.
        if order is None and latest[0] is not None and latest[1] is not None:
            kraken, hip3 = latest
            assert kraken is not None and hip3 is not None
            if now - kraken.time_us > freshness_us:
                continue
            candidates = (
                ("buy", hip3.bid, hip3.bid_size, kraken.bid),
                ("sell", hip3.ask, hip3.ask_size, kraken.ask),
            )
            side, maker_price, displayed, hedge_price = max(
                candidates,
                key=lambda candidate: (
                    (candidate[3] - candidate[1]) if candidate[0] == "buy" else (candidate[1] - candidate[3])
                ) / candidate[1],
            )
            gross_bps = 10_000 * (
                (hedge_price - maker_price) if side == "buy" else (maker_price - hedge_price)
            ) / maker_price
            required_bps = RESIDUAL_EDGE_BPS + HIP3_MAKER_FEE_BPS + KRAKEN_TAKER_FEE_BPS
            if gross_bps >= required_bps and displayed > 0:
                # Require eligible flow through the chosen queue assumption plus our
                # entire order: no cancellation benefit or partial-fill credit.
                order = Order(side, maker_price, displayed * queue_fraction + SIZE, now)

    return DailyResult(day.isoformat(), fills, notional, pnl, 0.0 if notional == 0 else 10_000 * pnl / notional)


def aggregate(rows: list[DailyResult]) -> dict[str, float | int]:
    notional = sum(row.notional for row in rows)
    pnl = sum(row.pnl for row in rows)
    return {
        "fills": sum(row.fills for row in rows),
        "notional": notional,
        "pnl": pnl,
        "bps": 0.0 if notional == 0 else 10_000 * pnl / notional,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Historical queue-assumption sensitivity study")
    parser.add_argument("--underlying", default="AAPL")
    args = parser.parse_args()
    underlying = args.underlying.upper()
    kraken_symbol = f"PF_{underlying}XUSD"
    hip3_symbol = f"xyz:{underlying}"

    daily_data = {
        day: (
            read_quotes(KRAKEN_EXCHANGE, kraken_symbol, day),
            read_quotes(HIP3_EXCHANGE, hip3_symbol, day),
            read_trades(HIP3_EXCHANGE, hip3_symbol, day),
        )
        for day in SAMPLE_DATES
    }
    studies = {}
    for queue_fraction in QUEUE_FRACTIONS:
        rows = [simulate_day(day, *daily_data[day], queue_fraction) for day in SAMPLE_DATES]
        studies[str(queue_fraction)] = {"daily": [asdict(row) for row in rows], "aggregate": aggregate(rows)}

    report = {
        "kind": "historical queue-assumption sensitivity study, not live execution proof or a calibrated fill model",
        "instruments": {"kraken_futures": kraken_symbol, "hip3": hip3_symbol},
        "data": {
            "source": "Tardis public first-day monthly samples",
            "channels": ["book_ticker", "trades"],
            "sample_dates": [day.isoformat() for day in SAMPLE_DATES],
            "timestamp": "exchange timestamp in microseconds",
        },
        "fixed_maker_hip3_configuration": {
            "hip3_maker_fee_bps": HIP3_MAKER_FEE_BPS,
            "kraken_taker_fee_bps": KRAKEN_TAKER_FEE_BPS,
            "order_lifetime_ms": ORDER_LIFETIME_MS,
            "hedge_freshness_ms": HEDGE_FRESHNESS_MS,
            "residual_edge_bps": RESIDUAL_EDGE_BPS,
            "imbalance_gate": "none",
            "order_size": SIZE,
            "passive_fill": "eligible HIP-3 aggressor trades must consume configured displayed queue ahead and the full order size; cancellations receive no credit",
            "touch_cancel": "cancel the order when the HIP-3 touch changes",
            "hedge": "count a fill only if a fresh opposite Kraken BBO is available",
            "order_concurrency": "one order at a time",
        },
        "limitations": [
            "Queue fractions are assumptions for sensitivity, not calibrated queue positions or fill probabilities.",
            "Exchange timestamps do not model receipt latency, order acknowledgement, or matching-engine priority.",
            "Partial fills, cancellations, funding, liquidation, and corporate actions are excluded.",
        ],
        "queue_fraction_studies": studies,
    }
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
