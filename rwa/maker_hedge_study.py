#!/usr/bin/env python3
"""Conservative maker/taker hedge opportunity study from historical BBO and trades.

This is not a venue-certified fill backtest. Passive fills require a full displayed
queue ahead to trade at the quoted price, and no cancellation benefit is assumed.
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
from itertools import product

DAYS = tuple(date.fromisoformat(d) for d in ("2026-04-01", "2026-05-01", "2026-06-01", "2026-07-01"))
VENUES = (
    ("kraken", "cryptofacilities", "PF_AAPLXUSD", 2.0, 5.0),
    ("hyperliquid", "hyperliquid", "xyz:AAPL", 3.0, 9.0),
)


@dataclass(frozen=True)
class Quote:
    t: int
    ask_size: float
    ask: float
    bid: float
    bid_size: float


@dataclass(frozen=True)
class Trade:
    t: int
    side: str
    price: float
    amount: float


@dataclass
class Order:
    side: str  # buy / sell
    price: float
    queue_ahead: float
    opened_at: int


@dataclass(frozen=True)
class Result:
    day: str
    model: str
    min_edge_bps: float
    max_hedge_age_ms: int
    lifetime_ms: int
    max_adverse_imbalance: float
    fills: int
    gross_notional: float
    net_pnl: float
    net_bps: float


def url(exchange: str, channel: str, symbol: str, day: date) -> str:
    return f"https://datasets.tardis.dev/v1/{exchange}/{channel}/{day:%Y}/{day:%m}/{day:%d}/{symbol}.csv.gz"


def csv_rows(exchange: str, channel: str, symbol: str, day: date) -> list[dict[str, str]]:
    with urllib.request.urlopen(url(exchange, channel, symbol, day), timeout=90) as response:
        text = gzip.decompress(response.read()).decode()
    return list(csv.DictReader(io.StringIO(text)))


def load(day: date) -> tuple[list[Quote], list[Quote], list[Trade], list[Trade]]:
    venue_data = []
    for _, exchange, symbol, _, _ in VENUES:
        quotes = [
            Quote(int(r["timestamp"]), float(r["ask_amount"]), float(r["ask_price"]), float(r["bid_price"]), float(r["bid_amount"]))
            for r in csv_rows(exchange, "book_ticker", symbol, day)
            if float(r["ask_amount"]) > 0 and float(r["bid_amount"]) > 0 and float(r["ask_price"]) > 0 and float(r["bid_price"]) > 0
        ]
        trades = [Trade(int(r["timestamp"]), r["side"], float(r["price"]), float(r["amount"])) for r in csv_rows(exchange, "trades", symbol, day)]
        venue_data.append((quotes, trades))
    return venue_data[0][0], venue_data[1][0], venue_data[0][1], venue_data[1][1]


def fillable(order: Order, trade: Trade) -> bool:
    # A sell aggressor consumes bids; a buy aggressor consumes asks. Trades need to
    # traverse all displayed quantity that was ahead when our quote was posted.
    if order.side == "buy":
        return trade.side == "sell" and trade.price <= order.price
    return trade.side == "buy" and trade.price >= order.price


def simulate(day: date, data: tuple[list[Quote], list[Quote], list[Trade], list[Trade]], model: str, min_edge_bps: float, max_age_ms: int, lifetime_ms: int, max_adverse_imbalance: float, queue_fraction: float, size: float) -> Result:
    quotes_k, quotes_h, trades_k, trades_h = data
    quote_streams = (quotes_k, quotes_h)
    trade_streams = (trades_k, trades_h)
    fees = ((VENUES[0][3], VENUES[0][4]), (VENUES[1][3], VENUES[1][4]))  # maker, taker bps
    events = []
    for venue in range(2):
        events.extend((q.t, "q", venue, q) for q in quote_streams[venue])
        events.extend((tr.t, "t", venue, tr) for tr in trade_streams[venue])
    events.sort(key=lambda row: (row[0], row[1]))
    latest: list[Quote | None] = [None, None]
    maker_venue = 0 if model == "maker_kraken" else 1
    hedge_venue = 1 - maker_venue
    order: Order | None = None
    fills = 0
    notional = pnl = 0.0
    max_age_us, lifetime_us = max_age_ms * 1_000, lifetime_ms * 1_000

    for now, kind, venue, payload in events:
        if kind == "q":
            latest[venue] = payload  # type: ignore[assignment]
            # A non-touching quote cannot retain priority at the assumed price.
            if order and venue == maker_venue:
                quote = latest[maker_venue]
                assert quote is not None
                touch = quote.bid if order.side == "buy" else quote.ask
                if touch != order.price:
                    order = None
        if order and now - order.opened_at > lifetime_us:
            order = None
        if kind == "t" and order and venue == maker_venue:
            trade = payload  # type: ignore[assignment]
            if fillable(order, trade):
                order.queue_ahead -= trade.amount
                if order.queue_ahead <= 0:
                    hedge = latest[hedge_venue]
                    if hedge and now - hedge.t <= max_age_us:
                        hedge_price = hedge.bid if order.side == "buy" else hedge.ask
                        maker_price = order.price
                        gross = (hedge_price - maker_price) if order.side == "buy" else (maker_price - hedge_price)
                        gross_bps = 10_000 * gross / maker_price
                        if gross_bps >= min_edge_bps:
                            fees_usd = size * maker_price * fees[maker_venue][0] / 10_000 + size * hedge_price * fees[hedge_venue][1] / 10_000
                            pnl += size * gross - fees_usd
                            notional += size * maker_price
                            fills += 1
                    order = None
        # Post only one touch order if its immediate hedge has a cost-clearing edge.
        if order is None and latest[maker_venue] and latest[hedge_venue]:
            maker, hedge = latest[maker_venue], latest[hedge_venue]
            assert maker is not None and hedge is not None
            if now - hedge.t > max_age_us:
                continue
            candidates = (("buy", maker.bid, maker.bid_size, hedge.bid), ("sell", maker.ask, maker.ask_size, hedge.ask))
            side, maker_price, displayed, hedge_price = max(candidates, key=lambda x: ((x[3] - x[1]) if x[0] == "buy" else (x[1] - x[3])) / x[1])
            gross_bps = 10_000 * ((hedge_price - maker_price) if side == "buy" else (maker_price - hedge_price)) / maker_price
            # Require a projected edge after the modeled maker + taker fees.
            required = min_edge_bps + fees[maker_venue][0] + fees[hedge_venue][1]
            if gross_bps >= required and displayed > 0:
                maker_imbalance = (maker.bid_size - maker.ask_size) / (maker.bid_size + maker.ask_size)
                adverse = maker_imbalance < -max_adverse_imbalance if side == "buy" else maker_imbalance > max_adverse_imbalance
                if adverse:
                    continue
                order = Order(side, maker_price, displayed * queue_fraction + size, now)

    return Result(day.isoformat(), model, min_edge_bps, max_age_ms, lifetime_ms, max_adverse_imbalance, fills, notional, pnl, 0.0 if notional == 0 else 10_000 * pnl / notional)


def summarize(rows: list[Result]) -> dict[str, float | int]:
    notional = sum(r.gross_notional for r in rows)
    pnl = sum(r.net_pnl for r in rows)
    return {"fills": sum(r.fills for r in rows), "notional": notional, "net_pnl": pnl, "net_bps": 0.0 if notional == 0 else 10_000 * pnl / notional}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--underlying", default="AAPL")
    parser.add_argument("--size", type=float, default=1.0)
    parser.add_argument("--queue-fraction", type=float, default=1.0)
    args = parser.parse_args()
    if not 0.0 <= args.queue_fraction <= 1.0:
        raise SystemExit("--queue-fraction must be in [0, 1]")
    global VENUES
    underlying = args.underlying.upper()
    VENUES = (
        ("kraken", "cryptofacilities", f"PF_{underlying}XUSD", 2.0, 5.0),
        ("hyperliquid", "hyperliquid", f"xyz:{underlying}", 3.0, 9.0),
    )
    data = {day: load(day) for day in DAYS}
    train, test = DAYS[:-1], DAYS[-1:]
    report = {
        "kind": "queue-aware maker-hedge simulation, not a venue-certified fill backtest",
        "instruments": {"kraken_futures": VENUES[0][2], "hyperliquid_hip3": VENUES[1][2]},
        "assumptions": {
            "kraken_futures_fees_bps": {"maker": 2, "taker": 5},
            "hip3_fees_bps": {"maker": 3, "taker": 9},
            "queue_fraction": args.queue_fraction,
            "passive_fill": "requires the configured initial-BBO queue fraction plus order size to trade through; ignores cancellations",
            "imbalance_gate": "reject a buy when (bid_size-ask_size)/(bid_size+ask_size) is below -limit, or a sell when it exceeds +limit",
            "excluded": ["network latency", "order acknowledgements", "partial fills", "funding", "liquidation", "corporate actions"],
        },
        "models": {},
    }
    for model in ("maker_kraken", "maker_hyperliquid"):
        grid = product((0.0, 2.0, 5.0), (50, 250, 500), (100, 500), (0.0, 0.1, 0.25, 0.5, 1.0))
        candidates = []
        for edge, age, lifetime, imbalance in grid:
            rows = [simulate(day, data[day], model, edge, age, lifetime, imbalance, args.queue_fraction, args.size) for day in train]
            candidates.append((summarize(rows), edge, age, lifetime, imbalance))
        candidates.sort(key=lambda x: (x[0]["net_pnl"], x[0]["fills"]), reverse=True)
        summary, edge, age, lifetime, imbalance = candidates[0]
        test_rows = [simulate(day, data[day], model, edge, age, lifetime, imbalance, args.queue_fraction, args.size) for day in test]
        report["models"][model] = {"selected": {"min_edge_bps": edge, "max_hedge_age_ms": age, "lifetime_ms": lifetime, "max_adverse_imbalance": imbalance}, "train": summary, "test": {"summary": summarize(test_rows), "days": [asdict(row) for row in test_rows]}}
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
