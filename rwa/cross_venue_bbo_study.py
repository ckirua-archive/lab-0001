#!/usr/bin/env python3
"""Conservative BBO opportunity study: Kraken Futures PF_AAPLXUSD vs HIP-3 xyz:AAPL.

Data are public Tardis monthly samples. This is deliberately a *signal study*, not a
fill backtest: BBO cannot prove both marketable orders filled at those prices.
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

KRAKEN_SYMBOL = "PF_AAPLXUSD"
HYPERLIQUID_SYMBOL = "xyz:AAPL"
KRAKEN_EXCHANGE = "cryptofacilities"
HYPERLIQUID_EXCHANGE = "hyperliquid"
SAMPLE_DATES = (date(2026, 4, 1), date(2026, 5, 1), date(2026, 6, 1), date(2026, 7, 1))


@dataclass(frozen=True)
class Quote:
    time_us: int
    ask_size: float
    ask: float
    bid: float
    bid_size: float


@dataclass(frozen=True)
class StudyResult:
    day: str
    threshold_bps: float
    max_quote_age_ms: int
    cooldown_ms: int
    signals: int
    gross_notional: float
    gross_edge_usd: float
    assumed_cost_usd: float
    net_edge_usd: float
    net_bps_on_notional: float


def dataset_url(exchange: str, symbol: str, day: date) -> str:
    return (
        f"https://datasets.tardis.dev/v1/{exchange}/book_ticker/"
        f"{day:%Y}/{day:%m}/{day:%d}/{symbol}.csv.gz"
    )


def read_quotes(exchange: str, symbol: str, day: date) -> list[Quote]:
    url = dataset_url(exchange, symbol, day)
    with urllib.request.urlopen(url, timeout=90) as response:
        payload = gzip.decompress(response.read()).decode()
    rows = csv.DictReader(io.StringIO(payload))
    return [
        Quote(
            time_us=int(row["timestamp"]),
            ask_size=float(row["ask_amount"]),
            ask=float(row["ask_price"]),
            bid=float(row["bid_price"]),
            bid_size=float(row["bid_amount"]),
        )
        for row in rows
        if float(row["ask_amount"]) > 0 and float(row["bid_amount"]) > 0
    ]


def study_day(
    day: date,
    kraken: list[Quote],
    hyperliquid: list[Quote],
    threshold_bps: float,
    max_quote_age_ms: int,
    cooldown_ms: int,
    taker_cost_bps_per_leg: float,
    size: float,
) -> StudyResult:
    # A timestamp is an exchange time, not receipt time. Rejecting stale opposite-side
    # quotes avoids claiming a cross assembled from unrelated market states.
    updates = sorted(((q.time_us, 0, q) for q in kraken), key=lambda item: item[0])
    updates.extend((q.time_us, 1, q) for q in hyperliquid)
    updates.sort(key=lambda item: (item[0], item[1]))
    latest: list[Quote | None] = [None, None]
    last_signal_us = -10**30
    signals = 0
    gross_notional = gross_edge = costs = 0.0
    max_age_us = max_quote_age_ms * 1_000
    cooldown_us = cooldown_ms * 1_000

    for now, venue, quote in updates:
        latest[venue] = quote
        k, h = latest
        if k is None or h is None or now - k.time_us > max_age_us or now - h.time_us > max_age_us:
            continue
        if now - last_signal_us < cooldown_us:
            continue

        # Both directions are marketable: buy at ask on the cheap venue, sell at bid on
        # the rich venue. The quantity is capped at the displayed BBO on both legs.
        directions = (
            (k.ask, k.ask_size, h.bid, h.bid_size),
            (h.ask, h.ask_size, k.bid, k.bid_size),
        )
        best = max(directions, key=lambda side: (side[2] - side[0]) / side[0])
        buy, buy_depth, sell, sell_depth = best
        gross_bps = 10_000 * (sell - buy) / buy
        quantity = min(size, buy_depth, sell_depth)
        if quantity <= 0 or gross_bps < threshold_bps:
            continue

        notional = quantity * buy
        edge = quantity * (sell - buy)
        cost = notional * (2 * taker_cost_bps_per_leg / 10_000)
        signals += 1
        gross_notional += notional
        gross_edge += edge
        costs += cost
        last_signal_us = now

    net = gross_edge - costs
    return StudyResult(
        day=day.isoformat(), threshold_bps=threshold_bps, max_quote_age_ms=max_quote_age_ms,
        cooldown_ms=cooldown_ms, signals=signals, gross_notional=gross_notional,
        gross_edge_usd=gross_edge, assumed_cost_usd=costs, net_edge_usd=net,
        net_bps_on_notional=0.0 if gross_notional == 0 else 10_000 * net / gross_notional,
    )


def aggregate(results: list[StudyResult]) -> dict[str, float | int]:
    notional = sum(r.gross_notional for r in results)
    net = sum(r.net_edge_usd for r in results)
    return {
        "signals": sum(r.signals for r in results),
        "gross_notional": notional,
        "net_edge_usd": net,
        "net_bps_on_notional": 0.0 if notional == 0 else 10_000 * net / notional,
    }


def main() -> None:
    global KRAKEN_SYMBOL, HYPERLIQUID_SYMBOL
    parser = argparse.ArgumentParser()
    parser.add_argument("--underlying", default="AAPL")
    parser.add_argument("--days", nargs="*", default=[d.isoformat() for d in SAMPLE_DATES])
    parser.add_argument("--size", type=float, default=1.0)
    # A configurable assumption, not a claim about either account's fee tier.
    parser.add_argument("--taker-cost-bps-per-leg", type=float, default=5.0)
    args = parser.parse_args()
    underlying = args.underlying.upper()
    KRAKEN_SYMBOL = f"PF_{underlying}XUSD"
    HYPERLIQUID_SYMBOL = f"xyz:{underlying}"
    days = tuple(date.fromisoformat(day) for day in args.days)
    data = {
        day: (
            read_quotes(KRAKEN_EXCHANGE, KRAKEN_SYMBOL, day),
            read_quotes(HYPERLIQUID_EXCHANGE, HYPERLIQUID_SYMBOL, day),
        )
        for day in days
    }
    if len(days) < 2:
        raise SystemExit("need at least two days for train/test parameter selection")

    train, test = days[:-1], days[-1:]
    grid = list(product((1.0, 2.0, 5.0, 10.0, 20.0), (50, 100, 250, 500), (1_000, 5_000, 30_000)))
    candidates = []
    for threshold, age, cooldown in grid:
        train_results = [study_day(day, *data[day], threshold, age, cooldown, args.taker_cost_bps_per_leg, args.size) for day in train]
        candidates.append((aggregate(train_results), threshold, age, cooldown))
    # Select by aggregate net edge. A tie goes to fewer signals, then stricter freshness.
    candidates.sort(key=lambda row: (row[0]["net_edge_usd"], -row[0]["signals"], -row[2]), reverse=True)
    train_summary, threshold, age, cooldown = candidates[0]
    test_results = [study_day(day, *data[day], threshold, age, cooldown, args.taker_cost_bps_per_leg, args.size) for day in test]
    output = {
        "kind": "BBO opportunity study, not fill backtest",
        "instruments": {"kraken_futures": KRAKEN_SYMBOL, "hyperliquid_hip3": HYPERLIQUID_SYMBOL},
        "data": {
            "channel": "book_ticker",
            "timestamp": "exchange timestamp in microseconds",
            "source": "Tardis public first-day monthly samples",
            "quote_updates": {
                day.isoformat(): {"kraken": len(data[day][0]), "hyperliquid": len(data[day][1])}
                for day in days
            },
        },
        "execution_assumption": {"quantity": args.size, "taker_cost_bps_per_leg": args.taker_cost_bps_per_leg, "warning": "Fees, queue position, order acknowledgements, partial fills, funding, and liquidation risk are excluded."},
        "selected_parameters": {"threshold_bps": threshold, "max_quote_age_ms": age, "cooldown_ms": cooldown},
        "train": train_summary,
        "test": {"summary": aggregate(test_results), "days": [asdict(r) for r in test_results]},
    }
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
