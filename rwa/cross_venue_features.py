#!/usr/bin/env python3
"""Exploratory, event-time cross-venue microstructure correlations.

This joins public Tardis BBO updates only when both exchange timestamps are fresh.
It is a signal study: it does not assert fillability or PnL.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
from dataclasses import asdict, dataclass
from datetime import date
from statistics import fmean

from cross_venue_bbo_study import (
    HYPERLIQUID_EXCHANGE,
    KRAKEN_EXCHANGE,
    SAMPLE_DATES,
    Quote,
    read_quotes,
)


@dataclass(frozen=True)
class Point:
    time_us: int
    kraken_mid: float
    hyper_mid: float
    basis_bps: float
    edge_bps: float
    max_age_ms: float
    kraken_imbalance: float
    hyper_imbalance: float


def mid(quote: Quote) -> float:
    return (quote.bid + quote.ask) / 2


def imbalance(quote: Quote) -> float:
    total = quote.bid_size + quote.ask_size
    return 0.0 if total == 0 else (quote.bid_size - quote.ask_size) / total


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    mx, my = fmean(xs), fmean(ys)
    numerator = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return None if sx == 0 or sy == 0 else numerator / (sx * sy)


def build_points(kraken: list[Quote], hyper: list[Quote], max_age_us: int) -> list[Point]:
    updates = [(q.time_us, 0, q) for q in kraken]
    updates.extend((q.time_us, 1, q) for q in hyper)
    updates.sort(key=lambda row: (row[0], row[1]))
    latest: list[Quote | None] = [None, None]
    points: list[Point] = []
    for now, venue, quote in updates:
        latest[venue] = quote
        k, h = latest
        if k is None or h is None:
            continue
        k_age, h_age = now - k.time_us, now - h.time_us
        if k_age > max_age_us or h_age > max_age_us:
            continue
        k_mid, h_mid = mid(k), mid(h)
        # Both directions are marketable BBO crosses before fees or book walking.
        edge_bps = max(10_000 * (h.bid - k.ask) / k.ask, 10_000 * (k.bid - h.ask) / h.ask)
        points.append(
            Point(
                time_us=now,
                kraken_mid=k_mid,
                hyper_mid=h_mid,
                basis_bps=10_000 * math.log(h_mid / k_mid),
                edge_bps=edge_bps,
                max_age_ms=max(k_age, h_age) / 1_000,
                kraken_imbalance=imbalance(k),
                hyper_imbalance=imbalance(h),
            )
        )
    return points


def day_study(day: date, kraken: list[Quote], hyper: list[Quote], max_age_ms: int, horizon_ms: int) -> dict[str, object]:
    points = build_points(kraken, hyper, max_age_ms * 1_000)
    times = [point.time_us for point in points]
    basis, basis_change = [], []
    k_imbalance, k_return = [], []
    h_imbalance, h_return = [], []
    for index, point in enumerate(points):
        future = bisect.bisect_left(times, point.time_us + horizon_ms * 1_000, lo=index + 1)
        if future == len(points):
            continue
        later = points[future]
        basis.append(point.basis_bps)
        basis_change.append(later.basis_bps - point.basis_bps)
        k_imbalance.append(point.kraken_imbalance)
        k_return.append(10_000 * math.log(later.kraken_mid / point.kraken_mid))
        h_imbalance.append(point.hyper_imbalance)
        h_return.append(10_000 * math.log(later.hyper_mid / point.hyper_mid))
    return {
        "day": day.isoformat(),
        "fresh_join_points": len(points),
        "forward_pairs": len(basis),
        "mean_edge_bps": None if not points else fmean(point.edge_bps for point in points),
        "edge_age_correlation": pearson([point.edge_bps for point in points], [point.max_age_ms for point in points]),
        "basis_change_correlation": pearson(basis, basis_change),
        "kraken_l1_imbalance_return_correlation": pearson(k_imbalance, k_return),
        "hyperliquid_l1_imbalance_return_correlation": pearson(h_imbalance, h_return),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--underlying", default="NVDA")
    parser.add_argument("--days", nargs="*", default=[day.isoformat() for day in SAMPLE_DATES])
    parser.add_argument("--max-quote-age-ms", type=int, default=100)
    parser.add_argument("--horizon-ms", type=int, default=250)
    args = parser.parse_args()
    if args.max_quote_age_ms <= 0 or args.horizon_ms <= 0:
        raise SystemExit("freshness and horizon must be positive")
    underlying = args.underlying.upper()
    kraken_symbol, hyper_symbol = f"PF_{underlying}XUSD", f"xyz:{underlying}"
    days = [date.fromisoformat(value) for value in args.days]
    results = []
    for day in days:
        results.append(
            day_study(
                day,
                read_quotes(KRAKEN_EXCHANGE, kraken_symbol, day),
                read_quotes(HYPERLIQUID_EXCHANGE, hyper_symbol, day),
                args.max_quote_age_ms,
                args.horizon_ms,
            )
        )
    print(json.dumps({
        "kind": "event-time BBO correlation study, not a fill backtest",
        "instruments": {"kraken_futures": kraken_symbol, "hyperliquid_hip3": hyper_symbol},
        "source": "Tardis public first-day monthly book_ticker samples; exchange timestamps",
        "freshness_ms": args.max_quote_age_ms,
        "forward_horizon_ms": args.horizon_ms,
        "interpretation": {
            "basis_change_correlation": "negative implies basis mean reversion over the horizon",
            "imbalance_return_correlation": "positive implies top-of-book imbalance aligns with own future mid return",
            "edge_age_correlation": "positive means apparent BBO edge grows with quote age and is a stale-quote risk",
        },
        "days": results,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
