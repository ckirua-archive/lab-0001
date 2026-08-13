#!/usr/bin/env python3
"""Historical normalized cross-venue BBO mispricing-window attribution study.

This reads public Tardis first-day monthly samples. It is a historical signal study,
not a live-execution proof or a fill backtest.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import date
from typing import Literal

from cross_venue_bbo_study import (
    HYPERLIQUID_EXCHANGE,
    KRAKEN_EXCHANGE,
    Quote,
    SAMPLE_DATES,
    read_quotes,
)

Direction = Literal["buy_kraken_sell_hip3", "buy_hip3_sell_kraken"]
CloseAttribution = Literal["kraken_quote_update", "hip3_quote_update", "quote_age_expiry"]


@dataclass
class Window:
    entry_time_us: int
    entry_direction: Direction
    peak_gross_bps: float


@dataclass(frozen=True)
class ClosedWindow:
    duration_us: int
    entry_direction: Direction
    peak_gross_bps: float
    close_attribution: CloseAttribution


def quote_mid(quote: Quote) -> float:
    return (quote.bid + quote.ask) / 2.0


def best_cross(
    kraken: Quote | None,
    hip3: Quote | None,
    hip3_to_kraken_multiplier: float | None,
    now_us: int,
    max_quote_age_us: int,
    cost_bps: float,
) -> tuple[Direction, float] | None:
    """Return the best executable gross crossing, if both quotes are fresh."""
    if kraken is None or hip3 is None or hip3_to_kraken_multiplier is None:
        return None
    if now_us - kraken.time_us > max_quote_age_us or now_us - hip3.time_us > max_quote_age_us:
        return None

    normalized_hip_bid = hip3.bid * hip3_to_kraken_multiplier
    normalized_hip_ask = hip3.ask * hip3_to_kraken_multiplier
    directions: tuple[tuple[Direction, float, float], ...] = (
        ("buy_kraken_sell_hip3", kraken.ask, normalized_hip_bid),
        ("buy_hip3_sell_kraken", normalized_hip_ask, kraken.bid),
    )
    gross_edges = tuple(
        (direction, 10_000.0 * (sell - buy) / buy)
        for direction, buy, sell in directions
        if buy > 0.0 and sell > 0.0
    )
    if not gross_edges:
        return None
    direction, gross_bps = max(gross_edges, key=lambda item: item[1])
    return (direction, gross_bps) if gross_bps > cost_bps else None


def summarize_windows(windows: list[ClosedWindow]) -> dict[str, object]:
    direction_counts: dict[Direction, int] = {
        "buy_kraken_sell_hip3": 0,
        "buy_hip3_sell_kraken": 0,
    }
    close_counts: dict[CloseAttribution, int] = {
        "kraken_quote_update": 0,
        "hip3_quote_update": 0,
        "quote_age_expiry": 0,
    }
    for window in windows:
        direction_counts[window.entry_direction] += 1
        close_counts[window.close_attribution] += 1

    count = len(windows)
    return {
        "window_count": count,
        "mean_duration_ms": 0.0 if count == 0 else sum(window.duration_us for window in windows) / count / 1_000.0,
        "mean_peak_gross_bps": 0.0 if count == 0 else sum(window.peak_gross_bps for window in windows) / count,
        "entry_direction_counts": direction_counts,
        "close_attribution_counts": close_counts,
    }


def study_day(
    day: date,
    kraken_quotes: list[Quote],
    hip3_quotes: list[Quote],
    max_quote_age_ms: int,
    cost_bps: float,
) -> dict[str, object]:
    """Join BBO updates in exchange-time order and attribute normalized crossings."""
    updates = [(quote.time_us, 0, quote) for quote in kraken_quotes]
    updates.extend((quote.time_us, 1, quote) for quote in hip3_quotes)
    updates.sort(key=lambda item: (item[0], item[1]))

    max_quote_age_us = max_quote_age_ms * 1_000
    latest: list[Quote | None] = [None, None]
    hip3_to_kraken_multiplier: float | None = None
    fresh_paired_updates = 0
    active: Window | None = None
    closed: list[ClosedWindow] = []

    def close(window: Window, close_time_us: int, attribution: CloseAttribution) -> None:
        closed.append(
            ClosedWindow(
                duration_us=max(0, close_time_us - window.entry_time_us),
                entry_direction=window.entry_direction,
                peak_gross_bps=window.peak_gross_bps,
                close_attribution=attribution,
            )
        )

    for now_us, venue, quote in updates:
        # A quote can silently become stale between venue updates. Close at the exact
        # freshness boundary, rather than crediting a later, unrelated update.
        before = best_cross(
            latest[0], latest[1], hip3_to_kraken_multiplier, now_us, max_quote_age_us, cost_bps
        )
        if active is not None and before is None:
            assert latest[0] is not None and latest[1] is not None
            expiry_us = min(latest[0].time_us, latest[1].time_us) + max_quote_age_us
            close(active, expiry_us, "quote_age_expiry")
            active = None

        latest[venue] = quote
        kraken, hip3 = latest
        if hip3_to_kraken_multiplier is None and kraken is not None and hip3 is not None:
            kraken_mid = quote_mid(kraken)
            hip3_mid = quote_mid(hip3)
            if (
                now_us - kraken.time_us <= max_quote_age_us
                and now_us - hip3.time_us <= max_quote_age_us
                and kraken_mid > 0.0
                and hip3_mid > 0.0
            ):
                hip3_to_kraken_multiplier = kraken_mid / hip3_mid

        current = best_cross(
            latest[0], latest[1], hip3_to_kraken_multiplier, now_us, max_quote_age_us, cost_bps
        )
        if latest[0] is not None and latest[1] is not None and current is not None:
            fresh_paired_updates += 1

        if active is None:
            if current is not None:
                direction, gross_bps = current
                active = Window(now_us, direction, gross_bps)
        elif current is None:
            close(
                active,
                now_us,
                "kraken_quote_update" if venue == 0 else "hip3_quote_update",
            )
            active = None
        else:
            active.peak_gross_bps = max(active.peak_gross_bps, current[1])

    if active is not None:
        assert latest[0] is not None and latest[1] is not None
        # The samples do not tell us what happened after their last update. Ending at
        # quote expiry is conservative and deliberately has no venue attribution.
        close(
            active,
            min(latest[0].time_us, latest[1].time_us) + max_quote_age_us,
            "quote_age_expiry",
        )

    result = summarize_windows(closed)
    result.update(
        {
            "day": day.isoformat(),
            "normalization": {
                "hip3_to_kraken_mid_multiplier": hip3_to_kraken_multiplier,
                "method": "first valid fresh paired midpoint ratio for the day",
            },
            "quote_updates": {"kraken": len(kraken_quotes), "hip3": len(hip3_quotes)},
            "fresh_paired_crossing_updates": fresh_paired_updates,
        }
    )
    return result


def aggregate(days: list[dict[str, object]]) -> dict[str, object]:
    quote_updates = {
        "kraken": sum(int(day["quote_updates"]["kraken"]) for day in days),  # type: ignore[index]
        "hip3": sum(int(day["quote_updates"]["hip3"]) for day in days),  # type: ignore[index]
    }
    direction_counts = {"buy_kraken_sell_hip3": 0, "buy_hip3_sell_kraken": 0}
    close_counts = {"kraken_quote_update": 0, "hip3_quote_update": 0, "quote_age_expiry": 0}
    total_windows = 0
    duration_total = peak_total = 0.0
    for day in days:
        count = int(day["window_count"])
        total_windows += count
        duration_total += count * float(day["mean_duration_ms"])
        peak_total += count * float(day["mean_peak_gross_bps"])
        for direction in direction_counts:
            direction_counts[direction] += int(day["entry_direction_counts"][direction])  # type: ignore[index]
        for attribution in close_counts:
            close_counts[attribution] += int(day["close_attribution_counts"][attribution])  # type: ignore[index]

    return {
        "day_count": len(days),
        "window_count": total_windows,
        "mean_duration_ms": 0.0 if total_windows == 0 else duration_total / total_windows,
        "mean_peak_gross_bps": 0.0 if total_windows == 0 else peak_total / total_windows,
        "entry_direction_counts": direction_counts,
        "close_attribution_counts": close_counts,
        "quote_updates": quote_updates,
        "fresh_paired_crossing_updates": sum(int(day["fresh_paired_crossing_updates"]) for day in days),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--underlying", default="AAPL")
    parser.add_argument("--days", nargs="*", default=[day.isoformat() for day in SAMPLE_DATES])
    parser.add_argument("--max-quote-age-ms", type=int, default=100)
    parser.add_argument("--cost-bps", type=float, default=14.0)
    args = parser.parse_args()
    if args.max_quote_age_ms < 0:
        parser.error("--max-quote-age-ms must be non-negative")
    if args.cost_bps < 0.0:
        parser.error("--cost-bps must be non-negative")

    underlying = args.underlying.upper()
    kraken_symbol = f"PF_{underlying}XUSD"
    hip3_symbol = f"xyz:{underlying}"
    days = [date.fromisoformat(value) for value in args.days]
    results = [
        study_day(
            day,
            read_quotes(KRAKEN_EXCHANGE, kraken_symbol, day),
            read_quotes(HYPERLIQUID_EXCHANGE, hip3_symbol, day),
            args.max_quote_age_ms,
            args.cost_bps,
        )
        for day in days
    ]
    output = {
        "kind": "historical normalized BBO mispricing-window attribution study, not live execution proof or fill backtest",
        "instruments": {"kraken_futures": kraken_symbol, "hyperliquid_hip3": hip3_symbol},
        "data": {
            "source": "Tardis public first-day monthly samples",
            "channel": "book_ticker",
            "timestamp": "exchange timestamp in microseconds",
        },
        "parameters": {"max_quote_age_ms": args.max_quote_age_ms, "cost_bps": args.cost_bps},
        "method": {
            "normalization": "HIP-3 bid and ask are multiplied by each day's first valid fresh Kraken-mid/HIP-3-mid ratio.",
            "threshold": "A window is active only while the best executable gross bid/ask cross strictly exceeds cost_bps.",
            "attribution": "A timely quote update that first removes a cross is attributed to that venue; a freshness lapse closes at its exact boundary as quote_age_expiry.",
            "limitation": "BBO history cannot establish order acknowledgement, latency, queue position, available size, partial fills, fees, funding, or fills.",
        },
        "days": results,
        "aggregate": aggregate(results),
    }
    print(json.dumps(output, sort_keys=True))


if __name__ == "__main__":
    main()
