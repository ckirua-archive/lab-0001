#!/usr/bin/env python3
"""Historical event-time volatility-regime signal study for HIP-3 and Kraken Futures.

This study uses public Tardis first-day monthly ``book_ticker`` samples. It is not
live-execution proof or a fill backtest: exchange timestamps and displayed BBOs do
not establish order receipt, queue position, fills, fees, or funding outcomes.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
from dataclasses import dataclass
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
class PairedPoint:
    """One event-time observation assembled from fresh quotes at both venues."""

    time_us: int
    basis_bps: float
    gross_executable_edge_bps: float


@dataclass(frozen=True)
class RegimePoint:
    """A paired point with a normalized basis move and a descriptive regime."""

    time_us: int
    basis_bps: float
    gross_executable_edge_bps: float
    abs_basis_move_bps: float
    realized_basis_volatility_bps: float
    normalized_basis_move: float
    regime: str


def paired_points(
    kraken: list[Quote], hyperliquid: list[Quote], freshness_ms: int
) -> list[PairedPoint]:
    """Join quote updates in exchange event time, retaining only fresh pairs."""
    updates = [(quote.time_us, 0, quote) for quote in kraken]
    updates.extend((quote.time_us, 1, quote) for quote in hyperliquid)
    updates.sort(key=lambda item: (item[0], item[1]))

    latest: list[Quote | None] = [None, None]
    max_age_us = freshness_ms * 1_000
    points: list[PairedPoint] = []
    for now_us, venue, quote in updates:
        latest[venue] = quote
        kraken_quote, hyperliquid_quote = latest
        if kraken_quote is None or hyperliquid_quote is None:
            continue
        if now_us - kraken_quote.time_us > max_age_us or now_us - hyperliquid_quote.time_us > max_age_us:
            continue

        kraken_mid = (kraken_quote.bid + kraken_quote.ask) / 2
        hyperliquid_mid = (hyperliquid_quote.bid + hyperliquid_quote.ask) / 2
        if kraken_mid <= 0:
            continue
        basis_bps = 10_000 * (hyperliquid_mid - kraken_mid) / kraken_mid
        # Either direction may be executable at displayed BBO; this is a per-unit,
        # pre-cost signal rather than evidence that either order filled.
        gross_edge_bps = max(
            10_000 * (hyperliquid_quote.bid - kraken_quote.ask) / kraken_quote.ask,
            10_000 * (kraken_quote.bid - hyperliquid_quote.ask) / hyperliquid_quote.ask,
        )
        points.append(PairedPoint(now_us, basis_bps, gross_edge_bps))
    return points


def rolling_scores(points: list[PairedPoint], window_events: int) -> list[tuple[PairedPoint, float, float, float]]:
    """Return absolute moves divided by trailing event-count realized volatility."""
    if len(points) < 2:
        return []
    moves = [abs(points[index].basis_bps - points[index - 1].basis_bps) for index in range(1, len(points))]
    squared_moves = [move * move for move in moves]
    scores: list[tuple[PairedPoint, float, float, float]] = []
    squared_sum = 0.0
    for index, squared_move in enumerate(squared_moves):
        squared_sum += squared_move
        if index >= window_events:
            squared_sum -= squared_moves[index - window_events]
        count = min(index + 1, window_events)
        realized_volatility = math.sqrt(squared_sum / count)
        if realized_volatility == 0:
            continue
        move = moves[index]
        scores.append((points[index + 1], move, realized_volatility, move / realized_volatility))
    return scores


def tercile_thresholds(scores: list[float]) -> tuple[float, float]:
    """Nearest-rank one-third and two-third cutoffs for a single calendar day."""
    ordered = sorted(scores)
    if not ordered:
        raise ValueError("cannot calculate terciles from no scores")
    lower = ordered[math.ceil(len(ordered) / 3) - 1]
    upper = ordered[math.ceil(2 * len(ordered) / 3) - 1]
    return lower, upper


def label_regimes(points: list[PairedPoint], window_events: int) -> tuple[list[RegimePoint], dict[str, float | int | None]]:
    """Label normalized moves with descriptive, within-day basis-volatility terciles."""
    scored = rolling_scores(points, window_events)
    if not scored:
        return [], {"analysis_points": 0, "lower_tercile": None, "upper_tercile": None}
    lower, upper = tercile_thresholds([score for _, _, _, score in scored])
    labelled: list[RegimePoint] = []
    for point, move, volatility, score in scored:
        regime = "low" if score <= lower else "medium" if score <= upper else "high"
        labelled.append(
            RegimePoint(
                time_us=point.time_us,
                basis_bps=point.basis_bps,
                gross_executable_edge_bps=point.gross_executable_edge_bps,
                abs_basis_move_bps=move,
                realized_basis_volatility_bps=volatility,
                normalized_basis_move=score,
                regime=regime,
            )
        )
    return labelled, {"analysis_points": len(labelled), "lower_tercile": lower, "upper_tercile": upper}


def pearson_correlation(x_values: list[float], y_values: list[float]) -> float | None:
    if len(x_values) < 2:
        return None
    x_mean, y_mean = fmean(x_values), fmean(y_values)
    x_deviation = [value - x_mean for value in x_values]
    y_deviation = [value - y_mean for value in y_values]
    denominator = math.sqrt(sum(value * value for value in x_deviation) * sum(value * value for value in y_deviation))
    if denominator == 0:
        return None
    return sum(x * y for x, y in zip(x_deviation, y_deviation)) / denominator


def summarize_regimes(
    labelled_by_day: dict[str, list[RegimePoint]], paired_by_day: dict[str, list[PairedPoint]], horizon_ms: int
) -> dict[str, dict[str, float | int | None]]:
    """Aggregate regime statistics, evaluating future basis changes in event time."""
    horizon_us = horizon_ms * 1_000
    summaries: dict[str, dict[str, float | int | None]] = {}
    for regime in ("low", "medium", "high"):
        members: list[RegimePoint] = []
        correlation_basis: list[float] = []
        future_changes: list[float] = []
        for day, labelled in labelled_by_day.items():
            daily_points = paired_by_day[day]
            timestamps = [point.time_us for point in daily_points]
            for point in labelled:
                if point.regime != regime:
                    continue
                members.append(point)
                future_index = bisect.bisect_left(timestamps, point.time_us + horizon_us)
                if future_index == len(daily_points):
                    continue
                correlation_basis.append(point.basis_bps)
                future_changes.append(daily_points[future_index].basis_bps - point.basis_bps)
        summaries[regime] = {
            "sample_count": len(members),
            "mean_gross_executable_edge_bps": None if not members else fmean(member.gross_executable_edge_bps for member in members),
            "positive_gross_edge_fraction": None if not members else sum(member.gross_executable_edge_bps > 0 for member in members) / len(members),
            "basis_to_future_basis_change_correlation": pearson_correlation(correlation_basis, future_changes),
            "future_observation_count": len(correlation_basis),
        }
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--underlying", default="AAPL")
    parser.add_argument("--days", nargs="*", default=[day.isoformat() for day in SAMPLE_DATES])
    parser.add_argument("--freshness-ms", type=int, default=100)
    parser.add_argument("--window-events", type=int, default=100)
    parser.add_argument("--horizon-ms", type=int, default=250)
    args = parser.parse_args()
    if args.freshness_ms <= 0 or args.window_events <= 0 or args.horizon_ms <= 0:
        parser.error("--freshness-ms, --window-events, and --horizon-ms must be positive")

    underlying = args.underlying.upper()
    kraken_symbol = f"PF_{underlying}XUSD"
    hyperliquid_symbol = f"xyz:{underlying}"
    days = [date.fromisoformat(value) for value in args.days]

    paired_by_day: dict[str, list[PairedPoint]] = {}
    labelled_by_day: dict[str, list[RegimePoint]] = {}
    day_cutoffs: dict[str, dict[str, float | int | None]] = {}
    quote_updates: dict[str, dict[str, int]] = {}
    for day in days:
        day_key = day.isoformat()
        kraken_quotes = read_quotes(KRAKEN_EXCHANGE, kraken_symbol, day)
        hyperliquid_quotes = read_quotes(HYPERLIQUID_EXCHANGE, hyperliquid_symbol, day)
        paired = paired_points(kraken_quotes, hyperliquid_quotes, args.freshness_ms)
        labelled, cutoffs = label_regimes(paired, args.window_events)
        paired_by_day[day_key] = paired
        labelled_by_day[day_key] = labelled
        day_cutoffs[day_key] = cutoffs
        quote_updates[day_key] = {"kraken": len(kraken_quotes), "hyperliquid": len(hyperliquid_quotes)}

    output = {
        "kind": "historical event-time volatility-regime signal study, not live execution proof or fill backtest",
        "instruments": {"kraken_futures": kraken_symbol, "hyperliquid_hip3": hyperliquid_symbol},
        "data": {
            "source": "Tardis public first-day monthly samples",
            "channel": "book_ticker",
            "timestamp": "exchange timestamp in microseconds",
            "quote_updates": quote_updates,
            "fresh_paired_bbo_points": {day: len(points) for day, points in paired_by_day.items()},
        },
        "parameters": {
            "freshness_ms": args.freshness_ms,
            "rolling_window_events": args.window_events,
            "future_basis_horizon_ms": args.horizon_ms,
        },
        "definitions": {
            "basis_bps": "10,000 * (HIP-3 mid - Kraken mid) / Kraken mid",
            "gross_executable_edge_bps": "maximum of the two directional displayed-BBO crossing edges before costs, per unit",
            "realized_basis_volatility_bps": "root mean square of up to the trailing rolling-window event-to-event absolute basis moves",
            "normalized_basis_move": "current absolute basis move divided by realized basis volatility",
            "future_basis_change": "basis at the first fresh paired point at or after the event-time horizon minus current basis",
        },
        "per_day_terciles": day_cutoffs,
        "regimes": summarize_regimes(labelled_by_day, paired_by_day, args.horizon_ms),
        "limitations": [
            "Regime labels are descriptive and cannot be used causally until selected from training data only.",
            "The result is a historical signal/simulation study, not live execution proof; BBO data cannot establish fills, latency, queue position, fees, funding, or liquidation outcomes.",
            "Tardis timestamps are exchange timestamps, not local receipt timestamps.",
        ],
    }
    print(json.dumps(output, sort_keys=True))


if __name__ == "__main__":
    main()
