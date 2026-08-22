#!/usr/bin/env python3
"""Causal, research-only wick/stink replay for Kraken linear perpetuals.

The outer layer is anchored to trailing candle structure. Distances are bounded
by the same wick bps clamps as the runner; there is no fixed 50/150 grid.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from kraken_mm.strategy.wick_quote import wick_max_bps, wick_min_bps


@dataclass(frozen=True)
class Bar:
    ts: int
    open: float
    high: float
    low: float
    close: float


def clamp_bps(value: float, minimum: float, maximum: float) -> float:
    """Clamp a positive structural distance to the configured wick band."""
    lo = max(0.0, float(minimum))
    hi = max(lo, float(maximum))
    return min(hi, max(lo, float(value)))


def percentile(values: Iterable[float], q: float) -> float:
    xs = sorted(float(x) for x in values)
    if not xs:
        return 0.0
    pos = min(1.0, max(0.0, q)) * (len(xs) - 1)
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    if low == high:
        return xs[low]
    weight = pos - low
    return xs[low] * (1.0 - weight) + xs[high] * weight


def _request_json(url: str) -> Any:
    req = urllib.request.Request(
        url, headers={"User-Agent": "kraken-mm-eth-wick-research/1.0"}
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.loads(response.read().decode())


def _parse_rows(rows: Iterable[Any]) -> list[Bar]:
    bars: list[Bar] = []
    for row in rows:
        try:
            if isinstance(row, dict):
                ts = int(float(row.get("time") or row.get("timestamp") or 0))
                bar = Bar(
                    ts=ts,
                    open=float(row.get("open") or row.get("o")),
                    high=float(row.get("high") or row.get("h")),
                    low=float(row.get("low") or row.get("l")),
                    close=float(row.get("close") or row.get("c")),
                )
            else:
                bar = Bar(
                    ts=int(float(row[0])),
                    open=float(row[1]),
                    high=float(row[2]),
                    low=float(row[3]),
                    close=float(row[4]),
                )
        except (IndexError, KeyError, TypeError, ValueError):
            continue
        if bar.open > 0 and bar.high >= bar.low > 0 and bar.close > 0:
            bars.append(bar)
    return sorted({bar.ts: bar for bar in bars}.values(), key=lambda bar: bar.ts)


def fetch_ohlc(symbol: str, interval: int = 1) -> tuple[list[Bar], str]:
    """Fetch futures candles, with Kraken spot as a public-data fallback."""
    futures_symbols = [symbol]
    if symbol.startswith("PF_"):
        futures_symbols.append("PI_" + symbol[3:])
    errors: list[str] = []
    for candidate in futures_symbols:
        url = (
            "https://futures.kraken.com/api/charts/v1/trade/"
            f"{candidate}/{int(interval)}m"
        )
        try:
            payload = _request_json(url)
            rows = payload.get("candles") if isinstance(payload, dict) else None
            bars = _parse_rows(rows or [])
            if bars:
                return bars, f"kraken_futures:{candidate}"
        except (OSError, ValueError, urllib.error.URLError) as exc:
            errors.append(f"{candidate}:{exc}")

    underlying = "ETH" if "ETH" in symbol else "XBT"
    pair = f"{underlying}USD"
    url = f"https://api.kraken.com/0/public/OHLC?pair={pair}&interval={int(interval)}"
    payload = _request_json(url)
    result = payload.get("result") or {}
    key = next((name for name in result if name != "last"), None)
    bars = _parse_rows(result.get(key) or [])
    if not bars:
        raise RuntimeError(f"no candles for {symbol}; futures errors={errors}")
    return bars, f"kraken_spot:{pair}"


def replay(
    bars: list[Bar],
    *,
    lookback: int,
    minimum_bps: float,
    maximum_bps: float,
    maker_fee_bps: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []
    raw_distances: list[float] = []
    used_distances: list[float] = []
    side_edges: list[float] = []
    bid_touches = ask_touches = both_touches = 0
    min_clamps = max_clamps = 0

    for index in range(max(2, lookback), len(bars)):
        bar = bars[index]
        history = bars[index - lookback : index]
        reference = history[-1].close
        if reference <= 0:
            continue
        structure_high = max(item.high for item in history)
        structure_low = min(item.low for item in history)
        raw_ask = max(0.0, (structure_high - reference) / reference * 1e4)
        raw_bid = max(0.0, (reference - structure_low) / reference * 1e4)
        raw_distances.extend((raw_bid, raw_ask))
        bid_bps = clamp_bps(raw_bid, minimum_bps, maximum_bps)
        ask_bps = clamp_bps(raw_ask, minimum_bps, maximum_bps)
        used_distances.extend((bid_bps, ask_bps))
        min_clamps += int(raw_bid < minimum_bps) + int(raw_ask < minimum_bps)
        max_clamps += int(raw_bid > maximum_bps) + int(raw_ask > maximum_bps)

        bid_price = reference * (1.0 - bid_bps / 1e4)
        ask_price = reference * (1.0 + ask_bps / 1e4)
        bid_hit = bar.low <= bid_price
        ask_hit = bar.high >= ask_price
        bid_touches += int(bid_hit)
        ask_touches += int(ask_hit)
        both_touches += int(bid_hit and ask_hit)
        bid_edge = (
            (bar.close - bid_price) / bid_price * 1e4 - maker_fee_bps
            if bid_hit
            else None
        )
        ask_edge = (
            (ask_price - bar.close) / ask_price * 1e4 - maker_fee_bps
            if ask_hit
            else None
        )
        if bid_edge is not None:
            side_edges.append(bid_edge)
        if ask_edge is not None:
            side_edges.append(ask_edge)
        events.append(
            {
                "ts": bar.ts,
                "reference": reference,
                "bid_bps": bid_bps,
                "ask_bps": ask_bps,
                "bid_price": bid_price,
                "ask_price": ask_price,
                "bid_hit": int(bid_hit),
                "ask_hit": int(ask_hit),
                "bid_close_edge_bps_net_fee": bid_edge,
                "ask_close_edge_bps_net_fee": ask_edge,
            }
        )

    n = len(events)
    touches = bid_touches + ask_touches
    mean_edge = statistics.fmean(side_edges) if side_edges else 0.0
    median_edge = statistics.median(side_edges) if side_edges else 0.0
    positive_rate = (
        sum(edge > 0 for edge in side_edges) / len(side_edges) if side_edges else 0.0
    )
    verdict = (
        "PASS"
        if touches >= 20 and mean_edge > 0 and positive_rate >= 0.50
        else "CONDITIONAL"
        if touches >= 8 and mean_edge > 0
        else "FAIL"
    )
    metrics = {
        "bars": n,
        "lookback_bars": lookback,
        "clamps_bps": {"min": minimum_bps, "max": maximum_bps},
        "raw_structure_bps": {
            "p25": percentile(raw_distances, 0.25),
            "p50": percentile(raw_distances, 0.50),
            "p75": percentile(raw_distances, 0.75),
            "p90": percentile(raw_distances, 0.90),
            "p95": percentile(raw_distances, 0.95),
        },
        "learned_band_bps": {
            "p25": percentile(used_distances, 0.25),
            "median": percentile(used_distances, 0.50),
            "p75": percentile(used_distances, 0.75),
        },
        "clamp_activation": {
            "min_count": min_clamps,
            "max_count": max_clamps,
            "sample_sides": len(used_distances),
        },
        "touches": {
            "bid": bid_touches,
            "ask": ask_touches,
            "both_same_bar": both_touches,
            "side_touch_rate": touches / (2 * n) if n else 0.0,
        },
        "close_markout_net_maker_fee_bps": {
            "maker_fee_bps": maker_fee_bps,
            "observations": len(side_edges),
            "mean": mean_edge,
            "median": median_edge,
            "positive_rate": positive_rate,
            "p10": percentile(side_edges, 0.10),
            "p90": percentile(side_edges, 0.90),
        },
        "verdict": verdict,
    }
    return metrics, events


def write_artifacts(
    output_dir: Path,
    *,
    symbol: str,
    source: str,
    interval: int,
    metrics: dict[str, Any],
    events: list[dict[str, Any]],
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "eth_stink_wick" if "ETH" in symbol else "xbt_stink_wick"
    json_path = output_dir / f"{stem}_summary.json"
    md_path = output_dir / f"{stem}_summary.md"
    csv_path = output_dir / f"{stem}_events.csv"
    payload = {
        "research_only": True,
        "live_orders": False,
        "symbol": symbol,
        "source": source,
        "interval_minutes": interval,
        "method": "causal trailing structure/wick anchors with runner bps clamps",
        "metrics": metrics,
    }
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(events[0]) if events else ["ts"])
        writer.writeheader()
        writer.writerows(events)

    band = metrics["learned_band_bps"]
    clamps = metrics["clamps_bps"]
    touches = metrics["touches"]
    markout = metrics["close_markout_net_maker_fee_bps"]
    raw = metrics["raw_structure_bps"]
    md_path.write_text(
        "\n".join(
            [
                f"# {symbol} structure/wick stink replay",
                "",
                "**Research-only; sim/paper evidence. No LIVE enablement.**",
                "",
                f"- Data: `{source}`, {interval}m candles; {metrics['bars']} causal replay bars",
                f"- Learned used-distance band (p25/median/p75): "
                f"{band['p25']:.2f}/{band['median']:.2f}/{band['p75']:.2f} bps",
                f"- Runner clamp band: {clamps['min']:.2f}–{clamps['max']:.2f} bps",
                f"- Unclamped structure p50/p90/p95: "
                f"{raw['p50']:.2f}/{raw['p90']:.2f}/{raw['p95']:.2f} bps",
                f"- Side touches: {touches['bid']} bid + {touches['ask']} ask "
                f"({100 * touches['side_touch_rate']:.2f}% of side-bars)",
                f"- Close markout net {markout['maker_fee_bps']:.2f} bps maker fee: "
                f"mean {markout['mean']:.2f} bps, median {markout['median']:.2f} bps, "
                f"{100 * markout['positive_rate']:.1f}% positive",
                "",
                f"## Verdict: {metrics['verdict']}",
                "",
                "The later layer is anchored to the prior rolling high/low and bounded by "
                "the runner wick clamps. The empirical structure quantiles and clamp "
                "activation counts justify the band; fixed 50/150 bps levels are not used.",
                "",
            ]
        )
    )
    return [json_path, md_path, csv_path]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="PF_ETHUSD")
    parser.add_argument("--interval", type=int, default=1)
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--maker-fee-bps", type=float, default=2.0)
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent / "out"
    )
    args = parser.parse_args()
    bars, source = fetch_ohlc(args.symbol, args.interval)
    metrics, events = replay(
        bars,
        lookback=max(5, args.lookback),
        minimum_bps=wick_min_bps(),
        maximum_bps=wick_max_bps(),
        maker_fee_bps=max(0.0, args.maker_fee_bps),
    )
    paths = write_artifacts(
        args.output_dir,
        symbol=args.symbol,
        source=source,
        interval=args.interval,
        metrics=metrics,
        events=events,
    )
    print(json.dumps({"metrics": metrics, "paths": [str(path) for path in paths]}, indent=2))


if __name__ == "__main__":
    main()
