#!/usr/bin/env python3
"""Reconstruct venue books from decoded WAL events and emit BBO feature NDJSON.

Input is checked NDJSON from `analyze_wal.py --ndjson`; sequence gaps must be
excluded upstream before using its output for simulation.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def positive_levels(levels: dict[float, float]) -> list[tuple[float, float]]:
    return [(price, size) for price, size in levels.items() if size > 0]


def bbo(bids: dict[float, float], asks: dict[float, float]) -> dict[str, float] | None:
    bid_levels, ask_levels = positive_levels(bids), positive_levels(asks)
    if not bid_levels or not ask_levels:
        return None
    bid, bid_size = max(bid_levels)
    ask, ask_size = min(ask_levels)
    if bid >= ask:
        return None
    total = bid_size + ask_size
    return {
        "bid": bid,
        "bid_size": bid_size,
        "ask": ask,
        "ask_size": ask_size,
        "mid": (bid + ask) / 2,
        "spread": ask - bid,
        "imbalance_l1": 0.0 if total == 0 else (bid_size - ask_size) / total,
        "microprice": (ask * bid_size + bid * ask_size) / total if total else (bid + ask) / 2,
    }


def kraken_book(payload: dict[str, Any], bids: dict[float, float], asks: dict[float, float]) -> bool:
    feed = payload.get("feed")
    if feed == "book_snapshot":
        bids.clear()
        asks.clear()
        for level in payload.get("bids", []):
            bids[float(level["price"])] = float(level["qty"])
        for level in payload.get("asks", []):
            asks[float(level["price"])] = float(level["qty"])
        return True
    if feed != "book":
        return False
    side = payload.get("side")
    target = bids if side == "buy" else asks if side == "sell" else None
    if target is None:
        return False
    price, size = float(payload["price"]), float(payload["qty"])
    if size == 0:
        target.pop(price, None)
    else:
        target[price] = size
    return True


def hyperliquid_book(payload: dict[str, Any], bids: dict[float, float], asks: dict[float, float]) -> bool:
    data = payload.get("data", {})
    levels = data.get("levels")
    if not isinstance(levels, list) or len(levels) != 2:
        return False
    bids.clear()
    asks.clear()
    for level in levels[0]:
        bids[float(level["px"])] = float(level["sz"])
    for level in levels[1]:
        asks[float(level["px"])] = float(level["sz"])
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    books: dict[tuple[str, str], tuple[dict[float, float], dict[float, float]]] = defaultdict(lambda: ({}, {}))
    emitted = 0
    with args.output.open("w", encoding="utf-8") as output:
        for path in args.input:
            with path.open(encoding="utf-8") as source:
                for line in source:
                    event = json.loads(line)
                    if event["channel"] != "book":
                        continue
                    key = (event["venue"], event["instrument"])
                    bids, asks = books[key]
                    if event["venue"] == "kraken_futures":
                        changed = kraken_book(event["payload"], bids, asks)
                    elif event["venue"] == "hyperliquid":
                        changed = hyperliquid_book(event["payload"], bids, asks)
                    else:
                        changed = False
                    quote = bbo(bids, asks) if changed else None
                    if quote is None:
                        continue
                    output.write(json.dumps({
                        "venue": event["venue"], "instrument": event["instrument"],
                        "exchange_time_ns": event["exchange_time_ns"],
                        "received_time_ns": event["received_time_ns"], "sequence": event["sequence"],
                        **quote,
                    }, separators=(",", ":")) + "\n")
                    emitted += 1
    print(f"emitted_bbo_features={emitted} output={args.output}")


if __name__ == "__main__":
    main()
