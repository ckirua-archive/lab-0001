#!/usr/bin/env python3
"""Lossless public-market-data collector for Kraken Futures and Hyperliquid HIP-3.

This process never submits orders. It writes raw WebSocket payloads in a normalized
NDJSON envelope for later L2 replay and latency/fill calibration.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import signal
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import websockets

KRAKEN_WS = "wss://futures.kraken.com/ws/v1"
HYPERLIQUID_WS = "wss://api.hyperliquid.xyz/ws"
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class InstrumentPair:
    underlying: str

    @property
    def kraken(self) -> str:
        return f"PF_{self.underlying}XUSD"

    @property
    def hyperliquid(self) -> str:
        return f"xyz:{self.underlying}"


class RawWriter:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._files: dict[tuple[str, str, str, str], Any] = {}
        self.counts: dict[str, int] = {}

    def write(self, venue: str, channel: str, instrument: str, exchange_time_ns: int, sequence: int | str | None, payload: Any, received_time_ns: int) -> None:
        day = datetime.fromtimestamp(received_time_ns / 1_000_000_000, UTC).date().isoformat()
        key = (venue, day, instrument, channel)
        file = self._files.get(key)
        if file is None:
            directory = self.root / venue / day / instrument
            directory.mkdir(parents=True, exist_ok=True)
            file = (directory / f"{channel}.jsonl").open("a", encoding="utf-8", buffering=1)
            self._files[key] = file
        envelope = {
            "schema_version": SCHEMA_VERSION,
            "venue": venue,
            "channel": channel,
            "instrument": instrument,
            "exchange_time_ns": exchange_time_ns,
            "received_time_ns": received_time_ns,
            "sequence": sequence,
            "payload": payload,
        }
        file.write(json.dumps(envelope, separators=(",", ":")) + "\n")
        self.counts[f"{venue}/{instrument}/{channel}"] = self.counts.get(f"{venue}/{instrument}/{channel}", 0) + 1

    def close(self) -> None:
        for file in self._files.values():
            file.close()


def ms_to_ns(value: Any) -> int:
    return int(value) * 1_000_000 if value is not None else 0


def kraken_metadata(message: dict[str, Any]) -> tuple[str, str, int, int | str | None]:
    if "event" in message:
        return "control", "unknown", 0, None
    feed = message.get("feed", "control")
    instrument = message.get("product_id", "unknown")
    if feed in {"book", "book_snapshot"}:
        return "book", instrument, ms_to_ns(message.get("timestamp")), message.get("seq")
    if feed in {"trade", "trade_snapshot"}:
        trades = message.get("trades") or [message]
        event_ms = max((trade.get("time", 0) for trade in trades), default=0)
        return "trades", instrument, ms_to_ns(event_ms), message.get("seq")
    return "control", instrument, 0, None


def hyperliquid_metadata(message: dict[str, Any]) -> tuple[str, str, int, int | str | None]:
    channel = message.get("channel", "control")
    data = message.get("data", {})
    if channel == "l2Book":
        return "book", data.get("coin", "unknown"), ms_to_ns(data.get("time")), None
    if channel == "trades":
        trades = data if isinstance(data, list) else []
        event_ms = max((trade.get("time", 0) for trade in trades), default=0)
        instrument = trades[0].get("coin", "unknown") if trades else "unknown"
        return "trades", instrument, ms_to_ns(event_ms), None
    return "control", "unknown", 0, None


async def collect_kraken(pair: InstrumentPair, writer: RawWriter, stop: asyncio.Event) -> None:
    delay = 1.0
    while not stop.is_set():
        try:
            async with websockets.connect(KRAKEN_WS, ping_interval=30, ping_timeout=20, open_timeout=20) as ws:
                print(f"Kraken connected: {pair.kraken}", flush=True)
                for feed in ("book", "trade"):
                    await ws.send(json.dumps({"event": "subscribe", "feed": feed, "product_ids": [pair.kraken]}))
                delay = 1.0
                while not stop.is_set():
                    raw = await asyncio.wait_for(ws.recv(), timeout=65)
                    received = time.time_ns()
                    message = json.loads(raw)
                    channel, instrument, exchange_time, sequence = kraken_metadata(message)
                    writer.write("kraken_futures", channel, instrument, exchange_time, sequence, message, received)
        except (asyncio.TimeoutError, OSError, websockets.WebSocketException, json.JSONDecodeError) as error:
            print(f"Kraken collector reconnecting after {delay:.1f}s: {error}", flush=True)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30.0)


async def collect_hyperliquid(pair: InstrumentPair, writer: RawWriter, stop: asyncio.Event) -> None:
    delay = 1.0
    while not stop.is_set():
        try:
            async with websockets.connect(HYPERLIQUID_WS, ping_interval=30, ping_timeout=20, open_timeout=20) as ws:
                print(f"Hyperliquid connected: {pair.hyperliquid}", flush=True)
                for subscription in (
                    {"type": "l2Book", "coin": pair.hyperliquid, "fast": True},
                    {"type": "trades", "coin": pair.hyperliquid},
                ):
                    await ws.send(json.dumps({"method": "subscribe", "subscription": subscription}))
                delay = 1.0
                while not stop.is_set():
                    raw = await asyncio.wait_for(ws.recv(), timeout=65)
                    received = time.time_ns()
                    message = json.loads(raw)
                    channel, instrument, exchange_time, sequence = hyperliquid_metadata(message)
                    writer.write("hyperliquid", channel, instrument, exchange_time, sequence, message, received)
        except (asyncio.TimeoutError, OSError, websockets.WebSocketException, json.JSONDecodeError) as error:
            print(f"Hyperliquid collector reconnecting after {delay:.1f}s: {error}", flush=True)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30.0)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--underlying", action="append", default=["AAPL"], help="Repeat for multiple symbols, e.g. --underlying NVDA")
    parser.add_argument("--data-dir", type=Path, default=Path("rwa/data/raw"))
    args = parser.parse_args()
    pairs = [InstrumentPair(symbol.upper()) for symbol in dict.fromkeys(args.underlying)]
    writer = RawWriter(args.data_dir)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    tasks = [task for pair in pairs for task in (collect_kraken(pair, writer, stop), collect_hyperliquid(pair, writer, stop))]
    try:
        await asyncio.gather(*tasks)
    finally:
        writer.close()
        print(json.dumps({"message_counts": writer.counts}, sort_keys=True), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
