"""Read-only Binance UM ``!forceOrder@arr`` collector → JSONL.

Optional Phase-4 liq overlay ingest. Does not place orders.

Usage::

    python -m stink_quoter.futures.inventory_mm.force_order_collector \\
        --log /home/dev/dev/lab/stink-quoter/logs/force_orders.jsonl

Cheapest path documented in ``research/INVENTORY_MM_KRAKEN.md``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

log = logging.getLogger("stink_quoter.futures.inventory_mm.force_order_collector")

WS_URL = "wss://fstream.binance.com/ws/!forceOrder@arr"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Binance UM forceOrder collector (read-only)")
    p.add_argument("--log", default="logs/force_orders.jsonl")
    p.add_argument("--max-events", type=int, default=0, help="0=run forever")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


async def _collect(log_path: Path, max_events: int) -> int:
    try:
        import websockets
    except ImportError:
        log.error("pip install websockets for forceOrder collector")
        return 1

    log_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    async with websockets.connect(WS_URL, ping_interval=20) as ws:
        log.info("connected %s → %s", WS_URL, log_path)
        async for raw in ws:
            msg = json.loads(raw)
            row = {"recv_ts": time.time(), "event": msg}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
            count += 1
            if max_events and count >= max_events:
                break
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    return asyncio.run(_collect(Path(args.log), int(args.max_events)))


if __name__ == "__main__":
    raise SystemExit(main())
