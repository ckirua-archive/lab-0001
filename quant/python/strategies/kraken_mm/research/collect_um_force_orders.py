#!/usr/bin/env python3
"""Collect a short Binance UM ``!forceOrder@arr`` sample to JSONL (research only).

Writes rows consumable by ``run_liq_reversal_equity.load_force_order_jsonl``:
each line is ``{"ts": ..., "event": <raw forceOrder payload>}``.

Prefer the venv interpreter — system python has segfaulted on this WS before::

    /home/dev/.venvs/dev/bin/python kraken_mm/research/collect_um_force_orders.py \\
      --seconds 120 --out kraken_mm/research/out/um_force_orders_sample.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

WS_URL = "wss://fstream.binance.com/ws/!forceOrder@arr"


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat().replace("+00:00", "Z")


async def collect(*, seconds: float, out: Path, max_events: int) -> dict:
    try:
        import websockets
    except ImportError as exc:  # pragma: no cover
        return {"ok": False, "error": f"websockets missing: {exc}", "n_events": 0}

    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    errors: list[str] = []
    t0 = time.time()
    deadline = t0 + max(1.0, float(seconds))
    try:
        async with websockets.connect(WS_URL, ping_interval=20, ping_timeout=20, open_timeout=15) as ws:
            with out.open("a", encoding="utf-8") as fh:
                while time.time() < deadline and n < max_events:
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        break
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=min(30.0, remaining + 0.1))
                    except asyncio.TimeoutError:
                        continue
                    recv_ts = time.time()
                    try:
                        payload = json.loads(raw)
                    except json.JSONDecodeError as exc:
                        errors.append(f"json:{exc}")
                        continue
                    row = {
                        "ts": _iso(recv_ts),
                        "ts_epoch": round(recv_ts, 6),
                        "event": payload,
                        "src": "um_forceOrder",
                    }
                    fh.write(json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n")
                    fh.flush()
                    n += 1
    except Exception as exc:  # noqa: BLE001 — research collector; report and continue
        errors.append(f"{type(exc).__name__}:{exc}")
        return {
            "ok": False,
            "error": str(exc),
            "errors": errors,
            "n_events": n,
            "elapsed_s": round(time.time() - t0, 2),
            "out": str(out),
        }
    return {
        "ok": True,
        "n_events": n,
        "elapsed_s": round(time.time() - t0, 2),
        "out": str(out),
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=90.0)
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "out" / "um_force_orders_sample.jsonl",
    )
    p.add_argument("--max-events", type=int, default=500)
    args = p.parse_args(argv)
    result = asyncio.run(
        collect(seconds=args.seconds, out=args.out, max_events=args.max_events)
    )
    print(json.dumps(result, indent=2))
    return 0 if result.get("ok") or int(result.get("n_events") or 0) > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
