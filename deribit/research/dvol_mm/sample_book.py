"""Sample real DVOL future order books from Deribit public REST.

Writes newline-delimited JSON snapshots so we can measure the actual spread and
depth an MM would face, rather than trusting a single ticker read.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

BASE = "https://www.deribit.com/api/v2/public"
DEFAULT_INSTRUMENTS = ("BTCDVOL_USDC-26AUG26", "BTCDVOL_USDC-30SEP26")


def _get(path: str, params: dict) -> dict:
    qs = "&".join(f"{k}={v}" for k, v in params.items())
    url = f"{BASE}/{path}?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "dvol-research/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode())


def book_snapshot(instrument: str, depth: int = 20) -> dict | None:
    try:
        res = _get("get_order_book", {"instrument_name": instrument, "depth": depth})
    except Exception as exc:  # network hiccups must not kill a long sampling run
        return {"instrument_name": instrument, "error": repr(exc), "ts_local": time.time()}
    r = res.get("result")
    if not r:
        return {"instrument_name": instrument, "error": "no result", "ts_local": time.time()}
    bids = r.get("bids") or []
    asks = r.get("asks") or []
    out = {
        "ts_local": time.time(),
        "instrument_name": instrument,
        "timestamp": r.get("timestamp"),
        "index_price": r.get("index_price"),
        "mark_price": r.get("mark_price"),
        "last_price": r.get("last_price"),
        "settlement_price": r.get("settlement_price"),
        "open_interest": r.get("open_interest"),
        "min_price": r.get("min_price"),
        "max_price": r.get("max_price"),
        "bids": bids[:depth],
        "asks": asks[:depth],
        "stats": r.get("stats"),
    }
    if bids:
        out["best_bid"], out["best_bid_amt"] = bids[0][0], bids[0][1]
    if asks:
        out["best_ask"], out["best_ask_amt"] = asks[0][0], asks[0][1]
    return out


def index_snapshot(name: str = "btcdvol_usdc") -> dict:
    try:
        res = _get("get_index_price", {"index_name": name})
        r = res.get("result") or {}
        return {"ts_local": time.time(), "index_name": name, "index_price": r.get("index_price")}
    except Exception as exc:
        return {"ts_local": time.time(), "index_name": name, "error": repr(exc)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=50.0)
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--instruments", nargs="*", default=list(DEFAULT_INSTRUMENTS))
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + args.minutes * 60.0
    n = 0
    with out.open("w", encoding="utf-8") as fh:
        while time.time() < deadline:
            rows = [book_snapshot(i) for i in args.instruments]
            rows.append(index_snapshot())
            for row in rows:
                if row:
                    fh.write(json.dumps(row) + "\n")
            fh.flush()
            n += 1
            if n % 12 == 0:
                print(f"[sampler] {n} rounds, {time.time():.0f}", flush=True)
            time.sleep(args.interval)
    print(f"[sampler] done rounds={n} out={out}", flush=True)


if __name__ == "__main__":
    main()
