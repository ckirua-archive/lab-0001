#!/usr/bin/env python3
"""Harvest journal + CH perp:HYPE + public candles into research/out/harvest/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

STRATEGIES = Path(__file__).resolve().parents[2]
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from hype_mm.research.harvest import (
    coverage_summary,
    fetch_public_candles,
    harvest_paper_journal,
    load_ch_books,
    load_ch_funding,
    load_ch_trades,
    save_harvest_cache,
)

OUT = Path(__file__).resolve().parent / "out" / "harvest"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trade-limit", type=int, default=0, help="0 = all")
    ap.add_argument("--book-limit", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cov = coverage_summary()
    print(json.dumps(cov, indent=2))
    tlim = 50_000 if args.smoke else (args.trade_limit or None)
    blim = 10_000 if args.smoke else (args.book_limit or None)
    trades = load_ch_trades(limit=tlim)
    books = load_ch_books(limit=blim)
    # funding can be dense — downsample via query window matching books
    start = int(books["ts_ms"].min()) if not books.empty else None
    end = int(books["ts_ms"].max()) if not books.empty else None
    funding = load_ch_funding(start_ms=start, end_ms=end)
    if len(funding) > 200_000:
        funding = funding.iloc[:: max(1, len(funding) // 100_000)].reset_index(drop=True)
    pq, pf = harvest_paper_journal()
    candles = fetch_public_candles("HYPE", interval="1m")
    path = save_harvest_cache(
        OUT,
        books=books,
        trades=trades,
        funding=funding,
        paper_quotes=pq,
        paper_fills=pf,
        candles=candles,
        coverage=cov,
    )
    print(
        f"wrote {path} books={len(books)} trades={len(trades)} "
        f"funding={len(funding)} paper_q={len(pq)} paper_f={len(pf)} candles={len(candles)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
