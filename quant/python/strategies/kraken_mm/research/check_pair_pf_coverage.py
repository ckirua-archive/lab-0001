#!/usr/bin/env python3
"""Phase 0 coverage gate — Kraken PF BTC+ETH tape contract."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

STRATEGIES = Path(__file__).resolve().parents[2]
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.research.pair_realistic.coverage import run_coverage_gate


def main() -> int:
    p = argparse.ArgumentParser(description="PF tape coverage gate for pair research")
    p.add_argument("--pages", type=int, default=800)
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--min-hours", type=float, default=24.0)
    args = p.parse_args()
    summary = run_coverage_gate(
        pages=args.pages, refresh=args.refresh, min_overlap_h=args.min_hours
    )
    out = Path(__file__).resolve().parent / "out" / "btc_eth_pair_inventory" / "realistic"
    print(json.dumps({"gate": summary["gate"], "aligned": summary.get("aligned"), "gaps": summary["gaps"]}, indent=2))
    print(f"Wrote {out / 'coverage_summary.json'}")
    print(f"Wrote {out / 'DATA_CONTRACT.md'}")
    return 0 if summary["gate"] != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
