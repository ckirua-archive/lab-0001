#!/usr/bin/env python3
"""Coverage gate for cross-sectional carry book (PF tape + FF BBO + funding)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRATEGIES = HERE.parents[1]
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.research.carry_book.funding import (  # noqa: E402
    PF_SYMBOLS,
    fetch_pf_funding_history,
    funding_summary,
)
from kraken_mm.research.carry_book.tape import (  # noqa: E402
    OUT_DIR,
    SYNTHETIC_FF_FAIL_FRAC,
    build_carry_book_tape,
    coverage_payload,
    write_coverage_artifacts,
)

MIN_OVERLAP_H = 24.0


def run_coverage_gate(*, pages: int = 800, refresh: bool = False) -> dict:
    gaps: list[str] = []
    tape = None
    gate = "FAIL"
    funding_meta: dict = {}
    try:
        tape = build_carry_book_tape(pages=pages, refresh=refresh)
        gaps.extend(list(tape.gaps))
        if tape.overlap_h < MIN_OVERLAP_H:
            gate = "FAIL"
            gaps.append(
                f"FAIL: aligned overlap {tape.overlap_h:.2f}h < min {MIN_OVERLAP_H}h — economic bakeoff blocked"
            )
        elif tape.synthetic_ff_frac > SYNTHETIC_FF_FAIL_FRAC:
            gate = "FAIL"
            gaps.append(
                f"FAIL: synthetic FF {tape.synthetic_ff_frac:.1%} > {SYNTHETIC_FF_FAIL_FRAC:.0%}"
            )
        else:
            gate = "PASS"

        t0_ms = int(tape.ts_ms[0])
        t1_ms = int(tape.ts_ms[-1])
        funding_events = {}
        for sym in PF_SYMBOLS:
            all_ev = fetch_pf_funding_history(sym, refresh=refresh)
            funding_events[sym] = [e for e in all_ev if t0_ms <= e.ts_ms <= t1_ms]
        funding_meta = funding_summary(funding_events)
        if any(funding_meta[s]["n"] == 0 for s in PF_SYMBOLS):
            gate = "FAIL"
            gaps.append("FAIL: missing PF funding events in overlap window")
    except Exception as exc:  # noqa: BLE001
        gate = "FAIL"
        gaps.append(f"tape build failed: {exc}")

    summary = coverage_payload(tape, pages=pages, gate=gate, gaps=gaps)
    summary["funding"] = funding_meta
    write_coverage_artifacts(summary, OUT_DIR)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Carry book data coverage gate")
    ap.add_argument("--pages", type=int, default=800)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    summary = run_coverage_gate(pages=args.pages, refresh=args.refresh)
    print(json.dumps({"gate": summary["gate"], "aligned": summary.get("aligned"), "gaps": summary["gaps"]}, indent=2))
    print(f"Wrote {OUT_DIR / 'coverage_summary.json'}")
    return 0 if summary["gate"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
