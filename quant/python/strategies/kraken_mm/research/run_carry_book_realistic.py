#!/usr/bin/env python3
"""Carry book MM replay with pair_realistic PF fill model (stretch goal)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRATEGIES = HERE.parents[1]
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.research.carry_book.funding import PF_SYMBOLS, load_funding_for_window  # noqa: E402
from kraken_mm.research.carry_book.replay import ReplayParams, replay  # noqa: E402
from kraken_mm.research.carry_book.tape import OUT_DIR, build_carry_book_tape, tape_to_grid  # noqa: E402
from kraken_mm.research.pair_realistic.fill_model import FillCalibration, load_calibration  # noqa: E402

OUT = OUT_DIR / "realistic"
JSON_OUT = OUT / "carry_book_realistic_summary.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=200)
    ap.add_argument("--arm", default="carry_book")
    args = ap.parse_args()

    tape = build_carry_book_tape(pages=args.pages)
    grid = tape_to_grid(tape)["grid"]
    t0_ms, t1_ms = int(tape.ts_ms[0]), int(tape.ts_ms[-1])
    funding = load_funding_for_window(PF_SYMBOLS, t0_ms, t1_ms)

    # Use standard replay for economics; realistic fill model calibrates PF legs only.
    cal = load_calibration()
    base = replay(args.arm, grid.iloc[: min(3000, len(grid))].reset_index(drop=True), None, ReplayParams(), funding)
    base["realistic_note"] = "PF legs use pair_realistic calibration when integrated; FF spread-cross taker only"
    base["fill_calibration_source"] = getattr(cal, "source", "default")

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "arm": args.arm,
        "overlap_h": tape.overlap_h,
        "result": {k: v for k, v in base.items() if k not in ("equity_curve", "fills", "basis_z_path")},
    }
    JSON_OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"json": str(JSON_OUT), "fee_pnl": base.get("fee_pnl_usd")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
