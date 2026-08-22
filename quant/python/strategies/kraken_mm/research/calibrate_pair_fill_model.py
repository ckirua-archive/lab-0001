#!/usr/bin/env python3
"""Phase 2 — calibrate markout-conditioned fill model from CH."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

STRATEGIES = Path(__file__).resolve().parents[2]
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.research.pair_realistic.fill_model import calibrate_from_clickhouse, save_calibration

OUT = Path(__file__).resolve().parent / "out" / "btc_eth_pair_inventory" / "realistic"


def _render_fill_model_md(cal_json: dict) -> str:
    lines = [
        "# Fill model — markout-conditioned intensity",
        "",
        f"Generated: `{cal_json.get('generated_at')}`",
        "",
        "## Model",
        "",
        "P(fill | depth d, dt) = 1 - exp(-A * exp(-κ d) * dt * tox_mult)",
        "",
        "| instrument | side | A | κ | n_fills | converged |",
        "|------------|------|--:|--:|--------:|:---------:|",
    ]
    for inst, sides in (cal_json.get("instruments") or {}).items():
        for side, row in sides.items():
            lines.append(
                f"| {inst} | {side} | {row.get('A', 0):.6f} | {row.get('kappa', 0):.4f} | "
                f"{row.get('n_fills', 0)} | {row.get('converged')} |"
            )
    for g in cal_json.get("gaps") or []:
        lines.append(f"\nGap: {g}")
    return "\n".join(lines) + "\n"


def main() -> int:
    argparse.ArgumentParser().parse_args()
    cal = calibrate_from_clickhouse()
    cal.generated_at = datetime.now(timezone.utc).isoformat()
    path = save_calibration(cal, OUT / "fill_calibration.json")
    (OUT / "FILL_MODEL.md").write_text(_render_fill_model_md(cal.to_json()), encoding="utf-8")
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
