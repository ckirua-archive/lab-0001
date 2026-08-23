#!/usr/bin/env python3
"""Materialize the causal ridge feature/label panel from ClickHouse.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  PYTHONPATH=/home/dev/dev/lab/quant/python/strategies \
    /home/dev/.venvs/dev/bin/python research/build_causal_ridge_panel.py

Does **not** touch LIVE / paper. Writes ``research/out/causal_ridge_panel/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
QUANT = Path("/home/dev/dev/lab/quant/python/strategies")
if str(QUANT) not in sys.path:
    sys.path.insert(0, str(QUANT))
if str(REPO / "research") not in sys.path:
    sys.path.insert(0, str(REPO / "research"))

import causal_ridge_panel as crp  # noqa: E402


def main() -> None:
    df, path, meta = crp.build_and_save_from_ch(decision_stride_ms=1000)
    print(json.dumps(meta, indent=2, default=str))
    if "split" in df.columns:
        print("splits:", df["split"].value_counts().to_dict())
    print("saved:", path)


if __name__ == "__main__":
    main()
