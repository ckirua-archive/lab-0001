#!/usr/bin/env python3
"""Summarize the append-only Kraken liquidity-anchor shadow JSONL."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("kraken_liquidity_anchors_shadow.jsonl"),
    )
    args = parser.parse_args()
    rows: list[dict[str, Any]] = []
    for line in args.path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("shadow") == 1 and row.get("instrument") == "PF_XBTUSD":
            rows.append(row)

    counts = Counter(str(row.get("event")) for row in rows)
    summaries = [row for row in rows if row.get("event") == "summary"]
    fills = sorted(
        {float(row["ts_epoch"]) for row in rows if row.get("event") == "hypothetical_fill"}
    )
    independent = 0
    previous: float | None = None
    for ts in fills:
        if previous is None or ts - previous > 60:
            independent += 1
        previous = ts
    markouts_30 = [
        float(row["markout_bps"])
        for row in rows
        if row.get("event") == "markout" and row.get("horizon_s") == 30
    ]
    fallback_violations = [
        row
        for row in rows
        if row.get("fallback_used") is True
        or row.get("source") in {"fixed_bps", "configured_fallback"}
    ]
    result = {
        "path": str(args.path),
        "rows": len(rows),
        "event_counts": dict(sorted(counts.items())),
        "latest_summary": summaries[-1] if summaries else None,
        "independent_fill_events_60s_cluster": independent,
        "markout_30s_n": len(markouts_30),
        "mean_markout_30s_bps": (
            sum(markouts_30) / len(markouts_30) if markouts_30 else None
        ),
        "mean_post_fee_markout_30s_bps": (
            sum(markouts_30) / len(markouts_30) - 2.0 if markouts_30 else None
        ),
        "fallback_violation_count": len(fallback_violations),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
