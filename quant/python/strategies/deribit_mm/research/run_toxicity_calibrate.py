#!/usr/bin/env python3
"""Toxicity weight calibration — needs enough fill+markout labels.

LIVE untouched. Exits non-zero documenting CH blockers until usable priced
fills and fills_markouts rows accumulate. See research/TOXICITY_PAPER_READY.md.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENV_PATH = Path.home() / ".env"
OUT = REPO / "research" / "toxicity_calibrate_blockers.json"


def load_dotenv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def main() -> int:
    blockers: list[str] = []
    meta: dict = {
        "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "live_unchanged": True,
        "status": "blocked",
    }
    env = load_dotenv(ENV_PATH)
    if not env.get("CLICKHOUSE_HOST"):
        blockers.append("CLICKHOUSE_HOST unset in ~/.env")
        meta["blockers"] = blockers
        OUT.write_text(json.dumps(meta, indent=2) + "\n")
        print("BLOCKED:", "; ".join(blockers))
        return 2

    try:
        from clickhouse_driver import Client
    except ImportError:
        blockers.append("clickhouse_driver not installed")
        meta["blockers"] = blockers
        OUT.write_text(json.dumps(meta, indent=2) + "\n")
        print("BLOCKED:", "; ".join(blockers))
        return 2

    c = Client(
        host=env["CLICKHOUSE_HOST"],
        port=int(env.get("CLICKHOUSE_PORT", "9000")),
        user=env["CLICKHOUSE_USER"],
        password=env["CLICKHOUSE_PASSWORD"],
        connect_timeout=5,
    )

    n_fills = int(c.execute("SELECT count() FROM deribit_mm.fills")[0][0])
    n_usable = int(
        c.execute(
            """
            SELECT count() FROM deribit_mm.fills
            WHERE price > 0 AND amount > 0
              AND instrument != '' AND side IN ('buy','sell','Buy','Sell')
              AND src NOT IN ('smoke')
            """
        )[0][0]
    )
    n_quotes = int(c.execute("SELECT count() FROM deribit_mm.quote_snapshots")[0][0])
    has_markout = False
    n_markouts = 0
    n_markouts_complete = 0
    try:
        n_markouts = int(c.execute("SELECT count() FROM deribit_mm.fills_markouts")[0][0])
        n_markouts_complete = int(
            c.execute(
                """
                SELECT count() FROM deribit_mm.fills_markouts
                WHERE mid_at_fill > 0 AND markout_5s_bps IS NOT NULL
                  AND src NOT IN ('smoke')
                """
            )[0][0]
        )
        has_markout = True
    except Exception as exc:
        has_markout = False
        meta["fills_markouts_error"] = str(exc)

    meta["deribit_mm_fills"] = n_fills
    meta["usable_priced_fills"] = n_usable
    meta["quote_snapshots"] = n_quotes
    meta["fills_markouts_table"] = has_markout
    meta["fills_markouts_rows"] = n_markouts
    meta["fills_markouts_complete_5s"] = n_markouts_complete

    if n_usable < 200:
        blockers.append(
            f"usable priced fills={n_usable} < 200 "
            f"(total fills={n_fills}; many size_delta/notify rows lack price/side)"
        )
    if not has_markout:
        blockers.append(
            "no deribit_mm.fills_markouts table (ensure runner markout logger + CH)"
        )
    elif n_markouts_complete < 50:
        blockers.append(
            f"fills_markouts complete_5s={n_markouts_complete} < 50 "
            f"(total markout rows={n_markouts}; wait for fills to age +5s; "
            f"filter live=0/1 as needed)"
        )
    if n_quotes == 0:
        blockers.append("quote_snapshots empty — cannot attribute tox widen/pause at fill")

    meta["blockers"] = blockers
    if blockers:
        OUT.write_text(json.dumps(meta, indent=2) + "\n")
        print("BLOCKED: toxicity calibration")
        for b in blockers:
            print(" -", b)
        print("wrote", OUT)
        return 2

    meta["status"] = "ready_to_fit"
    OUT.write_text(json.dumps(meta, indent=2) + "\n")
    print("OK: labels present — implement fit path next")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
