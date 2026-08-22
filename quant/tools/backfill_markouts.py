#!/usr/bin/env python3
"""Compute `fills_markouts` retroactively from `fills` + `quote_snapshots`.

The live markout logger samples mid in-process at each horizon. This reproduces the
same quantity offline from stored quote snapshots, which is the only way to get
adverse-selection numbers for fills that happened before a writer existed
(`kraken_mm.fills_markouts` had no writer at all).

Mid at each horizon is the nearest quote snapshot within ``--tolerance-s``; a
horizon with no snapshot close enough is left NULL rather than guessed. Rows carry
the fill's ``dedupe_key`` so re-running is idempotent.

    python tools/backfill_markouts.py --venue kraken
    python tools/backfill_markouts.py --venue kraken --apply
"""

from __future__ import annotations

import argparse
import bisect
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO = Path(__file__).resolve().parents[1]
STRATEGIES = REPO / "python" / "strategies"
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from deribit_mm import clickhouse as dch  # noqa: E402
from deribit_mm.markout import signed_markout_bps  # noqa: E402
from kraken_mm import clickhouse as kch  # noqa: E402

log = logging.getLogger("backfill_markouts")

HORIZONS_S = (1.0, 5.0, 30.0)
VENUES = {"kraken": (kch, "kraken_mm"), "deribit": (dch, "deribit_mm")}


def _client(database: str) -> Any:
    from clickhouse_driver import Client

    dch._load_dotenv()
    return Client(
        host=os.environ["CLICKHOUSE_HOST"],
        port=int(os.environ.get("CLICKHOUSE_PORT", "9000")),
        user=os.environ.get("CLICKHOUSE_USER", "default"),
        password=os.environ.get("CLICKHOUSE_PASSWORD", ""),
        database=database,
        connect_timeout=10,
        send_receive_timeout=600,
    )


class MidSeries:
    """Per-instrument sorted mid series with nearest-sample lookup."""

    def __init__(self) -> None:
        self._ts: dict[str, list[float]] = {}
        self._mid: dict[str, list[float]] = {}

    def load(self, client: Any, database: str) -> int:
        rows = client.execute(
            f"SELECT instrument, ts, mid FROM {database}.quote_snapshots "
            "WHERE mid IS NOT NULL AND mid > 0 ORDER BY instrument, ts"
        )
        for instrument, ts, mid in rows:
            key = str(instrument)
            self._ts.setdefault(key, []).append(_epoch(ts))
            self._mid.setdefault(key, []).append(float(mid))
        return len(rows)

    def nearest(self, instrument: str, target: float, tolerance_s: float) -> float | None:
        ts = self._ts.get(instrument)
        if not ts:
            return None
        mids = self._mid[instrument]
        i = bisect.bisect_left(ts, target)
        best: tuple[float, float] | None = None
        for j in (i - 1, i):
            if 0 <= j < len(ts):
                d = abs(ts[j] - target)
                if best is None or d < best[0]:
                    best = (d, mids[j])
        if best is None or best[0] > tolerance_s:
            return None
        return best[1]


def _epoch(value: Any) -> float:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.timestamp()
    return float(value)


def build_rows(
    fills: Sequence[tuple[Any, ...]],
    names: Sequence[str],
    mids: MidSeries,
    *,
    tolerance_s: float,
    live_srcs: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    stats = {"fills": len(fills), "no_mid_at_fill": 0, "built": 0}
    out: list[dict[str, Any]] = []
    for row in fills:
        d = dict(zip(names, row))
        instrument = str(d.get("instrument") or "")
        side = str(d.get("side") or "").lower()
        if side not in ("buy", "sell") or not instrument:
            continue
        fill_ts = _epoch(d["ts"])
        mid0 = mids.nearest(instrument, fill_ts, tolerance_s)
        if mid0 is None or mid0 <= 0:
            stats["no_mid_at_fill"] += 1
            continue
        horizon_mids = {
            h: mids.nearest(instrument, fill_ts + h, tolerance_s) for h in HORIZONS_S
        }
        fee = d.get("fee_est_btc")
        if fee is None:
            fee = d.get("fee")
        amt = d.get("amount")
        if amt is None:
            amt = d.get("amount_btc")
        fee_bps = None
        if fee is not None and amt:
            try:
                px = float(d.get("price") or mid0 or 0.0)
                a = abs(float(amt))
                if a > 0.0 and px > 0.0:
                    # Kraken fee is USD; bps of notional = fee/(qty*px)/1e-4
                    fee_bps = (abs(float(fee)) / (a * px)) / 1e-4
            except (TypeError, ValueError, ZeroDivisionError):
                fee_bps = None
        src = str(d.get("src") or "")
        out.append(
            {
                "ts": d["ts"],
                "instrument": instrument,
                "side": side,
                "trade_id": str(d.get("trade_id") or ""),
                "price": float(d.get("price") or 0.0),
                "amount": float(d.get("amount") or 0.0),
                "amount_btc": amt_btc,
                "mid_at_fill": float(mid0),
                "mid_1s": horizon_mids[1.0],
                "mid_5s": horizon_mids[5.0],
                "mid_30s": horizon_mids[30.0],
                "markout_1s_bps": signed_markout_bps(
                    side=side, mid_at_fill=mid0, mid_later=horizon_mids[1.0]
                ),
                "markout_5s_bps": signed_markout_bps(
                    side=side, mid_at_fill=mid0, mid_later=horizon_mids[5.0]
                ),
                "markout_30s_bps": signed_markout_bps(
                    side=side, mid_at_fill=mid0, mid_later=horizon_mids[30.0]
                ),
                "fee_bps": fee_bps,
                "live": 1 if src in live_srcs else 0,
                "src": f"backfill:{src}" if src else "backfill",
                "dedupe_key": str(d.get("dedupe_key") or ""),
            }
        )
        stats["built"] += 1
    return out, stats


def run(venue: str, *, apply: bool, tolerance_s: float) -> dict[str, Any]:
    mod, database = VENUES[venue]
    client = _client(database)
    try:
        mids = MidSeries()
        n_quotes = mids.load(client, database)

        cols = [
            "ts", "instrument", "side", "price", "amount", "amount_btc",
            "fee", "fee_est_btc", "trade_id", "src", "dedupe_key",
        ]
        select = ", ".join(f"`{c}`" for c in cols)
        fills = client.execute(
            f"SELECT {select} FROM {database}.{mod.DEFAULT_FILLS_TABLE} FINAL "
            "WHERE src != 'smoke' ORDER BY ts"
        )
        # Kraken tags real venue fills by liquidity; Deribit's paper soak writes
        # src='paper' on quotes but its fills predate that split.
        live_srcs = {"maker", "taker", "takerAfterEdit", "live", "notify"}
        rows, stats = build_rows(
            fills, cols, mids, tolerance_s=tolerance_s, live_srcs=live_srcs
        )
        stats["quote_snapshots"] = n_quotes
        stats["with_5s"] = sum(1 for r in rows if r["markout_5s_bps"] is not None)
        stats["with_30s"] = sum(1 for r in rows if r["markout_30s_bps"] is not None)
        if apply and rows:
            tuples = [mod.markout_to_tuple(r) for r in rows]
            tuples = [t for t in tuples if t is not None]
            colnames = ", ".join(mod.MARKOUT_INSERT_COLUMNS)
            client.execute(
                f"INSERT INTO {database}.{mod.DEFAULT_MARKOUTS_TABLE} ({colnames}) VALUES",
                tuples,
            )
            client.execute(
                f"OPTIMIZE TABLE {database}.{mod.DEFAULT_MARKOUTS_TABLE} FINAL"
            )
            stats["inserted"] = len(tuples)
        return stats
    finally:
        try:
            client.disconnect()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--venue", choices=sorted(VENUES), action="append")
    p.add_argument("--apply", action="store_true")
    p.add_argument(
        "--tolerance-s",
        type=float,
        default=5.0,
        help="max distance from a quote snapshot to accept it as the mid",
    )
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    for venue in args.venue or sorted(VENUES):
        stats = run(venue, apply=args.apply, tolerance_s=args.tolerance_s)
        print(f"[{venue}] {stats}")
    if not args.apply:
        print("\nreport only — re-run with --apply to write rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
