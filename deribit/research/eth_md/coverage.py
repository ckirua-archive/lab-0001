"""Coverage / gap CLI for deribit_eth (≥72h gate) + Binance ETHUSDT freshness."""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

from . import DATABASE, ETH_INSTRUMENT_KEYS, ETH_INSTRUMENTS, INDEX_NAME
from .ch import ch_client, load_dotenv

GATE_HOURS = 72.0
BINANCE_SYMBOL = "ETHUSDT"


def _age_h(now_ms: int, ts_ms: int | None) -> float | None:
    if ts_ms is None:
        return None
    return (now_ms - int(ts_ms)) / 3.6e6


def per_instrument_stats(client: Any, keys: list[str]) -> list[dict[str, Any]]:
    rows = client.execute(
        """
        SELECT
            instrument_key,
            count() AS n,
            min(received_at_ms) AS min_ts,
            max(received_at_ms) AS max_ts
        FROM book_snapshots
        WHERE instrument_key IN %(keys)s
        GROUP BY instrument_key
        """,
        {"keys": keys},
    )
    book = {r[0]: {"n": int(r[1]), "min_ts": int(r[2]), "max_ts": int(r[3])} for r in rows}

    trows = client.execute(
        """
        SELECT
            instrument_key,
            count() AS n,
            min(received_at_ms) AS min_ts,
            max(received_at_ms) AS max_ts
        FROM trades
        WHERE instrument_key IN %(keys)s
        GROUP BY instrument_key
        """,
        {"keys": keys},
    )
    trades = {r[0]: {"n": int(r[1]), "min_ts": int(r[2]), "max_ts": int(r[3])} for r in trows}

    # Max gap between consecutive book recv timestamps (per name, sampled via window).
    gap_rows = client.execute(
        """
        SELECT
            instrument_key,
            arrayMax(
                arrayFilter(
                    x -> x > 0 AND x < toUInt64(86400000 * 7),
                    arrayDifference(groupArray(received_at_ms))
                )
            ) AS max_gap_ms
        FROM (
            SELECT instrument_key, received_at_ms
            FROM book_snapshots
            WHERE instrument_key IN %(keys)s
            ORDER BY instrument_key, received_at_ms
        )
        GROUP BY instrument_key
        """,
        {"keys": keys},
    )
    gaps = {r[0]: int(r[1]) for r in gap_rows}

    out: list[dict[str, Any]] = []
    for name, key in zip(ETH_INSTRUMENTS, keys):
        b = book.get(key) or {"n": 0, "min_ts": None, "max_ts": None}
        t = trades.get(key) or {"n": 0, "min_ts": None, "max_ts": None}
        span_h = None
        if b["min_ts"] is not None and b["max_ts"] is not None and b["max_ts"] > b["min_ts"]:
            span_h = (b["max_ts"] - b["min_ts"]) / 3.6e6
        out.append(
            {
                "instrument": name,
                "instrument_key": key,
                "books": b["n"],
                "trades": t["n"],
                "books_min_ts": b["min_ts"],
                "books_max_ts": b["max_ts"],
                "trades_max_ts": t["max_ts"],
                "span_hours": span_h,
                "max_book_gap_ms": gaps.get(key),
                "gate_72h": bool(span_h is not None and span_h >= GATE_HOURS and b["n"] > 0 and t["n"] > 0),
            }
        )
    return out


def index_stats(client: Any) -> dict[str, Any]:
    rows = client.execute(
        """
        SELECT count(), min(received_at_ms), max(received_at_ms)
        FROM price_indexes
        WHERE index_name = %(n)s
        """,
        {"n": INDEX_NAME},
    )
    n, mn, mx = rows[0]
    return {
        "index_name": INDEX_NAME,
        "n": int(n),
        "min_ts": int(mn) if mn else None,
        "max_ts": int(mx) if mx else None,
    }


def feed_health(client: Any) -> dict[str, Any]:
    sub_n = int(client.execute("SELECT count() FROM subscription_events")[0][0])
    status = client.execute(
        "SELECT status, detail, received_at_ms FROM feed_status ORDER BY received_at_ms DESC LIMIT 5"
    )
    return {
        "subscription_events": sub_n,
        "feed_status_tail": [
            {"status": r[0], "detail": r[1], "received_at_ms": int(r[2])} for r in status
        ],
    }


def binance_ethusdt_freshness(client_default: Any, now_ms: int) -> dict[str, Any]:
    """Note Binance ETHUSDT mid freshness in binance.book_snapshots (research fair-mid dep)."""
    try:
        rows = client_default.execute(
            """
            SELECT count(), min(received_at_ms), max(received_at_ms)
            FROM binance.book_snapshots
            WHERE symbol = %(s)s
            """,
            {"s": BINANCE_SYMBOL},
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "symbol": BINANCE_SYMBOL,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "note": "binance.book_snapshots query failed; sim may fall back to Deribit local mid",
        }
    n, mn, mx = rows[0]
    mx_i = int(mx) if mx else None
    age_h = _age_h(now_ms, mx_i)
    # Fresh if last row within 1h; otherwise stale for live fair-mid.
    if mx_i is None or n == 0:
        status = "missing"
    elif age_h is not None and age_h <= 1.0:
        status = "fresh"
    elif age_h is not None and age_h <= 24.0:
        status = "stale_recent"
    else:
        status = "stale"
    note = (
        "binance-md-cpp on this host is forceOrder→SHM only (not CH book_snapshots). "
        "ETHUSDT CH books look stale for fair-mid; first bakeoff can fall back to Deribit local mid."
        if status in {"stale", "stale_recent", "missing"}
        else "ETHUSDT mids advancing in binance.book_snapshots."
    )
    return {
        "symbol": BINANCE_SYMBOL,
        "status": status,
        "n": int(n),
        "min_ts": int(mn) if mn else None,
        "max_ts": mx_i,
        "age_hours": age_h,
        "note": note,
    }


def run_coverage(*, database: str = DATABASE, gate_hours: float = GATE_HOURS) -> dict[str, Any]:
    load_dotenv()
    client = ch_client(database=database)
    now_ms = int(time.time() * 1000)
    keys = list(ETH_INSTRUMENT_KEYS)
    per = per_instrument_stats(client, keys)
    # Re-evaluate gate with custom hours
    for row in per:
        span = row.get("span_hours")
        row["gate_72h"] = bool(
            span is not None
            and span >= gate_hours
            and row["books"] > 0
            and row["trades"] > 0
        )
    idx = index_stats(client)
    health = feed_health(client)
    client.disconnect()

    root = ch_client(database="default")
    bn = binance_ethusdt_freshness(root, now_ms)
    root.disconnect()

    all_gate = all(r["gate_72h"] for r in per) and (idx["n"] > 0)
    return {
        "database": database,
        "now_ms": now_ms,
        "gate_hours": gate_hours,
        "gate_pass": all_gate,
        "instruments": per,
        "price_index": idx,
        "feed": health,
        "binance_ethusdt": bn,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="deribit_eth coverage / ≥72h gate")
    ap.add_argument("--database", default=DATABASE)
    ap.add_argument("--gate-hours", type=float, default=GATE_HOURS)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    report = run_coverage(database=args.database, gate_hours=args.gate_hours)
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(f"database={report['database']} gate_pass={report['gate_pass']} gate_h={report['gate_hours']}")
        print(f"{'instrument':<18} {'books':>10} {'trades':>10} {'span_h':>8} {'max_gap_ms':>12} {'max_ts':>16} gate")
        for r in report["instruments"]:
            span = f"{r['span_hours']:.2f}" if r["span_hours"] is not None else "-"
            gap = r["max_book_gap_ms"] if r["max_book_gap_ms"] is not None else "-"
            print(
                f"{r['instrument']:<18} {r['books']:>10} {r['trades']:>10} {span:>8} {gap!s:>12} "
                f"{r['books_max_ts'] or '-':>16} {'PASS' if r['gate_72h'] else 'WAIT'}"
            )
        idx = report["price_index"]
        print(f"price_index {idx['index_name']}: n={idx['n']} max_ts={idx['max_ts']}")
        feed = report["feed"]
        print(f"subscription_events={feed['subscription_events']}")
        bn = report["binance_ethusdt"]
        print(
            f"binance {bn['symbol']}: status={bn['status']} n={bn.get('n')} "
            f"age_h={bn.get('age_hours')} max_ts={bn.get('max_ts')}"
        )
        print(f"  note: {bn.get('note')}")
    return 0 if report["gate_pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
