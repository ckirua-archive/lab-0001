"""Read HIP-3 books/trades from ClickHouse `hyperliquid` (if present).

Kraken TradFi PF_*XUSD is **not** in `kraken_eu` (crypto + dated FF only).
This loader never synthesizes the missing Kraken leg.
"""

from __future__ import annotations

import json
from typing import Any

from hip3_kraken_arb.data.tardis import Quote, Trade


def _bbo_from_levels(bids_json: str, asks_json: str) -> tuple[float, float, float, float] | None:
    try:
        bids = json.loads(bids_json) or []
        asks = json.loads(asks_json) or []
    except json.JSONDecodeError:
        return None
    if not bids or not asks:
        return None
    bid = float(bids[0]["price"])
    ask = float(asks[0]["price"])
    bs = float(bids[0].get("size") or 0.0)
    az = float(asks[0].get("size") or 0.0)
    if bid <= 0 or ask <= 0:
        return None
    return bid, ask, bs, az


def hip3_instrument_key(underlying: str) -> str:
    return f"perp:xyz:{str(underlying).strip().upper()}"


def hip3_coverage(client: Any, underlying: str = "AAPL") -> dict[str, Any]:
    key = hip3_instrument_key(underlying)
    books = client.execute(
        "SELECT count() n, min(received_at_ms), max(received_at_ms) "
        "FROM hyperliquid.book_snapshots WHERE instrument_key = %(k)s",
        {"k": key},
    )
    trades = client.execute(
        "SELECT count() n FROM hyperliquid.trades WHERE instrument_key = %(k)s",
        {"k": key},
    )
    n_xyz = client.execute(
        "SELECT count() FROM hyperliquid.instruments WHERE dex = 'xyz' AND tradeable = 1"
    )
    n_k = client.execute(
        "SELECT count() FROM kraken_eu.book_snapshots "
        "WHERE symbol LIKE 'PF_%XUSD' OR symbol IN ('PF_EURUSD','PF_GBPUSD')"
    )
    b = books[0] if books else (0, None, None)
    return {
        "hip3_key": key,
        "hip3_book_rows": int(b[0]),
        "hip3_book_min_ms": b[1],
        "hip3_book_max_ms": b[2],
        "hip3_trade_rows": int(trades[0][0]) if trades else 0,
        "xyz_tradeable_markets": int(n_xyz[0][0]) if n_xyz else 0,
        "kraken_tradfi_book_rows": int(n_k[0][0]) if n_k else 0,
        "kraken_tradfi_in_kraken_eu": False,
    }


def load_hip3_quotes(
    client: Any,
    underlying: str,
    *,
    limit: int = 20_000,
) -> list[Quote]:
    key = hip3_instrument_key(underlying)
    rows = client.execute(
        "SELECT received_at_ms, exchange_ts_ms, bids_json, asks_json "
        "FROM hyperliquid.book_snapshots WHERE instrument_key = %(k)s "
        "ORDER BY received_at_ms DESC LIMIT %(n)s",
        {"k": key, "n": int(limit)},
    )
    out: list[Quote] = []
    for recv, exch, bids, asks in reversed(rows):
        bbo = _bbo_from_levels(str(bids), str(asks))
        if bbo is None:
            continue
        bid, ask, bs, az = bbo
        ts_ms = int(exch) if exch else int(recv)
        out.append(Quote(time_us=ts_ms * 1000, bid=bid, ask=ask, bid_size=bs, ask_size=az))
    return out


def load_hip3_trades(
    client: Any,
    underlying: str,
    *,
    limit: int = 20_000,
) -> list[Trade]:
    key = hip3_instrument_key(underlying)
    rows = client.execute(
        "SELECT received_at_ms, exchange_ts_ms, price, size, side "
        "FROM hyperliquid.trades WHERE instrument_key = %(k)s "
        "ORDER BY received_at_ms DESC LIMIT %(n)s",
        {"k": key, "n": int(limit)},
    )
    out: list[Trade] = []
    for recv, exch, px, sz, side in reversed(rows):
        ts_ms = int(exch) if exch else int(recv)
        out.append(
            Trade(
                time_us=ts_ms * 1000,
                side=str(side or "").lower(),
                price=float(px),
                amount=float(sz),
            )
        )
    return out
