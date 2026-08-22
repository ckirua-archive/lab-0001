"""Harvest HYPE paper journal + public Hyperliquid tape (CH + candles)."""

from __future__ import annotations

import json
import re
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from hype_mm.research.ch_client import make_client

INSTRUMENT_KEY = "perp:HYPE"
HL_INFO = "https://api.hyperliquid.xyz/info"
PAPER_UNIT = "hype-mm-paper"


_QUOTE_RE = re.compile(r"quote\s+(\{.*\})\s*$")
_FILL_RE = re.compile(r"paper_fill\s+(\{.*\})\s*$")


def harvest_paper_journal(since: str = "7 days ago") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse quote / paper_fill JSON lines from hype-mm-paper journal."""
    proc = subprocess.run(
        [
            "journalctl",
            "--user",
            "-u",
            PAPER_UNIT,
            "--since",
            since,
            "-o",
            "cat",
            "--no-pager",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    quotes: list[dict[str, Any]] = []
    fills: list[dict[str, Any]] = []
    for line in (proc.stdout or "").splitlines():
        mq = _QUOTE_RE.search(line)
        if mq:
            try:
                row = json.loads(mq.group(1))
            except json.JSONDecodeError:
                continue
            quotes.append(row)
            continue
        mf = _FILL_RE.search(line)
        if mf:
            try:
                row = json.loads(mf.group(1))
            except json.JSONDecodeError:
                continue
            fills.append(row)
    qdf = pd.DataFrame(quotes)
    fdf = pd.DataFrame(fills)
    if not qdf.empty and "ts" in qdf.columns:
        qdf["ts"] = pd.to_datetime(qdf["ts"], utc=True, errors="coerce")
        qdf = qdf.dropna(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    if not fdf.empty and "ts" in fdf.columns:
        # paper fills store unix seconds
        fdf["ts"] = pd.to_datetime(fdf["ts"], unit="s", utc=True, errors="coerce")
        fdf = fdf.dropna(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    return qdf, fdf


def load_ch_trades(
    *,
    instrument_key: str = INSTRUMENT_KEY,
    limit: int | None = None,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> pd.DataFrame:
    client = make_client()
    where = ["instrument_key = %(k)s"]
    params: dict[str, Any] = {"k": instrument_key}
    if start_ms is not None:
        where.append("received_at_ms >= %(lo)s")
        params["lo"] = int(start_ms)
    if end_ms is not None:
        where.append("received_at_ms <= %(hi)s")
        params["hi"] = int(end_ms)
    lim = f" LIMIT {int(limit)}" if limit else ""
    sql = (
        "SELECT received_at_ms, exchange_ts_ms, price, size, side, trade_id "
        f"FROM hyperliquid.trades WHERE {' AND '.join(where)} "
        f"ORDER BY received_at_ms{lim}"
    )
    rows = client.execute(sql, params)
    df = pd.DataFrame(
        rows,
        columns=["received_at_ms", "exchange_ts_ms", "price", "size", "side", "trade_id"],
    )
    if df.empty:
        return df
    for col in ("price", "size"):
        df[col] = df[col].astype(float)
    df["side"] = df["side"].astype(str).str.lower()
    df["ts_ms"] = df["exchange_ts_ms"].fillna(df["received_at_ms"]).astype("int64")
    df["instrument"] = instrument_key
    return df.sort_values("ts_ms").reset_index(drop=True)


def load_ch_books(
    *,
    instrument_key: str = INSTRUMENT_KEY,
    limit: int | None = None,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> pd.DataFrame:
    client = make_client()
    where = ["instrument_key = %(k)s"]
    params: dict[str, Any] = {"k": instrument_key}
    if start_ms is not None:
        where.append("received_at_ms >= %(lo)s")
        params["lo"] = int(start_ms)
    if end_ms is not None:
        where.append("received_at_ms <= %(hi)s")
        params["hi"] = int(end_ms)
    lim = f" LIMIT {int(limit)}" if limit else ""
    sql = (
        "SELECT received_at_ms, exchange_ts_ms, bids_json, asks_json "
        f"FROM hyperliquid.book_snapshots WHERE {' AND '.join(where)} "
        f"ORDER BY received_at_ms{lim}"
    )
    rows = client.execute(sql, params)
    out: list[dict[str, Any]] = []
    for recv, exch, bids_json, asks_json in rows:
        try:
            bids = json.loads(bids_json) or []
            asks = json.loads(asks_json) or []
        except json.JSONDecodeError:
            continue
        if not bids or not asks:
            continue
        bid = float(bids[0]["price"])
        ask = float(asks[0]["price"])
        if bid <= 0 or ask <= bid:
            continue
        mid = 0.5 * (bid + ask)
        ts_ms = int(exch) if exch else int(recv)
        out.append(
            {
                "ts_ms": ts_ms,
                "received_at_ms": int(recv),
                "bid": bid,
                "ask": ask,
                "mid": mid,
                "bid_sz": float(bids[0].get("size") or 0.0),
                "ask_sz": float(asks[0].get("size") or 0.0),
                "book_spread_bps": (ask - bid) / mid * 1e4,
                "instrument": instrument_key,
            }
        )
    return pd.DataFrame(out).sort_values("ts_ms").reset_index(drop=True)


def load_ch_funding(
    *,
    instrument_key: str = INSTRUMENT_KEY,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> pd.DataFrame:
    client = make_client()
    where = ["instrument_key = %(k)s", "funding IS NOT NULL"]
    params: dict[str, Any] = {"k": instrument_key}
    if start_ms is not None:
        where.append("received_at_ms >= %(lo)s")
        params["lo"] = int(start_ms)
    if end_ms is not None:
        where.append("received_at_ms <= %(hi)s")
        params["hi"] = int(end_ms)
    sql = (
        "SELECT received_at_ms, toFloat64(funding) AS funding, "
        "toFloat64(mark_price) AS mark_price "
        f"FROM hyperliquid.asset_contexts WHERE {' AND '.join(where)} "
        "ORDER BY received_at_ms"
    )
    rows = client.execute(sql, params)
    df = pd.DataFrame(rows, columns=["ts_ms", "funding", "mark_price"])
    if df.empty:
        return df
    return df.sort_values("ts_ms").reset_index(drop=True)


def coverage_summary(instrument_key: str = INSTRUMENT_KEY) -> dict[str, Any]:
    client = make_client()
    out: dict[str, Any] = {"instrument_key": instrument_key}
    for table in ("trades", "book_snapshots", "mids", "asset_contexts"):
        row = client.execute(
            f"SELECT count(), min(received_at_ms), max(received_at_ms) "
            f"FROM hyperliquid.{table} WHERE instrument_key = %(k)s",
            {"k": instrument_key},
        )[0]
        n, lo, hi = int(row[0]), row[1], row[2]
        out[table] = {
            "n": n,
            "min_ms": int(lo) if lo is not None else None,
            "max_ms": int(hi) if hi is not None else None,
            "min_iso": (
                datetime.fromtimestamp(lo / 1000, tz=timezone.utc).isoformat()
                if lo
                else None
            ),
            "max_iso": (
                datetime.fromtimestamp(hi / 1000, tz=timezone.utc).isoformat()
                if hi
                else None
            ),
        }
    qdf, fdf = harvest_paper_journal()
    out["paper_journal"] = {
        "quotes": int(len(qdf)),
        "fills": int(len(fdf)),
        "quote_ts_min": str(qdf["ts"].min()) if not qdf.empty else None,
        "quote_ts_max": str(qdf["ts"].max()) if not qdf.empty else None,
    }
    return out


def fetch_public_candles(
    coin: str = "HYPE",
    *,
    interval: str = "1m",
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> pd.DataFrame:
    """HL public candleSnapshot (recent window; complements stale CH tick tape)."""
    end_ms = int(end_ms or int(datetime.now(timezone.utc).timestamp() * 1000))
    start_ms = int(start_ms or 0)
    body = json.dumps(
        {
            "type": "candleSnapshot",
            "req": {
                "coin": coin,
                "interval": interval,
                "startTime": start_ms,
                "endTime": end_ms,
            },
        }
    ).encode()
    req = urllib.request.Request(
        HL_INFO,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "hype-mm-research/1.0"},
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw = json.loads(resp.read().decode())
    rows = []
    for c in raw or []:
        rows.append(
            {
                "ts_ms": int(c["t"]),
                "open": float(c["o"]),
                "high": float(c["h"]),
                "low": float(c["l"]),
                "close": float(c["c"]),
                "volume": float(c.get("v") or 0),
                "n_trades": int(c.get("n") or 0),
                "coin": coin,
            }
        )
    return pd.DataFrame(rows).sort_values("ts_ms").reset_index(drop=True)


def save_harvest_cache(
    out_dir: str | Path,
    *,
    books: pd.DataFrame | None = None,
    trades: pd.DataFrame | None = None,
    funding: pd.DataFrame | None = None,
    paper_quotes: pd.DataFrame | None = None,
    paper_fills: pd.DataFrame | None = None,
    candles: pd.DataFrame | None = None,
    coverage: dict[str, Any] | None = None,
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if books is not None and not books.empty:
        books.to_parquet(out / "books.parquet", index=False)
    if trades is not None and not trades.empty:
        trades.to_parquet(out / "trades.parquet", index=False)
    if funding is not None and not funding.empty:
        funding.to_parquet(out / "funding.parquet", index=False)
    if paper_quotes is not None and not paper_quotes.empty:
        paper_quotes.to_parquet(out / "paper_quotes.parquet", index=False)
    if paper_fills is not None and not paper_fills.empty:
        paper_fills.to_parquet(out / "paper_fills.parquet", index=False)
    if candles is not None and not candles.empty:
        candles.to_parquet(out / "candles_1m.parquet", index=False)
    if coverage is not None:
        (out / "coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")
    return out
