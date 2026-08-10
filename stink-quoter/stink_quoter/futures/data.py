"""PF_ historical data: charts OHLC + funding + spot-flow hybrid.

Sources
-------
- OHLC: public ``GET /api/charts/v1/trade/{symbol}/{resolution}`` (paginated, ≤2000/call)
- Funding: public ``GET /derivatives/api/v3/historical-funding-rates?symbol=``
- Aggressor flow / profile: **spot** ``2026Q*`` trade zips (PF_ trade history API only
  returns ~100 recent fills — not usable for Q1 backtests)

Caches under ``~/.data/kraken-futures/`` (override with ``KRAKEN_FUTURES_DATA_ROOT``).
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from stink_quoter.data import Trades, load_trades
from stink_quoter.strategy.sim import DenseBars, densify_ohlcvt
from stink_quoter.data import Ohlcvt

from .markets import PF_TO_SPOT, RESEARCH_PF_SYMBOLS

CHARTS_BASE = "https://futures.kraken.com/api/charts/v1"
FUNDING_URL = "https://futures.kraken.com/derivatives/api/v3/historical-funding-rates"

DATA_GAPS: tuple[str, ...] = (
    "No local PF_ trade warehouse — charts OHLC + funding only from public API.",
    "Futures /derivatives/api/v3/history returns ~100 recent fills (not Q1 depth).",
    "Sell/buy flow and volume-profile info bars use spot 2026Q* trades as proxy.",
    "Mark candles available via charts/v1/mark but research uses trade candles for fills.",
    "Optimistic bar-touch fill model (same caveat as spot sim).",
)


def data_root() -> Path:
    return Path(
        os.environ.get(
            "KRAKEN_FUTURES_DATA_ROOT",
            str(Path.home() / ".data" / "kraken-futures"),
        )
    ).expanduser()


def _get_json(url: str, *, timeout: float = 60.0, retries: int = 4) -> dict[str, Any]:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "stink-quoter-futures-research/1.0"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            last = e
            time.sleep(0.5 * (2**attempt))
    assert last is not None
    raise last


def _to_unix(ts: str | int | float | None) -> int | None:
    if ts is None:
        return None
    if isinstance(ts, (int, float)):
        return int(ts)
    s = str(ts).strip()
    if s.isdigit():
        return int(s)
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


@dataclass(frozen=True, slots=True)
class FundingSeries:
    symbol: str
    ts: np.ndarray  # int64 unix seconds (hour)
    funding_rate: np.ndarray
    relative_rate: np.ndarray

    def __len__(self) -> int:
        return int(self.ts.shape[0])

    def slice(self, start: int | None, end: int | None) -> FundingSeries:
        m = np.ones(len(self), dtype=bool)
        if start is not None:
            m &= self.ts >= int(start)
        if end is not None:
            m &= self.ts < int(end)
        return FundingSeries(
            symbol=self.symbol,
            ts=self.ts[m],
            funding_rate=self.funding_rate[m],
            relative_rate=self.relative_rate[m],
        )


def fetch_funding(symbol: str, *, use_cache: bool = True) -> FundingSeries:
    """Download (or load cached) historical funding for a PF_ symbol."""
    root = data_root() / "funding"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{symbol}.npz"
    if use_cache and path.is_file():
        z = np.load(path)
        return FundingSeries(
            symbol=symbol,
            ts=z["ts"].astype(np.int64),
            funding_rate=z["funding_rate"].astype(np.float64),
            relative_rate=z["relative_rate"].astype(np.float64),
        )
    data = _get_json(f"{FUNDING_URL}?symbol={symbol}")
    rates = data.get("rates", [])
    ts_l: list[int] = []
    fr_l: list[float] = []
    rr_l: list[float] = []
    for row in rates:
        t = _to_unix(row.get("timestamp"))
        if t is None:
            continue
        ts_l.append(t)
        fr_l.append(float(row.get("fundingRate") or 0.0))
        rr_l.append(float(row.get("relativeFundingRate") or 0.0))
    order = np.argsort(np.asarray(ts_l, dtype=np.int64))
    series = FundingSeries(
        symbol=symbol,
        ts=np.asarray(ts_l, dtype=np.int64)[order],
        funding_rate=np.asarray(fr_l, dtype=np.float64)[order],
        relative_rate=np.asarray(rr_l, dtype=np.float64)[order],
    )
    np.savez_compressed(
        path,
        ts=series.ts,
        funding_rate=series.funding_rate,
        relative_rate=series.relative_rate,
    )
    return series


def fetch_ohlc(
    symbol: str,
    *,
    start: str | int = "2026-01-01",
    end: str | int = "2026-04-01",
    resolution: str = "1m",
    tick_type: Literal["trade", "mark"] = "trade",
    use_cache: bool = True,
    sleep_s: float = 0.05,
) -> Ohlcvt:
    """Paginate charts API into a contiguous OHLC series; cache as npz."""
    start_u = _to_unix(start)
    end_u = _to_unix(end)
    assert start_u is not None and end_u is not None
    root = data_root() / "ohlc" / tick_type / resolution
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{symbol}_{start_u}_{end_u}.npz"
    if use_cache and path.is_file():
        z = np.load(path)
        return Ohlcvt(
            pair=symbol,
            interval=1 if resolution == "1m" else int(resolution.rstrip("mhd")),
            ts=z["ts"].astype(np.int64),
            open=z["open"].astype(np.float64),
            high=z["high"].astype(np.float64),
            low=z["low"].astype(np.float64),
            close=z["close"].astype(np.float64),
            volume=z["volume"].astype(np.float64),
            trades=z["trades"].astype(np.int64) if "trades" in z.files else np.zeros(len(z["ts"]), dtype=np.int64),
        )

    all_rows: list[dict[str, Any]] = []
    cursor = start_u
    while cursor < end_u:
        url = (
            f"{CHARTS_BASE}/{tick_type}/{symbol}/{resolution}"
            f"?from={cursor}&to={end_u}"
        )
        payload = _get_json(url)
        candles = payload.get("candles") or []
        if not candles:
            break
        for c in candles:
            t_ms = int(c["time"])
            t = t_ms // 1000
            if t < start_u or t >= end_u:
                continue
            all_rows.append(c)
        last_t = int(candles[-1]["time"]) // 1000
        more = bool(payload.get("more_candles"))
        nxt = last_t + 60  # 1m step; OK for 1m research resolution
        if resolution != "1m":
            # coarse: advance by last candle + 1 unit
            nxt = last_t + 1
        if not more or nxt <= cursor:
            break
        cursor = nxt
        time.sleep(sleep_s)

    if not all_rows:
        empty = np.empty(0, dtype=np.float64)
        return Ohlcvt(
            pair=symbol,
            interval=1,
            ts=np.empty(0, dtype=np.int64),
            open=empty,
            high=empty,
            low=empty,
            close=empty,
            volume=empty,
            trades=np.empty(0, dtype=np.int64),
        )

    # Dedup by timestamp
    by_t: dict[int, dict[str, Any]] = {}
    for c in all_rows:
        by_t[int(c["time"]) // 1000] = c
    ts = np.asarray(sorted(by_t), dtype=np.int64)
    open_ = np.asarray([float(by_t[t]["open"]) for t in ts], dtype=np.float64)
    high = np.asarray([float(by_t[t]["high"]) for t in ts], dtype=np.float64)
    low = np.asarray([float(by_t[t]["low"]) for t in ts], dtype=np.float64)
    close = np.asarray([float(by_t[t]["close"]) for t in ts], dtype=np.float64)
    volume = np.asarray([float(by_t[t]["volume"]) for t in ts], dtype=np.float64)
    trades = np.zeros(len(ts), dtype=np.int64)
    np.savez_compressed(
        path,
        ts=ts,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        trades=trades,
    )
    return Ohlcvt(
        pair=symbol,
        interval=1,
        ts=ts,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        trades=trades,
    )


def overlay_spot_flow(bars: DenseBars, spot_trades: Trades) -> DenseBars:
    """Replace sell/buy vol on dense bars using spot aggressor sides."""
    n = len(bars)
    if n == 0 or len(spot_trades) == 0:
        return bars
    step = max(1, int(bars.bar_minutes)) * 60
    t0 = int(bars.ts[0])
    sell_vol = np.zeros(n, dtype=np.float64)
    buy_vol = np.zeros(n, dtype=np.float64)
    tb = (
        np.floor(np.asarray(spot_trades.ts, dtype=np.float64) / float(step)).astype(np.int64)
    ) * step
    gi = ((tb - t0) // step).astype(np.int64)
    gok = (gi >= 0) & (gi < n)
    side = spot_trades.side
    is_s = side == "s"
    is_b = side == "b"
    np.add.at(sell_vol, gi[gok & is_s], spot_trades.volume[gok & is_s])
    np.add.at(buy_vol, gi[gok & is_b], spot_trades.volume[gok & is_b])
    return DenseBars(
        pair=bars.pair,
        ts=bars.ts,
        open=bars.open,
        high=bars.high,
        low=bars.low,
        close=bars.close,
        volume=bars.volume,
        sell_vol=sell_vol,
        buy_vol=buy_vol,
        bar_minutes=bars.bar_minutes,
    )


def load_pf_dense_bars(
    symbol: str,
    *,
    start: str | int = "2026-01-01",
    end: str | int = "2026-04-01",
    use_cache: bool = True,
    spot_flow: bool = True,
) -> tuple[DenseBars, FundingSeries]:
    """PF_ trade OHLC densified + optional spot flow overlay + funding slice."""
    ohlc = fetch_ohlc(symbol, start=start, end=end, use_cache=use_cache)
    bars = densify_ohlcvt(ohlc, trades=None, bar_minutes=1)
    start_u = _to_unix(start) or 0
    end_u = _to_unix(end)
    funding = fetch_funding(symbol, use_cache=use_cache).slice(start_u, end_u)
    if spot_flow:
        spot = PF_TO_SPOT.get(symbol)
        if spot:
            tr = load_trades(spot, start=start, end=end, source="local", limit=None)
            bars = overlay_spot_flow(bars, tr)
    return bars, funding


def ensure_research_cache(
    symbols: tuple[str, ...] = RESEARCH_PF_SYMBOLS,
    *,
    start: str = "2026-01-01",
    end: str = "2026-04-01",
) -> dict[str, dict[str, Any]]:
    """Download OHLC + funding for the research universe; return status."""
    status: dict[str, dict[str, Any]] = {}
    for sym in symbols:
        try:
            ohlc = fetch_ohlc(sym, start=start, end=end, use_cache=True)
            fund = fetch_funding(sym, use_cache=True)
            status[sym] = {
                "ok": True,
                "n_bars": len(ohlc),
                "n_funding": len(fund),
                "first_ts": int(ohlc.ts[0]) if len(ohlc) else None,
                "last_ts": int(ohlc.ts[-1]) if len(ohlc) else None,
            }
            print(
                f"{sym}: bars={len(ohlc)} funding={len(fund)}",
                flush=True,
            )
        except Exception as e:
            status[sym] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            print(f"{sym}: FAIL {e}", flush=True)
    return status
