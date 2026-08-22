"""Causal wick-tip outer quotes from recent Kraken Futures OHLC candles.

L0 stays join-BBO. Optional L1 sits near the last completed candle's high
(sell) / low (buy) — distances are wick magnitudes in bps, not fixed 50/150.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

BP = 1e-4
log = logging.getLogger("kraken_mm.wick_quote")

_DEFAULT_URL = "https://futures.kraken.com/api/charts/v1/trade/{symbol}/{interval}"


@dataclass(frozen=True)
class Candle:
    ts_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass(frozen=True)
class WickLevels:
    symbol: str
    mid: float
    high: float
    low: float
    upper_bps: float
    lower_bps: float
    range_bps: float
    candle_ts_ms: int
    n_candles: int
    source: str = "ohlc"

    @property
    def bid_px(self) -> float:
        """Buy stink near recent low."""
        return float(self.low)

    @property
    def ask_px(self) -> float:
        """Sell stink near recent high."""
        return float(self.high)


_cache: dict[str, tuple[float, list[Candle]]] = {}


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(float(raw))
    except ValueError:
        return default


def wick_enabled() -> bool:
    raw = os.environ.get("KRAKEN_MM_WICK_STINK", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def wick_min_bps() -> float:
    return max(0.0, _env_float("KRAKEN_MM_WICK_MIN_BPS", 8.0))


def wick_max_bps() -> float:
    return max(wick_min_bps(), _env_float("KRAKEN_MM_WICK_MAX_BPS", 80.0))


def wick_lookback() -> int:
    return max(1, _env_int("KRAKEN_MM_WICK_LOOKBACK", 3))


def wick_interval() -> str:
    return (os.environ.get("KRAKEN_MM_WICK_INTERVAL", "1m").strip() or "1m")


def wick_cache_s() -> float:
    return max(1.0, _env_float("KRAKEN_MM_WICK_CACHE_S", 15.0))


def parse_candles(payload: Any) -> list[Candle]:
    rows = payload.get("candles") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        return []
    out: list[Candle] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            ts = int(row.get("time") or row.get("timestamp") or 0)
            o = float(row["open"])
            h = float(row["high"])
            l = float(row["low"])
            c = float(row["close"])
            vol = float(row.get("volume") or 0.0)
        except (KeyError, TypeError, ValueError):
            continue
        if h < l or o <= 0 or h <= 0 or l <= 0 or c <= 0:
            continue
        out.append(Candle(ts, o, h, l, c, vol))
    out.sort(key=lambda x: x.ts_ms)
    return out


def fetch_candles(
    symbol: str,
    *,
    interval: str | None = None,
    count: int = 12,
    timeout_s: float = 5.0,
) -> list[Candle]:
    """Public charts REST; cached briefly to avoid hammering."""
    sym = str(symbol)
    iv = interval or wick_interval()
    key = f"{sym}:{iv}"
    now = time.monotonic()
    hit = _cache.get(key)
    if hit is not None and now - hit[0] < wick_cache_s():
        return list(hit[1])
    url = _DEFAULT_URL.format(symbol=sym, interval=iv) + f"?count={max(4, int(count))}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "kraken-mm-wick/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode())
        candles = parse_candles(payload)
        _cache[key] = (now, candles)
        return list(candles)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
        log.debug("wick candle fetch failed symbol=%s: %s", sym, e)
        if hit is not None:
            return list(hit[1])
        return []


def completed_candles(candles: list[Candle], *, now_ms: int | None = None) -> list[Candle]:
    """Drop the in-progress bar when possible (last bar still open)."""
    if not candles:
        return []
    if len(candles) == 1:
        return list(candles)
    last = candles[-1]
    ref = int(now_ms if now_ms is not None else time.time() * 1000)
    if ref - last.ts_ms < 55_000:
        return list(candles[:-1])
    return list(candles)


def wick_metrics(
    candles: list[Candle], *, lookback: int | None = None
) -> tuple[float, float, float, float, float, int]:
    """Return (high, low, upper_bps, lower_bps, range_bps, n) over lookback bars."""
    done = completed_candles(candles)
    n = min(len(done), lookback if lookback is not None else wick_lookback())
    if n <= 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0
    window = done[-n:]
    high = max(c.high for c in window)
    low = min(c.low for c in window)
    mid = 0.5 * (high + low)
    if mid <= 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0
    upper_bps = 0.0
    lower_bps = 0.0
    for c in window:
        m = 0.5 * (c.high + c.low)
        if m <= 0:
            continue
        upper_bps = max(upper_bps, max(0.0, c.high - max(c.open, c.close)) / m / BP)
        lower_bps = max(lower_bps, max(0.0, min(c.open, c.close) - c.low) / m / BP)
    range_bps = (high - low) / mid / BP
    return high, low, upper_bps, lower_bps, range_bps, n


def compute_wick_levels(
    symbol: str,
    *,
    mid: float,
    candles: list[Candle] | None = None,
    ref_bps_mid: float | None = None,
) -> WickLevels | None:
    """Build side-specific L1 targets from OHLC (or scaled PF wick bps)."""
    m = float(mid)
    if m <= 0:
        return None
    rows = candles if candles is not None else fetch_candles(symbol)
    high, low, upper_bps, lower_bps, range_bps, n = wick_metrics(rows)
    src = "ohlc"
    if n <= 0 and ref_bps_mid is not None and float(ref_bps_mid) > 0:
        half = float(ref_bps_mid)
        high = m * (1.0 + half * BP)
        low = m * (1.0 - half * BP)
        upper_bps = lower_bps = half
        range_bps = 2.0 * half
        n = 0
        src = "pf_bps_scale"
    if high <= 0 or low <= 0 or high <= low:
        return None
    max_bps = wick_max_bps()
    if (high - m) / m / BP > max_bps:
        high = m * (1.0 + max_bps * BP)
        upper_bps = min(upper_bps, max_bps)
    if (m - low) / m / BP > max_bps:
        low = m * (1.0 - max_bps * BP)
        lower_bps = min(lower_bps, max_bps)
    ts = rows[-1].ts_ms if rows else 0
    return WickLevels(
        symbol=str(symbol),
        mid=m,
        high=high,
        low=low,
        upper_bps=float(upper_bps),
        lower_bps=float(lower_bps),
        range_bps=float(range_bps),
        candle_ts_ms=int(ts),
        n_candles=int(n),
        source=src,
    )


def attach_stink_prices(
    *,
    mid: float,
    l0_bid: float | None,
    l0_ask: float | None,
    wick: WickLevels | None,
    tick: float,
    min_bps: float | None = None,
) -> tuple[float | None, float | None]:
    """Return (stink_bid, stink_ask) only when clearly outside L0 / min wick."""
    from kraken_mm.strategy.engine import tick_ceil, tick_floor

    if wick is None or mid <= 0:
        return None, None
    floor = wick_min_bps() if min_bps is None else max(0.0, float(min_bps))
    bid_px: float | None = None
    ask_px: float | None = None
    raw_bid = float(wick.bid_px)
    raw_ask = float(wick.ask_px)
    if raw_bid > 0 and (mid - raw_bid) / mid / BP >= floor:
        px = tick_floor(raw_bid, tick) if tick > 0 else raw_bid
        if l0_bid is None or px < float(l0_bid) - max(tick, 1e-9):
            bid_px = px
    if raw_ask > 0 and (raw_ask - mid) / mid / BP >= floor:
        px = tick_ceil(raw_ask, tick) if tick > 0 else raw_ask
        if l0_ask is None or px > float(l0_ask) + max(tick, 1e-9):
            ask_px = px
    return bid_px, ask_px
