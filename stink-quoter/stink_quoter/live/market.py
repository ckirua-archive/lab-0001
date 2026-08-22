"""Kraken public REST market-data client (ticker / OHLC / trades).

Uses public endpoints only — no signing. RO keys are unused here but may be
wired later for authenticated balance checks outside this module.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from stink_quoter.data import resolve_pair
from stink_quoter.live.kraken_rest import RateLimitState, is_rate_limit_error

log = logging.getLogger("stink_quoter.live.market")

KRAKEN_PUBLIC = "https://api.kraken.com/0/public"

AcquireFn = Callable[[], Any]
RateLimitHook = Callable[[str, float], None]


@dataclass(slots=True)
class TickerSnap:
    pair: str
    mid: float
    bid: float
    ask: float
    last: float
    ts: float


def live_exit_ohlc(ticker: TickerSnap) -> tuple[float, float, float]:
    """Bid/ask/mid OHLC proxy for live trail evaluation.

    Do not use ``ticker.last`` alone for peak/trail — it can lag ``mid`` during
    fast moves and arm trail on a ghost spike (then market-exit below fill).
    """
    mid = float(ticker.mid)
    bid = float(ticker.bid) if float(ticker.bid) > 0 else mid
    ask = float(ticker.ask) if float(ticker.ask) > 0 else mid
    if bid > 0 and ask > 0 and bid > ask:
        bid, ask = ask, bid
    high = ask if ask > 0 else mid
    low = bid if bid > 0 else mid
    return high, low, mid


@dataclass(slots=True)
class TradeTick:
    price: float
    volume: float
    ts: float
    side: str  # 'b' / 's'


@dataclass(slots=True)
class OhlcBar:
    ts: int  # bar open unix seconds
    open: float
    high: float
    low: float
    close: float
    volume: float
    n_trades: int


class KrakenPublicClient:
    """Thin REST wrapper with retries / backoff for rate limits."""

    def __init__(
        self,
        *,
        base_url: str = KRAKEN_PUBLIC,
        timeout: float = 15.0,
        max_retries: int = 5,
        user_agent: str = "stink-quoter-paper/0.1",
        rate_limit: RateLimitState | None = None,
        acquire_fn: AcquireFn | None = None,
        on_rate_limit: RateLimitHook | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.user_agent = user_agent
        self.rate_limit = rate_limit or RateLimitState()
        self._acquire_fn = acquire_fn
        self._on_rate_limit = on_rate_limit

    def _acquire(self) -> None:
        if self._acquire_fn is not None:
            self._acquire_fn()

    def _note_limit(self, message: str, cooldown_s: float) -> None:
        self.rate_limit.note(message, cooldown_s=cooldown_s)
        if self._on_rate_limit is not None:
            self._on_rate_limit(message, cooldown_s)

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        qs = urllib.parse.urlencode(params or {})
        url = f"{self.base_url}/{path.lstrip('/')}"
        if qs:
            url = f"{url}?{qs}"
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            self._acquire()
            req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read()
                payload = json.loads(raw.decode("utf-8"))
                err = payload.get("error") or []
                if err:
                    joined = ";".join(str(e) for e in err)
                    # Includes EGeneral:Too many requests (not matched by "rate" alone).
                    if is_rate_limit_error(joined):
                        sleep_s = min(30.0, 1.5 * (2**attempt))
                        self._note_limit(joined, sleep_s)
                        log.warning("rate limited; sleep %.1fs (%s)", sleep_s, joined)
                        time.sleep(sleep_s)
                        continue
                    raise RuntimeError(f"Kraken API error: {joined}")
                return payload
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                last_err = e
                sleep_s = min(20.0, 0.8 * (2**attempt))
                log.warning("request failed (%s); retry in %.1fs", e, sleep_s)
                time.sleep(sleep_s)
        raise RuntimeError(f"Kraken request failed after retries: {last_err}")

    def ticker(self, pair: str) -> TickerSnap:
        pair = resolve_pair(pair)
        payload = self._get("Ticker", {"pair": pair})
        result = payload["result"]
        key = _pick_result_key(result, pair)
        row = result[key]
        bid = float(row["b"][0])
        ask = float(row["a"][0])
        last = float(row["c"][0])
        mid = 0.5 * (bid + ask)
        return TickerSnap(pair=pair, mid=mid, bid=bid, ask=ask, last=last, ts=time.time())

    def ohlc(self, pair: str, *, interval: int = 1, since: int | None = None) -> list[OhlcBar]:
        pair = resolve_pair(pair)
        params: dict[str, Any] = {"pair": pair, "interval": int(interval)}
        if since is not None:
            params["since"] = int(since)
        payload = self._get("OHLC", params)
        result = payload["result"]
        key = _pick_result_key(result, pair)
        out: list[OhlcBar] = []
        for row in result[key]:
            # [time, open, high, low, close, vwap, volume, count]
            out.append(
                OhlcBar(
                    ts=int(row[0]),
                    open=float(row[1]),
                    high=float(row[2]),
                    low=float(row[3]),
                    close=float(row[4]),
                    volume=float(row[6]),
                    n_trades=int(row[7]),
                )
            )
        return out

    def trades(self, pair: str, *, since: int | str | None = None) -> tuple[list[TradeTick], str | None]:
        """Return recent trades and next ``since`` token (Kraken last id)."""
        pair = resolve_pair(pair)
        params: dict[str, Any] = {"pair": pair}
        if since is not None:
            params["since"] = since
        payload = self._get("Trades", params)
        result = payload["result"]
        key = _pick_result_key(result, pair)
        last = result.get("last")
        ticks: list[TradeTick] = []
        for row in result[key]:
            # [price, volume, time, side, orderType, misc, trade_id]
            side = str(row[3]).lower()[:1]
            ticks.append(
                TradeTick(
                    price=float(row[0]),
                    volume=float(row[1]),
                    ts=float(row[2]),
                    side=side if side in ("b", "s") else "",
                )
            )
        return ticks, str(last) if last is not None else None


def _pick_result_key(result: dict[str, Any], pair: str) -> str:
    if pair in result:
        return pair
    # Kraken often returns XXBTZUSD for XBTUSD
    keys = [k for k in result if k != "last" and isinstance(result[k], (list, dict))]
    if not keys:
        raise KeyError(f"no market key in result for {pair}: {list(result)}")
    # Prefer keys containing XBT/USD fragments
    for k in keys:
        ku = k.upper()
        if "XBT" in ku or "BTC" in ku or pair[:3] in ku:
            return k
    return keys[0]


@dataclass
class RollingMarket:
    """In-memory rolling 1m OHLC + trade flow for gate computation."""

    pair: str
    max_bars: int = 400
    max_trades: int = 20_000
    bars: list[OhlcBar] = field(default_factory=list)
    trades: list[TradeTick] = field(default_factory=list)
    last_trade_since: str | None = None
    last_ohlc_since: int | None = None

    def ingest_ohlc(self, rows: list[OhlcBar]) -> int:
        if not rows:
            return 0
        by_ts = {b.ts: b for b in self.bars}
        n_new = 0
        for b in rows:
            if b.ts not in by_ts:
                n_new += 1
            by_ts[b.ts] = b
        self.bars = [by_ts[t] for t in sorted(by_ts)][-self.max_bars :]
        self.last_ohlc_since = self.bars[-1].ts if self.bars else self.last_ohlc_since
        return n_new

    def ingest_trades(self, ticks: list[TradeTick]) -> int:
        if not ticks:
            return 0
        # Dedup by (ts, price, volume, side)
        seen = {(t.ts, t.price, t.volume, t.side) for t in self.trades}
        n_new = 0
        for t in ticks:
            key = (t.ts, t.price, t.volume, t.side)
            if key in seen:
                continue
            self.trades.append(t)
            seen.add(key)
            n_new += 1
        if len(self.trades) > self.max_trades:
            self.trades = self.trades[-self.max_trades :]
        return n_new

    def to_arrays(self) -> dict[str, np.ndarray]:
        n = len(self.bars)
        ts = np.asarray([b.ts for b in self.bars], dtype=np.int64)
        op = np.asarray([b.open for b in self.bars], dtype=np.float64)
        hi = np.asarray([b.high for b in self.bars], dtype=np.float64)
        lo = np.asarray([b.low for b in self.bars], dtype=np.float64)
        cl = np.asarray([b.close for b in self.bars], dtype=np.float64)
        vol = np.asarray([b.volume for b in self.bars], dtype=np.float64)
        sell = np.zeros(n, dtype=np.float64)
        buy = np.zeros(n, dtype=np.float64)
        if n and self.trades:
            t0 = int(ts[0])
            for t in self.trades:
                if t.ts < t0:
                    continue
                bi = int((int(t.ts) - t0) // 60)
                if bi < 0 or bi >= n:
                    # Map into bar by timestamp match
                    bi = int(np.searchsorted(ts, int(t.ts) - (int(t.ts) % 60), side="left"))
                    if bi >= n or ts[bi] != int(t.ts) - (int(t.ts) % 60):
                        # find exact bar open
                        bo = int(t.ts) - (int(t.ts) % 60)
                        idx = np.where(ts == bo)[0]
                        if idx.size == 0:
                            continue
                        bi = int(idx[0])
                if t.side == "s":
                    sell[bi] += t.volume
                elif t.side == "b":
                    buy[bi] += t.volume
        return {
            "ts": ts,
            "open": op,
            "high": hi,
            "low": lo,
            "close": cl,
            "volume": vol,
            "sell_vol": sell,
            "buy_vol": buy,
        }
