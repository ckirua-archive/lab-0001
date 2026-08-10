"""Public PF_ market data + spot trade proxy for flow/LVN (research v1)."""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

from stink_quoter.live.market import (
    KrakenPublicClient,
    OhlcBar,
    RollingMarket,
    TickerSnap,
    TradeTick,
)
from stink_quoter.futures.markets import PF_TO_SPOT

log = logging.getLogger("stink_quoter.futures.live_market")

CHARTS_BASE = "https://futures.kraken.com/api/charts/v1"
FUTURES_PUBLIC = "https://futures.kraken.com/derivatives/api/v3"
UA = "stink-quoter-futures-live/0.1"

AcquireFn = Callable[[], Any]
RateLimitHook = Callable[[str, float], None]


class FuturesPublicMarket:
    """Tickers/OHLC from futures; aggressor flow from spot proxy (+ recent PF fills)."""

    def __init__(
        self,
        *,
        timeout: float = 20.0,
        acquire_fn: AcquireFn | None = None,
        spot_acquire_fn: AcquireFn | None = None,
        on_rate_limit: RateLimitHook | None = None,
    ) -> None:
        self.timeout = timeout
        self._acquire_fn = acquire_fn
        self._on_rate_limit = on_rate_limit
        # Spot-proxy trades hit api.kraken.com — share public IP budget with spot.
        self.spot = KrakenPublicClient(
            user_agent=UA,
            acquire_fn=spot_acquire_fn or acquire_fn,
            on_rate_limit=on_rate_limit,
        )

    def _acquire(self) -> None:
        if self._acquire_fn is not None:
            self._acquire_fn()

    def _get(self, url: str) -> dict[str, Any]:
        last: Exception | None = None
        for attempt in range(4):
            self._acquire()
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode())
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                last = e
                time.sleep(0.4 * (2**attempt))
        raise RuntimeError(f"futures public GET failed: {last}")

    def tickers(self, symbols: list[str]) -> dict[str, TickerSnap]:
        want = set(symbols)
        payload = self._get(f"{FUTURES_PUBLIC}/tickers")
        out: dict[str, TickerSnap] = {}
        now = time.time()
        for t in payload.get("tickers") or []:
            sym = str(t.get("symbol") or "")
            if sym not in want:
                continue
            bid = float(t.get("bid") or 0.0)
            ask = float(t.get("ask") or 0.0)
            last = float(t.get("last") or t.get("markPrice") or 0.0)
            if bid <= 0 or ask <= 0:
                mark = float(t.get("markPrice") or last)
                bid = bid or mark
                ask = ask or mark
            mid = 0.5 * (bid + ask) if bid > 0 and ask > 0 else last
            out[sym] = TickerSnap(pair=sym, mid=mid, bid=bid, ask=ask, last=last, ts=now)
        return out

    def ohlc(
        self,
        symbol: str,
        *,
        lookback_m: int = 200,
        resolution: str = "1m",
    ) -> list[OhlcBar]:
        end = int(time.time())
        start = end - int(lookback_m) * 60 - 60
        url = (
            f"{CHARTS_BASE}/trade/{symbol}/{resolution}"
            f"?from={start}&to={end}"
        )
        payload = self._get(url)
        out: list[OhlcBar] = []
        for c in payload.get("candles") or []:
            t_ms = int(c["time"])
            out.append(
                OhlcBar(
                    ts=t_ms // 1000,
                    open=float(c["open"]),
                    high=float(c["high"]),
                    low=float(c["low"]),
                    close=float(c["close"]),
                    volume=float(c.get("volume") or 0.0),
                    n_trades=int(c.get("trades") or 0),
                )
            )
        out.sort(key=lambda b: b.ts)
        return out

    def recent_futures_trades(self, symbol: str) -> list[TradeTick]:
        """~100 recent PF_ fills (side = aggressor)."""
        payload = self._get(f"{FUTURES_PUBLIC}/history?symbol={urllib.parse.quote(symbol)}")
        ticks: list[TradeTick] = []
        for row in payload.get("history") or []:
            if str(row.get("type") or "") not in ("fill", ""):
                # history rows are fills
                pass
            side_raw = str(row.get("side") or "").lower()
            side = "b" if side_raw.startswith("b") else ("s" if side_raw.startswith("s") else "")
            ts_raw = row.get("time")
            if isinstance(ts_raw, (int, float)):
                ts = float(ts_raw)
                if ts > 1e12:
                    ts /= 1000.0
            else:
                from datetime import datetime, timezone

                dt = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                ts = dt.timestamp()
            ticks.append(
                TradeTick(
                    price=float(row.get("price") or 0.0),
                    volume=float(row.get("size") or 0.0),
                    ts=ts,
                    side=side,
                )
            )
        return ticks

    def spot_proxy_trades(
        self, pf_symbol: str, *, since: str | None = None
    ) -> tuple[list[TradeTick], str | None]:
        spot = PF_TO_SPOT.get(pf_symbol)
        if not spot:
            return [], None
        return self.spot.trades(spot, since=since)

    def seed_market(self, market: RollingMarket, *, warmup_ohlc: int = 200) -> None:
        """One-shot REST OHLC lookback + initial flow seed (startup only)."""
        ohlc = self.ohlc(market.pair, lookback_m=warmup_ohlc)
        market.ingest_ohlc(ohlc)
        # Spot proxy for deep flow; merge thin PF_ history.
        fut_ticks = self.recent_futures_trades(market.pair)
        market.ingest_trades(fut_ticks)
        spot_ticks, since = self.spot_proxy_trades(market.pair)
        n = market.ingest_trades(spot_ticks)
        market.last_trade_since = since
        log.info(
            "seeded %s ohlc=%d fut_trades=%d spot_proxy_new=%d",
            market.pair,
            len(ohlc),
            len(fut_ticks),
            n,
        )

    def poll_flow(self, market: RollingMarket) -> list[TradeTick]:
        """Steady-state flow refresh — spot proxy only (no REST OHLC / PF history)."""
        new: list[TradeTick] = []
        spot, since = self.spot_proxy_trades(market.pair, since=market.last_trade_since)
        n = market.ingest_trades(spot)
        if since is not None:
            market.last_trade_since = since
        if n:
            new.extend(spot[-n:])
        return new

    def poll_market(self, market: RollingMarket, *, include_ohlc: bool = False) -> list[TradeTick]:
        """Legacy REST poll. Prefer WS bars; ``include_ohlc`` only for REST-only / fallback."""
        if include_ohlc:
            ohlc = self.ohlc(market.pair, lookback_m=5)
            market.ingest_ohlc(ohlc)
        return self.poll_flow(market)


__all__ = ["FuturesPublicMarket"]
