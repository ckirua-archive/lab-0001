"""Kraken Futures *public* market data (REST) — no auth, no OE.

Endpoints (futures.kraken.com):
  GET /derivatives/api/v3/tickers
  GET /derivatives/api/v3/instruments
  GET /derivatives/api/v3/history?symbol=
  GET /derivatives/api/v3/orderbook?symbol=

Used only for paper/sim. Never submits orders.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from kraken_mm.sim.gateway import BookSnap

log = logging.getLogger("kraken_mm.sim.public_md")

FUTURES_PUBLIC = "https://futures.kraken.com/derivatives/api/v3"
UA = "kraken-mm-sim-public/0.2"


@dataclass(frozen=True)
class PublicTicker:
    symbol: str
    bid: float
    ask: float
    mid: float
    last: float
    mark: float
    ts: float
    tag: str = ""


@dataclass(frozen=True)
class PublicTrade:
    symbol: str
    price: float
    size: float
    side: str  # buy | sell (aggressor)
    ts: float
    kind: str = "fill"  # fill | liquidation | termination | block


class PublicFuturesMd:
    """Thin urllib client for public futures REST."""

    def __init__(self, *, timeout: float = 12.0, base: str = FUTURES_PUBLIC) -> None:
        self.timeout = float(timeout)
        self.base = base.rstrip("/")

    def _get(self, path: str, params: dict[str, str] | None = None) -> dict[str, Any]:
        qs = ""
        if params:
            qs = "?" + urllib.parse.urlencode(params)
        url = f"{self.base}/{path.lstrip('/')}{qs}"
        last: Exception | None = None
        for attempt in range(3):
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode())
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                last = e
                time.sleep(0.35 * (2**attempt))
        raise RuntimeError(f"public futures GET {path} failed: {last}")

    def list_symbols(self, *, prefixes: tuple[str, ...] = ("PF_", "FF_")) -> list[str]:
        payload = self._get("instruments")
        out: list[str] = []
        for row in payload.get("instruments") or []:
            sym = str(row.get("symbol") or "")
            if not sym:
                continue
            if prefixes and not any(sym.startswith(p) for p in prefixes):
                continue
            if row.get("tradeable") is False:
                continue
            out.append(sym)
        return sorted(out)

    def tickers(self, symbols: list[str] | None = None) -> dict[str, PublicTicker]:
        want = set(symbols) if symbols is not None else None
        payload = self._get("tickers")
        now = time.time()
        out: dict[str, PublicTicker] = {}
        for t in payload.get("tickers") or []:
            sym = str(t.get("symbol") or "")
            if want is not None and sym not in want:
                continue
            bid = float(t.get("bid") or 0.0)
            ask = float(t.get("ask") or 0.0)
            last = float(t.get("last") or 0.0)
            mark = float(t.get("markPrice") or last or 0.0)
            if bid <= 0 or ask <= 0:
                ref = mark or last
                bid = bid or ref
                ask = ask or mark or last or ref
            if bid <= 0 or ask <= 0:
                continue
            if ask < bid:
                bid, ask = ask, bid
            mid = 0.5 * (bid + ask)
            out[sym] = PublicTicker(
                symbol=sym,
                bid=bid,
                ask=ask,
                mid=mid,
                last=last or mid,
                mark=mark or mid,
                ts=now,
                tag=str(t.get("tag") or ""),
            )
        return out

    def recent_trades(
        self,
        symbol: str,
        *,
        limit_hint: int = 100,
        last_time: str | None = None,
    ) -> list[PublicTrade]:
        del limit_hint  # API returns ~100; no limit param
        params = {"symbol": symbol}
        if last_time:
            params["lastTime"] = last_time
        payload = self._get("history", params)
        out: list[PublicTrade] = []
        for row in payload.get("history") or []:
            side_raw = str(row.get("side") or "").lower()
            side = "buy" if side_raw.startswith("b") else ("sell" if side_raw.startswith("s") else "")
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
            kind = str(row.get("type") or row.get("execType") or "fill").strip().lower() or "fill"
            out.append(
                PublicTrade(
                    symbol=symbol,
                    price=float(row.get("price") or 0.0),
                    size=float(row.get("size") or 0.0),
                    side=side,
                    ts=ts,
                    kind=kind,
                )
            )
        out.sort(key=lambda x: x.ts)
        return out

    def recent_ohlc(self, symbol: str, *, interval: str = "1m") -> list[dict[str, float]]:
        """Completed/public chart candles, normalized without authentication."""
        url = (
            f"https://futures.kraken.com/api/charts/v1/trade/"
            f"{urllib.parse.quote(symbol, safe='')}/{urllib.parse.quote(interval, safe='')}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            payload = json.loads(resp.read().decode())
        out: list[dict[str, float]] = []
        for row in payload.get("candles") or []:
            try:
                ts = float(row["time"])
                if ts > 1e12:
                    ts /= 1000.0
                out.append(
                    {
                        "ts": ts,
                        "open": float(row["open"]),
                        "high": float(row["high"]),
                        "low": float(row["low"]),
                        "close": float(row["close"]),
                        "volume": float(row.get("volume") or 0.0),
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
        out.sort(key=lambda x: x["ts"])
        return out

    def bbo_from_orderbook(self, symbol: str) -> BookSnap | None:
        """Best bid/ask from order book (filters junk far levels via ask anchor)."""
        payload = self._get("orderbook", {"symbol": symbol})
        ob = payload.get("orderBook") or {}
        bids = ob.get("bids") or []
        asks = ob.get("asks") or []
        if not bids or not asks:
            return None
        ask_px = min(float(a[0]) for a in asks if float(a[0]) > 0)
        bid_cands = [float(b[0]) for b in bids if 0 < float(b[0]) < ask_px * 1.05]
        if not bid_cands:
            return None
        le_ask = [b for b in bid_cands if b <= ask_px]
        bid_px = max(le_ask) if le_ask else max(bid_cands)
        if bid_px <= 0 or ask_px <= 0:
            return None
        if ask_px < bid_px:
            bid_px, ask_px = ask_px, bid_px
        mid = 0.5 * (bid_px + ask_px)
        return BookSnap(symbol, bid_px, ask_px, mid, time.time())


def tickers_to_books(tickers: dict[str, PublicTicker]) -> dict[str, BookSnap]:
    return {
        sym: BookSnap(sym, t.bid, t.ask, t.mid, t.ts)
        for sym, t in tickers.items()
    }
