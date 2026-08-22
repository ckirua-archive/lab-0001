"""Tape print / mid event models (engine + bus wire format)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class PrintEvent:
    """One public aggressor print.

    ``side`` is the aggressor (``buy`` lifted ask / ``sell`` hit bid).
    ``ts`` is wall seconds. ``size`` is venue amount (USD for inverse BTC
    futures) — toxicity may use it; Cartea MO-α uses count weight=1.
    """

    ts: float
    price: float
    size: float
    side: str
    instrument: str = ""
    trade_id: str = ""
    seq: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> PrintEvent | None:
        try:
            ts = row.get("ts", row.get("timestamp", row.get("time")))
            px = row.get("price")
            sz = row.get("size", row.get("amount", 1.0))
            side = row.get("side", row.get("direction", row.get("aggressor")))
            if ts is None or px is None or side is None:
                return None
            ts_f = float(ts)
            if ts_f > 1e12:
                ts_f /= 1000.0
            return cls(
                ts=ts_f,
                price=float(px),
                size=abs(float(sz if sz is not None else 1.0)),
                side=str(side).strip().lower(),
                instrument=str(row.get("instrument") or row.get("instrument_name") or ""),
                trade_id=str(row.get("trade_id") or row.get("tradeId") or ""),
                seq=int(row.get("seq") or 0),
            )
        except (TypeError, ValueError):
            return None


def normalize_aggressor_side(side: str) -> str | None:
    s = str(side).strip().lower()
    if s in ("buy", "b", "bid", "long"):
        return "buy"
    if s in ("sell", "s", "ask", "short", "offer"):
        return "sell"
    return None


@dataclass(frozen=True, slots=True)
class BinanceMid:
    """Latest Binance USDM L1 mid (bookTicker) for basis fair.

    ``ts`` is wall seconds (recv). ``ts_exch_ms`` is exchange event time when known.
    """

    symbol: str
    ts: float
    mid: float
    bid: float | None = None
    ask: float | None = None
    bid_sz: float | None = None
    ask_sz: float | None = None
    ts_exch_ms: int | None = None
    seq: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> BinanceMid | None:
        try:
            symbol = str(row.get("symbol") or row.get("s") or "").strip().upper()
            mid = row.get("mid")
            bid = row.get("bid", row.get("b"))
            ask = row.get("ask", row.get("a"))
            if mid is None and bid is not None and ask is not None:
                mid = 0.5 * (float(bid) + float(ask))
            if not symbol or mid is None:
                return None
            mid_f = float(mid)
            if not (mid_f > 0.0):
                return None
            ts_raw = row.get("ts", row.get("timestamp", row.get("E")))
            if ts_raw is None:
                ts_f = 0.0
            else:
                ts_f = float(ts_raw)
                if ts_f > 1e12:
                    ts_f /= 1000.0
            ts_exch = row.get("ts_exch_ms", row.get("E"))
            ts_exch_ms = int(ts_exch) if ts_exch is not None else None
            bid_sz_raw = row.get("bid_sz", row.get("B"))
            ask_sz_raw = row.get("ask_sz", row.get("A"))
            return cls(
                symbol=symbol,
                ts=ts_f,
                mid=mid_f,
                bid=float(bid) if bid is not None else None,
                ask=float(ask) if ask is not None else None,
                bid_sz=float(bid_sz_raw) if bid_sz_raw is not None else None,
                ask_sz=float(ask_sz_raw) if ask_sz_raw is not None else None,
                ts_exch_ms=ts_exch_ms,
                seq=int(row.get("seq") or 0),
            )
        except (TypeError, ValueError, KeyError):
            return None
