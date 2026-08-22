"""External (non-own) BBO for join-touch quoting.

Ticker BBO includes our resting clips. Once we are alone at the touch
(e.g. after joining a fleeting tighter quote that left), join-BBO would
keep joining *ourselves* and stay inside the real book forever.

Peel our size off the top of the public book and join that external touch.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from typing import Any, Mapping, Sequence

log = logging.getLogger("kraken_mm.external_bbo")

_BOOK_URL = "https://futures.kraken.com/derivatives/api/v3/orderbook?symbol={symbol}"
_UA = "kraken-mm-external-bbo/1.0"
_CACHE_TTL_S = 0.35
_book_cache: dict[str, tuple[float, list[tuple[float, float]], list[tuple[float, float]]]] = {}


def _order_px(order: Mapping[str, Any]) -> float:
    return float(order.get("limitPrice") or order.get("price") or order.get("limit_price") or 0.0)


def _order_side(order: Mapping[str, Any]) -> str:
    return str(order.get("side") or order.get("direction") or "").lower()


def _order_qty(order: Mapping[str, Any]) -> float:
    for k in ("qty", "size", "quantity", "unfilledSize", "remaining"):
        v = order.get(k)
        if v is not None:
            try:
                q = float(v)
                if q > 0:
                    return q
            except (TypeError, ValueError):
                pass
    return 0.0


def own_touch_sizes(
    resting: Sequence[Mapping[str, Any]],
    *,
    tick: float = 1.0,
) -> tuple[dict[float, float], dict[float, float]]:
    """Sum our resting size by rounded price for buys and sells."""
    tick = float(tick) if tick and float(tick) > 0 else 1.0
    buys: dict[float, float] = {}
    sells: dict[float, float] = {}
    for o in resting:
        px = _order_px(o)
        if px <= 0:
            continue
        key = round(px / tick) * tick
        q = _order_qty(o) or 0.0
        side = _order_side(o)
        if "buy" in side or side == "bid":
            buys[key] = buys.get(key, 0.0) + max(q, 0.0)
        elif "sell" in side or side == "ask":
            sells[key] = sells.get(key, 0.0) + max(q, 0.0)
    return buys, sells


def at_displayed_touch(
    *,
    bid: float | None,
    ask: float | None,
    own_buys: Mapping[float, float],
    own_sells: Mapping[float, float],
    tick: float = 1.0,
) -> tuple[bool, bool]:
    """True if we have resting size at the displayed bid / ask."""
    tick = float(tick) if tick and float(tick) > 0 else 1.0
    on_bid = False
    on_ask = False
    if bid is not None and float(bid) > 0 and own_buys:
        bkey = round(float(bid) / tick) * tick
        on_bid = any(abs(k - bkey) <= tick * 0.5 + 1e-12 for k in own_buys)
    if ask is not None and float(ask) > 0 and own_sells:
        akey = round(float(ask) / tick) * tick
        on_ask = any(abs(k - akey) <= tick * 0.5 + 1e-12 for k in own_sells)
    return on_bid, on_ask


def peel_own_bbo(
    bids: Sequence[tuple[float, float]],
    asks: Sequence[tuple[float, float]],
    *,
    own_buys: Mapping[float, float],
    own_sells: Mapping[float, float],
    tick: float = 1.0,
) -> tuple[float | None, float | None]:
    """Best bid/ask after removing our resting size from each level."""
    tick = float(tick) if tick and float(tick) > 0 else 1.0

    def match_own(px: float, own: Mapping[float, float]) -> float:
        for opx, qty in own.items():
            if abs(float(opx) - float(px)) <= tick * 0.5 + 1e-12:
                return float(qty)
        return 0.0

    bid_lvls = sorted(
        ((float(p), float(q)) for p, q in bids if float(p) > 0 and float(q) > 0),
        key=lambda x: x[0],
        reverse=True,
    )
    ask_lvls = sorted(
        ((float(p), float(q)) for p, q in asks if float(p) > 0 and float(q) > 0),
        key=lambda x: x[0],
    )
    bid_px: float | None = None
    for px, qty in bid_lvls:
        rem = float(qty) - match_own(px, own_buys)
        if rem > 1e-12:
            bid_px = float(px)
            break
    ask_px: float | None = None
    for px, qty in ask_lvls:
        rem = float(qty) - match_own(px, own_sells)
        if rem > 1e-12:
            ask_px = float(px)
            break
    return bid_px, ask_px


def fetch_orderbook_levels(
    symbol: str,
    *,
    ttl_s: float = _CACHE_TTL_S,
    timeout_s: float = 2.0,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]] | None:
    now = time.time()
    cached = _book_cache.get(symbol)
    if cached is not None and (now - cached[0]) <= float(ttl_s):
        return cached[1], cached[2]
    url = _BOOK_URL.format(symbol=symbol)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": _UA})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
        log.debug("orderbook fetch failed symbol=%s err=%s", symbol, exc)
        return None
    ob = payload.get("orderBook") or payload.get("result") or {}
    raw_bids = ob.get("bids") or []
    raw_asks = ob.get("asks") or []
    try:
        bids = [(float(x[0]), float(x[1])) for x in raw_bids]
        asks = [(float(x[0]), float(x[1])) for x in raw_asks]
    except (TypeError, ValueError, IndexError):
        return None
    if not bids or not asks:
        return None
    _book_cache[symbol] = (now, bids, asks)
    return bids, asks


def _resting_inside_ticker(
    *,
    bid: float | None,
    ask: float | None,
    own_buys: Mapping[float, float],
    own_sells: Mapping[float, float],
    tick: float,
) -> bool:
    """True if a resting clip improves inside the displayed ticker BBO."""
    tick = float(tick) if tick and float(tick) > 0 else 1.0
    if ask is not None and float(ask) > 0:
        for px in own_sells:
            if float(px) < float(ask) - 0.5 * tick:
                return True
    if bid is not None and float(bid) > 0:
        for px in own_buys:
            if float(px) > float(bid) + 0.5 * tick:
                return True
    return False


def join_touch_bbo(
    symbol: str,
    *,
    bid: float | None,
    ask: float | None,
    resting: Sequence[Mapping[str, Any]] | None,
    tick: float = 1.0,
    fetch: bool = True,
) -> tuple[float | None, float | None, str]:
    """Return bid/ask to join from the book with our size peeled off.

    Fetches the public book whenever we have resting clips (or sit at/inside
    the ticker touch) so we never remain inside after a fleeting tighter quote
    leaves. Falls back to ticker BBO if the book cannot be fetched.
    """
    own_buys, own_sells = own_touch_sizes(resting or (), tick=tick)
    on_bid, on_ask = at_displayed_touch(
        bid=bid, ask=ask, own_buys=own_buys, own_sells=own_sells, tick=tick
    )
    inside = _resting_inside_ticker(
        bid=bid, ask=ask, own_buys=own_buys, own_sells=own_sells, tick=tick
    )
    want_book = bool(fetch) and (
        on_bid or on_ask or inside or bool(own_buys) or bool(own_sells)
    )
    if not want_book:
        return bid, ask, "ticker"
    levels = fetch_orderbook_levels(symbol)
    if levels is None:
        return bid, ask, "ticker_book_fail"
    bids, asks = levels
    ext_bid, ext_ask = peel_own_bbo(
        bids, asks, own_buys=own_buys, own_sells=own_sells, tick=tick
    )
    out_bid = float(ext_bid) if ext_bid is not None else bid
    out_ask = float(ext_ask) if ext_ask is not None else ask
    if out_bid is not None and out_ask is not None and float(out_ask) <= float(out_bid):
        return bid, ask, "ticker_crossed_peel"
    return out_bid, out_ask, "external"
