"""Dry / paper gateway: BBO books, local positions, paper fills.

Never talks to Kraken OE. Supports:
  - offline SyntheticBookFeed (deterministic GBM) for CI
  - PublicBookFeed / HybridBookFeed (REST tickers + synthetic fallback)
"""

from __future__ import annotations

import logging
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from kraken_mm.strategy.engine import QuoteIntent, QuoteLayer
from kraken_mm.strategy.instruments import InstrumentSpec

log = logging.getLogger("kraken_mm.sim.gateway")


@dataclass
class BookSnap:
    symbol: str
    bid: float
    ask: float
    mid: float
    ts: float = 0.0
    last: float = 0.0


@dataclass
class PaperOrder:
    order_id: str
    symbol: str
    side: str
    price: float
    size: float
    reduce_only: bool = False


@dataclass
class PaperFill:
    symbol: str
    side: str
    price: float
    size: float
    ts: float
    reduce_only: bool = False
    reason: str = ""


@dataclass
class SimAccount:
    """Per-symbol coin positions + resting paper orders."""

    positions: dict[str, float] = field(default_factory=dict)
    orders: dict[str, PaperOrder] = field(default_factory=dict)
    fills: list[PaperFill] = field(default_factory=list)
    equity_usd: float = 500.0
    _oid: int = 0

    def position(self, symbol: str) -> float:
        return float(self.positions.get(symbol, 0.0))

    def net_for(self, symbols: list[str]) -> float:
        return float(sum(self.position(s) for s in symbols))

    def cancel_all(self) -> int:
        n = len(self.orders)
        self.orders.clear()
        return n

    def cancel_symbol(self, symbol: str) -> int:
        drop = [oid for oid, o in self.orders.items() if o.symbol == symbol]
        for oid in drop:
            del self.orders[oid]
        return len(drop)

    def replace_quotes(self, intent: QuoteIntent) -> list[PaperOrder]:
        self.cancel_symbol(intent.symbol)
        placed: list[PaperOrder] = []
        for layer in list(intent.bids) + list(intent.asks):
            self._oid += 1
            oid = f"sim-{self._oid}"
            order = PaperOrder(
                order_id=oid,
                symbol=intent.symbol,
                side=layer.side,
                price=float(layer.price),
                size=float(layer.size),
            )
            self.orders[oid] = order
            placed.append(order)
        return placed

    def apply_flatten(self, deltas: dict[str, float], marks: dict[str, float], ts: float) -> list[PaperFill]:
        """Instantly apply signed position changes (sim stub for exchange flatten)."""
        out: list[PaperFill] = []
        for sym, d in deltas.items():
            if abs(d) < 1e-15:
                continue
            side = "sell" if d < 0 else "buy"
            px = float(marks.get(sym, 0.0))
            fill = PaperFill(
                symbol=sym, side=side, price=px, size=abs(d), ts=ts, reduce_only=True, reason="flatten"
            )
            self.fills.append(fill)
            self.positions[sym] = self.position(sym) + float(d)
            out.append(fill)
        return out

    def match_touch(
        self,
        books: dict[str, BookSnap],
        ts: float,
        *,
        fill_prob: float,
        rng: random.Random,
        last_trades: dict[str, float] | None = None,
    ) -> list[PaperFill]:
        """Paper fills vs BBO / last trade.

        Priority:
          1. BBO cross — ask <= buy quote or bid >= sell quote (marketable)
          2. Trade-through — last print crosses the resting price
          3. Near-touch probabilistic participation (offline synthetic only typically)
        """
        filled: list[PaperFill] = []
        done: list[str] = []
        lasts = last_trades or {}
        for oid, order in list(self.orders.items()):
            book = books.get(order.symbol)
            if book is None:
                continue
            hit = False
            reason = ""
            px = order.price
            # Trade-through only from explicit new prints (``last_trades``).
            # Never fall back to ``book.last`` — public ticker last is sticky and
            # would refill the same join price every poll.
            last_px = float(lasts.get(order.symbol) or 0.0)

            if order.side == "buy":
                if book.ask <= order.price + 1e-12:
                    hit, reason, px = True, "bbo_cross", min(order.price, book.ask)
                elif last_px > 0 and last_px <= order.price + 1e-12:
                    hit, reason, px = True, "trade_through", min(order.price, last_px)
                elif book.bid <= order.price <= book.ask and rng.random() < fill_prob:
                    hit, reason, px = True, "near_touch", order.price
            else:  # sell
                if book.bid >= order.price - 1e-12:
                    hit, reason, px = True, "bbo_cross", max(order.price, book.bid)
                elif last_px > 0 and last_px >= order.price - 1e-12:
                    hit, reason, px = True, "trade_through", max(order.price, last_px)
                elif book.bid <= order.price <= book.ask and rng.random() < fill_prob:
                    hit, reason, px = True, "near_touch", order.price

            if not hit:
                continue
            fill = PaperFill(
                symbol=order.symbol,
                side=order.side,
                price=float(px),
                size=order.size,
                ts=ts,
                reason=reason,
            )
            signed = order.size if order.side == "buy" else -order.size
            self.positions[order.symbol] = self.position(order.symbol) + signed
            self.fills.append(fill)
            filled.append(fill)
            done.append(oid)
        for oid in done:
            self.orders.pop(oid, None)
        return filled


class BookFeed(Protocol):
    t: float

    def step(self, dt_s: float = 1.0) -> dict[str, BookSnap]: ...

    def spots(self) -> dict[str, float]: ...


class SyntheticBookFeed:
    """Deterministic GBMs per underlying, shared across dated/perp of that asset."""

    def __init__(
        self,
        instruments: list[InstrumentSpec],
        *,
        seed: int = 42,
        spot0: dict[str, float] | None = None,
        vol: float = 0.4,
        half_spread_bps: float = 2.0,
    ) -> None:
        self.instruments = list(instruments)
        self.rng = random.Random(seed)
        self.vol = float(vol)
        self.half_spread_bps = float(half_spread_bps)
        self._spot = {
            "XBT": float((spot0 or {}).get("XBT", 95_000.0)),
            "ETH": float((spot0 or {}).get("ETH", 3_400.0)),
        }
        self._basis_bps = {
            i.symbol: (0.0 if i.is_perp else self.rng.uniform(-5.0, 15.0)) for i in self.instruments
        }
        self.t = 0.0
        self.source_by_symbol: dict[str, str] = {i.symbol: "synthetic" for i in self.instruments}

    def step(self, dt_s: float = 1.0) -> dict[str, BookSnap]:
        dt = max(1e-9, float(dt_s))
        for und in list(self._spot.keys()):
            z = self.rng.gauss(0.0, 1.0)
            self._spot[und] *= math.exp(
                (-0.5 * self.vol**2) * (dt / (365 * 86400))
                + self.vol * math.sqrt(dt / (365 * 86400)) * z
            )
        self.t += dt
        out: dict[str, BookSnap] = {}
        half = self.half_spread_bps * 1e-4
        for inst in self.instruments:
            mid = self._spot[inst.underlying] * (1.0 + self._basis_bps[inst.symbol] * 1e-4)
            bid = mid * (1.0 - half)
            ask = mid * (1.0 + half)
            tick = inst.tick_size
            if tick > 0:
                bid = math.floor(bid / tick) * tick
                ask = math.ceil(ask / tick) * tick
                if ask <= bid:
                    ask = bid + tick
            last = 0.5 * (bid + ask)
            out[inst.symbol] = BookSnap(inst.symbol, bid, ask, last, self.t, last=last)
        return out

    def spots(self) -> dict[str, float]:
        return dict(self._spot)


class HybridBookFeed:
    """Poll public REST tickers; synthesize only symbols missing from the API.

    Prefer real BBO for ``PF_XBTUSD`` / ``PF_ETHUSD`` (and any FF_* the public
    API exposes). Offline CI should use ``SyntheticBookFeed`` instead.
    """

    def __init__(
        self,
        instruments: list[InstrumentSpec],
        *,
        md: Any | None = None,
        seed: int = 42,
        poll_trades: bool = True,
        require_pf: bool = True,
        half_spread_bps: float = 1.5,
    ) -> None:
        from kraken_mm.sim.public_md import PublicFuturesMd

        self.instruments = list(instruments)
        self.md = md or PublicFuturesMd()
        self.poll_trades = bool(poll_trades)
        self.require_pf = bool(require_pf)
        self.rng = random.Random(seed)
        self.t = 0.0
        # Only *new* prints for trade-through. Sticky ticker.last must never
        # refill the same resting join price every poll (paper soak bug).
        self._pending_trades: dict[str, float] = {}
        self._trade_seen_ts: dict[str, float] = {}
        self._synth = SyntheticBookFeed(
            instruments, seed=seed, half_spread_bps=half_spread_bps
        )
        self.source_by_symbol: dict[str, str] = {}
        self._public_ok: set[str] = set()
        self._warned_missing: set[str] = set()
        self._bootstrap()

    def _bootstrap(self) -> None:
        want = [i.symbol for i in self.instruments]
        try:
            ticks = self.md.tickers(want)
        except Exception as e:
            log.warning("public tickers bootstrap failed: %s — all synthetic", e)
            ticks = {}
        for inst in self.instruments:
            sym = inst.symbol
            if sym in ticks:
                self._public_ok.add(sym)
                self.source_by_symbol[sym] = "public"
            else:
                self.source_by_symbol[sym] = "synthetic"
                if sym not in self._warned_missing:
                    log.warning("no public ticker for %s — using synthetic book", sym)
                    self._warned_missing.add(sym)
        if self.require_pf:
            for must in ("PF_XBTUSD", "PF_ETHUSD"):
                if must in want and must not in self._public_ok:
                    raise RuntimeError(
                        f"public sim requires real ticker for {must}; "
                        "API unreachable or symbol missing"
                    )
        # Seed synth spots from public mids when available
        for und, perp in (("XBT", "PF_XBTUSD"), ("ETH", "PF_ETHUSD")):
            t = ticks.get(perp)
            if t is not None and t.mid > 0:
                self._synth._spot[und] = float(t.mid)

    def last_trades(self) -> dict[str, float]:
        """Pop new prints since the previous call (empty when nothing fresh)."""
        out = dict(self._pending_trades)
        self._pending_trades.clear()
        return out

    def step(self, dt_s: float = 1.0) -> dict[str, BookSnap]:
        want = [i.symbol for i in self.instruments]
        try:
            ticks = self.md.tickers(want)
        except Exception as e:
            log.warning("public tickers poll failed: %s", e)
            ticks = {}

        # Always advance synth clock for missing names / time
        synth_books = self._synth.step(dt_s)
        self.t = self._synth.t
        # Drop any unconsumed pending print from the prior step — trade-through
        # is edge-triggered on a new public print, not level-triggered on last.
        self._pending_trades.clear()

        out: dict[str, BookSnap] = {}
        for inst in self.instruments:
            sym = inst.symbol
            t = ticks.get(sym)
            if t is not None and t.bid > 0 and t.ask > 0:
                snap = BookSnap(sym, t.bid, t.ask, t.mid, self.t, last=float(t.last or t.mid))
                out[sym] = snap
                self.source_by_symbol[sym] = "public"
                self._public_ok.add(sym)
            else:
                out[sym] = synth_books[sym]
                self.source_by_symbol[sym] = "synthetic"
                if sym not in self._warned_missing:
                    log.warning("no public ticker for %s — using synthetic book", sym)
                    self._warned_missing.add(sym)

        if self.poll_trades:
            # Light touch: only PF majors for trade-through prints
            for sym in ("PF_XBTUSD", "PF_ETHUSD"):
                if sym not in out or self.source_by_symbol.get(sym) != "public":
                    continue
                try:
                    trades = self.md.recent_trades(sym)
                except Exception:
                    continue
                if not trades:
                    continue
                seen = float(self._trade_seen_ts.get(sym, 0.0))
                newest = trades[-1]
                b = out[sym]
                out[sym] = BookSnap(
                    b.symbol, b.bid, b.ask, b.mid, b.ts, last=float(newest.price)
                )
                if seen <= 0.0:
                    # Bootstrap watermark only — do not trade-through on cold start
                    # against the whole public history window.
                    self._trade_seen_ts[sym] = float(newest.ts)
                    continue
                fresh = [tr for tr in trades if float(tr.ts) > seen + 1e-9]
                if not fresh:
                    continue
                hit = fresh[-1]
                self._trade_seen_ts[sym] = float(hit.ts)
                self._pending_trades[sym] = float(hit.price)

        # wall-clock pacing optional — caller may sleep; we just stamp
        _ = time.time()
        return out

    def update_spot(self, underlying: str, px: float) -> None:
        if underlying in self._synth._spot and px > 0:
            self._synth._spot[underlying] = float(px)

    def spots(self) -> dict[str, float]:
        return self._synth.spots()
