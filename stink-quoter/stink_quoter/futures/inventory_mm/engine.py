"""Inventory MM engine — fractional targets → bid/ask intents."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from stink_quoter.futures.inventory_mm.signals import InventorySignalEngine
from stink_quoter.futures.rest import FutInstrumentMeta, round_fut_price, round_fut_size

log = logging.getLogger("stink_quoter.futures.inventory_mm.engine")


@dataclass(slots=True)
class MmQuoteIntent:
    pair: str
    side: str  # buy | sell
    price: float
    size: float
    target_frac: float
    inv_frac: float
    mid: float


@dataclass(slots=True)
class MmCycleState:
    pair: str
    target_frac: float = 0.0
    inv_size: float = 0.0
    mid: float = 0.0


class InventoryMmEngine:
    """Convert signal targets into post-only quote intents (single level per side)."""

    def __init__(
        self,
        pairs: list[str],
        meta: dict[str, FutInstrumentMeta],
        *,
        signal_engine: InventorySignalEngine | None = None,
        pair_cap_usd: float = 10.0,
        quote_bps: float = 8.0,
        hard_band_frac: float = 1.0,
    ) -> None:
        self.pairs = list(pairs)
        self.meta = meta
        self.signals = signal_engine or InventorySignalEngine(pairs=self.pairs)
        self.pair_cap_usd = float(pair_cap_usd)
        self.quote_bps = float(quote_bps)
        self.hard_band_frac = float(hard_band_frac)
        self._state: dict[str, MmCycleState] = {p: MmCycleState(pair=p) for p in self.pairs}

    def update_inventory(self, pair: str, size: float, mid: float) -> None:
        st = self._state.setdefault(pair, MmCycleState(pair=pair))
        st.inv_size = float(size)
        st.mid = float(mid)

    def set_target(self, pair: str, target_frac: float, mid: float) -> None:
        st = self._state.setdefault(pair, MmCycleState(pair=pair))
        st.target_frac = float(target_frac)
        st.mid = float(mid)
        self.signals.set_last_target(pair, target_frac)

    def desired_quotes(
        self,
        pair: str,
        *,
        target_frac: float | None = None,
        mid: float | None = None,
    ) -> list[MmQuoteIntent]:
        st = self._state.setdefault(pair, MmCycleState(pair=pair))
        tgt = float(target_frac if target_frac is not None else st.target_frac)
        px = float(mid if mid is not None else st.mid)
        if px <= 0:
            return []
        m = self.meta.get(pair)
        if m is None:
            return []
        cap = self.pair_cap_usd
        desired_usd = tgt * cap
        inv_usd = st.inv_size * px
        delta = desired_usd - inv_usd
        inv_frac = inv_usd / cap if cap > 0 else 0.0
        width = self.quote_bps * 1e-4
        intents: list[MmQuoteIntent] = []
        clip_usd = min(cap * 0.25, abs(delta) if abs(delta) > 0.5 else cap * 0.1)
        qty = round_fut_size(clip_usd / px, m.size_decimals)
        min_qty = 10 ** (-m.size_decimals)
        if qty <= 0 and clip_usd > 0:
            qty = min_qty
        if qty <= 0:
            return intents
        bid_px = round_fut_price(px * (1.0 - width), m.tick_size)
        ask_px = round_fut_price(px * (1.0 + width), m.tick_size)
        if abs(inv_frac) < self.hard_band_frac:
            if delta > 0.25 or tgt > inv_frac:
                intents.append(
                    MmQuoteIntent(pair, "buy", bid_px, qty, tgt, inv_frac, px)
                )
            if delta < -0.25 or tgt < inv_frac:
                intents.append(
                    MmQuoteIntent(pair, "sell", ask_px, qty, tgt, inv_frac, px)
                )
        elif inv_frac > 0:
            intents.append(MmQuoteIntent(pair, "sell", ask_px, qty, tgt, inv_frac, px))
        else:
            intents.append(MmQuoteIntent(pair, "buy", bid_px, qty, tgt, inv_frac, px))
        return intents

    def flatten_intent(self, pair: str, *, mid: float, taker: bool = True) -> MmQuoteIntent | None:
        st = self._state.get(pair)
        if st is None or abs(st.inv_size) < 1e-12:
            return None
        m = self.meta.get(pair)
        if m is None or mid <= 0:
            return None
        side = "sell" if st.inv_size > 0 else "buy"
        px = mid if taker else round_fut_price(mid, m.tick_size)
        qty = round_fut_size(abs(st.inv_size), m.size_decimals)
        return MmQuoteIntent(pair, side, px, qty, 0.0, st.inv_size * mid / self.pair_cap_usd, mid)
