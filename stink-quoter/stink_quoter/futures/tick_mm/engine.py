"""Tick MM engine — mm_prof build_quote_decision (spec 1.1.0)."""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

from stink_quoter.futures.rest import FutInstrumentMeta, round_fut_price, round_fut_size
from stink_quoter.futures.tick_mm.profile_bridge import TickMmProfileBridge

_MM_PROF_ROOT = Path(__file__).resolve().parents[3].parent / "mm_prof"
if _MM_PROF_ROOT.is_dir() and str(_MM_PROF_ROOT) not in sys.path:
    sys.path.insert(0, str(_MM_PROF_ROOT))

from mm_prof.strategy.decision import QuoteDecision, build_quote_decision  # noqa: E402
from mm_prof.strategy.params import SPEC_VERSION, StrategyParams  # noqa: E402

log = logging.getLogger("stink_quoter.futures.tick_mm.engine")


@dataclass(slots=True)
class TickQuoteIntent:
    pair: str
    side: str
    price: float
    size: float
    mid: float
    decision: QuoteDecision


@dataclass(slots=True)
class TickCycleState:
    pair: str
    inv_size: float = 0.0
    mid: float = 0.0


class TickMmEngine:
    """Convert mm_prof decision into post-only quote intents."""

    def __init__(
        self,
        pairs: list[str],
        meta: dict[str, FutInstrumentMeta],
        *,
        bridge: TickMmProfileBridge | None = None,
        pair_cap_usd: float = 10.0,
        params: StrategyParams | None = None,
    ) -> None:
        self.pairs = list(pairs)
        self.meta = meta
        self.params = params or StrategyParams()
        if self.params.spec_version != SPEC_VERSION:
            raise ValueError(f"expected spec {SPEC_VERSION}, got {self.params.spec_version}")
        self.bridge = bridge or TickMmProfileBridge(pairs=self.pairs, params=self.params)
        self.pair_cap_usd = float(pair_cap_usd)
        self._state: dict[str, TickCycleState] = {p: TickCycleState(pair=p) for p in self.pairs}

    def update_inventory(self, pair: str, size: float, mid: float) -> None:
        st = self._state.setdefault(pair, TickCycleState(pair=pair))
        st.inv_size = float(size)
        st.mid = float(mid)

    def _inv_frac(self, pair: str, mid: float) -> float:
        st = self._state.get(pair)
        cap = self.pair_cap_usd
        if st is None or cap <= 0 or mid <= 0:
            return 0.0
        return float(st.inv_size) * mid / cap

    def _quote_size(self, pair: str, mid: float) -> float:
        m = self.meta.get(pair)
        if m is None or mid <= 0:
            return 0.0
        raw = max(self.pair_cap_usd / mid * 0.05, 0.0001)
        return round_fut_size(raw, m.size_decimals)

    def desired_quotes(self, pair: str, *, mid: float) -> list[TickQuoteIntent]:
        if mid <= 0 or pair not in self.meta:
            return []
        st = self._state.setdefault(pair, TickCycleState(pair=pair))
        inputs = self.bridge.decision_inputs(pair, mid=mid, inventory=st.inv_size)
        dec = build_quote_decision(
            mid=inputs["mid"],
            inventory=inputs["inventory"],
            vwap_hot=inputs["vwap_hot"],
            vwap_session=inputs["vwap_session"],
            vwap_std=inputs["vwap_std"],
            poc=inputs["poc"],
            vah=inputs["vah"],
            val=inputs["val"],
            h1b1_stability=inputs["h1b1_stability"],
            h11_fade_sign=inputs["h11_fade_sign"],
            h11_strength=inputs["h11_strength"],
            depth_imbalance=inputs["depth_imbalance"],
            params=self.params,
        )
        m = self.meta[pair]
        size = self._quote_size(pair, mid)
        if size <= 0:
            return []
        intents: list[TickQuoteIntent] = []
        if dec.bid > 0 and dec.bid < mid:
            intents.append(
                TickQuoteIntent(
                    pair=pair,
                    side="buy",
                    price=round_fut_price(dec.bid, m.tick_size),
                    size=size,
                    mid=mid,
                    decision=dec,
                )
            )
        if dec.ask > mid and dec.ask > 0:
            intents.append(
                TickQuoteIntent(
                    pair=pair,
                    side="sell",
                    price=round_fut_price(dec.ask, m.tick_size),
                    size=size,
                    mid=mid,
                    decision=dec,
                )
            )
        return intents


__all__ = ["TickMmEngine", "TickQuoteIntent", "TickCycleState"]
