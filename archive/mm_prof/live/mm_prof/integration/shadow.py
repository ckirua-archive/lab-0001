"""Paper / shadow-mode hook points (documented seams, not connected)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from .state import NEUTRAL_MULT, ProfileSignalState, neutral_state


@runtime_checkable
class ShadowSink(Protocol):
    """Record published state alongside engine context for offline compare."""

    def emit(
        self,
        state: ProfileSignalState,
        *,
        engine_mid: float | None = None,
        engine_inventory: float | None = None,
        engine_skew: float | None = None,
        overlay_quote: Any | None = None,
    ) -> None: ...


class NullShadowSink:
    """No-op sink used until a logging / Parquet / IPC backend is attached."""

    def emit(
        self,
        state: ProfileSignalState,
        *,
        engine_mid: float | None = None,
        engine_inventory: float | None = None,
        engine_skew: float | None = None,
        overlay_quote: Any | None = None,
    ) -> None:
        del state, engine_mid, engine_inventory, engine_skew, overlay_quote


@dataclass(slots=True)
class QuoteView:
    """Minimal quote shape for overlay math (engine-agnostic stub)."""

    bid: float
    ask: float
    skew: float = 0.0
    spread: float = 0.0
    inventory_pace: float = NEUTRAL_MULT


@dataclass(slots=True)
class PaperQuoteOverlay:
    """Apply ``ProfileSignalState`` multipliers to a baseline quote.

    Shadow / paper only — must not feed a live ``order_place`` path.
    """

    connected: bool = False

    def apply(self, state: ProfileSignalState, quote: QuoteView) -> QuoteView:
        if not self.connected or state.is_neutral():
            return QuoteView(
                bid=quote.bid,
                ask=quote.ask,
                skew=quote.skew,
                spread=quote.spread,
                inventory_pace=quote.inventory_pace,
            )
        mid = 0.5 * (quote.bid + quote.ask)
        half = 0.5 * (quote.ask - quote.bid) * state.spread_mult
        # Positive skew_side (+1 bid lean) improves bid / softens ask slightly.
        lean = float(state.skew_side) * (state.skew_mult - 1.0) * half * 0.25
        return QuoteView(
            bid=mid - half + lean,
            ask=mid + half + lean,
            skew=quote.skew * state.skew_mult * float(state.skew_side or 1),
            spread=(quote.ask - quote.bid) * state.spread_mult,
            inventory_pace=quote.inventory_pace * state.inventory_pace_mult,
        )


@dataclass(slots=True)
class KillSwitch:
    """Force neutral multipliers when shadow health checks fail."""

    enabled: bool = False
    reason: str = ""

    def gate(self, state: ProfileSignalState) -> ProfileSignalState:
        if not self.enabled:
            return state
        return neutral_state(state.symbol, state.ts)


@dataclass(slots=True)
class CompareToBaseline:
    """Sidecar diff recorder for promotion metrics (stub)."""

    records: list[dict[str, float | int | str]] = field(default_factory=list)

    def diff(
        self,
        state: ProfileSignalState,
        *,
        engine_skew: float,
        overlay_skew: float,
    ) -> dict[str, float | int | str]:
        row: dict[str, float | int | str] = {
            "ts": state.ts,
            "symbol": state.symbol,
            "engine_skew": engine_skew,
            "overlay_skew": overlay_skew,
            "delta_skew": overlay_skew - engine_skew,
            "spread_mult": state.spread_mult,
            "inventory_pace_mult": state.inventory_pace_mult,
        }
        self.records.append(row)
        return row
