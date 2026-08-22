"""Fee-aware profitability gate shared by futures live and simulation."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class ExitProfitPolicy:
    """Require expected net edge after entry and expected exit fees.

    The default expected exit cost is maker fee plus a fallback buffer, which
    equals the configured taker fee at the tier-0 defaults.
    """

    enabled: bool = True
    min_net_bps: float = 8.0
    maker_fee_bps: float = 2.0
    taker_fee_bps: float = 5.0
    unknown_entry_fee_bps: float = 5.0
    exit_fallback_buffer_bps: float = 3.0
    timeout_max_defer_s: float = 1800.0

    def entry_fee_bps(
        self,
        *,
        entry_fee: float | None,
        entry_px: float,
        qty: float,
        entry_fill_type: str = "",
        assumed_bps: float | None = None,
    ) -> float:
        notional = abs(float(entry_px) * float(qty))
        if entry_fee is not None and notional > 0.0:
            fee = abs(float(entry_fee))
            if math.isfinite(fee):
                return fee / notional * 1e4
        if assumed_bps is not None and math.isfinite(float(assumed_bps)):
            return max(0.0, float(assumed_bps))
        fill_type = str(entry_fill_type or "").lower()
        if "maker" in fill_type:
            return max(0.0, float(self.maker_fee_bps))
        if "taker" in fill_type:
            return max(0.0, float(self.taker_fee_bps))
        return max(0.0, float(self.unknown_entry_fee_bps))

    def expected_exit_fee_bps(self, *, market_fallback: bool = False) -> float:
        if market_fallback:
            return max(0.0, float(self.taker_fee_bps))
        return max(
            0.0,
            float(self.maker_fee_bps) + float(self.exit_fallback_buffer_bps),
        )

    @staticmethod
    def gross_bps(*, side: str, entry_px: float, exit_px: float) -> float:
        if float(entry_px) <= 0.0:
            return float("-inf")
        if str(side).lower().startswith("l"):
            return (float(exit_px) - float(entry_px)) / float(entry_px) * 1e4
        return (float(entry_px) - float(exit_px)) / float(entry_px) * 1e4

    def evaluate(
        self,
        *,
        side: str,
        entry_px: float,
        exit_px: float,
        entry_fee_bps: float,
        market_fallback: bool = False,
        expected_exit_fee_bps: float | None = None,
    ) -> dict[str, float | bool]:
        gross = self.gross_bps(side=side, entry_px=entry_px, exit_px=exit_px)
        exit_fee = (
            float(expected_exit_fee_bps)
            if expected_exit_fee_bps is not None and not market_fallback
            else self.expected_exit_fee_bps(market_fallback=market_fallback)
        )
        expected_net = gross - float(entry_fee_bps) - exit_fee
        return {
            "gross_bps": float(gross),
            "entry_fee_bps": float(entry_fee_bps),
            "expected_exit_fee_bps": float(exit_fee),
            "expected_net_bps": float(expected_net),
            "required_net_bps": float(self.min_net_bps),
            "allowed": bool((not self.enabled) or expected_net >= float(self.min_net_bps)),
        }


__all__ = ["ExitProfitPolicy"]
