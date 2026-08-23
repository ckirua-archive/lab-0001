"""Deribit fee schedule for options + futures (standard tier, Aug 2026).

Official support table (effective 2026-08-01):
  Futures / perps: maker 1.5 bps, taker 3.5 bps of underlying notional
  Options:         maker 3.0 bps, taker 3.0 bps of underlying, capped at
                   12.5% of option premium

BTC options: amount is in BTC contracts; premium is in BTC.
Fee_BTC ≈ min(rate * amount, cap * premium_btc * amount).
Futures fee_BTC ≈ rate * |USD_size| / index  (inverse) ≈ rate * contracts_btc.
"""

from __future__ import annotations

from dataclasses import dataclass

BP = 1e-4

# Standard tier (Aug 2026 schedule).
FUT_MAKER_BPS = 1.5
FUT_TAKER_BPS = 3.5
OPT_MAKER_BPS = 3.0
OPT_TAKER_BPS = 3.0
OPT_PREMIUM_CAP = 0.125  # 12.5% of premium


@dataclass(frozen=True)
class FeeSchedule:
    fut_maker_bps: float = FUT_MAKER_BPS
    fut_taker_bps: float = FUT_TAKER_BPS
    opt_maker_bps: float = OPT_MAKER_BPS
    opt_taker_bps: float = OPT_TAKER_BPS
    opt_premium_cap: float = OPT_PREMIUM_CAP

    def option_fee_btc(self, amount_btc: float, premium_btc: float, *, taker: bool) -> float:
        """Fee in BTC for an options fill of ``amount_btc`` at ``premium_btc``."""
        amt = abs(float(amount_btc))
        px = max(0.0, float(premium_btc))
        rate = (self.opt_taker_bps if taker else self.opt_maker_bps) * BP
        uncapped = rate * amt
        capped = self.opt_premium_cap * px * amt
        return min(uncapped, capped) if px > 0 else uncapped

    def future_fee_btc(self, amount_btc: float, *, taker: bool) -> float:
        rate = (self.fut_taker_bps if taker else self.fut_maker_bps) * BP
        return abs(float(amount_btc)) * rate

    def option_fee_bps_of_underlying(self, premium_btc: float, *, taker: bool) -> float:
        """Effective fee in bps of 1 BTC underlying after premium cap."""
        fee = self.option_fee_btc(1.0, premium_btc, taker=taker)
        return fee / BP


def legs_fee_btc(
    schedule: FeeSchedule,
    legs: list[tuple[str, float, float, bool]],
) -> float:
    """Sum fees for legs: (kind, amount_btc, premium_or_0, taker).

    ``kind`` is ``option`` or ``future``. For futures, premium is ignored.
    """
    total = 0.0
    for kind, amt, prem, taker in legs:
        if kind == "option":
            total += schedule.option_fee_btc(amt, prem, taker=taker)
        else:
            total += schedule.future_fee_btc(amt, taker=taker)
    return total
