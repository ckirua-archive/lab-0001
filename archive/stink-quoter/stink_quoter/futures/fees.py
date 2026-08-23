"""Kraken Futures cost model (maker/taker + funding) for research PnL."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Public fee schedule "Incentive Rebate MTF Linear Fees" tier-0 (2026-08 probe):
# makerFee=0.02, takerFee=0.05 → percent of notional → 2 / 5 bps.
DEFAULT_MAKER_BPS = 2.0
DEFAULT_TAKER_BPS = 5.0


@dataclass(frozen=True, slots=True)
class FuturesCostModel:
    """Asymmetric fees: post-only entry (maker) + market exit (taker)."""

    maker_bps: float = DEFAULT_MAKER_BPS
    taker_bps: float = DEFAULT_TAKER_BPS
    # If True, charge maker on entry and taker on exit; else use maker both sides
    # (optimistic post-only exit — not the live spot path).
    exit_is_taker: bool = True

    def entry_fee_frac(self) -> float:
        return float(self.maker_bps) * 1e-4

    def exit_fee_frac(self) -> float:
        bps = self.taker_bps if self.exit_is_taker else self.maker_bps
        return float(bps) * 1e-4

    def round_trip_bps(self) -> float:
        return float(self.maker_bps + (self.taker_bps if self.exit_is_taker else self.maker_bps))


def default_cost_model() -> FuturesCostModel:
    return FuturesCostModel()


def funding_cashflow(
    *,
    side: str,
    size: float,
    mark_px: float,
    relative_funding_rate: float,
) -> float:
    """USD cashflow from one funding event.

    Kraken convention (relative rate): positive rate → longs pay shorts.
    Cashflow is from the *trader's* perspective (positive = receive).
    """
    notional = abs(float(size) * float(mark_px))
    # Long pays when rate > 0 → negative cashflow for long.
    sign = 1.0 if side.lower().startswith("s") else -1.0
    return float(sign * notional * float(relative_funding_rate))


def accrue_funding_over_hold(
    *,
    side: str,
    size: float,
    fill_ts: int,
    exit_ts: int,
    funding_ts: np.ndarray,
    relative_rates: np.ndarray,
    mark_by_hour: np.ndarray | None = None,
    default_mark: float = 0.0,
) -> float:
    """Sum funding cashflows for hours with ``fill_ts < hour_ts <= exit_ts``."""
    if size <= 0 or exit_ts <= fill_ts or funding_ts.size == 0:
        return 0.0
    # Funding timestamps are hour starts (unix seconds).
    mask = (funding_ts > int(fill_ts)) & (funding_ts <= int(exit_ts))
    if not mask.any():
        return 0.0
    ts = funding_ts[mask]
    rates = relative_rates[mask]
    total = 0.0
    for i, (t, r) in enumerate(zip(ts, rates)):
        if mark_by_hour is not None and i < len(mark_by_hour):
            # Caller may pass aligned marks; fall back to default.
            m = float(mark_by_hour[i]) if np.isfinite(mark_by_hour[i]) else default_mark
        else:
            m = default_mark
        if m <= 0:
            continue
        total += funding_cashflow(
            side=side, size=size, mark_px=m, relative_funding_rate=float(r)
        )
    return float(total)


def liquidation_price(
    *,
    side: str,
    entry_px: float,
    leverage: float,
    maintenance_margin: float = 0.005,
) -> float:
    """Rough isolated-style liq estimate (research stress only).

    ``distance ≈ 1/lev - mm``. Not exchange-exact (no fees / funding in formula).
    """
    lev = max(float(leverage), 1e-9)
    dist = max(1.0 / lev - float(maintenance_margin), 0.0)
    if side.lower().startswith("s"):
        return float(entry_px) * (1.0 + dist)
    return float(entry_px) * (1.0 - dist)
