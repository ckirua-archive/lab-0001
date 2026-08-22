"""Deribit BTC futures fee defaults + spread floor helpers.

Standard tier (Deribit fee schedule effective 2026-08-01): maker **1.5 bps**,
taker **3.5 bps** on perpetuals/futures (percent of underlying BTC).
Override via ``DERIBIT_MM_MAKER_FEE_BPS`` / ``DERIBIT_MM_TAKER_FEE_BPS``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

BP = 1e-4

# Official standard-tier futures/perp (Aug 2026 schedule).
DEFAULT_MAKER_FEE_BPS = 1.5
DEFAULT_TAKER_FEE_BPS = 3.5
# Small edge on top of maker so round-trip EV stays non-negative.
DEFAULT_FEE_BUFFER_BPS = 0.5


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class FeeSchedule:
    maker_fee_bps: float = DEFAULT_MAKER_FEE_BPS
    taker_fee_bps: float = DEFAULT_TAKER_FEE_BPS
    fee_buffer_bps: float = DEFAULT_FEE_BUFFER_BPS

    @classmethod
    def from_env(cls) -> FeeSchedule:
        return cls(
            maker_fee_bps=_env_float("DERIBIT_MM_MAKER_FEE_BPS", DEFAULT_MAKER_FEE_BPS),
            taker_fee_bps=_env_float("DERIBIT_MM_TAKER_FEE_BPS", DEFAULT_TAKER_FEE_BPS),
            fee_buffer_bps=_env_float(
                "DERIBIT_MM_FEE_BUFFER_BPS", DEFAULT_FEE_BUFFER_BPS
            ),
        )

    @property
    def maker_rate(self) -> float:
        return float(self.maker_fee_bps) * BP

    @property
    def taker_rate(self) -> float:
        return float(self.taker_fee_bps) * BP

    @property
    def min_half_spread_bps(self) -> float:
        """One-sided quote half-spread floor: maker + buffer (post_only path)."""
        return float(self.maker_fee_bps) + float(self.fee_buffer_bps)

    @property
    def min_half_spread(self) -> float:
        return self.min_half_spread_bps * BP

    def effective_half_spread(self, mkt_impact: float) -> float:
        """``max(configured mkt_impact, maker+buffer)`` — competitive but fee-safe."""
        return max(float(mkt_impact), self.min_half_spread)

    def fee_btc_on_size(self, size_currency_btc: float, *, taker: bool = False) -> float:
        """Deribit inverse futures fee ≈ rate × |BTC size|."""
        rate = self.taker_rate if taker else self.maker_rate
        return abs(float(size_currency_btc)) * rate
