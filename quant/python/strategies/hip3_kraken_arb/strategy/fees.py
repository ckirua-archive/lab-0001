"""Conservative research fee schedule (account-specific values unknown).

Defaults match ``lab/rwa/RESEARCH_HANDOFF.md``:

- Kraken Futures tier-0 MTF linear rebate: maker 2 bps, taker 5 bps
- HIP-3 non-growth, Tier 0, deployer scale 1: maker 3 bps, taker 9 bps

HIP-3 growth-mode / account discounts are **not** assumed.
Capture real tiers via research/fetch_account_fees.py; bakeoff keeps these defaults unless explicitly applied.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

BP = 1e-4

DEFAULT_KRAKEN_MAKER_BPS = 2.0
DEFAULT_KRAKEN_TAKER_BPS = 5.0
DEFAULT_HIP3_MAKER_BPS = 3.0
DEFAULT_HIP3_TAKER_BPS = 9.0
DEFAULT_RESIDUAL_EDGE_BPS = 1.0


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
    kraken_maker_bps: float = DEFAULT_KRAKEN_MAKER_BPS
    kraken_taker_bps: float = DEFAULT_KRAKEN_TAKER_BPS
    hip3_maker_bps: float = DEFAULT_HIP3_MAKER_BPS
    hip3_taker_bps: float = DEFAULT_HIP3_TAKER_BPS
    residual_edge_bps: float = DEFAULT_RESIDUAL_EDGE_BPS

    @classmethod
    def from_env(cls) -> FeeSchedule:
        return cls(
            kraken_maker_bps=_env_float(
                "HIP3_KRAKEN_ARB_KRAKEN_MAKER_BPS", DEFAULT_KRAKEN_MAKER_BPS
            ),
            kraken_taker_bps=_env_float(
                "HIP3_KRAKEN_ARB_KRAKEN_TAKER_BPS", DEFAULT_KRAKEN_TAKER_BPS
            ),
            hip3_maker_bps=_env_float(
                "HIP3_KRAKEN_ARB_HIP3_MAKER_BPS", DEFAULT_HIP3_MAKER_BPS
            ),
            hip3_taker_bps=_env_float(
                "HIP3_KRAKEN_ARB_HIP3_TAKER_BPS", DEFAULT_HIP3_TAKER_BPS
            ),
            residual_edge_bps=_env_float(
                "HIP3_KRAKEN_ARB_RESIDUAL_EDGE_BPS", DEFAULT_RESIDUAL_EDGE_BPS
            ),
        )

    @property
    def taker_taker_bps(self) -> float:
        return float(self.hip3_taker_bps) + float(self.kraken_taker_bps)

    @property
    def maker_hip3_taker_kraken_bps(self) -> float:
        return float(self.hip3_maker_bps) + float(self.kraken_taker_bps)

    @property
    def maker_kraken_taker_hip3_bps(self) -> float:
        return float(self.kraken_maker_bps) + float(self.hip3_taker_bps)


def round_trip_cost_bps(
    fees: FeeSchedule,
    *,
    model: str = "maker_hip3",
) -> float:
    """Minimum gross edge (bps) that clears modeled fees + residual buffer."""
    if model == "taker_taker":
        base = fees.taker_taker_bps
    elif model == "maker_kraken":
        base = fees.maker_kraken_taker_hip3_bps
    else:
        base = fees.maker_hip3_taker_kraken_bps
    return max(0.0, float(base) + float(fees.residual_edge_bps))


def fee_usd(notional: float, bps: float) -> float:
    return max(0.0, float(notional)) * max(0.0, float(bps)) * BP
