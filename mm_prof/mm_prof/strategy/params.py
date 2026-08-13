"""Pinned strategy parameters matching STRATEGY_SPEC.md."""

from __future__ import annotations

from dataclasses import dataclass

SPEC_VERSION: str = "1.1.0"

# RESULTS.md v2 shortlist (post-ablation). Bump SPEC_VERSION when this set changes.
DEFAULT_SIGNAL_IDS: tuple[str, ...] = (
    "H1B.1",
    "H11",
)

# Dead / demoted RESULTS v2 IDs — kept for docs/tests; κ defaults are 0.
DEAD_SIGNAL_IDS: tuple[str, ...] = (
    "H3",
    "H4",
    "H5",
    "H8",
    "H10",
    "DEPTH",
)


@dataclass(frozen=True, slots=True)
class StrategyParams:
    """Interpretable knobs for FV / skew / spread / inventory.

    Tunable in Phase C; formula text owned by STRATEGY_SPEC.md.
    """

    spec_version: str = SPEC_VERSION

    # Fair value
    w_vwap0: float = 0.65
    w_min: float = 0.35
    w_max: float = 0.85
    conf_scale: float = 1.0

    # Skew coefficients (mid-fraction contribution per unit signal)
    # RESULTS v2: only inventory + H11 are live; demoted κ default to 0.
    kappa_inv: float = -0.35
    kappa_h4: float = 0.0
    kappa_h5: float = 0.0
    # Phase C frozen neighborhood center (see TUNING_REPORT.md / phase_c_tune.json)
    kappa_h11: float = 0.0012
    kappa_h8: float = 0.0
    kappa_depth: float = 0.0
    skew_cap: float = 0.002
    skew_mult_max: float = 1.5
    z_ref: float = 2.0
    h5_bps: float = 25.0
    depth_ref: float = 0.25

    # Spread — H3/H10/DEPTH factors inert when IDs not in active set;
    # H1B.1 confidence widen remains the live width lever.
    s0: float = 8e-4
    h3_hvn: float = 0.85
    h3_lvn: float = 1.25
    h10_k: float = 8.0
    h10_width_ref: float = 0.01
    h10_min: float = 0.75
    h10_max: float = 2.0
    depth_extreme: float = 0.35
    depth_widen: float = 1.20
    conf_widen: float = 0.5
    conf_widen_max: float = 1.5
    spread_mult_min: float = 0.5
    spread_mult_max: float = 3.0

    # Inventory
    max_pos: float = 1.0
    soft_inv: float = 0.50
    inv_cross: float = 0.85
    soft_boost: float = 1.5
    cross_frac: float = 0.5
    pace_k: float = 1.0
    pace_max: float = 2.5

    # Active survivors (empty → all DEFAULT_SIGNAL_IDS)
    signal_ids: tuple[str, ...] = ()

    def active_ids(self) -> frozenset[str]:
        ids = self.signal_ids or DEFAULT_SIGNAL_IDS
        return frozenset(ids)


__all__ = [
    "SPEC_VERSION",
    "DEFAULT_SIGNAL_IDS",
    "DEAD_SIGNAL_IDS",
    "StrategyParams",
]
