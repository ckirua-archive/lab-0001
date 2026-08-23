"""Configurable stink (deep limit) quoting policy.

Priors from ``stink_timing.ipynb`` (XBTUSD 2026Q1):
- Prefer depths ~1%+ (0.5% looked −EV on event markouts)
- Arm only in loud rv60 regimes
- Size up in US hours (14–21 UTC)
- Arm deepest rung on sell-flow bursts
- Exit working inventory over 15–60m after fill
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, replace
from typing import Any

# Practical paper / prod bankroll ($100 USDC). Override via STINK_EQUITY_USD or --equity.
DEFAULT_EQUITY_USD: float = 100.0


def equity_from_env(default: float | None = None) -> float:
    """Resolve bankroll from ``STINK_EQUITY_USD`` or ``DEFAULT_EQUITY_USD``."""
    raw = os.environ.get("STINK_EQUITY_USD", "").strip()
    if raw:
        return float(raw)
    return float(DEFAULT_EQUITY_USD if default is None else default)


@dataclass(frozen=True, slots=True)
class StinkParams:
    """Policy knobs for resting deep buy limits on 1m bars."""

    # Limit ladder: fractions below the trailing lookback high.
    depths: tuple[float, ...] = (0.01, 0.015, 0.02)
    # Notional fractions of ``base_size`` per rung (same length as depths).
    size_fractions: tuple[float, ...] = (0.40, 0.35, 0.25)
    base_size: float = 1.0  # BTC units per full ladder when sizing_mode="flat" (research)

    # --- Risk-aware sizing (sizing_mode="risk"; paper + sim share compute_size) ---
    # "flat" = research units (base_size * size_fractions * session_mult).
    # "risk" = bankroll / max-loss budget, scaled by vol / depth / inventory.
    # Defaults below target a ~$100 USDC account (not 1 BTC research units).
    sizing_mode: str = "flat"
    equity_usd: float = DEFAULT_EQUITY_USD  # account bankroll for risk_bps
    risk_bps: float = 100.0  # risk per fill as bps of equity ($1 at $100)
    max_loss_usd: float | None = 2.0  # hard per-fill risk cap (USD); None = off
    # Assumed adverse move for risk math when stop_loss is unset.
    risk_stop_frac: float = 0.01
    # Soft scales (risk mode only unless noted).
    vol_size_scale: bool = True
    vol_size_floor: float = 0.35
    depth_size_scale: bool = True
    depth_size_ref: float = 0.02  # size ∝ ref/depth (floored)
    depth_size_floor: float = 0.35
    mid_distance_scale: bool = True  # extra shrink when (mid-limit)/mid > ref
    inventory_size_scale: bool = True
    session_size_scale: bool = True  # apply us_size_mult in risk mode
    # Hard caps (risk mode; None = off). Sized for ~$100 equity / BTC ~$65k.
    max_notional: float | None = 40.0
    max_base_qty: float | None = 0.0015
    max_open_risk: float | None = 50.0

    # Reference high lookback (minutes) for depth anchors.
    lookback_w: int = 15

    # Realized-vol gate (stdev of 1m returns over ``rv_window``).
    vol_gate: bool = True
    rv_window: int = 60
    # Arm when rv60 >= this quantile of the in-sample rv series (after warmup).
    rv_quantile: float = 0.66

    # Session size multiplier (UTC hours, inclusive start / exclusive end).
    session_gate: bool = True
    us_hours: tuple[int, int] = (14, 21)
    us_size_mult: float = 1.5
    # Optional Asia deeper-only: if True, skip shallowest rung outside US.
    asia_deeper_only: bool = False
    asia_hours: tuple[int, int] = (0, 8)

    # Sell-flow arming for the deepest rung only.
    sell_flow_arm: bool = True
    sell_share_5m_min: float = 0.60
    sell_vol_ratio_min: float = 2.0
    # If True, shallower rungs still rest without sell-flow; deepest needs it.
    sell_flow_deepest_only: bool = True
    # Min recent aggressor volume (sell+buy over ~5m). 0 = off. Filters dead LVNs.
    min_flow_vol_5m: float = 0.0

    # Only rest once spot has already drawn down this far from the ref high
    # (avoids parking stinks into quiet slow grinds). 0 = off.
    min_dd_to_arm: float = 0.005

    # Exit: hold H minutes then exit at that bar's close (or TP/SL if set).
    exit_horizon_m: int = 60
    # Optional longer timeout when entry filled as maker (None = same as exit_horizon_m).
    exit_horizon_maker_m: int | None = None
    take_profit: float | None = None  # fraction above fill; None = off
    stop_loss: float | None = None  # fraction below fill; None = off
    # Structured exit modes (see ``exit_logic``). Default ``timeout`` = legacy.
    #   timeout     — market/close after exit_horizon_m
    #   hvn_tp      — take profit at nearest HVN above fill; else timeout
    #   reclaim_mid — TP at fill + reclaim_frac*(ref_high-fill); else timeout
    #   fixed_tp    — take at absolute book.tp_px (VA mid / VWAP / POC)
    #   trail_from_tp — arm trail after book.tp_px touch; else timeout
    #   trail       — trailing stop after +activate bps; else timeout
    #   scale_hvn   — scale_frac at HVN, remainder at timeout
    #   soft_hvn    — like hvn_tp (use longer exit_horizon_m for more time)
    exit_mode: str = "timeout"
    exit_hvn_min_bps: float = 5.0  # ignore HVN targets closer than this
    exit_hvn_max_bps: float = 80.0  # ignore HVN targets farther than this
    exit_reclaim_frac: float = 0.50  # mid reclaim between fill and ref_high
    exit_trail_activate_bps: float = 12.0
    exit_trail_bps: float = 6.0
    exit_scale_frac: float = 0.50  # fraction closed at HVN / trail-activate scale-out
    # Trail micro: if trail never arms by this many minutes after fill, flatten
    # at close (reason=early_flatten). None/0 = off.
    exit_early_flatten_m: int | None = None
    # Trail micro: flatten when adverse MTM (vs fill) reaches this many bps
    # before trail arms. None/0 = off.
    exit_underwater_flatten_bps: float | None = None
    # Trail micro: on first trail activate, close exit_scale_frac at activate px.
    exit_scale_on_activate: bool = False
    # Trail micro: fixed partial TP (bps favorable vs fill) then trail remainder.
    # None/0 = off. Uses exit_scale_frac for the scale-out size.
    exit_partial_tp_bps: float | None = None
    # Trail: do not fire trail exit unless gross at trail stop is at least this many
    # bps vs fill (covers maker+taker fees; avoids mkt exit at ~0 bps). None/0 = off.
    exit_min_gross_bps: float | None = None

    # Inventory: max concurrent open lots (one lot per filled rung).
    # Default 1 = single inventory unit (shallowest touch wins if several arm).
    # Set to len(depths) to let the full ladder fill on a deep dump.
    max_positions: int = 1
    # Warmup bars before any resting (need rv / sell baselines).
    warmup_m: int = 120

    # Fee / slippage haircut on each fill and exit (fraction of notional).
    fee_bps: float = 0.0

    # --- Volume-profile placement (HVN / LVN / POC) ---------------------------
    # "fixed_depth" = classic ref_high * (1 - depth) ladder.
    # "lvn" = rest near a low-volume node below market.
    # "below_hvn" = rest just below a high-volume node (support break).
    # "poc" = rest at point of control (max-volume bin) inside depth band.
    # "poc_or_lvn" = prefer POC, else LVN (thin / OFIF-gap-like).
    placement_mode: str = "fixed_depth"
    # Information bars feeding the profile ("tick" | "volume"); ignored if fixed.
    info_bar_kind: str = "tick"
    tick_n: int = 100
    volume_v: float = 10.0
    profile_lookback_bars: int = 48
    profile_bin_mode: str = "fixed"  # "fixed" | "atr"
    profile_bin_size: float = 50.0  # USD bin width when fixed
    profile_atr_mult: float = 0.25
    profile_top_hvn: int = 3
    below_hvn_offset_bps: float = 5.0
    # Allowed depth band vs ref_high for profile-picked limits.
    profile_min_depth: float = 0.01
    profile_max_depth: float = 0.03

    def with_updates(self, **kwargs: Any) -> "StinkParams":
        return replace(self, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        if not self.depths:
            raise ValueError("depths must be non-empty")
        if len(self.size_fractions) != len(self.depths):
            raise ValueError("size_fractions must match depths length")
        if any(d <= 0 or d >= 1 for d in self.depths):
            raise ValueError("depths must be in (0, 1)")
        if self.lookback_w < 1 or self.rv_window < 2:
            raise ValueError("lookback_w / rv_window invalid")
        if self.exit_horizon_m < 1:
            raise ValueError("exit_horizon_m must be >= 1")
        if self.exit_horizon_maker_m is not None and int(self.exit_horizon_maker_m) < 1:
            raise ValueError("exit_horizon_maker_m must be >= 1 when set")
        if self.min_flow_vol_5m < 0:
            raise ValueError("min_flow_vol_5m must be >= 0")
        em = self.exit_mode.lower().strip()
        if em not in (
            "timeout",
            "hvn_tp",
            "reclaim_mid",
            "fixed_tp",
            "trail_from_tp",
            "trail",
            "scale_hvn",
            "soft_hvn",
        ):
            raise ValueError(f"unknown exit_mode: {self.exit_mode!r}")
        if self.exit_hvn_min_bps < 0 or self.exit_hvn_max_bps < self.exit_hvn_min_bps:
            raise ValueError("exit_hvn_min_bps / exit_hvn_max_bps invalid")
        if not (0.0 < self.exit_reclaim_frac <= 1.0):
            raise ValueError("exit_reclaim_frac must be in (0, 1]")
        if self.exit_trail_activate_bps < 0 or self.exit_trail_bps < 0:
            raise ValueError("trail bps must be >= 0")
        if not (0.0 < self.exit_scale_frac <= 1.0):
            raise ValueError("exit_scale_frac must be in (0, 1]")
        if self.exit_early_flatten_m is not None and int(self.exit_early_flatten_m) < 0:
            raise ValueError("exit_early_flatten_m must be >= 0 when set")
        if (
            self.exit_underwater_flatten_bps is not None
            and float(self.exit_underwater_flatten_bps) < 0
        ):
            raise ValueError("exit_underwater_flatten_bps must be >= 0 when set")
        if self.exit_partial_tp_bps is not None and float(self.exit_partial_tp_bps) < 0:
            raise ValueError("exit_partial_tp_bps must be >= 0 when set")
        if self.exit_min_gross_bps is not None and float(self.exit_min_gross_bps) < 0:
            raise ValueError("exit_min_gross_bps must be >= 0 when set")
        if self.max_positions < 1:
            raise ValueError("max_positions must be >= 1")
        mode = self.placement_mode.lower().strip()
        if mode not in (
            "fixed_depth",
            "fixed",
            "lvn",
            "below_hvn",
            "hvn",
            "below-hvn",
            "poc",
            "poc_or_lvn",
            "poc_lvn",
        ):
            raise ValueError(f"unknown placement_mode: {self.placement_mode!r}")
        if mode not in ("fixed_depth", "fixed"):
            if self.info_bar_kind.lower().strip() not in ("tick", "volume", "vol", "salad"):
                raise ValueError(f"unknown info_bar_kind: {self.info_bar_kind!r}")
            if self.tick_n < 1 or self.volume_v <= 0:
                raise ValueError("tick_n / volume_v invalid")
            if self.profile_lookback_bars < 4:
                raise ValueError("profile_lookback_bars must be >= 4")
        if self.profile_min_depth <= 0 or self.profile_max_depth <= self.profile_min_depth:
            raise ValueError("profile depth band invalid")
        sm = self.sizing_mode.lower().strip()
        if sm not in ("flat", "risk", "off", "none"):
            raise ValueError(f"unknown sizing_mode: {self.sizing_mode!r}")
        if sm == "risk":
            if self.equity_usd <= 0 or self.risk_bps < 0:
                raise ValueError("equity_usd / risk_bps invalid for risk sizing")
            if self.risk_stop_frac <= 0 and (self.stop_loss is None or self.stop_loss <= 0):
                raise ValueError("risk_stop_frac or stop_loss required for risk sizing")
            if self.vol_size_floor <= 0 or self.vol_size_floor > 1:
                raise ValueError("vol_size_floor must be in (0, 1]")
            if self.depth_size_floor <= 0 or self.depth_size_floor > 1:
                raise ValueError("depth_size_floor must be in (0, 1]")


def default_params() -> StinkParams:
    """Research starting point (pre-tune priors)."""
    p = StinkParams()
    p.validate()
    return p


def tuned_params() -> StinkParams:
    """Q1 2026 XBTUSD prior from coarse tune / timing notebook.

    Single 2% depth, 15m exit, vol + sell-flow gates, modest dd-to-arm.
    Optimistic bar-low fill model — research upper bound, not live EV.
    Keeps ``sizing_mode="flat"`` / ``base_size=1.0`` for historical research
    comparability; use ``paper_params`` / ``risk_scaled_params`` for $100 prod.
    """
    p = StinkParams(
        depths=(0.02,),
        size_fractions=(1.0,),
        lookback_w=15,
        vol_gate=True,
        rv_window=60,
        rv_quantile=0.50,
        session_gate=True,
        us_hours=(14, 21),
        us_size_mult=1.0,
        asia_deeper_only=False,
        sell_flow_arm=True,
        sell_share_5m_min=0.60,
        sell_vol_ratio_min=2.0,
        sell_flow_deepest_only=False,
        min_dd_to_arm=0.008,
        exit_horizon_m=15,
        take_profit=None,
        stop_loss=None,
        max_positions=1,
        warmup_m=120,
        fee_bps=0.0,
    )
    p.validate()
    return p


def risk_scaled_params(
    base: StinkParams | None = None,
    *,
    equity_usd: float | None = None,
) -> StinkParams:
    """Prod / paper risk knobs on top of tuned (or given) gates / depth.

    Defaults target a **$100 USDC** bankroll: ~100 bps ($1) risk per fill,
    $2 max loss, $40 notional / 0.0015 BTC caps, $50 max open risk.
    """
    b = base if base is not None else tuned_params()
    eq = float(equity_usd) if equity_usd is not None else equity_from_env(b.equity_usd)
    p = b.with_updates(
        sizing_mode="risk",
        equity_usd=eq,
        risk_bps=100.0,
        max_loss_usd=2.0,
        risk_stop_frac=0.01,
        vol_size_scale=True,
        depth_size_scale=True,
        mid_distance_scale=True,
        inventory_size_scale=True,
        session_size_scale=True,
        max_notional=40.0,
        max_base_qty=0.0015,
        max_open_risk=50.0,
    )
    p.validate()
    return p


def paper_params(*, equity_usd: float | None = None) -> StinkParams:
    """Paper-runner defaults: tuned gates + risk sizing at $100 equity."""
    return risk_scaled_params(tuned_params(), equity_usd=equity_usd)


# Tunable keys exposed to grid / random search.
TUNE_KEYS: tuple[str, ...] = (
    "depths",
    "size_fractions",
    "lookback_w",
    "vol_gate",
    "rv_quantile",
    "us_size_mult",
    "sell_flow_arm",
    "sell_share_5m_min",
    "sell_vol_ratio_min",
    "exit_horizon_m",
    "take_profit",
    "stop_loss",
    "asia_deeper_only",
)
