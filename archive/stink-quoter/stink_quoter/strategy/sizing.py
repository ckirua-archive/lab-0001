"""Risk-aware position sizing for stink quotes (sim + paper share this path).

Modes
-----
``flat``  — legacy research units: ``base_size * size_fraction * session_mult``
``risk``  — bankroll / max-loss budget, then scale by vol, depth, inventory;
            hard-capped by max_notional / max_base_qty / max_open_risk

Risk budget per fill (USD):
    min(equity_usd * risk_bps / 1e4, max_loss_usd)   # max_loss_usd optional

Base coin size from assumed stop distance (``stop_loss`` if set, else
``risk_stop_frac``):
    qty0 = risk_budget / (limit_px * stop_frac)

Default risk knobs target a **$100 USDC** bankroll (see ``paper_params`` /
``DEFAULT_EQUITY_USD`` / env ``STINK_EQUITY_USD``).

Paper and live must stay on this function so backtest metrics match the
runner. Live order placement remains gated elsewhere — sizing alone never
enables real orders.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .stink import StinkParams


@dataclass(frozen=True, slots=True)
class SizeDecision:
    """Resolved size for one rung / fill attempt."""

    size: float  # base qty (BTC)
    notional: float  # size * limit_px
    risk_usd: float  # size * limit_px * stop_frac (pre-cap remaining)
    scale: float  # product of soft scales applied after budget
    mode: str
    reason: str = ""  # empty if sized; else why zero

    def to_dict(self) -> dict[str, Any]:
        return {
            "size": self.size,
            "notional": self.notional,
            "risk_usd": self.risk_usd,
            "scale": self.scale,
            "mode": self.mode,
            "reason": self.reason,
        }


def stop_frac(p: StinkParams) -> float:
    """Fraction of fill price assumed as max adverse move for risk math."""
    if p.stop_loss is not None and p.stop_loss > 0:
        return float(p.stop_loss)
    return float(p.risk_stop_frac)


def risk_budget_usd(p: StinkParams) -> float:
    """USD risk allowed for one new fill before soft scales / hard caps."""
    mode = p.sizing_mode.lower().strip()
    if mode in ("flat", "off", "none"):
        return float("nan")
    budget = float(p.equity_usd) * float(p.risk_bps) * 1e-4
    if p.max_loss_usd is not None and p.max_loss_usd > 0:
        budget = min(budget, float(p.max_loss_usd))
    return max(0.0, budget)


def position_risk_usd(size: float, fill_px: float, p: StinkParams) -> float:
    """Open risk for an existing lot (same stop convention as new fills)."""
    sf = stop_frac(p)
    return float(max(0.0, size) * max(0.0, fill_px) * sf)


def vol_scale(rv: float, rv_thr: float, p: StinkParams) -> float:
    """Shrink size when realized vol is above the arming threshold (loud)."""
    if not p.vol_size_scale:
        return 1.0
    if not (rv == rv and rv_thr == rv_thr) or rv_thr <= 0:  # NaN-safe
        return 1.0
    if rv <= rv_thr:
        return 1.0
    # rv / thr = 2 → 0.5, floored
    raw = rv_thr / rv
    return float(max(p.vol_size_floor, min(1.0, raw)))


def depth_scale(depth: float, p: StinkParams) -> float:
    """Deeper limits → smaller size (more adverse path to fill / exit)."""
    if not p.depth_size_scale:
        return 1.0
    d = max(float(depth), 1e-6)
    ref = max(float(p.depth_size_ref), 1e-6)
    # depth = 2*ref → 0.5; floored
    raw = ref / d
    return float(max(p.depth_size_floor, min(1.0, raw)))


def inventory_scale(n_open: int, p: StinkParams) -> float:
    """Leave room under max_positions; full size when empty."""
    if not p.inventory_size_scale:
        return 1.0
    cap = max(int(p.max_positions), 1)
    remaining = max(0, cap - max(0, int(n_open)))
    if remaining <= 0:
        return 0.0
    return float(remaining / cap)


def session_size_mult(hour: int, p: StinkParams) -> float:
    """Optional session multiplier (same US hours as gate; 1.0 if session off)."""
    if not p.session_size_scale:
        return 1.0
    if not p.session_gate:
        return 1.0
    lo, hi = p.us_hours
    if lo <= int(hour) < hi:
        return float(p.us_size_mult)
    return 1.0


def compute_size(
    p: StinkParams,
    *,
    limit_px: float,
    mid_px: float,
    depth: float,
    size_fraction: float,
    hour: int,
    rv: float = float("nan"),
    rv_thr: float = float("nan"),
    n_open: int = 0,
    open_risk_usd: float = 0.0,
) -> SizeDecision:
    """Return base qty for one rung. Shared by sim and paper runner."""
    mode = p.sizing_mode.lower().strip()
    lim = float(limit_px)
    frac = float(size_fraction)
    if lim <= 0 or frac <= 0:
        return SizeDecision(0.0, 0.0, 0.0, 0.0, mode, reason="bad_limit_or_frac")

    if mode in ("flat", "off", "none"):
        # Match sim.session_mult (always apply when session_gate; ignore session_size_scale).
        smult = 1.0
        if p.session_gate:
            lo, hi = p.us_hours
            if lo <= int(hour) < hi:
                smult = float(p.us_size_mult)
        size = float(p.base_size) * frac * smult
        if size <= 0:
            return SizeDecision(0.0, 0.0, 0.0, smult, "flat", reason="nonpositive")
        sf = stop_frac(p)
        return SizeDecision(
            size=size,
            notional=size * lim,
            risk_usd=size * lim * sf,
            scale=smult,
            mode="flat",
        )

    # --- risk mode ---
    budget = risk_budget_usd(p)
    sf = stop_frac(p)
    if budget <= 0 or sf <= 0:
        return SizeDecision(0.0, 0.0, 0.0, 0.0, "risk", reason="zero_budget")

    # Soft scales (session optional; flat mode always used session_mult above)
    s_vol = vol_scale(float(rv), float(rv_thr), p)
    s_depth = depth_scale(float(depth), p)
    s_inv = inventory_scale(int(n_open), p)
    s_sess = session_size_mult(int(hour), p)
    scale = s_vol * s_depth * s_inv * s_sess
    if scale <= 0:
        return SizeDecision(0.0, 0.0, 0.0, 0.0, "risk", reason="scale_zero")

    # Mid distance: if limit is deeper than mid implies, already in depth_scale;
    # optional extra shrink when mid→limit distance >> depth_size_ref.
    if p.mid_distance_scale and mid_px > 0 and lim < mid_px:
        dist = (mid_px - lim) / mid_px
        if dist > p.depth_size_ref:
            scale *= max(p.depth_size_floor, p.depth_size_ref / dist)

    qty0 = (budget / (lim * sf)) * frac * scale

    # Hard caps
    size = qty0
    if p.max_base_qty is not None and p.max_base_qty > 0:
        size = min(size, float(p.max_base_qty))
    if p.max_notional is not None and p.max_notional > 0:
        size = min(size, float(p.max_notional) / lim)

    # Remaining open-risk headroom
    if p.max_open_risk is not None and p.max_open_risk > 0:
        headroom = float(p.max_open_risk) - float(open_risk_usd)
        if headroom <= 0:
            return SizeDecision(0.0, 0.0, 0.0, scale, "risk", reason="max_open_risk")
        size = min(size, headroom / (lim * sf))

    if size <= 1e-12:
        return SizeDecision(0.0, 0.0, 0.0, scale, "risk", reason="capped_zero")

    risk = size * lim * sf
    return SizeDecision(
        size=float(size),
        notional=float(size * lim),
        risk_usd=float(risk),
        scale=float(scale),
        mode="risk",
    )


def open_book_risk_usd(sizes_px: list[tuple[float, float]], p: StinkParams) -> float:
    """Sum risk over (size, fill_px) open lots."""
    return float(sum(position_risk_usd(s, px, p) for s, px in sizes_px))
