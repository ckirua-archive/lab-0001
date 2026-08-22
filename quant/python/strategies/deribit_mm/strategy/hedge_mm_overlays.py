"""Thin hedge-MM quote overlays for Deribit join_as + Cartea + XS stack.

Research-only helpers behind env masters (default **off**). Pure logic —
sims apply decisions to resting quotes; LIVE runner stays unchanged until
a PASS arm is explicitly paper-soaked.

Sources (steal map):
  - skew_damp: Barzykin–Bergault–Guéant–Lemmel price-reading (arXiv 2508.20225)
  - impact_beta: Campigli–Bormetti–Lillo time-varying trade info content
  - cont_phi: Cont–de Larrard short-term order-event prediction (soft size)
  - queue_ahead: Lokin–Yu fill probs + QUOTE_PLACEMENT_OB §D
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Sequence

BP = 1e-4

DEFAULT_SKEW_DAMP = False
DEFAULT_IMPACT_BETA = False
DEFAULT_CONT_PHI = False
DEFAULT_QUEUE_AHEAD = False

DEFAULT_READING_HALFLIFE_S = 30.0
DEFAULT_SKEW_LAMBDA = 2.0

DEFAULT_BETA_KAPPA = 0.15
DEFAULT_BETA_WIDEN_BPS = 1.5
DEFAULT_BETA_SOFTEN = 0.45
DEFAULT_BETA_SPIKE = 0.0008

DEFAULT_PHI_SIZE_FLOOR = 0.35

DEFAULT_Q_MAX = 8.0
DEFAULT_GAP_TICKS = 1.5


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class OverlayConfig:
    """Which overlays are active + knobs (env or explicit)."""

    skew_damp: bool = DEFAULT_SKEW_DAMP
    impact_beta: bool = DEFAULT_IMPACT_BETA
    cont_phi: bool = DEFAULT_CONT_PHI
    queue_ahead: bool = DEFAULT_QUEUE_AHEAD
    reading_halflife_s: float = DEFAULT_READING_HALFLIFE_S
    skew_lambda: float = DEFAULT_SKEW_LAMBDA
    beta_kappa: float = DEFAULT_BETA_KAPPA
    beta_widen_bps: float = DEFAULT_BETA_WIDEN_BPS
    beta_soften: float = DEFAULT_BETA_SOFTEN
    beta_spike: float = DEFAULT_BETA_SPIKE
    phi_size_floor: float = DEFAULT_PHI_SIZE_FLOOR
    q_max: float = DEFAULT_Q_MAX
    gap_ticks: float = DEFAULT_GAP_TICKS

    @classmethod
    def from_env(cls) -> OverlayConfig:
        return cls(
            skew_damp=_env_bool("DERIBIT_MM_SKEW_DAMP", DEFAULT_SKEW_DAMP),
            impact_beta=_env_bool("DERIBIT_MM_IMPACT_BETA", DEFAULT_IMPACT_BETA),
            cont_phi=_env_bool("DERIBIT_MM_CONT_PHI", DEFAULT_CONT_PHI),
            queue_ahead=_env_bool("DERIBIT_MM_QUEUE_AHEAD", DEFAULT_QUEUE_AHEAD),
            reading_halflife_s=_env_float(
                "DERIBIT_MM_READING_HALFLIFE_S", DEFAULT_READING_HALFLIFE_S
            ),
            skew_lambda=max(
                0.0, _env_float("DERIBIT_MM_SKEW_DAMP_LAMBDA", DEFAULT_SKEW_LAMBDA)
            ),
            beta_kappa=max(
                1e-6, _env_float("DERIBIT_MM_IMPACT_BETA_KAPPA", DEFAULT_BETA_KAPPA)
            ),
            beta_widen_bps=max(
                0.0, _env_float("DERIBIT_MM_IMPACT_BETA_WIDEN_BPS", DEFAULT_BETA_WIDEN_BPS)
            ),
            beta_soften=min(
                1.0,
                max(0.05, _env_float("DERIBIT_MM_IMPACT_BETA_SOFTEN", DEFAULT_BETA_SOFTEN)),
            ),
            beta_spike=max(
                0.0, _env_float("DERIBIT_MM_IMPACT_BETA_SPIKE", DEFAULT_BETA_SPIKE)
            ),
            phi_size_floor=min(
                1.0,
                max(
                    0.05,
                    _env_float("DERIBIT_MM_CONT_PHI_SIZE_FLOOR", DEFAULT_PHI_SIZE_FLOOR),
                ),
            ),
            q_max=max(1.0, _env_float("DERIBIT_MM_QUEUE_AHEAD_QMAX", DEFAULT_Q_MAX)),
            gap_ticks=max(
                0.5, _env_float("DERIBIT_MM_QUEUE_AHEAD_GAP_TICKS", DEFAULT_GAP_TICKS)
            ),
        )

    @property
    def any_enabled(self) -> bool:
        return bool(
            self.skew_damp or self.impact_beta or self.cont_phi or self.queue_ahead
        )


@dataclass(frozen=True)
class OverlayDecision:
    """Quote-side multipliers / price nudges for one book cycle."""

    bid_size_mult: float = 1.0
    ask_size_mult: float = 1.0
    widen_bps: float = 0.0
    join_next_bid: bool = False
    join_next_ask: bool = False
    skew_dampen: float = 1.0
    reading: float = 0.0
    beta: float = 0.0
    phi: float = 0.5
    reason: str = "ok"


class MarkoutReadingTracker:
    """EWMA of post-fill adverse markout (USD) — price-reading proxy."""

    def __init__(self, halflife_s: float = DEFAULT_READING_HALFLIFE_S) -> None:
        self.halflife_s = max(1.0, float(halflife_s))
        self._ewma = 0.0
        self._last_ts: float | None = None
        self.n_updates = 0

    def push_fill_markout(self, ts_s: float, markout_usd: float) -> float:
        """Push signed maker markout (negative = adverse). Reading = max(0, -mo)."""
        adverse = max(0.0, -float(markout_usd))
        t = float(ts_s)
        if self._last_ts is None:
            self._ewma = adverse
            self._last_ts = t
            self.n_updates = 1
            return self._ewma
        dt = max(0.0, t - self._last_ts)
        decay = math.exp(-dt * math.log(2.0) / self.halflife_s)
        self._ewma = decay * self._ewma + (1.0 - decay) * adverse
        self._last_ts = t
        self.n_updates += 1
        return self._ewma

    @property
    def reading(self) -> float:
        return float(self._ewma)


class ImpactBetaTracker:
    """One-pass score-driven Kyle impact β on signed aggressor prints."""

    def __init__(self, kappa: float = DEFAULT_BETA_KAPPA) -> None:
        self.kappa = max(1e-6, float(kappa))
        self.beta = 0.0
        self._pending_s: float | None = None
        self._pending_mid: float | None = None
        self.n_updates = 0

    def on_print(self, mid: float, side: str) -> None:
        s = 1.0 if str(side).lower() in ("buy", "b", "1") else -1.0
        if (
            self._pending_s is not None
            and self._pending_mid is not None
            and float(mid) > 0.0
            and self._pending_mid > 0.0
        ):
            r = (float(mid) - self._pending_mid) / self._pending_mid
            s0 = self._pending_s
            err = r - self.beta * s0
            self.beta = self.beta + self.kappa * s0 * err
            self.n_updates += 1
        self._pending_s = s
        self._pending_mid = float(mid) if float(mid) > 0.0 else None


def cont_phi(bid_sz: float, ask_sz: float) -> float:
    """P(next up) ≈ qb / (qb+qa). Neutral 0.5 when empty."""
    qb = max(0.0, float(bid_sz))
    qa = max(0.0, float(ask_sz))
    tot = qb + qa
    if tot <= 1e-12:
        return 0.5
    return qb / tot


def phi_size_mults(
    phi: float, *, floor: float = DEFAULT_PHI_SIZE_FLOOR
) -> tuple[float, float]:
    """Soft size: shrink the side hurt by likely next mid move (never hard pause)."""
    flo = min(1.0, max(0.05, float(floor)))
    p = min(1.0, max(0.0, float(phi)))
    ask_mult = flo + (1.0 - flo) * (1.0 - p)
    bid_mult = flo + (1.0 - flo) * p
    return bid_mult, ask_mult


def queue_ahead_join_next(
    *,
    touch_sz: float,
    clip_usd: float,
    q_max: float = DEFAULT_Q_MAX,
    gap_ticks: float = DEFAULT_GAP_TICKS,
    next_level_gap_ticks: float = 1.0,
) -> bool:
    """True → join next tick (don't sit last behind a whale at L0)."""
    clip = max(1e-9, float(clip_usd))
    if float(touch_sz) / clip < float(q_max):
        return False
    return float(next_level_gap_ticks) <= float(gap_ticks) + 1e-12


def skew_dampen_factor(
    reading: float, *, lam: float = DEFAULT_SKEW_LAMBDA, scale_usd: float = 0.05
) -> float:
    """Multiply inventory-adding aggressiveness: 1/(1+λ·reading/scale)."""
    r = max(0.0, float(reading))
    sc = max(1e-9, float(scale_usd))
    return 1.0 / (1.0 + max(0.0, float(lam)) * (r / sc))


def evaluate_overlays(
    *,
    config: OverlayConfig,
    reading: float = 0.0,
    beta: float = 0.0,
    bid_sz: float = 0.0,
    ask_sz: float = 0.0,
    clip_usd: float = 10.0,
    local_btc: float = 0.0,
    net_delta: float = 0.0,
) -> OverlayDecision:
    """Compose active overlays into one quote decision."""
    cfg = config
    bid_m = 1.0
    ask_m = 1.0
    widen = 0.0
    join_b = False
    join_a = False
    damp = 1.0
    reasons: list[str] = []
    phi = cont_phi(bid_sz, ask_sz)

    if cfg.skew_damp:
        damp = skew_dampen_factor(reading, lam=cfg.skew_lambda)
        inv = float(local_btc) if abs(float(local_btc)) > 1e-15 else float(net_delta)
        if inv > 1e-15:
            bid_m *= damp
            reasons.append(f"skew_damp_bid={damp:.3f}")
        elif inv < -1e-15:
            ask_m *= damp
            reasons.append(f"skew_damp_ask={damp:.3f}")

    if cfg.impact_beta:
        b = float(beta)
        if abs(b) >= cfg.beta_spike:
            widen = cfg.beta_widen_bps
            if b > 0:
                ask_m *= cfg.beta_soften
                reasons.append("beta_soft_ask")
            else:
                bid_m *= cfg.beta_soften
                reasons.append("beta_soft_bid")
            reasons.append(f"beta_widen={widen:.2f}")

    if cfg.cont_phi:
        bm, am = phi_size_mults(phi, floor=cfg.phi_size_floor)
        bid_m *= bm
        ask_m *= am
        reasons.append(f"phi={phi:.3f}")

    if cfg.queue_ahead:
        if queue_ahead_join_next(
            touch_sz=bid_sz, clip_usd=clip_usd, q_max=cfg.q_max, gap_ticks=cfg.gap_ticks
        ):
            join_b = True
            reasons.append("q_ahead_bid")
        if queue_ahead_join_next(
            touch_sz=ask_sz, clip_usd=clip_usd, q_max=cfg.q_max, gap_ticks=cfg.gap_ticks
        ):
            join_a = True
            reasons.append("q_ahead_ask")

    return OverlayDecision(
        bid_size_mult=max(0.0, min(1.0, bid_m)),
        ask_size_mult=max(0.0, min(1.0, ask_m)),
        widen_bps=max(0.0, widen),
        join_next_bid=join_b,
        join_next_ask=join_a,
        skew_dampen=damp,
        reading=float(reading),
        beta=float(beta),
        phi=phi,
        reason=",".join(reasons) if reasons else "ok",
    )


def _step_contract_usd(
    amount: float,
    *,
    contract_step: float = 10.0,
    min_order: float = 10.0,
    keep_one_lot: bool = False,
) -> float | None:
    """Floor USD size to a venue contract multiple; drop sub-lot soft sizes.

    Cont-φ / size mults run *after* ``_usd_amount`` and can yield 4/5/7/9 USD,
    which Deribit rejects (``must be a multiple of contract size``). Flooring
    (not rounding up) preserves soft-thinning for multi-lot clips.

    ``keep_one_lot`` holds the layer at one contract instead of dropping it.
    Soft size must never become a hard pause: on a one-lot clip every mult
    below 1.0 floors to zero, and the venue has no finer size to express.
    """
    step = float(contract_step) if contract_step and contract_step > 0 else 10.0
    min_o = float(min_order) if min_order and min_order > 0 else step
    raw = float(amount)
    if not math.isfinite(raw) or raw <= 1e-12:
        return None
    n = int(math.floor(raw / step + 1e-12))
    if n < 1:
        if not keep_one_lot:
            return None
        n = 1
    out = float(n * step)
    if out + 1e-12 < min_o:
        return None
    return out


def apply_overlay_quotes(
    bids: Sequence[tuple],
    asks: Sequence[tuple],
    *,
    decision: OverlayDecision,
    mid: float,
    tick: float,
    best_bid: float,
    best_ask: float,
    contract_step: float = 10.0,
    min_order: float = 10.0,
) -> tuple[list[tuple], list[tuple]]:
    """Apply size mults, widen, and join-next to (layer, px, amt, ro) tuples."""
    mid_f = float(mid)
    tick_f = max(1e-12, float(tick))
    widen_abs = mid_f * float(decision.widen_bps) * BP if mid_f > 0 else 0.0

    step_usd = float(contract_step) if contract_step and contract_step > 0 else 10.0

    out_bids: list[tuple] = []
    for layer_i, qpx, qamt, ro in bids:
        # Never Cont-φ soft-thin a reduce-only close below one contract — that
        # drops the only inventory-reducing clip and can naked the add side.
        size_mult = 1.0 if ro else float(decision.bid_size_mult)
        amt = _step_contract_usd(
            float(qamt) * size_mult,
            contract_step=contract_step,
            min_order=min_order,
            keep_one_lot=float(qamt) + 1e-12 >= step_usd,
        )
        if amt is None:
            continue
        px = float(qpx) - widen_abs
        if decision.join_next_bid:
            anchor = min(float(best_bid), float(qpx)) if best_bid > 0 else float(qpx)
            px = min(px, anchor - tick_f)
        if best_ask > 0:
            px = min(px, float(best_ask) - tick_f)
        if mid_f > 0:
            px = min(px, mid_f - tick_f)
        out_bids.append((layer_i, px, amt, ro))

    out_asks: list[tuple] = []
    for layer_i, qpx, qamt, ro in asks:
        size_mult = 1.0 if ro else float(decision.ask_size_mult)
        amt = _step_contract_usd(
            float(qamt) * size_mult,
            contract_step=contract_step,
            min_order=min_order,
            keep_one_lot=float(qamt) + 1e-12 >= step_usd,
        )
        if amt is None:
            continue
        px = float(qpx) + widen_abs
        if decision.join_next_ask:
            anchor = max(float(best_ask), float(qpx)) if best_ask > 0 else float(qpx)
            px = max(px, anchor + tick_f)
        if best_bid > 0:
            px = max(px, float(best_bid) + tick_f)
        if mid_f > 0:
            px = max(px, mid_f + tick_f)
        out_asks.append((layer_i, px, amt, ro))

    return out_bids, out_asks
