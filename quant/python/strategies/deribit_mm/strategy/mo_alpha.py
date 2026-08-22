"""Cartea–Wang latent MO alpha α_t → AS reservation skew / one-side pause.

Pure helpers behind ``DERIBIT_MM_MO_ALPHA=0`` (default **off**). Does **not**
wire the LIVE runner; engine may call ``evaluate_mo_alpha`` when a later agent
enables the flag.

Source (Focus+Extract): Cartea & Wang (2019) *Market Making with Alpha Signals*
(SSRN 3439440) via ``auto-research/papers/MM Papers/Market_Making_with_Alpha_Signals.ipynb``.

Closed form (eq. 14) / discrete AR(1)::

    α_{t+Δ} = e^{-κ Δ} α_t + η⁺ n^{buy}_t − η⁻ n^{sell}_t

Positive α (buy aggressor burst) → raise reservation (more aggressive bids,
less aggressive asks) and optionally suppress the adverse ask. Negative α
mirrors on the bid.

Typical call site (behind the env flag)::

    cfg = MoAlphaConfig.from_env()
    tracker.push_aggressor(ts, side="buy")  # or evaluate_mo_alpha on counts
    decision = tracker.evaluate(now=ts)
    r = apply_mo_alpha_reservation(reservation, mid, decision)
    if decision.no_trade_bid:
        intent.bids.clear()
    if decision.no_trade_ask:
        intent.asks.clear()
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

BP = 1e-4

# Env: DERIBIT_MM_MO_ALPHA=1 enables; remaining DERIBIT_MM_MO_ALPHA_* tune knobs.
DEFAULT_ENABLED = False
DEFAULT_KAPPA = 1.0  # 1/s → half-life ln(2)/κ ≈ 0.69 s (crypto-adapted)
DEFAULT_ETA_POS = 1.0
DEFAULT_ETA_NEG = 1.0
DEFAULT_SKEW_SCALE = 0.5  # reservation skew bps per unit α
DEFAULT_MAX_SKEW_BPS = 8.0
DEFAULT_NO_TRADE_ABS = 3.0  # |α| threshold to drop adverse LO
DEFAULT_MIN_EVENTS = 1  # min MO events in last update for no_trade

AggressorSide = Literal["buy", "sell"]
NoTradeSide = Literal["bid", "ask"]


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


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(float(raw))
    except ValueError:
        return default


def mo_alpha_enabled() -> bool:
    """``DERIBIT_MM_MO_ALPHA=1`` turns the signal on (default off)."""
    return _env_bool("DERIBIT_MM_MO_ALPHA", DEFAULT_ENABLED)


@dataclass(frozen=True)
class MoAlphaConfig:
    """Env-driven knobs for Cartea α_t → AS reservation / LO gate."""

    enabled: bool = DEFAULT_ENABLED
    kappa: float = DEFAULT_KAPPA
    eta_pos: float = DEFAULT_ETA_POS
    eta_neg: float = DEFAULT_ETA_NEG
    skew_scale: float = DEFAULT_SKEW_SCALE
    max_skew_bps: float = DEFAULT_MAX_SKEW_BPS
    no_trade_abs: float = DEFAULT_NO_TRADE_ABS
    min_events: int = DEFAULT_MIN_EVENTS

    @classmethod
    def from_env(cls) -> MoAlphaConfig:
        """Load ``DERIBIT_MM_MO_ALPHA`` / ``DERIBIT_MM_MO_ALPHA_*`` knobs."""
        return cls(
            enabled=mo_alpha_enabled(),
            kappa=max(1e-9, _env_float("DERIBIT_MM_MO_ALPHA_KAPPA", DEFAULT_KAPPA)),
            eta_pos=max(0.0, _env_float("DERIBIT_MM_MO_ALPHA_ETA_POS", DEFAULT_ETA_POS)),
            eta_neg=max(0.0, _env_float("DERIBIT_MM_MO_ALPHA_ETA_NEG", DEFAULT_ETA_NEG)),
            skew_scale=_env_float("DERIBIT_MM_MO_ALPHA_SKEW_SCALE", DEFAULT_SKEW_SCALE),
            max_skew_bps=max(
                0.0, _env_float("DERIBIT_MM_MO_ALPHA_MAX_SKEW_BPS", DEFAULT_MAX_SKEW_BPS)
            ),
            no_trade_abs=max(
                0.0, _env_float("DERIBIT_MM_MO_ALPHA_NO_TRADE_ABS", DEFAULT_NO_TRADE_ABS)
            ),
            min_events=max(1, _env_int("DERIBIT_MM_MO_ALPHA_MIN_EVENTS", DEFAULT_MIN_EVENTS)),
        )

    def half_life_s(self) -> float:
        """``ln(2) / κ`` mean-reversion half-life in seconds."""
        return math.log(2.0) / float(self.kappa)


@dataclass(frozen=True)
class MoAlphaDecision:
    """Quote-control snapshot from latent MO alpha."""

    alpha: float
    skew_bps: float  # additive reservation skew (positive → raise r)
    no_trade_bid: bool
    no_trade_ask: bool
    n_buy: float
    n_sell: float
    reason: str


_NEUTRAL = MoAlphaDecision(
    alpha=0.0,
    skew_bps=0.0,
    no_trade_bid=False,
    no_trade_ask=False,
    n_buy=0.0,
    n_sell=0.0,
    reason="disabled",
)


def _normalize_side(side: str | None) -> AggressorSide | None:
    if side is None:
        return None
    s = str(side).strip().lower()
    if s in ("buy", "b", "bid", "1", "buyer", "aggressor_buy"):
        return "buy"
    if s in ("sell", "s", "ask", "offer", "-1", "seller", "aggressor_sell"):
        return "sell"
    return None


def decay_factor(kappa: float, dt_s: float) -> float:
    """``e^{-κ Δ}`` with ``dt_s`` clamped to ≥0."""
    k = max(0.0, float(kappa))
    dt = max(0.0, float(dt_s))
    if k <= 0.0 or dt <= 0.0:
        return 1.0
    return float(math.exp(-k * dt))


def alpha_step(
    alpha: float,
    *,
    n_buy: float,
    n_sell: float,
    dt_s: float,
    kappa: float,
    eta_pos: float,
    eta_neg: float,
) -> float:
    """One discrete Cartea step: ``α' = e^{-κΔ} α + η⁺ n_buy − η⁻ n_sell``."""
    decay = decay_factor(kappa, dt_s)
    shock = float(eta_pos) * float(n_buy) - float(eta_neg) * float(n_sell)
    out = decay * float(alpha) + shock
    if not math.isfinite(out):
        return 0.0
    return float(out)


def alpha_path(
    n_buy: Sequence[float],
    n_sell: Sequence[float],
    *,
    kappa: float,
    eta_pos: float,
    eta_neg: float,
    dt_s: float,
    alpha0: float = 0.0,
) -> list[float]:
    """Batch AR(1) path (same recursion as the notebook ``lfilter`` form)."""
    if len(n_buy) != len(n_sell):
        raise ValueError("n_buy and n_sell must have equal length")
    a = float(alpha0)
    out: list[float] = []
    for nb, ns in zip(n_buy, n_sell):
        a = alpha_step(
            a,
            n_buy=float(nb),
            n_sell=float(ns),
            dt_s=dt_s,
            kappa=kappa,
            eta_pos=eta_pos,
            eta_neg=eta_neg,
        )
        out.append(a)
    return out


def skew_bps_from_alpha(
    alpha: float,
    *,
    skew_scale: float,
    max_skew_bps: float,
) -> float:
    """Map α → reservation skew in bps; clip to ``±max_skew_bps``."""
    raw = float(skew_scale) * float(alpha)
    if not math.isfinite(raw):
        return 0.0
    cap = max(0.0, float(max_skew_bps))
    if cap > 0.0:
        raw = max(-cap, min(cap, raw))
    return float(raw)


def adverse_side(alpha: float) -> NoTradeSide | None:
    """Adverse resting side under Cartea policy (α>0 → ask, α<0 → bid)."""
    if alpha > 0.0:
        return "ask"
    if alpha < 0.0:
        return "bid"
    return None


def evaluate_mo_alpha(
    alpha: float,
    *,
    n_buy: float = 0.0,
    n_sell: float = 0.0,
    config: MoAlphaConfig | None = None,
) -> MoAlphaDecision:
    """Turn current α into skew / one-side ``no_trade``.

    When ``config.enabled`` is false, returns a neutral decision. Speculative
    MO impulses from the paper are **not** emitted here (maker-only AS path).
    """
    cfg = config or MoAlphaConfig.from_env()
    if not cfg.enabled:
        return _NEUTRAL

    a = float(alpha)
    if not math.isfinite(a):
        a = 0.0
    skew = skew_bps_from_alpha(
        a, skew_scale=cfg.skew_scale, max_skew_bps=cfg.max_skew_bps
    )
    no_bid = False
    no_ask = False
    reason = "ok"
    n_events = float(n_buy) + float(n_sell)
    if (
        cfg.no_trade_abs > 0.0
        and abs(a) >= cfg.no_trade_abs
        and n_events >= float(cfg.min_events)
    ):
        side = adverse_side(a)
        if side == "ask":
            no_ask = True
            reason = "mo_alpha_no_trade_ask"
        elif side == "bid":
            no_bid = True
            reason = "mo_alpha_no_trade_bid"
    elif abs(skew) > 0.0:
        reason = "mo_alpha_skew"
    elif a == 0.0:
        reason = "alpha_zero"

    return MoAlphaDecision(
        alpha=a,
        skew_bps=float(skew),
        no_trade_bid=no_bid,
        no_trade_ask=no_ask,
        n_buy=float(n_buy),
        n_sell=float(n_sell),
        reason=reason,
    )


def apply_mo_alpha_reservation(
    reservation: float,
    mid: float,
    decision: MoAlphaDecision,
) -> float:
    """Shift AS reservation by ``decision.skew_bps`` of ``mid``.

    ``r' = r + mid · skew_bps · BP``. Positive skew raises r (aggressive bids /
    defensive asks). Finite / non-positive mid → return ``reservation`` unchanged.
    """
    r = float(reservation)
    m = float(mid)
    if not math.isfinite(r) or not math.isfinite(m) or m <= 0.0:
        return r
    skew = float(decision.skew_bps)
    if not math.isfinite(skew) or skew == 0.0:
        return r
    out = r + m * skew * BP
    if not math.isfinite(out):
        return r
    return float(out)


class MoAlphaTracker:
    """Online Cartea α_t from aggressor prints / count buckets.

    Safe to construct always; when ``config.enabled`` is false, ``evaluate`` is
    neutral and updates still track α for shadow / research.
    """

    def __init__(self, config: MoAlphaConfig | None = None) -> None:
        self.config = config or MoAlphaConfig.from_env()
        self.alpha: float = 0.0
        self._last_ts: float | None = None
        self._last_n_buy: float = 0.0
        self._last_n_sell: float = 0.0

    def clear(self) -> None:
        self.alpha = 0.0
        self._last_ts = None
        self._last_n_buy = 0.0
        self._last_n_sell = 0.0

    def update_counts(
        self,
        *,
        n_buy: float,
        n_sell: float,
        ts: float,
        dt_s: float | None = None,
    ) -> float:
        """Apply a bin of buy/sell MO counts at ``ts``; return new α."""
        cfg = self.config
        if dt_s is None:
            if self._last_ts is None:
                dt = 0.0
            else:
                dt = max(0.0, float(ts) - float(self._last_ts))
        else:
            dt = max(0.0, float(dt_s))
        self.alpha = alpha_step(
            self.alpha,
            n_buy=float(n_buy),
            n_sell=float(n_sell),
            dt_s=dt,
            kappa=cfg.kappa,
            eta_pos=cfg.eta_pos,
            eta_neg=cfg.eta_neg,
        )
        self._last_ts = float(ts)
        self._last_n_buy = float(n_buy)
        self._last_n_sell = float(n_sell)
        return float(self.alpha)

    def push_aggressor(
        self,
        ts: float,
        side: str,
        *,
        weight: float = 1.0,
    ) -> float:
        """One aggressor print (count weight default 1). Decay uses wall Δt."""
        agg = _normalize_side(side)
        if agg is None:
            return float(self.alpha)
        w = abs(float(weight))
        if not math.isfinite(w) or w <= 0.0:
            return float(self.alpha)
        nb = w if agg == "buy" else 0.0
        ns = w if agg == "sell" else 0.0
        return self.update_counts(n_buy=nb, n_sell=ns, ts=float(ts))

    def decay_to(self, ts: float) -> float:
        """Pure mean-reversion to ``ts`` with no new shocks."""
        return self.update_counts(n_buy=0.0, n_sell=0.0, ts=float(ts))

    def evaluate(self, *, now: float | None = None) -> MoAlphaDecision:
        """Snapshot decision; optionally decay to ``now`` first (no shock)."""
        if now is not None and self._last_ts is not None and float(now) > float(self._last_ts):
            self.decay_to(float(now))
        return evaluate_mo_alpha(
            self.alpha,
            n_buy=self._last_n_buy,
            n_sell=self._last_n_sell,
            config=self.config,
        )


def decision_from_mapping(
    payload: Mapping[str, object],
    *,
    config: MoAlphaConfig | None = None,
) -> MoAlphaDecision:
    """Research helper: build a decision from a dict with ``alpha`` / counts."""
    a = float(payload.get("alpha", 0.0) or 0.0)
    nb = float(payload.get("n_buy", 0.0) or 0.0)
    ns = float(payload.get("n_sell", 0.0) or 0.0)
    return evaluate_mo_alpha(a, n_buy=nb, n_sell=ns, config=config)


__all__ = [
    "BP",
    "AggressorSide",
    "MoAlphaConfig",
    "MoAlphaDecision",
    "MoAlphaTracker",
    "NoTradeSide",
    "adverse_side",
    "alpha_path",
    "alpha_step",
    "apply_mo_alpha_reservation",
    "decay_factor",
    "decision_from_mapping",
    "evaluate_mo_alpha",
    "mo_alpha_enabled",
    "skew_bps_from_alpha",
]
