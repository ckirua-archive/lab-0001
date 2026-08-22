"""Trade-aware fair mid ("green line") for join_as reservation / skew.

Default **OFF**. Compose::

    f_t = (1-α) m^{micro}_t + α m^{BN}_t + η · μ̂_t − γ σ² T q_t

- ``m^{micro}`` from local BBO sizes (Deribit book).
- ``m^{BN}`` from Binance mid (tape bus / CH).
- ``μ̂`` from Cartea MO-α on **trades** (aggressor prints).
- Inventory term uses the same relative-vol AS form as ``inventory.reservation_price``.

Width stays join_as / fee-floor — this module only returns ``f``, never half-spread.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

from deribit_mm.strategy.basis_features import microprice as bbo_microprice
from deribit_mm.strategy.mo_alpha import MoAlphaConfig, MoAlphaTracker

BP = 1e-4

DEFAULT_ENABLED = False
DEFAULT_BN_ALPHA = 0.5
DEFAULT_ETA_BPS = 0.5  # bps of mid per unit μ̂ (Cartea α)
DEFAULT_INV_GAMMA = 0.1
DEFAULT_INV_HORIZON_S = 7.0 * 86400.0
DEFAULT_EMA_HALFLIFE_S = 0.0  # 0 = no EMA smooth
SECONDS_IN_YEAR = 365 * 24 * 3600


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


def fair_mid_enabled() -> bool:
    """``DERIBIT_MM_FAIR_MID=1`` enables composition (default off)."""
    return _env_bool("DERIBIT_MM_FAIR_MID", DEFAULT_ENABLED)


@dataclass(frozen=True)
class FairMidConfig:
    """Knobs for trade-aware fair mid. LIVE defaults keep path identical to mid."""

    enabled: bool = DEFAULT_ENABLED
    bn_alpha: float = DEFAULT_BN_ALPHA
    eta_bps: float = DEFAULT_ETA_BPS
    inv_gamma: float = DEFAULT_INV_GAMMA
    inv_horizon_s: float = DEFAULT_INV_HORIZON_S
    ema_halflife_s: float = DEFAULT_EMA_HALFLIFE_S
    use_micro: bool = True
    use_binance: bool = True
    use_cartea_mu: bool = True
    use_inv_skew: bool = True

    @classmethod
    def from_env(cls) -> FairMidConfig:
        return cls(
            enabled=fair_mid_enabled(),
            bn_alpha=_env_float("DERIBIT_MM_FAIR_MID_BN_ALPHA", DEFAULT_BN_ALPHA),
            eta_bps=_env_float("DERIBIT_MM_FAIR_MID_ETA_BPS", DEFAULT_ETA_BPS),
            inv_gamma=_env_float("DERIBIT_MM_FAIR_MID_INV_GAMMA", DEFAULT_INV_GAMMA),
            inv_horizon_s=_env_float(
                "DERIBIT_MM_FAIR_MID_INV_HORIZON_S", DEFAULT_INV_HORIZON_S
            ),
            ema_halflife_s=_env_float(
                "DERIBIT_MM_FAIR_MID_EMA_HALFLIFE_S", DEFAULT_EMA_HALFLIFE_S
            ),
        )

    def horizon_years(self) -> float:
        hs = max(0.0, float(self.inv_horizon_s))
        return hs / float(SECONDS_IN_YEAR) if hs > 0.0 else 0.0


@dataclass(frozen=True)
class FairMidSnapshot:
    """One update of the green-line fair."""

    fair: float
    mid: float
    micro: float | None
    bn_mid: float | None
    blend: float
    mu_hat: float
    eta_term: float
    inv_term: float
    q: float
    reason: str


def compose_fair_mid(
    mid: float,
    *,
    micro: float | None = None,
    bn_mid: float | None = None,
    mu_hat: float = 0.0,
    q: float = 0.0,
    sigma: float = 0.0,
    bn_alpha: float = DEFAULT_BN_ALPHA,
    eta_bps: float = DEFAULT_ETA_BPS,
    inv_gamma: float = DEFAULT_INV_GAMMA,
    inv_horizon_years: float = 0.0,
    use_micro: bool = True,
    use_binance: bool = True,
    use_cartea_mu: bool = True,
    use_inv_skew: bool = True,
) -> FairMidSnapshot:
    """Pure composition of ``f`` (no state). Degrades honestly when feeds missing."""
    m = float(mid)
    if not math.isfinite(m) or m <= 0.0:
        return FairMidSnapshot(
            fair=m,
            mid=m,
            micro=None,
            bn_mid=None,
            blend=m,
            mu_hat=0.0,
            eta_term=0.0,
            inv_term=0.0,
            q=float(q),
            reason="invalid_mid",
        )

    micro_v: float | None = None
    if use_micro and micro is not None and float(micro) > 0.0 and math.isfinite(float(micro)):
        micro_v = float(micro)
    local = micro_v if micro_v is not None else m

    bn_v: float | None = None
    if use_binance and bn_mid is not None and float(bn_mid) > 0.0 and math.isfinite(float(bn_mid)):
        bn_v = float(bn_mid)

    a = float(bn_alpha) if bn_v is not None else 0.0
    a = max(0.0, min(1.0, a))
    if bn_v is None or a <= 0.0:
        blend = local
        reason_parts = ["local" if micro_v is not None else "mid"]
    elif a >= 1.0:
        blend = bn_v
        reason_parts = ["bn"]
    else:
        blend = (1.0 - a) * local + a * bn_v
        reason_parts = ["blend"]

    mu = float(mu_hat) if use_cartea_mu else 0.0
    if not math.isfinite(mu):
        mu = 0.0
    eta = float(eta_bps) if use_cartea_mu else 0.0
    eta_term = m * eta * mu * BP if abs(eta) > 0.0 and abs(mu) > 0.0 else 0.0
    if abs(eta_term) > 0.0:
        reason_parts.append("mu")

    inv_term = 0.0
    qq = float(q)
    if use_inv_skew and abs(qq) > 0.0:
        sig = float(sigma)
        T = max(0.0, float(inv_horizon_years))
        g = max(0.0, float(inv_gamma))
        # Relative-vol AS: offset_frac = q·γ·σ²·T → dollars = mid * offset_frac
        offset_frac = qq * g * (sig * sig) * T
        if math.isfinite(offset_frac):
            inv_term = m * offset_frac
            if abs(inv_term) > 0.0:
                reason_parts.append("inv")

    fair = blend + eta_term - inv_term
    if not math.isfinite(fair) or fair <= 0.0:
        fair = m
        reason_parts = ["fallback_mid"]

    return FairMidSnapshot(
        fair=float(fair),
        mid=m,
        micro=micro_v,
        bn_mid=bn_v,
        blend=float(blend),
        mu_hat=mu,
        eta_term=float(eta_term),
        inv_term=float(inv_term),
        q=qq,
        reason="+".join(reason_parts),
    )


class FairMidState:
    """Online fair mid: push trades into Cartea μ̂, then ``update(...) -> f``.

    Safe when disabled: ``update`` returns exchange mid and still tracks μ̂ for
    research/shadow.
    """

    def __init__(
        self,
        config: FairMidConfig | None = None,
        *,
        mo_config: MoAlphaConfig | None = None,
    ) -> None:
        self.config = config or FairMidConfig.from_env()
        mo_cfg = mo_config
        if mo_cfg is None:
            # Shadow tracker always on so research can read μ̂; gate via FairMidConfig.
            mo_cfg = MoAlphaConfig(enabled=True)
        self.mo = MoAlphaTracker(mo_cfg)
        self._ema: float | None = None
        self._ema_ts_ms: int | None = None
        self.last: FairMidSnapshot | None = None

    def clear(self) -> None:
        self.mo.clear()
        self._ema = None
        self._ema_ts_ms = None
        self.last = None

    def push_trade(self, ts_s: float, side: str, *, weight: float = 1.0) -> float:
        """Feed one aggressor print into Cartea μ̂."""
        return self.mo.push_aggressor(float(ts_s), side, weight=weight)

    def _ema_smooth(self, fair: float, ts_ms: int | None) -> float:
        hl = float(self.config.ema_halflife_s)
        if hl <= 0.0:
            return fair
        if self._ema is None:
            self._ema = fair
            self._ema_ts_ms = ts_ms
            return fair
        if ts_ms is not None and self._ema_ts_ms is not None:
            dt_s = max(0.0, (int(ts_ms) - int(self._ema_ts_ms)) / 1000.0)
        else:
            dt_s = 1.0
        alpha = 1.0 - math.pow(0.5, dt_s / max(1e-6, hl))
        alpha = min(1.0, max(0.0, alpha))
        self._ema = alpha * fair + (1.0 - alpha) * float(self._ema)
        self._ema_ts_ms = ts_ms
        return float(self._ema)

    def update(
        self,
        *,
        mid: float,
        bid: float | None = None,
        ask: float | None = None,
        bid_sz: float | None = None,
        ask_sz: float | None = None,
        bn_mid: float | None = None,
        inv_q: float = 0.0,
        sigma: float = 0.0,
        ts_ms: int | None = None,
        now_s: float | None = None,
    ) -> float:
        """Return fair ``f`` from BBO / BN mid / inventory + trade-driven μ̂."""
        cfg = self.config
        m = float(mid)
        if not cfg.enabled:
            snap = FairMidSnapshot(
                fair=m,
                mid=m,
                micro=None,
                bn_mid=None,
                blend=m,
                mu_hat=float(self.mo.alpha),
                eta_term=0.0,
                inv_term=0.0,
                q=float(inv_q),
                reason="disabled",
            )
            self.last = snap
            return m

        if now_s is not None:
            self.mo.decay_to(float(now_s))

        micro = None
        if cfg.use_micro:
            micro = bbo_microprice(bid, ask, bid_sz, ask_sz)

        snap = compose_fair_mid(
            m,
            micro=micro,
            bn_mid=bn_mid,
            mu_hat=float(self.mo.alpha),
            q=float(inv_q),
            sigma=float(sigma),
            bn_alpha=cfg.bn_alpha,
            eta_bps=cfg.eta_bps,
            inv_gamma=cfg.inv_gamma,
            inv_horizon_years=cfg.horizon_years(),
            use_micro=cfg.use_micro,
            use_binance=cfg.use_binance,
            use_cartea_mu=cfg.use_cartea_mu,
            use_inv_skew=cfg.use_inv_skew,
        )
        fair = self._ema_smooth(snap.fair, ts_ms)
        if fair != snap.fair:
            snap = FairMidSnapshot(
                fair=float(fair),
                mid=snap.mid,
                micro=snap.micro,
                bn_mid=snap.bn_mid,
                blend=snap.blend,
                mu_hat=snap.mu_hat,
                eta_term=snap.eta_term,
                inv_term=snap.inv_term,
                q=snap.q,
                reason=snap.reason + "+ema",
            )
        self.last = snap
        return float(snap.fair)


__all__ = [
    "BP",
    "FairMidConfig",
    "FairMidSnapshot",
    "FairMidState",
    "compose_fair_mid",
    "fair_mid_enabled",
]
