"""Sepp discrete hedge bands + Carr soft-PT / wide hard fuse.

Pure helpers behind ``DERIBIT_MM_DISCRETE_HEDGE=0`` (default **off**).
Does **not** change LIVE systemd or auto-wire the runner; evaluate for
logging / sim / offline band proposals.

Sources (auto-research ``papers/delta-hedging``):

* Sepp (2013) — mean / cost ∝√N / variance p/N+f → Sharpe-optimal ``N*``,
  price band ``α_S = σ_r √(T/N*)``. Futures MM uses a **cash-gamma-free**
  cost–variance proxy scaled by equity capacity.
* Carr–LdP OTR — market-making ⇒ small profit-take + **wide** stop-loss.
  Mapped here to early one-sided soft correction vs rare hard flatten fuse.

Typical call site (behind the env flag)::

    cfg = DiscreteHedgeConfig.from_env()
    d = evaluate_discrete_hedge(net_delta_btc, equity_btc, rv=sigma, config=cfg)
    # log d.hedge_urgency / d.should_flatten / d.soft_band_btc / d.hard_band_btc
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Literal

from deribit_mm.strategy.fees import DEFAULT_MAKER_FEE_BPS, DEFAULT_TAKER_FEE_BPS

BP = 1e-4
SECONDS_IN_YEAR = 365 * 24 * 3600

# Env: DERIBIT_MM_DISCRETE_HEDGE=1 enables; remaining DERIBIT_MM_DISCRETE_HEDGE_* tune.
DEFAULT_ENABLED = False
DEFAULT_HORIZON_S = 3600.0  # 1h rehedge design horizon
DEFAULT_RV = 0.40  # relative annualized prior when caller omits RV
DEFAULT_IRREDUCIBLE_FRAC = 0.05  # f ≈ frac * (p at N=1) style floor
DEFAULT_EDGE_FRAC_OF_K = 0.5  # MM "u" proxy ≈ edge_frac * k * equity
# Retuned 2026-08-20 (grid in research/DISCRETE_HEDGE_SIM.md): soft/hard=0.55
DEFAULT_SOFT_PT_SIGMA = 1.65  # Carr soft PT in α_S units (small)
DEFAULT_HARD_SL_SIGMA = 3.0  # Carr wide SL in α_S units (fuse)
DEFAULT_TOLERATE_FRAC = 0.65  # residual Δ zone as fraction of soft
DEFAULT_BAND_SCALE = 1.0  # soft_btc = equity * α_S * soft_pt_sigma * scale
DEFAULT_SOFT_PT_ENABLED = True  # Carr soft correction when |Δ|≥soft (sim/paper)
DEFAULT_SOFT_COOLDOWN_S = 15.0
DEFAULT_HARD_COOLDOWN_S = 8.0
DEFAULT_HARD_WIDEN = 1.75  # operational hard = live_hard × widen × N* adj
DEFAULT_MIN_BAND_BTC = 0.0
DEFAULT_MAX_HARD_BTC = 0.0  # 0 → no cap (caller / existing MAX_NET may clamp)
DEFAULT_N_STAR_FLOOR = 2.0
DEFAULT_N_STAR_CAP = 5000.0

BandZone = Literal["ok", "tolerate", "soft", "hard"]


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


def discrete_hedge_enabled() -> bool:
    """``DERIBIT_MM_DISCRETE_HEDGE=1`` turns scoring / band proposals on (default off)."""
    return _env_bool("DERIBIT_MM_DISCRETE_HEDGE", DEFAULT_ENABLED)


@dataclass(frozen=True)
class DiscreteHedgeConfig:
    """Env-driven knobs for Sepp N*/bands + Carr soft-PT / hard fuse."""

    enabled: bool = DEFAULT_ENABLED
    horizon_s: float = DEFAULT_HORIZON_S
    rv: float = DEFAULT_RV
    maker_fee_bps: float = DEFAULT_MAKER_FEE_BPS
    taker_fee_bps: float = DEFAULT_TAKER_FEE_BPS
    # Proportional cost k for Sepp cost term (defaults to taker bps — flatten path).
    cost_bps: float = DEFAULT_TAKER_FEE_BPS
    edge_frac_of_k: float = DEFAULT_EDGE_FRAC_OF_K
    irreducible_frac: float = DEFAULT_IRREDUCIBLE_FRAC
    soft_pt_sigma: float = DEFAULT_SOFT_PT_SIGMA
    hard_sl_sigma: float = DEFAULT_HARD_SL_SIGMA
    tolerate_frac: float = DEFAULT_TOLERATE_FRAC
    band_scale: float = DEFAULT_BAND_SCALE
    soft_pt_enabled: bool = DEFAULT_SOFT_PT_ENABLED
    soft_cooldown_s: float = DEFAULT_SOFT_COOLDOWN_S
    hard_cooldown_s: float = DEFAULT_HARD_COOLDOWN_S
    hard_widen: float = DEFAULT_HARD_WIDEN
    min_band_btc: float = DEFAULT_MIN_BAND_BTC
    max_hard_btc: float = DEFAULT_MAX_HARD_BTC
    n_star_floor: float = DEFAULT_N_STAR_FLOOR
    n_star_cap: float = DEFAULT_N_STAR_CAP

    @classmethod
    def from_env(cls) -> DiscreteHedgeConfig:
        """Load ``DERIBIT_MM_DISCRETE_HEDGE`` / ``DERIBIT_MM_DISCRETE_HEDGE_*`` knobs."""
        maker = _env_float("DERIBIT_MM_MAKER_FEE_BPS", DEFAULT_MAKER_FEE_BPS)
        taker = _env_float("DERIBIT_MM_TAKER_FEE_BPS", DEFAULT_TAKER_FEE_BPS)
        cost = _env_float("DERIBIT_MM_DISCRETE_HEDGE_COST_BPS", taker)
        soft_pt = max(
            1e-9,
            _env_float(
                "DERIBIT_MM_DISCRETE_HEDGE_SOFT_PT_SIGMA", DEFAULT_SOFT_PT_SIGMA
            ),
        )
        hard_sl = max(
            soft_pt,
            _env_float(
                "DERIBIT_MM_DISCRETE_HEDGE_HARD_SL_SIGMA", DEFAULT_HARD_SL_SIGMA
            ),
        )
        return cls(
            enabled=discrete_hedge_enabled(),
            horizon_s=max(
                1.0,
                _env_float(
                    "DERIBIT_MM_DISCRETE_HEDGE_HORIZON_S", DEFAULT_HORIZON_S
                ),
            ),
            rv=max(1e-6, _env_float("DERIBIT_MM_DISCRETE_HEDGE_RV", DEFAULT_RV)),
            maker_fee_bps=maker,
            taker_fee_bps=taker,
            cost_bps=max(0.0, cost),
            edge_frac_of_k=max(
                0.0,
                _env_float(
                    "DERIBIT_MM_DISCRETE_HEDGE_EDGE_FRAC", DEFAULT_EDGE_FRAC_OF_K
                ),
            ),
            irreducible_frac=max(
                0.0,
                min(
                    1.0,
                    _env_float(
                        "DERIBIT_MM_DISCRETE_HEDGE_IRREDUCIBLE_FRAC",
                        DEFAULT_IRREDUCIBLE_FRAC,
                    ),
                ),
            ),
            soft_pt_sigma=soft_pt,
            hard_sl_sigma=hard_sl,
            tolerate_frac=max(
                0.0,
                min(
                    1.0,
                    _env_float(
                        "DERIBIT_MM_DISCRETE_HEDGE_TOLERATE_FRAC",
                        DEFAULT_TOLERATE_FRAC,
                    ),
                ),
            ),
            band_scale=max(
                0.0,
                _env_float(
                    "DERIBIT_MM_DISCRETE_HEDGE_BAND_SCALE", DEFAULT_BAND_SCALE
                ),
            ),
            soft_pt_enabled=_env_bool(
                "DERIBIT_MM_DISCRETE_HEDGE_SOFT_PT", DEFAULT_SOFT_PT_ENABLED
            ),
            soft_cooldown_s=max(
                0.0,
                _env_float(
                    "DERIBIT_MM_DISCRETE_HEDGE_SOFT_COOLDOWN_S",
                    DEFAULT_SOFT_COOLDOWN_S,
                ),
            ),
            hard_cooldown_s=max(
                0.0,
                _env_float(
                    "DERIBIT_MM_DISCRETE_HEDGE_HARD_COOLDOWN_S",
                    DEFAULT_HARD_COOLDOWN_S,
                ),
            ),
            hard_widen=max(
                1.0,
                _env_float(
                    "DERIBIT_MM_DISCRETE_HEDGE_HARD_WIDEN", DEFAULT_HARD_WIDEN
                ),
            ),
            min_band_btc=max(
                0.0,
                _env_float(
                    "DERIBIT_MM_DISCRETE_HEDGE_MIN_BAND_BTC", DEFAULT_MIN_BAND_BTC
                ),
            ),
            max_hard_btc=max(
                0.0,
                _env_float(
                    "DERIBIT_MM_DISCRETE_HEDGE_MAX_HARD_BTC", DEFAULT_MAX_HARD_BTC
                ),
            ),
            n_star_floor=max(
                1.0,
                _env_float(
                    "DERIBIT_MM_DISCRETE_HEDGE_N_STAR_FLOOR", DEFAULT_N_STAR_FLOOR
                ),
            ),
            n_star_cap=max(
                1.0,
                _env_float(
                    "DERIBIT_MM_DISCRETE_HEDGE_N_STAR_CAP", DEFAULT_N_STAR_CAP
                ),
            ),
        )

    def horizon_years(self) -> float:
        hs = max(0.0, float(self.horizon_s))
        return hs / float(SECONDS_IN_YEAR) if hs > 0.0 else 0.0

    @property
    def cost_k(self) -> float:
        """Proportional transaction-cost rate (fraction of notional)."""
        return max(0.0, float(self.cost_bps)) * BP

    @property
    def soft_frac_of_hard(self) -> float:
        """Carr soft-PT / hard-SL ratio (``soft_pt_sigma / hard_sl_sigma``)."""
        hard = max(1e-12, float(self.hard_sl_sigma))
        return min(1.0, max(0.0, float(self.soft_pt_sigma) / hard))


@dataclass(frozen=True)
class SharpeProxyCoeffs:
    """Sepp-style ``(u, c, p, f)`` for futures inventory (no option Γ)."""

    u: float
    c: float
    p: float
    f: float
    equity_btc: float
    sigma_r: float
    k: float
    T: float


@dataclass(frozen=True)
class BandRecommendation:
    """Recommended abs-net BTC bands from N* / α_S + Carr asymmetry."""

    n_star: float
    alpha_s: float
    soft_band_btc: float
    hard_band_btc: float
    tolerate_band_btc: float
    soft_frac_of_hard: float
    coeffs: SharpeProxyCoeffs
    sharpe_at_n_star: float


@dataclass(frozen=True)
class DiscreteHedgeDecision:
    """Logging / sim snapshot: bands + urgency + flatten flag."""

    enabled: bool
    net_delta_btc: float
    abs_net_btc: float
    equity_btc: float
    n_star: float
    alpha_s: float
    soft_band_btc: float
    hard_band_btc: float
    tolerate_band_btc: float
    zone: BandZone
    soft_pt_intensity: float
    hedge_urgency: float
    should_flatten: bool
    sharpe_at_n_star: float
    reason: str


_NEUTRAL = DiscreteHedgeDecision(
    enabled=False,
    net_delta_btc=0.0,
    abs_net_btc=0.0,
    equity_btc=0.0,
    n_star=float("nan"),
    alpha_s=0.0,
    soft_band_btc=0.0,
    hard_band_btc=0.0,
    tolerate_band_btc=0.0,
    zone="ok",
    soft_pt_intensity=0.0,
    hedge_urgency=0.0,
    should_flatten=False,
    sharpe_at_n_star=float("nan"),
    reason="disabled",
)


def sharpe_ratio(
    N: float, u: float, c: float, p: float, f: float, *, T: float = 1.0
) -> float:
    """Sepp eq. (3.12): ``S(N) = T^{-1/2} (u - c√N) / √(p/N + f)``."""
    n = max(float(N), 1e-12)
    mean = float(u) - float(c) * math.sqrt(n)
    var = float(p) / n + float(f)
    if var <= 0.0 or not math.isfinite(var):
        return float("nan")
    vol = math.sqrt(var)
    if vol <= 0.0 or not math.isfinite(vol):
        return float("nan")
    t = max(float(T), 1e-18)
    return (1.0 / math.sqrt(t)) * mean / vol


def optimal_n_star(u: float, c: float, p: float, f: float) -> float:
    """Real root of Sepp eq. (3.14); continuous ``N* = 1/m²``.

    Returns ``nan`` when the Sharpe maximizer is degenerate (``u≤0`` or
    non-positive cost / reducible variance).
    """
    if u <= 0.0 or c <= 0.0 or p <= 0.0:
        return float("nan")
    cu = float(c) / float(u)
    Q = (4.0 / 9.0) * cu**2
    R = -((1.0 / 3.0) * cu**3 + 0.5 * float(c) * float(f) / (float(u) * float(p)))
    D = R**2 - Q**3
    A = (abs(R) + math.sqrt(max(D, 0.0))) ** (1.0 / 3.0)
    m = A + (Q / A if A != 0.0 else 0.0) + 2.0 * float(c) / (3.0 * float(u))
    if m <= 0.0 or not math.isfinite(m):
        return float("nan")
    return 1.0 / m**2


def alpha_s(sigma_r: float, T: float, N: float) -> float:
    """Sepp price band ``α_S = σ_r √(T/N)`` (eq. 3.5)."""
    n = max(float(N), 1e-12)
    t = max(float(T), 0.0)
    s = max(0.0, float(sigma_r))
    return s * math.sqrt(t / n)


def futures_sharpe_proxy_coeffs(
    equity_btc: float,
    sigma_r: float,
    k: float,
    T: float,
    *,
    edge_frac_of_k: float = DEFAULT_EDGE_FRAC_OF_K,
    irreducible_frac: float = DEFAULT_IRREDUCIBLE_FRAC,
) -> SharpeProxyCoeffs:
    """Cost–variance ``(u,c,p,f)`` proxy for futures inventory (no option Γ).

    Maps Sepp diffusion scales onto equity capacity ``G``:

    * ``c = k √(2/π) σ √T · G``  (cost ∝ √N)
    * ``p = 2 q σ⁴ T² G²`` with ``q = π√3/4`` (reducible variance ∝ 1/N)
    * ``u = edge_frac · k · G``  (small MM edge proxy; keeps N* interior)
    * ``f = irreducible_frac · p`` (jump / model floor → lower N*)
    """
    G = max(0.0, float(equity_btc))
    sig = max(1e-9, float(sigma_r))
    kk = max(0.0, float(k))
    t = max(1e-18, float(T))
    q = math.pi * math.sqrt(3.0) / 4.0
    c = kk * math.sqrt(2.0 / math.pi) * sig * math.sqrt(t) * G
    p = 2.0 * q * (sig**4) * (t**2) * (G**2)
    u = max(0.0, float(edge_frac_of_k)) * kk * G
    f = max(0.0, min(1.0, float(irreducible_frac))) * p
    return SharpeProxyCoeffs(
        u=u, c=c, p=p, f=f, equity_btc=G, sigma_r=sig, k=kk, T=t
    )


def _clamp_n_star(n: float, floor: float, cap: float) -> float:
    if not math.isfinite(n) or n <= 0.0:
        return float(floor)
    return min(max(float(n), float(floor)), float(cap))


def recommend_bands(
    equity_btc: float,
    *,
    sigma_r: float | None = None,
    k: float | None = None,
    T: float | None = None,
    config: DiscreteHedgeConfig | None = None,
) -> BandRecommendation:
    """Sepp ``N*`` → ``α_S`` → soft/hard/tolerate abs-net BTC bands.

    Soft = ``equity · α_S · soft_pt_sigma · band_scale`` (Carr small PT).
    Hard = soft · ``hard_sl_sigma / soft_pt_sigma`` (wide fuse).
    Tolerate = soft · ``tolerate_frac`` (residual Δ — don't thrash-flatten).
    """
    cfg = config or DiscreteHedgeConfig.from_env()
    eq = max(0.0, float(equity_btc))
    sig = max(1e-9, float(sigma_r) if sigma_r is not None else cfg.rv)
    kk = max(0.0, float(k) if k is not None else cfg.cost_k)
    t = max(1e-18, float(T) if T is not None else cfg.horizon_years())
    coeffs = futures_sharpe_proxy_coeffs(
        eq,
        sig,
        kk,
        t,
        edge_frac_of_k=cfg.edge_frac_of_k,
        irreducible_frac=cfg.irreducible_frac,
    )
    raw_n = optimal_n_star(coeffs.u, coeffs.c, coeffs.p, coeffs.f)
    n_star = _clamp_n_star(raw_n, cfg.n_star_floor, cfg.n_star_cap)
    a_s = alpha_s(sig, t, n_star)
    soft = eq * a_s * float(cfg.soft_pt_sigma) * float(cfg.band_scale)
    soft = max(float(cfg.min_band_btc), soft)
    ratio = max(1.0, float(cfg.hard_sl_sigma) / max(1e-12, float(cfg.soft_pt_sigma)))
    hard = soft * ratio
    if cfg.max_hard_btc > 0.0:
        hard = min(hard, float(cfg.max_hard_btc))
        soft = min(soft, hard)
    soft = min(soft, hard) if hard > 0.0 else soft
    tolerate = max(0.0, soft * float(cfg.tolerate_frac))
    s_at = sharpe_ratio(n_star, coeffs.u, coeffs.c, coeffs.p, coeffs.f, T=t)
    return BandRecommendation(
        n_star=float(n_star),
        alpha_s=float(a_s),
        soft_band_btc=float(soft),
        hard_band_btc=float(hard),
        tolerate_band_btc=float(tolerate),
        soft_frac_of_hard=float(cfg.soft_frac_of_hard),
        coeffs=coeffs,
        sharpe_at_n_star=float(s_at) if math.isfinite(s_at) else float("nan"),
    )


def band_zone(
    abs_net_btc: float,
    tolerate_band_btc: float,
    soft_band_btc: float,
    hard_band_btc: float,
) -> BandZone:
    """Classify |net| into tolerate / soft / hard (hard wins)."""
    a = abs(float(abs_net_btc))
    hard = float(hard_band_btc)
    soft = float(soft_band_btc)
    tol = float(tolerate_band_btc)
    if hard > 0.0 and a >= hard:
        return "hard"
    if soft > 0.0 and a >= soft:
        return "soft"
    if tol > 0.0 and a >= tol:
        return "tolerate"
    return "ok"


def soft_pt_intensity(
    abs_net_btc: float,
    tolerate_band_btc: float,
    soft_band_btc: float,
    hard_band_btc: float,
) -> float:
    """Carr-like one-sided soft-PT intensity in ``[0, 1]``.

    0 below tolerate; ramps through soft toward hard (1 at/above hard).
    """
    a = abs(float(abs_net_btc))
    tol = max(0.0, float(tolerate_band_btc))
    soft = max(tol, float(soft_band_btc))
    hard = max(soft, float(hard_band_btc))
    if a <= tol or hard <= tol:
        return 0.0
    if a >= hard:
        return 1.0
    # Two-segment ramp: tolerate→soft uses [0, 0.5]; soft→hard uses [0.5, 1].
    if a <= soft or soft <= tol:
        span = max(soft - tol, 1e-18)
        return 0.5 * min(1.0, max(0.0, (a - tol) / span))
    span = max(hard - soft, 1e-18)
    return 0.5 + 0.5 * min(1.0, max(0.0, (a - soft) / span))


def hedge_urgency(
    abs_net_btc: float,
    tolerate_band_btc: float,
    soft_band_btc: float,
    hard_band_btc: float,
) -> float:
    """``[0, 1]`` score for logging/sim: 0 in residual zone, 1 at hard fuse.

    Alias of :func:`soft_pt_intensity` (same geometry; name matches steal note).
    """
    return soft_pt_intensity(
        abs_net_btc, tolerate_band_btc, soft_band_btc, hard_band_btc
    )


def should_flatten(
    abs_net_btc: float,
    hard_band_btc: float,
    *,
    enabled: bool = True,
) -> bool:
    """Hard fuse: ``enabled`` and ``|net| >= hard`` (``hard > 0``)."""
    if not enabled:
        return False
    hard = float(hard_band_btc)
    if hard <= 0.0:
        return False
    return abs(float(abs_net_btc)) >= hard


def evaluate_discrete_hedge(
    net_delta_btc: float,
    equity_btc: float,
    *,
    rv: float | None = None,
    fee_bps: float | None = None,
    config: DiscreteHedgeConfig | None = None,
) -> DiscreteHedgeDecision:
    """Compute recommended bands + urgency / flatten from net Δ, equity, RV/fee.

    When ``config.enabled`` is false, returns a neutral disabled decision
    (bands still computed if you pass ``enabled=True`` config for shadow sims).
    """
    cfg = config or DiscreteHedgeConfig.from_env()
    net = float(net_delta_btc)
    abs_net = abs(net)
    eq = max(0.0, float(equity_btc))
    sig = float(rv) if rv is not None else cfg.rv
    k = (
        max(0.0, float(fee_bps)) * BP
        if fee_bps is not None
        else cfg.cost_k
    )
    rec = recommend_bands(eq, sigma_r=sig, k=k, config=cfg)
    if not cfg.enabled:
        return DiscreteHedgeDecision(
            enabled=False,
            net_delta_btc=net,
            abs_net_btc=abs_net,
            equity_btc=eq,
            n_star=rec.n_star,
            alpha_s=rec.alpha_s,
            soft_band_btc=rec.soft_band_btc,
            hard_band_btc=rec.hard_band_btc,
            tolerate_band_btc=rec.tolerate_band_btc,
            zone="ok",
            soft_pt_intensity=0.0,
            hedge_urgency=0.0,
            should_flatten=False,
            sharpe_at_n_star=rec.sharpe_at_n_star,
            reason="disabled",
        )

    zone = band_zone(
        abs_net, rec.tolerate_band_btc, rec.soft_band_btc, rec.hard_band_btc
    )
    intensity = soft_pt_intensity(
        abs_net, rec.tolerate_band_btc, rec.soft_band_btc, rec.hard_band_btc
    )
    flat = should_flatten(abs_net, rec.hard_band_btc, enabled=True)
    if flat:
        reason = "hard_fuse"
    elif zone == "soft":
        reason = "soft_pt"
    elif zone == "tolerate":
        reason = "tolerate_residual"
    else:
        reason = "ok"
    return DiscreteHedgeDecision(
        enabled=True,
        net_delta_btc=net,
        abs_net_btc=abs_net,
        equity_btc=eq,
        n_star=rec.n_star,
        alpha_s=rec.alpha_s,
        soft_band_btc=rec.soft_band_btc,
        hard_band_btc=rec.hard_band_btc,
        tolerate_band_btc=rec.tolerate_band_btc,
        zone=zone,
        soft_pt_intensity=float(intensity),
        hedge_urgency=float(intensity),
        should_flatten=flat,
        sharpe_at_n_star=rec.sharpe_at_n_star,
        reason=reason,
    )


__all__ = [
    "BP",
    "BandRecommendation",
    "BandZone",
    "DiscreteHedgeConfig",
    "DiscreteHedgeDecision",
    "SharpeProxyCoeffs",
    "alpha_s",
    "band_zone",
    "discrete_hedge_enabled",
    "evaluate_discrete_hedge",
    "futures_sharpe_proxy_coeffs",
    "hedge_urgency",
    "optimal_n_star",
    "recommend_bands",
    "sharpe_ratio",
    "should_flatten",
    "soft_pt_intensity",
]
