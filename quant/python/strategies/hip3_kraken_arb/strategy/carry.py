"""Cross-venue basis / carry to pair target (HIP-3 vs Kraken TradFi).

Analogous to Deribit carry_target.py (z times persist to Delta*) and Kraken
perp/dated basis participation (lagged rolling median as fair).

Here carry is HIP-3 mid vs Kraken mid dislocation, optionally plus a
funding-rate spread. It is not DVOL-RV vol premium and not a proven arb
until contract identity, funding, and corporate actions match.

Convention:
  basis_bps > 0  -> HIP-3 rich vs Kraken (short HIP-3 / long Kraken)
  score > 0      -> same direction: fade HIP-3 richness
  target_hip3 < 0 when score > 0
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Sequence

DEFAULT_LOOKBACK = 240
DEFAULT_PERSIST_LOOKBACK = 60
DEFAULT_Z_CAP = 2.5
DEFAULT_PERSIST_WEIGHT = 0.5
DEFAULT_TILT_FRAC = 0.15
DEFAULT_KAPPA = 0.75
DEFAULT_FUNDING_WEIGHT = 0.25
DEFAULT_SOFT_FRAC = 0.6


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


@dataclass(frozen=True)
class CarryConfig:
    """Env knobs for basis to pair-target mapping."""

    lookback: int = DEFAULT_LOOKBACK
    persist_lookback: int = DEFAULT_PERSIST_LOOKBACK
    z_cap: float = DEFAULT_Z_CAP
    persist_weight: float = DEFAULT_PERSIST_WEIGHT
    tilt_frac: float = DEFAULT_TILT_FRAC
    kappa: float = DEFAULT_KAPPA
    funding_weight: float = DEFAULT_FUNDING_WEIGHT
    soft_frac: float = DEFAULT_SOFT_FRAC

    @classmethod
    def from_env(cls) -> CarryConfig:
        return cls(
            lookback=max(8, _env_int("HIP3_KRAKEN_ARB_LOOKBACK", DEFAULT_LOOKBACK)),
            persist_lookback=max(
                4, _env_int("HIP3_KRAKEN_ARB_PERSIST", DEFAULT_PERSIST_LOOKBACK)
            ),
            z_cap=max(0.5, _env_float("HIP3_KRAKEN_ARB_Z_CAP", DEFAULT_Z_CAP)),
            persist_weight=min(
                1.0,
                max(
                    0.0,
                    _env_float(
                        "HIP3_KRAKEN_ARB_PERSIST_WEIGHT", DEFAULT_PERSIST_WEIGHT
                    ),
                ),
            ),
            tilt_frac=min(
                1.0,
                max(0.0, _env_float("HIP3_KRAKEN_ARB_TILT_FRAC", DEFAULT_TILT_FRAC)),
            ),
            kappa=max(0.0, _env_float("HIP3_KRAKEN_ARB_KAPPA", DEFAULT_KAPPA)),
            funding_weight=max(
                0.0,
                _env_float("HIP3_KRAKEN_ARB_FUNDING_WEIGHT", DEFAULT_FUNDING_WEIGHT),
            ),
            soft_frac=min(
                1.0,
                max(0.0, _env_float("HIP3_KRAKEN_ARB_SOFT_FRAC", DEFAULT_SOFT_FRAC)),
            ),
        )


@dataclass(frozen=True)
class CarrySignal:
    """Point-in-time cross-venue carry features."""

    ts_us: int
    hip3_mid: float
    kraken_mid: float
    basis_bps: float
    fair_bps: float
    dislocation_bps: float
    z: float
    persist: float
    funding_spread_bps: float | None
    score: float
    note: str = "basis"


@dataclass(frozen=True)
class PairTarget:
    """Market-neutral pair inventory target (shares / contracts)."""

    score: float
    qty: float
    target_hip3: float
    target_kraken: float
    equity_usd: float
    mid: float


def basis_bps(hip3_mid: float, kraken_mid: float, *, log: bool = False) -> float | None:
    """HIP-3 vs Kraken mid in bps. None if either mid invalid."""
    h = float(hip3_mid)
    k = float(kraken_mid)
    if not (h > 0.0 and k > 0.0) or not (math.isfinite(h) and math.isfinite(k)):
        return None
    if log:
        return 10_000.0 * math.log(h / k)
    return 10_000.0 * (h / k - 1.0)


def lagged_median(xs: Sequence[float], *, lookback: int) -> float | None:
    """Median of the last lookback observations excluding the current last."""
    if lookback <= 0 or len(xs) < 2:
        return None
    hist = [float(x) for x in xs[:-1] if math.isfinite(float(x))]
    window = hist[-lookback:]
    if len(window) < max(8, lookback // 4):
        return None
    s = sorted(window)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def dislocation_bps(basis: float, fair: float) -> float:
    return float(basis) - float(fair)


def zscore(x: float, mean: float, std: float, *, cap: float = DEFAULT_Z_CAP) -> float:
    """Clipped z-score; 0 if std is degenerate."""
    s = float(std)
    if not math.isfinite(s) or s < 1e-12:
        return 0.0
    z = (float(x) - float(mean)) / s
    c = max(0.5, float(cap))
    return max(-c, min(c, z))


def persistence(signs: Sequence[float], *, lookback: int = 4) -> float:
    """Fraction of the last lookback samples with positive sign in [0, 1]."""
    if lookback <= 0 or not signs:
        return 0.5
    chunk = list(signs)[-lookback:]
    if not chunk:
        return 0.5
    pos = sum(1 for s in chunk if s > 0.0)
    return float(pos) / float(len(chunk))


def window_mean_std(xs: Sequence[float]) -> tuple[float, float]:
    vals = [float(x) for x in xs if math.isfinite(float(x))]
    n = len(vals)
    if n <= 0:
        return 0.0, 0.0
    mu = sum(vals) / n
    if n < 2:
        return mu, 0.0
    var = sum((x - mu) ** 2 for x in vals) / n
    return mu, math.sqrt(max(0.0, var))


def arb_score(
    z: float,
    persist: float,
    *,
    persist_weight: float = DEFAULT_PERSIST_WEIGHT,
    z_cap: float = DEFAULT_Z_CAP,
    funding_z: float | None = None,
    funding_weight: float = DEFAULT_FUNDING_WEIGHT,
) -> float:
    """Combine clipped z with persistence amplifier (Deribit carry shape).

    Optional funding_z is HIP-3 minus Kraken funding (positive means HIP-3
    more expensive to be long) and is added with funding_weight.
    """
    zc = max(-float(z_cap), min(float(z_cap), float(z)))
    w = max(0.0, min(1.0, float(persist_weight)))
    p = max(0.0, min(1.0, float(persist)))
    score = zc * (w + (1.0 - w) * p)
    if funding_z is not None and math.isfinite(float(funding_z)):
        fz = max(-float(z_cap), min(float(z_cap), float(funding_z)))
        score += max(0.0, float(funding_weight)) * fz
    return float(score)


def target_pair_qty(
    score: float,
    *,
    equity_usd: float,
    mid: float,
    tilt_frac: float = DEFAULT_TILT_FRAC,
    kappa: float = DEFAULT_KAPPA,
) -> float:
    """Map score to signed HIP-3 quantity (Kraken = -qty).

    qty = -tilt_frac * (equity/mid) * tanh(kappa * score)
    so a rich HIP-3 (score>0) produces a short HIP-3 / long Kraken book.
    """
    eq = max(0.0, float(equity_usd))
    px = float(mid)
    if eq <= 0.0 or not (px > 0.0) or not math.isfinite(float(score)):
        return 0.0
    amp = max(0.0, float(tilt_frac)) * eq / px
    return -amp * math.tanh(max(0.0, float(kappa)) * float(score))


def evaluate_pair_target(
    score: float,
    *,
    equity_usd: float,
    mid: float,
    cfg: CarryConfig | None = None,
) -> PairTarget:
    cfg = cfg or CarryConfig()
    qty = target_pair_qty(
        score,
        equity_usd=equity_usd,
        mid=mid,
        tilt_frac=cfg.tilt_frac,
        kappa=cfg.kappa,
    )
    return PairTarget(
        score=float(score),
        qty=float(qty),
        target_hip3=float(qty),
        target_kraken=-float(qty),
        equity_usd=float(equity_usd),
        mid=float(mid),
    )


def build_carry_signal_series(
    ts_us: Sequence[int],
    hip3_mid: Sequence[float],
    kraken_mid: Sequence[float],
    *,
    funding_spread_bps: Sequence[float | None] | None = None,
    cfg: CarryConfig | None = None,
    use_log: bool = False,
) -> list[CarrySignal]:
    """Aligned basis / fair / score series (no lookahead: fair uses t-1 window)."""
    cfg = cfg or CarryConfig()
    n = min(len(ts_us), len(hip3_mid), len(kraken_mid))
    out: list[CarrySignal] = []
    bases: list[float] = []
    signs: list[float] = []
    fund = list(funding_spread_bps) if funding_spread_bps is not None else [None] * n
    fund_hist: list[float] = []

    for i in range(n):
        b = basis_bps(hip3_mid[i], kraken_mid[i], log=use_log)
        if b is None:
            continue
        bases.append(b)
        fair = lagged_median(bases, lookback=cfg.lookback)
        if fair is None:
            signs.append(0.0)
            continue
        dis = dislocation_bps(b, fair)
        lo = max(0, len(bases) - 1 - cfg.lookback)
        window = bases[lo:-1] if len(bases) > 1 else []
        mu, sd = window_mean_std([dislocation_bps(x, fair) for x in window] or [dis])
        z = zscore(dis, mu, sd, cap=cfg.z_cap)
        signs.append(1.0 if z > 0.0 else (-1.0 if z < 0.0 else 0.0))
        pers = persistence(signs, lookback=cfg.persist_lookback)

        fz: float | None = None
        fval = fund[i] if i < len(fund) else None
        if fval is not None and math.isfinite(float(fval)):
            fund_hist.append(float(fval))
            fmu, fsd = window_mean_std(fund_hist[-cfg.lookback :])
            fz = zscore(float(fval), fmu, fsd, cap=cfg.z_cap)

        sc = arb_score(
            z,
            pers,
            persist_weight=cfg.persist_weight,
            z_cap=cfg.z_cap,
            funding_z=fz,
            funding_weight=cfg.funding_weight,
        )
        out.append(
            CarrySignal(
                ts_us=int(ts_us[i]),
                hip3_mid=float(hip3_mid[i]),
                kraken_mid=float(kraken_mid[i]),
                basis_bps=float(b),
                fair_bps=float(fair),
                dislocation_bps=float(dis),
                z=float(z),
                persist=float(pers),
                funding_spread_bps=None if fval is None else float(fval),
                score=float(sc),
                note="basis+funding" if fz is not None else "basis",
            )
        )
    return out


def signal_at(signals: Sequence[CarrySignal], ts_us: int) -> CarrySignal | None:
    """Last signal with signal.ts_us <= ts_us (safe join)."""
    if not signals:
        return None
    lo, hi = 0, len(signals) - 1
    best: CarrySignal | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if signals[mid].ts_us <= ts_us:
            best = signals[mid]
            lo = mid + 1
        else:
            hi = mid - 1
    return best
