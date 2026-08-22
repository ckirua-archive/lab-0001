"""Carry / vol-premium → target portfolio + variance bands (Deribit futures MM).

Architecture (research → paper; LIVE default OFF):
  1. Carry score from DVOL−RV (z-score + persistence) sets a **target net Δ**
  2. Market making (join_as + Cartea + XS/RO) **executes** toward that target
  3. Soft/hard bands apply to **|net − target|**, not flat zero

Futures-only mapping (no options OE):
  - Positive premium z (IV rich vs RV) → mild **long** futures tilt
    (crypto vol-crush / risk-on hypothesis; kill if risk↑ without edge)
  - Negative z → mild **short** tilt
  - Execution leg preference: accumulate tilt on **perp**; dated names help
    XS close the error via RO / soft hedge

Env (all default off / safe):
  DERIBIT_MM_CARRY_TARGET=0
  DERIBIT_MM_CARRY_TILT_FRAC=0.15   # |target| ≤ frac * equity
  DERIBIT_MM_CARRY_KAPPA=0.75      # tanh gain on score
  DERIBIT_MM_CARRY_Z_CAP=2.5
  DERIBIT_MM_CARRY_SIGN=+1         # flip to −1 to fade premium
  DERIBIT_MM_CARRY_HORIZON=rv24    # rv24 | rv30d (score); gate always RV24
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

from deribit_mm.strategy.inventory_withdraw import (
    InventoryWithdrawConfig,
    InventoryWithdrawDecision,
    evaluate_inventory_withdraw,
)
from deribit_mm.strategy.portfolio import (
    BandMode,
    HedgeSide,
    band_mode,
    hedge_side,
    soft_band_btc,
)
from deribit_mm.strategy.xs_delta_hedge import (
    InstrumentHedgePlan,
    XsDeltaConfig,
    apply_plan_to_clips,
    plan_instrument,
)

DEFAULT_ENABLED = False
DEFAULT_TILT_FRAC = 0.15
DEFAULT_KAPPA = 0.75
DEFAULT_Z_CAP = 2.5
DEFAULT_SIGN = 1.0
DEFAULT_PERSIST_WEIGHT = 0.5
DEFAULT_GROSS_SHRINK = 0.25
# Fail-closed tilt suppression when premium is inverted / below floor (default off).
DEFAULT_REGIME_GATE = False
DEFAULT_MIN_PREMIUM_PP = 0.0
# Score tenor: rv24 (default) or rv30d (slow trailing). Regime gate always uses RV24.
DEFAULT_HORIZON = "rv24"
HORIZON_CHOICES = frozenset({"rv24", "rv30d"})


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


def carry_target_enabled() -> bool:
    """``DERIBIT_MM_CARRY_TARGET=1`` enables target+band overlay (default off)."""
    return _env_bool("DERIBIT_MM_CARRY_TARGET", DEFAULT_ENABLED)


def carry_regime_gate_enabled() -> bool:
    """``DERIBIT_MM_CARRY_REGIME_GATE=1`` fails closed on inverted premium (default off)."""
    return _env_bool("DERIBIT_MM_CARRY_REGIME_GATE", DEFAULT_REGIME_GATE)


def carry_min_premium_pp() -> float:
    """Calibration floor for regime gate (``DERIBIT_MM_CARRY_MIN_PREMIUM_PP``, default 0)."""
    return _env_float("DERIBIT_MM_CARRY_MIN_PREMIUM_PP", DEFAULT_MIN_PREMIUM_PP)


def carry_horizon() -> str:
    """Score tenor: ``DERIBIT_MM_CARRY_HORIZON`` ∈ {rv24, rv30d}; default rv24.

    Regime gate always keys off DVOL−RV24. When horizon=rv30d, tilt scoring
    uses DVOL−RV≈30d once the gate allows (same CARRY_SIGN convention).
    """
    raw = os.environ.get("DERIBIT_MM_CARRY_HORIZON", DEFAULT_HORIZON).strip().lower()
    if raw in HORIZON_CHOICES:
        return raw
    return DEFAULT_HORIZON


def regime_gate_blocks_tilt(
    premium_pp: float,
    *,
    enabled: bool | None = None,
    min_premium_pp: float | None = None,
) -> bool:
    """True when regime gate should force target Δ* = 0 (fail-closed).

    Blocks when ``premium_pp < 0`` or ``premium_pp`` is strictly below the
    calibration floor (env ``DERIBIT_MM_CARRY_MIN_PREMIUM_PP``, default 0).
    Gate itself defaults off globally.
    """
    if enabled is None:
        enabled = carry_regime_gate_enabled()
    if not enabled:
        return False
    floor = DEFAULT_MIN_PREMIUM_PP if min_premium_pp is None else float(min_premium_pp)
    p = float(premium_pp)
    if not math.isfinite(p):
        return True
    return p < 0.0 or p < floor


@dataclass(frozen=True)
class CarryTargetConfig:
    """Env knobs for carry → target mapping."""

    enabled: bool = DEFAULT_ENABLED
    tilt_frac: float = DEFAULT_TILT_FRAC
    kappa: float = DEFAULT_KAPPA
    z_cap: float = DEFAULT_Z_CAP
    sign: float = DEFAULT_SIGN
    persist_weight: float = DEFAULT_PERSIST_WEIGHT
    gross_shrink: float = DEFAULT_GROSS_SHRINK
    xs_execution: bool = True
    regime_gate: bool = DEFAULT_REGIME_GATE
    min_premium_pp: float = DEFAULT_MIN_PREMIUM_PP
    horizon: str = DEFAULT_HORIZON

    @classmethod
    def from_env(cls) -> CarryTargetConfig:
        sign = _env_float("DERIBIT_MM_CARRY_SIGN", DEFAULT_SIGN)
        sign = 1.0 if sign >= 0 else -1.0
        return cls(
            enabled=carry_target_enabled(),
            tilt_frac=max(
                0.0,
                min(1.0, _env_float("DERIBIT_MM_CARRY_TILT_FRAC", DEFAULT_TILT_FRAC)),
            ),
            kappa=max(0.0, _env_float("DERIBIT_MM_CARRY_KAPPA", DEFAULT_KAPPA)),
            z_cap=max(0.5, _env_float("DERIBIT_MM_CARRY_Z_CAP", DEFAULT_Z_CAP)),
            sign=sign,
            persist_weight=max(
                0.0,
                min(
                    1.0,
                    _env_float(
                        "DERIBIT_MM_CARRY_PERSIST_WEIGHT", DEFAULT_PERSIST_WEIGHT
                    ),
                ),
            ),
            gross_shrink=max(
                0.0,
                min(
                    1.0,
                    _env_float("DERIBIT_MM_CARRY_GROSS_SHRINK", DEFAULT_GROSS_SHRINK),
                ),
            ),
            xs_execution=_env_bool("DERIBIT_MM_CARRY_XS_EXEC", True),
            regime_gate=carry_regime_gate_enabled(),
            min_premium_pp=carry_min_premium_pp(),
            horizon=carry_horizon(),
        )


@dataclass(frozen=True)
class CarrySignal:
    """Point-in-time vol-premium / carry features."""

    ts_ms: int
    dvol_pct: float
    rv_pct: float
    premium_pp: float
    z: float
    persist: float
    score: float
    tenor: str = "rv24"


def premium_pp(dvol_pct: float, rv_pct: float) -> float:
    """DVOL − RV in annualized vol percent points (carry, not arb)."""
    return float(dvol_pct) - float(rv_pct)


def zscore(x: float, mean: float, std: float, *, cap: float = DEFAULT_Z_CAP) -> float:
    """Clipped z-score; std≤0 → 0."""
    s = float(std)
    if not math.isfinite(s) or s <= 1e-12:
        return 0.0
    z = (float(x) - float(mean)) / s
    c = max(0.5, float(cap))
    return max(-c, min(c, z))


def persistence(signs: Sequence[float], *, lookback: int = 6) -> float:
    """Fraction of last ``lookback`` samples with positive sign (∈[0,1])."""
    if lookback <= 0 or not signs:
        return 0.5
    chunk = list(signs)[-lookback:]
    if not chunk:
        return 0.5
    pos = sum(1 for s in chunk if s > 0.0)
    return float(pos) / float(len(chunk))


def carry_score(
    z: float,
    persist: float,
    *,
    persist_weight: float = DEFAULT_PERSIST_WEIGHT,
    z_cap: float = DEFAULT_Z_CAP,
) -> float:
    """Combine clipped z with persistence amplifier.

    ``score = clip(z) * (w + (1-w) * persist)`` with persist∈[0,1].
    """
    zc = max(-float(z_cap), min(float(z_cap), float(z)))
    w = max(0.0, min(1.0, float(persist_weight)))
    p = max(0.0, min(1.0, float(persist)))
    return zc * (w + (1.0 - w) * p)


def target_net_delta(
    score: float,
    *,
    equity_btc: float,
    tilt_frac: float = DEFAULT_TILT_FRAC,
    kappa: float = DEFAULT_KAPPA,
    sign: float = DEFAULT_SIGN,
) -> float:
    """Map carry score → target portfolio net Δ (BTC).

    ``Δ* = sign * (tilt_frac * equity) * tanh(κ * score)``
    """
    eq = max(0.0, float(equity_btc))
    amp = max(0.0, float(tilt_frac)) * eq
    if amp <= 0.0 or not math.isfinite(float(score)):
        return 0.0
    s = 1.0 if float(sign) >= 0 else -1.0
    return s * amp * math.tanh(float(kappa) * float(score))


def gross_size_mult(
    score: float,
    *,
    shrink: float = DEFAULT_GROSS_SHRINK,
) -> float:
    """Optional clip size damp when |score| is extreme.

    ``mult = 1 - shrink * |tanh(score)|`` ∈ [1-shrink, 1].
    """
    sh = max(0.0, min(1.0, float(shrink)))
    return 1.0 - sh * abs(math.tanh(float(score)))


def target_error(net_delta: float, target: float) -> float:
    """Inventory error vs carry target (hedge this, not raw net)."""
    return float(net_delta) - float(target)


def bands_around_target(
    *,
    hard_dev_btc: float,
    soft_dev_btc: float | None = None,
) -> tuple[float, float]:
    """Soft/hard **deviation** bands around target (BTC)."""
    hard = max(0.0, float(hard_dev_btc))
    if soft_dev_btc is not None:
        soft = max(0.0, float(soft_dev_btc))
        if hard > 0 and soft > hard:
            soft = hard
        return soft, hard
    return soft_band_btc(hard), hard


def classify_error(
    error: float,
    soft_dev: float,
    hard_dev: float,
) -> tuple[BandMode, HedgeSide | None]:
    """Band + correcting side for ``error = net − target``."""
    band = band_mode(abs(float(error)), soft_dev, hard_dev)
    return band, hedge_side(float(error))


LegPref = Literal["perp", "proportional", "dated"]


def allocate_target_legs(
    target: float,
    instruments: Sequence[str],
    *,
    mode: LegPref = "perp",
) -> dict[str, float]:
    """Split portfolio target across legs (futures-only book).

    - ``perp``: full target on first ``*PERPETUAL*`` name (else equal-weight)
    - ``proportional``: equal split
    - ``dated``: equal split on non-perp only (perp flat target)
    """
    names = [str(n) for n in instruments]
    if not names:
        return {}
    t = float(target)
    perps = [n for n in names if "PERPETUAL" in n.upper()]
    dated = [n for n in names if n not in perps]
    out = {n: 0.0 for n in names}
    if abs(t) <= 1e-18:
        return out
    if mode == "perp":
        if perps:
            out[perps[0]] = t
        else:
            share = t / len(names)
            for n in names:
                out[n] = share
    elif mode == "dated":
        legs = dated or names
        share = t / len(legs)
        for n in legs:
            out[n] = share
    else:
        share = t / len(names)
        for n in names:
            out[n] = share
    return out


@dataclass(frozen=True)
class CarryTargetDecision:
    """Portfolio decision when hedging **error vs carry target**."""

    target: float
    error: float
    band: BandMode
    hedge: HedgeSide | None
    soft_dev: float
    hard_dev: float
    abs_net: float
    abs_fuse: bool
    score: float
    size_mult: float
    inv_withdraw: InventoryWithdrawDecision | None
    plans: dict[str, InstrumentHedgePlan]
    leg_targets: dict[str, float]

    @property
    def net_error(self) -> float:
        return float(self.error)


def evaluate_carry_target(
    sizes_btc: Mapping[str, float],
    *,
    target: float,
    equity_btc: float,
    hard_dev_btc: float,
    soft_dev_btc: float | None = None,
    abs_hard_btc: float | None = None,
    score: float = 0.0,
    config: CarryTargetConfig | None = None,
    xs_config: XsDeltaConfig | None = None,
    inv_config: InventoryWithdrawConfig | None = None,
    leg_mode: LegPref = "perp",
) -> CarryTargetDecision:
    """Soft/hard bands on |net−target|; XS/RO plans hedge the error."""
    cfg = config or CarryTargetConfig.from_env()
    xs_cfg = xs_config or XsDeltaConfig(
        enabled=True,
        prefer_close=True,
        reduce_only_on_close=True,
        reserve_hedge_clips=True,
        inventory_withdraw=True,
    )
    sizes = {str(k): float(v) for k, v in sizes_btc.items()}
    net = float(sum(sizes.values()))
    tgt = float(target)
    err = target_error(net, tgt)
    soft, hard = bands_around_target(
        hard_dev_btc=hard_dev_btc, soft_dev_btc=soft_dev_btc
    )
    band, hs = classify_error(err, soft, hard)

    abs_cap = (
        max(0.0, float(abs_hard_btc))
        if abs_hard_btc is not None
        else max(hard, abs(tgt) + hard)
    )
    abs_fuse = abs_cap > 0 and abs(net) >= abs_cap - 1e-15
    if abs_fuse:
        band = "hard"

    inv_dec: InventoryWithdrawDecision | None = None
    if xs_cfg.inventory_withdraw and soft > 0.0:
        base = inv_config or InventoryWithdrawConfig.from_env()
        inv_cfg = InventoryWithdrawConfig(
            enabled=True,
            soft_frac=base.soft_frac,
            hard_frac=base.hard_frac,
        )
        inv_dec = evaluate_inventory_withdraw(err, soft, config=inv_cfg)

    plans: dict[str, InstrumentHedgePlan] = {}
    for name, loc in sizes.items():
        plans[name] = plan_instrument(
            instrument=name,
            local_btc=loc,
            net_delta=err,
            band=band,
            hedge=hs,
            soft_band=soft,
            hard_band=hard,
            config=xs_cfg,
            inv_withdraw=inv_dec,
        )

    sm = gross_size_mult(score, shrink=cfg.gross_shrink) if cfg.enabled else 1.0
    legs = allocate_target_legs(tgt, list(sizes.keys()), mode=leg_mode)
    _ = equity_btc  # reserved for future gross/capacity mapping

    return CarryTargetDecision(
        target=tgt,
        error=err,
        band=band,
        hedge=hs,
        soft_dev=soft,
        hard_dev=hard,
        abs_net=net,
        abs_fuse=abs_fuse,
        score=float(score),
        size_mult=float(sm),
        inv_withdraw=inv_dec,
        plans=plans,
        leg_targets=legs,
    )


def build_carry_signal_series(
    *,
    ts_ms: Sequence[int],
    dvol_pct: Sequence[float],
    rv_pct: Sequence[float],
    z_lookback: int = 48 * 60,
    persist_lookback: int = 6 * 60,
    z_cap: float = DEFAULT_Z_CAP,
    persist_weight: float = DEFAULT_PERSIST_WEIGHT,
    tenor: str = "rv24",
) -> list[CarrySignal]:
    """Build aligned carry signals from parallel DVOL / RV series (1m typical)."""
    n = min(len(ts_ms), len(dvol_pct), len(rv_pct))
    prem = [premium_pp(dvol_pct[i], rv_pct[i]) for i in range(n)]
    out: list[CarrySignal] = []
    signs: list[float] = []
    for i in range(n):
        lo = max(0, i - max(2, int(z_lookback)) + 1)
        window = prem[lo : i + 1]
        mu = sum(window) / len(window)
        var = sum((x - mu) ** 2 for x in window) / max(1, len(window))
        sd = math.sqrt(var)
        z = zscore(prem[i], mu, sd, cap=z_cap)
        signs.append(1.0 if z > 0 else (-1.0 if z < 0 else 0.0))
        pers = persistence(signs, lookback=persist_lookback)
        sc = carry_score(z, pers, persist_weight=persist_weight, z_cap=z_cap)
        out.append(
            CarrySignal(
                ts_ms=int(ts_ms[i]),
                dvol_pct=float(dvol_pct[i]),
                rv_pct=float(rv_pct[i]),
                premium_pp=float(prem[i]),
                z=float(z),
                persist=float(pers),
                score=float(sc),
                tenor=tenor,
            )
        )
    return out


def signal_at(signals: Sequence[CarrySignal], ts_ms: int) -> CarrySignal | None:
    """Last signal with ``signal.ts_ms <= ts_ms`` (asof join)."""
    if not signals:
        return None
    lo, hi = 0, len(signals) - 1
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if signals[mid].ts_ms <= ts_ms:
            best = signals[mid]
            lo = mid + 1
        else:
            hi = mid - 1
    return best


__all__ = [
    "CarrySignal",
    "CarryTargetConfig",
    "CarryTargetDecision",
    "allocate_target_legs",
    "apply_plan_to_clips",
    "bands_around_target",
    "build_carry_signal_series",
    "carry_horizon",
    "carry_min_premium_pp",
    "carry_regime_gate_enabled",
    "carry_score",
    "carry_target_enabled",
    "classify_error",
    "evaluate_carry_target",
    "gross_size_mult",
    "persistence",
    "premium_pp",
    "regime_gate_blocks_tilt",
    "signal_at",
    "target_error",
    "target_net_delta",
    "zscore",
]
