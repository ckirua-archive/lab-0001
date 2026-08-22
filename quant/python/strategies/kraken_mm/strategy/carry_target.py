"""Causal two-leg carry targets and inventory bands.

The tracker is venue-agnostic and inert unless explicitly called by a runner.
It deliberately consumes only observations available at ``ts_ms`` and computes
the signal from state ending at the prior observation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CarryTargetConfig:
    enabled: bool = False
    fast_halflife_s: float = 300.0
    slow_halflife_s: float = 3600.0
    persistence_halflife_s: float = 120.0
    entry_z: float = 0.75
    max_gross_coin: float = 0.016
    max_net_coin: float = 0.004
    leg_band_coin: float = 0.004
    min_persistence: float = 0.35


@dataclass(frozen=True)
class CarryTarget:
    ts_ms: int
    basis_bps: float
    lagged_mean_bps: float
    lagged_sigma_bps: float
    z: float
    persistence: float
    pf_target_coin: float
    ff_target_coin: float
    active: bool

    @property
    def net_target_coin(self) -> float:
        return self.pf_target_coin + self.ff_target_coin

    @property
    def gross_target_coin(self) -> float:
        return abs(self.pf_target_coin) + abs(self.ff_target_coin)


def _decay(dt_s: float, halflife_s: float) -> float:
    if halflife_s <= 0:
        return 0.0
    return math.exp(-math.log(2.0) * max(0.0, dt_s) / halflife_s)


class CausalCarryTarget:
    """Lagged EWMA z-score mapped to delta-neutral PF/FF targets."""

    def __init__(self, config: CarryTargetConfig | None = None) -> None:
        self.config = config or CarryTargetConfig()
        self._ts_ms: int | None = None
        self._mean: float | None = None
        self._var = 0.0
        self._fast: float | None = None
        self._persist = 0.0

    def update(self, ts_ms: int, pf_mid: float, ff_mid: float) -> CarryTarget:
        ts = int(ts_ms)
        if pf_mid <= 0 or ff_mid <= 0:
            raise ValueError("PF and FF mids must be positive")
        basis = (float(ff_mid) / float(pf_mid) - 1.0) * 1e4
        dt = 0.0 if self._ts_ms is None else max(0.0, (ts - self._ts_ms) / 1000.0)

        # Signal is formed from state available before this observation.
        lag_mean = basis if self._mean is None else self._mean
        lag_sigma = max(0.25, math.sqrt(max(0.0, self._var)))
        lag_fast = basis if self._fast is None else self._fast
        z = (lag_fast - lag_mean) / lag_sigma
        persistence = self._persist

        cfg = self.config
        active = (
            cfg.enabled
            and abs(z) >= max(0.0, cfg.entry_z)
            and abs(persistence) >= max(0.0, cfg.min_persistence)
            and z * persistence > 0.0
        )
        strength = 0.0
        if active:
            strength = math.tanh(math.copysign(max(0.0, abs(z) - cfg.entry_z), z))
        # Positive rich FF basis => long PF / short FF. Gross is exactly 2|q|.
        q = 0.5 * max(0.0, cfg.max_gross_coin) * strength
        pf_target = q
        ff_target = -q
        # Keep a generic net clamp even if later overlays introduce non-zero net.
        net = pf_target + ff_target
        if abs(net) > cfg.max_net_coin >= 0.0:
            correction = math.copysign(abs(net) - cfg.max_net_coin, net) / 2.0
            pf_target -= correction
            ff_target -= correction

        out = CarryTarget(
            ts_ms=ts,
            basis_bps=basis,
            lagged_mean_bps=lag_mean,
            lagged_sigma_bps=lag_sigma,
            z=z,
            persistence=persistence,
            pf_target_coin=pf_target,
            ff_target_coin=ff_target,
            active=active,
        )

        a_slow = _decay(dt, cfg.slow_halflife_s)
        a_fast = _decay(dt, cfg.fast_halflife_s)
        a_persist = _decay(dt, cfg.persistence_halflife_s)
        if self._mean is None:
            self._mean = basis
            self._fast = basis
            self._var = 0.0
        else:
            prior_mean = self._mean
            self._mean = a_slow * self._mean + (1.0 - a_slow) * basis
            self._var = a_slow * self._var + (1.0 - a_slow) * (basis - prior_mean) ** 2
            self._fast = a_fast * float(self._fast) + (1.0 - a_fast) * basis
        innovation = basis - lag_mean
        sign = 0.0 if abs(innovation) < 1e-12 else math.copysign(1.0, innovation)
        self._persist = a_persist * self._persist + (1.0 - a_persist) * sign
        self._ts_ms = ts
        return out


def leg_action(position: float, target: float, band: float) -> str:
    """Return add/withdraw direction relative to a target-centered band."""
    lo, hi = float(target) - abs(float(band)), float(target) + abs(float(band))
    if position < lo:
        return "buy"
    if position > hi:
        return "sell"
    return "hold"
