"""Multi-sleeve delta-neutral carry book (venue-agnostic, research + paper).

Combines per-underlying PF↔FF basis sleeves with optional BTC–ETH pair
residual skew. No order-entry imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from kraken_mm.strategy.carry_target import (
    CarryTargetConfig,
    CausalCarryTarget,
    leg_action,
)
from kraken_mm.strategy.pair_residual import (
    DEFAULT_BR_USD,
    DEFAULT_SKEW_MAX_BPS,
    KalmanBeta,
    PairResidualEpoch,
    ResidualOU,
    compute_kalman_sleeve_ou_epoch,
    corr_delta_usd,
    residual_usd,
)

PF_XBT = "PF_XBTUSD"
FF_XBT_SEP = "FF_XBTUSD_260925"
FF_XBT_DEC = "FF_XBTUSD_261225"
PF_ETH = "PF_ETHUSD"
FF_ETH_SEP = "FF_ETHUSD_260925"

DEFAULT_SLEEVES: tuple[tuple[str, str, str], ...] = (
    ("xbt_sep", PF_XBT, FF_XBT_SEP),
    ("xbt_dec", PF_XBT, FF_XBT_DEC),
    ("eth_sep", PF_ETH, FF_ETH_SEP),
)


@dataclass(frozen=True)
class CarrySleeveConfig:
    sleeve_id: str
    pf_symbol: str
    ff_symbol: str
    carry: CarryTargetConfig = field(default_factory=CarryTargetConfig)
    exit_z: float = 0.25
    max_ff_spread_bps: float = 15.0


@dataclass(frozen=True)
class CarryBookConfig:
    sleeves: tuple[CarrySleeveConfig, ...] = field(
        default_factory=lambda: tuple(
            CarrySleeveConfig(
                sleeve_id=sid,
                pf_symbol=pf,
                ff_symbol=ff,
                carry=CarryTargetConfig(enabled=False),
            )
            for sid, pf, ff in DEFAULT_SLEEVES
        )
    )
    basis_enabled: bool = False
    pair_skew_enabled: bool = False
    convergence_hold: bool = False
    pair_br_usd: float = DEFAULT_BR_USD
    pair_skew_max_bps: float = DEFAULT_SKEW_MAX_BPS
    portfolio_soft_usd: float = 120.0
    portfolio_hard_usd: float = 200.0
    pf_spread_floor_bps: float = 1.0


@dataclass(frozen=True)
class CarryBookStep:
    ts_ms: int
    target_coin: dict[str, float]
    leg_action: dict[str, str]
    basis_z: dict[str, float]
    allow_flatten: dict[str, bool]
    residual_usd: float
    net_btc_usd: float
    net_eth_usd: float
    portfolio_delta_usd: float
    beta: float
    kappa_ou: float
    pair_epoch: PairResidualEpoch | None
    per_underlying_net_coin: dict[str, float]
    per_sleeve_net_coin: dict[str, float]


class CarryBook:
    """Aggregate basis sleeves + optional pair residual overlay."""

    def __init__(self, config: CarryBookConfig | None = None) -> None:
        self.config = config or CarryBookConfig()
        self._trackers: dict[str, CausalCarryTarget] = {
            s.sleeve_id: CausalCarryTarget(
                replace_carry_enabled(s.carry, self.config.basis_enabled)
            )
            for s in self.config.sleeves
        }
        self._kalman = KalmanBeta()
        self._ou = ResidualOU()
        self._beta = 1.0
        self._kappa = 0.5
        self._last_residual = 0.0

    def update(
        self,
        ts_ms: int,
        mids: Mapping[str, float],
        spreads_bps: Mapping[str, float] | None = None,
        positions_coin: Mapping[str, float] | None = None,
    ) -> CarryBookStep:
        spreads_bps = spreads_bps or {}
        positions_coin = positions_coin or {}
        cfg = self.config
        targets: dict[str, float] = {}
        actions: dict[str, str] = {}
        basis_z: dict[str, float] = {}
        allow_flatten: dict[str, bool] = {}
        per_sleeve_net: dict[str, float] = {}

        for sleeve in cfg.sleeves:
            pf_mid = float(mids.get(sleeve.pf_symbol) or 0.0)
            ff_mid = float(mids.get(sleeve.ff_symbol) or 0.0)
            if pf_mid <= 0 or ff_mid <= 0:
                continue
            tracker = self._trackers[sleeve.sleeve_id]
            out = tracker.update(ts_ms, pf_mid, ff_mid)
            basis_z[sleeve.sleeve_id] = out.z
            targets[sleeve.pf_symbol] = targets.get(sleeve.pf_symbol, 0.0) + out.pf_target_coin
            targets[sleeve.ff_symbol] = (
                targets.get(sleeve.ff_symbol, 0.0) + out.ff_target_coin
            )
            ff_spread = float(spreads_bps.get(sleeve.ff_symbol, 0.0))
            z_ok = abs(out.z) <= sleeve.exit_z
            spread_ok = ff_spread <= sleeve.max_ff_spread_bps
            gate = (not cfg.convergence_hold) or (z_ok and spread_ok)
            allow_flatten[sleeve.sleeve_id] = gate
            pf_pos = float(positions_coin.get(sleeve.pf_symbol, 0.0))
            ff_pos = float(positions_coin.get(sleeve.ff_symbol, 0.0))
            per_sleeve_net[sleeve.sleeve_id] = pf_pos + ff_pos
            band = sleeve.carry.leg_band_coin
            actions[sleeve.pf_symbol] = leg_action(pf_pos, targets[sleeve.pf_symbol], band)
            actions[sleeve.ff_symbol] = leg_action(ff_pos, targets[sleeve.ff_symbol], band)

        pf_btc = float(mids.get(PF_XBT) or 0.0)
        pf_eth = float(mids.get(PF_ETH) or 0.0)
        delta_btc = float(positions_coin.get(PF_XBT, 0.0)) * pf_btc
        for sym in (FF_XBT_SEP, FF_XBT_DEC):
            m = float(mids.get(sym) or pf_btc)
            delta_btc += float(positions_coin.get(sym, 0.0)) * m
        delta_eth = float(positions_coin.get(PF_ETH, 0.0)) * pf_eth
        delta_eth += float(positions_coin.get(FF_ETH_SEP, 0.0)) * float(
            mids.get(FF_ETH_SEP) or pf_eth
        )
        net_btc_usd = delta_btc
        net_eth_usd = delta_eth
        portfolio_delta = corr_delta_usd(delta_btc, delta_eth, self._beta)

        if pf_btc > 0 and pf_eth > 0:
            self._beta = self._kalman.update(pf_btc, pf_eth)
            self._last_residual = residual_usd(delta_btc, delta_eth, self._beta)
            self._kappa = self._ou.push(self._last_residual)
            portfolio_delta = corr_delta_usd(delta_btc, delta_eth, self._beta)

        pair_epoch: PairResidualEpoch | None = None
        if cfg.pair_skew_enabled:
            pair_epoch = compute_kalman_sleeve_ou_epoch(
                delta_btc_usd=net_btc_usd,
                delta_eth_usd=net_eth_usd,
                beta=self._beta,
                kappa_ou=self._kappa,
                Br_usd=cfg.pair_br_usd,
                skew_max_bps=cfg.pair_skew_max_bps,
                ts_unix=ts_ms / 1000.0,
            )

        per_ul: dict[str, float] = {
            "XBT": sum(float(positions_coin.get(s, 0.0)) for s in (PF_XBT, FF_XBT_SEP, FF_XBT_DEC)),
            "ETH": sum(float(positions_coin.get(s, 0.0)) for s in (PF_ETH, FF_ETH_SEP)),
        }

        return CarryBookStep(
            ts_ms=int(ts_ms),
            target_coin=targets,
            leg_action=actions,
            basis_z=basis_z,
            allow_flatten=allow_flatten,
            residual_usd=self._last_residual,
            net_btc_usd=net_btc_usd,
            net_eth_usd=net_eth_usd,
            portfolio_delta_usd=portfolio_delta,
            beta=self._beta,
            kappa_ou=self._kappa,
            pair_epoch=pair_epoch,
            per_underlying_net_coin=per_ul,
            per_sleeve_net_coin=per_sleeve_net,
        )

    def portfolio_flatten_allowed(
        self,
        step: CarryBookStep,
        *,
        emergency: bool = False,
    ) -> bool:
        if emergency:
            return True
        if not self.config.convergence_hold:
            return True
        return all(step.allow_flatten.values()) if step.allow_flatten else True

    def _per_underlying_risk_usd(self, step: CarryBookStep) -> float:
        return max(abs(step.net_btc_usd), abs(step.net_eth_usd))

    def delta_in_soft_band(self, step: CarryBookStep) -> bool:
        return self._per_underlying_risk_usd(step) <= self.config.portfolio_soft_usd

    def delta_in_hard_band(self, step: CarryBookStep) -> bool:
        return self._per_underlying_risk_usd(step) <= self.config.portfolio_hard_usd

    def per_underlying_hard_breach(self, step: CarryBookStep) -> bool:
        return self._per_underlying_risk_usd(step) >= self.config.portfolio_hard_usd - 1e-9


def replace_carry_enabled(carry: CarryTargetConfig, enabled: bool) -> CarryTargetConfig:
    return CarryTargetConfig(
        enabled=enabled,
        fast_halflife_s=carry.fast_halflife_s,
        slow_halflife_s=carry.slow_halflife_s,
        persistence_halflife_s=carry.persistence_halflife_s,
        entry_z=carry.entry_z,
        max_gross_coin=carry.max_gross_coin,
        max_net_coin=carry.max_net_coin,
        leg_band_coin=carry.leg_band_coin,
        min_persistence=carry.min_persistence,
    )


def compute_pair_skew_intents(
    *,
    delta_btc_usd: float,
    delta_eth_usd: float,
    beta: float,
    kappa_ou: float,
    Br_usd: float = DEFAULT_BR_USD,
    skew_max_bps: float = DEFAULT_SKEW_MAX_BPS,
    ts_unix: float | None = None,
) -> PairResidualEpoch:
    """Thin wrapper over pair_residual for PF mids only."""
    return compute_kalman_sleeve_ou_epoch(
        delta_btc_usd=delta_btc_usd,
        delta_eth_usd=delta_eth_usd,
        beta=beta,
        kappa_ou=kappa_ou,
        Br_usd=Br_usd,
        skew_max_bps=skew_max_bps,
        ts_unix=ts_unix,
    )


def ff_exit_slippage_bps(spread_bps: float, *, floor_bps: float = 1.0, cap_bps: float = 5.0) -> float:
    """Spread-aware FF taker exit cost from taker participation study."""
    return min(cap_bps, max(floor_bps, 0.05 * abs(spread_bps)))
