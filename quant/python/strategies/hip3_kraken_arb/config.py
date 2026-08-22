"""Runtime knobs — paper / research only (LIVE default off)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from hip3_kraken_arb.strategy.carry import CarryConfig
from hip3_kraken_arb.strategy.engine import EngineConfig
from hip3_kraken_arb.strategy.fees import FeeSchedule
from hip3_kraken_arb.strategy.instruments import (
    DEFAULT_STATIC_UNDERLYINGS,
    InstrumentPair,
    catalog_from_underlyings,
)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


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


def live_orders_enabled() -> bool:
    return _env_bool("HIP3_KRAKEN_ARB_LIVE_ORDERS", False)


@dataclass(frozen=True)
class ArbConfig:
    mode: str = "sim"
    underlyings: tuple[str, ...] = DEFAULT_STATIC_UNDERLYINGS
    equity_usd: float = 10_000.0
    clip: float = 1.0
    seed: int = 42
    sim_steps: int = 2_000
    max_quote_age_ms: int = 250
    allow_taker_taker: bool = True
    carry: CarryConfig = field(default_factory=CarryConfig)
    fees: FeeSchedule = field(default_factory=FeeSchedule)
    engine: EngineConfig = field(default_factory=EngineConfig)

    @classmethod
    def from_env(cls) -> ArbConfig:
        raw = os.environ.get("HIP3_KRAKEN_ARB_UNDERLYINGS", "").strip()
        und = (
            tuple(x.strip().upper() for x in raw.split(",") if x.strip())
            if raw
            else DEFAULT_STATIC_UNDERLYINGS
        )
        carry = CarryConfig.from_env()
        fees = FeeSchedule.from_env()
        clip = max(0.0, _env_float("HIP3_KRAKEN_ARB_CLIP", 1.0))
        engine = EngineConfig(
            clip=clip,
            hard_residual=_env_float("HIP3_KRAKEN_ARB_HARD_RESIDUAL", 2.0),
            hard_err=_env_float("HIP3_KRAKEN_ARB_HARD_ERR", 4.0),
            max_quote_age_ms=_env_int("HIP3_KRAKEN_ARB_MAX_AGE_MS", 250),
            allow_taker_taker=_env_bool("HIP3_KRAKEN_ARB_TAKER_TAKER", True),
        )
        return cls(
            underlyings=und,
            equity_usd=_env_float("HIP3_KRAKEN_ARB_EQUITY_USD", 10_000.0),
            clip=clip,
            seed=_env_int("HIP3_KRAKEN_ARB_SEED", 42),
            sim_steps=_env_int("HIP3_KRAKEN_ARB_SIM_STEPS", 2_000),
            max_quote_age_ms=engine.max_quote_age_ms,
            allow_taker_taker=engine.allow_taker_taker,
            carry=carry,
            fees=fees,
            engine=engine,
        )

    def pairs(self) -> list[InstrumentPair]:
        return catalog_from_underlyings(self.underlyings)


def assert_paper_only(cfg: ArbConfig) -> None:
    del cfg
    if live_orders_enabled():
        raise RuntimeError(
            "Refusing start: HIP3_KRAKEN_ARB_LIVE_ORDERS=1. "
            "This package is research/sim only — unset the flag."
        )
