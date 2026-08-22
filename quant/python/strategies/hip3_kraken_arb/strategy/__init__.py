"""Pure HIP-3 × Kraken TradFi arb math (no network I/O)."""

from hip3_kraken_arb.strategy.carry import (
    CarryConfig,
    CarrySignal,
    PairTarget,
    arb_score,
    basis_bps,
    build_carry_signal_series,
    dislocation_bps,
    evaluate_pair_target,
    lagged_median,
    persistence,
    target_pair_qty,
    zscore,
)
from hip3_kraken_arb.strategy.engine import (
    ArbDecision,
    ArbEngine,
    EngineConfig,
    QuoteIntent,
    evaluate_arb,
)
from hip3_kraken_arb.strategy.fees import FeeSchedule, round_trip_cost_bps
from hip3_kraken_arb.strategy.instruments import (
    DEFAULT_STATIC_PAIRS,
    InstrumentPair,
    hip3_symbol,
    kraken_symbol,
    pair_from_underlying,
    parse_kraken_underlying,
)

__all__ = [
    "ArbDecision",
    "ArbEngine",
    "CarryConfig",
    "CarrySignal",
    "DEFAULT_STATIC_PAIRS",
    "EngineConfig",
    "FeeSchedule",
    "InstrumentPair",
    "PairTarget",
    "QuoteIntent",
    "arb_score",
    "basis_bps",
    "build_carry_signal_series",
    "dislocation_bps",
    "evaluate_arb",
    "evaluate_pair_target",
    "hip3_symbol",
    "kraken_symbol",
    "lagged_median",
    "pair_from_underlying",
    "parse_kraken_underlying",
    "persistence",
    "round_trip_cost_bps",
    "target_pair_qty",
    "zscore",
]
