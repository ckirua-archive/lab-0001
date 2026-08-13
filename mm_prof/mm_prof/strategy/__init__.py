"""Pure NumPy strategy functions matching STRATEGY_SPEC.md (no engine hooks)."""

from .decision import QuoteDecision, build_quote_decision
from .fair_value import FairValueResult, compute_fair_value
from .inventory import InventoryState, apply_kill_latch, inventory_zones
from .params import (
    DEAD_SIGNAL_IDS,
    DEFAULT_SIGNAL_IDS,
    SPEC_VERSION,
    StrategyParams,
)
from .skew import (
    SkewResult,
    compute_skew,
    signal_depth,
    signal_fade,
    signal_h4,
    signal_h5,
)
from .spread import (
    NODE_HVN,
    NODE_LVN,
    NODE_MID,
    SpreadResult,
    compute_spread,
    compute_spread_mult,
)

__all__ = [
    "DEAD_SIGNAL_IDS",
    "DEFAULT_SIGNAL_IDS",
    "NODE_HVN",
    "NODE_LVN",
    "NODE_MID",
    "SPEC_VERSION",
    "FairValueResult",
    "InventoryState",
    "QuoteDecision",
    "SkewResult",
    "SpreadResult",
    "StrategyParams",
    "apply_kill_latch",
    "build_quote_decision",
    "compute_fair_value",
    "compute_skew",
    "compute_spread",
    "compute_spread_mult",
    "inventory_zones",
    "signal_depth",
    "signal_fade",
    "signal_h4",
    "signal_h5",
]
