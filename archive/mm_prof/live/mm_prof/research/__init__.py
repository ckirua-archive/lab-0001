"""Phase 2 research harness package.

Primary maker path: ``mm_prof.research.mm_sim`` (event-driven).
``sim.run_paper_sim`` remains available as a mid-grid ablation only.
"""

from mm_prof.research.harness import main, run_harness
from mm_prof.research.sim import SimParams, SimResult, run_paper_sim, sweep_params

# Lazy re-exports for mm_sim so ``python -m mm_prof.research.mm_sim`` does not
# warn about double-import via this package __init__.
def __getattr__(name: str):
    if name in {
        "MMSimParams",
        "MMSimResult",
        "run_mm_sim",
        "run_static_spread_sim",
        "run_strategy_sim",
    }:
        from mm_prof.research import mm_sim as _mm

        return getattr(_mm, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MMSimParams",
    "MMSimResult",
    "SimParams",
    "SimResult",
    "main",
    "run_harness",
    "run_mm_sim",
    "run_paper_sim",
    "run_static_spread_sim",
    "run_strategy_sim",
    "sweep_params",
]
