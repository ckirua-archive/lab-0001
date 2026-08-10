"""Stink-quoting strategy simulation (Kraken spot research)."""

from .bars import InfoBars, build_info_bars, build_tick_bars, build_volume_bars
from .sim import (
    BacktestResult,
    DenseBars,
    build_dense_bars,
    metrics_table,
    run_backtest,
)
from .sizing import SizeDecision, compute_size, risk_budget_usd
from .stink import (
    DEFAULT_EQUITY_USD,
    StinkParams,
    default_params,
    equity_from_env,
    paper_params,
    risk_scaled_params,
    tuned_params,
)
from .tune import TuneResult, tune_params
from .online import OnlineState, run_online_backtest, walk_forward_online
from .multipair import (
    DEFAULT_PAIRS,
    MultipairResult,
    multipair_paper_params,
    prepare_pair,
    run_multipair_backtest,
)
from .profile import (
    VolumeProfile,
    build_volume_profile,
    compute_profile_limits,
    pick_stink_limit,
)

__all__ = [
    "BacktestResult",
    "DenseBars",
    "InfoBars",
    "OnlineState",
    "SizeDecision",
    "StinkParams",
    "TuneResult",
    "VolumeProfile",
    "build_dense_bars",
    "build_info_bars",
    "build_tick_bars",
    "build_volume_bars",
    "build_volume_profile",
    "compute_profile_limits",
    "compute_size",
    "DEFAULT_EQUITY_USD",
    "DEFAULT_PAIRS",
    "default_params",
    "equity_from_env",
    "metrics_table",
    "MultipairResult",
    "multipair_paper_params",
    "paper_params",
    "pick_stink_limit",
    "prepare_pair",
    "risk_budget_usd",
    "risk_scaled_params",
    "run_backtest",
    "run_multipair_backtest",
    "run_online_backtest",
    "tune_params",
    "tuned_params",
    "walk_forward_online",
]
