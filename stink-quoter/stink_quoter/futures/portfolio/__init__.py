"""Shared flex portfolio risk and order routing for stink + inventory MM."""

from .config import portfolio_router_enabled, stink_state_from_file
from .risk import PortfolioRiskConfig, PortfolioRiskEngine, PortfolioSnapshot, StrategySlot
from .router import OrderIntent, PairLock, SmartOrderRouter

__all__ = [
    "OrderIntent",
    "PairLock",
    "PortfolioRiskConfig",
    "PortfolioRiskEngine",
    "PortfolioSnapshot",
    "SmartOrderRouter",
    "StrategySlot",
    "portfolio_router_enabled",
    "stink_state_from_file",
]
