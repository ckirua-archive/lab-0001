"""Realistic BTC–ETH pair-trading research (PF tape + join_as + markout fills)."""

from kraken_mm.research.pair_realistic.coverage import run_coverage_gate
from kraken_mm.research.pair_realistic.fill_model import FillCalibration, load_calibration
from kraken_mm.research.pair_realistic.quote_model import PairQuoteConfig, compute_pair_quotes

__all__ = [
    "FillCalibration",
    "PairQuoteConfig",
    "compute_pair_quotes",
    "load_calibration",
    "run_coverage_gate",
]
