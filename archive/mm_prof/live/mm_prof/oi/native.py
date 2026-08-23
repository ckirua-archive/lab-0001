"""Open interest and funding at native Vision cadence (no tick resample)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mm_prof.vision.storage import read_raw_dataset

OI_COLUMNS = (
    "market",
    "symbol",
    "ts",
    "sum_open_interest",
    "sum_open_interest_value",
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
)

FUNDING_COLUMNS = (
    "market",
    "symbol",
    "ts",
    "funding_interval_hours",
    "funding_rate",
)


def load_open_interest(
    root: Path,
    *,
    symbol: str | None = None,
    market: str | None = None,
) -> dict[str, np.ndarray]:
    frame = read_raw_dataset(root, dataset="metrics", symbol=symbol, market=market)
    if not frame:
        return {c: np.empty(0) for c in OI_COLUMNS}
    return {c: frame[c] for c in OI_COLUMNS if c in frame}


def load_funding(
    root: Path,
    *,
    symbol: str | None = None,
    market: str | None = None,
) -> dict[str, np.ndarray]:
    frame = read_raw_dataset(root, dataset="fundingRate", symbol=symbol, market=market)
    if not frame:
        return {c: np.empty(0) for c in FUNDING_COLUMNS}
    return {c: frame[c] for c in FUNDING_COLUMNS if c in frame}


__all__ = ["FUNDING_COLUMNS", "OI_COLUMNS", "load_funding", "load_open_interest"]
