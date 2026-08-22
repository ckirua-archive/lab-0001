"""Rolling Bollinger features without pandas.

Replaces the archival ``pd.stats.moments.rolling_*`` path in ``example.py``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

import numpy as np

DEFAULT_BB_WINDOW = 20
DEFAULT_BB_NUM_STD = 2.0


@dataclass(frozen=True)
class BollingerSnapshot:
    """Latest Bollinger band state for one series."""

    mean: float
    std: float
    upper: float
    lower: float
    # (upper / lower - 1) * 100 — same metric as example.py ``divided``
    width_pct: float
    n: int


class BollingerTracker:
    """Deque + numpy rolling mean/std Bollinger tracker.

    Width metric matches archival example.py::

        divided = (Upper Band / Lower Band - 1) * 100
    """

    def __init__(
        self,
        window: int = DEFAULT_BB_WINDOW,
        num_std: float = DEFAULT_BB_NUM_STD,
    ) -> None:
        if window < 2:
            raise ValueError("window must be >= 2")
        self.window = int(window)
        self.num_std = float(num_std)
        self._prices: Deque[float] = deque(maxlen=self.window)

    def __len__(self) -> int:
        return len(self._prices)

    def clear(self) -> None:
        self._prices.clear()

    def update(self, price: float) -> Optional[BollingerSnapshot]:
        """Append ``price`` and return snapshot once the window is full."""
        if price is None or not np.isfinite(price):
            return self.snapshot()
        self._prices.append(float(price))
        return self.snapshot()

    def snapshot(self) -> Optional[BollingerSnapshot]:
        if len(self._prices) < self.window:
            return None
        arr = np.fromiter(self._prices, dtype=np.float64, count=len(self._prices))
        mean = float(np.mean(arr))
        # population std over the full window (ddof=0), matching pandas rolling default
        # for rolling_std in very old pandas; use sample std (ddof=1) which pandas uses
        std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        upper = mean + self.num_std * std
        lower = mean - self.num_std * std
        if lower <= 0 or not np.isfinite(lower) or not np.isfinite(upper):
            return None
        width_pct = (upper / lower - 1.0) * 100.0
        return BollingerSnapshot(
            mean=mean,
            std=std,
            upper=upper,
            lower=lower,
            width_pct=float(width_pct),
            n=len(arr),
        )


def rolling_mean_std(
    values: np.ndarray,
    window: int,
    ddof: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized trailing rolling mean/std (NaN until window is full)."""
    n = len(values)
    means = np.full(n, np.nan, dtype=np.float64)
    stds = np.full(n, np.nan, dtype=np.float64)
    if window < 1 or n == 0:
        return means, stds
    for i in range(window - 1, n):
        sl = values[i - window + 1 : i + 1]
        means[i] = float(np.mean(sl))
        stds[i] = float(np.std(sl, ddof=ddof)) if window > 1 else 0.0
    return means, stds


def bollinger_width_pct(
    prices: np.ndarray,
    window: int = DEFAULT_BB_WINDOW,
    num_std: float = DEFAULT_BB_NUM_STD,
) -> np.ndarray:
    """Series of BB width %; NaN until enough samples."""
    means, stds = rolling_mean_std(np.asarray(prices, dtype=np.float64), window)
    upper = means + num_std * stds
    lower = means - num_std * stds
    with np.errstate(divide="ignore", invalid="ignore"):
        width = (upper / lower - 1.0) * 100.0
    width[~np.isfinite(width)] = np.nan
    width[lower <= 0] = np.nan
    return width
