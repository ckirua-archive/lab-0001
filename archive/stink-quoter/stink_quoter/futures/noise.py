"""Futures-like path stress on PF_/spot-proxy bars.

We lack deep PF_ tick history, so research OHLC + spot-flow profiles stay the
signal source. These transforms make the *execution path* harsher / more
perp-like without inventing a fake edge:

- **range inflate**: widen high/low wicks around close (perp wicks)
- **basis AR(1)**: small floating premium/discount applied to OHLC (and limits)
- used with touch-miss + adverse-entry knobs in ``run_futures_backtest``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from stink_quoter.strategy.sim import DenseBars, _compute_features

from stink_quoter.strategy.stink import StinkParams

from .sim import FutPairState, _compute_short_features


@dataclass(frozen=True, slots=True)
class PathNoiseConfig:
    """Default stress: modest wick fattening + tiny basis + fill friction."""

    range_inflate: float = 1.35  # multiply (high-close) and (close-low)
    basis_bps_sigma: float = 2.5  # innovation stdev of AR(1) basis (bps)
    basis_rho: float = 0.97
    # Applied in the backtester (not on bars):
    touch_fill_prob: float = 0.85  # queue / non-fill when bar touches
    adverse_entry_bps: float = 1.5  # worse fill vs resting limit


def futures_like_bars(
    bars: DenseBars,
    rng: np.random.Generator,
    *,
    range_inflate: float = 1.35,
    basis_bps_sigma: float = 2.5,
    basis_rho: float = 0.97,
) -> tuple[DenseBars, np.ndarray]:
    """Return noisy bars + per-bar basis factor ``(1 + bps/1e4)`` for limit shift."""
    n = len(bars)
    if n == 0:
        return bars, np.empty(0, dtype=np.float64)

    close = bars.close.astype(np.float64, copy=True)
    open_ = bars.open.astype(np.float64, copy=True)
    high = bars.high.astype(np.float64, copy=True)
    low = bars.low.astype(np.float64, copy=True)

    # AR(1) basis in bps of price
    eps = rng.normal(0.0, float(basis_bps_sigma), size=n)
    basis_bps = np.empty(n, dtype=np.float64)
    b = 0.0
    rho = float(basis_rho)
    for i in range(n):
        b = rho * b + float(eps[i])
        basis_bps[i] = b
    factor = 1.0 + basis_bps / 1e4

    # Inflate wicks around close, then apply basis to the whole candle
    up = np.maximum(high - close, 0.0) * float(range_inflate)
    dn = np.maximum(close - low, 0.0) * float(range_inflate)
    # Extra random wick noise (0–40% of inflated wick)
    up *= 1.0 + 0.4 * rng.random(n)
    dn *= 1.0 + 0.4 * rng.random(n)

    close_n = close * factor
    open_n = open_ * factor
    high_n = (close + up) * factor
    low_n = (close - dn) * factor
    # Keep OHLC consistent
    high_n = np.maximum(high_n, np.maximum(open_n, close_n))
    low_n = np.minimum(low_n, np.minimum(open_n, close_n))

    out = DenseBars(
        pair=bars.pair,
        ts=bars.ts.copy(),
        open=open_n,
        high=high_n,
        low=low_n,
        close=close_n,
        volume=bars.volume.copy(),
        sell_vol=bars.sell_vol.copy(),
        buy_vol=bars.buy_vol.copy(),
        bar_minutes=bars.bar_minutes,
    )
    return out, factor


def noisy_pair_state(
    st: FutPairState,
    params: StinkParams,
    rng: np.random.Generator,
    cfg: PathNoiseConfig | None = None,
) -> FutPairState:
    """Clone a prepared state with futures-like OHLC path; shift profile limits."""
    cfg = cfg or PathNoiseConfig()
    bars, factor = futures_like_bars(
        st.bars,
        rng,
        range_inflate=cfg.range_inflate,
        basis_bps_sigma=cfg.basis_bps_sigma,
        basis_rho=cfg.basis_rho,
    )
    feat_long = _compute_features(bars, params)
    feat_short = _compute_short_features(bars, params)

    long_limits = short_limits = None
    if st.long_limits is not None:
        long_limits = np.asarray(st.long_limits, dtype=np.float64) * factor
    if st.short_limits is not None:
        short_limits = np.asarray(st.short_limits, dtype=np.float64) * factor

    return FutPairState(
        pair=st.pair,
        bars=bars,
        feat_long=feat_long,
        feat_short=feat_short,
        long_limits=long_limits,
        short_limits=short_limits,
        ts_index={int(t): i for i, t in enumerate(bars.ts.tolist())},
        funding=st.funding,
        ref_low=feat_short.ref_low,
    )


def noisy_book(
    states: Sequence[FutPairState],
    params: StinkParams,
    rng: np.random.Generator,
    cfg: PathNoiseConfig | None = None,
) -> list[FutPairState]:
    return [noisy_pair_state(st, params, rng, cfg) for st in states]


__all__ = [
    "PathNoiseConfig",
    "futures_like_bars",
    "noisy_pair_state",
    "noisy_book",
]
