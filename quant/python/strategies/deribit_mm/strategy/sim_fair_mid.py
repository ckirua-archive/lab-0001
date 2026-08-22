"""Sim-only fair / reference mid for AS reservation (research tape replay).

LIVE quoting still uses Deribit local mid via the engine. These helpers let a
sim quote around Binance USDM mid (or an α-blend) while fill matching stays on
the Deribit BBO / public tape.

Richer basis / microprice / EWMA features live in ``basis_features.py``; this
module keeps the thin blend + asof lookup used by ``run_layer_step_binance_mid``.
"""

from __future__ import annotations

from typing import Sequence

from deribit_mm.strategy.basis_features import (  # noqa: F401 — re-export for sims
    BasisEwma,
    BasisFeatureConfig,
    BasisSnapshot,
    compute_basis_snapshot,
    fair_mid_from_basis,
)


def blend_fair_mid(
    deribit_mid: float,
    binance_mid: float | None,
    *,
    alpha: float = 1.0,
) -> float:
    """Return ``α·binance + (1-α)·deribit``; fall back to Deribit if BN missing.

    ``alpha=0`` → pure Deribit mid; ``alpha=1`` → pure Binance mid when available.
    """
    d = float(deribit_mid)
    if not (d > 0.0):
        return d
    a = float(alpha)
    if a <= 0.0 or binance_mid is None:
        return d
    b = float(binance_mid)
    if not (b > 0.0):
        return d
    if a >= 1.0:
        return b
    return a * b + (1.0 - a) * d


def asof_mid(
    ts_ms: int,
    ref_ts_ms: Sequence[int],
    ref_mids: Sequence[float],
) -> float | None:
    """Last reference mid at or before ``ts_ms`` (arrays ascending by time)."""
    n = len(ref_ts_ms)
    if n == 0 or n != len(ref_mids):
        return None
    # Manual bisect to avoid importing numpy in the strategy package path.
    lo, hi = 0, n
    while lo < hi:
        mid_i = (lo + hi) // 2
        if int(ref_ts_ms[mid_i]) <= int(ts_ms):
            lo = mid_i + 1
        else:
            hi = mid_i
    idx = lo - 1
    if idx < 0:
        return None
    m = float(ref_mids[idx])
    return m if m > 0.0 else None
