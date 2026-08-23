"""Volume profile POC / VAH / VAL (NumPy/Numba)."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from mm_prof.core.arrays import as_utc_us, us_to_datetime
from mm_prof.core.kernels import (
    histogram_from_trades,
    session_vwap_stats,
    signed_delta,
    value_area_expand,
)

UTC = timezone.utc


def value_area(
    prices: np.ndarray,
    volumes: np.ndarray,
    value_area_fraction: float = 0.70,
) -> tuple[float | None, float | None, float | None, float]:
    """Return ``(poc, vah, val, total_volume)`` via POC-anchored expansion."""
    if not 0.0 < value_area_fraction <= 1.0:
        raise ValueError("value_area_fraction must be in (0, 1]")
    prices = np.asarray(prices, dtype=np.float64)
    volumes = np.asarray(volumes, dtype=np.float64)
    if prices.shape[0] == 0:
        return None, None, None, 0.0
    order = np.argsort(prices)
    poc, vah, val, total = value_area_expand(
        prices[order], volumes[order], float(value_area_fraction)
    )
    if np.isnan(poc):
        return None, None, None, float(total)
    return float(poc), float(vah), float(val), float(total)


def profile_histogram_from_trades(
    classified: dict[str, np.ndarray],
    *,
    symbol: str,
    profile_id: str,
    profile_start: datetime | int,
    profile_end: datetime | int,
) -> dict[str, np.ndarray]:
    """Aggregate trades into a price-volume histogram over ``[start, end)``."""
    start = _to_us(profile_start)
    end = _to_us(profile_end)
    if start >= end:
        raise ValueError("profile start must be before end")

    ts = np.asarray(classified["ts"], dtype=np.int64)
    symbols = np.asarray(classified["symbol"])
    mask = (symbols == symbol) & (ts >= start) & (ts < end)
    prices = np.asarray(classified["price"], dtype=np.float64)[mask]
    volumes = np.asarray(classified["quantity"], dtype=np.float64)[mask]
    hp, hv = histogram_from_trades(prices, volumes)
    m = hp.shape[0]
    return {
        "symbol": np.full(m, symbol, dtype=object),
        "profile_id": np.full(m, profile_id, dtype=object),
        "window_type": np.full(m, "session", dtype=object),
        "window_name": np.full(m, "session", dtype=object),
        "profile_start": np.full(m, start, dtype=np.int64),
        "profile_end": np.full(m, end, dtype=np.int64),
        "price": hp,
        "volume": hv,
    }


def session_metrics_from_trades(
    classified: dict[str, np.ndarray],
    *,
    symbol: str,
    session_id: str,
    session_name: str,
    session_start: datetime | int,
    session_end: datetime | int,
    value_area_fraction: float = 0.70,
) -> dict[str, np.ndarray]:
    """Session POC/VAH/VAL, delta, and volume-weighted VWAP (+1σ bands)."""
    start = _to_us(session_start)
    end = _to_us(session_end)
    if start >= end:
        raise ValueError("session start must be before end")
    if not 0.0 < value_area_fraction <= 1.0:
        raise ValueError("value_area_fraction must be in (0, 1]")

    ts = np.asarray(classified["ts"], dtype=np.int64)
    symbols = np.asarray(classified["symbol"])
    mask = (symbols == symbol) & (ts >= start) & (ts < end)
    prices = np.asarray(classified["price"], dtype=np.float64)[mask]
    qty = np.asarray(classified["quantity"], dtype=np.float64)[mask]
    side = np.asarray(classified["aggressor_side"], dtype=np.int8)[mask]

    hp, hv = histogram_from_trades(prices, qty)
    poc, vah, val, total = value_area(hp, hv, value_area_fraction)
    delta = float(signed_delta(qty, side))
    vwap, std, upper, lower = session_vwap_stats(prices, qty)

    def _opt(x: float | None) -> float:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return np.nan
        return float(x)

    return {
        "symbol": np.array([symbol], dtype=object),
        "session_id": np.array([session_id], dtype=object),
        "session_name": np.array([session_name], dtype=object),
        "session_start": np.array([start], dtype=np.int64),
        "session_end": np.array([end], dtype=np.int64),
        "poc": np.array([_opt(poc)], dtype=np.float64),
        "vah": np.array([_opt(vah)], dtype=np.float64),
        "val": np.array([_opt(val)], dtype=np.float64),
        "value_area_fraction": np.array([value_area_fraction], dtype=np.float64),
        "total_volume": np.array([total], dtype=np.float64),
        "session_delta": np.array([delta], dtype=np.float64),
        "vwap": np.array([_opt(vwap)], dtype=np.float64),
        "vwap_std": np.array([_opt(std)], dtype=np.float64),
        "vwap_upper_1": np.array([_opt(upper)], dtype=np.float64),
        "vwap_lower_1": np.array([_opt(lower)], dtype=np.float64),
    }


def _to_us(value: datetime | int) -> int:
    if isinstance(value, (int, np.integer)):
        return int(value)
    return int(as_utc_us([value])[0])


__all__ = [
    "profile_histogram_from_trades",
    "session_metrics_from_trades",
    "value_area",
    "us_to_datetime",
]
