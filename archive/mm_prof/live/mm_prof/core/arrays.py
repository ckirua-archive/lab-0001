"""Shared NumPy array helpers (no pandas)."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

UTC = timezone.utc


def ensure_float64(values: np.ndarray | list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("expected 1-d float64 array")
    return arr


def ensure_int64(values: np.ndarray | list[int]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError("expected 1-d int64 array")
    return arr


def as_utc_us(values: np.ndarray | list) -> np.ndarray:
    """Convert datetime-like values to int64 UTC microseconds since epoch."""
    if isinstance(values, np.ndarray) and np.issubdtype(values.dtype, np.integer):
        return values.astype(np.int64, copy=False)

    out = np.empty(len(values), dtype=np.int64)
    for i, value in enumerate(values):
        if isinstance(value, (int, np.integer)):
            out[i] = int(value)
            continue
        if isinstance(value, np.datetime64):
            # ns → us
            out[i] = int(value.astype("datetime64[us]").astype(np.int64))
            continue
        if isinstance(value, datetime):
            if value.tzinfo is None:
                raise ValueError("timestamps must be timezone-aware UTC")
            aware = value.astimezone(UTC)
            out[i] = int(aware.timestamp() * 1_000_000)
            continue
        raise TypeError(f"unsupported timestamp type: {type(value)!r}")
    return out


def us_to_datetime(us: int) -> datetime:
    return datetime.fromtimestamp(us / 1_000_000, tz=UTC)
