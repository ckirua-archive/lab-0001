"""Causal Initial Balance metrics for developing sessions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

US_MINUTE = 60_000_000
DEFAULT_IB_MINUTES: tuple[int, ...] = (30, 60)


@dataclass(frozen=True, slots=True)
class InitialBalance:
    duration_minutes: int
    ib_end_ts: int
    high: float
    low: float
    n_trades: int
    is_final: bool

    @property
    def price_range(self) -> float:
        return self.high - self.low


def initial_balance_at(
    *,
    trade_ts: np.ndarray,
    known_ts: np.ndarray,
    price: np.ndarray,
    session_start: int,
    snapshot_ts: int,
    duration_minutes: int,
) -> InitialBalance | None:
    """Return IB known at ``snapshot_ts`` without consuming later arrivals.

    Source trades belong to ``[session_start, ib_end_ts)``. A final IB is
    published only at or after ``ib_end_ts``.
    """

    if duration_minutes <= 0:
        raise ValueError("duration_minutes must be positive")
    ib_end_ts = session_start + duration_minutes * US_MINUTE
    source = np.asarray(trade_ts, dtype=np.int64)
    known = np.asarray(known_ts, dtype=np.int64)
    px = np.asarray(price, dtype=np.float64)
    if source.shape != known.shape or source.shape != px.shape:
        raise ValueError("trade_ts, known_ts, and price must have equal shapes")
    mask = (
        (source >= session_start)
        & (source < ib_end_ts)
        & (source <= snapshot_ts)
        & (known <= snapshot_ts)
    )
    if not np.any(mask):
        return None
    values = px[mask]
    return InitialBalance(
        duration_minutes=duration_minutes,
        ib_end_ts=ib_end_ts,
        high=float(np.max(values)),
        low=float(np.min(values)),
        n_trades=int(values.size),
        is_final=snapshot_ts >= ib_end_ts,
    )


__all__ = [
    "DEFAULT_IB_MINUTES",
    "InitialBalance",
    "initial_balance_at",
]
