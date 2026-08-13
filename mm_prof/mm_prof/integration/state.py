"""Profile signal state, session snapshots, and hot-path accumulators.

Matches ``INTEGRATION.md``. Scaffold only — no live wiring.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

NEUTRAL_MULT: float = 1.0
SKEW_BID: np.int8 = np.int8(1)
SKEW_ASK: np.int8 = np.int8(-1)
SKEW_NEUTRAL: np.int8 = np.int8(0)


@dataclass(frozen=True, slots=True)
class ProfileSignalState:
    """Published multipliers for quote skew / spread / inventory pace.

    Multipliers are neutral at ``1.0``. ``skew_side`` carries lean direction
    so ``skew_mult`` stays non-negative and engine-agnostic.
    """

    symbol: str
    ts: int
    skew_mult: float = NEUTRAL_MULT
    skew_side: int = 0
    spread_mult: float = NEUTRAL_MULT
    inventory_pace_mult: float = NEUTRAL_MULT
    confidence: float = 0.0
    signal_ids: tuple[str, ...] = ()
    session_id: str | None = None
    ref_poc: float = field(default_factory=lambda: float("nan"))
    ref_vah: float = field(default_factory=lambda: float("nan"))
    ref_val: float = field(default_factory=lambda: float("nan"))
    ref_vwap: float = field(default_factory=lambda: float("nan"))
    mid: float = field(default_factory=lambda: float("nan"))

    def is_neutral(self) -> bool:
        return (
            self.skew_side == 0
            and self.skew_mult == NEUTRAL_MULT
            and self.spread_mult == NEUTRAL_MULT
            and self.inventory_pace_mult == NEUTRAL_MULT
        )


@dataclass(frozen=True, slots=True)
class SessionProfileSnapshot:
    """Precomputed session (or composite) profile blob pushed to the hot path.

    Field names align with ``session_metrics`` in PROFILE_DATA_SPEC.md.
    """

    symbol: str
    session_id: str
    session_name: str
    session_start: int
    session_end: int
    poc: float
    vah: float
    val: float
    value_area_fraction: float = 0.70
    total_volume: float = 0.0
    session_delta: float = 0.0
    vwap: float = field(default_factory=lambda: float("nan"))
    vwap_std: float = field(default_factory=lambda: float("nan"))
    vwap_upper_1: float = field(default_factory=lambda: float("nan"))
    vwap_lower_1: float = field(default_factory=lambda: float("nan"))
    untested_zone_ids: tuple[str, ...] = ()


@dataclass(slots=True)
class HotPathVWAPState:
    """Incremental session/rolling VWAP accumulator (NumPy/Numba hot path)."""

    sum_pq: float = 0.0
    sum_q: float = 0.0
    sum_q_price_sq: float = 0.0
    n: int = 0
    last_ts: int = 0

    @property
    def vwap(self) -> float:
        if self.sum_q <= 0.0:
            return float("nan")
        return self.sum_pq / self.sum_q

    @property
    def vwap_std(self) -> float:
        if self.sum_q <= 0.0:
            return float("nan")
        mean = self.sum_pq / self.sum_q
        var = self.sum_q_price_sq / self.sum_q - mean * mean
        if var < 0.0:
            return 0.0
        return float(np.sqrt(var))

    def update(self, ts: int, price: float, qty: float) -> None:
        """O(1) trade update. Pure Python stub; Numba kernel in later wave."""
        if qty <= 0.0:
            return
        self.sum_pq += price * qty
        self.sum_q += qty
        self.sum_q_price_sq += qty * price * price
        self.n += 1
        self.last_ts = ts

    def reset(self) -> None:
        self.sum_pq = 0.0
        self.sum_q = 0.0
        self.sum_q_price_sq = 0.0
        self.n = 0
        self.last_ts = 0


@dataclass(slots=True)
class HotPathProfileState:
    """Incremental price→volume histogram for throttled VA refresh.

    Uses parallel NumPy arrays (no pandas). VA expand is explicit via
    ``refresh_levels`` + external ``value_area`` kernel — not every tick.
    """

    prices: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    volumes: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    last_ts: int = 0
    n_updates: int = 0

    def update(self, ts: int, price: float, qty: float) -> None:
        """Accumulate volume at ``price``. Stub: linear scan; Numba later."""
        if qty <= 0.0:
            return
        idx = np.where(self.prices == price)[0]
        if idx.size:
            self.volumes[idx[0]] += qty
        else:
            self.prices = np.append(self.prices, np.float64(price))
            self.volumes = np.append(self.volumes, np.float64(qty))
        self.last_ts = ts
        self.n_updates += 1

    def as_level_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        order = np.argsort(self.prices, kind="mergesort")
        return self.prices[order].copy(), self.volumes[order].copy()

    def reset(self) -> None:
        self.prices = np.empty(0, dtype=np.float64)
        self.volumes = np.empty(0, dtype=np.float64)
        self.last_ts = 0
        self.n_updates = 0


def neutral_state(symbol: str, ts: int = 0) -> ProfileSignalState:
    """Factory for a fully neutral publish snapshot."""
    return ProfileSignalState(symbol=symbol, ts=ts)


def compose_multipliers(
    states: Sequence[ProfileSignalState],
    *,
    symbol: str,
    ts: int,
) -> ProfileSignalState:
    """Multiply magnitudes; signed skew sum → ``skew_side`` / ``skew_mult``.

    Scaffold helper for C1 blend policy; not connected to a live publisher.
    """
    if not states:
        return neutral_state(symbol, ts)

    spread = 1.0
    pace = 1.0
    signed = 0.0
    conf = 0.0
    ids: list[str] = []
    session_id: str | None = None
    ref = states[-1]

    for s in states:
        spread *= s.spread_mult
        pace *= s.inventory_pace_mult
        signed += float(s.skew_side) * s.skew_mult
        conf = max(conf, s.confidence)
        ids.extend(s.signal_ids)
        if s.session_id is not None:
            session_id = s.session_id

    if signed > 0.0:
        side = int(SKEW_BID)
        skew_mult = abs(signed)
    elif signed < 0.0:
        side = int(SKEW_ASK)
        skew_mult = abs(signed)
    else:
        side = int(SKEW_NEUTRAL)
        skew_mult = NEUTRAL_MULT

    return ProfileSignalState(
        symbol=symbol,
        ts=ts,
        skew_mult=skew_mult,
        skew_side=side,
        spread_mult=spread,
        inventory_pace_mult=pace,
        confidence=conf,
        signal_ids=tuple(ids),
        session_id=session_id,
        ref_poc=ref.ref_poc,
        ref_vah=ref.ref_vah,
        ref_val=ref.ref_val,
        ref_vwap=ref.ref_vwap,
        mid=ref.mid,
    )
