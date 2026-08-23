"""Deterministic first-hit and intrabar path policies for causal labels."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Iterable

import math

from mm_prof.research.profile_contracts import ContractViolation


class HitKind(str, Enum):
    TARGET = "target"
    STOP = "stop"
    NONE = "none"


@dataclass(frozen=True, slots=True)
class OrderedTrade:
    ts: datetime
    price: float
    sequence: int

    def __post_init__(self) -> None:
        if self.ts.tzinfo is None or self.ts.utcoffset() != timedelta(0):
            raise ContractViolation("trade ts must be timezone-aware UTC")
        if not math.isfinite(self.price):
            raise ContractViolation("trade price must be finite")
        if self.sequence < 0:
            raise ContractViolation("trade sequence must be non-negative")


@dataclass(frozen=True, slots=True)
class FirstHit:
    kind: HitKind
    ts: datetime | None
    price: float | None
    ambiguous: bool


def ordered_first_hit(
    trades: Iterable[OrderedTrade],
    *,
    direction: int,
    target: float,
    stop: float,
) -> FirstHit:
    """Resolve barriers from ordered prints; a same-ts target/stop tie is adverse."""
    if direction not in (-1, 1):
        raise ContractViolation("direction must be -1 or 1")
    rows = sorted(trades, key=lambda row: (row.ts, row.sequence))
    target_hit = lambda price: price >= target if direction > 0 else price <= target
    stop_hit = lambda price: price <= stop if direction > 0 else price >= stop
    index = 0
    while index < len(rows):
        timestamp = rows[index].ts
        same_ts: list[OrderedTrade] = []
        while index < len(rows) and rows[index].ts == timestamp:
            same_ts.append(rows[index])
            index += 1
        hit_target = any(target_hit(row.price) for row in same_ts)
        hit_stop = any(stop_hit(row.price) for row in same_ts)
        if hit_target and hit_stop:
            adverse = min(same_ts, key=lambda row: row.sequence)
            return FirstHit(HitKind.STOP, timestamp, adverse.price, True)
        for row in same_ts:
            if stop_hit(row.price):
                return FirstHit(HitKind.STOP, row.ts, row.price, False)
            if target_hit(row.price):
                return FirstHit(HitKind.TARGET, row.ts, row.price, False)
    return FirstHit(HitKind.NONE, None, None, False)


def ohlc_first_hit(
    *,
    ts: datetime,
    high: float,
    low: float,
    direction: int,
    target: float,
    stop: float,
) -> FirstHit:
    """Conservative fallback when only an unordered OHLC range is available."""
    if direction not in (-1, 1):
        raise ContractViolation("direction must be -1 or 1")
    hit_target = high >= target if direction > 0 else low <= target
    hit_stop = low <= stop if direction > 0 else high >= stop
    if hit_target and hit_stop:
        return FirstHit(HitKind.STOP, ts, stop, True)
    if hit_stop:
        return FirstHit(HitKind.STOP, ts, stop, False)
    if hit_target:
        return FirstHit(HitKind.TARGET, ts, target, False)
    return FirstHit(HitKind.NONE, None, None, False)


__all__ = [
    "FirstHit",
    "HitKind",
    "OrderedTrade",
    "ohlc_first_hit",
    "ordered_first_hit",
]
