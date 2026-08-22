"""Easley-Lopez de Prado-O'Hara volume-clock windows for tox / Cartea.

Pure helpers behind ``DERIBIT_MM_VOLUME_CLOCK=0`` (default **off**). Remaps
feature windows from wall seconds to equal-volume lookbacks so toxicity /
Cartea alpha see the same "information intensity" in bursty vs quiet tape.

Paper: *The Volume Clock* (AR: ``MM Papers/HFT/The_Volume_Clock``).

Typical use with toxicity::

    clock = VolumeClock(VolumeClockConfig.from_env())
    clock.push_trade(ts, size_btc)
    span = clock.wall_window_s_proxy(now_ts)

Not wired to LIVE.
"""

from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass
from typing import Deque, Sequence

DEFAULT_ENABLED = False
DEFAULT_WINDOW_VOL = 0.5  # BTC of traded notional in lookback
DEFAULT_MAX_EVENTS = 4096


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(float(raw))
    except ValueError:
        return default


def volume_clock_enabled() -> bool:
    """``DERIBIT_MM_VOLUME_CLOCK=1`` turns volume-time windows on (default off)."""
    return _env_bool("DERIBIT_MM_VOLUME_CLOCK", DEFAULT_ENABLED)


@dataclass(frozen=True)
class VolumeClockConfig:
    """Env-driven equal-volume lookback knobs."""

    enabled: bool = DEFAULT_ENABLED
    window_vol: float = DEFAULT_WINDOW_VOL
    max_events: int = DEFAULT_MAX_EVENTS

    @classmethod
    def from_env(cls) -> VolumeClockConfig:
        return cls(
            enabled=volume_clock_enabled(),
            window_vol=max(
                1e-9, _env_float("DERIBIT_MM_VOLUME_CLOCK_WINDOW_VOL", DEFAULT_WINDOW_VOL)
            ),
            max_events=max(
                64, _env_int("DERIBIT_MM_VOLUME_CLOCK_MAX_EVENTS", DEFAULT_MAX_EVENTS)
            ),
        )


@dataclass(frozen=True)
class VolumeEvent:
    """One trade contributing to the volume clock."""

    ts: float
    size: float
    cum_vol: float


class VolumeClock:
    """Running cumulative volume + helpers to slice by volume age."""

    def __init__(self, config: VolumeClockConfig | None = None) -> None:
        self.config = config or VolumeClockConfig.from_env()
        self._events: Deque[VolumeEvent] = deque(maxlen=int(self.config.max_events))
        self.cum_vol = 0.0

    def clear(self) -> None:
        self._events.clear()
        self.cum_vol = 0.0

    def push_trade(self, ts: float, size: float) -> float:
        """Append absolute size; return new cumulative volume."""
        sz = abs(float(size))
        if not math.isfinite(sz) or sz <= 0.0 or not math.isfinite(float(ts)):
            return float(self.cum_vol)
        self.cum_vol = float(self.cum_vol) + sz
        self._events.append(
            VolumeEvent(ts=float(ts), size=sz, cum_vol=float(self.cum_vol))
        )
        return float(self.cum_vol)

    def window_lo_cum(self, now_cum: float | None = None) -> float:
        """Lower cumulative-volume bound for the active window."""
        cv = float(self.cum_vol if now_cum is None else now_cum)
        return max(0.0, cv - float(self.config.window_vol))

    def in_window(self, event_cum: float, *, now_cum: float | None = None) -> bool:
        lo = self.window_lo_cum(now_cum)
        cv = float(self.cum_vol if now_cum is None else now_cum)
        return lo - 1e-15 <= float(event_cum) <= cv + 1e-15

    def slice_by_cum(
        self,
        items: Sequence,
        *,
        cum_attr: str = "cum_vol",
        now_cum: float | None = None,
    ) -> list:
        """Keep items whose ``cum_attr`` lies in the volume window."""
        if not self.config.enabled:
            return list(items)
        lo = self.window_lo_cum(now_cum)
        cv = float(self.cum_vol if now_cum is None else now_cum)
        out = []
        for it in items:
            c = float(getattr(it, cum_attr, float("nan")))
            if not math.isfinite(c):
                continue
            if lo - 1e-15 <= c <= cv + 1e-15:
                out.append(it)
        return out

    def wall_window_s_proxy(self, now_ts: float) -> float:
        """Approximate wall-clock span covering the current volume window."""
        if not self._events:
            return 0.05
        lo = self.window_lo_cum()
        t0 = None
        for ev in self._events:
            if ev.cum_vol >= lo - 1e-15:
                t0 = float(ev.ts)
                break
        if t0 is None:
            t0 = float(self._events[0].ts)
        span = max(0.05, float(now_ts) - t0)
        return float(span)
