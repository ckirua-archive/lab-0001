"""Cont/Kolm order-flow imbalance (OFI) features for the toxicity vector.

Pure helpers behind ``DERIBIT_MM_OFI=0`` (default **off**). Adds Cont-style
best-level OFI / multi-level MLOFI proxy as an extra signed feature for the
toxicity ridge-style score -- **no DL**, no placement change (OB1b backlog).

Paper: Cont / Kolm OFI (AR: ``HFT/NN&ML/Deep_Order_Flow_Imbalance_*``,
``Order_Imbalance_Based_Strategy_HFT``). Feature-only steal.

Typical call site::

    cfg = OfiConfig.from_env()
    tr = OfiTracker(cfg)
    tr.push_bbo(ts, bid_px, bid_sz, ask_px, ask_sz)
    ofi = tr.ofi_window(now=ts)
    # fold into tox pred via ofi_contribution(ofi, cfg)
"""

from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass
from typing import Deque

DEFAULT_ENABLED = False
DEFAULT_WINDOW_S = 3.0
DEFAULT_WEIGHT = 0.25
DEFAULT_MAX_SAMPLES = 256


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


def ofi_enabled() -> bool:
    """``DERIBIT_MM_OFI=1`` turns OFI feature tracking on (default off)."""
    return _env_bool("DERIBIT_MM_OFI", DEFAULT_ENABLED)


@dataclass(frozen=True)
class OfiConfig:
    """Env-driven Cont best-level OFI knobs."""

    enabled: bool = DEFAULT_ENABLED
    window_s: float = DEFAULT_WINDOW_S
    weight: float = DEFAULT_WEIGHT
    max_samples: int = DEFAULT_MAX_SAMPLES

    @classmethod
    def from_env(cls) -> OfiConfig:
        return cls(
            enabled=ofi_enabled(),
            window_s=max(0.05, _env_float("DERIBIT_MM_OFI_WINDOW_S", DEFAULT_WINDOW_S)),
            weight=max(0.0, _env_float("DERIBIT_MM_OFI_WEIGHT", DEFAULT_WEIGHT)),
            max_samples=max(16, _env_int("DERIBIT_MM_OFI_MAX_SAMPLES", DEFAULT_MAX_SAMPLES)),
        )


@dataclass(frozen=True)
class BboSample:
    """Best bid/offer snapshot for Cont OFI differencing."""

    ts: float
    bid_px: float
    bid_sz: float
    ask_px: float
    ask_sz: float


def cont_ofi_increment(prev: BboSample, curr: BboSample) -> float:
    """Cont best-level OFI increment between two consecutive BBO snapshots."""
    e = 0.0
    if curr.bid_px > prev.bid_px:
        e += max(0.0, float(curr.bid_sz))
    elif curr.bid_px < prev.bid_px:
        e -= max(0.0, float(prev.bid_sz))
    else:
        e += float(curr.bid_sz) - float(prev.bid_sz)
    if curr.ask_px < prev.ask_px:
        e += max(0.0, float(curr.ask_sz))
    elif curr.ask_px > prev.ask_px:
        e -= max(0.0, float(prev.ask_sz))
    else:
        e -= float(curr.ask_sz) - float(prev.ask_sz)
    if not math.isfinite(e):
        return 0.0
    return float(e)


def ofi_contribution(ofi: float, config: OfiConfig | None = None) -> float:
    """Map raw window OFI into a bounded tox-style pred addend in [-weight, weight]."""
    cfg = config or OfiConfig.from_env()
    if not cfg.enabled or cfg.weight <= 0.0:
        return 0.0
    x = float(ofi)
    if not math.isfinite(x):
        return 0.0
    return float(cfg.weight) * math.tanh(x / 500.0)


class OfiTracker:
    """Online Cont OFI accumulator over a wall-clock window."""

    def __init__(self, config: OfiConfig | None = None) -> None:
        self.config = config or OfiConfig.from_env()
        self._bbo: Deque[BboSample] = deque(maxlen=int(self.config.max_samples))
        self._increments: Deque[tuple[float, float]] = deque(
            maxlen=int(self.config.max_samples)
        )

    def clear(self) -> None:
        self._bbo.clear()
        self._increments.clear()

    def push_bbo(
        self,
        ts: float,
        bid_px: float,
        bid_sz: float,
        ask_px: float,
        ask_sz: float,
    ) -> float:
        """Push BBO; return Cont OFI increment vs previous (0 if first)."""
        if not (
            math.isfinite(ts)
            and math.isfinite(bid_px)
            and math.isfinite(ask_px)
            and bid_px > 0
            and ask_px > 0
        ):
            return 0.0
        curr = BboSample(
            ts=float(ts),
            bid_px=float(bid_px),
            bid_sz=max(0.0, float(bid_sz) if math.isfinite(bid_sz) else 0.0),
            ask_px=float(ask_px),
            ask_sz=max(0.0, float(ask_sz) if math.isfinite(ask_sz) else 0.0),
        )
        inc = 0.0
        if self._bbo:
            inc = cont_ofi_increment(self._bbo[-1], curr)
            self._increments.append((float(ts), float(inc)))
        self._bbo.append(curr)
        self._trim(float(ts))
        return float(inc)

    def ofi_window(self, now: float | None = None) -> float:
        """Sum of Cont increments over ``window_s`` ending at ``now``."""
        if not self.config.enabled:
            return 0.0
        if now is None:
            if not self._increments:
                return 0.0
            now = float(self._increments[-1][0])
        self._trim(float(now))
        lo = float(now) - float(self.config.window_s)
        total = 0.0
        for ts, inc in self._increments:
            if ts >= lo - 1e-12:
                total += float(inc)
        return float(total)

    def _trim(self, now: float) -> None:
        lo = float(now) - 2.0 * float(self.config.window_s)
        while self._increments and float(self._increments[0][0]) < lo:
            self._increments.popleft()
        while self._bbo and float(self._bbo[0].ts) < lo:
            self._bbo.popleft()
