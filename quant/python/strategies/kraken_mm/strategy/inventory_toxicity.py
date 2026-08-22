"""Causal inventory-toxicity gate (default off — hygiene, not edge).

Toxicity is defined from *post-decision* observables only:
- adverse markout after a fill (fill side loses vs mid)
- one-sided flow (net signed fill notional imbalance)
- realized-vol spike vs a trailing baseline
- soft-band inventory pressure (|net|/soft)

When armed: blank the add side / prefer RO flatten — do not keep quoting
into the hole. Flags default OFF so LIVE is unchanged.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque


@dataclass
class ToxicInventoryConfig:
    """Knob set for the toxic-inventory withdraw gate."""

    enabled: bool = False
    # Adverse post-fill markout (bps) that arms toxicity.
    adverse_markout_bps: float = 2.0
    # |buy_notional - sell_notional| / total over the flow window.
    flow_imbalance: float = 0.70
    flow_window: int = 8
    # RV (abs close-to-close bps) vs trailing median; spike if >= mult * baseline.
    rv_spike_mult: float = 2.0
    rv_lookback: int = 20
    # Soft-band pressure that contributes to the toxic latch.
    soft_pressure_frac: float = 0.50
    # Bars/cycles to stay toxic after a trigger.
    cooldown: int = 5


@dataclass
class ToxicInventoryGate:
    """Stateful causal toxicity latch used by sim / optional runner overlay."""

    config: ToxicInventoryConfig = field(default_factory=ToxicInventoryConfig)
    toxic: bool = False
    cooldown_left: int = 0
    reason: str = ""
    _flow: Deque[float] = field(default_factory=deque)  # signed notional
    _abs_rets: Deque[float] = field(default_factory=deque)
    triggers: int = 0

    def reset(self) -> None:
        self.toxic = False
        self.cooldown_left = 0
        self.reason = ""
        self._flow.clear()
        self._abs_rets.clear()
        self.triggers = 0

    @property
    def active(self) -> bool:
        return bool(self.config.enabled) and (self.toxic or self.cooldown_left > 0)

    def on_fill(
        self,
        *,
        side: str,
        notional: float,
        markout_bps: float | None = None,
    ) -> None:
        if not self.config.enabled:
            return
        signed = abs(float(notional))
        if str(side).lower() in ("sell", "ask", "short"):
            signed = -signed
        self._flow.append(signed)
        while len(self._flow) > max(1, int(self.config.flow_window)):
            self._flow.popleft()
        if markout_bps is not None and float(markout_bps) < -abs(
            float(self.config.adverse_markout_bps)
        ):
            self._arm("adverse_markout")

    def on_bar(
        self,
        *,
        ret_bps: float,
        inv_prog: float,
    ) -> None:
        """Update RV / soft-pressure; tick cooldown. Call once per decision bar."""
        if not self.config.enabled:
            return
        self._abs_rets.append(abs(float(ret_bps)))
        while len(self._abs_rets) > max(2, int(self.config.rv_lookback)):
            self._abs_rets.popleft()

        if self.cooldown_left > 0:
            self.cooldown_left -= 1
            if self.cooldown_left <= 0 and not self._still_pressured(inv_prog):
                self.toxic = False
                self.reason = ""

        if self._flow_imbalanced():
            self._arm("one_sided_flow")
        if self._rv_spike():
            self._arm("rv_spike")
        if float(inv_prog) >= float(self.config.soft_pressure_frac) - 1e-15:
            # Soft pressure alone is a soft latch — only arm when already
            # warming from flow/RV/markout, or when deeply into soft.
            if self.toxic or float(inv_prog) >= 0.85:
                self._arm("soft_band_pressure")

    def _still_pressured(self, inv_prog: float) -> bool:
        return float(inv_prog) >= float(self.config.soft_pressure_frac) - 1e-15

    def _flow_imbalanced(self) -> bool:
        if len(self._flow) < max(3, int(self.config.flow_window) // 2):
            return False
        total = sum(abs(x) for x in self._flow)
        if total <= 1e-12:
            return False
        imb = abs(sum(self._flow)) / total
        return imb >= float(self.config.flow_imbalance) - 1e-15

    def _rv_spike(self) -> bool:
        n = len(self._abs_rets)
        need = max(4, int(self.config.rv_lookback) // 2)
        if n < need:
            return False
        xs = sorted(self._abs_rets)
        mid = xs[len(xs) // 2]
        if mid <= 1e-9:
            return float(self._abs_rets[-1]) > abs(float(self.config.adverse_markout_bps))
        return float(self._abs_rets[-1]) >= float(self.config.rv_spike_mult) * mid - 1e-12

    def _arm(self, reason: str) -> None:
        if not self.toxic:
            self.triggers += 1
        self.toxic = True
        self.cooldown_left = max(self.cooldown_left, int(self.config.cooldown))
        self.reason = reason
