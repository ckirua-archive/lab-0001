"""Agent C1 paper/shadow publisher — binds RESULTS.md survivors (no live routing)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .publisher import NoOpProfileSignalPublisher
from .shadow import NullShadowSink, PaperQuoteOverlay, ShadowSink
from .state import (
    NEUTRAL_MULT,
    ProfileSignalState,
    SessionProfileSnapshot,
    compose_multipliers,
    neutral_state,
)


def parse_results_survivors(results_md: Path | str) -> list[str]:
    """Extract hypothesis IDs with status ``survive`` from RESULTS.md / JSON."""
    path = Path(results_md)
    if path.suffix == ".json":
        payload = json.loads(path.read_text())
        return [
            r["hypothesis"]
            for r in payload.get("results", [])
            if r.get("status") == "survive"
        ]
    text = path.read_text()
    # Prefer per-hypothesis headings: ### H1 — `survive`
    ids: list[str] = []
    for m in re.finditer(r"^###\s+([A-Za-z0-9.]+)\s+—\s+`survive`", text, re.M):
        ids.append(m.group(1))
    if ids:
        return ids
    # Fallback: shortlist table rows under ## Ranked shortlist (stop at any heading)
    in_shortlist = False
    for line in text.splitlines():
        if line.startswith("## Ranked shortlist"):
            in_shortlist = True
            continue
        if in_shortlist and (line.startswith("## ") or line.startswith("### ")):
            break
        if in_shortlist and "_Empty._" in line:
            return []
        if in_shortlist and line.startswith("|") and "ID" not in line and "---" not in line:
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) >= 2 and parts[1] not in {"ID", ""}:
                ids.append(parts[1])
    return ids


@dataclass
class PaperShadowPublisher(NoOpProfileSignalPublisher):
    """Paper/shadow publisher driven by Phase 2 survivors.

    Still **no** live order routing. Emits ``ProfileSignalState`` when
    ``enabled`` and at least one survivor ID is bound. Formulas are intentionally
    conservative lean/width heuristics tied to session VA / VWAP references —
    exact Phase-2 parameter cells stay in research metrics JSON.
    """

    symbol: str = "BTCUSDT"
    survivor_ids: tuple[str, ...] = ()
    sink: ShadowSink = field(default_factory=NullShadowSink)
    overlay: PaperQuoteOverlay = field(default_factory=PaperQuoteOverlay)
    epsilon: float = 1e-6
    _last: ProfileSignalState | None = field(default=None, init=False, repr=False)
    _mid: float = field(default=float("nan"), init=False, repr=False)

    def __post_init__(self) -> None:
        NoOpProfileSignalPublisher.__init__(self, self.symbol)
        self.enabled = bool(self.survivor_ids)
        self.overlay.connected = bool(self.survivor_ids)

    @classmethod
    def from_results(
        cls,
        symbol: str,
        results_path: Path | str,
        *,
        sink: ShadowSink | None = None,
    ) -> PaperShadowPublisher:
        ids = tuple(parse_results_survivors(results_path))
        return cls(
            symbol=symbol,
            survivor_ids=ids,
            sink=sink or NullShadowSink(),
        )

    def on_trade(
        self,
        ts: int,
        price: float,
        qty: float,
        aggressor_side: int,
    ) -> None:
        super().on_trade(ts, price, qty, aggressor_side)
        self._mid = float(price)

    def _compute_state(self) -> ProfileSignalState:
        if not self.survivor_ids or self.session is None:
            ts = self.vwap.last_ts or 0
            return neutral_state(self.symbol, ts)

        mid = self._mid if np.isfinite(self._mid) else float(self.session.vwap)
        poc, vah, val = self.session.poc, self.session.vah, self.session.val
        vwap = self.vwap.vwap if self.vwap.sum_q > 0 else self.session.vwap

        skew_side = 0
        skew_mag = NEUTRAL_MULT
        spread_mag = NEUTRAL_MULT
        inv_mag = NEUTRAL_MULT
        conf = 0.0
        active: list[str] = []

        ids = set(self.survivor_ids)
        # RESULTS v2: H1B.1 → FV confidence (+ mild POC lean); H11 → inventory fade pace.
        # Demoted IDs below remain for legacy RESULTS parses only (no graduation claim).

        # H1B.1 — fit-stability confidence + lean toward session POC
        if "H1B.1" in ids and np.isfinite(poc) and poc > 0 and np.isfinite(mid):
            z = (mid - poc) / poc
            if abs(z) > 5e-4:
                side = -1 if z > 0 else 1  # lean back toward POC
                if skew_side == 0:
                    skew_side = side
                    skew_mag = 1.0 + min(0.35, abs(z) * 50.0)
            # Wider when far from POC / missing VWAP structure (proxy for low fit confidence)
            if np.isfinite(vwap) and np.isfinite(self.session.vwap_std) and self.session.vwap_std > 0:
                conf = max(conf, 0.85)
                spread_mag = float(np.clip(1.0 + 2.0 * abs(mid - vwap) / self.session.vwap_std * 0.1, 1.0, 1.5))
            else:
                conf = max(conf, 0.45)
                spread_mag = max(spread_mag, 1.25)
            active.append("H1B.1")

        # H11 — inventory fade / faster flatten when displaced from structure
        if "H11" in ids and np.isfinite(poc) and poc > 0:
            dist = abs(mid - poc) / poc
            inv_mag = float(np.clip(1.0 + 12.0 * dist, 1.0, 2.5))
            # Mild skew fade against displacement (absorption proxy without stack tape here)
            if skew_side == 0 and dist > 5e-4:
                skew_side = -1 if mid > poc else 1
                skew_mag = 1.0 + min(0.4, dist * 40.0)
            active.append("H11")
            conf = max(conf, 0.55)

        # Legacy demoted IDs (ignored for v2 graduation; kept for older RESULTS.md)
        if {"H1"} & ids and np.isfinite(vah) and np.isfinite(val) and vah > val:
            z = (mid - val) / (vah - val)
            if z < 0.25:
                skew_side = 1
                skew_mag = 1.0 + min(0.5, abs(z - 0.5))
            elif z > 0.75:
                skew_side = -1
                skew_mag = 1.0 + min(0.5, abs(z - 0.5))
            active.append("H1")
            conf = max(conf, 0.4)

        if {"H4"} & ids and np.isfinite(vwap) and np.isfinite(self.session.vwap_std) and self.session.vwap_std > 0:
            z = (mid - vwap) / self.session.vwap_std
            if abs(z) > 0.5:
                side = -1 if z > 0 else 1
                if skew_side == 0:
                    skew_side = side
                    skew_mag = 1.0 + min(0.4, abs(z) * 0.1)
                active.append("H4")
                conf = max(conf, 0.35)

        if {"H3", "H10"} & ids and np.isfinite(vah) and np.isfinite(val) and np.isfinite(poc) and poc > 0:
            width = (vah - val) / poc
            spread_mag = float(np.clip(1.0 + 5.0 * width, 0.8, 2.0))
            active.extend(sorted({"H3", "H10"} & ids))
            conf = max(conf, 0.3)

        if "H2" in ids and np.isfinite(poc) and poc > 0:
            dist = abs(mid - poc) / poc
            inv_mag = float(np.clip(max(inv_mag, 1.0 + 10.0 * dist), 1.0, 2.0))
            active.append("H2")
            conf = max(conf, 0.25)

        if "DEPTH" in ids:
            conf = min(1.0, conf + 0.1)
            active.append("DEPTH")

        for sid in self.survivor_ids:
            if sid not in active:
                active.append(sid)
                conf = max(conf, 0.2)

        ts = self.vwap.last_ts or self.session.session_start
        return ProfileSignalState(
            symbol=self.symbol,
            ts=int(ts),
            skew_mult=float(skew_mag),
            skew_side=int(skew_side),
            spread_mult=float(spread_mag),
            inventory_pace_mult=float(inv_mag),
            confidence=float(min(conf, 1.0)),
            signal_ids=tuple(dict.fromkeys(active)),
            session_id=self.session.session_id,
            ref_poc=float(poc),
            ref_vah=float(vah),
            ref_val=float(val),
            ref_vwap=float(vwap) if np.isfinite(vwap) else float("nan"),
            mid=float(mid),
        )

    def publish(self) -> ProfileSignalState | None:
        if not self.enabled:
            return None
        state = self._compute_state()
        if self._last is not None and _state_close(self._last, state, self.epsilon):
            return None
        self._last = state
        self.sink.emit(state)
        return state


def _state_close(a: ProfileSignalState, b: ProfileSignalState, eps: float) -> bool:
    return (
        a.skew_side == b.skew_side
        and abs(a.skew_mult - b.skew_mult) < eps
        and abs(a.spread_mult - b.spread_mult) < eps
        and abs(a.inventory_pace_mult - b.inventory_pace_mult) < eps
    )


def load_session_snapshot_row(
    sessions: dict[str, np.ndarray],
    index: int,
) -> SessionProfileSnapshot:
    return SessionProfileSnapshot(
        symbol=str(sessions["symbol"][index]),
        session_id=str(sessions["session_id"][index]),
        session_name=str(sessions["session_name"][index]),
        session_start=int(sessions["session_start"][index]),
        session_end=int(sessions["session_end"][index]),
        poc=float(sessions["poc"][index]),
        vah=float(sessions["vah"][index]),
        val=float(sessions["val"][index]),
        value_area_fraction=float(sessions["value_area_fraction"][index]),
        total_volume=float(sessions["total_volume"][index]),
        session_delta=float(sessions["session_delta"][index]),
        vwap=float(sessions["vwap"][index]),
        vwap_std=float(sessions["vwap_std"][index]),
        vwap_upper_1=float(sessions["vwap_upper_1"][index]),
        vwap_lower_1=float(sessions["vwap_lower_1"][index]),
    )


__all__ = [
    "PaperShadowPublisher",
    "load_session_snapshot_row",
    "parse_results_survivors",
]
