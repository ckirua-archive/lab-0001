"""Futures live hard stop-loss policy (vol-scaled, pair overrides).

Sizing uses ``risk_stop_frac`` via ``stop_frac()`` when ``stop_loss`` is unset.
Hard exits (``evaluate_exit_with_fill`` / ``evaluate_short_exit``) only fire when
``stop_loss`` is set on params or frozen per-position at fill time.

Env (live_runner):
  STINK_FUTURES_STOP_LOSS=off|vol|<float>
    off / empty — no hard stop (trail + timeout only; default)
    vol       — scale ``risk_stop_frac`` by rv_ratio at fill (per pair/time)
    <float>   — fixed fraction for all pairs (legacy; avoid uniform 1% on alts)
  STINK_FUTURES_STOP_LOSS_PAIRS='{"PF_HYPEUSD": null, "PF_XBTUSD": 0.02}'
    null / 0 — disable hard stop for that pair
    float    — fixed override for that pair (ignores vol scale)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from stink_quoter.strategy.stink import StinkParams


def vol_scaled_stop_frac(
    base_frac: float,
    rv_ratio: float,
    *,
    floor: float = 0.008,
    cap: float = 0.05,
) -> float:
    """Widen stop in loud regimes: stop = base * rv_ratio, clamped."""
    base = float(base_frac)
    if base <= 0:
        return 0.0
    ratio = float(rv_ratio) if np.isfinite(rv_ratio) and rv_ratio > 0 else 1.0
    raw = base * ratio
    lo = float(floor) if floor > 0 else 0.0
    hi = float(cap) if cap > 0 else raw
    if hi > 0:
        raw = min(raw, hi)
    if lo > 0:
        raw = max(raw, lo)
    return float(raw)


@dataclass(frozen=True, slots=True)
class StopLossPolicy:
    """Resolved live hard-stop policy."""

    mode: str = "off"  # off | fixed | vol
    fixed_frac: float = 0.0
    vol_base_frac: float = 0.01
    vol_floor: float = 0.008
    vol_cap: float = 0.05
    pair_overrides: dict[str, float | None] = field(default_factory=dict)

    def resolve_at_fill(
        self,
        pair: str,
        *,
        rv_ratio: float,
        params: StinkParams,
    ) -> float | None:
        """Return hard stop fraction for this fill, or None = no hard stop."""
        ov = self.pair_overrides.get(pair)
        if ov is not None:
            if ov <= 0 or not math.isfinite(ov):
                return None
            return float(ov)
        if pair in self.pair_overrides and ov is None:
            return None

        mode = self.mode.lower().strip()
        if mode in ("off", "none", ""):
            return None
        if mode == "fixed":
            frac = float(self.fixed_frac)
            return frac if frac > 0 else None
        if mode == "vol":
            base = float(self.vol_base_frac)
            if base <= 0:
                base = float(params.risk_stop_frac)
            frac = vol_scaled_stop_frac(
                base,
                rv_ratio,
                floor=self.vol_floor,
                cap=self.vol_cap,
            )
            return frac if frac > 0 else None
        return None


def _parse_pairs_json(raw: str) -> dict[str, float | None]:
    if not raw.strip():
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("STINK_FUTURES_STOP_LOSS_PAIRS must be a JSON object")
    out: dict[str, float | None] = {}
    for k, v in data.items():
        pair = str(k).strip()
        if not pair:
            continue
        if v is None:
            out[pair] = None
        else:
            fv = float(v)
            out[pair] = None if fv <= 0 else fv
    return out


def parse_stop_loss_env(
    params: StinkParams,
    *,
    stop_loss_raw: str = "",
    pairs_json: str = "",
    vol_floor_raw: str = "",
    vol_cap_raw: str = "",
) -> StopLossPolicy:
    """Build policy from systemd/env knobs."""
    raw = stop_loss_raw.strip().lower()
    pair_overrides = _parse_pairs_json(pairs_json)

    vol_floor = 0.008
    if vol_floor_raw.strip():
        vol_floor = float(vol_floor_raw)
    vol_cap = 0.05
    if vol_cap_raw.strip():
        vol_cap = float(vol_cap_raw)

    if raw in ("", "off", "none", "0", "false"):
        return StopLossPolicy(mode="off", pair_overrides=pair_overrides)

    if raw in ("vol", "vol_scaled", "rv"):
        return StopLossPolicy(
            mode="vol",
            vol_base_frac=float(params.risk_stop_frac),
            vol_floor=vol_floor,
            vol_cap=vol_cap,
            pair_overrides=pair_overrides,
        )

    try:
        fixed = float(raw)
    except ValueError as e:
        raise ValueError(
            f"STINK_FUTURES_STOP_LOSS must be off, vol, or a float (got {stop_loss_raw!r})"
        ) from e
    if fixed <= 0:
        return StopLossPolicy(mode="off", pair_overrides=pair_overrides)
    return StopLossPolicy(
        mode="fixed",
        fixed_frac=fixed,
        pair_overrides=pair_overrides,
    )


def current_rv_ratio(engine: Any, pair: str) -> float:
    """Best-effort rv/rv_thr from live market bars (1.0 if unknown)."""
    try:
        from stink_quoter.strategy.sim import DenseBars, _compute_features

        market = engine.markets[pair]
        arr = market.to_arrays()
        n = len(arr["ts"])
        if n < 2:
            return 1.0
        bars = DenseBars(
            pair=pair,
            ts=arr["ts"],
            open=arr["open"],
            high=arr["high"],
            low=arr["low"],
            close=arr["close"],
            volume=arr["volume"],
            sell_vol=arr["sell_vol"],
            buy_vol=arr["buy_vol"],
            bar_minutes=1,
        )
        feat = _compute_features(bars, engine.params)
        i = n - 1
        rv = float(feat.rv[i]) if np.isfinite(feat.rv[i]) else float("nan")
        rv_thr = float(feat.rv_thr)
        if np.isfinite(rv) and rv_thr > 0:
            return float(rv / rv_thr)
    except Exception:
        pass
    return 1.0
