"""Small, deployable primitives for fee-aware futures arm sizing.

The research model predicts *gross* edge in basis points.  This module keeps
the trading action explicit: an arm must first clear expected round-trip fees
plus an adverse-selection reserve, then clear a stronger hurdle for full size.

Live deploy uses the train-frozen entry_pack ridge from
``research/out/futures_fee_hurdle_edge.json`` with the same causal feature
vector as research (via ``completed_arm_context_features``). No Binance /
tick / dense historical overlay features are required.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np


LIVE_EDGE_DEPTH_EDGES_BPS: tuple[float, ...] = (150.0, 200.0, 250.0)

# Causal arm-time features shared with research ridge (futures_ev_skip.FEATURE_NAMES).
LIVE_FEE_HURDLE_FEATURES: tuple[str, ...] = (
    "depth",
    "rv_ratio",
    "flow_share",
    "log_flow_ratio",
    "dd",
    "us_hour",
    "side_short",
    "log_flow_vol",
)

# Frozen from research/out/futures_fee_hurdle_edge.json → models.entry_pack.gross
# + best_rule thresholds (skip ~14.2 / full ~17.5 bps).
FROZEN_ENTRY_PACK_GROSS_INTERCEPT = -12.26567552104018
FROZEN_ENTRY_PACK_GROSS_COEF: tuple[float, ...] = (
    4117.008008798095,
    4.477976179494159,
    -13.533747075500651,
    6.74635267216627,
    -3413.819236879234,
    2.7942810579767072,
    -2.2611183342685424,
    0.4453277323163661,
)
FROZEN_FEE_HURDLE_EXPECTED_FEE_BPS = 10.0
FROZEN_FEE_HURDLE_RESERVE_BPS = 3.2358039400715377
FROZEN_FEE_HURDLE_SAFETY_BPS = 1.0
FROZEN_FEE_HURDLE_MULT = 1.0
FROZEN_FEE_HURDLE_FULL_MULT = 1.25


def live_edge_cell(
    *,
    side: str,
    depth: float,
    hour: int,
    rv_ratio: float = 1.0,
    dd: float = 0.0,
    feature_group: str = "core",
    depth_edges_bps: tuple[float, ...] = LIVE_EDGE_DEPTH_EDGES_BPS,
) -> str:
    """Return an exactly live-computable deterministic feature cell."""
    side_key = "s" if str(side).lower().startswith("s") else "l"
    h = int(hour) % 24
    session = ("asia", "london", "cme")[min(2, h // 8)]
    depth_bps = max(0.0, float(depth)) * 1e4
    depth_bin = int(np.searchsorted(np.asarray(depth_edges_bps), depth_bps, side="right"))
    key = f"{side_key}:{session}:d{depth_bin}"
    if feature_group == "core_rv_dd":
        rv = float(rv_ratio) if np.isfinite(rv_ratio) else 1.0
        rv_bin = int(np.searchsorted(np.asarray((0.8, 1.2)), rv, side="right"))
        drawdown = max(0.0, float(dd)) if np.isfinite(dd) else 0.0
        dd_bin = int(np.searchsorted(np.asarray((0.01, 0.02)), drawdown, side="right"))
        key += f":r{rv_bin}:x{dd_bin}"
    return key


@dataclass(frozen=True, slots=True)
class RobustLiveEdgePolicy:
    """Small shrunken lookup used identically by simulation and live.

    Inputs are deliberately restricted to values intrinsic to an arm decision:
    side, quote depth, UTC hour and pair identifier. Pair offsets are partial
    pooling terms learned from every available training pair; unseen pairs
    receive zero offset.
    """

    global_bps: float
    cell_bps: Mapping[str, float]
    pair_offset_bps: Mapping[str, float]
    skip_below_bps: float
    full_above_bps: float
    feature_group: str = "core"
    depth_edges_bps: tuple[float, ...] = LIVE_EDGE_DEPTH_EDGES_BPS

    def predict(
        self,
        *,
        pair: str,
        side: str,
        depth: float,
        hour: int,
        rv_ratio: float = 1.0,
        dd: float = 0.0,
    ) -> float:
        cell = live_edge_cell(
            side=side,
            depth=depth,
            hour=hour,
            rv_ratio=rv_ratio,
            dd=dd,
            feature_group=self.feature_group,
            depth_edges_bps=self.depth_edges_bps,
        )
        base = float(self.cell_bps.get(cell, self.global_bps))
        return base + float(self.pair_offset_bps.get(str(pair), 0.0))

    def size_multiplier(
        self,
        *,
        pair: str,
        side: str,
        depth: float,
        hour: int,
        rv_ratio: float = 1.0,
        dd: float = 0.0,
    ) -> float:
        score = self.predict(
            pair=pair,
            side=side,
            depth=depth,
            hour=hour,
            rv_ratio=rv_ratio,
            dd=dd,
        )
        if not np.isfinite(score) or score < float(self.skip_below_bps):
            return 0.0
        if score < float(self.full_above_bps):
            return 0.5
        return 1.0

    def from_context(self, context: Mapping[str, Any]) -> float:
        """Simulation/live callback using the same four causal fields."""
        return self.size_multiplier(
            pair=str(context.get("pair", "")),
            side=str(context.get("side", "long")),
            depth=float(context.get("depth", 0.0)),
            hour=int(context.get("hour", 0)),
            rv_ratio=float(context.get("rv_ratio", 1.0)),
            dd=float(context.get("dd", 0.0)),
        )


def expected_round_trip_bps(
    *,
    maker_entry_p: float,
    maker_bps: float = 2.0,
    taker_bps: float = 5.0,
    exit_taker_p: float = 1.0,
) -> float:
    """Expected entry plus exit fee in bps of notional."""
    pm = float(np.clip(maker_entry_p, 0.0, 1.0))
    pe = float(np.clip(exit_taker_p, 0.0, 1.0))
    entry = pm * float(maker_bps) + (1.0 - pm) * float(taker_bps)
    exit_ = pe * float(taker_bps) + (1.0 - pe) * float(maker_bps)
    return float(entry + exit_)


@dataclass(frozen=True, slots=True)
class FeeHurdlePolicy:
    """Map predicted gross edge to skip, half, or full size."""

    expected_fee_bps: float
    reserve_bps: float
    hurdle_mult: float = 1.0
    full_mult: float = 1.25
    safety_bps: float = 0.0

    @property
    def base_cost_bps(self) -> float:
        return float(max(0.0, self.expected_fee_bps) + max(0.0, self.reserve_bps))

    @property
    def skip_below_bps(self) -> float:
        return float(self.hurdle_mult * self.base_cost_bps + max(0.0, self.safety_bps))

    @property
    def full_above_bps(self) -> float:
        return float(
            max(self.hurdle_mult, self.full_mult) * self.base_cost_bps
            + max(0.0, self.safety_bps)
        )

    def size_multiplier(self, predicted_gross_bps: float) -> float:
        edge = float(predicted_gross_bps)
        if not np.isfinite(edge) or edge < self.skip_below_bps:
            return 0.0
        if edge < self.full_above_bps:
            return 0.5
        return 1.0

    def action(self, predicted_gross_bps: float) -> str:
        mult = self.size_multiplier(predicted_gross_bps)
        if mult <= 0.0:
            return "skip"
        if mult < 1.0:
            return "half"
        return "full"


def live_fee_hurdle_feature_vector(
    feats: Mapping[str, Any],
    names: tuple[str, ...] = LIVE_FEE_HURDLE_FEATURES,
) -> np.ndarray:
    """Build the research ridge feature vector from arm-context fields."""
    depth = float(feats.get("depth") or 0.0)
    rv_ratio = float(feats.get("rv_ratio") or 1.0)
    if not np.isfinite(rv_ratio):
        rv_ratio = 1.0
    flow_share = float(feats.get("flow_share") or 0.5)
    flow_ratio = float(feats.get("flow_ratio") or 0.0)
    dd = float(feats.get("dd") or 0.0)
    if not np.isfinite(dd):
        dd = 0.0
    us_hour = float(feats.get("us_hour") or 0)
    side = str(feats.get("side") or "long")
    side_short = 1.0 if side.lower().startswith("s") else 0.0
    flow_vol = float(feats.get("flow_vol") or 0.0)
    raw = {
        "depth": depth,
        "rv_ratio": rv_ratio,
        "flow_share": flow_share,
        "log_flow_ratio": float(np.log1p(max(0.0, flow_ratio))),
        "dd": dd,
        "us_hour": us_hour,
        "side_short": side_short,
        "log_flow_vol": float(np.log1p(max(0.0, flow_vol))),
    }
    return np.asarray([raw[n] for n in names], dtype=np.float64)


def live_fee_hurdle_features_safe(feats: Mapping[str, Any]) -> tuple[bool, str]:
    """Return whether live context has the fields needed for parity scoring."""
    required = ("depth", "side")
    for key in required:
        if key not in feats:
            return False, f"missing_{key}"
    depth = float(feats.get("depth") or 0.0)
    if not np.isfinite(depth) or depth <= 0.0:
        return False, "invalid_depth"
    # RV / flow / dd may be defaulted by the vectorizer; hour must be present
    # for us_hour when available (completed_arm_context always sets hour).
    if "hour" not in feats and "us_hour" not in feats:
        return False, "missing_hour"
    return True, ""


@dataclass(frozen=True, slots=True)
class FrozenGrossRidge:
    """Train-frozen linear gross-bps predictor (raw, non-standardized coefs)."""

    feature_names: tuple[str, ...]
    intercept: float
    coef: tuple[float, ...]

    def predict(self, feats: Mapping[str, Any]) -> float:
        x = live_fee_hurdle_feature_vector(feats, self.feature_names)
        return float(self.intercept + float(np.dot(x, np.asarray(self.coef, dtype=np.float64))))


@dataclass(frozen=True, slots=True)
class FeeHurdleDecision:
    predicted_edge_bps: float
    size_mult: float
    action: str
    reason: str
    skip_below_bps: float
    full_above_bps: float
    features_ok: bool


def frozen_fee_hurdle_policy() -> FeeHurdlePolicy:
    return FeeHurdlePolicy(
        expected_fee_bps=FROZEN_FEE_HURDLE_EXPECTED_FEE_BPS,
        reserve_bps=FROZEN_FEE_HURDLE_RESERVE_BPS,
        hurdle_mult=FROZEN_FEE_HURDLE_MULT,
        full_mult=FROZEN_FEE_HURDLE_FULL_MULT,
        safety_bps=FROZEN_FEE_HURDLE_SAFETY_BPS,
    )


def frozen_entry_pack_gross_ridge() -> FrozenGrossRidge:
    assert len(FROZEN_ENTRY_PACK_GROSS_COEF) == len(LIVE_FEE_HURDLE_FEATURES)
    return FrozenGrossRidge(
        feature_names=LIVE_FEE_HURDLE_FEATURES,
        intercept=FROZEN_ENTRY_PACK_GROSS_INTERCEPT,
        coef=FROZEN_ENTRY_PACK_GROSS_COEF,
    )


def evaluate_fee_hurdle(
    feats: Mapping[str, Any],
    *,
    model: FrozenGrossRidge | None = None,
    policy: FeeHurdlePolicy | None = None,
) -> FeeHurdleDecision:
    """Score an arm context with the frozen live fee-hurdle rule."""
    model = model or frozen_entry_pack_gross_ridge()
    policy = policy or frozen_fee_hurdle_policy()
    ok, why = live_fee_hurdle_features_safe(feats)
    if not ok:
        return FeeHurdleDecision(
            predicted_edge_bps=float("nan"),
            size_mult=0.0,
            action="skip",
            reason=f"features_unsafe:{why}",
            skip_below_bps=policy.skip_below_bps,
            full_above_bps=policy.full_above_bps,
            features_ok=False,
        )
    pred = model.predict(feats)
    mult = policy.size_multiplier(pred)
    action = policy.action(pred)
    if mult <= 0.0:
        reason = f"fee_hurdle_below_{policy.skip_below_bps:.2f}"
    elif mult < 1.0:
        reason = "fee_hurdle_half"
    else:
        reason = "fee_hurdle_full"
    return FeeHurdleDecision(
        predicted_edge_bps=pred,
        size_mult=mult,
        action=action,
        reason=reason,
        skip_below_bps=policy.skip_below_bps,
        full_above_bps=policy.full_above_bps,
        features_ok=True,
    )


def fee_hurdle_env_enabled(default: bool = True) -> bool:
    """Kill-switch: ``STINK_FEE_HURDLE=0`` disables the live cleaner."""
    raw = os.environ.get("STINK_FEE_HURDLE", "").strip().lower()
    if not raw:
        return bool(default)
    return raw in ("1", "true", "yes", "on")


class LiveFeeHurdleGate:
    """Callable ``entry_size_mult`` with last-decision logging side channel."""

    def __init__(
        self,
        *,
        model: FrozenGrossRidge | None = None,
        policy: FeeHurdlePolicy | None = None,
        logger: logging.Logger | None = None,
        log_every: bool = True,
    ) -> None:
        self.model = model or frozen_entry_pack_gross_ridge()
        self.policy = policy or frozen_fee_hurdle_policy()
        self.log = logger or logging.getLogger("stink_quoter.futures.fee_hurdle")
        self.log_every = bool(log_every)
        self.last: FeeHurdleDecision | None = None

    def decide(self, context: Mapping[str, Any]) -> FeeHurdleDecision:
        decision = evaluate_fee_hurdle(context, model=self.model, policy=self.policy)
        self.last = decision
        if self.log_every:
            self.log.info(
                "FEE_HURDLE pair=%s side=%s score=%.3f action=%s size_mult=%.2f "
                "reason=%s skip=%.2f full=%.2f depth=%.4f",
                context.get("pair", ""),
                context.get("side", ""),
                decision.predicted_edge_bps
                if np.isfinite(decision.predicted_edge_bps)
                else float("nan"),
                decision.action,
                decision.size_mult,
                decision.reason,
                decision.skip_below_bps,
                decision.full_above_bps,
                float(context.get("depth") or 0.0),
            )
        return decision

    def __call__(self, context: Mapping[str, Any]) -> float:
        return float(self.decide(context).size_mult)

    def from_context(self, context: Mapping[str, Any]) -> float:
        return self(context)


def make_live_entry_size_mult(
    *,
    enabled: bool | None = None,
    logger: logging.Logger | None = None,
) -> tuple[Callable[[dict[str, Any]], float] | None, LiveFeeHurdleGate | None]:
    """Return ``(callback, gate)`` for ``FuturesLiveEngine(entry_size_mult=...)``.

    When disabled via env / flag, returns ``(None, None)`` so live sizing is 1×.
    """
    on = fee_hurdle_env_enabled(True) if enabled is None else bool(enabled)
    if not on:
        return None, None
    gate = LiveFeeHurdleGate(logger=logger)
    return gate, gate
