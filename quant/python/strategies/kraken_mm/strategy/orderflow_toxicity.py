"""Causal order-flow features and a default-off toxicity shadow policy.

The tracker consumes only observations timestamped at or before ``evaluate``.
It is intentionally independent from order execution; callers may log the
decision or, in paper mode only, apply its widen/withdraw suggestions.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return default if not raw else raw in {"1", "true", "yes", "on"}


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if abs(float(den)) > 1e-12 else 0.0


@dataclass(frozen=True)
class OrderflowConfig:
    enabled: bool = False
    apply_paper: bool = False
    trade_window_s: float = 10.0
    rv_window_s: float = 30.0
    stale_after_s: float = 2.0
    widen_threshold: float = 0.60
    pause_threshold: float = 0.75
    max_widen_bps: float = 5.0
    model_path: str = ""

    @classmethod
    def from_env(cls) -> "OrderflowConfig":
        return cls(
            enabled=_env_bool("KRAKEN_MM_ORDERFLOW_SHADOW", False),
            apply_paper=_env_bool("KRAKEN_MM_ORDERFLOW_APPLY_PAPER", False),
            trade_window_s=float(os.environ.get("KRAKEN_MM_ORDERFLOW_TRADE_WINDOW_S", "10")),
            rv_window_s=float(os.environ.get("KRAKEN_MM_ORDERFLOW_RV_WINDOW_S", "30")),
            stale_after_s=float(os.environ.get("KRAKEN_MM_ORDERFLOW_STALE_S", "2")),
            widen_threshold=float(os.environ.get("KRAKEN_MM_ORDERFLOW_WIDEN_P", "0.60")),
            pause_threshold=float(os.environ.get("KRAKEN_MM_ORDERFLOW_PAUSE_P", "0.75")),
            max_widen_bps=float(os.environ.get("KRAKEN_MM_ORDERFLOW_MAX_WIDEN_BPS", "5")),
            model_path=os.environ.get("KRAKEN_MM_ORDERFLOW_MODEL", "").strip(),
        )


@dataclass(frozen=True)
class OrderflowDecision:
    enabled: bool
    score: float
    toxic_probability: float
    widen_half_spread_bps: float
    withdraw_bid: bool
    withdraw_ask: bool
    stale: bool
    features: Mapping[str, float]
    reason: str = "disabled"

    def as_dict(self) -> dict:
        out = asdict(self)
        out["features"] = dict(self.features)
        return out


class LinearToxicityModel:
    """Portable standardized logistic model written by the research harness."""

    def __init__(
        self,
        *,
        features: Sequence[str],
        mean: Sequence[float],
        scale: Sequence[float],
        coefficients: Sequence[float],
        intercept: float,
    ) -> None:
        self.features = tuple(str(x) for x in features)
        self.mean = tuple(float(x) for x in mean)
        self.scale = tuple(max(abs(float(x)), 1e-9) for x in scale)
        self.coefficients = tuple(float(x) for x in coefficients)
        self.intercept = float(intercept)
        if not (
            len(self.features)
            == len(self.mean)
            == len(self.scale)
            == len(self.coefficients)
        ):
            raise ValueError("orderflow model arrays have inconsistent lengths")

    @classmethod
    def from_json(cls, path: str | Path) -> "LinearToxicityModel":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        model = raw.get("runtime_model", raw)
        return cls(
            features=model["features"],
            mean=model["mean"],
            scale=model["scale"],
            coefficients=model["coefficients"],
            intercept=model["intercept"],
        )

    def score(self, features: Mapping[str, float]) -> float:
        z = self.intercept
        for name, mean, scale, coef in zip(
            self.features, self.mean, self.scale, self.coefficients
        ):
            value = float(features.get(name, 0.0))
            if not math.isfinite(value):
                value = 0.0
            z += coef * (value - mean) / scale
        return max(-30.0, min(30.0, z))


def normalize_levels(
    levels: Iterable[Sequence[float] | Mapping[str, object]], *, reverse: bool
) -> list[tuple[float, float]]:
    """Normalize REST/CH levels and discard empty or invalid quantities."""
    out: list[tuple[float, float]] = []
    for level in levels:
        try:
            if isinstance(level, Mapping):
                px = float(level.get("price", 0.0))
                qty = float(level.get("quantity", level.get("qty", 0.0)))
            else:
                px, qty = float(level[0]), float(level[1])
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        if px > 0.0 and qty > 0.0:
            out.append((px, qty))
    out.sort(key=lambda x: x[0], reverse=reverse)
    return out


def static_book_features(
    bids: Sequence[tuple[float, float]], asks: Sequence[tuple[float, float]]
) -> dict[str, float]:
    """L1/L2 state features from one reconstructed book."""
    if not bids or not asks or asks[0][0] <= bids[0][0]:
        return {}
    bid, bq = bids[0]
    ask, aq = asks[0]
    mid = 0.5 * (bid + ask)
    spread_bps = (ask - bid) / mid * 1e4
    l1_imbalance = _safe_div(bq - aq, bq + aq)
    micro = _safe_div(ask * bq + bid * aq, bq + aq)
    micro_dev_bps = (micro - mid) / mid * 1e4

    def depth(side: Sequence[tuple[float, float]], n: int) -> float:
        return sum(q for _, q in side[:n])

    b3, a3 = depth(bids, 3), depth(asks, 3)
    b5, a5 = depth(bids, 5), depth(asks, 5)
    l3_imbalance = _safe_div(b3 - a3, b3 + a3)
    l5_imbalance = _safe_div(b5 - a5, b5 + a5)

    def shape(side: Sequence[tuple[float, float]], sign: float) -> tuple[float, float]:
        selected = side[:5]
        if len(selected) < 2:
            return 0.0, 0.0
        distances = [sign * (px - mid) / mid * 1e4 for px, _ in selected]
        cumulative: list[float] = []
        total = 0.0
        for _, qty in selected:
            total += qty
            cumulative.append(total)
        slope = _safe_div(cumulative[-1] - cumulative[0], distances[-1] - distances[0])
        convexity = (
            cumulative[-1] - 2.0 * cumulative[len(cumulative) // 2] + cumulative[0]
        )
        return slope, _safe_div(convexity, cumulative[-1])

    bid_slope, bid_convexity = shape(bids, -1.0)
    ask_slope, ask_convexity = shape(asks, 1.0)
    return {
        "mid": mid,
        "spread_bps": spread_bps,
        "bid_qty_l1": bq,
        "ask_qty_l1": aq,
        "l1_imbalance": l1_imbalance,
        "l3_imbalance": l3_imbalance,
        "l5_imbalance": l5_imbalance,
        "micro_dev_bps": micro_dev_bps,
        "depth_slope_diff": bid_slope - ask_slope,
        "depth_convexity_diff": bid_convexity - ask_convexity,
    }


class OrderflowTracker:
    """Stateful causal feature tracker suitable for collector and shadow use."""

    def __init__(
        self,
        config: OrderflowConfig | None = None,
        model: LinearToxicityModel | None = None,
    ) -> None:
        self.config = config or OrderflowConfig.from_env()
        self.model = model
        if model is None and self.config.model_path:
            try:
                self.model = LinearToxicityModel.from_json(self.config.model_path)
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                self.model = None
        self._trades: deque[tuple[float, float, float]] = deque()
        self._mids: deque[tuple[float, float]] = deque()
        self._last_features: dict[str, float] = {}
        self._last_book_ts = 0.0
        self._prev_l1: tuple[float, float, float, float] | None = None

    def push_trade(self, ts: float, *, side: str, size: float) -> None:
        sign = 1.0 if str(side).lower().startswith("b") else -1.0
        self._trades.append((float(ts), sign, max(0.0, float(size))))
        self._trim(float(ts))

    def push_book(
        self,
        ts: float,
        bids: Iterable[Sequence[float] | Mapping[str, object]],
        asks: Iterable[Sequence[float] | Mapping[str, object]],
    ) -> Mapping[str, float]:
        now = float(ts)
        bid_levels = normalize_levels(bids, reverse=True)
        ask_levels = normalize_levels(asks, reverse=False)
        features = static_book_features(bid_levels, ask_levels)
        if not features:
            return self._last_features
        bid, bq = bid_levels[0]
        ask, aq = ask_levels[0]
        ofi = depletion = replenishment = churn = 0.0
        if self._prev_l1 is not None:
            pbid, pbq, pask, paq = self._prev_l1
            bid_flow = (bq if bid >= pbid else 0.0) - (pbq if bid <= pbid else 0.0)
            ask_flow = (aq if ask <= pask else 0.0) - (paq if ask >= pask else 0.0)
            ofi = bid_flow - ask_flow
            depletion = max(0.0, pbq - bq) + max(0.0, paq - aq)
            replenishment = max(0.0, bq - pbq) + max(0.0, aq - paq)
            churn = abs(bq - pbq) + abs(aq - paq)
        self._prev_l1 = (bid, bq, ask, aq)
        self._last_book_ts = now
        mid = float(features["mid"])
        self._mids.append((now, mid))
        self._trim(now)

        signed = sum(sign * size for _, sign, size in self._trades)
        volume = sum(size for _, _, size in self._trades)
        count_signed = sum(sign for _, sign, _ in self._trades)
        ages = [now - t for t, _, _ in self._trades if now >= t]
        intensity = len(self._trades) / max(self.config.trade_window_s, 1e-6)
        burst = (
            1.0 / max(sum(ages[: min(5, len(ages))]) / min(5, len(ages)), 1e-3)
            if ages
            else 0.0
        )
        returns = [
            math.log(self._mids[i][1] / self._mids[i - 1][1])
            for i in range(1, len(self._mids))
            if self._mids[i][1] > 0 and self._mids[i - 1][1] > 0
        ]
        rv_bps = math.sqrt(sum(x * x for x in returns)) * 1e4
        jump_bps = max((abs(x) for x in returns), default=0.0) * 1e4
        features.update(
            {
                "ofi_l1": ofi,
                "depletion_l1": depletion,
                "replenishment_l1": replenishment,
                "churn_l1": churn,
                "trade_imbalance": _safe_div(signed, volume),
                "trade_count_imbalance": _safe_div(count_signed, len(self._trades)),
                "trade_intensity": intensity,
                "sweep_velocity": burst,
                "rv_bps": rv_bps,
                "jump_bps": jump_bps,
            }
        )
        self._last_features = features
        return features

    def _trim(self, now: float) -> None:
        trade_cut = now - max(self.config.trade_window_s, 0.1)
        while self._trades and self._trades[0][0] < trade_cut:
            self._trades.popleft()
        mid_cut = now - max(self.config.rv_window_s, 0.1)
        while self._mids and self._mids[0][0] < mid_cut:
            self._mids.popleft()

    def evaluate(self, now: float | None = None) -> OrderflowDecision:
        ts = time.time() if now is None else float(now)
        stale = self._last_book_ts <= 0 or ts - self._last_book_ts > self.config.stale_after_s
        if not self.config.enabled:
            return OrderflowDecision(False, 0.0, 0.5, 0.0, False, False, stale, {}, "disabled")
        features = dict(self._last_features)
        features["stale_book"] = 1.0 if stale else 0.0
        if not features:
            return OrderflowDecision(True, 0.0, 0.5, 0.0, False, False, True, {}, "no_book")
        if self.model is None:
            score = (
                0.9 * features.get("trade_imbalance", 0.0)
                + 0.7 * features.get("l1_imbalance", 0.0)
                + 0.15 * features.get("micro_dev_bps", 0.0)
            )
        else:
            score = self.model.score(features)
        probability = 1.0 / (1.0 + math.exp(-abs(score)))
        active = probability >= self.config.widen_threshold
        pause = probability >= self.config.pause_threshold or stale
        widen = (
            self.config.max_widen_bps
            * max(0.0, probability - self.config.widen_threshold)
            / max(1e-9, 1.0 - self.config.widen_threshold)
            if active
            else 0.0
        )
        # Positive expected move is toxic to resting asks; negative to bids.
        return OrderflowDecision(
            True,
            score,
            probability,
            min(self.config.max_widen_bps, widen),
            pause and score < 0.0,
            pause and score > 0.0,
            stale,
            features,
            "pause" if pause else ("widen" if active else "clear"),
        )
