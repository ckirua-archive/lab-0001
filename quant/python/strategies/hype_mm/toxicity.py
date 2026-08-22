"""Short-horizon toxicity widen + one-side pause for HYPE paper MM (deribit pattern).

Behind HYPE_MM_TOXICITY=1 (default off). Uses mid jump + trade-side imbalance
over a short window to widen half-spread and optionally pause the toxic side.
"""

from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass
from typing import Deque

BP = 1e-4

DEFAULT_ENABLED = False
DEFAULT_WINDOW_S = 3.0
DEFAULT_JUMP_BPS = 3.0
DEFAULT_IMBALANCE = 0.55
DEFAULT_WIDEN_BPS = 2.5
DEFAULT_WIDEN_SCORE = 0.40
DEFAULT_NO_TRADE_SCORE = 0.75
DEFAULT_MIN_PRINTS = 3
DEFAULT_RET_WEIGHT = 0.40
DEFAULT_COUNT_WEIGHT = 0.30
DEFAULT_FLOW_WEIGHT = 0.30
DEFAULT_MAX_PRINTS = 256
DEFAULT_MAX_MIDS = 64
DEFAULT_ONE_SIDE_PAUSE = True


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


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


@dataclass(frozen=True)
class ToxicityConfig:
    enabled: bool = DEFAULT_ENABLED
    window_s: float = DEFAULT_WINDOW_S
    jump_bps: float = DEFAULT_JUMP_BPS
    imbalance: float = DEFAULT_IMBALANCE
    widen_bps: float = DEFAULT_WIDEN_BPS
    widen_score: float = DEFAULT_WIDEN_SCORE
    no_trade_score: float = DEFAULT_NO_TRADE_SCORE
    min_prints: int = DEFAULT_MIN_PRINTS
    ret_weight: float = DEFAULT_RET_WEIGHT
    count_weight: float = DEFAULT_COUNT_WEIGHT
    flow_weight: float = DEFAULT_FLOW_WEIGHT
    one_side_pause: bool = DEFAULT_ONE_SIDE_PAUSE

    @classmethod
    def from_env(cls) -> "ToxicityConfig":
        return cls(
            enabled=_env_bool("HYPE_MM_TOXICITY", DEFAULT_ENABLED),
            window_s=max(0.5, _env_float("HYPE_MM_TOXICITY_WINDOW_S", DEFAULT_WINDOW_S)),
            jump_bps=max(0.0, _env_float("HYPE_MM_TOXICITY_JUMP_BPS", DEFAULT_JUMP_BPS)),
            imbalance=max(
                0.0, min(1.0, _env_float("HYPE_MM_TOXICITY_IMBALANCE", DEFAULT_IMBALANCE))
            ),
            widen_bps=max(0.0, _env_float("HYPE_MM_TOXICITY_WIDEN_BPS", DEFAULT_WIDEN_BPS)),
            widen_score=max(
                0.0, _env_float("HYPE_MM_TOXICITY_WIDEN_SCORE", DEFAULT_WIDEN_SCORE)
            ),
            no_trade_score=max(
                0.0, _env_float("HYPE_MM_TOXICITY_NO_TRADE_SCORE", DEFAULT_NO_TRADE_SCORE)
            ),
            min_prints=max(1, _env_int("HYPE_MM_TOXICITY_MIN_PRINTS", DEFAULT_MIN_PRINTS)),
            one_side_pause=_env_bool("HYPE_MM_TOXICITY_ONE_SIDE", DEFAULT_ONE_SIDE_PAUSE),
        )


@dataclass
class ToxicityDecision:
    score: float
    widen_bps: float
    toxic: bool
    no_trade_bid: bool = False
    no_trade_ask: bool = False
    reason: str = ""


class ToxicityTracker:
    """Online mid + aggressor print buffer for paper ticks."""

    def __init__(self, cfg: ToxicityConfig) -> None:
        self.cfg = cfg
        self._mids: Deque[tuple[float, float]] = deque(maxlen=DEFAULT_MAX_MIDS)
        self._prints: Deque[tuple[float, str, float]] = deque(maxlen=DEFAULT_MAX_PRINTS)

    def push_mid(self, ts: float, mid: float) -> None:
        if math.isfinite(mid) and mid > 0:
            self._mids.append((ts, mid))

    def push_print(self, ts: float, side: str, size: float) -> None:
        s = str(side).lower()
        if s in ("buy", "sell") and math.isfinite(size) and size > 0:
            self._prints.append((ts, s, float(size)))

    def evaluate(self, now: float) -> ToxicityDecision:
        cfg = self.cfg
        if not cfg.enabled:
            return ToxicityDecision(score=0.0, widen_bps=0.0, toxic=False, reason="disabled")
        lo = now - cfg.window_s
        mids = [(t, m) for t, m in self._mids if t >= lo]
        prints = [(t, s, z) for t, s, z in self._prints if t >= lo]
        if len(mids) < 2:
            return ToxicityDecision(score=0.0, widen_bps=0.0, toxic=False, reason="thin_mids")

        ret_bps = (mids[-1][1] - mids[0][1]) / mids[0][1] / BP
        if len(prints) >= cfg.min_prints:
            n_buy = sum(1 for _, s, _ in prints if s == "buy")
            n_sell = sum(1 for _, s, _ in prints if s == "sell")
            n = n_buy + n_sell
            count_imb = (n_buy - n_sell) / n if n else 0.0
            flow = sum(z if s == "buy" else -z for _, s, z in prints)
            flow_n = flow / (sum(z for _, _, z in prints) + 1e-12)
            score = (
                cfg.ret_weight * math.tanh(ret_bps / max(cfg.jump_bps, 1e-6))
                + cfg.count_weight * count_imb
                + cfg.flow_weight * flow_n
            )
            toxic = abs(score) >= cfg.widen_score or abs(ret_bps) >= cfg.jump_bps
            if abs(count_imb) >= cfg.imbalance and abs(ret_bps) >= 0.5 * cfg.jump_bps:
                toxic = True
        else:
            score = math.tanh(ret_bps / max(cfg.jump_bps, 1e-6))
            toxic = abs(ret_bps) >= cfg.jump_bps
        widen = float(cfg.widen_bps) if toxic else 0.0
        no_bid = False
        no_ask = False
        reason = "toxicity_widen" if toxic else "ok"
        if cfg.one_side_pause and toxic and abs(score) >= cfg.widen_score:
            if score > 0.0 or ret_bps > 0.0:
                no_ask = True
                reason = "toxicity_no_trade_ask"
            elif score < 0.0 or ret_bps < 0.0:
                no_bid = True
                reason = "toxicity_no_trade_bid"
            if abs(score) >= cfg.no_trade_score:
                reason = reason + "_hard"
            elif widen <= 0.0 and cfg.widen_bps > 0.0:
                widen = cfg.widen_bps * 0.25
        return ToxicityDecision(
            score=float(score),
            widen_bps=float(widen),
            toxic=toxic,
            no_trade_bid=no_bid,
            no_trade_ask=no_ask,
            reason=reason,
        )


def apply_toxicity_widen(half_bps: float, decision: ToxicityDecision) -> float:
    return max(0.0, float(half_bps) + float(decision.widen_bps))
