"""Short-horizon toxicity side-filter from trade prints and mid jumps.

Steals the AR quote-side filter idea from
``auto-research/lab/vol-forecast/experiments/mm_information.py``
(``quote_filter_scan`` / ridge gate): combine ``ret_1``, trade-count
imbalance, and signed flow into a signed linear score, then suppress the
predicted-toxic quote side when ``|pred|`` clears a confidence gate.

Wired behind ``DERIBIT_MM_TOXICITY=1`` (default **off**). Pure helpers —
Agent E / ``engine._toxicity_adjust`` apply ``ToxicityDecision``.

Typical call site::

    cfg = ToxicityConfig.from_env()
    decision = evaluate_toxicity(prints, mids, now=ts, config=cfg)
    half = apply_toxicity_widen(half_spread, decision)
    if decision.no_trade_bid:
        intent.bids.clear()
    if decision.no_trade_ask:
        intent.asks.clear()

No sklearn dependency: the "ridge-style" score is a fixed-weight linear
proxy of the AR compact feature set (``ret_1``, ``count_imbalance``,
``flow_1``). Online quantile gating uses a rolling ``|pred|`` buffer on
``ToxicityTracker``; batch ``evaluate_toxicity`` falls back to an absolute
floor when no history is supplied.
"""

from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass
from typing import Deque, Iterable, Literal, Sequence

BP = 1e-4

# Env: DERIBIT_MM_TOXICITY=1 enables; remaining DERIBIT_MM_TOXICITY_* tune knobs.
DEFAULT_ENABLED = False
DEFAULT_WINDOW_S = 3.0
DEFAULT_JUMP_BPS = 2.0
DEFAULT_IMBALANCE = 0.55
DEFAULT_WIDEN_BPS = 2.0
DEFAULT_WIDEN_SCORE = 0.40
DEFAULT_NO_TRADE_SCORE = 0.75
DEFAULT_MIN_PRINTS = 3
# AR compact-set weights (ret_1 / count_imbalance / signed flow). Legacy
# jump/flow env aliases still accepted via from_env.
DEFAULT_RET_WEIGHT = 0.40
DEFAULT_COUNT_WEIGHT = 0.30
DEFAULT_FLOW_WEIGHT = 0.30
DEFAULT_JUMP_WEIGHT = DEFAULT_RET_WEIGHT  # alias
DEFAULT_GATE_QUANTILE = 0.50  # AR ridge_gate_q50 analogue
DEFAULT_GATE_ABS = 0.35  # |pred| floor when history is thin
DEFAULT_MAX_MID_SAMPLES = 64
DEFAULT_MAX_PRINTS = 256
DEFAULT_MAX_PRED_SAMPLES = 128

AggressorSide = Literal["buy", "sell"]
NoTradeSide = Literal["bid", "ask"]
GateMode = Literal["ar", "legacy"]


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


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name, "").strip()
    return raw if raw else default


def toxicity_enabled() -> bool:
    """``DERIBIT_MM_TOXICITY=1`` turns the gate on (default off)."""
    return _env_bool("DERIBIT_MM_TOXICITY", DEFAULT_ENABLED)


@dataclass(frozen=True)
class ToxicityConfig:
    """Env-driven thresholds for the short-horizon toxicity gate."""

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
    # Backward-compat aliases used by older tests / env knobs.
    jump_weight: float = DEFAULT_JUMP_WEIGHT
    gate_mode: GateMode = "ar"
    gate_quantile: float = DEFAULT_GATE_QUANTILE
    gate_abs: float = DEFAULT_GATE_ABS

    @classmethod
    def from_env(cls) -> ToxicityConfig:
        """Load ``DERIBIT_MM_TOXICITY`` / ``DERIBIT_MM_TOXICITY_*`` knobs."""
        # Prefer explicit AR weights; fall back to legacy JUMP/FLOW if set alone.
        rw = _env_float("DERIBIT_MM_TOXICITY_RET_WEIGHT", float("nan"))
        cw = _env_float("DERIBIT_MM_TOXICITY_COUNT_WEIGHT", float("nan"))
        fw = _env_float("DERIBIT_MM_TOXICITY_FLOW_WEIGHT", float("nan"))
        jw_legacy = _env_float("DERIBIT_MM_TOXICITY_JUMP_WEIGHT", float("nan"))
        if not math.isfinite(rw):
            rw = jw_legacy if math.isfinite(jw_legacy) else DEFAULT_RET_WEIGHT
        if not math.isfinite(cw):
            cw = DEFAULT_COUNT_WEIGHT
        if not math.isfinite(fw):
            fw = DEFAULT_FLOW_WEIGHT
        rw = max(0.0, float(rw))
        cw = max(0.0, float(cw))
        fw = max(0.0, float(fw))
        if rw + cw + fw <= 0.0:
            rw, cw, fw = DEFAULT_RET_WEIGHT, DEFAULT_COUNT_WEIGHT, DEFAULT_FLOW_WEIGHT

        mode_raw = _env_str("DERIBIT_MM_TOXICITY_GATE_MODE", "ar").lower()
        mode: GateMode = "legacy" if mode_raw in ("legacy", "score", "old") else "ar"

        return cls(
            enabled=toxicity_enabled(),
            window_s=max(0.05, _env_float("DERIBIT_MM_TOXICITY_WINDOW_S", DEFAULT_WINDOW_S)),
            jump_bps=max(1e-6, _env_float("DERIBIT_MM_TOXICITY_JUMP_BPS", DEFAULT_JUMP_BPS)),
            imbalance=min(
                1.0, max(0.0, _env_float("DERIBIT_MM_TOXICITY_IMBALANCE", DEFAULT_IMBALANCE))
            ),
            widen_bps=max(0.0, _env_float("DERIBIT_MM_TOXICITY_WIDEN_BPS", DEFAULT_WIDEN_BPS)),
            widen_score=max(
                0.0, _env_float("DERIBIT_MM_TOXICITY_WIDEN_SCORE", DEFAULT_WIDEN_SCORE)
            ),
            no_trade_score=max(
                0.0, _env_float("DERIBIT_MM_TOXICITY_NO_TRADE_SCORE", DEFAULT_NO_TRADE_SCORE)
            ),
            min_prints=max(1, _env_int("DERIBIT_MM_TOXICITY_MIN_PRINTS", DEFAULT_MIN_PRINTS)),
            ret_weight=rw,
            count_weight=cw,
            flow_weight=fw,
            jump_weight=rw,
            gate_mode=mode,
            gate_quantile=min(
                0.99,
                max(0.0, _env_float("DERIBIT_MM_TOXICITY_GATE_QUANTILE", DEFAULT_GATE_QUANTILE)),
            ),
            gate_abs=max(0.0, _env_float("DERIBIT_MM_TOXICITY_GATE_ABS", DEFAULT_GATE_ABS)),
        )


@dataclass(frozen=True)
class TradePrint:
    """One aggressor print (synthetic or venue tape).

    ``side`` is the **aggressor** side: ``buy`` lifted the ask, ``sell`` hit
    the bid. ``size`` is positive notional in BTC (or any consistent unit).
    ``ts`` is seconds (monotonic or wall — caller must be consistent).
    """

    ts: float
    price: float
    size: float
    side: AggressorSide


@dataclass(frozen=True)
class MidSample:
    """Book mid observation at ``ts`` (same clock as ``TradePrint.ts``)."""

    ts: float
    mid: float


@dataclass(frozen=True)
class ToxicityFeatures:
    """AR-style window features used by the linear score."""

    ret_1_bps: float
    count_imbalance: float
    signed_flow: float
    n_prints: int
    buy_count: int
    sell_count: int


@dataclass(frozen=True)
class ToxicityDecision:
    """Recommendation for Agent E: widen half-spread and/or one-side pause."""

    score: float
    widen_half_spread_bps: float
    no_trade_bid: bool
    no_trade_ask: bool
    signed_imbalance: float
    mid_jump_bps: float
    reason: str = ""
    ret_1_bps: float = 0.0
    count_imbalance: float = 0.0
    pred: float = 0.0
    gate_threshold: float = 0.0

    @property
    def no_trade_side(self) -> NoTradeSide | None:
        if self.no_trade_bid and not self.no_trade_ask:
            return "bid"
        if self.no_trade_ask and not self.no_trade_bid:
            return "ask"
        return None


_NEUTRAL = ToxicityDecision(
    score=0.0,
    widen_half_spread_bps=0.0,
    no_trade_bid=False,
    no_trade_ask=False,
    signed_imbalance=0.0,
    mid_jump_bps=0.0,
    reason="disabled",
)


def _normalize_side(side: str) -> AggressorSide | None:
    s = str(side).strip().lower()
    if s in ("buy", "b", "bid", "long"):
        return "buy"
    if s in ("sell", "s", "ask", "short", "offer"):
        return "sell"
    return None


def _signed_size(print_: TradePrint) -> float:
    sz = abs(float(print_.size))
    if not math.isfinite(sz) or sz <= 0.0:
        return 0.0
    return sz if print_.side == "buy" else -sz


def _window_slice(
    items: Sequence[TradePrint] | Sequence[MidSample],
    *,
    now: float,
    window_s: float,
) -> list:
    lo = float(now) - float(window_s)
    out = []
    for it in items:
        ts = float(it.ts)
        if ts > float(now) + 1e-12:
            continue
        if ts >= lo:
            out.append(it)
    return out


def mid_jump_bps(mids: Sequence[MidSample], *, now: float, window_s: float) -> float:
    """Signed mid change over the window in bps (last − first), or 0 if thin.

    AR ``ret_1`` analogue on the live mid tape (not bar-close log return).
    """
    samples = _window_slice(mids, now=now, window_s=window_s)
    if len(samples) < 2:
        return 0.0
    first = float(samples[0].mid)
    last = float(samples[-1].mid)
    if first <= 0.0 or last <= 0.0 or not math.isfinite(first) or not math.isfinite(last):
        return 0.0
    return (last / first - 1.0) / BP


def flow_imbalance(
    prints: Sequence[TradePrint],
    *,
    now: float,
    window_s: float,
) -> tuple[float, float, int]:
    """Return ``(signed_imbalance, total_size, n_prints)``.

    ``signed_imbalance`` ∈ [-1, 1] = signed_size / total_size (buy +, sell −).
    AR ``flow_1`` analogue (signed notional / total notional) on aggressor sizes.
    """
    windowed = _window_slice(prints, now=now, window_s=window_s)
    signed = 0.0
    total = 0.0
    n = 0
    for p in windowed:
        s = _signed_size(p)
        if s == 0.0:
            continue
        signed += s
        total += abs(s)
        n += 1
    if total <= 0.0:
        return 0.0, 0.0, n
    return signed / total, total, n


def count_imbalance(
    prints: Sequence[TradePrint],
    *,
    now: float,
    window_s: float,
) -> tuple[float, int, int, int]:
    """AR ``count_imbalance`` = (buy_n − sell_n) / n ∈ [-1, 1].

    Returns ``(imbalance, buy_count, sell_count, n_prints)``.
    """
    windowed = _window_slice(prints, now=now, window_s=window_s)
    buy_n = 0
    sell_n = 0
    for p in windowed:
        if _signed_size(p) == 0.0:
            continue
        if p.side == "buy":
            buy_n += 1
        else:
            sell_n += 1
    n = buy_n + sell_n
    if n <= 0:
        return 0.0, 0, 0, 0
    return (buy_n - sell_n) / float(n), buy_n, sell_n, n


def extract_features(
    prints: Sequence[TradePrint],
    mids: Sequence[MidSample],
    *,
    now: float,
    window_s: float,
) -> ToxicityFeatures:
    """Build the AR compact feature triple for the active window."""
    ret = mid_jump_bps(mids, now=now, window_s=window_s)
    c_imb, buy_n, sell_n, n = count_imbalance(prints, now=now, window_s=window_s)
    flow, _total, n_flow = flow_imbalance(prints, now=now, window_s=window_s)
    n_use = max(n, n_flow)
    return ToxicityFeatures(
        ret_1_bps=float(ret),
        count_imbalance=float(c_imb),
        signed_flow=float(flow),
        n_prints=int(n_use),
        buy_count=int(buy_n),
        sell_count=int(sell_n),
    )


def ridge_style_pred(features: ToxicityFeatures, config: ToxicityConfig) -> float:
    """Signed linear score ≈ AR ridge direction proxy (no sklearn).

    Positive → expected up-move → resting **asks** are toxic.
    Negative → expected down-move → resting **bids** are toxic.
    """
    ret_z = features.ret_1_bps / max(config.jump_bps, 1e-9)
    # Soft-clip so a single huge jump cannot dominate forever.
    ret_term = math.tanh(ret_z)
    w_sum = config.ret_weight + config.count_weight + config.flow_weight
    if w_sum <= 0.0:
        return 0.0
    pred = (
        config.ret_weight * ret_term
        + config.count_weight * features.count_imbalance
        + config.flow_weight * features.signed_flow
    ) / w_sum
    if not math.isfinite(pred):
        return 0.0
    return float(pred)


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    """Inclusive linear quantile on a pre-sorted ascending sequence."""
    if not sorted_vals:
        return float("nan")
    q = min(1.0, max(0.0, float(q)))
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def gate_threshold(
    abs_pred_history: Sequence[float] | None,
    *,
    config: ToxicityConfig,
) -> float:
    """Confidence threshold for AR side filter (quantile of ``|pred|``).

    Mirrors ``ridge_gate_qXX`` in ``mm_information.quote_filter_scan``: train-day
    ``|pred|`` quantile becomes the live gate. With thin / missing history, fall
    back to ``gate_abs``.
    """
    floor = max(0.0, float(config.gate_abs))
    hist = [float(x) for x in (abs_pred_history or ()) if math.isfinite(x) and x >= 0.0]
    if config.gate_quantile <= 0.0 or len(hist) < 8:
        return floor
    hist.sort()
    q = _quantile_sorted(hist, config.gate_quantile)
    if not math.isfinite(q):
        return floor
    return max(floor, float(q))


def toxicity_score(
    prints: Sequence[TradePrint],
    mids: Sequence[MidSample],
    *,
    now: float,
    config: ToxicityConfig | None = None,
) -> float:
    """Scalar ∈ [0, 1+] from AR features (continuation-boosted magnitude).

    Neutral / insufficient tape → ``0``. Does **not** consult ``enabled``;
    callers that must respect the flag should use ``evaluate_toxicity``.
    """
    cfg = config or ToxicityConfig()
    feats = extract_features(prints, mids, now=now, window_s=cfg.window_s)
    if feats.n_prints < cfg.min_prints and abs(feats.ret_1_bps) < cfg.jump_bps * 0.5:
        return 0.0

    pred = ridge_style_pred(feats, cfg)
    # Map |pred| ∈ [0,1] toward a score; soft-threshold vs imbalance floor.
    mag = abs(pred)
    if mag <= cfg.imbalance * 0.5:
        base = mag / max(cfg.imbalance * 0.5, 1e-9) * 0.45
    else:
        base = 0.45 + 0.55 * min(
            1.0, (mag - cfg.imbalance * 0.5) / max(1.0 - cfg.imbalance * 0.5, 1e-9)
        )

    # Continuation: ret and flow (or count) agree → more toxic for resting side.
    agree_flow = (
        feats.ret_1_bps != 0.0
        and feats.signed_flow != 0.0
        and math.copysign(1.0, feats.ret_1_bps) == math.copysign(1.0, feats.signed_flow)
    )
    agree_count = (
        feats.ret_1_bps != 0.0
        and feats.count_imbalance != 0.0
        and math.copysign(1.0, feats.ret_1_bps) == math.copysign(1.0, feats.count_imbalance)
    )
    if agree_flow or agree_count:
        base = min(1.5, base * 1.25)

    if not math.isfinite(base):
        return 0.0
    return float(max(0.0, base))


def evaluate_toxicity(
    prints: Sequence[TradePrint],
    mids: Sequence[MidSample],
    *,
    now: float,
    config: ToxicityConfig | None = None,
    abs_pred_history: Sequence[float] | None = None,
) -> ToxicityDecision:
    """Score tape and recommend widen / one-side ``no_trade``.

    When ``config.enabled`` is false, returns a neutral decision (Agent E can
    always call this and branch on ``enabled`` or on zero widen / flags).

    ``abs_pred_history`` (optional) supplies rolling ``|pred|`` samples for the
    AR quantile gate; ``ToxicityTracker`` fills this automatically.
    """
    cfg = config or ToxicityConfig.from_env()
    if not cfg.enabled:
        return _NEUTRAL

    feats = extract_features(prints, mids, now=now, window_s=cfg.window_s)
    pred = ridge_style_pred(feats, cfg)
    score = toxicity_score(prints, mids, now=now, config=cfg)
    thr = gate_threshold(abs_pred_history, config=cfg)

    widen = 0.0
    if score >= cfg.widen_score and cfg.widen_bps > 0.0:
        span = max(1e-9, 1.0 - cfg.widen_score)
        frac = min(1.0, max(0.0, (score - cfg.widen_score) / span))
        widen = cfg.widen_bps * frac

    no_bid = False
    no_ask = False
    reason = "ok"

    if cfg.gate_mode == "ar":
        # AR quote_filter: strong_up → pause asks; strong_down → pause bids.
        if feats.n_prints >= cfg.min_prints and thr > 0.0:
            if pred > thr and score >= cfg.widen_score:
                no_ask = True
                reason = "toxicity_no_trade_ask"
                if score < cfg.no_trade_score:
                    # High-confidence direction but below hard no-trade score:
                    # still pause the toxic side (AR gate), keep widen.
                    reason = "toxicity_gate_ask"
            elif pred < -thr and score >= cfg.widen_score:
                no_bid = True
                reason = "toxicity_no_trade_bid"
                if score < cfg.no_trade_score:
                    reason = "toxicity_gate_bid"
        if no_ask or no_bid:
            if score < cfg.no_trade_score and widen <= 0.0 and cfg.widen_bps > 0.0:
                # Ensure a pause always pairs with at least a token widen when
                # the hard no-trade score was not reached.
                widen = max(widen, cfg.widen_bps * 0.25)
        elif widen > 0.0:
            reason = "toxicity_widen"
        elif score > 0.0:
            reason = "toxicity_watch"
        elif feats.n_prints < cfg.min_prints:
            reason = "thin_tape"
    else:
        # Legacy continuation gate (pre-AR steal).
        jump = feats.ret_1_bps
        imb = feats.signed_flow
        n = feats.n_prints
        if score >= cfg.no_trade_score and n >= cfg.min_prints:
            if imb > 0.0 and jump >= 0.0:
                no_ask = True
                reason = "toxicity_no_trade_ask"
            elif imb < 0.0 and jump <= 0.0:
                no_bid = True
                reason = "toxicity_no_trade_bid"
            elif abs(jump) >= cfg.jump_bps:
                if jump > 0.0:
                    no_ask = True
                    reason = "toxicity_no_trade_ask_jump"
                else:
                    no_bid = True
                    reason = "toxicity_no_trade_bid_jump"
            else:
                reason = "toxicity_high_score"
        elif widen > 0.0:
            reason = "toxicity_widen"
        elif score > 0.0:
            reason = "toxicity_watch"
        elif n < cfg.min_prints:
            reason = "thin_tape"

    return ToxicityDecision(
        score=float(score),
        widen_half_spread_bps=float(widen),
        no_trade_bid=no_bid,
        no_trade_ask=no_ask,
        signed_imbalance=float(feats.signed_flow),
        mid_jump_bps=float(feats.ret_1_bps),
        reason=reason,
        ret_1_bps=float(feats.ret_1_bps),
        count_imbalance=float(feats.count_imbalance),
        pred=float(pred),
        gate_threshold=float(thr),
    )


def apply_toxicity_widen(half_spread: float, decision: ToxicityDecision) -> float:
    """Add ``decision.widen_half_spread_bps`` to an absolute half-spread."""
    hs = float(half_spread)
    if not math.isfinite(hs) or hs < 0.0:
        hs = 0.0
    add = float(decision.widen_half_spread_bps) * BP
    if not math.isfinite(add) or add <= 0.0:
        return hs
    return hs + add


def make_print(
    ts: float,
    price: float,
    size: float,
    side: str,
) -> TradePrint | None:
    """Build a ``TradePrint`` or ``None`` if side/size/price invalid."""
    agg = _normalize_side(side)
    if agg is None:
        return None
    px = float(price)
    sz = abs(float(size))
    if not math.isfinite(px) or px <= 0.0 or not math.isfinite(sz) or sz <= 0.0:
        return None
    return TradePrint(ts=float(ts), price=px, size=sz, side=agg)


class ToxicityTracker:
    """Online deque of prints + mids; ``evaluate(now)`` for Agent E.

    Same semantics as ``evaluate_toxicity`` on the retained window. Maintains a
    rolling ``|pred|`` buffer for the AR quantile gate. Safe to construct
    always; when ``config.enabled`` is false, ``evaluate`` is neutral.
    """

    def __init__(self, config: ToxicityConfig | None = None) -> None:
        self.config = config or ToxicityConfig.from_env()
        self._prints: Deque[TradePrint] = deque(maxlen=DEFAULT_MAX_PRINTS)
        self._mids: Deque[MidSample] = deque(maxlen=DEFAULT_MAX_MID_SAMPLES)
        self._abs_preds: Deque[float] = deque(maxlen=DEFAULT_MAX_PRED_SAMPLES)

    def clear(self) -> None:
        self._prints.clear()
        self._mids.clear()
        self._abs_preds.clear()

    def push_print(self, print_: TradePrint) -> None:
        if print_ is None:
            return
        if not math.isfinite(print_.ts) or not math.isfinite(print_.price):
            return
        self._prints.append(print_)

    def push_trade(
        self,
        ts: float,
        price: float,
        size: float,
        side: str,
    ) -> bool:
        p = make_print(ts, price, size, side)
        if p is None:
            return False
        self.push_print(p)
        return True

    def push_mid(self, ts: float, mid: float) -> None:
        m = float(mid)
        if not math.isfinite(m) or m <= 0.0 or not math.isfinite(ts):
            return
        self._mids.append(MidSample(ts=float(ts), mid=m))

    def evaluate(self, now: float | None = None) -> ToxicityDecision:
        if now is None:
            if self._mids:
                now = float(self._mids[-1].ts)
            elif self._prints:
                now = float(self._prints[-1].ts)
            else:
                return (
                    _NEUTRAL
                    if not self.config.enabled
                    else ToxicityDecision(
                        score=0.0,
                        widen_half_spread_bps=0.0,
                        no_trade_bid=False,
                        no_trade_ask=False,
                        signed_imbalance=0.0,
                        mid_jump_bps=0.0,
                        reason="empty",
                    )
                )
        self._trim(float(now))
        decision = evaluate_toxicity(
            list(self._prints),
            list(self._mids),
            now=float(now),
            config=self.config,
            abs_pred_history=list(self._abs_preds),
        )
        if self.config.enabled and math.isfinite(decision.pred):
            self._abs_preds.append(abs(float(decision.pred)))
        return decision

    def _trim(self, now: float) -> None:
        lo = now - 2.0 * float(self.config.window_s)
        while self._prints and float(self._prints[0].ts) < lo:
            self._prints.popleft()
        while self._mids and float(self._mids[0].ts) < lo:
            self._mids.popleft()


def prints_from_dicts(rows: Iterable[dict]) -> list[TradePrint]:
    """Best-effort parse of venue / synthetic dict rows into ``TradePrint``s.

    Accepts keys: ``ts`` / ``timestamp`` / ``time``, ``price``,
    ``size`` / ``amount`` / ``amount_btc``, ``side`` / ``direction``.
    """
    out: list[TradePrint] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        ts_raw = row.get("ts", row.get("timestamp", row.get("time")))
        px_raw = row.get("price")
        sz_raw = row.get("size", row.get("amount_btc", row.get("amount")))
        side_raw = row.get("side", row.get("direction"))
        if ts_raw is None or px_raw is None or sz_raw is None or side_raw is None:
            continue
        try:
            p = make_print(float(ts_raw), float(px_raw), float(sz_raw), str(side_raw))
        except (TypeError, ValueError):
            continue
        if p is not None:
            out.append(p)
    return out
