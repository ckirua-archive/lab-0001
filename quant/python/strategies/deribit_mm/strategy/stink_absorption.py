"""Causal sweep/absorption outer quotes for Deribit MM.

The feature remains opt-in. LIVE is off unless ``DERIBIT_MM_STINK_ABSORPTION=1``
is explicitly set. All event gates consume observations strictly before their
decision timestamp.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping, Sequence

BP = 1e-4
DEFAULT_MIN_DEPTH_BPS = 2.0
DEFAULT_MAX_DEPTH_BPS = 18.0
DEFAULT_LOOKBACK_S = 900.0
DEFAULT_ABSORB_LOOKBACK_S = 30.0
DEFAULT_BIN_BPS = 2.0


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)).strip())
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(float(os.environ.get(name, str(default)).strip()))
    except ValueError:
        return default


def stink_absorption_enabled() -> bool:
    return _env_bool("DERIBIT_MM_STINK_ABSORPTION", False)


@dataclass(frozen=True)
class StinkConfig:
    enabled: bool = False
    mode: str = "sweep"  # sweep | composite | hvn | gap | wick
    min_depth_bps: float = DEFAULT_MIN_DEPTH_BPS
    max_depth_bps: float = DEFAULT_MAX_DEPTH_BPS
    lookback_s: float = DEFAULT_LOOKBACK_S
    max_data_age_s: float = 30.0
    min_trades: int = 30
    bin_bps: float = DEFAULT_BIN_BPS
    max_levels_per_side: int = 1
    hvn_quantile: float = 0.70
    liquid_edge_quantile: float = 0.50
    lvn_quantile: float = 0.20
    gap_min_bps: float = 3.0
    inside_ticks: int = 0
    min_ticks_outside_l0: int = 2
    size_mult: float = 1.0
    require_absorption: bool = True
    absorb_lookback_s: float = DEFAULT_ABSORB_LOOKBACK_S
    absorb_min_notional: float = 5_000.0  # Deribit future size is already USD.
    absorb_min_share: float = 0.60
    absorb_stall_bps: float = 3.0
    absorb_min_persistence: float = 0.50
    cancel_continuation_rv: float = 1.25
    max_dwell_s: float = 60.0
    wick_lookback: int = 60
    wick_weight: float = 0.0

    @classmethod
    def from_env(cls) -> StinkConfig:
        min_bps = max(0.1, _env_float("DERIBIT_MM_STINK_MIN_BPS", DEFAULT_MIN_DEPTH_BPS))
        max_bps = max(min_bps, _env_float("DERIBIT_MM_STINK_MAX_BPS", DEFAULT_MAX_DEPTH_BPS))
        mode = (os.environ.get("DERIBIT_MM_STINK_MODE", "sweep") or "sweep").strip().lower()
        if mode not in ("sweep", "composite", "hvn", "gap", "wick"):
            mode = "sweep"
        return cls(
            enabled=stink_absorption_enabled(),
            mode=mode,
            min_depth_bps=min_bps,
            max_depth_bps=max_bps,
            lookback_s=max(30.0, _env_float("DERIBIT_MM_STINK_LOOKBACK_S", DEFAULT_LOOKBACK_S)),
            max_data_age_s=max(2.0, _env_float("DERIBIT_MM_STINK_MAX_DATA_AGE_S", 30.0)),
            min_trades=max(8, _env_int("DERIBIT_MM_STINK_MIN_TRADES", 30)),
            bin_bps=max(0.5, _env_float("DERIBIT_MM_STINK_BIN_BPS", DEFAULT_BIN_BPS)),
            max_levels_per_side=max(1, min(2, _env_int("DERIBIT_MM_STINK_MAX_LEVELS", 1))),
            require_absorption=_env_bool("DERIBIT_MM_STINK_REQUIRE_ABSORPTION", True),
            absorb_lookback_s=max(5.0, _env_float("DERIBIT_MM_STINK_ABSORB_LOOKBACK_S", DEFAULT_ABSORB_LOOKBACK_S)),
            absorb_min_notional=max(0.0, _env_float("DERIBIT_MM_STINK_ABSORB_MIN_NOTIONAL", 5_000.0)),
            absorb_min_share=min(0.95, max(0.5, _env_float("DERIBIT_MM_STINK_ABSORB_MIN_SHARE", 0.60))),
            absorb_stall_bps=max(0.5, _env_float("DERIBIT_MM_STINK_ABSORB_STALL_BPS", 3.0)),
            absorb_min_persistence=min(1.0, max(0.0, _env_float("DERIBIT_MM_STINK_MIN_PERSISTENCE", 0.50))),
            cancel_continuation_rv=max(0.25, _env_float("DERIBIT_MM_STINK_CANCEL_RV", 1.25)),
            max_dwell_s=max(5.0, _env_float("DERIBIT_MM_STINK_MAX_DWELL_S", 60.0)),
            size_mult=max(0.25, _env_float("DERIBIT_MM_STINK_SIZE_MULT", 1.0)),
            min_ticks_outside_l0=max(1, _env_int("DERIBIT_MM_STINK_MIN_TICKS_OUTSIDE_L0", 2)),
        )


@dataclass(frozen=True)
class TradePoint:
    ts: float
    price: float
    size: float
    side: str = ""


@dataclass(frozen=True)
class CandleBar:
    ts: float
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class StinkLevel:
    side: str
    price: float
    kind: str
    distance_bps: float
    score: float
    absorption: bool
    source_ts: float


@dataclass(frozen=True)
class AbsorptionEvent:
    side: str
    price: float
    notional: float
    aggressor_share: float
    continuation_bps: float
    ts: float
    persistence: float = 1.0


@dataclass(frozen=True)
class SweepObservation:
    ts: float
    same_level_visible: bool
    replenished_size: float
    mid: float


@dataclass(frozen=True)
class SweepGate:
    asof_ts: float
    trusted: bool
    persistence: float
    replenish_ratio: float
    continuation_bps: float
    reason: str


@dataclass(frozen=True)
class StinkResult:
    asof_ts: float
    trusted: bool
    reason: str
    bids: tuple[StinkLevel, ...] = field(default_factory=tuple)
    asks: tuple[StinkLevel, ...] = field(default_factory=tuple)
    absorptions: tuple[AbsorptionEvent, ...] = field(default_factory=tuple)
    n_trades: int = 0


def _quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    xs = sorted(float(x) for x in values)
    pos = min(1.0, max(0.0, q)) * (len(xs) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] if lo == hi else xs[lo] * (hi - pos) + xs[hi] * (pos - lo)


def adaptive_depth_bounds(
    train_depth_bps: Sequence[float],
    *,
    tick_bps: float,
    lower_q: float = 0.10,
    upper_q: float = 0.90,
    hard_max_bps: float = 40.0,
) -> tuple[float, float]:
    """Learn wide-but-reachable clamps from training events only."""
    clean = [float(x) for x in train_depth_bps if math.isfinite(float(x)) and float(x) > 0]
    floor = max(2.0 * max(0.01, tick_bps), 0.5)
    if not clean:
        return floor, max(floor, min(hard_max_bps, DEFAULT_MAX_DEPTH_BPS))
    lo = max(floor, _quantile(clean, lower_q))
    hi = min(max(lo + 2.0 * tick_bps, _quantile(clean, upper_q)), hard_max_bps)
    return lo, max(lo, hi)


def causal_sweep_gate(
    observations: Sequence[SweepObservation],
    *,
    sweep_price: float,
    pre_mid: float,
    displayed_size: float,
    asof_ts: float,
    min_persistence: float = 0.5,
    min_replenish_ratio: float = 0.25,
    max_continuation_bps: float = 3.0,
    direction: int,
) -> SweepGate:
    """Confirm absorption using only observations strictly earlier than as-of."""
    seen = [x for x in observations if x.ts < asof_ts]
    if not seen or pre_mid <= 0:
        return SweepGate(asof_ts, False, 0.0, 0.0, math.inf, "insufficient_confirmation")
    persistence = sum(x.same_level_visible for x in seen) / len(seen)
    replenish = sum(max(0.0, x.replenished_size) for x in seen) / len(seen)
    ratio = replenish / max(1.0, displayed_size)
    if direction > 0:
        continuation = max(0.0, (max(x.mid for x in seen) - sweep_price) / pre_mid / BP)
    else:
        continuation = max(0.0, (sweep_price - min(x.mid for x in seen)) / pre_mid / BP)
    trusted = persistence >= min_persistence and ratio >= min_replenish_ratio and continuation <= max_continuation_bps
    reason = "ok" if trusted else ("continuation" if continuation > max_continuation_bps else "weak_replenishment")
    return SweepGate(asof_ts, trusted, persistence, ratio, continuation, reason)


def should_cancel_for_continuation(
    *,
    side: str,
    anchor_mid: float,
    current_mid: float,
    rv_bps: float,
    cfg: StinkConfig,
    filled: bool = False,
) -> bool:
    """Pull an unfilled outer on toxicity; never emit a crossing flatten."""
    if filled or anchor_mid <= 0:
        return False
    adverse = (anchor_mid - current_mid) / anchor_mid / BP if side == "buy" else (current_mid - anchor_mid) / anchor_mid / BP
    return adverse > cfg.cancel_continuation_rv * max(1.0, rv_bps)


def portfolio_size_multiplier(
    quality: float,
    *,
    side: str,
    portfolio_delta_btc: float,
    max_delta_btc: float,
    reduce_only: bool = False,
) -> float:
    """Quality sizing capped by portfolio room; RO closes are not suppressed."""
    base = min(1.0, max(0.25, float(quality)))
    if reduce_only:
        return base
    limit = max(1e-12, abs(max_delta_btc))
    room = limit - portfolio_delta_btc if side == "buy" else limit + portfolio_delta_btc
    return base * min(1.0, max(0.0, room / limit))


def _trade_point(raw: TradePoint | Mapping[str, Any] | Any) -> TradePoint | None:
    if isinstance(raw, TradePoint):
        point = raw
    else:
        get = raw.get if isinstance(raw, Mapping) else lambda key, default=None: getattr(raw, key, default)
        ts = get("ts", get("timestamp", get("ts_ms", None)))
        price = get("price", None)
        size = get("size", get("amount", get("volume", 0.0)))
        side = str(get("side", get("direction", "")) or "").lower()
        try:
            tsf = float(ts)
            if tsf > 1e12:
                tsf /= 1000.0
            point = TradePoint(tsf, float(price), abs(float(size)), side)
        except (AttributeError, KeyError, TypeError, ValueError):
            return None
    if not all(math.isfinite(x) for x in (point.ts, point.price, point.size)) or point.price <= 0 or point.size < 0:
        return None
    side = "buy" if point.side in ("buy", "bid", "b") else ("sell" if point.side in ("sell", "ask", "s") else "")
    return TradePoint(point.ts, point.price, point.size, side)


def clamp_depth_bps(bps: float, cfg: StinkConfig) -> float:
    return max(cfg.min_depth_bps, min(cfg.max_depth_bps, float(bps)))


def clamp_stink_price(
    *, side: str, raw_px: float, mid: float, tick: float, l0_px: float | None, cfg: StinkConfig
) -> float | None:
    if mid <= 0 or tick <= 0 or not math.isfinite(raw_px):
        return None
    distance = clamp_depth_bps(abs(raw_px - mid) / mid / BP, cfg)
    if side == "buy":
        px = mid * (1.0 - distance * BP)
        px = math.floor(px / tick) * tick
        if l0_px is not None:
            px = min(px, float(l0_px) - cfg.min_ticks_outside_l0 * tick)
    elif side == "sell":
        px = mid * (1.0 + distance * BP)
        px = math.ceil(px / tick) * tick
        if l0_px is not None:
            px = max(px, float(l0_px) + cfg.min_ticks_outside_l0 * tick)
    else:
        return None
    final_distance = abs(px - mid) / mid / BP
    if final_distance > cfg.max_depth_bps + tick / mid / BP + 1e-9:
        return None
    return px if px > 0 else None


def detect_absorptions(
    trades: Sequence[TradePoint], *, mid: float, asof_ts: float, cfg: StinkConfig
) -> tuple[AbsorptionEvent, ...]:
    """Detect causal stalled aggression pockets.

    Deribit inverse-future trade ``size`` is USD contract notional, so volume is
    summed directly rather than multiplied by price.
    """
    start = asof_ts - cfg.absorb_lookback_s
    window = sorted((x for x in trades if start <= x.ts < asof_ts), key=lambda x: x.ts)
    if len(window) < 8 or mid <= 0:
        return ()
    width = max(2.0 * 0.5, mid * cfg.bin_bps * BP)
    pockets: dict[int, list[TradePoint]] = {}
    for trade in window:
        pockets.setdefault(math.floor(trade.price / width), []).append(trade)
    events: list[AbsorptionEvent] = []
    for idx, points in pockets.items():
        notional = sum(x.size for x in points)
        if notional < cfg.absorb_min_notional:
            continue
        buy = sum(x.size for x in points if x.side == "buy")
        sell = sum(x.size for x in points if x.side == "sell")
        total = buy + sell
        if total <= 0:
            continue
        center = (idx + 0.5) * width
        end = points[-1].ts
        after = [x for x in window if x.ts > end]
        if center < mid and sell / total >= cfg.absorb_min_share:
            cont = max([0.0] + [(center - x.price) / mid / BP for x in after])
            if cont <= cfg.absorb_stall_bps:
                events.append(AbsorptionEvent("buy", center, notional, sell / total, cont, end))
        elif center > mid and buy / total >= cfg.absorb_min_share:
            cont = max([0.0] + [(x.price - center) / mid / BP for x in after])
            if cont <= cfg.absorb_stall_bps:
                events.append(AbsorptionEvent("sell", center, notional, buy / total, cont, end))
    chosen: dict[str, AbsorptionEvent] = {}
    for event in sorted(events, key=lambda x: (x.notional, x.ts), reverse=True):
        chosen.setdefault(event.side, event)
    return tuple(chosen.values())


def _profile_candidates(points: list[TradePoint], mid: float, cfg: StinkConfig) -> list[tuple[float, str, float]]:
    width = max(0.5, mid * cfg.bin_bps * BP)
    bins: dict[int, float] = {}
    for point in points:
        idx = math.floor(point.price / width)
        bins[idx] = bins.get(idx, 0.0) + point.size
    if not bins:
        return []
    volumes = list(bins.values())
    hvn_cut = _quantile(volumes, cfg.hvn_quantile)
    low_cut = _quantile(volumes, cfg.lvn_quantile)
    out = [((idx + 0.5) * width, "hvn", volume / max(volumes)) for idx, volume in bins.items() if volume >= hvn_cut]
    ordered = sorted(bins)
    for a, b in zip(ordered, ordered[1:]):
        gap = (b - a) * width / mid / BP
        if gap >= cfg.gap_min_bps and (bins[a] <= low_cut or bins[b] <= low_cut):
            out.append(((a + b + 1) * 0.5 * width, "gap", 0.5))
    return out


def _candle_candidates(
    candles: Sequence[CandleBar | Mapping[str, Any]], mid: float, cfg: StinkConfig
) -> list[tuple[float, str, float]]:
    out = []
    for raw in list(candles)[-cfg.wick_lookback :]:
        try:
            if isinstance(raw, Mapping):
                high, low = float(raw["high"]), float(raw["low"])
            else:
                high, low = float(raw.high), float(raw.low)
        except (TypeError, ValueError):
            continue
        if low < mid:
            out.append((low, "wick", 0.6))
        if high > mid:
            out.append((high, "wick", 0.6))
    return out


def compute_stink_levels(
    trades: Iterable[TradePoint | Mapping[str, Any] | Any],
    *,
    mid: float,
    asof_ts: float,
    tick_size: float = 0.5,
    config: StinkConfig | None = None,
    candles: Sequence[CandleBar | Mapping[str, Any]] | None = None,
    l0_bid: float | None = None,
    l0_ask: float | None = None,
) -> StinkResult:
    cfg = config or StinkConfig()
    if not cfg.enabled:
        return StinkResult(asof_ts, False, "disabled")
    if mid <= 0 or tick_size <= 0:
        return StinkResult(asof_ts, False, "invalid_market")
    start = asof_ts - cfg.lookback_s
    points = sorted(
        (p for p in (_trade_point(x) for x in trades) if p is not None and start <= p.ts < asof_ts),
        key=lambda x: x.ts,
    )
    absorptions = detect_absorptions(points, mid=mid, asof_ts=asof_ts, cfg=cfg)
    if len(points) < cfg.min_trades:
        return StinkResult(asof_ts, False, "insufficient_trades", absorptions=absorptions, n_trades=len(points))
    if asof_ts - points[-1].ts > cfg.max_data_age_s:
        return StinkResult(asof_ts, False, "stale_data", absorptions=absorptions, n_trades=len(points))
    if cfg.require_absorption and not absorptions:
        return StinkResult(asof_ts, False, "no_absorption", n_trades=len(points))
    candidates = _profile_candidates(points, mid, cfg)
    candles_c = _candle_candidates(candles or (), mid, cfg)
    if cfg.mode == "wick":
        candidates = candles_c
    elif cfg.mode == "hvn":
        candidates = [x for x in candidates if x[1] == "hvn"]
    elif cfg.mode == "gap":
        candidates = [x for x in candidates if x[1] == "gap"]
    elif cfg.mode == "composite":
        candidates += candles_c
    # Sweep mode anchors directly to confirmed absorption, not stale profile nodes.
    if cfg.mode == "sweep":
        candidates = [(x.price, "absorbed_sweep", min(1.0, x.aggressor_share)) for x in absorptions]
    levels: dict[str, list[StinkLevel]] = {"buy": [], "sell": []}
    for raw_px, kind, base_score in candidates:
        side = "buy" if raw_px < mid else "sell"
        if cfg.require_absorption and not any(x.side == side for x in absorptions):
            continue
        l0 = l0_bid if side == "buy" else l0_ask
        px = clamp_stink_price(side=side, raw_px=raw_px, mid=mid, tick=tick_size, l0_px=l0, cfg=cfg)
        if px is None:
            continue
        nearest = min((abs(raw_px - x.price) / mid / BP for x in absorptions if x.side == side), default=50.0)
        score = 0.6 * base_score + 0.4 * max(0.0, 1.0 - nearest / 20.0)
        levels[side].append(StinkLevel(side, px, kind, abs(px - mid) / mid / BP, score, nearest <= 20.0, points[-1].ts))
    for side in levels:
        levels[side].sort(key=lambda x: (-x.score, x.distance_bps))
        levels[side] = levels[side][: cfg.max_levels_per_side]
    if not levels["buy"] and not levels["sell"]:
        return StinkResult(asof_ts, False, "no_trustworthy_anchor", absorptions=absorptions, n_trades=len(points))
    return StinkResult(asof_ts, True, "ok", tuple(levels["buy"]), tuple(levels["sell"]), absorptions, len(points))


def stink_usd_amount(
    *, price: float, qty_btc: float, size_mult: float, min_usd: float = 10.0, contract_step: float = 10.0
) -> float:
    if price <= 0 or qty_btc <= 0:
        return 0.0
    step = contract_step if contract_step > 0 else 10.0
    amount = max(0.0, price * qty_btc * size_mult)
    return max(min_usd, round(amount / step) * step)


def apply_stink_to_intent(
    intent: Any,
    *,
    mid: float,
    tick: float,
    qty_btc: float,
    result: StinkResult,
    cfg: StinkConfig | None = None,
    min_usd: float = 10.0,
    contract_step: float = 10.0,
    keep_l0_only: bool = True,
) -> Any:
    conf = cfg or StinkConfig()
    if not conf.enabled or not result.trusted:
        return intent
    if keep_l0_only:
        intent.bids = [x for x in getattr(intent, "bids", ()) if int(getattr(x, "layer", 0)) == 0][:1]
        intent.asks = [x for x in getattr(intent, "asks", ()) if int(getattr(x, "layer", 0)) == 0][:1]
    from deribit_mm.strategy.engine import QuoteLayer

    for side, found in (("buy", result.bids), ("sell", result.asks)):
        target = intent.bids if side == "buy" else intent.asks
        l0 = target[0].price if target else None
        for level in found:
            px = clamp_stink_price(side=side, raw_px=level.price, mid=mid, tick=tick, l0_px=l0, cfg=conf)
            if px is None:
                continue
            ro = bool(getattr(target[0], "reduce_only", False)) if target else False
            quality_mult = 0.5 + 0.5 * min(1.0, max(0.0, level.score))
            amount = stink_usd_amount(
                price=px,
                qty_btc=qty_btc,
                size_mult=conf.size_mult * quality_mult,
                min_usd=min_usd,
                contract_step=contract_step,
            )
            if amount > 0:
                target.append(QuoteLayer(side, px, amount, len(target), reduce_only=ro))
                l0 = px
    if len(intent.bids) > 1 or len(intent.asks) > 1:
        base = str(getattr(intent, "reason", "") or "")
        if "stink" not in base:
            intent.reason = f"{base}+stink" if base else "stink"
    return intent


def with_absorption_gate(cfg: StinkConfig, require: bool) -> StinkConfig:
    return replace(cfg, require_absorption=require)
