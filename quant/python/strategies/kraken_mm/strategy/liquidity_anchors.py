"""Causal, default-off liquidity anchors for sparse outer Kraken quotes.

The module deliberately does not submit or amend orders.  It turns completed
PF_XBTUSD trades into side-specific price levels for an outer quoting layer.
If the input is stale or no trustworthy level exists, that side is omitted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class AnchorConfig:
    enabled: bool = False
    mode: str = "composite"  # hvn | gap | composite
    lookback_s: float = 6 * 3600.0
    max_data_age_s: float = 120.0
    min_trades: int = 120
    bin_bps: float = 5.0
    min_depth_bps: float = 20.0
    max_depth_bps: float = 300.0
    max_levels_per_side: int = 2
    hvn_quantile: float = 0.70
    liquid_edge_quantile: float = 0.50
    lvn_quantile: float = 0.20
    gap_min_bps: float = 12.0
    gap_max_age_s: float = 6 * 3600.0
    gap_post_trades: int = 24
    inside_ticks: int = 1
    fallback_bps: tuple[float, ...] = ()


@dataclass(frozen=True)
class TradePoint:
    ts: float
    price: float
    size: float
    side: str = ""


@dataclass(frozen=True)
class AnchorLevel:
    side: str
    price: float
    kind: str
    score: float
    distance_bps: float
    volume_percentile: float
    source_ts: float
    meaningful: bool = True


@dataclass(frozen=True)
class AnchorResult:
    asof_ts: float
    trusted: bool
    reason: str
    bids: tuple[AnchorLevel, ...] = field(default_factory=tuple)
    asks: tuple[AnchorLevel, ...] = field(default_factory=tuple)
    last_trade_ts: float | None = None
    n_trades: int = 0
    bin_size: float | None = None


@dataclass(frozen=True)
class _Candidate:
    price: float
    kind: str
    volume_percentile: float
    source_ts: float
    direction: str = ""


def _quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    xs = sorted(float(x) for x in values)
    pos = max(0.0, min(1.0, float(q))) * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    w = pos - lo
    return xs[lo] * (1.0 - w) + xs[hi] * w


def _percentile_rank(values: Sequence[float], x: float) -> float:
    if not values:
        return 0.0
    return sum(1 for v in values if v <= x) / len(values)


def _trade_point(raw: TradePoint | Mapping[str, Any] | Any) -> TradePoint | None:
    if isinstance(raw, TradePoint):
        point = raw
    else:
        get = raw.get if isinstance(raw, Mapping) else lambda k, d=None: getattr(raw, k, d)
        ts = get("ts", get("timestamp", get("ts_ms", None)))
        price = get("price", None)
        size = get("size", get("volume", 0.0))
        side = get("side", "")
        try:
            ts_f = float(ts)
            if ts_f > 1e12:
                ts_f /= 1000.0
            point = TradePoint(ts_f, float(price), abs(float(size)), str(side or "").lower())
        except (TypeError, ValueError):
            return None
    if not (
        math.isfinite(point.ts)
        and math.isfinite(point.price)
        and math.isfinite(point.size)
        and point.price > 0.0
        and point.size > 0.0
    ):
        return None
    return point


def _profile(
    trades: Sequence[TradePoint], mid: float, tick_size: float, bin_bps: float
) -> tuple[list[float], list[float], float]:
    bin_size = max(float(tick_size), float(mid) * float(bin_bps) * 1e-4)
    lo = math.floor(min(t.price for t in trades) / bin_size) * bin_size
    hi = math.ceil(max(t.price for t in trades) / bin_size) * bin_size
    n = max(1, int(round((hi - lo) / bin_size)) + 1)
    volume = [0.0] * n
    for t in trades:
        i = max(0, min(n - 1, int(math.floor((t.price - lo) / bin_size))))
        volume[i] += t.size
    # Light smoothing prevents one exact-price print from masquerading as a node.
    smooth = []
    for i in range(n):
        left = volume[i - 1] if i else volume[i]
        right = volume[i + 1] if i + 1 < n else volume[i]
        smooth.append(0.25 * left + 0.5 * volume[i] + 0.25 * right)
    centers = [lo + (i + 0.5) * bin_size for i in range(n)]
    return centers, smooth, bin_size


def _hvn_candidates(
    centers: Sequence[float],
    volume: Sequence[float],
    bin_size: float,
    trades: Sequence[TradePoint],
    cfg: AnchorConfig,
) -> list[_Candidate]:
    if not centers:
        return []
    peak_cut = _quantile(volume, cfg.hvn_quantile)
    # Sparse exact-price tapes often have a median bin volume of zero.  A zero
    # edge threshold would merge distinct nodes across the empty gap.
    edge_cut = max(_quantile(volume, cfg.liquid_edge_quantile), peak_cut * 0.15, 1e-12)
    out: list[_Candidate] = []
    for i, vol in enumerate(volume):
        left = volume[i - 1] if i else -1.0
        right = volume[i + 1] if i + 1 < len(volume) else -1.0
        if vol < peak_cut or not (vol >= left and vol >= right):
            continue
        a = b = i
        while a > 0 and volume[a - 1] >= edge_cut:
            a -= 1
        while b + 1 < len(volume) and volume[b + 1] >= edge_cut:
            b += 1
        pct = _percentile_rank(volume, vol)
        # The market approaches a lower node from above and an upper node from below.
        out.append(_Candidate(centers[b] + 0.5 * bin_size, "hvn_edge_bid", pct, trades[-1].ts))
        out.append(_Candidate(centers[a] - 0.5 * bin_size, "hvn_edge_ask", pct, trades[-1].ts))
    return out


def _profile_gap_candidates(
    centers: Sequence[float],
    volume: Sequence[float],
    bin_size: float,
    trades: Sequence[TradePoint],
    cfg: AnchorConfig,
) -> list[_Candidate]:
    """Find thin runs and place on the liquid bin beyond, never in empty space."""
    if len(centers) < 3:
        return []
    thin = _quantile(volume, cfg.lvn_quantile)
    liquid = _quantile(volume, max(cfg.liquid_edge_quantile, 0.55))
    out: list[_Candidate] = []
    i = 1
    while i < len(volume) - 1:
        if volume[i] > thin:
            i += 1
            continue
        a = i
        while i + 1 < len(volume) - 1 and volume[i + 1] <= thin:
            i += 1
        b = i
        if volume[a - 1] >= liquid and volume[b + 1] >= liquid:
            out.append(
                _Candidate(
                    centers[a - 1] + 0.5 * bin_size,
                    "beyond_profile_gap_bid",
                    _percentile_rank(volume, volume[a - 1]),
                    trades[-1].ts,
                    "down",
                )
            )
            out.append(
                _Candidate(
                    centers[b + 1] - 0.5 * bin_size,
                    "beyond_profile_gap_ask",
                    _percentile_rank(volume, volume[b + 1]),
                    trades[-1].ts,
                    "up",
                )
            )
        i += 1
    return out


def _event_gap_candidates(
    trades: Sequence[TradePoint], cfg: AnchorConfig
) -> list[_Candidate]:
    out: list[_Candidate] = []
    n_post = max(1, int(cfg.gap_post_trades))
    for i in range(1, max(1, len(trades) - 2)):
        prev, cur = trades[i - 1], trades[i]
        jump_bps = abs(cur.price - prev.price) / prev.price * 1e4
        if jump_bps < cfg.gap_min_bps:
            continue
        post = trades[i : min(len(trades), i + n_post)]
        post_vol = sum(t.size for t in post)
        post_hvn = (
            sum(t.price * t.size for t in post) / post_vol if post_vol > 0.0 else cur.price
        )
        direction = "up" if cur.price > prev.price else "down"
        pct = 0.65
        # Preserve all three causal event references.  Side/depth filtering later
        # determines whether they are relevant at the current quote timestamp.
        out.extend(
            (
                _Candidate(prev.price, "pre_gap_close", pct, cur.ts, direction),
                _Candidate(cur.price, "gap_edge", pct, cur.ts, direction),
                _Candidate(post_hvn, "post_gap_hvn", 0.75, post[-1].ts, direction),
            )
        )
    return out


def _score(
    candidate: _Candidate,
    *,
    side: str,
    mid: float,
    asof_ts: float,
    cfg: AnchorConfig,
) -> float:
    distance = abs(candidate.price - mid) / mid * 1e4
    span = max(1.0, cfg.max_depth_bps - cfg.min_depth_bps)
    distance_score = 1.0 - min(1.0, (distance - cfg.min_depth_bps) / span)
    age_scale = max(1.0, min(cfg.lookback_s, cfg.gap_max_age_s))
    recency = math.exp(-max(0.0, asof_ts - candidate.source_ts) / age_scale)
    desired = "down" if side == "buy" else "up"
    direction = 1.0 if candidate.direction == desired else (0.5 if not candidate.direction else 0.0)
    kind_bonus = 1.0 if candidate.kind.startswith(("hvn", "beyond", "post_gap")) else 0.7
    return (
        0.35 * candidate.volume_percentile
        + 0.25 * distance_score
        + 0.20 * recency
        + 0.10 * direction
        + 0.10 * kind_bonus
    )


def _select_side(
    candidates: Iterable[_Candidate],
    *,
    side: str,
    mid: float,
    asof_ts: float,
    tick_size: float,
    cfg: AnchorConfig,
) -> tuple[AnchorLevel, ...]:
    valid: list[AnchorLevel] = []
    for c in candidates:
        if side == "buy" and ("_ask" in c.kind or c.price >= mid):
            continue
        if side == "sell" and ("_bid" in c.kind or c.price <= mid):
            continue
        distance = abs(c.price - mid) / mid * 1e4
        if not (cfg.min_depth_bps <= distance <= cfg.max_depth_bps):
            continue
        px = c.price
        inside = max(0, int(cfg.inside_ticks)) * float(tick_size)
        if c.kind.startswith("hvn"):
            px += -inside if side == "buy" else inside
        px = (
            math.floor(px / tick_size + 1e-12) * tick_size
            if side == "buy"
            else math.ceil(px / tick_size - 1e-12) * tick_size
        )
        valid.append(
            AnchorLevel(
                side=side,
                price=float(px),
                kind=c.kind,
                score=_score(c, side=side, mid=mid, asof_ts=asof_ts, cfg=cfg),
                distance_bps=distance,
                volume_percentile=c.volume_percentile,
                source_ts=c.source_ts,
                meaningful=c.volume_percentile >= cfg.liquid_edge_quantile,
            )
        )
    valid.sort(key=lambda x: (-x.score, x.distance_bps))
    selected: list[AnchorLevel] = []
    for level in valid:
        if any(abs(level.price - old.price) < tick_size * 1.5 for old in selected):
            continue
        selected.append(level)
        if len(selected) >= max(1, int(cfg.max_levels_per_side)):
            break
    return tuple(selected)


def compute_liquidity_anchors(
    trades: Iterable[TradePoint | Mapping[str, Any] | Any],
    *,
    mid: float,
    asof_ts: float,
    tick_size: float = 1.0,
    config: AnchorConfig | None = None,
) -> AnchorResult:
    """Return causal outer levels using trades strictly earlier than ``asof_ts``."""
    cfg = config or AnchorConfig()
    if not cfg.enabled:
        return AnchorResult(asof_ts, False, "disabled")
    if not math.isfinite(mid) or mid <= 0.0 or tick_size <= 0.0:
        return AnchorResult(asof_ts, False, "invalid_market")
    mode = cfg.mode.strip().lower()
    if mode not in {"hvn", "gap", "composite"}:
        return AnchorResult(asof_ts, False, "invalid_mode")

    start = float(asof_ts) - float(cfg.lookback_s)
    points = []
    for raw in trades:
        p = _trade_point(raw)
        if p is not None and start <= p.ts < float(asof_ts):
            points.append(p)
    points.sort(key=lambda p: p.ts)
    if len(points) < int(cfg.min_trades):
        return _fallback_or_empty(cfg, mid, asof_ts, tick_size, "insufficient_trades", points)
    last_ts = points[-1].ts
    if asof_ts - last_ts > cfg.max_data_age_s:
        return _fallback_or_empty(cfg, mid, asof_ts, tick_size, "stale_data", points)

    centers, volume, bin_size = _profile(points, mid, tick_size, cfg.bin_bps)
    hvn = _hvn_candidates(centers, volume, bin_size, points, cfg)
    gaps = _profile_gap_candidates(centers, volume, bin_size, points, cfg)
    gaps += _event_gap_candidates(points, cfg)
    candidates = hvn if mode == "hvn" else gaps if mode == "gap" else hvn + gaps
    bids = _select_side(
        candidates, side="buy", mid=mid, asof_ts=asof_ts, tick_size=tick_size, cfg=cfg
    )
    asks = _select_side(
        candidates, side="sell", mid=mid, asof_ts=asof_ts, tick_size=tick_size, cfg=cfg
    )
    if not bids and not asks:
        return _fallback_or_empty(cfg, mid, asof_ts, tick_size, "no_trustworthy_anchor", points)
    return AnchorResult(
        asof_ts=asof_ts,
        trusted=True,
        reason="ok",
        bids=bids,
        asks=asks,
        last_trade_ts=last_ts,
        n_trades=len(points),
        bin_size=bin_size,
    )


def _fallback_or_empty(
    cfg: AnchorConfig,
    mid: float,
    asof_ts: float,
    tick_size: float,
    reason: str,
    points: Sequence[TradePoint],
) -> AnchorResult:
    if not cfg.fallback_bps:
        return AnchorResult(
            asof_ts,
            False,
            reason,
            last_trade_ts=points[-1].ts if points else None,
            n_trades=len(points),
        )
    bids, asks = [], []
    for bps in cfg.fallback_bps[: max(1, cfg.max_levels_per_side)]:
        if bps <= 0:
            continue
        bid = math.floor(mid * (1.0 - bps * 1e-4) / tick_size) * tick_size
        ask = math.ceil(mid * (1.0 + bps * 1e-4) / tick_size) * tick_size
        bids.append(AnchorLevel("buy", bid, "configured_fallback", 0.0, bps, 0.0, asof_ts, False))
        asks.append(AnchorLevel("sell", ask, "configured_fallback", 0.0, bps, 0.0, asof_ts, False))
    return AnchorResult(
        asof_ts,
        False,
        f"{reason}_fallback",
        tuple(bids),
        tuple(asks),
        points[-1].ts if points else None,
        len(points),
    )
