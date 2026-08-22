"""Magnet-driven quote/inventory skew from salad-profile imbalance (research only)."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from kraken_mm.research.magnet_vwap import (
    BPS,
    MagnetState,
    VwapState,
    apply_magnet_lean,
    detect_magnet_levels,
    magnet_hit,
    magnet_target_px,
)
from kraken_mm.strategy.engine import QuoteLayer, tick_ceil, tick_floor

DEFAULT_LOOKBACK_S = 45.0 * 60.0
MTF_WINDOWS = {"15m": 15.0 * 60.0, "45m": 45.0 * 60.0, "4h": 4.0 * 3600.0, "24h": 24.0 * 3600.0}
MTF_WEIGHTS = {"15m": 0.15, "45m": 0.35, "4h": 0.30, "24h": 0.20}


@dataclass(frozen=True)
class MagnetSkewSignal:
    skew_bps: float = 0.0
    inv_target_frac: float = 0.0
    strength: float = 0.0
    dist_to_nearest_magnet_bps: float = 0.0
    magnet_below: bool = False
    magnet_above: bool = False
    vwap_gate: float = 1.0
    poc_shift_bps: float = 0.0
    trusted: bool = False


@dataclass
class MTFMagnetState:
    trusted: bool
    mid: float
    blended_skew_bps: float = 0.0
    long_tf_direction: float = 0.0
    poc_shift_bps: float = 0.0
    per_tf: dict[str, MagnetState] = field(default_factory=dict)
    forward_targets: dict[str, float | None] = field(default_factory=dict)


@dataclass
class PocTracker:
    _history: deque = field(default_factory=lambda: deque(maxlen=8))

    def push(self, ts: float, poc: float | None) -> float:
        if poc is None or poc <= 0:
            return 0.0
        shift_bps = 0.0
        if self._history:
            prev_ts, prev_poc = self._history[-1]
            dt = max(ts - prev_ts, 1.0)
            if prev_poc > 0:
                shift_bps = math.log(poc / prev_poc) * 1e4 / max(dt / 60.0, 0.5)
        self._history.append((ts, poc))
        return shift_bps


_poc_trackers: dict[str, PocTracker] = {}


def _nearest_magnet(mag: MagnetState, mid: float):
    best_px, best_dist, best_side = None, 1e9, ""
    for side, lvl in (("buy", mag.buy_magnet), ("sell", mag.sell_magnet)):
        if lvl is None:
            continue
        dist = abs(lvl.price - mid) / mid * 1e4
        if dist < best_dist:
            best_dist, best_px, best_side = dist, lvl.price, side
    return best_px, best_dist if best_px else 0.0, best_side


def compute_magnet_skew_signal(mag, *, mid, vwap=None, max_skew_bps=6.0, vwap_gate=False, poc_shift_bps=0.0):
    if not mag.trusted or mid <= 0:
        return MagnetSkewSignal()
    nearest_px, dist_bps, _ = _nearest_magnet(mag, mid)
    below = nearest_px is not None and nearest_px < mid
    above = nearest_px is not None and nearest_px > mid
    raw_skew = float(mag.skew_bps)
    if below and mag.buy_magnet:
        raw_skew += mag.buy_magnet.strength * 1.8
    if above and mag.sell_magnet:
        raw_skew -= mag.sell_magnet.strength * 1.8
    raw_skew += max(-2.0, min(2.0, poc_shift_bps * 0.25))
    strength = min(1.0, (abs(raw_skew) + abs(mag.skew_bps)) / 8.0)
    gate = 1.0
    if vwap_gate and vwap is not None:
        gate = max(0.15, 1.0 - 0.65 * vwap.var_rank) * max(0.2, 1.0 - abs(vwap.dist_bps) / 25.0)
    skew = max(-max_skew_bps, min(max_skew_bps, raw_skew * gate))
    inv_tgt = 0.0
    if below and mag.buy_magnet:
        inv_tgt += min(1.0, mag.buy_magnet.strength / 2.5)
    if above and mag.sell_magnet:
        inv_tgt -= min(1.0, mag.sell_magnet.strength / 2.5)
    inv_tgt = max(-1.0, min(1.0, inv_tgt))
    return MagnetSkewSignal(skew_bps=skew, inv_target_frac=inv_tgt, strength=strength,
        dist_to_nearest_magnet_bps=dist_bps, magnet_below=below, magnet_above=above,
        vwap_gate=gate, poc_shift_bps=poc_shift_bps, trusted=True)


def apply_magnet_quote_skew(layers, *, signal, mid, tick, max_skew_bps=6.0):
    if not signal.trusted or mid <= 0 or abs(signal.skew_bps) < 0.05:
        return layers
    lean = max(-max_skew_bps, min(max_skew_bps, signal.skew_bps))
    shift = mid * lean * BPS
    out = []
    for ly in layers:
        if lean > 0:
            new_px = min(ly.price - shift, ly.price) if ly.side == "buy" else ly.price
        else:
            new_px = max(ly.price + abs(shift), ly.price) if ly.side == "sell" else ly.price
        if tick:
            new_px = tick_floor(new_px, tick) if ly.side == "buy" else tick_ceil(new_px, tick)
        out.append(QuoteLayer(ly.side, float(new_px), ly.size, ly.layer, ly.reduce_only))
    return out


def apply_magnet_inventory_skew(layers, *, signal, pos, mid, tick, hard_pos, max_skew_bps=5.5):
    if not signal.trusted or mid <= 0 or hard_pos <= 0:
        return layers
    norm_pos = max(-1.0, min(1.0, pos / hard_pos))
    gap = signal.inv_target_frac - norm_pos
    if abs(gap) < 0.05:
        return layers
    inv_skew = max(-max_skew_bps, min(max_skew_bps, gap * max_skew_bps * 0.85))
    return apply_magnet_quote_skew(layers, signal=MagnetSkewSignal(skew_bps=inv_skew, trusted=True),
        mid=mid, tick=tick, max_skew_bps=max_skew_bps)


def apply_magnet_size_skew(layers, *, signal, max_asym=0.35):
    if not signal.trusted or abs(signal.inv_target_frac) < 0.08:
        return layers
    out = []
    for ly in layers:
        mult = 1.0
        t = signal.inv_target_frac
        if t > 0 and ly.side == "buy": mult = 1.0 + max_asym * abs(t)
        elif t > 0 and ly.side == "sell": mult = 1.0 - max_asym * 0.5 * abs(t)
        elif t < 0 and ly.side == "sell": mult = 1.0 + max_asym * abs(t)
        elif t < 0 and ly.side == "buy": mult = 1.0 - max_asym * 0.5 * abs(t)
        out.append(QuoteLayer(ly.side, ly.price, ly.size * max(0.2, mult), ly.layer, ly.reduce_only))
    return out


def detect_magnet_mtf(trades, *, mid, asof_ts, tick):
    from kraken_mm.strategy.atr_volume_profile import compute_volume_node_snapshot
    per_tf = {}
    weighted_skew = poc_shift = long_dir = 0.0
    any_trusted = False
    for label, lb in MTF_WINDOWS.items():
        mag = detect_magnet_levels(trades, mid=mid, asof_ts=asof_ts, tick=tick, lookback_s=lb)
        per_tf[label] = mag
        w = MTF_WEIGHTS.get(label, 0.25)
        if mag.trusted:
            any_trusted = True
            weighted_skew += mag.skew_bps * w
            if label in ("4h", "24h"):
                long_dir += mag.skew_bps * w / 0.5
            nodes = compute_volume_node_snapshot(trades, mid=mid, asof_ts=asof_ts, lookback_s=lb, tick_size=tick, min_trades=15)
            if nodes.trusted and nodes.poc:
                poc_shift += _poc_trackers.setdefault(label, PocTracker()).push(asof_ts, nodes.poc) * w
    blended = max(-8.0, min(8.0, weighted_skew + poc_shift * 0.3))
    long_dir = max(-1.0, min(1.0, long_dir / 6.0))
    fwd = {}
    ref = per_tf.get("45m")
    if ref and ref.trusted:
        if ref.buy_magnet: fwd["buy"] = ref.buy_magnet.price
        if ref.sell_magnet: fwd["sell"] = ref.sell_magnet.price
    return MTFMagnetState(trusted=any_trusted, mid=mid, blended_skew_bps=blended, long_tf_direction=long_dir,
        poc_shift_bps=poc_shift, per_tf=per_tf, forward_targets=fwd)


def mtf_to_skew_signal(mtf, *, vwap=None, vwap_gate=False):
    ref = mtf.per_tf.get("45m") or next((m for m in mtf.per_tf.values() if m.trusted), None)
    if ref is None:
        ref = MagnetState(trusted=False, mid=mtf.mid)
    base = compute_magnet_skew_signal(ref, mid=mtf.mid, vwap=vwap, max_skew_bps=7.0, vwap_gate=vwap_gate, poc_shift_bps=mtf.poc_shift_bps)
    if not mtf.trusted:
        return MagnetSkewSignal()
    skew = max(-7.0, min(7.0, mtf.blended_skew_bps * (base.vwap_gate if vwap_gate else 1.0)))
    inv_tgt = max(-1.0, min(1.0, mtf.long_tf_direction * 0.7 + base.inv_target_frac * 0.3))
    return MagnetSkewSignal(skew_bps=skew, inv_target_frac=inv_tgt, strength=base.strength,
        dist_to_nearest_magnet_bps=base.dist_to_nearest_magnet_bps, magnet_below=base.magnet_below,
        magnet_above=base.magnet_above, vwap_gate=base.vwap_gate, poc_shift_bps=mtf.poc_shift_bps, trusted=True)


def inventory_on_magnet_side(pos, mag, *, mid):
    if mid <= 0: return None
    below = mag.buy_magnet and mag.buy_magnet.price < mid
    above = mag.sell_magnet and mag.sell_magnet.price > mid
    if below and pos > 0: return True
    if above and pos < 0: return True
    if (below or above) and abs(pos) < 1e-12: return None
    if below and pos <= 0: return False
    if above and pos >= 0: return False
    return None


def forward_magnet_reached(fill_px, fill_side, prices, trade_ts, fill_ts, mag, *, mid, horizon_s, tol_bps=10.0):
    import bisect
    if not mag.trusted or mid <= 0: return False
    tgt = magnet_target_px(mag, fill_side)
    if tgt is None: return False
    i0 = bisect.bisect_left(trade_ts, fill_ts)
    i1 = bisect.bisect_left(trade_ts, fill_ts + horizon_s)
    for px in prices[i0:i1]:
        if abs(px - tgt) / mid * 1e4 <= tol_bps:
            return True
    return False
