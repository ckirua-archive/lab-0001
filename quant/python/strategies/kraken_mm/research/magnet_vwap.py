"""Volume-salad imbalance magnets + rolling VWAP inventory (research only)."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from kraken_mm.strategy.atr_volume_profile import (
    TradePrint,
    compute_imbalance_snapshot,
    compute_volume_node_snapshot,
    imbalance_profile_bins,
)
from kraken_mm.strategy.engine import QuoteLayer, tick_ceil, tick_floor
from kraken_mm.strategy.trend_fair import rolling_vwap

BPS = 1e-4
DEFAULT_PROFILE_LOOKBACK_S = 45.0 * 60.0
DEFAULT_VWAP_WINDOW_S = 30.0 * 60.0
DEFAULT_VWAP_VAR_WINDOW = 120


@dataclass(frozen=True)
class MagnetLevel:
    price: float
    strength: float
    imbalance: float
    side: str


@dataclass
class MagnetState:
    trusted: bool
    mid: float
    buy_magnet: MagnetLevel | None = None
    sell_magnet: MagnetLevel | None = None
    skew_bps: float = 0.0


@dataclass
class VwapState:
    vwap: float | None = None
    dist_bps: float = 0.0
    var_bps: float = 0.0
    var_rank: float = 0.5
    inventory_skew_bps: float = 0.0


@dataclass
class VwapTracker:
    window_s: float = DEFAULT_VWAP_WINDOW_S
    var_window: int = DEFAULT_VWAP_VAR_WINDOW
    _prints: deque = field(default_factory=deque)
    _dist_hist: deque = field(default_factory=deque)

    def on_mid(self, ts: float, mid: float, trades: list | None = None) -> VwapState:
        if trades:
            for t in trades:
                if t.ts <= ts:
                    self._prints.append((t.ts, t.price, t.size))
        while self._prints and self._prints[0][0] < ts - self.window_s - 60:
            self._prints.popleft()
        vwap = rolling_vwap(self._prints, now=ts, window_s=self.window_s)
        if vwap is None and mid > 0:
            vwap = mid
        dist = (mid - vwap) / vwap * 1e4 if vwap and vwap > 0 and mid > 0 else 0.0
        self._dist_hist.append(dist)
        while len(self._dist_hist) > self.var_window:
            self._dist_hist.popleft()
        var_bps = 0.0
        if len(self._dist_hist) >= 8:
            mu = sum(self._dist_hist) / len(self._dist_hist)
            var_bps = math.sqrt(sum((x - mu) ** 2 for x in self._dist_hist) / len(self._dist_hist))
        var_rank = min(1.0, max(0.0, (var_bps - 3.0) / 22.0))
        return VwapState(vwap=vwap, dist_bps=dist, var_bps=var_bps, var_rank=var_rank)


def detect_magnet_levels(trades, *, mid, asof_ts, tick, lookback_s=DEFAULT_PROFILE_LOOKBACK_S, min_strength=0.15, top_k=3):
    if mid <= 0:
        return MagnetState(trusted=False, mid=mid)
    nodes = compute_volume_node_snapshot(trades, mid=mid, asof_ts=asof_ts, lookback_s=lookback_s, tick_size=tick, min_trades=15)
    imb = compute_imbalance_snapshot(trades, mid=mid, asof_ts=asof_ts, lookback_s=lookback_s, tick_size=tick, min_trades=15, nodes=nodes)
    if not imb.trusted:
        return MagnetState(trusted=False, mid=mid)
    t0 = asof_ts - lookback_s
    pts = [t for t in trades if t0 <= t.ts < asof_ts]
    bins, _ = imbalance_profile_bins(pts, mid=mid, tick_size=tick)
    if not bins:
        return MagnetState(trusted=False, mid=mid)
    candidates = []
    for b in bins:
        tot = b.bid_vol + b.ask_vol
        if tot <= 1e-12:
            continue
        strength = abs(b.imbalance) * math.sqrt(tot)
        if strength < min_strength:
            continue
        if b.center < mid and b.imbalance > 0.08:
            candidates.append(MagnetLevel(b.center, strength, b.imbalance, "buy"))
        elif b.center > mid and b.imbalance < -0.08:
            candidates.append(MagnetLevel(b.center, strength, b.imbalance, "sell"))
    if imb.imb_bid_anchor and imb.imb_bid_anchor < mid:
        candidates.append(MagnetLevel(imb.imb_bid_anchor, 0.25 + abs(imb.imb_mid), imb.imb_mid, "buy"))
    if imb.imb_ask_anchor and imb.imb_ask_anchor > mid:
        candidates.append(MagnetLevel(imb.imb_ask_anchor, 0.25 + abs(imb.imb_mid), imb.imb_mid, "sell"))
    if nodes.trusted and nodes.poc:
        poc_imb = imb.imb_poc
        if nodes.poc < mid and poc_imb > 0.05:
            candidates.append(MagnetLevel(nodes.poc, 0.2 + abs(poc_imb), poc_imb, "buy"))
        elif nodes.poc > mid and poc_imb < -0.05:
            candidates.append(MagnetLevel(nodes.poc, 0.2 + abs(poc_imb), poc_imb, "sell"))
    buy_mags = sorted([c for c in candidates if c.side == "buy"], key=lambda m: -m.strength)[:top_k]
    sell_mags = sorted([c for c in candidates if c.side == "sell"], key=lambda m: -m.strength)[:top_k]
    buy_mag = buy_mags[0] if buy_mags else None
    sell_mag = sell_mags[0] if sell_mags else None
    skew = 0.0
    if buy_mag and sell_mag:
        skew = (buy_mag.strength - sell_mag.strength) * 2.0
    elif buy_mag:
        skew = buy_mag.strength * 2.5
    elif sell_mag:
        skew = -sell_mag.strength * 2.5
    skew = max(-6.0, min(6.0, skew))
    return MagnetState(trusted=bool(buy_mag or sell_mag), mid=mid, buy_magnet=buy_mag, sell_magnet=sell_mag, skew_bps=skew)


def magnet_target_px(mag: MagnetState, side: str):
    if side == "buy" and mag.buy_magnet:
        return mag.buy_magnet.price
    if side == "sell" and mag.sell_magnet:
        return mag.sell_magnet.price
    return None


def apply_magnet_lean(layers, *, mag, mid, tick, lean_bps=3.5, ride_with_flow=True, last_fill_side=None, block_toxic=True):
    if not mag.trusted or mid <= 0:
        return layers
    out = []
    for ly in layers:
        tgt = magnet_target_px(mag, ly.side)
        if tgt is None:
            out.append(ly)
            continue
        dist_bps = (ly.price - tgt) / mid * 1e4
        pull = min(lean_bps, abs(dist_bps) * 0.35)
        new_px = ly.price - pull * mid * BPS if dist_bps > 0 else ly.price + pull * mid * BPS
        if ride_with_flow and last_fill_side == ly.side:
            flow_shift = mid * lean_bps * 0.4 * BPS
            new_px += flow_shift if ly.side == "buy" else -flow_shift
        if block_toxic:
            if ly.side == "buy" and mag.sell_magnet and mag.sell_magnet.strength > 0.3:
                new_px -= mid * 1.5 * BPS
            if ly.side == "sell" and mag.buy_magnet and mag.buy_magnet.strength > 0.3:
                new_px += mid * 1.5 * BPS
        if tick:
            new_px = tick_floor(new_px, tick) if ly.side == "buy" else tick_ceil(new_px, tick)
        out.append(QuoteLayer(ly.side, float(new_px), ly.size, ly.layer, ly.reduce_only))
    return out


def compute_vwap_inventory_skew(*, pos, mid, vwap, max_skew_bps=5.0, var_adaptive=False):
    if vwap.vwap is None or mid <= 0:
        return 0.0
    fair_z = -vwap.dist_bps / max(vwap.var_bps, 4.0)
    inv_sign = 1.0 if pos > 0 else (-1.0 if pos < 0 else 0.0)
    inv_pull = -inv_sign * min(abs(pos), 1.0) * 2.0
    skew = 0.55 * fair_z + 0.45 * inv_pull
    strength = max_skew_bps * (1.0 - 0.55 * vwap.var_rank if var_adaptive else 1.0)
    return max(-max_skew_bps, min(max_skew_bps, skew * strength * 0.35))


def apply_vwap_skew(layers, *, skew_bps, mid, tick, width_pad_bps=0.0):
    if mid <= 0 or (abs(skew_bps) < 0.05 and width_pad_bps < 0.05):
        return layers
    shift = mid * skew_bps * BPS
    pad = mid * width_pad_bps * BPS
    out = []
    for ly in layers:
        new_px = ly.price + shift - (pad if ly.side == "buy" else -pad)
        if tick:
            new_px = tick_floor(new_px, tick) if ly.side == "buy" else tick_ceil(new_px, tick)
        out.append(QuoteLayer(ly.side, float(new_px), ly.size, ly.layer, ly.reduce_only))
    return out


def magnet_hit(fill_px, fill_side, mag, *, tol_bps=8.0, mid):
    if not mag.trusted or mid <= 0:
        return False
    tgt = magnet_target_px(mag, fill_side)
    if tgt is None:
        return False
    return abs(fill_px - tgt) / mid * 1e4 <= tol_bps
