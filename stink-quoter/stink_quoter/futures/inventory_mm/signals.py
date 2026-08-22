"""Inventory MM signal engine — tv_research ``generate_inventory_targets`` port.

Uses trade/book OFIF magnets (patterns from ``research/tv_ofif_mtf.py``) and optional
Binance toxicity skip. MVP symbols: ``PF_XBTUSD``, ``PF_ETHUSD``, ``PF_HYPEUSD``.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from stink_quoter.data.binance_vision import PF_TO_BINANCE_UM

log = logging.getLogger("stink_quoter.futures.inventory_mm.signals")

MVP_MM_PAIRS: tuple[str, ...] = ("PF_XBTUSD", "PF_ETHUSD", "PF_HYPEUSD")

# Retune winner ``basis15_tight`` (research/inventory_mm_kraken.py).
TIGHT_MAX_INVENTORY: dict[str, float] = {
    "PF_XBTUSD": 0.08,
    "PF_ETHUSD": 0.08,
    "PF_HYPEUSD": 0.04,
}

DEFAULT_INVENTORY_PARAMS: dict[str, float | int | str | bool] = {
    "max_inventory": 0.105469,
    "quote_size": 0.25,
    "inventory_skew_gamma": 5.0,
    "flow_quote_thresh": 0.05,
    "vol_quote_scale": 1.0,
    "use_ofif_quotes": False,
    "use_flow_quotes": True,
    "use_vol_widen": True,
    "require_mtf_below_poc": False,
    "require_mtf_in_value_area": False,
    "require_mtf_flow_align": True,
    "mtf_flow_thresh": 0.01,
    "require_mtf_ofif_align": False,
    "mtf_ofif_mode": "active",
    "use_mtf_ofif_quotes": True,
    "zone_touch_pct": 7.5e-05,
    "toxicity_skip": 0.75,
    "mtf_periods": "15,60",
}

ZONE_TOP = 1
ZONE_BOTTOM = 2


@dataclass(frozen=True, slots=True)
class OfifColumns:
    top_active: np.ndarray
    bottom_active: np.ndarray
    nearest_top_top: np.ndarray
    nearest_top_bottom: np.ndarray
    nearest_bottom_top: np.ndarray
    nearest_bottom_bottom: np.ndarray
    touch_top: np.ndarray
    touch_bottom: np.ndarray


@dataclass(frozen=True, slots=True)
class MtfSlice:
    """HTF feature slice aligned 1:1 to 1m bars."""

    period_m: int
    ofif_bottom_active: np.ndarray
    ofif_top_active: np.ndarray
    ofif_touch_bottom: np.ndarray
    ofif_touch_top: np.ndarray
    flow_ema: np.ndarray
    below_poc: np.ndarray
    in_value_area: np.ndarray


@dataclass
class InventoryFeatures:
    """Minimal feature bundle for inventory target generation."""

    n: int
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    vol_ratio: np.ndarray
    flow_ema: np.ndarray
    hma_slope_bps: np.ndarray
    vwap_dev_bps: np.ndarray
    ofif_nearest_bottom_top: np.ndarray
    ofif_nearest_bottom_bottom: np.ndarray
    ofif_nearest_top_top: np.ndarray
    ofif_nearest_top_bottom: np.ndarray
    ofif_bottom_active: np.ndarray
    ofif_top_active: np.ndarray
    ofif_touch_bottom: np.ndarray
    ofif_touch_top: np.ndarray
    taker_buy_ratio: np.ndarray
    vp_val_touch: np.ndarray
    vp_near_poc: np.ndarray
    vp_in_value_area: np.ndarray
    vp_below_poc: np.ndarray
    kc_band_ratio: np.ndarray
    mtf: dict[int, MtfSlice] = field(default_factory=dict)
    toxicity: np.ndarray | None = None
    basis_bps: np.ndarray | None = None


def pf_to_binance_um(pair: str) -> str:
    return PF_TO_BINANCE_UM.get(pair, pair.replace("PF_", "").replace("USD", "USDT"))


def merge_binance_tape_volumes(
    volume: np.ndarray,
    *,
    binance_buy: np.ndarray,
    binance_sell: np.ndarray,
    signed_notional_60: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge Binance UM tape into buy/sell arrays for ``build_features_from_ohlcv``.

    Bars with Binance aggressor volume use the tape; empty bars fall back to a
    50/50 Kraken split, or ``signed_notional_60`` when the toxicity snapshot is valid.
    """
    vol = np.asarray(volume, dtype=np.float64)
    buy = np.asarray(binance_buy, dtype=np.float64).copy()
    sell = np.asarray(binance_sell, dtype=np.float64).copy()
    n = int(vol.shape[0])
    if buy.shape[0] != n or sell.shape[0] != n:
        raise ValueError("binance buy/sell must match volume length")
    for i in range(n):
        if buy[i] + sell[i] > 0.0:
            continue
        tot = float(vol[i])
        if signed_notional_60 is not None and np.isfinite(signed_notional_60):
            sn = float(np.clip(signed_notional_60, -1.0, 1.0))
            buy[i] = tot * (1.0 + sn) / 2.0
            sell[i] = tot * (1.0 - sn) / 2.0
        else:
            buy[i] = tot * 0.5
            sell[i] = tot * 0.5
    return buy, sell


def compute_ofif_arrays(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    *,
    max_zones: int = 50,
) -> OfifColumns:
    """Port of tv_research ``compute_ofif_arrays`` (3-bar OHLC FVG zones)."""
    o = np.ascontiguousarray(open_, dtype=np.float64)
    h = np.ascontiguousarray(high, dtype=np.float64)
    l = np.ascontiguousarray(low, dtype=np.float64)
    c = np.ascontiguousarray(close, dtype=np.float64)
    n = int(o.shape[0])
    cap = max(int(max_zones), 1)

    top_active = np.zeros(n, dtype=np.int32)
    bottom_active = np.zeros(n, dtype=np.int32)
    nearest_top_top = np.full(n, np.nan, dtype=np.float64)
    nearest_top_bottom = np.full(n, np.nan, dtype=np.float64)
    nearest_bottom_top = np.full(n, np.nan, dtype=np.float64)
    nearest_bottom_bottom = np.full(n, np.nan, dtype=np.float64)
    touch_top = np.zeros(n, dtype=np.bool_)
    touch_bottom = np.zeros(n, dtype=np.bool_)

    z_kind = np.zeros(cap, dtype=np.int8)
    z_top = np.zeros(cap, dtype=np.float64)
    z_bottom = np.zeros(cap, dtype=np.float64)
    z_created = np.zeros(cap, dtype=np.int32)
    z_filled = np.zeros(cap, dtype=np.uint8)
    z_count = 0
    z_head = 0

    for i in range(n):
        if i >= 2:
            if l[i - 2] <= o[i - 1] and h[i] >= c[i - 1] and l[i - 2] > h[i]:
                if z_count < cap:
                    slot = (z_head + z_count) % cap
                    z_count += 1
                else:
                    slot = z_head
                    z_head = (z_head + 1) % cap
                z_kind[slot] = ZONE_TOP
                z_top[slot] = l[i - 2]
                z_bottom[slot] = h[i]
                z_created[slot] = i
                z_filled[slot] = 0
            if h[i - 2] >= o[i - 1] and l[i] <= c[i - 1] and l[i] > h[i - 2]:
                if z_count < cap:
                    slot = (z_head + z_count) % cap
                    z_count += 1
                else:
                    slot = z_head
                    z_head = (z_head + 1) % cap
                z_kind[slot] = ZONE_BOTTOM
                z_top[slot] = l[i]
                z_bottom[slot] = h[i - 2]
                z_created[slot] = i
                z_filled[slot] = 0

        n_top = 0
        n_bottom = 0
        best_top_bottom = math.inf
        best_top_top = math.nan
        best_top_bot = math.nan
        best_bottom_top = -math.inf
        best_bottom_top_v = math.nan
        best_bottom_bot = math.nan
        has_top_pick = False
        has_bottom_pick = False

        for j in range(z_count):
            slot = (z_head + j) % cap
            if z_filled[slot]:
                continue
            kind = int(z_kind[slot])
            zt = float(z_top[slot])
            zb = float(z_bottom[slot])
            if kind == ZONE_TOP:
                n_top += 1
                if zb < best_top_bottom:
                    best_top_bottom = zb
                    best_top_top = zt
                    best_top_bot = zb
                    has_top_pick = True
                if h[i] >= zb and l[i] <= zt:
                    z_filled[slot] = 1
                    touch_top[i] = True
            elif kind == ZONE_BOTTOM:
                n_bottom += 1
                if zt > best_bottom_top:
                    best_bottom_top = zt
                    best_bottom_top_v = zt
                    best_bottom_bot = zb
                    has_bottom_pick = True
                if l[i] <= zt and h[i] >= zb:
                    z_filled[slot] = 1
                    touch_bottom[i] = True

        top_active[i] = n_top
        bottom_active[i] = n_bottom
        if has_top_pick:
            nearest_top_top[i] = best_top_top
            nearest_top_bottom[i] = best_top_bot
        if has_bottom_pick:
            nearest_bottom_top[i] = best_bottom_top_v
            nearest_bottom_bottom[i] = best_bottom_bot

    return OfifColumns(
        top_active=top_active,
        bottom_active=bottom_active,
        nearest_top_top=nearest_top_top,
        nearest_top_bottom=nearest_top_bottom,
        nearest_bottom_top=nearest_bottom_top,
        nearest_bottom_bottom=nearest_bottom_bottom,
        touch_top=touch_top,
        touch_bottom=touch_bottom,
    )


def _ema(x: np.ndarray, span: int) -> np.ndarray:
    if x.size == 0:
        return x
    alpha = 2.0 / (float(span) + 1.0)
    out = np.empty_like(x, dtype=np.float64)
    out[0] = float(x[0])
    for i in range(1, x.size):
        out[i] = alpha * float(x[i]) + (1.0 - alpha) * out[i - 1]
    return out


def _wma(x: np.ndarray, period: int) -> np.ndarray:
    """Weighted moving average (linear weights, newest highest)."""
    n = int(x.size)
    p = max(int(period), 1)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    weights = np.arange(1, p + 1, dtype=np.float64)
    wsum = float(weights.sum())
    for i in range(n):
        start = max(0, i - p + 1)
        seg = x[start : i + 1]
        w = weights[-seg.size :]
        out[i] = float(np.dot(seg, w) / w.sum())
    return out


def _hma(x: np.ndarray, period: int) -> np.ndarray:
    """Hull moving average: WMA(2*WMA(n/2) - WMA(n), sqrt(n))."""
    p = max(int(period), 2)
    half = max(p // 2, 1)
    sqrt_p = max(int(round(math.sqrt(p))), 1)
    wma_half = _wma(x, half)
    wma_full = _wma(x, p)
    raw = 2.0 * wma_half - wma_full
    return _wma(raw, sqrt_p)


def _hma_slope_bps(x: np.ndarray, *, period: int = 20, lookback: int = 3) -> np.ndarray:
    """HMA slope in bps/bar over ``lookback`` bars (causal)."""
    hma = _hma(x, period)
    n = int(x.size)
    lb = max(int(lookback), 1)
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        j = max(0, i - lb)
        denom = float(hma[j])
        if not np.isfinite(denom) or abs(denom) < 1e-12:
            continue
        out[i] = (float(hma[i]) - denom) / denom * 1e4 / lb
    return out


def _rolling_vwap(
    close: np.ndarray,
    volume: np.ndarray,
    *,
    window: int = 60,
) -> np.ndarray:
    """Rolling VWAP on close×volume (causal)."""
    n = int(close.size)
    w = max(int(window), 1)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    pv = close * volume
    c_pv = np.cumsum(pv)
    c_v = np.cumsum(volume)
    for i in range(n):
        start = max(0, i - w + 1)
        sum_pv = c_pv[i] - (c_pv[start - 1] if start > 0 else 0.0)
        sum_v = c_v[i] - (c_v[start - 1] if start > 0 else 0.0)
        if sum_v > 0:
            out[i] = sum_pv / sum_v
    return out


def _vwap_dev_bps(close: np.ndarray, vwap: np.ndarray) -> np.ndarray:
    """Signed distance from rolling VWAP in bps."""
    out = np.zeros(close.shape[0], dtype=np.float64)
    good = np.isfinite(vwap) & (np.abs(vwap) > 1e-12)
    out[good] = (close[good] - vwap[good]) / vwap[good] * 1e4
    return out


def _near(price: np.ndarray, edge: np.ndarray, touch_pct: float) -> np.ndarray:
    tol = np.abs(price) * touch_pct
    return np.abs(price - edge) <= tol


def _touch_bottom(f: InventoryFeatures, touch_pct: float) -> np.ndarray:
    in_zone = f.low <= f.ofif_nearest_bottom_top
    near = (_near(f.low, f.ofif_nearest_bottom_top, touch_pct) & in_zone) | (
        _near(f.low, f.ofif_nearest_bottom_bottom, touch_pct) & in_zone
    )
    return near & (f.ofif_bottom_active > 0)


def _touch_top(f: InventoryFeatures, touch_pct: float) -> np.ndarray:
    in_zone = f.high >= f.ofif_nearest_top_bottom
    near = (_near(f.high, f.ofif_nearest_top_top, touch_pct) & in_zone) | (
        _near(f.high, f.ofif_nearest_top_bottom, touch_pct) & in_zone
    )
    return near & (f.ofif_top_active > 0)


def compute_zone_setups(
    features: InventoryFeatures,
    *,
    touch_pct: float = 7.5e-05,
) -> tuple[np.ndarray, np.ndarray]:
    long_setup = _touch_bottom(features, touch_pct)
    short_setup = _touch_top(features, touch_pct)
    long_setup &= features.vp_in_value_area
    long_setup &= features.vp_below_poc
    min_buy = 0.55
    long_setup &= features.taker_buy_ratio >= min_buy
    return long_setup, short_setup


def _mtf_ofif_support(sl: MtfSlice, i: int, mode: str) -> bool:
    if mode == "touch":
        return bool(sl.ofif_touch_bottom[i])
    return bool(sl.ofif_bottom_active[i])


def _mtf_ofif_resistance(sl: MtfSlice, i: int, mode: str) -> bool:
    if mode == "touch":
        return bool(sl.ofif_touch_top[i])
    return bool(sl.ofif_top_active[i])


def _mtf_bid_at(features: InventoryFeatures, i: int, ip: dict[str, Any]) -> bool:
    if not features.mtf:
        return True
    mtf_flow = float(ip.get("mtf_flow_thresh", 0.01))
    ofif_mode = str(ip.get("mtf_ofif_mode", "active"))
    for sl in features.mtf.values():
        if bool(ip.get("require_mtf_below_poc", False)) and not bool(sl.below_poc[i]):
            return False
        if bool(ip.get("require_mtf_in_value_area", False)) and not bool(sl.in_value_area[i]):
            return False
        if bool(ip.get("require_mtf_flow_align", False)) and float(sl.flow_ema[i]) < mtf_flow:
            return False
        if bool(ip.get("require_mtf_ofif_align", False)) and not _mtf_ofif_support(
            sl, i, ofif_mode
        ):
            return False
    return True


def _mtf_ask_at(features: InventoryFeatures, i: int, ip: dict[str, Any]) -> bool:
    if not features.mtf:
        return True
    mtf_flow = float(ip.get("mtf_flow_thresh", 0.01))
    ofif_mode = str(ip.get("mtf_ofif_mode", "active"))
    for sl in features.mtf.values():
        if bool(ip.get("require_mtf_below_poc", False)) and bool(sl.below_poc[i]):
            return False
        if bool(ip.get("require_mtf_flow_align", False)) and float(sl.flow_ema[i]) > -mtf_flow:
            return False
        if bool(ip.get("require_mtf_ofif_align", False)) and not _mtf_ofif_resistance(
            sl, i, ofif_mode
        ):
            return False
    return True


def generate_inventory_targets(
    features: InventoryFeatures,
    *,
    inventory_params: dict[str, float | int | str | bool] | None = None,
) -> np.ndarray:
    """Fractional inventory targets in [-max, +max] (tv_research port)."""
    ip = {**DEFAULT_INVENTORY_PARAMS, **(inventory_params or {})}
    max_inv = float(ip["max_inventory"])
    quote_size = float(ip["quote_size"])
    gamma = float(ip["inventory_skew_gamma"])
    flow_thresh = float(ip["flow_quote_thresh"])
    vol_scale = float(ip["vol_quote_scale"])
    use_ofif = bool(ip["use_ofif_quotes"])
    use_flow = bool(ip["use_flow_quotes"])
    use_vol_widen = bool(ip["use_vol_widen"])
    use_mtf_ofif = bool(ip.get("use_mtf_ofif_quotes", False))
    mtf_ofif_mode = str(ip.get("mtf_ofif_mode", "active"))
    touch_pct = float(ip.get("zone_touch_pct", 7.5e-05))
    tox_skip = float(ip.get("toxicity_skip", 0.75))
    basis_skip = float(ip.get("basis_skip_bps", 0.0))

    n = features.n
    targets = np.zeros(n, dtype=np.float64)
    inventory = 0.0
    long_setup, short_setup = compute_zone_setups(features, touch_pct=touch_pct)
    tox = features.toxicity if features.toxicity is not None else np.zeros(n)
    basis = features.basis_bps if features.basis_bps is not None else np.zeros(n)

    for i in range(n):
        if tox.size > i and np.isfinite(tox[i]) and tox[i] >= tox_skip:
            targets[i] = inventory
            continue
        if basis_skip > 0.0 and basis.size > i and np.isfinite(basis[i]) and abs(basis[i]) >= basis_skip:
            targets[i] = inventory
            continue

        vol_r = float(features.vol_ratio[i]) if np.isfinite(features.vol_ratio[i]) else 0.0
        flow = float(features.flow_ema[i]) if np.isfinite(features.flow_ema[i]) else 0.0
        vol_mult = 1.0 + vol_scale * vol_r if use_vol_widen else 1.0
        eff_gamma = gamma * vol_mult
        skew = -eff_gamma * inventory * vol_r * vol_r

        bid = ask = False
        if use_ofif:
            bid = bool(long_setup[i])
            ask = bool(short_setup[i])
        if use_mtf_ofif and features.mtf:
            for sl in features.mtf.values():
                if _mtf_ofif_support(sl, i, mtf_ofif_mode):
                    bid = True
                if _mtf_ofif_resistance(sl, i, mtf_ofif_mode):
                    ask = True
        if use_flow:
            bid = bid or flow >= flow_thresh
            ask = ask or flow <= -flow_thresh

        if bid and not _mtf_bid_at(features, i, ip):
            bid = False
        if ask and not _mtf_ask_at(features, i, ip):
            ask = False

        target = inventory + skew
        if bid and inventory < max_inv:
            target = min(max_inv, target + quote_size)
        if ask and inventory > -max_inv:
            target = max(-max_inv, target - quote_size)
        target = float(np.clip(target, -max_inv, max_inv))
        targets[i] = target
        inventory = target

    return targets


def build_features_from_ohlcv(
    *,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    buy_vol: np.ndarray | None = None,
    sell_vol: np.ndarray | None = None,
    mtf_ofif: dict[int, OfifColumns] | None = None,
    mtf_flow: dict[int, np.ndarray] | None = None,
    toxicity: np.ndarray | None = None,
    basis_bps: np.ndarray | None = None,
) -> InventoryFeatures:
    """Build ``InventoryFeatures`` from 1m OHLCV (+ optional MTF overlays)."""
    n = int(close.shape[0])
    if buy_vol is None or sell_vol is None:
        buy_vol = volume * 0.5
        sell_vol = volume * 0.5
    tot = np.maximum(buy_vol + sell_vol, 1e-12)
    flow = (buy_vol - sell_vol) / tot
    flow_ema = _ema(flow, 20)
    hma_slope_bps = _hma_slope_bps(close, period=20, lookback=3)
    rolling_vwap = _rolling_vwap(close, volume, window=60)
    vwap_dev_bps = _vwap_dev_bps(close, rolling_vwap)
    vol_med = np.median(volume[-min(n, 48) :]) if n else 1.0
    vol_ratio = volume / max(float(vol_med), 1e-12)
    ofif = compute_ofif_arrays(open_, high, low, close)
    taker_buy = buy_vol / tot

    mtf_slices: dict[int, MtfSlice] = {}
    if mtf_ofif:
        for period, oc in mtf_ofif.items():
            fl = mtf_flow.get(period) if mtf_flow else None
            if fl is None or fl.shape[0] != n:
                fl = flow_ema
            mtf_slices[period] = MtfSlice(
                period_m=period,
                ofif_bottom_active=oc.bottom_active.astype(np.int32),
                ofif_top_active=oc.top_active.astype(np.int32),
                ofif_touch_bottom=oc.touch_bottom,
                ofif_touch_top=oc.touch_top,
                flow_ema=fl,
                below_poc=np.ones(n, dtype=np.bool_),
                in_value_area=np.ones(n, dtype=np.bool_),
            )

    poc = float(np.median(close)) if n else 0.0
    below_poc = close <= poc
    return InventoryFeatures(
        n=n,
        high=high,
        low=low,
        close=close,
        vol_ratio=vol_ratio,
        flow_ema=flow_ema,
        hma_slope_bps=hma_slope_bps,
        vwap_dev_bps=vwap_dev_bps,
        ofif_nearest_bottom_top=ofif.nearest_bottom_top,
        ofif_nearest_bottom_bottom=ofif.nearest_bottom_bottom,
        ofif_nearest_top_top=ofif.nearest_top_top,
        ofif_nearest_top_bottom=ofif.nearest_top_bottom,
        ofif_bottom_active=ofif.bottom_active,
        ofif_top_active=ofif.top_active,
        ofif_touch_bottom=ofif.touch_bottom,
        ofif_touch_top=ofif.touch_top,
        taker_buy_ratio=taker_buy,
        vp_val_touch=np.zeros(n, dtype=np.bool_),
        vp_near_poc=np.abs(close - poc) / np.maximum(close, 1e-12) < 0.002,
        vp_in_value_area=np.ones(n, dtype=np.bool_),
        vp_below_poc=below_poc,
        kc_band_ratio=np.zeros(n),
        mtf=mtf_slices,
        toxicity=toxicity,
        basis_bps=basis_bps,
    )


@dataclass
class InventorySignalEngine:
    """Online target generator from Binance UM + Kraken mids (1m bar cadence)."""

    pairs: list[str]
    inventory_params: dict[str, float | int | str | bool] | None = None
    pair_max_inventory: dict[str, float] | None = None
    target_hysteresis_bars: int = 2
    _basis_ewma: dict[str, float] = field(default_factory=dict)
    _last_targets: dict[str, float] = field(default_factory=dict)
    _flip_streak: dict[str, tuple[float, int]] = field(default_factory=dict)

    def update_basis(self, pair: str, kraken_mid: float, binance_mid: float, *, alpha: float = 0.05) -> float:
        if not (np.isfinite(kraken_mid) and np.isfinite(binance_mid) and kraken_mid > 0):
            return self._basis_ewma.get(pair, 0.0)
        raw = float(kraken_mid - binance_mid)
        prev = self._basis_ewma.get(pair, raw)
        self._basis_ewma[pair] = alpha * raw + (1.0 - alpha) * prev
        return self._basis_ewma[pair]

    def targets_from_arrays(
        self,
        pair: str,
        features: InventoryFeatures,
    ) -> np.ndarray:
        params = dict(self.inventory_params or {})
        if self.pair_max_inventory and pair in self.pair_max_inventory:
            params["max_inventory"] = float(self.pair_max_inventory[pair])
        return generate_inventory_targets(features, inventory_params=params)

    def last_target(self, pair: str) -> float:
        return float(self._last_targets.get(pair, 0.0))

    def set_last_target(self, pair: str, target: float) -> None:
        self._last_targets[pair] = float(target)

    def apply_target_hysteresis(self, pair: str, raw_target: float) -> float:
        """Hold prior target until a sign flip persists ``target_hysteresis_bars`` bars."""
        raw = float(raw_target)
        prev = float(self._last_targets.get(pair, raw))
        need = max(1, int(self.target_hysteresis_bars))
        if prev == 0.0 or raw == 0.0 or prev * raw >= 0:
            self._flip_streak.pop(pair, None)
            return raw
        streak = self._flip_streak.get(pair)
        if streak is None or streak[0] * raw < 0:
            self._flip_streak[pair] = (raw, 1)
            return prev
        count = streak[1] + 1
        if count >= need:
            self._flip_streak.pop(pair, None)
            return raw
        self._flip_streak[pair] = (raw, count)
        return prev

    def snapshot_row(
        self,
        pair: str,
        *,
        target: float,
        kraken_mid: float,
        binance_mid: float,
        flow: float,
        magnet_dist_bps: float,
        fill_p: float,
        bar_ts: int,
    ) -> dict[str, Any]:
        basis = self.update_basis(pair, kraken_mid, binance_mid)
        return {
            "ts": bar_ts,
            "pair": pair,
            "target": float(target),
            "kraken_mid": float(kraken_mid),
            "binance_mid": float(binance_mid),
            "basis_usd": float(basis),
            "basis_bps": float(basis / kraken_mid * 1e4) if kraken_mid > 0 else 0.0,
            "flow_ema": float(flow),
            "magnet_dist_bps": float(magnet_dist_bps),
            "implied_fill_p": float(fill_p),
            "binance_um": pf_to_binance_um(pair),
        }
