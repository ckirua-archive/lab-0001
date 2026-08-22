"""Causal ATR / volume-profile / Bayesian toxicity overlays (default OFF).

Built for research + optional paper soak. LIVE stays unchanged unless an
operator explicitly enables env flags after a PASS / labeled HYGIENE-ONLY.

Features (as-of only; no lookahead):
  - Multi-horizon ATR / Parkinson / Yang–Zhang from 1m bars or tick ranges
  - Rolling volume-by-price → HVN / LVN nodes
  - Session / rolling volume-profile tails (VAH / VAL / extremes)
  - Conjugate Beta–Binomial posterior on adverse markout (toxic inventory gate)
  - Normalization (rolling z / rank / ATR-scaled distances / log1p volume)
  - Bid/ask imbalance in price bins ("profile salad" / TEC-style stack)

Policy knobs (all default OFF):
  KRAKEN_MM_ATR_WIDTH=0
  KRAKEN_MM_VOLUME_NODE_OUTERS=0
  KRAKEN_MM_PROFILE_TAIL_OUTERS=0
  KRAKEN_MM_BAYES_TOXIC_GATE=0
  KRAKEN_MM_IMBALANCE_OUTERS=0
  KRAKEN_MM_IMBALANCE_TOXIC=0
  KRAKEN_MM_NORM_ATR_WIDTH=0
"""

from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Iterable, Mapping, Sequence

BP = 1e-4

DEFAULT_ENABLED = False
DEFAULT_ATR_PERIOD = 14
DEFAULT_ATR_FAST = 5
DEFAULT_ATR_SLOW = 30
DEFAULT_ATR_WIDTH_K = 0.35
DEFAULT_ATR_FOLLOW_K = 0.25
DEFAULT_ATR_CAUTION_Z = 2.0
DEFAULT_BIN_BPS = 5.0
DEFAULT_PROFILE_LOOKBACK = 240  # bars or minutes
DEFAULT_VALUE_AREA = 0.70
DEFAULT_HVN_Q = 0.70
DEFAULT_LVN_Q = 0.20
DEFAULT_BAYES_ALPHA0 = 2.0
DEFAULT_BAYES_BETA0 = 8.0
DEFAULT_BAYES_THRESH = 0.55
DEFAULT_BAYES_MIN_OBS = 12
DEFAULT_NORM_LOOKBACK = 60
DEFAULT_SIGNAL_ABS_CORR = 0.05
DEFAULT_SIGNAL_AUC = 0.55
DEFAULT_IMB_TOXIC_THRESH = 0.35


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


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


def atr_width_enabled() -> bool:
    return _env_bool("KRAKEN_MM_ATR_WIDTH", DEFAULT_ENABLED)


def volume_node_outers_enabled() -> bool:
    return _env_bool("KRAKEN_MM_VOLUME_NODE_OUTERS", DEFAULT_ENABLED)


def profile_tail_outers_enabled() -> bool:
    return _env_bool("KRAKEN_MM_PROFILE_TAIL_OUTERS", DEFAULT_ENABLED)


def bayes_toxic_gate_enabled() -> bool:
    return _env_bool("KRAKEN_MM_BAYES_TOXIC_GATE", DEFAULT_ENABLED)


def imbalance_outers_enabled() -> bool:
    return _env_bool("KRAKEN_MM_IMBALANCE_OUTERS", DEFAULT_ENABLED)


def imbalance_toxic_enabled() -> bool:
    return _env_bool("KRAKEN_MM_IMBALANCE_TOXIC", DEFAULT_ENABLED)


def norm_atr_width_enabled() -> bool:
    return _env_bool("KRAKEN_MM_NORM_ATR_WIDTH", DEFAULT_ENABLED)


def any_atr_profile_flag_on() -> bool:
    return (
        atr_width_enabled()
        or volume_node_outers_enabled()
        or profile_tail_outers_enabled()
        or bayes_toxic_gate_enabled()
        or imbalance_outers_enabled()
        or imbalance_toxic_enabled()
        or norm_atr_width_enabled()
    )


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


# ---------------------------------------------------------------------------
# Bar / trade inputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OHLCBar:
    ts: float
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass(frozen=True)
class TradePrint:
    ts: float
    price: float
    size: float
    side: str = ""


def _as_bar(raw: OHLCBar | Mapping[str, object] | Sequence[object]) -> OHLCBar | None:
    if isinstance(raw, OHLCBar):
        b = raw
    elif isinstance(raw, Mapping):
        try:
            ts = float(raw.get("ts") or raw.get("time") or raw.get("timestamp") or 0)
            if ts > 1e12:
                ts /= 1000.0
            b = OHLCBar(
                ts=ts,
                open=float(raw["open"] if "open" in raw else raw["o"]),  # type: ignore[index]
                high=float(raw["high"] if "high" in raw else raw["h"]),  # type: ignore[index]
                low=float(raw["low"] if "low" in raw else raw["l"]),  # type: ignore[index]
                close=float(raw["close"] if "close" in raw else raw["c"]),  # type: ignore[index]
                volume=float(raw.get("volume") or raw.get("v") or 0.0),
            )
        except (KeyError, TypeError, ValueError):
            return None
    else:
        try:
            ts = float(raw[0])
            if ts > 1e12:
                ts /= 1000.0
            vol = float(raw[5]) if len(raw) > 5 else 0.0
            b = OHLCBar(
                ts=ts,
                open=float(raw[1]),
                high=float(raw[2]),
                low=float(raw[3]),
                close=float(raw[4]),
                volume=vol,
            )
        except (IndexError, TypeError, ValueError):
            return None
    if not (
        math.isfinite(b.ts)
        and b.open > 0
        and b.high >= b.low > 0
        and b.close > 0
        and math.isfinite(b.volume)
        and b.volume >= 0
    ):
        return None
    return b


def _as_trade(raw: TradePrint | Mapping[str, object] | object) -> TradePrint | None:
    if isinstance(raw, TradePrint):
        t = raw
    else:
        get = raw.get if isinstance(raw, Mapping) else lambda k, d=None: getattr(raw, k, d)
        try:
            ts = float(get("ts", get("timestamp", get("ts_ms", 0))))
            if ts > 1e12:
                ts /= 1000.0
            t = TradePrint(
                ts=ts,
                price=float(get("price")),
                size=abs(float(get("size", get("volume", 0.0)))),
                side=str(get("side", "") or "").lower(),
            )
        except (TypeError, ValueError):
            return None
    if not (
        math.isfinite(t.ts)
        and math.isfinite(t.price)
        and math.isfinite(t.size)
        and t.price > 0
        and t.size > 0
    ):
        return None
    return t


# ---------------------------------------------------------------------------
# ATR / range estimators (causal Wilder / Parkinson / Yang–Zhang)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AtrSnapshot:
    atr_bps: float
    atr_fast_bps: float
    atr_slow_bps: float
    parkinson_bps: float
    yang_zhang_bps: float
    atr_z: float
    regime: str  # low | mid | high
    width_mult: float
    mid_follow_bps: float
    caution: bool


def true_range(bar: OHLCBar, prev_close: float | None) -> float:
    hi_lo = bar.high - bar.low
    if prev_close is None or prev_close <= 0:
        return max(0.0, hi_lo)
    return max(hi_lo, abs(bar.high - prev_close), abs(bar.low - prev_close))


def wilder_atr_bps(
    bars: Sequence[OHLCBar], *, period: int = DEFAULT_ATR_PERIOD
) -> list[float | None]:
    """Causal Wilder ATR in bps of close; index i uses bars[0..i] only."""
    n = len(bars)
    out: list[float | None] = [None] * n
    if n == 0 or period < 1:
        return out
    trs: list[float] = []
    prev_c: float | None = None
    atr: float | None = None
    for i, b in enumerate(bars):
        tr = true_range(b, prev_c)
        trs.append(tr)
        prev_c = b.close
        if i + 1 < period:
            continue
        if atr is None:
            atr = sum(trs[i + 1 - period : i + 1]) / float(period)
        else:
            atr = (atr * (period - 1) + tr) / float(period)
        out[i] = (atr / b.close) * 1e4 if b.close > 0 and atr is not None else None
    return out


def parkinson_bps(bars: Sequence[OHLCBar], *, window: int = DEFAULT_ATR_PERIOD) -> list[float | None]:
    """Parkinson range vol (bps) over trailing completed bars."""
    n = len(bars)
    out: list[float | None] = [None] * n
    log_hl: Deque[float] = deque(maxlen=max(1, window))
    for i, b in enumerate(bars):
        if b.high > b.low > 0:
            log_hl.append(math.log(b.high / b.low) ** 2)
        if len(log_hl) < max(2, window // 2):
            continue
        mean = sum(log_hl) / len(log_hl)
        # σ ≈ sqrt(mean / (4 ln 2)); express as 1-bar bps move scale
        sigma = math.sqrt(max(0.0, mean / (4.0 * math.log(2.0))))
        out[i] = sigma * 1e4
    return out


def yang_zhang_bps(
    bars: Sequence[OHLCBar], *, window: int = DEFAULT_ATR_PERIOD
) -> list[float | None]:
    """Lightweight Yang–Zhang (overnight + RS) in bps; causal trailing window."""
    n = len(bars)
    out: list[float | None] = [None] * n
    if n < 3:
        return out
    k = 0.34 / (1.34 + (window + 1) / max(1, window - 1))
    for i in range(2, n):
        lo = max(1, i + 1 - window)
        slice_b = bars[lo : i + 1]
        if len(slice_b) < 3:
            continue
        oc = []
        co = []
        rs = []
        for j, b in enumerate(slice_b):
            if b.open <= 0 or b.close <= 0 or b.high <= 0 or b.low <= 0:
                continue
            prev = slice_b[j - 1].close if j else bars[lo - 1].close if lo else b.open
            if prev <= 0:
                continue
            oc.append(math.log(b.open / prev))
            co.append(math.log(b.close / b.open))
            u = math.log(b.high / b.open)
            d = math.log(b.low / b.open)
            c = math.log(b.close / b.open)
            rs.append(u * (u - c) + d * (d - c))
        m = len(oc)
        if m < 3:
            continue
        mean_oc = sum(oc) / m
        mean_co = sum(co) / m
        var_oc = sum((x - mean_oc) ** 2 for x in oc) / max(1, m - 1)
        var_co = sum((x - mean_co) ** 2 for x in co) / max(1, m - 1)
        var_rs = sum(rs) / m
        sigma2 = var_oc + k * var_co + (1.0 - k) * var_rs
        out[i] = math.sqrt(max(0.0, sigma2)) * 1e4
    return out


def atr_snapshot_from_series(
    *,
    atr_bps: float | None,
    atr_fast: float | None,
    atr_slow: float | None,
    park: float | None,
    yz: float | None,
    base_mid_follow_bps: float = 3.0,
    width_k: float = DEFAULT_ATR_WIDTH_K,
    follow_k: float = DEFAULT_ATR_FOLLOW_K,
    caution_z: float = DEFAULT_ATR_CAUTION_Z,
) -> AtrSnapshot:
    """Map ATR levels → width multiplier, mid-follow threshold, caution gate."""
    slow = float(atr_slow or atr_bps or park or yz or 10.0)
    fast = float(atr_fast or atr_bps or slow)
    level = float(atr_bps or park or yz or slow)
    park_v = float(park or level)
    yz_v = float(yz or level)
    # z vs slow: how elevated is current ATR
    atr_z = (level - slow) / max(1.0, slow * 0.35)
    if atr_z >= caution_z or level >= slow * 1.75:
        regime = "high"
    elif atr_z <= -0.75 or level <= slow * 0.65:
        regime = "low"
    else:
        regime = "mid"
    # High ATR → wider grid + looser mid-follow (less churn into noise)
    width_mult = 1.0 + width_k * max(-0.5, min(2.0, atr_z))
    if regime == "high":
        width_mult = max(width_mult, 1.0 + width_k)
    elif regime == "low":
        width_mult = min(width_mult, 1.0)
    mid_follow = base_mid_follow_bps * (1.0 + follow_k * max(0.0, atr_z))
    mid_follow = max(1.0, min(25.0, mid_follow))
    caution = regime == "high" and atr_z >= caution_z
    return AtrSnapshot(
        atr_bps=level,
        atr_fast_bps=fast,
        atr_slow_bps=slow,
        parkinson_bps=park_v,
        yang_zhang_bps=yz_v,
        atr_z=atr_z,
        regime=regime,
        width_mult=max(0.75, min(2.5, width_mult)),
        mid_follow_bps=mid_follow,
        caution=caution,
    )


def build_atr_series(bars: Sequence[OHLCBar]) -> list[AtrSnapshot | None]:
    atr = wilder_atr_bps(bars, period=DEFAULT_ATR_PERIOD)
    atr_f = wilder_atr_bps(bars, period=DEFAULT_ATR_FAST)
    atr_s = wilder_atr_bps(bars, period=DEFAULT_ATR_SLOW)
    park = parkinson_bps(bars, window=DEFAULT_ATR_PERIOD)
    yz = yang_zhang_bps(bars, window=DEFAULT_ATR_PERIOD)
    out: list[AtrSnapshot | None] = []
    for i in range(len(bars)):
        if atr[i] is None and park[i] is None:
            out.append(None)
            continue
        out.append(
            atr_snapshot_from_series(
                atr_bps=atr[i],
                atr_fast=atr_f[i],
                atr_slow=atr_s[i],
                park=park[i],
                yz=yz[i],
            )
        )
    return out


# ---------------------------------------------------------------------------
# Volume-by-price / HVN-LVN / value-area tails
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VolumeNodeSnapshot:
    trusted: bool
    reason: str
    mid: float
    poc: float | None
    vah: float | None
    val: float | None
    hvn_bid: float | None
    hvn_ask: float | None
    lvn_near: float | None
    dist_poc_bps: float
    dist_vah_bps: float
    dist_val_bps: float
    in_value_area: bool
    in_lvn: bool
    volume_percentile_at_mid: float
    n_trades: int
    bin_size: float | None = None


@dataclass(frozen=True)
class ProfileBin:
    center: float
    volume: float


def volume_profile_bins(
    trades: Sequence[TradePrint],
    *,
    mid: float,
    bin_bps: float = DEFAULT_BIN_BPS,
    tick_size: float = 1.0,
) -> tuple[list[ProfileBin], float]:
    if not trades or mid <= 0:
        return [], 0.0
    bin_size = max(float(tick_size), float(mid) * float(bin_bps) * BP)
    lo = math.floor(min(t.price for t in trades) / bin_size) * bin_size
    hi = math.ceil(max(t.price for t in trades) / bin_size) * bin_size
    n = max(1, int(round((hi - lo) / bin_size)) + 1)
    vol = [0.0] * n
    for t in trades:
        i = max(0, min(n - 1, int(math.floor((t.price - lo) / bin_size))))
        vol[i] += t.size
    # Light 3-bin smoother (causal on completed prints only).
    smooth = []
    for i in range(n):
        left = vol[i - 1] if i else vol[i]
        right = vol[i + 1] if i + 1 < n else vol[i]
        smooth.append(0.25 * left + 0.5 * vol[i] + 0.25 * right)
    bins = [
        ProfileBin(center=lo + (i + 0.5) * bin_size, volume=smooth[i]) for i in range(n)
    ]
    return bins, bin_size


def bars_as_proxy_trades(bars: Sequence[OHLCBar]) -> list[TradePrint]:
    """Causal OHLC→print proxy: put bar volume at typical price (H+L+C)/3."""
    out: list[TradePrint] = []
    for b in bars:
        if b.volume <= 0:
            continue
        typ = (b.high + b.low + b.close) / 3.0
        out.append(TradePrint(ts=b.ts, price=typ, size=b.volume, side="proxy"))
    return out


def value_area_bounds(
    bins: Sequence[ProfileBin], *, value_frac: float = DEFAULT_VALUE_AREA
) -> tuple[float | None, float | None, float | None]:
    """Return (POC, VAL, VAH) expanding from POC until ``value_frac`` of volume."""
    if not bins:
        return None, None, None
    total = sum(b.volume for b in bins)
    if total <= 0:
        return None, None, None
    poc_i = max(range(len(bins)), key=lambda i: bins[i].volume)
    covered = bins[poc_i].volume
    lo = hi = poc_i
    target = float(value_frac) * total
    while covered < target and (lo > 0 or hi < len(bins) - 1):
        left = bins[lo - 1].volume if lo > 0 else -1.0
        right = bins[hi + 1].volume if hi < len(bins) - 1 else -1.0
        if right >= left and hi < len(bins) - 1:
            hi += 1
            covered += bins[hi].volume
        elif lo > 0:
            lo -= 1
            covered += bins[lo].volume
        else:
            break
    return bins[poc_i].center, bins[lo].center, bins[hi].center


def nearest_hvn_edges(
    bins: Sequence[ProfileBin],
    *,
    mid: float,
    hvn_q: float = DEFAULT_HVN_Q,
    bin_size: float,
) -> tuple[float | None, float | None]:
    if not bins or mid <= 0:
        return None, None
    vols = [b.volume for b in bins]
    cut = _quantile(vols, hvn_q)
    peaks = [
        i
        for i, b in enumerate(bins)
        if b.volume >= cut
        and b.volume >= (bins[i - 1].volume if i else -1.0)
        and b.volume >= (bins[i + 1].volume if i + 1 < len(bins) else -1.0)
    ]
    if not peaks:
        return None, None
    below = [bins[i].center for i in peaks if bins[i].center < mid]
    above = [bins[i].center for i in peaks if bins[i].center > mid]
    hvn_bid = max(below) + 0.5 * bin_size if below else None
    hvn_ask = min(above) - 0.5 * bin_size if above else None
    return hvn_bid, hvn_ask


def compute_volume_node_snapshot(
    trades: Sequence[TradePrint | Mapping[str, object] | object],
    *,
    mid: float,
    asof_ts: float,
    lookback_s: float = DEFAULT_PROFILE_LOOKBACK * 60.0,
    bin_bps: float = DEFAULT_BIN_BPS,
    tick_size: float = 1.0,
    min_trades: int = 40,
    value_frac: float = DEFAULT_VALUE_AREA,
    hvn_q: float = DEFAULT_HVN_Q,
    lvn_q: float = DEFAULT_LVN_Q,
) -> VolumeNodeSnapshot:
    """Causal rolling VBP + value-area tails. Uses only prints with ts < asof_ts."""
    pts: list[TradePrint] = []
    t0 = float(asof_ts) - float(lookback_s)
    for raw in trades:
        t = _as_trade(raw)
        if t is None:
            continue
        if t.ts >= asof_ts or t.ts < t0:
            continue
        pts.append(t)
    if mid <= 0:
        return VolumeNodeSnapshot(
            False, "bad_mid", mid, None, None, None, None, None, None, 0, 0, 0, False, False, 0, 0
        )
    if len(pts) < min_trades:
        return VolumeNodeSnapshot(
            False,
            "insufficient_trades",
            mid,
            None,
            None,
            None,
            None,
            None,
            None,
            0,
            0,
            0,
            False,
            False,
            0,
            len(pts),
        )
    bins, bin_size = volume_profile_bins(pts, mid=mid, bin_bps=bin_bps, tick_size=tick_size)
    poc, val, vah = value_area_bounds(bins, value_frac=value_frac)
    hvn_bid, hvn_ask = nearest_hvn_edges(bins, mid=mid, hvn_q=hvn_q, bin_size=bin_size)
    vols = [b.volume for b in bins]
    # Mid bin percentile + LVN flag
    mid_i = min(range(len(bins)), key=lambda i: abs(bins[i].center - mid))
    mid_pct = _percentile_rank(vols, bins[mid_i].volume)
    lvn_cut = _quantile(vols, lvn_q)
    in_lvn = bins[mid_i].volume <= lvn_cut
    # Nearest LVN center (air pocket)
    lvn_bins = [b for b in bins if b.volume <= lvn_cut]
    lvn_near = None
    if lvn_bins:
        lvn_near = min(lvn_bins, key=lambda b: abs(b.center - mid)).center

    def _dist(px: float | None) -> float:
        if px is None or mid <= 0:
            return 0.0
        return (px - mid) / mid * 1e4

    in_va = False
    if val is not None and vah is not None:
        lo, hi = (val, vah) if val <= vah else (vah, val)
        in_va = lo <= mid <= hi
    return VolumeNodeSnapshot(
        trusted=True,
        reason="ok",
        mid=mid,
        poc=poc,
        vah=vah,
        val=val,
        hvn_bid=hvn_bid,
        hvn_ask=hvn_ask,
        lvn_near=lvn_near,
        dist_poc_bps=_dist(poc),
        dist_vah_bps=_dist(vah),
        dist_val_bps=_dist(val),
        in_value_area=in_va,
        in_lvn=in_lvn,
        volume_percentile_at_mid=mid_pct,
        n_trades=len(pts),
        bin_size=bin_size,
    )


# ---------------------------------------------------------------------------
# Normalization (rolling z / rank / ATR-scaled / log1p)
# ---------------------------------------------------------------------------


def log1p_volume(volume: float) -> float:
    return math.log1p(max(0.0, float(volume)))


def atr_scale_distance(dist_bps: float, atr_bps: float | None) -> float:
    """Distance in units of ATR (bps/ATR); 0 if ATR missing/tiny."""
    atr = float(atr_bps or 0.0)
    if atr <= 1e-9:
        return 0.0
    return float(dist_bps) / atr


@dataclass
class RollingNormalizer:
    """Causal rolling z-score + percentile rank over a trailing lookback."""

    lookback: int = DEFAULT_NORM_LOOKBACK
    _buf: Deque[float] = field(default_factory=deque, repr=False)

    def __post_init__(self) -> None:
        self._buf = deque(maxlen=max(2, int(self.lookback)))

    def reset(self) -> None:
        self._buf.clear()

    def update(self, x: float | None) -> tuple[float | None, float | None]:
        """Push ``x`` and return (z, percentile_rank) using history *before* x.

        Rank includes the new observation (session-style). Z uses prior mean/std
        when ≥8 prior points exist, else None for z.
        """
        if x is None or not math.isfinite(float(x)):
            return None, None
        xv = float(x)
        z: float | None = None
        if len(self._buf) >= 8:
            mu = sum(self._buf) / len(self._buf)
            var = sum((v - mu) ** 2 for v in self._buf) / max(1, len(self._buf) - 1)
            sd = math.sqrt(max(var, 1e-18))
            z = (xv - mu) / sd
        self._buf.append(xv)
        rank = _percentile_rank(list(self._buf), xv)
        return z, rank

    @property
    def n(self) -> int:
        return len(self._buf)


def normalize_feature_panel(
    series: Sequence[float | None],
    *,
    lookback: int = DEFAULT_NORM_LOOKBACK,
) -> list[dict[str, float | None]]:
    """Offline causal panel: for each i, z/rank from series[max(0,i-L):i]."""
    norm = RollingNormalizer(lookback=lookback)
    out: list[dict[str, float | None]] = []
    for v in series:
        z, rank = norm.update(v)
        out.append({"raw": None if v is None else float(v), "z": z, "rank": rank})
    return out


# ---------------------------------------------------------------------------
# Bid/ask imbalance in price bins ("profile salad")
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BookLevel:
    price: float
    size: float


@dataclass(frozen=True)
class BookSnap:
    ts: float
    bids: tuple[BookLevel, ...]
    asks: tuple[BookLevel, ...]


@dataclass(frozen=True)
class ImbalanceBin:
    center: float
    bid_vol: float  # sell aggressors (hit bid) + resting bid size
    ask_vol: float  # buy aggressors (lift ask) + resting ask size

    @property
    def imbalance(self) -> float:
        tot = self.bid_vol + self.ask_vol
        if tot <= 1e-18:
            return 0.0
        return (self.bid_vol - self.ask_vol) / tot


@dataclass(frozen=True)
class ImbalanceSnapshot:
    trusted: bool
    reason: str
    mid: float
    n_trades: int
    n_book_levels: int
    bin_size: float | None
    # Core salad features
    imb_mid: float
    imb_cum: float
    imb_poc: float
    imb_hvn: float
    imb_vah: float
    imb_val: float
    imb_slope: float
    book_imb_top: float
    trade_imb: float
    # Optional outer anchors from imbalance geometry
    imb_bid_anchor: float | None
    imb_ask_anchor: float | None
    toxic_bid: bool  # ask-heavy near mid → buy fills get run over
    toxic_ask: bool


def _trade_side_to_ba(side: str) -> tuple[float, float]:
    """Map aggressor side → (bid_vol_weight, ask_vol_weight).

    Convention: sell aggressor hits resting bids → bid-side flow;
    buy aggressor lifts resting asks → ask-side flow.
    """
    s = (side or "").lower()
    if s in ("sell", "s", "ask", "offer"):
        return 1.0, 0.0
    if s in ("buy", "b", "bid"):
        return 0.0, 1.0
    # Unknown / proxy: split evenly so volume still shapes the profile.
    return 0.5, 0.5


def _bin_index(price: float, lo: float, bin_size: float, n: int) -> int:
    return max(0, min(n - 1, int(math.floor((price - lo) / bin_size))))


def imbalance_profile_bins(
    trades: Sequence[TradePrint],
    *,
    mid: float,
    bin_bps: float = DEFAULT_BIN_BPS,
    tick_size: float = 1.0,
    book: BookSnap | None = None,
) -> tuple[list[ImbalanceBin], float]:
    """Accumulate bid-side vs ask-side volume on the same grid as VBP."""
    if mid <= 0:
        return [], 0.0
    prices: list[float] = [t.price for t in trades if t.price > 0]
    if book is not None:
        prices.extend(lv.price for lv in book.bids if lv.price > 0)
        prices.extend(lv.price for lv in book.asks if lv.price > 0)
    if not prices:
        return [], 0.0
    bin_size = max(float(tick_size), float(mid) * float(bin_bps) * BP)
    lo = math.floor(min(prices) / bin_size) * bin_size
    hi = math.ceil(max(prices) / bin_size) * bin_size
    n = max(1, int(round((hi - lo) / bin_size)) + 1)
    bid_v = [0.0] * n
    ask_v = [0.0] * n
    for t in trades:
        i = _bin_index(t.price, lo, bin_size, n)
        wb, wa = _trade_side_to_ba(t.side)
        bid_v[i] += t.size * wb
        ask_v[i] += t.size * wa
    if book is not None:
        for lv in book.bids:
            if lv.price <= 0 or lv.size <= 0:
                continue
            i = _bin_index(lv.price, lo, bin_size, n)
            bid_v[i] += lv.size
        for lv in book.asks:
            if lv.price <= 0 or lv.size <= 0:
                continue
            i = _bin_index(lv.price, lo, bin_size, n)
            ask_v[i] += lv.size
    bins = [
        ImbalanceBin(
            center=lo + (i + 0.5) * bin_size,
            bid_vol=bid_v[i],
            ask_vol=ask_v[i],
        )
        for i in range(n)
    ]
    return bins, bin_size


def _imb_at_price(bins: Sequence[ImbalanceBin], px: float | None) -> float:
    if not bins or px is None:
        return 0.0
    i = min(range(len(bins)), key=lambda j: abs(bins[j].center - px))
    return bins[i].imbalance


def _imb_slope(bins: Sequence[ImbalanceBin], mid: float) -> float:
    """Slope of imbalance vs signed bps-from-mid (positive → bid-heavy above)."""
    if len(bins) < 4 or mid <= 0:
        return 0.0
    xs: list[float] = []
    ys: list[float] = []
    for b in bins:
        tot = b.bid_vol + b.ask_vol
        if tot <= 1e-12:
            continue
        xs.append((b.center - mid) / mid * 1e4)
        ys.append(b.imbalance)
    if len(xs) < 4:
        return 0.0
    x_m = sum(xs) / len(xs)
    y_m = sum(ys) / len(ys)
    num = sum((x - x_m) * (y - y_m) for x, y in zip(xs, ys))
    den = sum((x - x_m) ** 2 for x in xs)
    if den <= 1e-18:
        return 0.0
    return num / den


def compute_imbalance_snapshot(
    trades: Sequence[TradePrint | Mapping[str, object] | object],
    *,
    mid: float,
    asof_ts: float,
    lookback_s: float = DEFAULT_PROFILE_LOOKBACK * 60.0,
    bin_bps: float = DEFAULT_BIN_BPS,
    tick_size: float = 1.0,
    min_trades: int = 20,
    book: BookSnap | None = None,
    nodes: VolumeNodeSnapshot | None = None,
    toxic_thresh: float = DEFAULT_IMB_TOXIC_THRESH,
) -> ImbalanceSnapshot:
    """Causal bid/ask imbalance profile; prints with ts < asof_ts only."""
    pts: list[TradePrint] = []
    t0 = float(asof_ts) - float(lookback_s)
    for raw in trades:
        t = _as_trade(raw)
        if t is None:
            continue
        if t.ts >= asof_ts or t.ts < t0:
            continue
        pts.append(t)
    book_use = book if (book is not None and book.ts < asof_ts) else None
    empty = ImbalanceSnapshot(
        False,
        "bad_mid" if mid <= 0 else "insufficient",
        mid,
        len(pts),
        0,
        None,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        None,
        None,
        False,
        False,
    )
    if mid <= 0:
        return empty
    if len(pts) < min_trades and book_use is None:
        return empty
    bins, bin_size = imbalance_profile_bins(
        pts, mid=mid, bin_bps=bin_bps, tick_size=tick_size, book=book_use
    )
    if not bins:
        return empty
    mid_i = min(range(len(bins)), key=lambda i: abs(bins[i].center - mid))
    imb_mid = bins[mid_i].imbalance
    # Cumulative imbalance in a ±8-bin window around mid (bid−ask)/(bid+ask).
    lo_i = max(0, mid_i - 8)
    hi_i = min(len(bins) - 1, mid_i + 8)
    b_sum = sum(bins[i].bid_vol for i in range(lo_i, hi_i + 1))
    a_sum = sum(bins[i].ask_vol for i in range(lo_i, hi_i + 1))
    imb_cum = (b_sum - a_sum) / max(1e-18, b_sum + a_sum)
    poc = nodes.poc if nodes and nodes.trusted else max(bins, key=lambda b: b.bid_vol + b.ask_vol).center
    vah = nodes.vah if nodes and nodes.trusted else None
    val = nodes.val if nodes and nodes.trusted else None
    hvn_px = None
    if nodes and nodes.trusted:
        # Prefer nearer HVN edge to mid for local imbalance.
        cands = [p for p in (nodes.hvn_bid, nodes.hvn_ask) if p is not None]
        if cands:
            hvn_px = min(cands, key=lambda p: abs(p - mid))
    imb_poc = _imb_at_price(bins, poc)
    imb_hvn = _imb_at_price(bins, hvn_px)
    imb_vah = _imb_at_price(bins, vah)
    imb_val = _imb_at_price(bins, val)
    slope = _imb_slope(bins, mid)
    # Top-of-book resting imbalance if L2 present.
    book_imb = 0.0
    n_book = 0
    if book_use is not None:
        bb = sum(lv.size for lv in book_use.bids[:5])
        aa = sum(lv.size for lv in book_use.asks[:5])
        book_imb = (bb - aa) / max(1e-18, bb + aa)
        n_book = len(book_use.bids) + len(book_use.asks)
    # Aggressor trade imbalance over lookback.
    buy_sz = sum(t.size for t in pts if _trade_side_to_ba(t.side)[1] > 0.6)
    sell_sz = sum(t.size for t in pts if _trade_side_to_ba(t.side)[0] > 0.6)
    trade_imb = (sell_sz - buy_sz) / max(1e-18, sell_sz + buy_sz)
    # Anchors: deepest bid-heavy bin below mid / ask-heavy above mid.
    below = [b for b in bins if b.center < mid and (b.bid_vol + b.ask_vol) > 0]
    above = [b for b in bins if b.center > mid and (b.bid_vol + b.ask_vol) > 0]
    imb_bid = max(below, key=lambda b: b.imbalance).center if below else None
    imb_ask = min(above, key=lambda b: b.imbalance).center if above else None
    # Ask-heavy (negative imb) near mid → toxic for our bids; vice versa.
    toxic_bid = imb_mid <= -float(toxic_thresh) or imb_cum <= -float(toxic_thresh)
    toxic_ask = imb_mid >= float(toxic_thresh) or imb_cum >= float(toxic_thresh)
    return ImbalanceSnapshot(
        trusted=True,
        reason="ok",
        mid=mid,
        n_trades=len(pts),
        n_book_levels=n_book,
        bin_size=bin_size,
        imb_mid=imb_mid,
        imb_cum=imb_cum,
        imb_poc=imb_poc,
        imb_hvn=imb_hvn,
        imb_vah=imb_vah,
        imb_val=imb_val,
        imb_slope=slope,
        book_imb_top=book_imb,
        trade_imb=trade_imb,
        imb_bid_anchor=imb_bid,
        imb_ask_anchor=imb_ask,
        toxic_bid=toxic_bid,
        toxic_ask=toxic_ask,
    )


def salad_feature_dict(
    *,
    atr: AtrSnapshot | None,
    nodes: VolumeNodeSnapshot | None,
    imb: ImbalanceSnapshot | None,
    atr_z_roll: float | None = None,
    atr_rank: float | None = None,
    vol_pct_z: float | None = None,
    vol_pct_rank: float | None = None,
    inv_prog: float = 0.0,
) -> dict[str, float | None]:
    """TEC-style salad stack: normalized imbalances + ATR regime + node distances."""
    atr_bps = atr.atr_bps if atr else None
    out: dict[str, float | None] = {
        "atr_bps": atr_bps,
        "atr_z": atr.atr_z if atr else None,
        "atr_z_roll": atr_z_roll,
        "atr_rank": atr_rank,
        "park_bps": atr.parkinson_bps if atr else None,
        "yz_bps": atr.yang_zhang_bps if atr else None,
        "dist_poc_bps": nodes.dist_poc_bps if nodes else None,
        "dist_vah_bps": nodes.dist_vah_bps if nodes else None,
        "dist_val_bps": nodes.dist_val_bps if nodes else None,
        "dist_poc_atr": atr_scale_distance(
            nodes.dist_poc_bps if nodes else 0.0, atr_bps
        )
        if nodes
        else None,
        "dist_vah_atr": atr_scale_distance(
            nodes.dist_vah_bps if nodes else 0.0, atr_bps
        )
        if nodes
        else None,
        "dist_val_atr": atr_scale_distance(
            nodes.dist_val_bps if nodes else 0.0, atr_bps
        )
        if nodes
        else None,
        "in_lvn": float(nodes.in_lvn) if nodes else None,
        "in_va": float(nodes.in_value_area) if nodes else None,
        "vol_pct_mid": nodes.volume_percentile_at_mid if nodes else None,
        "vol_pct_z": vol_pct_z,
        "vol_pct_rank": vol_pct_rank,
        "inv_prog": float(inv_prog),
        "imb_mid": imb.imb_mid if imb and imb.trusted else None,
        "imb_cum": imb.imb_cum if imb and imb.trusted else None,
        "imb_poc": imb.imb_poc if imb and imb.trusted else None,
        "imb_hvn": imb.imb_hvn if imb and imb.trusted else None,
        "imb_vah": imb.imb_vah if imb and imb.trusted else None,
        "imb_val": imb.imb_val if imb and imb.trusted else None,
        "imb_slope": imb.imb_slope if imb and imb.trusted else None,
        "book_imb_top": imb.book_imb_top if imb and imb.trusted else None,
        "trade_imb": imb.trade_imb if imb and imb.trusted else None,
    }
    return out


def pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) < 8 or len(xs) != len(ys):
        return None
    x_m = sum(xs) / len(xs)
    y_m = sum(ys) / len(ys)
    num = sum((x - x_m) * (y - y_m) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - x_m) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - y_m) ** 2 for y in ys))
    if den_x <= 1e-18 or den_y <= 1e-18:
        return None
    return num / (den_x * den_y)


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """Mann–Whitney AUC for binary labels {0,1}; None if degenerate."""
    if len(scores) != len(labels) or len(scores) < 10:
        return None
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    # Rank ties mid-rank
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        mid_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = mid_rank
        i = j + 1
    sum_pos = sum(ranks[i] for i, y in enumerate(labels) if y == 1)
    return (sum_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def ridge_logit_fit(
    X: Sequence[Sequence[float]],
    y: Sequence[int],
    *,
    l2: float = 1.0,
    max_iter: int = 40,
) -> tuple[list[float], float]:
    """Simple ridge-logistic (IRLS) with intercept; no sklearn dependency."""
    n = len(y)
    if n == 0 or not X:
        return [], 0.0
    p = len(X[0])
    w = [0.0] * p
    b = 0.0
    for _ in range(max_iter):
        # gradient / hessian diagonal approx
        grad_w = [l2 * wi for wi in w]
        grad_b = 0.0
        hess_w = [l2] * p
        hess_b = 1e-6
        for i in range(n):
            z = b + sum(w[j] * X[i][j] for j in range(p))
            # sigmoid
            if z >= 0:
                ez = math.exp(-z)
                p_i = 1.0 / (1.0 + ez)
            else:
                ez = math.exp(z)
                p_i = ez / (1.0 + ez)
            err = p_i - float(y[i])
            w_i = max(p_i * (1.0 - p_i), 1e-6)
            grad_b += err
            hess_b += w_i
            for j in range(p):
                grad_w[j] += err * X[i][j]
                hess_w[j] += w_i * X[i][j] * X[i][j]
        b -= grad_b / hess_b
        for j in range(p):
            w[j] -= grad_w[j] / max(hess_w[j], 1e-6)
    return w, b


def ridge_logit_predict(
    X: Sequence[Sequence[float]], weights: Sequence[float], intercept: float
) -> list[float]:
    out: list[float] = []
    for row in X:
        z = intercept + sum(weights[j] * row[j] for j in range(len(weights)))
        if z >= 0:
            ez = math.exp(-z)
            out.append(1.0 / (1.0 + ez))
        else:
            ez = math.exp(z)
            out.append(ez / (1.0 + ez))
    return out


def clears_signal_bar(
    *,
    holdout_corr: float | None,
    train_corr: float | None,
    auc: float | None,
    abs_corr_min: float = DEFAULT_SIGNAL_ABS_CORR,
    auc_min: float = DEFAULT_SIGNAL_AUC,
) -> bool:
    """Stable OOS bar: |holdout corr|≥min with train sign agree, or AUC≥min."""
    if auc is not None and auc >= auc_min:
        return True
    if holdout_corr is None:
        return False
    if abs(holdout_corr) < abs_corr_min:
        return False
    if train_corr is None:
        return True
    # Sign stability across folds
    return (holdout_corr > 0) == (train_corr > 0) or abs(train_corr) < 1e-9


# ---------------------------------------------------------------------------
# Bayesian toxic-inventory gate (Beta–Binomial conjugate)
# ---------------------------------------------------------------------------


@dataclass
class BayesToxicConfig:
    enabled: bool = False
    alpha0: float = DEFAULT_BAYES_ALPHA0
    beta0: float = DEFAULT_BAYES_BETA0
    threshold: float = DEFAULT_BAYES_THRESH
    min_obs: int = DEFAULT_BAYES_MIN_OBS
    soft_pressure_frac: float = 0.5
    cooldown: int = 5


@dataclass
class BayesToxicGate:
    """Online P(adverse | regime bucket) with Beta prior; inventory-gated."""

    config: BayesToxicConfig = field(default_factory=BayesToxicConfig)
    # bucket → (alpha, beta, n)
    posteriors: dict[str, tuple[float, float, int]] = field(default_factory=dict)
    toxic: bool = False
    cooldown_left: int = 0
    reason: str = ""
    triggers: int = 0
    last_p: float = 0.0
    last_bucket: str = ""

    def reset(self) -> None:
        self.posteriors.clear()
        self.toxic = False
        self.cooldown_left = 0
        self.reason = ""
        self.triggers = 0
        self.last_p = 0.0
        self.last_bucket = ""

    @property
    def active(self) -> bool:
        return bool(self.config.enabled) and (self.toxic or self.cooldown_left > 0)

    def bucket_key(
        self,
        *,
        atr_regime: str,
        in_lvn: bool,
        in_value_area: bool,
        dist_poc_bps: float,
        ofi_sign: int = 0,
    ) -> str:
        poc_bin = "near" if abs(dist_poc_bps) < 15 else ("above" if dist_poc_bps > 0 else "below")
        loc = "lvn" if in_lvn else ("va" if in_value_area else "tail")
        ofi = "ofi0" if ofi_sign == 0 else ("ofi+" if ofi_sign > 0 else "ofi-")
        return f"{atr_regime}|{loc}|{poc_bin}|{ofi}"

    def posterior_mean(self, bucket: str) -> float:
        a0 = float(self.config.alpha0)
        b0 = float(self.config.beta0)
        a, b, _n = self.posteriors.get(bucket, (a0, b0, 0))
        return a / max(1e-12, a + b)

    def on_outcome(self, bucket: str, *, adverse: bool) -> None:
        if not self.config.enabled:
            return
        a0 = float(self.config.alpha0)
        b0 = float(self.config.beta0)
        a, b, n = self.posteriors.get(bucket, (a0, b0, 0))
        if adverse:
            a += 1.0
        else:
            b += 1.0
        self.posteriors[bucket] = (a, b, n + 1)

    def on_bar(
        self,
        *,
        bucket: str,
        inv_prog: float,
        force_rule_toxic: bool = False,
    ) -> None:
        if not self.config.enabled:
            return
        if self.cooldown_left > 0:
            self.cooldown_left -= 1
            if self.cooldown_left <= 0 and not self._still_pressed(inv_prog):
                self.toxic = False
                self.reason = ""
        a0 = float(self.config.alpha0)
        b0 = float(self.config.beta0)
        a, b, n = self.posteriors.get(bucket, (a0, b0, 0))
        p = a / max(1e-12, a + b)
        self.last_p = p
        self.last_bucket = bucket
        if force_rule_toxic:
            self._arm("rule_toxic")
            return
        if n < int(self.config.min_obs):
            return
        if p >= float(self.config.threshold) and float(inv_prog) >= float(
            self.config.soft_pressure_frac
        ) - 1e-9:
            self._arm(f"bayes_p={p:.3f}")

    def _still_pressed(self, inv_prog: float) -> bool:
        return float(inv_prog) >= float(self.config.soft_pressure_frac) - 1e-9

    def _arm(self, reason: str) -> None:
        if not self.toxic:
            self.triggers += 1
        self.toxic = True
        self.cooldown_left = max(self.cooldown_left, int(self.config.cooldown))
        self.reason = reason


# ---------------------------------------------------------------------------
# Overlay decision (for sim / optional runner wire)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OverlayDecision:
    width_mult: float = 1.0
    mid_follow_bps: float = 3.0
    outer_bid_px: float | None = None
    outer_ask_px: float | None = None
    skip_outers_lvn: bool = False
    toxic_withdraw: bool = False
    toxic_withdraw_bid: bool = False
    toxic_withdraw_ask: bool = False
    caution: bool = False
    atr: AtrSnapshot | None = None
    nodes: VolumeNodeSnapshot | None = None
    imb: ImbalanceSnapshot | None = None
    bayes_p: float = 0.0
    bayes_bucket: str = ""
    note: str = ""


def scale_offsets(offsets: Sequence[float], width_mult: float) -> tuple[float, ...]:
    """Scale dense-grid offsets by ATR width multiplier (L0 stays join-ish)."""
    if not offsets:
        return tuple(offsets)
    m = max(0.5, float(width_mult))
    out: list[float] = []
    for i, o in enumerate(offsets):
        if i == 0 or float(o) <= 0:
            out.append(float(o))
        else:
            out.append(float(o) * m)
    return tuple(out)


def decide_overlay(
    *,
    atr: AtrSnapshot | None,
    nodes: VolumeNodeSnapshot | None,
    bayes: BayesToxicGate | None,
    imb: ImbalanceSnapshot | None = None,
    atr_z_roll: float | None = None,
    base_mid_follow_bps: float = 3.0,
    use_atr: bool = False,
    use_volume_nodes: bool = False,
    use_profile_tails: bool = False,
    use_bayes: bool = False,
    use_imbalance_outers: bool = False,
    use_imbalance_toxic: bool = False,
    use_norm_atr: bool = False,
    tick_size: float = 1.0,
) -> OverlayDecision:
    """Compose research overlays. Flags are explicit (sim) or env-driven."""
    width_mult = 1.0
    mid_follow = float(base_mid_follow_bps)
    caution = False
    note_parts: list[str] = []
    if use_norm_atr and atr is not None:
        # Prefer rolling z when present; else fall back to snapshot atr_z.
        z = float(atr_z_roll) if atr_z_roll is not None else float(atr.atr_z)
        width_mult = 1.0 + DEFAULT_ATR_WIDTH_K * max(-0.5, min(2.0, z))
        mid_follow = base_mid_follow_bps * (1.0 + DEFAULT_ATR_FOLLOW_K * max(0.0, z))
        mid_follow = max(1.0, min(25.0, mid_follow))
        caution = z >= DEFAULT_ATR_CAUTION_Z
        note_parts.append("norm_atr")
    elif use_atr and atr is not None:
        width_mult = atr.width_mult
        mid_follow = atr.mid_follow_bps
        caution = atr.caution
        note_parts.append(f"atr_{atr.regime}")

    outer_bid = outer_ask = None
    skip_lvn = False
    if nodes is not None and nodes.trusted:
        if use_volume_nodes:
            outer_bid = nodes.hvn_bid
            outer_ask = nodes.hvn_ask
            skip_lvn = bool(nodes.in_lvn)
            note_parts.append("hvn")
        if use_profile_tails:
            # Prefer value-area extremes as outer anchors (fade tails).
            if nodes.val is not None:
                outer_bid = nodes.val
            if nodes.vah is not None:
                outer_ask = nodes.vah
            # If mid is already in a tail beyond VA, widen / skip outers.
            if not nodes.in_value_area:
                skip_lvn = True
                width_mult = max(width_mult, 1.15)
                note_parts.append("tail")
            else:
                note_parts.append("va")

    if use_imbalance_outers and imb is not None and imb.trusted:
        if imb.imb_bid_anchor is not None:
            outer_bid = imb.imb_bid_anchor
        if imb.imb_ask_anchor is not None:
            outer_ask = imb.imb_ask_anchor
        # Extreme mid imbalance → skip thin-side outers.
        if abs(imb.imb_mid) >= DEFAULT_IMB_TOXIC_THRESH:
            skip_lvn = True
            width_mult = max(width_mult, 1.1)
        note_parts.append("imb_outer")

    # Tick-snap outers and ensure they stay outside mid.
    mid = float(nodes.mid) if nodes is not None else (float(imb.mid) if imb else 0.0)
    if outer_bid is not None and mid > 0:
        outer_bid = math.floor(float(outer_bid) / tick_size) * tick_size
        if outer_bid >= mid:
            outer_bid = None
    if outer_ask is not None and mid > 0:
        outer_ask = math.ceil(float(outer_ask) / tick_size) * tick_size
        if outer_ask <= mid:
            outer_ask = None

    toxic = False
    toxic_bid = False
    toxic_ask = False
    bayes_p = 0.0
    bucket = ""
    if use_bayes and bayes is not None:
        toxic = bayes.active
        bayes_p = bayes.last_p
        bucket = bayes.last_bucket
        if toxic:
            note_parts.append("bayes_tox")
    if use_imbalance_toxic and imb is not None and imb.trusted:
        toxic_bid = bool(imb.toxic_bid)
        toxic_ask = bool(imb.toxic_ask)
        if toxic_bid or toxic_ask:
            toxic = True
            note_parts.append("imb_tox")
    if caution and (use_atr or use_norm_atr):
        # Big-move caution: treat like soft toxic for add withdraw in sim.
        toxic = True
        note_parts.append("atr_caution")

    return OverlayDecision(
        width_mult=width_mult,
        mid_follow_bps=mid_follow,
        outer_bid_px=outer_bid,
        outer_ask_px=outer_ask,
        skip_outers_lvn=skip_lvn,
        toxic_withdraw=toxic,
        toxic_withdraw_bid=toxic_bid,
        toxic_withdraw_ask=toxic_ask,
        caution=caution,
        atr=atr,
        nodes=nodes,
        imb=imb,
        bayes_p=bayes_p,
        bayes_bucket=bucket,
        note="+".join(note_parts) or "none",
    )


def overlay_from_env(
    *,
    atr: AtrSnapshot | None,
    nodes: VolumeNodeSnapshot | None,
    bayes: BayesToxicGate | None,
    imb: ImbalanceSnapshot | None = None,
    atr_z_roll: float | None = None,
    base_mid_follow_bps: float = 3.0,
    tick_size: float = 1.0,
) -> OverlayDecision:
    return decide_overlay(
        atr=atr,
        nodes=nodes,
        bayes=bayes,
        imb=imb,
        atr_z_roll=atr_z_roll,
        base_mid_follow_bps=base_mid_follow_bps,
        use_atr=atr_width_enabled(),
        use_volume_nodes=volume_node_outers_enabled(),
        use_profile_tails=profile_tail_outers_enabled(),
        use_bayes=bayes_toxic_gate_enabled(),
        use_imbalance_outers=imbalance_outers_enabled(),
        use_imbalance_toxic=imbalance_toxic_enabled(),
        use_norm_atr=norm_atr_width_enabled(),
        tick_size=tick_size,
    )


__all__ = [
    "AtrSnapshot",
    "BayesToxicConfig",
    "BayesToxicGate",
    "BookLevel",
    "BookSnap",
    "ImbalanceBin",
    "ImbalanceSnapshot",
    "OHLCBar",
    "OverlayDecision",
    "RollingNormalizer",
    "TradePrint",
    "VolumeNodeSnapshot",
    "any_atr_profile_flag_on",
    "atr_scale_distance",
    "atr_snapshot_from_series",
    "atr_width_enabled",
    "bars_as_proxy_trades",
    "bayes_toxic_gate_enabled",
    "build_atr_series",
    "clears_signal_bar",
    "compute_imbalance_snapshot",
    "compute_volume_node_snapshot",
    "decide_overlay",
    "imbalance_outers_enabled",
    "imbalance_profile_bins",
    "imbalance_toxic_enabled",
    "log1p_volume",
    "norm_atr_width_enabled",
    "normalize_feature_panel",
    "overlay_from_env",
    "parkinson_bps",
    "pearson_corr",
    "profile_tail_outers_enabled",
    "ridge_logit_fit",
    "ridge_logit_predict",
    "roc_auc",
    "salad_feature_dict",
    "scale_offsets",
    "true_range",
    "value_area_bounds",
    "volume_node_outers_enabled",
    "volume_profile_bins",
    "wilder_atr_bps",
    "yang_zhang_bps",
]
