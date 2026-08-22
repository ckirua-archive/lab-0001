"""Binance USDM ↔ Deribit basis / microprice features (sim + optional LIVE hook).

LIVE defaults **OFF**. Callers must pass Binance BBO/mid explicitly; this module
never opens sockets or ClickHouse. See ``research/BINANCE_BASIS_HVN_FEATURES.md``.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

BP = 1e-4

# Env knobs — all default OFF / zero so LIVE quoting is unchanged.
DEFAULT_BASIS_ENABLED = False
DEFAULT_FAIR_ALPHA = 0.0  # 0 = ignore Binance mid for fair; 1 = pure Binance
DEFAULT_BASIS_SKEW_SCALE = 0.0  # additive bps = scale * ewma_basis_bps
DEFAULT_EWMA_HALFLIFE_S = 30.0
DEFAULT_MICROPRICE_ALPHA = 0.0  # blend microprice into Binance ref mid
DEFAULT_IMBALANCE_SKEW_SCALE = 0.0  # additive bps = scale * imbalance ∈ [-1,1]


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


@dataclass(frozen=True)
class BasisFeatureConfig:
    """How basis / microprice features map into fair mid / skew."""

    enabled: bool = DEFAULT_BASIS_ENABLED
    fair_alpha: float = DEFAULT_FAIR_ALPHA
    basis_skew_scale: float = DEFAULT_BASIS_SKEW_SCALE
    ewma_halflife_s: float = DEFAULT_EWMA_HALFLIFE_S
    microprice_alpha: float = DEFAULT_MICROPRICE_ALPHA
    imbalance_skew_scale: float = DEFAULT_IMBALANCE_SKEW_SCALE

    @classmethod
    def from_env(cls) -> BasisFeatureConfig:
        """``DERIBIT_MM_BASIS_*`` — defaults keep LIVE path identical to today."""
        return cls(
            enabled=_env_bool("DERIBIT_MM_BASIS_FEATURES", DEFAULT_BASIS_ENABLED),
            fair_alpha=_env_float("DERIBIT_MM_BASIS_FAIR_ALPHA", DEFAULT_FAIR_ALPHA),
            basis_skew_scale=_env_float(
                "DERIBIT_MM_BASIS_SKEW_SCALE", DEFAULT_BASIS_SKEW_SCALE
            ),
            ewma_halflife_s=_env_float(
                "DERIBIT_MM_BASIS_EWMA_HALFLIFE_S", DEFAULT_EWMA_HALFLIFE_S
            ),
            microprice_alpha=_env_float(
                "DERIBIT_MM_BASIS_MICROPRICE_ALPHA", DEFAULT_MICROPRICE_ALPHA
            ),
            imbalance_skew_scale=_env_float(
                "DERIBIT_MM_BASIS_IMBALANCE_SKEW_SCALE", DEFAULT_IMBALANCE_SKEW_SCALE
            ),
        )


@dataclass(frozen=True)
class BasisSnapshot:
    """One-tick cross-venue feature vector."""

    deribit_mid: float
    binance_mid: float | None
    basis_bps: float | None
    ewma_basis_bps: float | None
    microprice: float | None
    imbalance: float | None  # (bid_sz - ask_sz) / (bid_sz + ask_sz)
    fair_mid: float
    skew_bps: float  # additive mid skew (positive → lower fair)


@dataclass
class BasisEwma:
    """Online EWMA of basis bps (half-life in seconds)."""

    halflife_s: float = DEFAULT_EWMA_HALFLIFE_S
    value: float | None = None
    _last_ts_ms: int | None = None

    def update(self, basis_bps: float, ts_ms: int | None = None) -> float:
        x = float(basis_bps)
        if self.value is None:
            self.value = x
            self._last_ts_ms = ts_ms
            return self.value
        hl = max(1e-6, float(self.halflife_s))
        if ts_ms is not None and self._last_ts_ms is not None:
            dt_s = max(0.0, (int(ts_ms) - int(self._last_ts_ms)) / 1000.0)
        else:
            dt_s = 1.0
        # α = 1 - 0.5^(dt/halflife)
        alpha = 1.0 - math.pow(0.5, dt_s / hl)
        alpha = min(1.0, max(0.0, alpha))
        self.value = alpha * x + (1.0 - alpha) * float(self.value)
        self._last_ts_ms = ts_ms
        return float(self.value)


def basis_bps(deribit_mid: float, binance_mid: float | None) -> float | None:
    """``(deribit - binance) / binance`` in bps. None if either mid invalid."""
    d = float(deribit_mid)
    if binance_mid is None:
        return None
    b = float(binance_mid)
    if not (d > 0.0 and b > 0.0):
        return None
    return (d - b) / b / BP


def microprice(
    bid: float | None,
    ask: float | None,
    bid_sz: float | None,
    ask_sz: float | None,
) -> float | None:
    """Size-weighted microprice; falls back to mid when sizes missing."""
    if bid is None or ask is None:
        return None
    b, a = float(bid), float(ask)
    if not (b > 0.0 and a > 0.0 and a >= b):
        return None
    bs = float(bid_sz) if bid_sz is not None else 0.0
    az = float(ask_sz) if ask_sz is not None else 0.0
    if bs + az <= 0.0:
        return 0.5 * (b + a)
    # Classic: (ask*bid_sz + bid*ask_sz) / (bid_sz + ask_sz)
    return (a * bs + b * az) / (bs + az)


def book_imbalance(
    bid_sz: float | None,
    ask_sz: float | None,
) -> float | None:
    """``(bid_sz - ask_sz) / (bid_sz + ask_sz)`` ∈ [-1, 1]."""
    if bid_sz is None or ask_sz is None:
        return None
    bs, az = float(bid_sz), float(ask_sz)
    if bs < 0.0 or az < 0.0:
        return None
    denom = bs + az
    if denom <= 0.0:
        return None
    return (bs - az) / denom


def blend_ref_mid(
    binance_mid: float | None,
    micro: float | None,
    *,
    microprice_alpha: float,
) -> float | None:
    """Blend Binance mid with microprice: ``(1-α)·mid + α·micro``."""
    if binance_mid is None or not (float(binance_mid) > 0.0):
        return None
    m = float(binance_mid)
    a = float(microprice_alpha)
    if a <= 0.0 or micro is None or not (float(micro) > 0.0):
        return m
    if a >= 1.0:
        return float(micro)
    return (1.0 - a) * m + a * float(micro)


def fair_mid_from_basis(
    deribit_mid: float,
    ref_mid: float | None,
    *,
    fair_alpha: float,
    skew_bps: float = 0.0,
) -> float:
    """``α·ref + (1-α)·deribit``, then apply additive skew (``fair * exp(-skew_bps·bp)``)."""
    d = float(deribit_mid)
    if not (d > 0.0):
        return d
    a = float(fair_alpha)
    fair = d
    if a > 0.0 and ref_mid is not None and float(ref_mid) > 0.0:
        r = float(ref_mid)
        fair = r if a >= 1.0 else a * r + (1.0 - a) * d
    s = float(skew_bps)
    if abs(s) > 0.0 and fair > 0.0:
        fair = fair * math.exp(-s * BP)
    return fair


def compute_basis_snapshot(
    deribit_mid: float,
    *,
    binance_mid: float | None = None,
    binance_bid: float | None = None,
    binance_ask: float | None = None,
    binance_bid_sz: float | None = None,
    binance_ask_sz: float | None = None,
    ewma: BasisEwma | None = None,
    ts_ms: int | None = None,
    config: BasisFeatureConfig | None = None,
) -> BasisSnapshot:
    """Build feature vector + fair mid. If ``config.enabled`` is False, fair = Deribit mid."""
    cfg = config or BasisFeatureConfig()
    d = float(deribit_mid)
    micro = microprice(binance_bid, binance_ask, binance_bid_sz, binance_ask_sz)
    imb = book_imbalance(binance_bid_sz, binance_ask_sz)
    ref = blend_ref_mid(binance_mid, micro, microprice_alpha=cfg.microprice_alpha)
    bb = basis_bps(d, ref if ref is not None else binance_mid)
    ewma_b: float | None = None
    if bb is not None and ewma is not None:
        ewma_b = ewma.update(bb, ts_ms)
    elif bb is not None:
        ewma_b = bb

    skew = 0.0
    if cfg.enabled:
        if ewma_b is not None and abs(cfg.basis_skew_scale) > 0.0:
            # Positive Deribit premium → skew quotes down (sell richness).
            skew += float(cfg.basis_skew_scale) * float(ewma_b)
        if imb is not None and abs(cfg.imbalance_skew_scale) > 0.0:
            # Bid-heavy Binance → lean our mid up (chase buy pressure).
            skew -= float(cfg.imbalance_skew_scale) * float(imb)

    if not cfg.enabled:
        fair = d
        skew = 0.0
    else:
        fair = fair_mid_from_basis(
            d,
            ref,
            fair_alpha=cfg.fair_alpha,
            skew_bps=skew,
        )

    return BasisSnapshot(
        deribit_mid=d,
        binance_mid=float(binance_mid) if binance_mid is not None else None,
        basis_bps=bb,
        ewma_basis_bps=ewma_b,
        microprice=micro,
        imbalance=imb,
        fair_mid=fair,
        skew_bps=skew,
    )


# ---------------------------------------------------------------------------
# Lightweight HVN helpers (NumPy; no tv_research Cython dependency)
# ---------------------------------------------------------------------------


def volume_profile_hvn(
    prices: list[float] | tuple[float, ...],
    volumes: list[float] | tuple[float, ...] | None = None,
    *,
    n_bins: int = 40,
    top_k: int = 3,
) -> tuple[list[float], list[float], float | None]:
    """Simple price histogram HVNs.

    Returns ``(hvn_prices, bin_volumes_at_hvn, poc_price)``.
    Local maxima of the histogram (top_k by volume) plus POC.
    """
    if not prices:
        return [], [], None
    px = [float(p) for p in prices if p is not None and float(p) > 0.0]
    if not px:
        return [], [], None
    if volumes is None:
        w = [1.0] * len(px)
    else:
        w = [max(0.0, float(v)) for v in volumes]
        if len(w) != len(px):
            n = min(len(w), len(px))
            px, w = px[:n], w[:n]
    lo, hi = min(px), max(px)
    if hi <= lo:
        return [lo], [sum(w)], lo
    bins = max(4, int(n_bins))
    width = (hi - lo) / bins
    hist = [0.0] * bins
    centers = [lo + (i + 0.5) * width for i in range(bins)]
    for p, v in zip(px, w):
        idx = int((p - lo) / width)
        if idx >= bins:
            idx = bins - 1
        if idx < 0:
            idx = 0
        hist[idx] += v
    poc_i = max(range(bins), key=lambda i: hist[i])
    # Local maxima
    peaks: list[tuple[float, int]] = []
    for i in range(bins):
        left = hist[i - 1] if i > 0 else -1.0
        right = hist[i + 1] if i + 1 < bins else -1.0
        if hist[i] > left and hist[i] >= right and hist[i] > 0.0:
            peaks.append((hist[i], i))
    peaks.sort(reverse=True)
    if not peaks:
        peaks = [(hist[poc_i], poc_i)]
    chosen = peaks[: max(1, int(top_k))]
    hvn_px = [centers[i] for _, i in chosen]
    hvn_vol = [hist[i] for _, i in chosen]
    return hvn_px, hvn_vol, centers[poc_i]


def dist_to_nearest_hvn_bps(mid: float, hvn_prices: list[float]) -> float | None:
    """Absolute distance from mid to nearest HVN in bps."""
    if not hvn_prices or not (float(mid) > 0.0):
        return None
    m = float(mid)
    best = min(abs(m - float(h)) / m / BP for h in hvn_prices)
    return best
