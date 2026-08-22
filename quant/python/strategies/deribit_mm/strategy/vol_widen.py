"""Short-horizon RV / range → AS half-spread widen + size scale.

Port of auto-research ``strategy_selector`` vol_widen idea:

    risk_z = max(0, (pred_abs − risk_median) / risk_iqr)
    half_spread += vol_widen_bps · min(risk_z, 4)

Here ``pred_abs`` is replaced by a realized short-horizon proxy from recent
mids / prints (window 5–30s): max(mid RV, mid/print range) in bps. Baseline
median / IQR come from a rolling deque of those proxies (or env fallbacks).

Pure helpers behind ``DERIBIT_MM_RV_WIDEN=1`` (default **off**). Engine wiring
is optional — see ``research/RV_WIDEN_AS.md``. Does **not** touch toxicity.
"""

from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass
from typing import Deque, Iterable, Protocol, Sequence

BP = 1e-4

# Env: DERIBIT_MM_RV_WIDEN=1 enables; remaining DERIBIT_MM_RV_WIDEN_* tune knobs.
DEFAULT_ENABLED = False
DEFAULT_WINDOW_S = 15.0
DEFAULT_BASELINE_S = 300.0
DEFAULT_WIDEN_BPS = 2.0
DEFAULT_RISK_Z_CAP = 4.0
DEFAULT_MIN_MIDS = 5
DEFAULT_MIN_BASELINE = 8
DEFAULT_FALLBACK_MEDIAN_BPS = 2.0
DEFAULT_FALLBACK_IQR_BPS = 1.0
DEFAULT_SIZE_FLOOR = 0.25
DEFAULT_SIZE_Z_SCALE = 0.20
DEFAULT_SIGMA_Z_SCALE = 0.10
DEFAULT_MAX_MIDS = 512
DEFAULT_MAX_PRINTS = 512
DEFAULT_MAX_BASELINE = 256


class _HasTsMid(Protocol):
    ts: float
    mid: float


class _HasTsPrice(Protocol):
    ts: float
    price: float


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


def rv_widen_enabled() -> bool:
    """``DERIBIT_MM_RV_WIDEN=1`` turns short-horizon RV widen on (default off)."""
    return _env_bool("DERIBIT_MM_RV_WIDEN", DEFAULT_ENABLED)


@dataclass(frozen=True)
class RvWidenConfig:
    """Env-driven knobs for short-horizon RV / range widen + size."""

    enabled: bool = DEFAULT_ENABLED
    window_s: float = DEFAULT_WINDOW_S
    baseline_s: float = DEFAULT_BASELINE_S
    widen_bps: float = DEFAULT_WIDEN_BPS
    risk_z_cap: float = DEFAULT_RISK_Z_CAP
    min_mids: int = DEFAULT_MIN_MIDS
    min_baseline: int = DEFAULT_MIN_BASELINE
    fallback_median_bps: float = DEFAULT_FALLBACK_MEDIAN_BPS
    fallback_iqr_bps: float = DEFAULT_FALLBACK_IQR_BPS
    size_floor: float = DEFAULT_SIZE_FLOOR
    size_z_scale: float = DEFAULT_SIZE_Z_SCALE
    sigma_z_scale: float = DEFAULT_SIGMA_Z_SCALE

    @classmethod
    def from_env(cls) -> RvWidenConfig:
        """Load ``DERIBIT_MM_RV_WIDEN`` / ``DERIBIT_MM_RV_WIDEN_*`` knobs."""
        window = _env_float("DERIBIT_MM_RV_WIDEN_WINDOW_S", DEFAULT_WINDOW_S)
        window = min(30.0, max(5.0, window))
        return cls(
            enabled=rv_widen_enabled(),
            window_s=window,
            baseline_s=max(
                window, _env_float("DERIBIT_MM_RV_WIDEN_BASELINE_S", DEFAULT_BASELINE_S)
            ),
            widen_bps=max(0.0, _env_float("DERIBIT_MM_RV_WIDEN_BPS", DEFAULT_WIDEN_BPS)),
            risk_z_cap=max(
                0.0, _env_float("DERIBIT_MM_RV_WIDEN_Z_CAP", DEFAULT_RISK_Z_CAP)
            ),
            min_mids=max(2, _env_int("DERIBIT_MM_RV_WIDEN_MIN_MIDS", DEFAULT_MIN_MIDS)),
            min_baseline=max(
                2, _env_int("DERIBIT_MM_RV_WIDEN_MIN_BASELINE", DEFAULT_MIN_BASELINE)
            ),
            fallback_median_bps=max(
                1e-9,
                _env_float(
                    "DERIBIT_MM_RV_WIDEN_FALLBACK_MEDIAN_BPS", DEFAULT_FALLBACK_MEDIAN_BPS
                ),
            ),
            fallback_iqr_bps=max(
                1e-9,
                _env_float(
                    "DERIBIT_MM_RV_WIDEN_FALLBACK_IQR_BPS", DEFAULT_FALLBACK_IQR_BPS
                ),
            ),
            size_floor=min(
                1.0,
                max(0.0, _env_float("DERIBIT_MM_RV_WIDEN_SIZE_FLOOR", DEFAULT_SIZE_FLOOR)),
            ),
            size_z_scale=max(
                0.0, _env_float("DERIBIT_MM_RV_WIDEN_SIZE_Z_SCALE", DEFAULT_SIZE_Z_SCALE)
            ),
            sigma_z_scale=max(
                0.0,
                _env_float("DERIBIT_MM_RV_WIDEN_SIGMA_Z_SCALE", DEFAULT_SIGMA_Z_SCALE),
            ),
        )


@dataclass(frozen=True)
class MidSample:
    """Book mid observation at ``ts`` (seconds; consistent clock with prints)."""

    ts: float
    mid: float


@dataclass(frozen=True)
class PrintSample:
    """Aggressor print price for range (size/side unused for RV proxy)."""

    ts: float
    price: float


@dataclass(frozen=True)
class RvWidenDecision:
    """Recommendation: add to AS half-spread (bps), scale size / sigma."""

    risk_z: float
    rv_bps: float
    range_bps: float
    risk_proxy_bps: float
    risk_median_bps: float
    risk_iqr_bps: float
    widen_half_spread_bps: float
    size_mult: float
    sigma_mult: float
    reason: str = ""


_NEUTRAL = RvWidenDecision(
    risk_z=0.0,
    rv_bps=0.0,
    range_bps=0.0,
    risk_proxy_bps=0.0,
    risk_median_bps=0.0,
    risk_iqr_bps=0.0,
    widen_half_spread_bps=0.0,
    size_mult=1.0,
    sigma_mult=1.0,
    reason="disabled",
)


def _window_items(
    items: Sequence[_HasTsMid] | Sequence[_HasTsPrice],
    *,
    now: float,
    window_s: float,
) -> list:
    lo = float(now) - max(0.0, float(window_s))
    out = []
    for it in items:
        ts = float(getattr(it, "ts", float("nan")))
        if math.isfinite(ts) and ts <= float(now) + 1e-12 and ts >= lo:
            out.append(it)
    return out


def mid_rv_bps(
    mids: Sequence[_HasTsMid],
    *,
    now: float,
    window_s: float,
) -> float:
    """Short-horizon mid RV in bps: ``1e4 · √Σ (Δlog mid)²`` over the window."""
    win = _window_items(mids, now=now, window_s=window_s)
    if len(win) < 2:
        return 0.0
    win = sorted(win, key=lambda m: float(m.ts))
    acc = 0.0
    prev = float(win[0].mid)
    if not math.isfinite(prev) or prev <= 0.0:
        return 0.0
    for sample in win[1:]:
        mid = float(sample.mid)
        if not math.isfinite(mid) or mid <= 0.0:
            continue
        r = math.log(mid / prev)
        if math.isfinite(r):
            acc += r * r
        prev = mid
    if acc <= 0.0:
        return 0.0
    return math.sqrt(acc) / BP


def mid_range_bps(
    mids: Sequence[_HasTsMid],
    *,
    now: float,
    window_s: float,
) -> float:
    """``(high/low − 1) · 1e4`` over mids in the window (mm_information range_bps)."""
    win = _window_items(mids, now=now, window_s=window_s)
    vals = [float(m.mid) for m in win if math.isfinite(float(m.mid)) and float(m.mid) > 0.0]
    if len(vals) < 2:
        return 0.0
    lo = min(vals)
    hi = max(vals)
    if lo <= 0.0:
        return 0.0
    return (hi / lo - 1.0) / BP


def print_range_bps(
    prints: Sequence[_HasTsPrice],
    *,
    now: float,
    window_s: float,
) -> float:
    """High/low range of print prices in bps (optional tape enrichment)."""
    win = _window_items(prints, now=now, window_s=window_s)
    vals = [
        float(p.price)
        for p in win
        if math.isfinite(float(p.price)) and float(p.price) > 0.0
    ]
    if len(vals) < 2:
        return 0.0
    lo = min(vals)
    hi = max(vals)
    if lo <= 0.0:
        return 0.0
    return (hi / lo - 1.0) / BP


def risk_proxy_bps(
    mids: Sequence[_HasTsMid],
    prints: Sequence[_HasTsPrice] | None = None,
    *,
    now: float,
    window_s: float,
) -> tuple[float, float, float]:
    """Return ``(proxy, rv_bps, range_bps)`` with ``proxy = max(rv, range)``."""
    rv = mid_rv_bps(mids, now=now, window_s=window_s)
    rng = mid_range_bps(mids, now=now, window_s=window_s)
    if prints:
        rng = max(rng, print_range_bps(prints, now=now, window_s=window_s))
    proxy = max(rv, rng)
    return float(proxy), float(rv), float(rng)


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    q = min(1.0, max(0.0, float(q)))
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    w = pos - lo
    return float(sorted_vals[lo]) * (1.0 - w) + float(sorted_vals[hi]) * w


def baseline_median_iqr(
    history_bps: Sequence[float],
    *,
    fallback_median: float,
    fallback_iqr: float,
    min_baseline: int,
) -> tuple[float, float]:
    """Median / IQR of prior risk-proxy samples; env fallbacks when thin."""
    vals = sorted(
        float(v) for v in history_bps if math.isfinite(float(v)) and float(v) >= 0.0
    )
    if len(vals) < max(2, int(min_baseline)):
        return float(fallback_median), max(1e-9, float(fallback_iqr))
    med = _percentile(vals, 0.5)
    q75 = _percentile(vals, 0.75)
    q25 = _percentile(vals, 0.25)
    iqr = max(1e-9, q75 - q25)
    if not math.isfinite(med):
        med = float(fallback_median)
    return float(med), float(iqr)


def risk_z_from_proxy(
    proxy_bps: float,
    median_bps: float,
    iqr_bps: float,
    *,
    z_cap: float = DEFAULT_RISK_Z_CAP,
) -> float:
    """``max(0, (proxy − median) / iqr)`` capped — matches strategy_selector."""
    iqr = max(1e-9, float(iqr_bps))
    z = (float(proxy_bps) - float(median_bps)) / iqr
    if not math.isfinite(z):
        return 0.0
    z = max(0.0, z)
    cap = max(0.0, float(z_cap))
    return min(z, cap) if cap > 0.0 else z


def size_mult_from_z(
    risk_z: float,
    *,
    size_floor: float = DEFAULT_SIZE_FLOOR,
    size_z_scale: float = DEFAULT_SIZE_Z_SCALE,
) -> float:
    """Shrink clip as ``max(floor, 1 − scale · risk_z)``."""
    floor = min(1.0, max(0.0, float(size_floor)))
    mult = 1.0 - max(0.0, float(size_z_scale)) * max(0.0, float(risk_z))
    if not math.isfinite(mult):
        return 1.0
    return max(floor, min(1.0, mult))


def sigma_mult_from_z(
    risk_z: float,
    *,
    sigma_z_scale: float = DEFAULT_SIGMA_Z_SCALE,
) -> float:
    """``1 + scale · risk_z`` — bumps AS σ / reservation risk."""
    m = 1.0 + max(0.0, float(sigma_z_scale)) * max(0.0, float(risk_z))
    return m if math.isfinite(m) and m > 0.0 else 1.0


def evaluate_rv_widen(
    mids: Sequence[_HasTsMid],
    prints: Sequence[_HasTsPrice] | None = None,
    *,
    now: float,
    config: RvWidenConfig | None = None,
    baseline_history_bps: Sequence[float] | None = None,
) -> RvWidenDecision:
    """Compute risk_z / widen / size / sigma mult from a mid(/print) window.

    When ``config.enabled`` is false, returns a neutral decision (size/sigma 1,
    widen 0). Callers that must respect the flag should gate here.
    """
    cfg = config or RvWidenConfig.from_env()
    if not cfg.enabled:
        return _NEUTRAL

    win_mids = _window_items(mids, now=now, window_s=cfg.window_s)
    if len(win_mids) < cfg.min_mids:
        return RvWidenDecision(
            risk_z=0.0,
            rv_bps=0.0,
            range_bps=0.0,
            risk_proxy_bps=0.0,
            risk_median_bps=cfg.fallback_median_bps,
            risk_iqr_bps=cfg.fallback_iqr_bps,
            widen_half_spread_bps=0.0,
            size_mult=1.0,
            sigma_mult=1.0,
            reason="thin_mids",
        )

    proxy, rv, rng = risk_proxy_bps(
        mids, prints, now=now, window_s=cfg.window_s
    )
    med, iqr = baseline_median_iqr(
        baseline_history_bps or (),
        fallback_median=cfg.fallback_median_bps,
        fallback_iqr=cfg.fallback_iqr_bps,
        min_baseline=cfg.min_baseline,
    )
    z = risk_z_from_proxy(proxy, med, iqr, z_cap=cfg.risk_z_cap)
    widen = float(cfg.widen_bps) * z
    sm = size_mult_from_z(z, size_floor=cfg.size_floor, size_z_scale=cfg.size_z_scale)
    sg = sigma_mult_from_z(z, sigma_z_scale=cfg.sigma_z_scale)
    reason = "rv_widen" if widen > 0.0 or sm < 1.0 - 1e-12 else "calm"
    return RvWidenDecision(
        risk_z=float(z),
        rv_bps=float(rv),
        range_bps=float(rng),
        risk_proxy_bps=float(proxy),
        risk_median_bps=float(med),
        risk_iqr_bps=float(iqr),
        widen_half_spread_bps=float(widen),
        size_mult=float(sm),
        sigma_mult=float(sg),
        reason=reason,
    )


def apply_rv_widen_half_spread(half_spread_bps: float, decision: RvWidenDecision) -> float:
    """Add ``decision.widen_half_spread_bps`` to an AS half-spread in **bps**."""
    hs = float(half_spread_bps)
    if not math.isfinite(hs) or hs < 0.0:
        hs = 0.0
    add = float(decision.widen_half_spread_bps)
    if not math.isfinite(add) or add <= 0.0:
        return hs
    return hs + add


def apply_rv_widen_size(qty_btc: float, decision: RvWidenDecision) -> float:
    """Scale base clip by ``decision.size_mult`` (never negative)."""
    q = float(qty_btc)
    if not math.isfinite(q) or q <= 0.0:
        return 0.0
    m = float(decision.size_mult)
    if not math.isfinite(m) or m <= 0.0:
        return 0.0
    return q * m


def apply_rv_widen_sigma(sigma: float, decision: RvWidenDecision) -> float:
    """Scale AS relative vol by ``decision.sigma_mult``."""
    s = float(sigma)
    if not math.isfinite(s) or s < 0.0:
        s = 0.0
    m = float(decision.sigma_mult)
    if not math.isfinite(m) or m <= 0.0:
        return s
    return s * m


class RvWidenTracker:
    """Online mids / prints + rolling risk-proxy baseline for Agent E.

    Safe to construct always; when ``config.enabled`` is false, ``evaluate`` is
    neutral. Typical hook (behind env flag)::

        tr = RvWidenTracker.from_env()
        tr.push_mid(ts, mid)
        d = tr.evaluate(now=ts)
        half = apply_rv_widen_half_spread(half_bps, d)
        qty = apply_rv_widen_size(qtybtc, d)
        vol = apply_rv_widen_sigma(vol, d)
    """

    def __init__(self, config: RvWidenConfig | None = None) -> None:
        self.config = config or RvWidenConfig.from_env()
        self._mids: Deque[MidSample] = deque(maxlen=DEFAULT_MAX_MIDS)
        self._prints: Deque[PrintSample] = deque(maxlen=DEFAULT_MAX_PRINTS)
        self._baseline: Deque[tuple[float, float]] = deque(maxlen=DEFAULT_MAX_BASELINE)
        self._last_proxy_ts: float = float("-inf")

    @classmethod
    def from_env(cls) -> RvWidenTracker:
        return cls(RvWidenConfig.from_env())

    def clear(self) -> None:
        self._mids.clear()
        self._prints.clear()
        self._baseline.clear()
        self._last_proxy_ts = float("-inf")

    def push_mid(self, ts: float, mid: float) -> None:
        m = float(mid)
        if not math.isfinite(m) or m <= 0.0 or not math.isfinite(ts):
            return
        self._mids.append(MidSample(ts=float(ts), mid=m))

    def push_print(self, ts: float, price: float) -> None:
        px = float(price)
        if not math.isfinite(px) or px <= 0.0 or not math.isfinite(ts):
            return
        self._prints.append(PrintSample(ts=float(ts), price=px))

    def evaluate(self, now: float | None = None) -> RvWidenDecision:
        if now is None:
            if self._mids:
                now = float(self._mids[-1].ts)
            elif self._prints:
                now = float(self._prints[-1].ts)
            else:
                return (
                    _NEUTRAL
                    if not self.config.enabled
                    else RvWidenDecision(
                        risk_z=0.0,
                        rv_bps=0.0,
                        range_bps=0.0,
                        risk_proxy_bps=0.0,
                        risk_median_bps=self.config.fallback_median_bps,
                        risk_iqr_bps=self.config.fallback_iqr_bps,
                        widen_half_spread_bps=0.0,
                        size_mult=1.0,
                        sigma_mult=1.0,
                        reason="empty",
                    )
                )
        now_f = float(now)
        self._trim(now_f)
        history = [v for (t, v) in self._baseline if t < now_f - 1e-12]
        decision = evaluate_rv_widen(
            list(self._mids),
            list(self._prints),
            now=now_f,
            config=self.config,
            baseline_history_bps=history,
        )
        # Record proxy for future baselines (once per ~window/2 to avoid flood).
        if (
            self.config.enabled
            and decision.reason not in ("disabled", "thin_mids", "empty")
            and math.isfinite(decision.risk_proxy_bps)
            and decision.risk_proxy_bps >= 0.0
            and now_f - self._last_proxy_ts >= 0.5 * float(self.config.window_s)
        ):
            self._baseline.append((now_f, float(decision.risk_proxy_bps)))
            self._last_proxy_ts = now_f
        return decision

    def _trim(self, now: float) -> None:
        cfg = self.config
        mid_lo = now - 2.0 * float(cfg.window_s)
        base_lo = now - float(cfg.baseline_s)
        while self._mids and float(self._mids[0].ts) < mid_lo:
            self._mids.popleft()
        while self._prints and float(self._prints[0].ts) < mid_lo:
            self._prints.popleft()
        while self._baseline and float(self._baseline[0][0]) < base_lo:
            self._baseline.popleft()


def mids_from_dicts(rows: Iterable[dict]) -> list[MidSample]:
    """Best-effort parse of ``ts``/``mid`` (or ``price``) dict rows."""
    out: list[MidSample] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        ts_raw = row.get("ts", row.get("timestamp", row.get("time")))
        mid_raw = row.get("mid", row.get("price", row.get("close")))
        if ts_raw is None or mid_raw is None:
            continue
        try:
            ts = float(ts_raw)
            mid = float(mid_raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(ts) and math.isfinite(mid) and mid > 0.0:
            out.append(MidSample(ts=ts, mid=mid))
    return out
