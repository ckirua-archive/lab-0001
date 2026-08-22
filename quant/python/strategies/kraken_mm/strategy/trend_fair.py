"""VWAP / EMA / HMA regime regulator → quote skew + inventory target.

Additive overlay (default **OFF**). Does not replace ``fair_mid`` / Cartea MO-α /
``vol_widen``. Kraken mirror of deribit_mm.strategy.trend_fair. Sign convention matches inventory skew: **positive ``skew_bps``
pushes reservation fair down** (sell into richness).

Env master: ``KRAKEN_MM_TREND_FAIR=1`` (default **off** — enable only after Deribit paper passes).
"""

from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass
from typing import Deque, Iterable, Literal, Mapping, Sequence

BP = 1e-4

Regime = Literal["neutral", "reversion", "momentum"]

DEFAULT_ENABLED = False
DEFAULT_VWAP_WINDOW_S = 900.0  # 15m
DEFAULT_EMA_HALFLIFE_S = 60.0
DEFAULT_HMA_PERIOD_S = 10.0
DEFAULT_SIGMA_HALFLIFE_S = 30.0
DEFAULT_SIGMA_FLOOR_BPS = 0.5
DEFAULT_Z_ENTER = 1.0
DEFAULT_Z_MAX = 4.0
DEFAULT_Z_SCALE = 1.5
DEFAULT_K_Q = 1.5
DEFAULT_K_W = 1.0
DEFAULT_MOM_SCALE = 0.25
DEFAULT_Q_MAX_FRAC = 0.35
DEFAULT_BAYES = True
DEFAULT_SIGMA_VWAP_MULT = 2.0
DEFAULT_MIN_PRINTS = 3
DEFAULT_MIN_MIDS = 5
DEFAULT_MID_SAMPLE_S = 0.5
DEFAULT_MAX_PRINTS = 4096
DEFAULT_MAX_MIDS = 2048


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


def trend_fair_enabled() -> bool:
    """``KRAKEN_MM_TREND_FAIR=1`` turns the regulator on (default off)."""
    return _env_bool("KRAKEN_MM_TREND_FAIR", DEFAULT_ENABLED)


@dataclass(frozen=True)
class TrendFairConfig:
    """Env-driven knobs for the VWAP/EMA/HMA regime overlay."""

    enabled: bool = DEFAULT_ENABLED
    vwap_window_s: float = DEFAULT_VWAP_WINDOW_S
    ema_halflife_s: float = DEFAULT_EMA_HALFLIFE_S
    hma_period_s: float = DEFAULT_HMA_PERIOD_S
    sigma_halflife_s: float = DEFAULT_SIGMA_HALFLIFE_S
    sigma_floor_bps: float = DEFAULT_SIGMA_FLOOR_BPS
    z_enter: float = DEFAULT_Z_ENTER
    z_max: float = DEFAULT_Z_MAX
    z_scale: float = DEFAULT_Z_SCALE
    k_q: float = DEFAULT_K_Q
    k_w: float = DEFAULT_K_W
    mom_scale: float = DEFAULT_MOM_SCALE
    q_max_frac: float = DEFAULT_Q_MAX_FRAC
    bayes: bool = DEFAULT_BAYES
    sigma_vwap_mult: float = DEFAULT_SIGMA_VWAP_MULT
    min_prints: int = DEFAULT_MIN_PRINTS
    min_mids: int = DEFAULT_MIN_MIDS
    mid_sample_s: float = DEFAULT_MID_SAMPLE_S

    @classmethod
    def from_env(cls) -> TrendFairConfig:
        return cls(
            enabled=trend_fair_enabled(),
            vwap_window_s=max(
                60.0, _env_float("KRAKEN_MM_TREND_VWAP_WINDOW_S", DEFAULT_VWAP_WINDOW_S)
            ),
            ema_halflife_s=max(
                1.0, _env_float("KRAKEN_MM_TREND_EMA_HALFLIFE_S", DEFAULT_EMA_HALFLIFE_S)
            ),
            hma_period_s=max(
                1.0, _env_float("KRAKEN_MM_TREND_HMA_PERIOD_S", DEFAULT_HMA_PERIOD_S)
            ),
            sigma_halflife_s=max(
                1.0,
                _env_float("KRAKEN_MM_TREND_SIGMA_HALFLIFE_S", DEFAULT_SIGMA_HALFLIFE_S),
            ),
            sigma_floor_bps=max(
                1e-6,
                _env_float("KRAKEN_MM_TREND_SIGMA_FLOOR_BPS", DEFAULT_SIGMA_FLOOR_BPS),
            ),
            z_enter=max(0.0, _env_float("KRAKEN_MM_TREND_Z_ENTER", DEFAULT_Z_ENTER)),
            z_max=max(0.5, _env_float("KRAKEN_MM_TREND_Z_MAX", DEFAULT_Z_MAX)),
            z_scale=max(1e-6, _env_float("KRAKEN_MM_TREND_Z_SCALE", DEFAULT_Z_SCALE)),
            k_q=max(0.0, _env_float("KRAKEN_MM_TREND_K_Q", DEFAULT_K_Q)),
            k_w=max(0.0, _env_float("KRAKEN_MM_TREND_K_W", DEFAULT_K_W)),
            mom_scale=min(
                1.0, max(0.0, _env_float("KRAKEN_MM_TREND_MOM_SCALE", DEFAULT_MOM_SCALE))
            ),
            q_max_frac=min(
                1.0,
                max(0.0, _env_float("KRAKEN_MM_TREND_Q_MAX_FRAC", DEFAULT_Q_MAX_FRAC)),
            ),
            bayes=_env_bool("KRAKEN_MM_TREND_BAYES", DEFAULT_BAYES),
            sigma_vwap_mult=max(
                0.1,
                _env_float("KRAKEN_MM_TREND_SIGMA_VWAP_MULT", DEFAULT_SIGMA_VWAP_MULT),
            ),
            min_prints=max(1, _env_int("KRAKEN_MM_TREND_MIN_PRINTS", DEFAULT_MIN_PRINTS)),
            min_mids=max(2, _env_int("KRAKEN_MM_TREND_MIN_MIDS", DEFAULT_MIN_MIDS)),
            mid_sample_s=max(
                0.05, _env_float("KRAKEN_MM_TREND_MID_SAMPLE_S", DEFAULT_MID_SAMPLE_S)
            ),
        )


@dataclass(frozen=True)
class TrendFairSnapshot:
    """One evaluation of the trend / fair regulator."""

    regime: Regime
    z: float
    z_fair: float
    skew_bps: float
    q_target_frac: float
    width_pad_bps: float
    fair_bayes: float
    vwap: float
    ema: float
    hma: float
    sigma_bps: float
    hma_ema_gap_bps: float
    reason: str = ""


_NEUTRAL = TrendFairSnapshot(
    regime="neutral",
    z=0.0,
    z_fair=0.0,
    skew_bps=0.0,
    q_target_frac=0.0,
    width_pad_bps=0.0,
    fair_bayes=0.0,
    vwap=0.0,
    ema=0.0,
    hma=0.0,
    sigma_bps=0.0,
    hma_ema_gap_bps=0.0,
    reason="disabled",
)


def ema_alpha(halflife_s: float, dt_s: float) -> float:
    """EMA blend weight for elapsed ``dt_s`` given half-life seconds."""
    hl = max(1e-9, float(halflife_s))
    dt = max(0.0, float(dt_s))
    if dt <= 0.0:
        return 0.0
    return 1.0 - math.exp(-math.log(2.0) * dt / hl)


def update_ema(prev: float | None, value: float, *, halflife_s: float, dt_s: float) -> float:
    """Causal EMA update; seeds to ``value`` when ``prev`` is None."""
    v = float(value)
    if prev is None or not math.isfinite(float(prev)):
        return v
    a = ema_alpha(halflife_s, dt_s)
    return float(prev) * (1.0 - a) + v * a


def wma(values: Sequence[float], period: int) -> float | None:
    """Weighted moving average of the last ``period`` samples (oldest weight 1)."""
    n = int(period)
    if n < 1 or len(values) < n:
        return None
    window = values[-n:]
    denom = n * (n + 1) / 2.0
    if denom <= 0.0:
        return None
    total = 0.0
    for i, v in enumerate(window, start=1):
        total += float(i) * float(v)
    return total / denom


def hull_moving_average(values: Sequence[float], period: int) -> float | None:
    """Hull MA on a causal sample buffer (needs ``period`` points)."""
    n = max(2, int(period))
    if len(values) < n:
        return None
    half = max(1, int(round(n / 2.0)))
    sqrt_n = max(1, int(round(math.sqrt(n))))
    raw: list[float] = []
    for end in range(n, len(values) + 1):
        chunk = values[:end]
        w_half = wma(chunk, half)
        w_full = wma(chunk, n)
        if w_half is None or w_full is None:
            continue
        raw.append(2.0 * w_half - w_full)
    if len(raw) < sqrt_n:
        w_half = wma(values, half)
        w_full = wma(values, n)
        if w_half is None or w_full is None:
            return None
        return float(2.0 * w_half - w_full)
    return wma(raw, sqrt_n)


def clip_z(z: float, z_max: float) -> float:
    cap = max(0.0, float(z_max))
    zf = float(z)
    if not math.isfinite(zf):
        return 0.0
    if cap <= 0.0:
        return zf
    return max(-cap, min(cap, zf))


def bayesian_fair(
    mid: float,
    vwap: float,
    *,
    sigma: float,
    sigma_vwap: float,
) -> float:
    """Normal–Normal conjugate posterior mean of fair.

    Prior: VWAP with precision ``τ0 = 1/σ_vwap²``. Observation: mid with
    ``τ = 1/σ²``. Limits: ``τ→∞`` → mid, ``τ→0`` → VWAP.
    """
    m = float(mid)
    v = float(vwap)
    sig = max(1e-12, float(sigma))
    sig_v = max(1e-12, float(sigma_vwap))
    if not math.isfinite(m) or m <= 0.0:
        return v if math.isfinite(v) and v > 0.0 else 0.0
    if not math.isfinite(v) or v <= 0.0:
        return m
    tau = 1.0 / (sig * sig)
    tau0 = 1.0 / (sig_v * sig_v)
    denom = tau0 + tau
    if denom <= 0.0 or not math.isfinite(denom):
        return m
    return (tau0 * v + tau * m) / denom


def classify_regime(
    z: float,
    hma_ema_gap: float,
    *,
    z_enter: float,
) -> Regime:
    """Reversion when extension fades; momentum when HMA–EMA agrees with z."""
    zf = float(z)
    gap = float(hma_ema_gap)
    enter = max(0.0, float(z_enter))
    if not math.isfinite(zf) or abs(zf) < enter - 1e-15:
        return "neutral"
    if not math.isfinite(gap) or gap == 0.0 or zf == 0.0:
        return "neutral"
    if (gap > 0.0) != (zf > 0.0):
        return "reversion"
    return "momentum"


def compute_outputs(
    *,
    regime: Regime,
    z: float,
    z_fair: float,
    config: TrendFairConfig,
) -> tuple[float, float, float]:
    """Return ``(skew_bps, q_target_frac, width_pad_bps)`` for the regime."""
    cfg = config
    zc = clip_z(z_fair if cfg.bayes else z, cfg.z_max)
    if regime == "neutral":
        return 0.0, 0.0, 0.0
    if regime == "reversion":
        skew = float(cfg.k_q) * zc
        q_frac = -float(cfg.q_max_frac) * math.tanh(zc / float(cfg.z_scale))
        return float(skew), float(q_frac), 0.0
    skew = float(cfg.k_q) * zc * float(cfg.mom_scale)
    pad = float(cfg.k_w) * abs(float(z))
    return float(skew), 0.0, float(pad)


def rolling_vwap(
    prints: Sequence[tuple[float, float, float]],
    *,
    now: float,
    window_s: float,
) -> float | None:
    """Notional-weighted VWAP over ``(ts, price, size)`` prints in the window."""
    lo = float(now) - max(0.0, float(window_s))
    num = 0.0
    den = 0.0
    for ts, px, sz in prints:
        if not (math.isfinite(ts) and ts <= float(now) + 1e-9 and ts >= lo):
            continue
        p = float(px)
        s = abs(float(sz))
        if not (math.isfinite(p) and p > 0.0 and math.isfinite(s) and s > 0.0):
            continue
        num += p * s
        den += s
    if den <= 0.0:
        return None
    out = num / den
    return out if math.isfinite(out) and out > 0.0 else None


def mid_time_vwap(
    mids: Sequence[tuple[float, float]],
    *,
    now: float,
    window_s: float,
) -> float | None:
    """Fallback time-weighted mid average when the tape is thin."""
    lo = float(now) - max(0.0, float(window_s))
    pts = [
        (float(ts), float(mid))
        for ts, mid in mids
        if math.isfinite(ts)
        and ts <= float(now) + 1e-9
        and ts >= lo
        and math.isfinite(mid)
        and mid > 0.0
    ]
    if len(pts) < 2:
        if len(pts) == 1:
            return pts[0][1]
        return None
    pts.sort(key=lambda x: x[0])
    area = 0.0
    dur = 0.0
    for i in range(len(pts) - 1):
        t0, m0 = pts[i]
        t1, _m1 = pts[i + 1]
        dt = max(0.0, t1 - t0)
        area += m0 * dt
        dur += dt
    t_last, m_last = pts[-1]
    dt_tail = max(0.0, float(now) - t_last)
    area += m_last * dt_tail
    dur += dt_tail
    if dur <= 0.0:
        return m_last
    out = area / dur
    return out if math.isfinite(out) and out > 0.0 else None


def apply_trend_fair_reservation(
    reservation: float,
    mid: float,
    snap: TrendFairSnapshot,
) -> float:
    """Shift reservation by inventory-skew convention: positive → push fair down.

    ``r' = r − mid · skew_bps · BP``.
    """
    r = float(reservation)
    m = float(mid)
    if not math.isfinite(r) or not math.isfinite(m) or m <= 0.0:
        return r
    skew = float(snap.skew_bps)
    if not math.isfinite(skew) or skew == 0.0:
        return r
    out = r - m * skew * BP
    return float(out) if math.isfinite(out) else r


def apply_trend_fair_half_spread(half_spread_bps: float, snap: TrendFairSnapshot) -> float:
    """Add momentum ``width_pad_bps`` to the AS half-spread (bps)."""
    h = float(half_spread_bps)
    if not math.isfinite(h):
        h = 0.0
    pad = max(0.0, float(snap.width_pad_bps))
    if not math.isfinite(pad) or pad <= 0.0:
        return h
    return h + pad


def q_target_btc(snap: TrendFairSnapshot, soft_btc: float) -> float:
    """Map fractional target onto soft-band coin units (BTC or ETH)."""
    soft = float(soft_btc)
    if not math.isfinite(soft) or soft <= 0.0:
        return 0.0
    frac = float(snap.q_target_frac)
    if not math.isfinite(frac) or frac == 0.0:
        return 0.0
    return soft * frac


def q_target_coin(snap: TrendFairSnapshot, soft_coin: float) -> float:
    """Alias of ``q_target_btc`` for Kraken coin-denominated bands."""
    return q_target_btc(snap, soft_coin)


class TrendFairTracker:
    """Online VWAP / EMA / HMA / σ tracker → ``TrendFairSnapshot``.

    Safe to construct always; when disabled, ``evaluate`` is neutral.
    """

    def __init__(self, config: TrendFairConfig | None = None) -> None:
        self.config = config or TrendFairConfig.from_env()
        self._prints: Deque[tuple[float, float, float]] = deque(maxlen=DEFAULT_MAX_PRINTS)
        self._mids: Deque[tuple[float, float]] = deque(maxlen=DEFAULT_MAX_MIDS)
        self._ema: float | None = None
        self._ema_ts: float | None = None
        self._sigma_var: float | None = None
        self._sigma_ts: float | None = None
        self._last_sigma_mid: float | None = None
        self._last_sigma_mid_ts: float | None = None
        self._last_mid_sample_ts: float = float("-inf")

    @classmethod
    def from_env(cls) -> TrendFairTracker:
        return cls(TrendFairConfig.from_env())

    def clear(self) -> None:
        self._prints.clear()
        self._mids.clear()
        self._ema = None
        self._ema_ts = None
        self._sigma_var = None
        self._sigma_ts = None
        self._last_sigma_mid = None
        self._last_sigma_mid_ts = None
        self._last_mid_sample_ts = float("-inf")

    def push_print(self, ts: float, price: float, size: float = 1.0) -> None:
        px = float(price)
        sz = abs(float(size))
        if not (math.isfinite(ts) and math.isfinite(px) and px > 0.0 and math.isfinite(sz)):
            return
        if sz <= 0.0:
            sz = 1.0
        self._prints.append((float(ts), px, sz))

    def push_mid(self, ts: float, mid: float) -> None:
        m = float(mid)
        t = float(ts)
        if not (math.isfinite(t) and math.isfinite(m) and m > 0.0):
            return
        cfg = self.config
        if t - self._last_mid_sample_ts >= float(cfg.mid_sample_s) - 1e-12:
            self._mids.append((t, m))
            self._last_mid_sample_ts = t
        if self._ema_ts is None:
            self._ema = m
            self._ema_ts = t
        else:
            dt = max(0.0, t - float(self._ema_ts))
            self._ema = update_ema(
                self._ema, m, halflife_s=cfg.ema_halflife_s, dt_s=dt
            )
            self._ema_ts = t
        self._update_sigma(t, m)

    def _update_sigma(self, ts: float, mid: float) -> None:
        cfg = self.config
        if self._last_sigma_mid is None or self._last_sigma_mid_ts is None:
            self._last_sigma_mid = mid
            self._last_sigma_mid_ts = ts
            self._sigma_ts = ts
            self._sigma_var = float(cfg.sigma_floor_bps) ** 2
            return
        dt = float(ts) - float(self._last_sigma_mid_ts)
        if dt < 0.75:
            return
        prev = float(self._last_sigma_mid)
        if prev <= 0.0:
            self._last_sigma_mid = mid
            self._last_sigma_mid_ts = ts
            return
        ret_bps = (math.log(mid / prev) / BP) if mid > 0.0 else 0.0
        if not math.isfinite(ret_bps):
            ret_bps = 0.0
        ret_1s = ret_bps / math.sqrt(max(dt, 1e-6))
        sq = ret_1s * ret_1s
        if self._sigma_var is None or self._sigma_ts is None:
            self._sigma_var = max(sq, float(cfg.sigma_floor_bps) ** 2)
        else:
            dt_sig = max(0.0, float(ts) - float(self._sigma_ts))
            self._sigma_var = update_ema(
                self._sigma_var, sq, halflife_s=cfg.sigma_halflife_s, dt_s=dt_sig
            )
        self._sigma_var = max(float(self._sigma_var), float(cfg.sigma_floor_bps) ** 2)
        self._sigma_ts = ts
        self._last_sigma_mid = mid
        self._last_sigma_mid_ts = ts

    def ingest_prints(self, prints: Iterable[object]) -> None:
        """Best-effort ingest of tape / toxicity print objects or dicts."""
        for p in prints:
            ts, px, sz = _coerce_print(p)
            if ts is None:
                continue
            self.push_print(ts, px, sz)

    def evaluate(
        self,
        mid: float,
        *,
        now: float | None = None,
        soft_btc: float = 0.0,
    ) -> TrendFairSnapshot:
        cfg = self.config
        if not cfg.enabled:
            return _NEUTRAL
        m = float(mid)
        if not math.isfinite(m) or m <= 0.0:
            return TrendFairSnapshot(
                regime="neutral",
                z=0.0,
                z_fair=0.0,
                skew_bps=0.0,
                q_target_frac=0.0,
                width_pad_bps=0.0,
                fair_bayes=0.0,
                vwap=0.0,
                ema=0.0,
                hma=0.0,
                sigma_bps=0.0,
                hma_ema_gap_bps=0.0,
                reason="bad_mid",
            )
        ts = float(now) if now is not None else (
            float(self._mids[-1][0]) if self._mids else (
                float(self._prints[-1][0]) if self._prints else 0.0
            )
        )
        self.push_mid(ts, m)

        vwap = rolling_vwap(self._prints, now=ts, window_s=cfg.vwap_window_s)
        n_prints_win = sum(
            1
            for t, _p, _s in self._prints
            if t >= ts - cfg.vwap_window_s - 1e-12 and t <= ts + 1e-9
        )
        if vwap is None or n_prints_win < cfg.min_prints:
            vwap = mid_time_vwap(self._mids, now=ts, window_s=cfg.vwap_window_s)
            if vwap is None:
                return TrendFairSnapshot(
                    regime="neutral",
                    z=0.0,
                    z_fair=0.0,
                    skew_bps=0.0,
                    q_target_frac=0.0,
                    width_pad_bps=0.0,
                    fair_bayes=m,
                    vwap=0.0,
                    ema=float(self._ema or 0.0),
                    hma=0.0,
                    sigma_bps=float(cfg.sigma_floor_bps),
                    hma_ema_gap_bps=0.0,
                    reason="warmup_vwap",
                )

        ema = float(self._ema) if self._ema is not None else m
        period = max(4, int(round(cfg.hma_period_s / max(cfg.mid_sample_s, 1e-6))))
        mid_vals = [px for _t, px in self._mids]
        sigma_bps = math.sqrt(max(float(self._sigma_var or 0.0), cfg.sigma_floor_bps**2))
        if len(mid_vals) < max(cfg.min_mids, period):
            return TrendFairSnapshot(
                regime="neutral",
                z=0.0,
                z_fair=0.0,
                skew_bps=0.0,
                q_target_frac=0.0,
                width_pad_bps=0.0,
                fair_bayes=m,
                vwap=float(vwap),
                ema=ema,
                hma=0.0,
                sigma_bps=sigma_bps,
                hma_ema_gap_bps=0.0,
                reason="warmup_hma",
            )
        hma = hull_moving_average(mid_vals, period)
        if hma is None or not math.isfinite(hma) or hma <= 0.0:
            return TrendFairSnapshot(
                regime="neutral",
                z=0.0,
                z_fair=0.0,
                skew_bps=0.0,
                q_target_frac=0.0,
                width_pad_bps=0.0,
                fair_bayes=m,
                vwap=float(vwap),
                ema=ema,
                hma=0.0,
                sigma_bps=sigma_bps,
                hma_ema_gap_bps=0.0,
                reason="bad_hma",
            )

        sigma_px = m * sigma_bps * BP
        sigma_vwap_px = max(
            sigma_px * float(cfg.sigma_vwap_mult), m * cfg.sigma_floor_bps * BP
        )

        z_raw = (m - float(vwap)) / max(sigma_px, 1e-12)
        z = clip_z(z_raw, cfg.z_max)

        fair = (
            bayesian_fair(m, float(vwap), sigma=sigma_px, sigma_vwap=sigma_vwap_px)
            if cfg.bayes
            else float(vwap)
        )
        z_fair_raw = (m - fair) / max(sigma_px, 1e-12)
        z_fair = clip_z(z_fair_raw, cfg.z_max)

        gap = float(hma) - float(ema)
        gap_bps = (gap / m) / BP if m > 0.0 else 0.0
        regime = classify_regime(z, gap, z_enter=cfg.z_enter)
        skew, q_frac, pad = compute_outputs(
            regime=regime, z=z, z_fair=z_fair, config=cfg
        )

        reason = regime
        if abs(skew) > 0.0 or abs(q_frac) > 0.0 or pad > 0.0:
            reason = f"trend_{regime}"
        _ = soft_btc

        return TrendFairSnapshot(
            regime=regime,
            z=float(z),
            z_fair=float(z_fair),
            skew_bps=float(skew),
            q_target_frac=float(q_frac),
            width_pad_bps=float(pad),
            fair_bayes=float(fair),
            vwap=float(vwap),
            ema=float(ema),
            hma=float(hma),
            sigma_bps=float(sigma_bps),
            hma_ema_gap_bps=float(gap_bps),
            reason=reason,
        )


def _coerce_print(p: object) -> tuple[float | None, float, float]:
    if isinstance(p, Mapping):
        ts = p.get("ts", p.get("timestamp", p.get("time")))
        px = p.get("price")
        sz = p.get("size", p.get("amount", 1.0))
    else:
        ts = getattr(p, "ts", None)
        if ts is None:
            ts = getattr(p, "timestamp", None)
        px = getattr(p, "price", None)
        sz = getattr(p, "size", None)
        if sz is None:
            sz = getattr(p, "amount", 1.0)
    try:
        if ts is None or px is None:
            return None, 0.0, 0.0
        ts_f = float(ts)
        if ts_f > 1e12:
            ts_f /= 1000.0
        px_f = float(px)
        sz_f = abs(float(sz if sz is not None else 1.0))
        if not (math.isfinite(ts_f) and math.isfinite(px_f) and px_f > 0.0):
            return None, 0.0, 0.0
        if not math.isfinite(sz_f) or sz_f <= 0.0:
            sz_f = 1.0
        return ts_f, px_f, sz_f
    except (TypeError, ValueError):
        return None, 0.0, 0.0


__all__ = [
    "BP",
    "TrendFairConfig",
    "TrendFairSnapshot",
    "TrendFairTracker",
    "apply_trend_fair_half_spread",
    "apply_trend_fair_reservation",
    "bayesian_fair",
    "classify_regime",
    "clip_z",
    "compute_outputs",
    "ema_alpha",
    "hull_moving_average",
    "mid_time_vwap",
    "q_target_btc",
    "q_target_coin",
    "rolling_vwap",
    "trend_fair_enabled",
    "update_ema",
    "wma",
]
