"""Light causal short-horizon ridge fair offset (deribit mo_alpha_ols / fair_mid pattern).

Optional paper overlay behind ``HYPE_MM_SIGNAL_OLS=1`` (default off).
Predicts next mid return from lagged ret only (no look-ahead); applies as a
clipped fair offset in bps. Not Cartea η/κ full stack — sober and tiny.
"""

from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass
from typing import Deque

BP = 1e-4

DEFAULT_ENABLED = False
DEFAULT_HORIZON_S = 2.0
DEFAULT_LOOKBACK_S = 120.0
DEFAULT_REFIT_EVERY_S = 15.0
DEFAULT_MIN_OBS = 40
DEFAULT_RIDGE = 1.0
DEFAULT_MAX_OFFSET_BPS = 4.0
DEFAULT_PURGE_S = 0.5
DEFAULT_MAX_MIDS = 512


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


@dataclass(frozen=True)
class SignalOlsConfig:
    enabled: bool = DEFAULT_ENABLED
    horizon_s: float = DEFAULT_HORIZON_S
    lookback_s: float = DEFAULT_LOOKBACK_S
    refit_every_s: float = DEFAULT_REFIT_EVERY_S
    min_obs: int = DEFAULT_MIN_OBS
    ridge: float = DEFAULT_RIDGE
    max_offset_bps: float = DEFAULT_MAX_OFFSET_BPS
    purge_s: float = DEFAULT_PURGE_S

    @classmethod
    def from_env(cls) -> "SignalOlsConfig":
        return cls(
            enabled=_env_bool("HYPE_MM_SIGNAL_OLS", DEFAULT_ENABLED),
            horizon_s=max(0.25, _env_float("HYPE_MM_SIGNAL_OLS_HORIZON_S", DEFAULT_HORIZON_S)),
            lookback_s=max(10.0, _env_float("HYPE_MM_SIGNAL_OLS_LOOKBACK_S", DEFAULT_LOOKBACK_S)),
            refit_every_s=max(
                1.0, _env_float("HYPE_MM_SIGNAL_OLS_REFIT_EVERY_S", DEFAULT_REFIT_EVERY_S)
            ),
            min_obs=max(10, _env_int("HYPE_MM_SIGNAL_OLS_MIN_OBS", DEFAULT_MIN_OBS)),
            ridge=max(0.0, _env_float("HYPE_MM_SIGNAL_OLS_RIDGE", DEFAULT_RIDGE)),
            max_offset_bps=max(
                0.0, _env_float("HYPE_MM_SIGNAL_OLS_MAX_BPS", DEFAULT_MAX_OFFSET_BPS)
            ),
            purge_s=max(0.0, _env_float("HYPE_MM_SIGNAL_OLS_PURGE_S", DEFAULT_PURGE_S)),
        )


@dataclass(frozen=True)
class SignalOlsDecision:
    offset_bps: float
    beta: float
    n_obs: int
    r2: float
    ok: bool
    reason: str = ""


class SignalOlsTracker:
    """Online mid buffer → causal ridge → clipped fair offset bps."""

    def __init__(self, cfg: SignalOlsConfig) -> None:
        self.cfg = cfg
        self._mids: Deque[tuple[float, float]] = deque(maxlen=DEFAULT_MAX_MIDS)
        self._beta = 0.0
        self._intercept = 0.0
        self._r2 = 0.0
        self._n_obs = 0
        self._last_fit_ts = 0.0
        self._ok = False

    def push_mid(self, ts: float, mid: float) -> None:
        if math.isfinite(mid) and mid > 0 and math.isfinite(ts):
            self._mids.append((float(ts), float(mid)))

    def evaluate(self, now: float) -> SignalOlsDecision:
        cfg = self.cfg
        if not cfg.enabled:
            return SignalOlsDecision(0.0, 0.0, 0, 0.0, False, "disabled")
        if len(self._mids) < 4:
            return SignalOlsDecision(0.0, 0.0, 0, 0.0, False, "thin")

        if now - self._last_fit_ts >= cfg.refit_every_s:
            self._refit(now)

        feat_t = now - cfg.purge_s
        ret = self._ret_ending_at(feat_t, cfg.horizon_s)
        if ret is None or not self._ok:
            return SignalOlsDecision(
                0.0,
                self._beta,
                self._n_obs,
                self._r2,
                False,
                "no_feat" if not self._ok else "wait",
            )
        pred = self._intercept + self._beta * ret
        if not math.isfinite(pred):
            return SignalOlsDecision(0.0, self._beta, self._n_obs, self._r2, False, "bad_pred")
        cap = cfg.max_offset_bps
        offset = max(-cap, min(cap, pred))
        return SignalOlsDecision(
            offset_bps=float(offset),
            beta=float(self._beta),
            n_obs=int(self._n_obs),
            r2=float(self._r2),
            ok=True,
            reason="ols",
        )

    def _mid_at_or_before(self, t: float) -> float | None:
        last = None
        for ts, m in self._mids:
            if ts > t:
                break
            last = m
        return last

    def _ret_ending_at(self, t1: float, horizon_s: float) -> float | None:
        m1 = self._mid_at_or_before(t1)
        m0 = self._mid_at_or_before(t1 - horizon_s)
        if m0 is None or m1 is None or m0 <= 0:
            return None
        return (m1 - m0) / m0 / BP

    def _refit(self, now: float) -> None:
        cfg = self.cfg
        lo = now - cfg.lookback_s
        xs: list[float] = []
        ys: list[float] = []
        times = [t for t, _ in self._mids if lo <= t <= now - cfg.horizon_s - cfg.purge_s]
        step = max(1, len(times) // 80)
        for t in times[::step]:
            x = self._ret_ending_at(t, cfg.horizon_s)
            y = self._ret_ending_at(t + cfg.purge_s + cfg.horizon_s, cfg.horizon_s)
            if x is None or y is None:
                continue
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            xs.append(x)
            ys.append(y)
        self._last_fit_ts = now
        n = len(xs)
        self._n_obs = n
        if n < cfg.min_obs:
            self._ok = False
            self._r2 = 0.0
            return
        mx = sum(xs) / n
        my = sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs) + cfg.ridge
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        if sxx <= 0:
            self._ok = False
            return
        b = sxy / sxx
        a = my - b * mx
        yhat = [a + b * x for x in xs]
        sst = sum((y - my) ** 2 for y in ys)
        sse = sum((y - yh) ** 2 for y, yh in zip(ys, yhat))
        self._beta = float(b)
        self._intercept = float(a)
        self._r2 = float(1.0 - sse / sst) if sst > 1e-12 else 0.0
        self._ok = True
