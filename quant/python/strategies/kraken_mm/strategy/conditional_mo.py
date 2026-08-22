"""Conditional E[adverse markout | x] from OF / tox / liq-reversal / trend_fair.

Research helper for model quoting. LIVE stays on blunt gates until bakeoff PASS.

Features are causal prints-only proxies (synthetic L1 book for OF tracker):
  - orderflow trade imbalance / intensity / toxic probability
  - inventory-toxicity latch
  - liq-reversal regime from large-print clusters (force-order proxy)
  - trend_fair z / regime

E[MO|x] is a side-aware bucket lookup (+ optional ridge residual) calibrated on
fill-conditional m5 adverse markout — not a global constant.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from kraken_mm.strategy.inventory_toxicity import (
    ToxicInventoryConfig,
    ToxicInventoryGate,
)
from kraken_mm.strategy.liq_reversal import (
    LiqPrint,
    LiqReversalConfig,
    LiqReversalTracker,
)
from kraken_mm.strategy.orderflow_toxicity import (
    OrderflowConfig,
    OrderflowTracker,
)
from kraken_mm.strategy.trend_fair import TrendFairConfig, TrendFairTracker

BPS = 1e-4
_FEATURE_KEYS = (
    "flow_against",
    "tox_p",
    "rv_bps",
    "trade_intensity",
    "inv_toxic",
    "trend_against",
    "trend_z",
    "liq_cascade_against",
    "liq_fade_with",
    "liq_notional_z",
    "of_score",
)


def _side_sign(side: str) -> float:
    s = str(side).lower()
    if s in ("buy", "bid", "b"):
        return 1.0
    if s in ("sell", "ask", "s"):
        return -1.0
    return 0.0


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


@dataclass(frozen=True)
class MoFeatures:
    """Side-aligned feature snapshot for E[MO | x, side]."""

    flow_against: float = 0.0
    tox_p: float = 0.0
    rv_bps: float = 0.0
    trade_intensity: float = 0.0
    inv_toxic: float = 0.0
    trend_against: float = 0.0
    trend_z: float = 0.0
    liq_cascade_against: float = 0.0
    liq_fade_with: float = 0.0
    liq_notional_z: float = 0.0
    of_score: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {k: float(getattr(self, k)) for k in _FEATURE_KEYS}


@dataclass
class MoFeatureEngine:
    """Causal feature engine over a prints-only tape."""

    tick: float = 1.0
    underlying: str = "XBT"
    symbol: str = "PF_XBTUSD"
    large_print_mult: float = 3.0
    notionals: deque[float] = field(default_factory=lambda: deque(maxlen=256))
    of: OrderflowTracker = field(init=False)
    trend: TrendFairTracker = field(init=False)
    liq: LiqReversalTracker = field(init=False)
    inv: ToxicInventoryGate = field(init=False)
    _last_mid: float = 0.0
    _last_mid_ts: float = 0.0

    def __post_init__(self) -> None:
        self.of = OrderflowTracker(
            OrderflowConfig(
                enabled=True,
                trade_window_s=10.0,
                rv_window_s=30.0,
                stale_after_s=120.0,
                widen_threshold=0.55,
                pause_threshold=0.75,
            )
        )
        self.trend = TrendFairTracker(
            TrendFairConfig(
                enabled=True,
                vwap_window_s=300.0,
                ema_halflife_s=45.0,
                hma_period_s=10.0,
                sigma_halflife_s=30.0,
                min_prints=3,
                min_mids=5,
                mid_sample_s=0.5,
            )
        )
        self.liq = LiqReversalTracker(
            LiqReversalConfig(
                enabled=True,
                apply_paper=False,
                apply_live=False,
                window_s=8.0,
                min_count=2,
                min_notional_btc_usd=5_000.0,
                min_notional_eth_usd=2_000.0,
                exhaustion_lag_s=1.5,
            )
        )
        self.inv = ToxicInventoryGate(
            ToxicInventoryConfig(
                enabled=True,
                adverse_markout_bps=2.0,
                flow_imbalance=0.65,
                flow_window=8,
                rv_spike_mult=2.0,
                rv_lookback=20,
                soft_pressure_frac=0.85,
                cooldown=4,
            )
        )

    def on_print(self, ts: float, price: float, size: float, side: str) -> None:
        px = float(price)
        sz = abs(float(size))
        if px <= 0.0 or sz <= 0.0:
            return
        t = float(ts)
        self.of.push_trade(t, side=side, size=sz)
        half = max(float(self.tick), px * 1e-4)
        self.of.push_book(t, [[px - half, 1.0]], [[px + half, 1.0]])
        self.trend.push_print(t, px, sz)
        self.trend.push_mid(t, px)

        notional = px * sz
        self.notionals.append(notional)
        thr = self._large_print_threshold()
        if notional >= thr > 0.0:
            self.liq.push(
                LiqPrint(
                    ts=t,
                    symbol=self.symbol,
                    underlying=self.underlying,
                    side=str(side).lower(),
                    price=px,
                    qty=sz,
                    notional=notional,
                    source="prints_proxy",
                    event_id=f"p-{t:.6f}-{px:.2f}-{sz:.6g}",
                )
            )

        if self._last_mid > 0.0 and t > self._last_mid_ts:
            ret_bps = math.log(px / self._last_mid) / BPS
            self.inv.on_bar(ret_bps=ret_bps, inv_prog=0.0)
        self._last_mid = px
        self._last_mid_ts = t

    def on_fill(
        self,
        *,
        side: str,
        notional: float,
        markout_bps: float | None = None,
    ) -> None:
        self.inv.on_fill(side=side, notional=notional, markout_bps=markout_bps)

    def _large_print_threshold(self) -> float:
        if len(self.notionals) < 8:
            return float("inf")
        med = statistics.median(self.notionals)
        return max(0.0, float(self.large_print_mult) * float(med))

    def features(self, *, side: str, now: float, mid: float) -> MoFeatures:
        sgn = _side_sign(side)
        of_dec = self.of.evaluate(now)
        feats = dict(of_dec.features or {})
        trade_imb = float(feats.get("trade_imbalance", 0.0) or 0.0)
        rv = float(feats.get("rv_bps", 0.0) or 0.0)
        intensity = float(feats.get("trade_intensity", 0.0) or 0.0)
        tox_p = float(of_dec.toxic_probability)
        of_score = float(of_dec.score)
        flow_against = _clip(-sgn * trade_imb, -1.0, 1.0)

        snap = self.trend.evaluate(float(mid), now=now)
        trend_z = float(snap.z)
        trend_against = _clip(-sgn * trend_z, -4.0, 4.0)

        liq_dec = self.liq.evaluate(self.underlying, now=now, mid=float(mid))
        cascade_against = 0.0
        fade_with = 0.0
        if liq_dec.armed:
            if liq_dec.regime == "cascade" and liq_dec.cascade_side:
                if _side_sign(liq_dec.cascade_side) == sgn:
                    cascade_against = 1.0
            if liq_dec.regime == "fade" and liq_dec.fade_side:
                if _side_sign(liq_dec.fade_side) == sgn:
                    fade_with = 1.0

        return MoFeatures(
            flow_against=flow_against,
            tox_p=tox_p,
            rv_bps=rv,
            trade_intensity=intensity,
            inv_toxic=1.0 if self.inv.active else 0.0,
            trend_against=trend_against,
            trend_z=trend_z,
            liq_cascade_against=cascade_against,
            liq_fade_with=fade_with,
            liq_notional_z=float(getattr(liq_dec, "notional_z", 0.0) or 0.0),
            of_score=of_score * (-sgn),
        )


def _bucket_key(feat: MoFeatures) -> str:
    flow = (
        "hi"
        if feat.flow_against >= 0.25
        else ("lo" if feat.flow_against <= -0.25 else "mid")
    )
    tox = "hi" if feat.tox_p >= 0.65 else "lo"
    rv = "hi" if feat.rv_bps >= 3.0 else "lo"
    liq = (
        "casc"
        if feat.liq_cascade_against >= 0.5
        else ("fade" if feat.liq_fade_with >= 0.5 else "flat")
    )
    trend = (
        "ag"
        if feat.trend_against >= 0.75
        else ("with" if feat.trend_against <= -0.75 else "n")
    )
    inv = "tox" if feat.inv_toxic >= 0.5 else "ok"
    return f"flow={flow}|tox={tox}|rv={rv}|liq={liq}|tr={trend}|inv={inv}"


def _coarse_key(feat: MoFeatures) -> str:
    flow = (
        "hi"
        if feat.flow_against >= 0.25
        else ("lo" if feat.flow_against <= -0.25 else "mid")
    )
    tox = "hi" if feat.tox_p >= 0.65 else "lo"
    return f"flow={flow}|tox={tox}"


def _features_from_mapping(raw: Mapping[str, Any]) -> MoFeatures:
    return MoFeatures(**{k: float(raw.get(k, 0.0) or 0.0) for k in _FEATURE_KEYS})


@dataclass
class ConditionalMoModel:
    """Bucketed fill-conditional adverse E[MO|x] with global fallback."""

    baseline_bps: float = 0.0
    bucket_e_mo: dict[str, float] = field(default_factory=dict)
    bucket_n: dict[str, int] = field(default_factory=dict)
    min_bucket_n: int = 2
    e_mo_floor: float = 0.0
    e_mo_cap: float = 12.0
    coef_flow: float = 0.0
    coef_tox: float = 0.0
    coef_rv: float = 0.0
    coef_trend: float = 0.0
    coef_cascade: float = 0.0
    coef_fade: float = 0.0
    coef_inv: float = 0.0
    n_train: int = 0
    method: str = "bucket_lookup_m5_adverse"

    def predict(self, feat: MoFeatures | Mapping[str, float]) -> float:
        if not isinstance(feat, MoFeatures):
            feat = _features_from_mapping(feat)
        key = _bucket_key(feat)
        base = float(self.baseline_bps)
        if self.bucket_n.get(key, 0) >= self.min_bucket_n:
            base = float(self.bucket_e_mo.get(key, base))
        else:
            coarse = _coarse_key(feat)
            if self.bucket_n.get(coarse, 0) >= self.min_bucket_n:
                base = float(self.bucket_e_mo.get(coarse, base))

        residual = (
            self.coef_flow * float(feat.flow_against)
            + self.coef_tox * float(feat.tox_p)
            + self.coef_rv * (float(feat.rv_bps) / 10.0)
            + self.coef_trend * float(feat.trend_against)
            + self.coef_cascade * float(feat.liq_cascade_against)
            + self.coef_fade * (-float(feat.liq_fade_with))
            + self.coef_inv * float(feat.inv_toxic)
        )
        return _clip(base + residual, self.e_mo_floor, self.e_mo_cap)

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "baseline_bps": self.baseline_bps,
            "n_train": self.n_train,
            "min_bucket_n": self.min_bucket_n,
            "e_mo_floor": self.e_mo_floor,
            "e_mo_cap": self.e_mo_cap,
            "n_buckets": len(self.bucket_e_mo),
            "bucket_e_mo": dict(self.bucket_e_mo),
            "bucket_n": dict(self.bucket_n),
            "coefs": {
                "flow": self.coef_flow,
                "tox": self.coef_tox,
                "rv": self.coef_rv,
                "trend": self.coef_trend,
                "cascade": self.coef_cascade,
                "fade": self.coef_fade,
                "inv": self.coef_inv,
            },
        }


def calibrate_conditional_mo(
    rows: Sequence[Mapping[str, Any]],
    *,
    min_bucket_n: int = 2,
    e_mo_cap: float = 12.0,
) -> ConditionalMoModel:
    """Calibrate from fill rows with keys ``features`` + ``m5`` (signed maker MO)."""
    adverse: list[float] = []
    by_full: dict[str, list[float]] = defaultdict(list)
    by_coarse: dict[str, list[float]] = defaultdict(list)
    xs_flow: list[float] = []
    xs_tox: list[float] = []
    xs_rv: list[float] = []
    xs_trend: list[float] = []
    xs_casc: list[float] = []
    xs_fade: list[float] = []
    xs_inv: list[float] = []
    ys: list[float] = []

    for row in rows:
        m5 = row.get("m5")
        if m5 is None:
            continue
        adv = max(0.0, -float(m5))
        feat = _features_from_mapping(row.get("features") or {})
        adverse.append(adv)
        key = _bucket_key(feat)
        by_full[key].append(adv)
        coarse = _coarse_key(feat)
        by_coarse[coarse].append(adv)
        xs_flow.append(feat.flow_against)
        xs_tox.append(feat.tox_p)
        xs_rv.append(feat.rv_bps / 10.0)
        xs_trend.append(feat.trend_against)
        xs_casc.append(feat.liq_cascade_against)
        xs_fade.append(feat.liq_fade_with)
        xs_inv.append(feat.inv_toxic)
        ys.append(adv)

    baseline = float(statistics.mean(adverse)) if adverse else 0.0
    bucket_e_mo: dict[str, float] = {}
    bucket_n: dict[str, int] = {}
    for key, vals in by_full.items():
        bucket_n[key] = len(vals)
        if len(vals) >= min_bucket_n:
            bucket_e_mo[key] = float(statistics.mean(vals))
    for key, vals in by_coarse.items():
        bucket_n[key] = len(vals)
        if len(vals) >= min_bucket_n:
            bucket_e_mo[key] = float(statistics.mean(vals))

    coefs = _ridge_coefs(
        [
            xs_flow,
            xs_tox,
            xs_rv,
            xs_trend,
            xs_casc,
            [-x for x in xs_fade],
            xs_inv,
        ],
        ys,
        baseline,
    )

    return ConditionalMoModel(
        baseline_bps=baseline,
        bucket_e_mo=bucket_e_mo,
        bucket_n=bucket_n,
        min_bucket_n=min_bucket_n,
        e_mo_cap=e_mo_cap,
        coef_flow=coefs[0],
        coef_tox=coefs[1],
        coef_rv=coefs[2],
        coef_trend=coefs[3],
        coef_cascade=coefs[4],
        coef_fade=coefs[5],
        coef_inv=coefs[6],
        n_train=len(adverse),
        method="bucket_lookup_plus_ridge_m5_adverse",
    )


def _ridge_coefs(
    cols: Sequence[Sequence[float]],
    y: Sequence[float],
    baseline: float,
    *,
    lam: float = 1.0,
) -> list[float]:
    n = len(y)
    p = len(cols)
    if n < max(6, p + 2):
        return [0.0] * p
    r = [float(yi) - float(baseline) for yi in y]
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for i in range(n):
        xi = [float(cols[j][i]) for j in range(p)]
        for a in range(p):
            xty[a] += xi[a] * r[i]
            for b in range(p):
                xtx[a][b] += xi[a] * xi[b]
    for a in range(p):
        xtx[a][a] += float(lam)
    return _solve_linear(xtx, xty)


def _solve_linear(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            return [0.0] * n
        m[col], m[pivot] = m[pivot], m[col]
        div = m[col][col]
        for j in range(col, n + 1):
            m[col][j] /= div
        for row in range(n):
            if row == col:
                continue
            factor = m[row][col]
            for j in range(col, n + 1):
                m[row][j] -= factor * m[col][j]
    return [m[i][n] for i in range(n)]


__all__ = [
    "MoFeatures",
    "MoFeatureEngine",
    "ConditionalMoModel",
    "calibrate_conditional_mo",
]
