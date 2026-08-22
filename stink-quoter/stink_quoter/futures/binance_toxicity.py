"""Shared offline/online Binance USD-M toxicity features.

The feature functions consume only observations timestamped no later than the
decision time.  Historical ``bookDepth`` features are sampled percentage-band
snapshots; live BBO/L2 fields remain separate and are never backfilled into
historical tests.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover - development fallback
    def njit(*args, **kwargs):  # type: ignore
        del kwargs
        if args and callable(args[0]):
            return args[0]
        return lambda fn: fn


TRADE_FEATURE_NAMES: tuple[str, ...] = (
    "signed_notional_60",
    "signed_notional_300",
    "cvd_acceleration",
    "trade_intensity",
    "large_trade_share",
    "burstiness",
    "side_run",
    "impact_per_flow",
    "absorption",
    "realized_vol_bps",
    "jump_score",
)

BOOK_FEATURE_NAMES: tuple[str, ...] = (
    "weighted_imbalance",
    "slope_asymmetry",
    "convexity_asymmetry",
    "concentration_asymmetry",
    "depletion",
    "replenishment",
    "persistence",
)

CROSS_FEATURE_NAMES: tuple[str, ...] = (
    "basis_bps",
    "basis_change_bps",
    "basis_accel_bps",
    "binance_lead_bps",
)


@dataclass(frozen=True, slots=True)
class TradeToxicity:
    timestamp_ms: np.ndarray
    last_price: np.ndarray
    values: np.ndarray

    def asof(self, timestamp_ms: int, *, max_staleness_ms: int = 5_000) -> dict[str, Any]:
        i = int(np.searchsorted(self.timestamp_ms, int(timestamp_ms), side="right") - 1)
        if i < 0:
            return {"valid": False, "staleness_ms": None}
        stale = int(timestamp_ms) - int(self.timestamp_ms[i])
        if stale < 0 or stale > int(max_staleness_ms):
            return {"valid": False, "staleness_ms": stale}
        row = dict(zip(TRADE_FEATURE_NAMES, self.values[i].tolist()))
        row.update(
            valid=True,
            timestamp_ms=int(self.timestamp_ms[i]),
            staleness_ms=stale,
            last_price=float(self.last_price[i]),
        )
        return row


@njit(cache=True)
def _window_features(
    ts_ms: np.ndarray,
    price: np.ndarray,
    qty: np.ndarray,
    buyer_maker: np.ndarray,
    decision_ms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute trailing 60s/300s trade features in linear time."""
    n_dec = decision_ms.size
    out = np.zeros((n_dec, 11), dtype=np.float64)
    last_px = np.full(n_dec, np.nan, dtype=np.float64)
    right = 0
    left60 = 0
    left300 = 0
    n = ts_ms.size
    for k in range(n_dec):
        t = decision_ms[k]
        while right < n and ts_ms[right] <= t:
            right += 1
        while left300 < right and ts_ms[left300] < t - 300_000:
            left300 += 1
        if left60 < left300:
            left60 = left300
        while left60 < right and ts_ms[left60] < t - 60_000:
            left60 += 1
        if right <= left300:
            continue
        last_px[k] = price[right - 1]

        signed60 = 0.0
        total60 = 0.0
        signed_prev = 0.0
        total_prev = 0.0
        large = 0.0
        mean_notional = 0.0
        count60 = right - left60
        for i in range(left60, right):
            ntl = price[i] * qty[i]
            mean_notional += ntl
        if count60 > 0:
            mean_notional /= count60
        threshold = 3.0 * mean_notional
        for i in range(left60, right):
            ntl = price[i] * qty[i]
            sign = -1.0 if buyer_maker[i] else 1.0
            signed60 += sign * ntl
            total60 += ntl
            if ntl >= threshold:
                large += ntl
            if ts_ms[i] < t - 30_000:
                signed_prev += sign * ntl
                total_prev += ntl

        signed300 = 0.0
        total300 = 0.0
        for i in range(left300, right):
            ntl = price[i] * qty[i]
            signed300 += (-1.0 if buyer_maker[i] else 1.0) * ntl
            total300 += ntl
        out[k, 0] = signed60 / max(total60, 1e-12)
        out[k, 1] = signed300 / max(total300, 1e-12)
        recent = (signed60 - signed_prev) / max(total60 - total_prev, 1e-12)
        previous = signed_prev / max(total_prev, 1e-12)
        out[k, 2] = recent - previous
        out[k, 3] = count60 / max((right - left300) / 5.0, 1.0)
        out[k, 4] = large / max(total60, 1e-12)

        if count60 > 2:
            mean_dt = (ts_ms[right - 1] - ts_ms[left60]) / max(count60 - 1, 1)
            var_dt = 0.0
            for i in range(left60 + 1, right):
                d = (ts_ms[i] - ts_ms[i - 1]) - mean_dt
                var_dt += d * d
            out[k, 5] = np.sqrt(var_dt / max(count60 - 1, 1)) / max(mean_dt, 1.0)

        run = 0
        if right > left60:
            last_sign = buyer_maker[right - 1]
            i = right - 1
            while i >= left60 and buyer_maker[i] == last_sign:
                run += 1
                i -= 1
            out[k, 6] = (-run if last_sign else run) / max(count60, 1)

        first_px = price[left60] if left60 < right else price[right - 1]
        move_bps = (price[right - 1] / max(first_px, 1e-12) - 1.0) * 1e4
        flow = out[k, 0]
        out[k, 7] = move_bps / max(abs(flow) * 100.0, 1.0)
        out[k, 8] = -np.sign(flow) * move_bps / 10.0

        sum_r2 = 0.0
        max_abs_r = 0.0
        for i in range(left60 + 1, right):
            r = np.log(max(price[i], 1e-12) / max(price[i - 1], 1e-12)) * 1e4
            sum_r2 += r * r
            if abs(r) > max_abs_r:
                max_abs_r = abs(r)
        rv = np.sqrt(sum_r2)
        out[k, 9] = rv
        out[k, 10] = max_abs_r / max(rv / np.sqrt(max(count60 - 1, 1)), 1e-9)
    return last_px, out


def build_trade_toxicity(
    *,
    transact_time_ms: np.ndarray,
    price: np.ndarray,
    quantity: np.ndarray,
    is_buyer_maker: np.ndarray,
    decision_time_ms: np.ndarray,
) -> TradeToxicity:
    """Build causal features at requested decision timestamps."""
    ts = np.asarray(transact_time_ms, dtype=np.int64)
    order = np.argsort(ts, kind="mergesort")
    decisions = np.asarray(decision_time_ms, dtype=np.int64)
    px, values = _window_features(
        ts[order],
        np.asarray(price, dtype=np.float64)[order],
        np.asarray(quantity, dtype=np.float64)[order],
        np.asarray(is_buyer_maker, dtype=np.bool_)[order],
        decisions,
    )
    return TradeToxicity(decisions, px, values)


def cross_venue_features(
    binance_price: Sequence[float], kraken_mid: Sequence[float]
) -> dict[str, np.ndarray]:
    """Basis/lead features; standardization must be fit inside each fold."""
    bn = np.asarray(binance_price, dtype=np.float64)
    kr = np.asarray(kraken_mid, dtype=np.float64)
    basis = (bn / np.maximum(kr, 1e-12) - 1.0) * 1e4
    change = np.diff(basis, prepend=basis[0])
    accel = np.diff(change, prepend=change[0])
    bn_ret = np.diff(np.log(np.maximum(bn, 1e-12)), prepend=np.log(max(bn[0], 1e-12))) * 1e4
    kr_ret = np.diff(np.log(np.maximum(kr, 1e-12)), prepend=np.log(max(kr[0], 1e-12))) * 1e4
    return {
        "basis_bps": basis,
        "basis_change_bps": change,
        "basis_accel_bps": accel,
        "binance_lead_bps": bn_ret - kr_ret,
    }


_TOX_SCORE_WEIGHTS: dict[str, float] = {
    "signed_notional_60": 0.35,
    "cvd_acceleration": 0.20,
    "side_run": 0.15,
    "impact_per_flow": 0.10,
    "burstiness": 0.10,
    "jump_score": 0.10,
}


def composite_toxicity_score(row: Mapping[str, Any]) -> float:
    """Weighted tanh blend of trade toxicity features (shadow scorer parity).

    Returns a score in roughly [-1, 1].  ``toxicity_skip`` gates compare against
    this composite, not raw ``burstiness`` (which is typically >> 1).
    """
    total = 0.0
    wsum = 0.0
    for name, w in _TOX_SCORE_WEIGHTS.items():
        raw = float(row.get(name, 0.0))
        if not np.isfinite(raw):
            continue
        total += w * float(np.tanh(raw))
        wsum += w
    if wsum <= 0:
        return 0.0
    return float(total / wsum)


def side_aligned_toxicity(row: Mapping[str, Any], side: str) -> dict[str, float]:
    """Orient directional features: positive means adverse continuation."""
    # Buy aggression / positive Binance lead is adverse to a short ask; sell
    # aggression / negative lead is adverse to a long bid.
    adverse_sign = -1.0 if str(side).lower().startswith("l") else 1.0
    directional = {
        "signed_notional_60",
        "signed_notional_300",
        "cvd_acceleration",
        "side_run",
        "weighted_imbalance",
        "slope_asymmetry",
        "convexity_asymmetry",
        "concentration_asymmetry",
        "persistence",
        "basis_change_bps",
        "basis_accel_bps",
        "binance_lead_bps",
    }
    out: dict[str, float] = {}
    for name in TRADE_FEATURE_NAMES + BOOK_FEATURE_NAMES + CROSS_FEATURE_NAMES:
        value = float(row.get(name, 0.0))
        out[name] = adverse_sign * value if name in directional else value
    return out


class LiveTradeToxicity:
    """Bounded UM ``aggTrade`` buffer using the same batch feature function."""

    def __init__(self, max_age_ms: int = 310_000) -> None:
        self.max_age_ms = int(max_age_ms)
        self._rows: deque[tuple[int, float, float, bool]] = deque()

    def on_agg_trade(
        self, *, transact_time_ms: int, price: float, quantity: float, is_buyer_maker: bool
    ) -> None:
        row = (int(transact_time_ms), float(price), float(quantity), bool(is_buyer_maker))
        self._rows.append(row)
        cutoff = row[0] - self.max_age_ms
        while self._rows and self._rows[0][0] < cutoff:
            self._rows.popleft()

    def recent_trades(
        self, *, since_index: int = 0
    ) -> tuple[list[tuple[int, float, float, bool]], int]:
        """Return trades appended since ``since_index`` and the new cursor."""
        rows = list(self._rows)
        idx = max(0, int(since_index))
        return rows[idx:], len(rows)

    def snapshot(self, decision_time_ms: int) -> dict[str, Any]:
        if not self._rows:
            return {"valid": False}
        data = list(self._rows)
        series = build_trade_toxicity(
            transact_time_ms=np.asarray([r[0] for r in data], dtype=np.int64),
            price=np.asarray([r[1] for r in data], dtype=np.float64),
            quantity=np.asarray([r[2] for r in data], dtype=np.float64),
            is_buyer_maker=np.asarray([r[3] for r in data], dtype=np.bool_),
            decision_time_ms=np.asarray([int(decision_time_ms)], dtype=np.int64),
        )
        return series.asof(int(decision_time_ms), max_staleness_ms=5_000)

    def bar_aggressor_volumes(self, bar_ts_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sum taker buy/sell qty into 1m bars keyed by bar-open unix seconds."""
        bars = np.asarray(bar_ts_s, dtype=np.int64)
        n = int(bars.shape[0])
        buy = np.zeros(n, dtype=np.float64)
        sell = np.zeros(n, dtype=np.float64)
        if n <= 0 or not self._rows:
            return buy, sell
        for ts_ms, _px, qty, is_buyer_maker in self._rows:
            trade_s = int(ts_ms // 1000)
            idx = int(np.searchsorted(bars, trade_s, side="right") - 1)
            if idx < 0 or trade_s >= int(bars[idx]) + 60:
                continue
            if is_buyer_maker:
                sell[idx] += float(qty)
            else:
                buy[idx] += float(qty)
        return buy, sell

