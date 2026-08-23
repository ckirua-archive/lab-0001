#!/usr/bin/env python3
"""Agent H — Horizon match (exp 3): DVOL vs RV24 / RV≈30d / HAR.

Compares live-like premiums under a day trailing RV, a ~month trailing RV,
and a cheap HAR-RV forecast so Wave-2 can decide whether the −32.6pp live
premium is partly a horizon mismatch (DVOL ≈ month index vs day RV).

Outputs (atomic):
  out/dvol_rv24_parity/horizon.json
  out/dvol_rv24_parity/cache/horizon_*  (optional)

No live feed / deploy changes. Public Deribit APIs only.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# Workspace: .../lab/deribit/research → parents[3]=lab when nested under lab/
_CANDIDATES = [
    Path(__file__).resolve().parents[3] / "quant" / "python" / "strategies",
    Path(__file__).resolve().parents[2] / "quant" / "python" / "strategies",
    Path("/home/dev/dev/lab/quant/python/strategies"),
]
for p in _CANDIDATES:
    if (p / "deribit_mm").is_dir():
        sys.path.insert(0, str(p))
        break

from deribit_mm.strategy.carry_target_feed import (  # noqa: E402
    TimedValue,
    _public_json,
    fetch_public_dvol_history,
    parse_timestamp_s,
    rv24_series,
)

SECONDS_PER_YEAR = 365.25 * 24 * 3600
OUT_DIR = Path(__file__).resolve().parent / "out" / "dvol_rv24_parity"
CACHE_DIR = OUT_DIR / "cache"
WINDOW_H = 72.0
# Need ~30d trailing + HAR monthly lag (~22d) + OLS train cushion
PRICE_LOOKBACK_H = 55.0 * 24.0
CHUNK_H = 80.0  # under Deribit's ~5000-bar 1m chart cap
PASS_SIGN = 1  # PASS-regime premium is positive (DVOL > RV)


def _utc_ms(ts_s: float) -> int:
    return int(ts_s * 1000)


def fetch_public_price_history_paged(
    *,
    now_s: float,
    hours: float,
    timeout_s: float = 60.0,
) -> list[TimedValue]:
    """Page BTC-PERPETUAL 1m closes backwards past the ~5k-bar chart cap."""
    oldest_wanted = now_s - float(hours) * 3600.0
    by_minute: dict[int, TimedValue] = {}
    end = now_s
    n_chunks = 0
    while end > oldest_wanted and n_chunks < 40:
        start = max(oldest_wanted, end - CHUNK_H * 3600.0)
        result = _public_json(
            "get_tradingview_chart_data",
            {
                "instrument_name": "BTC-PERPETUAL",
                "start_timestamp": int(start * 1000),
                "end_timestamp": int(end * 1000),
                "resolution": "1",
            },
            timeout_s=timeout_s,
        )
        if result.get("status") != "ok":
            break
        ticks, closes = result.get("ticks") or [], result.get("close") or []
        if not ticks:
            break
        if len(ticks) != len(closes):
            raise ValueError("Deribit chart ticks/closes length mismatch")
        for raw_ts, raw_close in zip(ticks, closes):
            try:
                ts_s = parse_timestamp_s(raw_ts)
                close = float(raw_close)
            except (TypeError, ValueError):
                continue
            if close > 0 and math.isfinite(close) and ts_s <= now_s + 30:
                by_minute.setdefault(
                    int(ts_s // 60),
                    TimedValue(close, ts_s, "deribit_public_btc_perpetual_1m"),
                )
        oldest = min(parse_timestamp_s(t) for t in ticks)
        if oldest >= end - 60:
            break
        end = oldest
        n_chunks += 1
    return sorted(by_minute.values(), key=lambda x: x.ts_s)


def rv_window_series(
    points: list[TimedValue],
    *,
    window_s: float,
    min_coverage_s: float,
    source: str,
) -> list[TimedValue]:
    """Causal trailing realized vol (%) over an arbitrary calendar window (QV-ann)."""
    if len(points) < 2:
        return []
    returns: list[tuple[float, float]] = []
    out: list[TimedValue] = []
    left = 0
    sum_sq = 0.0
    for prev, cur in zip(points, points[1:]):
        dt = cur.ts_s - prev.ts_s
        if dt <= 0 or dt > 5 * 60:
            continue
        ret = math.log(cur.value / prev.value)
        returns.append((cur.ts_s, ret * ret))
        sum_sq += ret * ret
        cutoff = cur.ts_s - window_s
        while left < len(returns) and returns[left][0] < cutoff:
            sum_sq -= returns[left][1]
            left += 1
        window = returns[left:]
        if not window:
            continue
        elapsed = window[-1][0] - window[0][0]
        if elapsed < min_coverage_s:
            continue
        rv = math.sqrt(max(0.0, sum_sq) * SECONDS_PER_YEAR / max(elapsed, 1.0)) * 100.0
        out.append(TimedValue(rv, cur.ts_s, source))
    return out


def daily_rv_from_1m(prices: list[TimedValue]) -> tuple[np.ndarray, np.ndarray]:
    """UTC-day QV-ann RV (%) from 1m closes. Returns (day_end_ts_s, rv_pct)."""
    if len(prices) < 2:
        return np.array([]), np.array([])
    day_sum_sq: dict[int, float] = {}
    day_elapsed: dict[int, float] = {}
    day_n: dict[int, int] = {}
    for prev, cur in zip(prices, prices[1:]):
        dt = cur.ts_s - prev.ts_s
        if dt <= 0 or dt > 5 * 60:
            continue
        day = int(cur.ts_s // 86400)
        r2 = math.log(cur.value / prev.value) ** 2
        day_sum_sq[day] = day_sum_sq.get(day, 0.0) + r2
        day_elapsed[day] = day_elapsed.get(day, 0.0) + dt
        day_n[day] = day_n.get(day, 0) + 1
    days = sorted(day_sum_sq)
    ts_out: list[float] = []
    rv_out: list[float] = []
    for d in days:
        # Require ≥18h coverage so partial first/last days don't poison HAR.
        if day_elapsed[d] < 18 * 3600 or day_n[d] < 900:
            continue
        elapsed = day_elapsed[d]
        rv = math.sqrt(max(0.0, day_sum_sq[d]) * SECONDS_PER_YEAR / max(elapsed, 1.0)) * 100.0
        ts_out.append((d + 1) * 86400.0)  # day end as availability time
        rv_out.append(rv)
    return np.asarray(ts_out, dtype=float), np.asarray(rv_out, dtype=float)


def har_features_row(
    rv: np.ndarray, i: int, d: int = 1, w: int = 5, m: int = 22
) -> np.ndarray | None:
    """Causal HAR regressors at index i using rv[0..i] inclusive."""
    if i < m - 1:
        return None
    rv_d = float(np.mean(rv[i - d + 1 : i + 1]))
    rv_w = float(np.mean(rv[i - w + 1 : i + 1]))
    rv_m = float(np.mean(rv[i - m + 1 : i + 1]))
    if not all(math.isfinite(x) for x in (rv_d, rv_w, rv_m)):
        return None
    return np.array([1.0, rv_d, rv_w, rv_m], dtype=float)


def expanding_har_forecasts(
    daily_ts: np.ndarray,
    daily_rv: np.ndarray,
    *,
    horizon: int = 1,
    min_train: int = 30,
    d: int = 1,
    w: int = 5,
    m: int = 22,
) -> list[TimedValue]:
    """Expanding-window OLS HAR: forecast daily_rv[t+horizon] using info ≤ t."""
    n = daily_rv.size
    out: list[TimedValue] = []
    src = f"har_h{horizon}_next"
    # Train on realized pairs with target available; forecast at t needs no future.
    for t in range(max(min_train, m - 1), n):
        rows: list[np.ndarray] = []
        ys: list[float] = []
        last_i = t - horizon
        if last_i < m - 1:
            continue
        for i in range(m - 1, last_i + 1):
            x = har_features_row(daily_rv, i, d=d, w=w, m=m)
            y = float(daily_rv[i + horizon])
            if x is None or not math.isfinite(y):
                continue
            rows.append(x)
            ys.append(y)
        if len(rows) < min_train:
            continue
        A = np.vstack(rows)
        yv = np.asarray(ys, dtype=float)
        try:
            coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
        except Exception:
            continue
        x_now = har_features_row(daily_rv, t, d=d, w=w, m=m)
        if x_now is None:
            continue
        pred = float(x_now @ coef)
        if not math.isfinite(pred) or pred <= 0:
            continue
        out.append(TimedValue(pred, float(daily_ts[t]), src))
    return out


def align_asof(
    query_ts: np.ndarray,
    series: list[TimedValue],
    *,
    max_lag_s: float,
) -> np.ndarray:
    """Right-asof join: for each query ts, last series value with ts ≤ query."""
    if not series:
        return np.full(query_ts.shape, np.nan)
    s_ts = np.asarray([tv.ts_s for tv in series], dtype=float)
    s_val = np.asarray([tv.value for tv in series], dtype=float)
    idx = np.searchsorted(s_ts, query_ts, side="right") - 1
    out = np.full(query_ts.shape, np.nan)
    ok = idx >= 0
    out[ok] = s_val[idx[ok]]
    lag = np.full(query_ts.shape, np.inf)
    lag[ok] = query_ts[ok] - s_ts[idx[ok]]
    out[lag > max_lag_s] = np.nan
    return out


def sign_match_rate(premiums: np.ndarray, pass_sign: int = PASS_SIGN) -> float:
    ok = np.isfinite(premiums)
    if not ok.any():
        return float("nan")
    return float(np.mean(np.sign(premiums[ok]) == pass_sign))


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonable(v) for v in obj]
    return obj


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def _summ(x: np.ndarray) -> dict[str, float | None]:
    ok = np.isfinite(x)
    if not ok.any():
        return {"n": 0, "last": None, "mean": None, "median": None, "pos_frac": None}
    v = x[ok]
    return {
        "n": int(ok.sum()),
        "last": float(v[-1]),
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "pos_frac": float(np.mean(v > 0)),
    }


def main() -> int:
    now_s = time.time()
    window_end_s = now_s
    window_start_s = now_s - WINDOW_H * 3600.0
    blockers: list[str] = []
    paths: dict[str, str] = {}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    try:
        prices = fetch_public_price_history_paged(
            now_s=now_s, hours=PRICE_LOOKBACK_H, timeout_s=60.0
        )
    except Exception as exc:
        payload = {
            "agent": "H",
            "status": "fail",
            "window_start_ms": _utc_ms(window_start_s),
            "window_end_ms": _utc_ms(window_end_s),
            "verdict": f"price history fetch failed: {exc}",
            "metrics": {},
            "paths": {},
            "blockers": [f"price_fetch:{exc}"],
        }
        atomic_write_json(OUT_DIR / "horizon.json", payload)
        print(json.dumps(payload, indent=2))
        return 1

    try:
        dvols = fetch_public_dvol_history(
            now_s=now_s, hours=WINDOW_H + 2.0, timeout_s=30.0
        )
    except Exception as exc:
        payload = {
            "agent": "H",
            "status": "fail",
            "window_start_ms": _utc_ms(window_start_s),
            "window_end_ms": _utc_ms(window_end_s),
            "verdict": f"DVOL history fetch failed: {exc}",
            "metrics": {},
            "paths": {},
            "blockers": [f"dvol_fetch:{exc}"],
        }
        atomic_write_json(OUT_DIR / "horizon.json", payload)
        print(json.dumps(payload, indent=2))
        return 1

    if len(prices) < 2 or not dvols:
        blockers.append("insufficient_public_history")

    rv24 = rv24_series(prices)
    rv30d = rv_window_series(
        prices,
        window_s=30.0 * 86400.0,
        min_coverage_s=28.0 * 86400.0,
        source="deribit_public_btc_perpetual_rv30d",
    )
    daily_ts, daily_rv = daily_rv_from_1m(prices)
    # With ~55d lookback we may have <30+22 train days; fall back to smaller min_train.
    min_train = 30 if daily_rv.size >= 40 else max(12, int(daily_rv.size // 3))
    har_1d = expanding_har_forecasts(
        daily_ts, daily_rv, horizon=1, min_train=min_train
    )
    har_1w = expanding_har_forecasts(
        daily_ts, daily_rv, horizon=5, min_train=min_train
    )

    if not rv24:
        blockers.append("empty_rv24")
    if not rv30d:
        blockers.append("empty_rv30d")
    if not har_1d:
        blockers.append("empty_har_1d")

    eval_dvol = [tv for tv in dvols if window_start_s <= tv.ts_s <= window_end_s]
    if len(eval_dvol) < 60:
        blockers.append(f"short_dvol_window_n={len(eval_dvol)}")

    q_ts = np.asarray([tv.ts_s for tv in eval_dvol], dtype=float)
    dvol_v = np.asarray([tv.value for tv in eval_dvol], dtype=float)
    rv24_v = align_asof(q_ts, rv24, max_lag_s=3 * 60)
    rv30_v = align_asof(q_ts, rv30d, max_lag_s=3 * 60)
    har1_v = align_asof(q_ts, har_1d, max_lag_s=36 * 3600)
    har5_v = align_asof(q_ts, har_1w, max_lag_s=8 * 86400)

    prem_rv24 = dvol_v - rv24_v
    prem_rv30 = dvol_v - rv30_v
    prem_har = dvol_v - har1_v
    prem_har_w = dvol_v - har5_v

    match_rv24 = sign_match_rate(prem_rv24)
    match_rv30 = sign_match_rate(prem_rv30)
    match_har = sign_match_rate(prem_har)
    match_har_w = sign_match_rate(prem_har_w)

    candidates = {
        "rv24": match_rv24,
        "rv30d": match_rv30,
        "har_1d": match_har,
        "har_1w": match_har_w,
    }
    primary = {
        "rv24": match_rv24,
        "rv30d": match_rv30,
        "har": match_har,
    }
    finite_primary = [(k, v) for k, v in primary.items() if math.isfinite(v)]
    best_primary = (
        max(finite_primary, key=lambda kv: kv[1]) if finite_primary else (None, float("nan"))
    )

    last_dvol = float(dvol_v[-1]) if dvol_v.size else None
    last_rv24 = float(rv24_v[-1]) if rv24_v.size and np.isfinite(rv24_v[-1]) else None
    last_rv30 = float(rv30_v[-1]) if rv30_v.size and np.isfinite(rv30_v[-1]) else None
    last_har = float(har1_v[-1]) if har1_v.size and np.isfinite(har1_v[-1]) else None

    premium_vs_rv24 = (
        float(last_dvol - last_rv24)
        if last_dvol is not None and last_rv24 is not None
        else None
    )
    premium_vs_rv30d = (
        float(last_dvol - last_rv30)
        if last_dvol is not None and last_rv30 is not None
        else None
    )
    premium_vs_har = (
        float(last_dvol - last_har)
        if last_dvol is not None and last_har is not None
        else None
    )

    keep_rv24 = True
    reason = (
        "DVOL is a ~month option-implied index while RV24 is a one-day trailing "
        "realized measure; mismatch is real but MM needs a fast leg."
    )
    if (
        math.isfinite(match_rv24)
        and math.isfinite(match_rv30)
        and match_rv30 >= match_rv24 + 0.15
        and match_rv30 >= 0.5
    ):
        keep_rv24 = False
        reason = (
            "Trailing RV≈30d matches PASS-regime (positive) premium sign materially "
            "more often than RV24 in the 72h sample — consider a slow horizon feature later."
        )
    elif (
        math.isfinite(match_rv24)
        and math.isfinite(match_har)
        and match_har >= match_rv24 + 0.15
        and match_har >= 0.5
    ):
        keep_rv24 = False
        reason = (
            "HAR next-day RV forecast matches PASS-regime premium sign materially "
            "more often than RV24 — consider a slow horizon feature later."
        )
    elif (
        premium_vs_rv24 is not None
        and premium_vs_rv24 < 0
        and (
            (premium_vs_rv30d is not None and premium_vs_rv30d > 0)
            or (premium_vs_har is not None and premium_vs_har > 0)
        )
    ):
        keep_rv24 = False
        reason = (
            "Latest premium vs RV24 is inverted while RV30d and/or HAR restores a "
            "PASS-like positive premium — add a slow horizon feature later (doc only)."
        )

    recommendation = (
        "keep_RV24_for_MM_speed" if keep_rv24 else "add_slow_horizon_feature_later"
    )

    cache_prices = CACHE_DIR / "horizon_perp_1m.csv"
    with cache_prices.open("w") as f:
        f.write("ts_s,close\n")
        # downsample to 5m for size
        for i, tv in enumerate(prices):
            if i % 5 == 0:
                f.write(f"{tv.ts_s},{tv.value}\n")
    paths["cache_perp_1m"] = str(cache_prices)

    cache_panel = CACHE_DIR / "horizon_panel.csv"
    panel_rows = []
    for i in range(0, len(eval_dvol), 15):
        panel_rows.append(
            {
                "ts_s": float(q_ts[i]),
                "ts_iso": datetime.fromtimestamp(float(q_ts[i]), timezone.utc).isoformat(),
                "dvol": float(dvol_v[i]),
                "rv24": float(rv24_v[i]) if np.isfinite(rv24_v[i]) else "",
                "rv30d": float(rv30_v[i]) if np.isfinite(rv30_v[i]) else "",
                "har_1d": float(har1_v[i]) if np.isfinite(har1_v[i]) else "",
                "har_1w": float(har5_v[i]) if np.isfinite(har5_v[i]) else "",
                "prem_rv24": float(prem_rv24[i]) if np.isfinite(prem_rv24[i]) else "",
                "prem_rv30d": float(prem_rv30[i]) if np.isfinite(prem_rv30[i]) else "",
                "prem_har": float(prem_har[i]) if np.isfinite(prem_har[i]) else "",
            }
        )
    with cache_panel.open("w") as f:
        if panel_rows:
            keys = list(panel_rows[0].keys())
            f.write(",".join(keys) + "\n")
            for row in panel_rows:
                f.write(",".join(str(row[k]) for k in keys) + "\n")
    paths["cache_panel_csv"] = str(cache_panel)

    daily_cache = CACHE_DIR / "horizon_daily_rv.csv"
    with daily_cache.open("w") as f:
        f.write("day_end_ts_s,day_end_iso,daily_rv_pct\n")
        for ts, rv in zip(daily_ts.tolist(), daily_rv.tolist()):
            iso = datetime.fromtimestamp(ts, timezone.utc).isoformat()
            f.write(f"{ts},{iso},{rv}\n")
    paths["cache_daily_rv"] = str(daily_cache)

    hard = [
        b
        for b in blockers
        if b.startswith("empty_")
        or b.startswith("insufficient")
        or b.startswith("short_dvol")
        or b.startswith("price_")
        or b.startswith("dvol_")
    ]
    status = "fail" if hard else "ok"

    if best_primary[0] is None:
        verdict = "Horizon comparison incomplete (missing series)."
    else:
        verdict = (
            f"In the 72h sample, {best_primary[0]} matches PASS-regime positive "
            f"premium most often ({best_primary[1]:.1%}); recommendation={recommendation}."
        )

    metrics: dict[str, Any] = {
        "premium_vs_rv24": premium_vs_rv24,
        "premium_vs_rv30d": premium_vs_rv30d,
        "premium_vs_har": premium_vs_har,
        "premium_vs_har_1w": (
            float(last_dvol - float(har5_v[-1]))
            if last_dvol is not None and har5_v.size and np.isfinite(har5_v[-1])
            else None
        ),
        "last_dvol": last_dvol,
        "last_rv24": last_rv24,
        "last_rv30d": last_rv30,
        "last_har_1d": last_har,
        "last_har_1w": (
            float(har5_v[-1]) if har5_v.size and np.isfinite(har5_v[-1]) else None
        ),
        "pass_sign_match_rate": {
            "rv24": match_rv24,
            "rv30d": match_rv30,
            "har": match_har,
            "har_1w": match_har_w,
        },
        "best_pass_sign_match": best_primary[0],
        "best_pass_sign_match_rate": best_primary[1],
        "premium_summary": {
            "vs_rv24": _summ(prem_rv24),
            "vs_rv30d": _summ(prem_rv30),
            "vs_har": _summ(prem_har),
            "vs_har_1w": _summ(prem_har_w),
        },
        "levels_summary": {
            "dvol": _summ(dvol_v),
            "rv24": _summ(rv24_v),
            "rv30d": _summ(rv30_v),
            "har_1d": _summ(har1_v),
            "har_1w": _summ(har5_v),
        },
        "har_setup": {
            "lags": {"d": 1, "w": 5, "m": 22},
            "min_train_days": min_train,
            "n_daily_rv": int(daily_rv.size),
            "n_har_1d_forecasts": len(har_1d),
            "n_har_1w_forecasts": len(har_1w),
            "price_span_h": (
                (prices[-1].ts_s - prices[0].ts_s) / 3600.0 if prices else None
            ),
            "n_prices": len(prices),
            "n_dvol_eval": len(eval_dvol),
        },
        "note": (
            "DVOL is Deribit's ~30d implied-vol index; RV24 is trailing 1d realized. "
            "Comparing DVOL−RV24 to DVOL−RV30d / DVOL−HAR isolates horizon mismatch."
        ),
        "recommendation": recommendation,
        "recommendation_reason": reason,
        "all_match_rates": candidates,
    }

    paths["horizon_json"] = str(OUT_DIR / "horizon.json")

    payload = {
        "agent": "H",
        "status": status,
        "window_start_ms": _utc_ms(window_start_s),
        "window_end_ms": _utc_ms(window_end_s),
        "window_start_iso": datetime.fromtimestamp(
            window_start_s, timezone.utc
        ).isoformat(),
        "window_end_iso": datetime.fromtimestamp(
            window_end_s, timezone.utc
        ).isoformat(),
        "verdict": verdict,
        "metrics": metrics,
        "paths": paths,
        "blockers": blockers,
    }
    atomic_write_json(OUT_DIR / "horizon.json", payload)
    print(json.dumps(payload, indent=2))
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
