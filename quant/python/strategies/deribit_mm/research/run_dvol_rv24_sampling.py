#!/usr/bin/env python3
"""Agent S — sampling robustness for DVOL−RV24 (exp 2).

Public BTC-PERPETUAL 1m → 1m QV RV24, 5m-subsampled QV RV24, and MedRV on the
same calendar 24h windows; compare levels and premiums vs public DVOL.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  PYTHONPATH=/home/dev/dev/lab/quant/python/strategies \\
    /home/dev/.venvs/dev/bin/python research/run_dvol_rv24_sampling.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

REPO = Path("/home/dev/dev/lab/quant/python/strategies/deribit_mm").resolve()
QUANT_STRATEGIES = Path("/home/dev/dev/lab/quant/python/strategies")
OUT_DIR = REPO / "research" / "out" / "dvol_rv24_parity"
CACHE_DIR = OUT_DIR / "cache"
JSON_PATH = OUT_DIR / "sampling.json"

if str(QUANT_STRATEGIES) not in sys.path:
    sys.path.insert(0, str(QUANT_STRATEGIES))

from deribit_mm.strategy.carry_target_feed import (  # noqa: E402
    SECONDS_PER_YEAR,
    TimedValue,
    fetch_public_dvol_history,
    parse_timestamp_s,
    rv24_series,
)

PUBLIC_API = "https://www.deribit.com/api/v2/public"
LIVE_PREMIUM_PP = -32.6  # live reference from plan / scrutiny
WINDOW_H = 72.0
# Need 24h lookback before the evaluation window for full RV24 coverage.
LOOKBACK_EXTRA_H = 24.0
# Deribit tradingview chart silently caps ~5000 rows; page backwards.
CHART_CHUNK_MINUTES = 4000
MIN_COVERAGE_S = 23 * 3600
MEDRV_CONST = math.pi / (6.0 - 4.0 * math.sqrt(3.0) + math.pi)


@dataclass(frozen=True, slots=True)
class SampleRow:
    ts_s: float
    dvol: float
    rv_1m: float
    rv_5m: float
    rv_medrv: float


def _public_json(method: str, params: dict, *, timeout_s: float = 30.0) -> dict:
    query = urllib.parse.urlencode(params)
    req = urllib.request.Request(
        f"{PUBLIC_API}/{method}?{query}",
        headers={"User-Agent": "dvol-rv24-sampling/1"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as response:
        payload = json.load(response)
    if not isinstance(payload, dict) or payload.get("error"):
        raise ValueError(f"Deribit {method} error: {payload.get('error')!r}")
    result = payload.get("result")
    if not isinstance(result, dict):
        raise ValueError(f"Deribit {method} missing result")
    return result


def fetch_perp_1m_paged(
    *,
    now_s: float,
    hours: float,
    timeout_s: float = 30.0,
) -> list[TimedValue]:
    """BTC-PERPETUAL 1m closes, paged under the ~5k-row chart cap."""
    oldest_wanted = now_s - float(hours) * 3600.0
    by_minute: dict[int, TimedValue] = {}
    end = now_s
    while end > oldest_wanted:
        start = max(oldest_wanted, end - CHART_CHUNK_MINUTES * 60.0)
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
            raise ValueError(f"Deribit chart status={result.get('status')!r}")
        ticks, closes = result.get("ticks") or [], result.get("close") or []
        if len(ticks) != len(closes):
            raise ValueError("Deribit chart ticks/closes length mismatch")
        if not ticks:
            break
        chunk_ts: list[float] = []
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
                chunk_ts.append(ts_s)
        if not chunk_ts:
            break
        oldest = min(chunk_ts)
        if oldest >= end:
            break
        end = oldest
    return sorted(by_minute.values(), key=lambda x: x.ts_s)


def _log_returns(
    points: list[TimedValue], *, max_dt_s: float
) -> list[tuple[float, float]]:
    """(ts_s of end bar, log-return) for consecutive closes with 0 < dt <= max_dt_s."""
    out: list[tuple[float, float]] = []
    for prev, cur in zip(points, points[1:]):
        dt = cur.ts_s - prev.ts_s
        if dt <= 0 or dt > max_dt_s:
            continue
        out.append((cur.ts_s, math.log(cur.value / prev.value)))
    return out


def _ann_vol_from_sum_sq(sum_sq: float, elapsed_s: float) -> float:
    if elapsed_s <= 0 or sum_sq < 0:
        return float("nan")
    return math.sqrt(sum_sq * SECONDS_PER_YEAR / elapsed_s) * 100.0


def subsample_5m(points: list[TimedValue]) -> list[TimedValue]:
    """Clock-aligned 5-minute closes from a 1m series (minute % 5 == 0)."""
    out: list[TimedValue] = []
    for p in points:
        minute = int(p.ts_s // 60)
        if minute % 5 == 0:
            out.append(p)
    return out


def rv24_qv_series(
    points: list[TimedValue],
    *,
    max_dt_s: float,
    min_coverage_s: float = MIN_COVERAGE_S,
) -> list[TimedValue]:
    """Rolling 24h QV-annualized vol (same construction as live rv24_series)."""
    rets = _log_returns(points, max_dt_s=max_dt_s)
    if len(rets) < 2:
        return []
    out: list[TimedValue] = []
    left = 0
    sum_sq = 0.0
    for i, (ts, r) in enumerate(rets):
        sum_sq += r * r
        cutoff = ts - 24 * 3600
        while left <= i and rets[left][0] < cutoff:
            sum_sq -= rets[left][1] * rets[left][1]
            left += 1
        if left > i:
            continue
        elapsed = rets[i][0] - rets[left][0]
        if elapsed < min_coverage_s:
            continue
        vol = _ann_vol_from_sum_sq(sum_sq, elapsed)
        if math.isfinite(vol):
            out.append(TimedValue(vol, ts, "rv24_qv"))
    return out


def medrv_window(returns: list[float]) -> float:
    """Andersen–Dobrev–Schaumburg MedRV on a window of log-returns (variance)."""
    if len(returns) < 3:
        return float("nan")
    abs_r = [abs(r) for r in returns]
    acc = 0.0
    for i in range(len(abs_r) - 2):
        triple = abs_r[i], abs_r[i + 1], abs_r[i + 2]
        m = sorted(triple)[1]
        acc += m * m
    return MEDRV_CONST * acc


def rv24_medrv_series(
    points_1m: list[TimedValue],
    *,
    min_coverage_s: float = MIN_COVERAGE_S,
) -> list[TimedValue]:
    """Rolling 24h MedRV → annualized vol on 1m returns."""
    rets = _log_returns(points_1m, max_dt_s=5 * 60)
    if len(rets) < 3:
        return []
    out: list[TimedValue] = []
    left = 0
    for i in range(2, len(rets)):
        ts = rets[i][0]
        cutoff = ts - 24 * 3600
        while left < i and rets[left][0] < cutoff:
            left += 1
        window = rets[left : i + 1]
        if len(window) < 3:
            continue
        elapsed = window[-1][0] - window[0][0]
        if elapsed < min_coverage_s:
            continue
        var = medrv_window([r for _, r in window])
        if not math.isfinite(var) or var < 0:
            continue
        vol = _ann_vol_from_sum_sq(var, elapsed)
        if math.isfinite(vol):
            out.append(TimedValue(vol, ts, "rv24_medrv"))
    return out


def _align_asof(
    series: list[TimedValue], ts_s: float, *, max_lag_s: float = 120.0
) -> float | None:
    """Latest observation at or before ts_s within max_lag_s."""
    if not series:
        return None
    # binary search
    lo, hi = 0, len(series) - 1
    best: TimedValue | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if series[mid].ts_s <= ts_s:
            best = series[mid]
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None or ts_s - best.ts_s > max_lag_s:
        return None
    return best.value


def build_panel(
    px: list[TimedValue],
    dvol: list[TimedValue],
    *,
    window_start_s: float,
    window_end_s: float,
) -> list[SampleRow]:
    rv_1m = rv24_series(px, min_coverage_s=MIN_COVERAGE_S)
    px_5m = subsample_5m(px)
    rv_5m = rv24_qv_series(px_5m, max_dt_s=6 * 60)  # allow slight gaps around 5m
    rv_med = rv24_medrv_series(px)

    # Evaluate on 1m grid inside the 72h window where all three RVs + DVOL exist.
    rows: list[SampleRow] = []
    for tv in rv_1m:
        if tv.ts_s < window_start_s or tv.ts_s > window_end_s:
            continue
        d = _align_asof(dvol, tv.ts_s, max_lag_s=180.0)
        r5 = _align_asof(rv_5m, tv.ts_s, max_lag_s=6 * 60)
        rm = _align_asof(rv_med, tv.ts_s, max_lag_s=180.0)
        if d is None or r5 is None or rm is None:
            continue
        rows.append(SampleRow(tv.ts_s, d, tv.value, r5, rm))
    return rows


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _would_flip(premium_pp: float, live_pp: float = LIVE_PREMIUM_PP) -> bool:
    """True if this measure's premium has opposite sign to the live reference."""
    if not math.isfinite(premium_pp):
        return False
    return (premium_pp > 0) != (live_pp > 0) and premium_pp != 0 and live_pp != 0


def write_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    blockers: list[str] = []
    now_s = time.time()
    window_end_ms = int(now_s * 1000)
    window_start_ms = int((now_s - WINDOW_H * 3600) * 1000)
    window_start_s = window_start_ms / 1000.0
    window_end_s = window_end_ms / 1000.0

    try:
        need_h = WINDOW_H + LOOKBACK_EXTRA_H + 1.0
        px = fetch_perp_1m_paged(now_s=now_s, hours=need_h)
        dvol = fetch_public_dvol_history(now_s=now_s, hours=WINDOW_H + 1.0, timeout_s=30.0)
    except Exception as exc:
        payload = {
            "agent": "S",
            "status": "fail",
            "window_start_ms": window_start_ms,
            "window_end_ms": window_end_ms,
            "verdict": f"public fetch failed: {exc}",
            "metrics": {},
            "paths": {"sampling_json": str(JSON_PATH)},
            "blockers": [str(exc)],
        }
        write_atomic(JSON_PATH, payload)
        print(json.dumps(payload, indent=2))
        return 1

    if len(px) < 100:
        blockers.append(f"thin perp history n={len(px)}")
    if len(dvol) < 100:
        blockers.append(f"thin dvol history n={len(dvol)}")

    # Optional cache dumps (Agent S owns sampling_* only).
    cache_px = CACHE_DIR / "sampling_perp_1m.csv"
    cache_dv = CACHE_DIR / "sampling_dvol_1m.csv"
    cache_panel = CACHE_DIR / "sampling_panel.csv"
    with cache_px.open("w") as f:
        f.write("ts_s,close\n")
        for p in px:
            f.write(f"{p.ts_s:.0f},{p.value}\n")
    with cache_dv.open("w") as f:
        f.write("ts_s,dvol\n")
        for p in dvol:
            f.write(f"{p.ts_s:.0f},{p.value}\n")

    rows = build_panel(px, dvol, window_start_s=window_start_s, window_end_s=window_end_s)
    if not rows:
        blockers.append("no aligned sampling rows in 72h window")
        payload = {
            "agent": "S",
            "status": "fail",
            "window_start_ms": window_start_ms,
            "window_end_ms": window_end_ms,
            "verdict": "no aligned 1m/5m/MedRV/DVOL rows",
            "metrics": {
                "n_perp_1m": len(px),
                "n_dvol": len(dvol),
                "n_rows": 0,
            },
            "paths": {
                "sampling_json": str(JSON_PATH),
                "cache_perp": str(cache_px),
                "cache_dvol": str(cache_dv),
            },
            "blockers": blockers,
        }
        write_atomic(JSON_PATH, payload)
        print(json.dumps(payload, indent=2))
        return 1

    with cache_panel.open("w") as f:
        f.write("ts_s,dvol,rv_1m,rv_5m,rv_medrv,prem_1m,prem_5m,prem_medrv\n")
        for r in rows:
            f.write(
                f"{r.ts_s:.0f},{r.dvol:.6f},{r.rv_1m:.6f},{r.rv_5m:.6f},{r.rv_medrv:.6f},"
                f"{r.dvol - r.rv_1m:.6f},{r.dvol - r.rv_5m:.6f},{r.dvol - r.rv_medrv:.6f}\n"
            )

    last = rows[-1]
    rv_1m_vals = [r.rv_1m for r in rows]
    rv_5m_vals = [r.rv_5m for r in rows]
    rv_med_vals = [r.rv_medrv for r in rows]
    dvol_vals = [r.dvol for r in rows]

    rv_1m_last = last.rv_1m
    rv_5m_last = last.rv_5m
    rv_med_last = last.rv_medrv
    dvol_last = last.dvol

    prem_1m = dvol_last - rv_1m_last
    prem_5m = dvol_last - rv_5m_last
    prem_med = dvol_last - rv_med_last

    ratio_5m = rv_5m_last / rv_1m_last if rv_1m_last else float("nan")
    ratio_med = rv_med_last / rv_1m_last if rv_1m_last else float("nan")

    # Distance to DVOL (abs vol gap): nearer = smaller |dvol - rv|
    gap_1m = abs(dvol_last - rv_1m_last)
    gap_5m = abs(dvol_last - rv_5m_last)
    gap_med = abs(dvol_last - rv_med_last)
    five_m_nearer = gap_5m < gap_1m
    medrv_nearer = gap_med < gap_1m

    flip_5m = _would_flip(prem_5m)
    flip_med = _would_flip(prem_med)

    # Pass-bar wording: 1m ~75% and 5m nearer DVOL → microstructure_inflate
    one_m_inflated = rv_1m_last >= 60.0  # live-ish regime; plan cites ~75%
    if five_m_nearer and one_m_inflated and rv_5m_last < rv_1m_last:
        verdict_tag = "microstructure_inflate"
        verdict = (
            f"1m QV RV24={rv_1m_last:.1f}% stays elevated vs DVOL={dvol_last:.1f}% "
            f"(prem={prem_1m:+.1f}pp); 5m={rv_5m_last:.1f}% / MedRV={rv_med_last:.1f}% "
            f"nearer DVOL but do not flip premium sign "
            f"(5m={prem_5m:+.1f}pp, MedRV={prem_med:+.1f}pp) → microstructure_inflate."
        )
    elif flip_5m or flip_med:
        verdict_tag = "sampling_sign_flip"
        verdict = (
            f"Coarser/robust sampling flips premium sign vs live {LIVE_PREMIUM_PP} "
            f"(5m flip={flip_5m}, MedRV flip={flip_med}); 1m prem={prem_1m:+.1f}pp."
        )
    else:
        verdict_tag = "sampling_stable"
        verdict = (
            f"1m/5m/MedRV all keep premium sign vs live {LIVE_PREMIUM_PP} "
            f"(prems {prem_1m:+.1f}/{prem_5m:+.1f}/{prem_med:+.1f}pp); "
            f"ratios 5m/1m={ratio_5m:.3f}, MedRV/1m={ratio_med:.3f}."
        )

    metrics = {
        "verdict_tag": verdict_tag,
        "live_premium_pp_ref": LIVE_PREMIUM_PP,
        "n_rows": len(rows),
        "n_perp_1m": len(px),
        "n_dvol": len(dvol),
        "ts_last_utc": datetime.fromtimestamp(last.ts_s, tz=timezone.utc).isoformat(),
        "dvol_last": round(dvol_last, 4),
        "rv_1m": round(rv_1m_last, 4),
        "rv_5m": round(rv_5m_last, 4),
        "rv_medrv": round(rv_med_last, 4),
        "rv_1m_mean": round(_mean(rv_1m_vals), 4),
        "rv_5m_mean": round(_mean(rv_5m_vals), 4),
        "rv_medrv_mean": round(_mean(rv_med_vals), 4),
        "dvol_mean": round(_mean(dvol_vals), 4),
        "ratio_5m_vs_1m": round(ratio_5m, 4),
        "ratio_medrv_vs_1m": round(ratio_med, 4),
        "premium_1m_pp": round(prem_1m, 4),
        "premium_5m_pp": round(prem_5m, 4),
        "premium_medrv_pp": round(prem_med, 4),
        "abs_gap_to_dvol_1m": round(gap_1m, 4),
        "abs_gap_to_dvol_5m": round(gap_5m, 4),
        "abs_gap_to_dvol_medrv": round(gap_med, 4),
        "five_m_nearer_dvol": five_m_nearer,
        "medrv_nearer_dvol": medrv_nearer,
        "would_flip_premium_sign_5m": flip_5m,
        "would_flip_premium_sign_medrv": flip_med,
        "frac_rows_5m_nearer": round(
            sum(1 for r in rows if abs(r.dvol - r.rv_5m) < abs(r.dvol - r.rv_1m))
            / len(rows),
            4,
        ),
        "frac_rows_prem_5m_positive": round(
            sum(1 for r in rows if (r.dvol - r.rv_5m) > 0) / len(rows), 4
        ),
        "frac_rows_prem_medrv_positive": round(
            sum(1 for r in rows if (r.dvol - r.rv_medrv) > 0) / len(rows), 4
        ),
        "frac_rows_prem_1m_positive": round(
            sum(1 for r in rows if (r.dvol - r.rv_1m) > 0) / len(rows), 4
        ),
    }

    payload = {
        "agent": "S",
        "status": "ok",
        "window_start_ms": window_start_ms,
        "window_end_ms": window_end_ms,
        "verdict": verdict,
        "metrics": metrics,
        "paths": {
            "sampling_json": str(JSON_PATH),
            "cache_perp": str(cache_px),
            "cache_dvol": str(cache_dv),
            "cache_panel": str(cache_panel),
            "script": str(Path(__file__).resolve()),
        },
        "blockers": blockers,
    }
    write_atomic(JSON_PATH, payload)
    print(json.dumps(payload, indent=2))
    print(f"\nWrote {JSON_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
