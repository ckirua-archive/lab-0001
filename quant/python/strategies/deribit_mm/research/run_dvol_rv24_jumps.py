#!/usr/bin/env python3
"""Agent J — Jump-day diagnostics for DVOL−RV24 parity (exp 5).

Public BTC-PERPETUAL 1m path → daily RV vs BPV/MedRV jump share around the
UTC day(s) where causal RV24 peeks near the live ~75% level. Classifies the
spike as jump-dominated vs continuous; checks whether DVOL lagged the spike.

Writes (atomic rename):
  research/out/dvol_rv24_parity/jumps.json
Optional:
  research/out/dvol_rv24_parity/jumps_path.png
  research/out/dvol_rv24_parity/cache/jumps_*

Usage:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  PYTHONPATH=/home/dev/dev/lab/quant/python/strategies \\
    /home/dev/.venvs/dev/bin/python research/run_dvol_rv24_jumps.py

No LIVE. Does not touch carry_target*.py.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

QUANT_STRATEGIES = Path("/home/dev/dev/lab/quant/python/strategies")
if str(QUANT_STRATEGIES) not in sys.path:
    sys.path.insert(0, str(QUANT_STRATEGIES))

from deribit_mm.strategy.carry_target_feed import (  # noqa: E402
    SECONDS_PER_YEAR,
    TimedValue,
    fetch_public_dvol_history,
    fetch_public_price_history,
    rv24_series,
)

REPO = Path("/home/dev/dev/lab/quant/python/strategies/deribit_mm").resolve()
OUT_DIR = REPO / "research" / "out" / "dvol_rv24_parity"
CACHE_DIR = OUT_DIR / "cache"

# Live context from plan: RV24 peeks near ~75% while premium ≈ −32.6.
LIVE_RV_PEEK_PCT = 75.0
PEEK_TOL_PP = 15.0  # treat RV24 in [60, 90] as "near live peek"
JUMP_FRAC_DOMINATED = 0.35  # jump share above this → jump_dominated
WINDOW_HOURS = 72.0
# Need ~24h burn-in before first causal RV24 + full calendar days → fetch extra.
FETCH_HOURS = 96.0


def _log_returns(closes: np.ndarray, ts_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Adjacent log-returns keeping only dt in (0, 5m]."""
    rets: list[float] = []
    ret_ts: list[float] = []
    for i in range(1, len(closes)):
        dt = float(ts_s[i] - ts_s[i - 1])
        if dt <= 0 or dt > 5 * 60:
            continue
        a, b = float(closes[i - 1]), float(closes[i])
        if a <= 0 or b <= 0:
            continue
        rets.append(math.log(b / a))
        ret_ts.append(float(ts_s[i]))
    return np.asarray(rets, dtype=float), np.asarray(ret_ts, dtype=float)


def realized_variance(r: np.ndarray) -> float:
    if r.size < 1:
        return float("nan")
    return float(np.sum(r * r))


def bipower_variation(r: np.ndarray) -> float:
    """Barndorff-Nielsen–Shephard BPV = μ1^{-2} Σ |r_i||r_{i-1}|."""
    if r.size < 2:
        return float("nan")
    mu1 = math.sqrt(2.0 / math.pi)
    return float(np.sum(np.abs(r[1:]) * np.abs(r[:-1])) / (mu1**2))


def median_realized_variance(r: np.ndarray) -> float:
    """Andersen–Dobrev–Schaumburg MedRV on adjacent triples."""
    if r.size < 3:
        return float("nan")
    abs_r = np.abs(r)
    meds = np.array(
        [float(np.median(abs_r[i : i + 3])) for i in range(len(abs_r) - 2)],
        dtype=float,
    )
    const = math.pi / (6.0 - 4.0 * math.sqrt(3.0) + math.pi)
    return float(const * np.sum(meds * meds))


def ann_vol_from_qv(qv: float, elapsed_s: float) -> float:
    if not math.isfinite(qv) or elapsed_s <= 0:
        return float("nan")
    return math.sqrt(max(0.0, qv) * SECONDS_PER_YEAR / elapsed_s) * 100.0


def jump_fraction(rv: float, robust: float) -> float:
    """RJ/RV with RJ = max(RV − robust, 0)."""
    if not math.isfinite(rv) or rv <= 0 or not math.isfinite(robust):
        return float("nan")
    return float(max(rv - robust, 0.0) / rv)


def utc_day_key(ts_s: float) -> str:
    return datetime.fromtimestamp(ts_s, tz=timezone.utc).strftime("%Y-%m-%d")


def day_bounds_s(day: str) -> tuple[float, float]:
    start = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    start_s = start.timestamp()
    return start_s, start_s + 24 * 3600


def daily_jump_row(
    day: str, ret: np.ndarray, ret_ts: np.ndarray
) -> dict[str, float | str | int] | None:
    lo, hi = day_bounds_s(day)
    mask = (ret_ts >= lo) & (ret_ts < hi)
    r = ret[mask]
    if r.size < 30:
        return None
    t = ret_ts[mask]
    elapsed = float(t[-1] - t[0]) if t.size >= 2 else 0.0
    rv = realized_variance(r)
    bpv = bipower_variation(r)
    med = median_realized_variance(r)
    jf_bpv = jump_fraction(rv, bpv)
    jf_med = jump_fraction(rv, med)
    fracs = [x for x in (jf_bpv, jf_med) if math.isfinite(x)]
    jf = float(sum(fracs) / len(fracs)) if fracs else float("nan")
    return {
        "day": day,
        "n_returns": int(r.size),
        "elapsed_s": elapsed,
        "rv_qv": rv,
        "bpv_qv": bpv,
        "medrv_qv": med,
        "rv_ann_pct": ann_vol_from_qv(rv, elapsed if elapsed > 0 else 24 * 3600),
        "bpv_ann_pct": ann_vol_from_qv(bpv, elapsed if elapsed > 0 else 24 * 3600),
        "medrv_ann_pct": ann_vol_from_qv(med, elapsed if elapsed > 0 else 24 * 3600),
        "jump_fraction_bpv": jf_bpv,
        "jump_fraction_medrv": jf_med,
        "jump_fraction": jf,
    }


def classify(jump_frac: float) -> str:
    if not math.isfinite(jump_frac):
        return "unknown"
    if jump_frac >= JUMP_FRAC_DOMINATED:
        return "jump_dominated"
    return "continuous"


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    blockers: list[str] = []
    now_s = datetime.now(tz=timezone.utc).timestamp()
    window_end_ms = int(now_s * 1000)
    window_start_ms = int((now_s - WINDOW_HOURS * 3600) * 1000)

    try:
        prices = fetch_public_price_history(now_s=now_s, hours=FETCH_HOURS, timeout_s=30.0)
    except Exception as exc:  # noqa: BLE001
        payload = {
            "agent": "J",
            "status": "fail",
            "window_start_ms": window_start_ms,
            "window_end_ms": window_end_ms,
            "verdict": f"Failed to fetch public PERP 1m: {exc}",
            "metrics": {},
            "paths": {},
            "blockers": [f"fetch_public_price_history: {exc}"],
        }
        atomic_write_json(OUT_DIR / "jumps.json", payload)
        print(json.dumps(payload, indent=2))
        return 1

    try:
        dvol = fetch_public_dvol_history(now_s=now_s, hours=FETCH_HOURS, timeout_s=30.0)
    except Exception as exc:  # noqa: BLE001
        dvol = []
        blockers.append(f"fetch_public_dvol_history: {exc}")

    if len(prices) < 100:
        blockers.append(f"sparse_prices n={len(prices)}")

    rvs = rv24_series(prices)
    win_lo = window_start_ms / 1000.0
    win_hi = window_end_ms / 1000.0
    rvs_win = [tv for tv in rvs if win_lo <= tv.ts_s <= win_hi]
    prices_win = [tv for tv in prices if win_lo - 24 * 3600 <= tv.ts_s <= win_hi]
    dvol_win = [tv for tv in dvol if win_lo <= tv.ts_s <= win_hi]

    if not rvs_win:
        blockers.append("no_rv24_in_window")

    peak_tv: TimedValue | None = max(rvs_win, key=lambda x: x.value) if rvs_win else None
    near_peek = [
        tv for tv in rvs_win if abs(tv.value - LIVE_RV_PEEK_PCT) <= PEEK_TOL_PP
    ]
    focus_tv = (
        min(near_peek, key=lambda x: abs(x.value - LIVE_RV_PEEK_PCT))
        if near_peek
        else peak_tv
    )

    closes = np.asarray([tv.value for tv in prices], dtype=float)
    ts_all = np.asarray([tv.ts_s for tv in prices], dtype=float)
    ret, ret_ts = _log_returns(closes, ts_all)

    days: set[str] = set()
    for tv in prices_win:
        days.add(utc_day_key(tv.ts_s))
    if focus_tv is not None:
        days.add(utc_day_key(focus_tv.ts_s))
    day_rows = []
    for day in sorted(days):
        row = daily_jump_row(day, ret, ret_ts)
        if row is not None:
            day_rows.append(row)

    peak_day = (
        utc_day_key(focus_tv.ts_s)
        if focus_tv is not None
        else (day_rows[-1]["day"] if day_rows else None)
    )
    peak_row = next((r for r in day_rows if r["day"] == peak_day), None)
    if peak_row is None and day_rows:
        peak_row = max(
            day_rows,
            key=lambda r: float(r["rv_ann_pct"])
            if math.isfinite(float(r["rv_ann_pct"]))
            else -1.0,
        )
        peak_day = str(peak_row["day"])

    jump_frac = float(peak_row["jump_fraction"]) if peak_row else float("nan")
    classification = classify(jump_frac)

    dvol_lagged: bool | None = None
    dvol_lag_hours: float | None = None
    if focus_tv is not None and dvol_win:
        peak_ts = focus_tv.ts_s
        pre = [tv for tv in dvol_win if peak_ts - 30 * 60 <= tv.ts_s <= peak_ts]
        post = [tv for tv in dvol_win if peak_ts < tv.ts_s <= peak_ts + 6 * 3600]
        if pre and post:
            dvol_at_peak = pre[-1].value
            post_max = max(post, key=lambda x: x.value)
            if post_max.value > dvol_at_peak + 0.5:
                dvol_lag_hours = (post_max.ts_s - peak_ts) / 3600.0
                dvol_lagged = dvol_lag_hours > 0.25
            else:
                dvol_lagged = True
                dvol_lag_hours = None
        elif not post:
            blockers.append("insufficient_dvol_post_peak")
        else:
            blockers.append("insufficient_dvol_pre_peak")

    premium_at_peak: float | None = None
    dvol_at_peak_val: float | None = None
    if focus_tv is not None and dvol_win:
        earlier = [tv for tv in dvol_win if tv.ts_s <= focus_tv.ts_s]
        if earlier:
            dvol_at_peak_val = earlier[-1].value
            premium_at_peak = dvol_at_peak_val - focus_tv.value

    rv24_peak_pct = float(peak_tv.value) if peak_tv else float("nan")
    focus_rv24_pct = float(focus_tv.value) if focus_tv else float("nan")

    verdict_bits = []
    if peak_day:
        if math.isfinite(jump_frac):
            verdict_bits.append(
                f"Peak-focus day {peak_day}: jump_fraction={jump_frac:.3f} → {classification}"
            )
        else:
            verdict_bits.append(
                f"Peak-focus day {peak_day}: jump_fraction unavailable → {classification}"
            )
    if focus_tv is not None:
        verdict_bits.append(
            f"RV24 focus={focus_rv24_pct:.1f}% (window peak={rv24_peak_pct:.1f}%)"
        )
    if dvol_lagged is True:
        lag_s = (
            f", lag≈{dvol_lag_hours:.2f}h"
            if dvol_lag_hours is not None
            else " (no catch-up)"
        )
        verdict_bits.append(f"DVOL lagged the RV spike{lag_s}")
    elif dvol_lagged is False:
        verdict_bits.append("DVOL did not lag the RV spike")
    verdict = "; ".join(verdict_bits) if verdict_bits else "Insufficient data for jump diagnostics."

    cache_prices = CACHE_DIR / "jumps_perp_1m.csv"
    with cache_prices.open("w") as f:
        f.write("ts_s,ts_utc,close\n")
        for tv in prices:
            f.write(
                f"{tv.ts_s:.3f},"
                f"{datetime.fromtimestamp(tv.ts_s, tz=timezone.utc).isoformat()},"
                f"{tv.value:.8f}\n"
            )
    cache_days = CACHE_DIR / "jumps_daily.csv"
    with cache_days.open("w") as f:
        cols = [
            "day",
            "n_returns",
            "rv_ann_pct",
            "bpv_ann_pct",
            "medrv_ann_pct",
            "jump_fraction",
            "jump_fraction_bpv",
            "jump_fraction_medrv",
        ]
        f.write(",".join(cols) + "\n")
        for row in day_rows:
            f.write(",".join(str(row.get(c, "")) for c in cols) + "\n")

    plot_path: Path | None = OUT_DIR / "jumps_path.png"
    try:
        fig, axes = plt.subplots(
            3, 1, figsize=(11, 8), sharex=True, constrained_layout=True
        )
        if rvs_win:
            axes[0].plot(
                [datetime.fromtimestamp(tv.ts_s, tz=timezone.utc) for tv in rvs_win],
                [tv.value for tv in rvs_win],
                color="#1f4e79",
                lw=1.2,
                label="RV24 ann %",
            )
            axes[0].axhline(
                LIVE_RV_PEEK_PCT,
                color="#c44e52",
                ls="--",
                lw=0.9,
                label="live peek ~75%",
            )
            if focus_tv is not None:
                axes[0].axvline(
                    datetime.fromtimestamp(focus_tv.ts_s, tz=timezone.utc),
                    color="#e67e22",
                    ls=":",
                    lw=1.0,
                    label="focus peak",
                )
            axes[0].set_ylabel("RV24 %")
            axes[0].legend(loc="upper left", fontsize=8)
            axes[0].set_title("Jump-day diagnostics — public BTC-PERPETUAL 1m")
        if dvol_win:
            axes[1].plot(
                [datetime.fromtimestamp(tv.ts_s, tz=timezone.utc) for tv in dvol_win],
                [tv.value for tv in dvol_win],
                color="#2a9d8f",
                lw=1.2,
                label="DVOL",
            )
            axes[1].set_ylabel("DVOL")
            axes[1].legend(loc="upper left", fontsize=8)
        days_sorted = [r["day"] for r in day_rows]
        jf_vals = [float(r["jump_fraction"]) for r in day_rows]
        if days_sorted:
            x = [
                datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                for d in days_sorted
            ]
            axes[2].bar(
                x, jf_vals, width=0.8, color="#6c757d", align="center", label="jump_fraction"
            )
            axes[2].axhline(
                JUMP_FRAC_DOMINATED,
                color="#c44e52",
                ls="--",
                lw=0.9,
                label="dominated thr",
            )
            finite_jf = [v for v in jf_vals if math.isfinite(v)]
            ymax = max(1.0, (max(finite_jf) if finite_jf else 0.5) * 1.15)
            axes[2].set_ylabel("jump share")
            axes[2].set_ylim(0, ymax)
            axes[2].legend(loc="upper left", fontsize=8)
        axes[2].set_xlabel("UTC")
        fig.savefig(plot_path, dpi=120)
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        blockers.append(f"plot_failed: {exc}")
        plot_path = None

    metrics = {
        "jump_fraction": jump_frac,
        "jump_fraction_bpv": float(peak_row["jump_fraction_bpv"]) if peak_row else float("nan"),
        "jump_fraction_medrv": float(peak_row["jump_fraction_medrv"]) if peak_row else float("nan"),
        "peak_day": peak_day,
        "classification": classification,
        "rv24_window_peak_pct": rv24_peak_pct,
        "rv24_focus_pct": focus_rv24_pct,
        "rv24_focus_ts_utc": (
            datetime.fromtimestamp(focus_tv.ts_s, tz=timezone.utc).isoformat()
            if focus_tv
            else None
        ),
        "dvol_at_focus": dvol_at_peak_val,
        "premium_at_focus_pp": premium_at_peak,
        "dvol_lagged": dvol_lagged,
        "dvol_lag_hours": dvol_lag_hours,
        "live_rv_peek_pct": LIVE_RV_PEEK_PCT,
        "jump_dominated_threshold": JUMP_FRAC_DOMINATED,
        "n_prices": len(prices),
        "n_rv24_window": len(rvs_win),
        "n_dvol_window": len(dvol_win),
        "daily": day_rows,
        "peak_day_rv_ann_pct": float(peak_row["rv_ann_pct"]) if peak_row else float("nan"),
        "peak_day_bpv_ann_pct": float(peak_row["bpv_ann_pct"]) if peak_row else float("nan"),
        "peak_day_medrv_ann_pct": float(peak_row["medrv_ann_pct"]) if peak_row else float("nan"),
    }

    paths = {
        "jumps_json": str(OUT_DIR / "jumps.json"),
        "cache_perp_1m": str(cache_prices),
        "cache_daily": str(cache_days),
    }
    if plot_path is not None and plot_path.exists():
        paths["plot"] = str(plot_path)

    status = "ok" if peak_row is not None and math.isfinite(jump_frac) else "fail"
    if status == "fail" and "no_rv24_in_window" not in "".join(blockers):
        blockers.append("missing_peak_day_jump_fraction")

    payload = {
        "agent": "J",
        "status": status,
        "window_start_ms": window_start_ms,
        "window_end_ms": window_end_ms,
        "verdict": verdict,
        "metrics": metrics,
        "paths": paths,
        "blockers": blockers,
    }
    out_json = OUT_DIR / "jumps.json"
    atomic_write_json(out_json, payload)
    print(
        json.dumps(
            {
                "status": status,
                "path": str(out_json),
                "jump_fraction": jump_frac,
                "peak_day": peak_day,
                "classification": classification,
                "verdict": verdict,
            },
            indent=2,
        )
    )
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
