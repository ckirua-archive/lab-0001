"""Stage 1: causal stack-close EV dataset (one row per stack event).

Hard no-lookahead rule, enforced by tests:
  * FEATURES use only data with timestamp <= ``bar_end`` (event bar close).
    The feature-side bar-close mid is the *last* trade with ``ts <= bar_end``.
  * LABELS use only trades with ``ts >= bar_end`` (entry = first trade at/after
    ``bar_end`` via :func:`mm_prof.research.forward.mid_at_or_after`; forward
    marks strictly after that).

Fade convention: ``direction=+1`` (buy stack) fades short, so
``fade_ret = -direction * forward_return``.

Stack: NumPy only; Polars just for Parquet I/O. No pandas (repo rule).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from mm_prof.research.forward import mid_at_or_after, mid_before
from mm_prof.research.stack_features import (
    compute_stack_events,
    load_footprint_levels,
    sort_levels,
)

US_HOUR = 3_600_000_000

HORIZONS_US: dict[str, int] = {
    "15m": 900_000_000,
    "30m": 1_800_000_000,
    "1h": 3_600_000_000,
    "2h": 7_200_000_000,
}
COSTS_BPS: tuple[float, ...] = (2.0, 4.0, 8.0)
MAE_MFE_HORIZON_US = 7_200_000_000
MAE_MFE_STEP_US = 60_000_000

DEFAULT_RATIO_THRESHOLDS: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0)
DEFAULT_MIN_STACK_LENGTHS: tuple[int, ...] = (3, 5)

# Causal features (data <= bar_end only). Kept as an explicit manifest so the
# no-lookahead tests can iterate every feature column.
FEATURE_COLUMNS: tuple[str, ...] = (
    "direction",
    "stack_length",
    "ratio_min",
    "ratio_median",
    "ratio_max",
    "band_pos",
    "price_low",
    "price_high",
    "bar_low",
    "bar_high",
    "mid_close",
    "delta_sum_1",
    "delta_sum_3",
    "delta_sum_6",
    "delta_sign_1",
    "delta_sign_3",
    "delta_sign_6",
    "logret_1",
    "logret_3",
    "logret_6",
    "rvol_6",
    "rvol_24",
    "vol_ratio_24",
    "hour_utc",
    "dist_vwap_prior",
    "dist_poc_prior",
)

LABEL_COLUMNS: tuple[str, ...] = (
    "entry_px",
    *(f"fade_ret_{h}" for h in HORIZONS_US),
    "fade_mae_2h",
    "fade_mfe_2h",
    *(
        f"fade_net_{h}_{int(c)}bps"
        for h in HORIZONS_US
        for c in COSTS_BPS
    ),
)


def _rolling_sum(x: np.ndarray, k: int) -> np.ndarray:
    """Trailing sum over the last ``k`` entries including current; NaN-padded head."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n >= k >= 1:
        out[k - 1 :] = sliding_window_view(x, k).sum(axis=1)
    return out


def _rolling_median_prev(x: np.ndarray, k: int) -> np.ndarray:
    """Median of the *previous* ``k`` entries (excluding current); NaN-padded head."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n > k >= 1:
        out[k:] = np.median(sliding_window_view(x, k), axis=1)[: n - k]
    return out


def _prior_session_distances(
    bar_end: np.ndarray,
    mid_close: np.ndarray,
    sessions: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Distance of mid_close from the PRIOR session's vwap/poc in vwap_std units.

    Prior session = most recent row with ``session_end <= bar_end`` (strictly
    completed sessions only — no partial-session peeking).
    """
    n = bar_end.shape[0]
    dist_vwap = np.full(n, np.nan, dtype=np.float64)
    dist_poc = np.full(n, np.nan, dtype=np.float64)
    if not sessions or "session_end" not in sessions:
        return dist_vwap, dist_poc
    se = np.asarray(sessions["session_end"], dtype=np.int64)
    if se.shape[0] == 0:
        return dist_vwap, dist_poc
    order = np.argsort(se, kind="mergesort")
    se_sorted = se[order]
    vwap = np.asarray(sessions["vwap"], dtype=np.float64)[order]
    std = np.asarray(sessions["vwap_std"], dtype=np.float64)[order]
    poc = np.asarray(sessions["poc"], dtype=np.float64)[order]

    j = np.searchsorted(se_sorted, bar_end, side="right") - 1
    jj = np.maximum(j, 0)
    ok = (j >= 0) & np.isfinite(mid_close) & np.isfinite(std[jj]) & (std[jj] > 0)
    dist_vwap[ok] = (mid_close[ok] - vwap[jj][ok]) / std[jj][ok]
    dist_poc[ok] = (mid_close[ok] - poc[jj][ok]) / std[jj][ok]
    return dist_vwap, dist_poc


def compute_bar_features(
    bars: dict[str, np.ndarray],
    trade_ts: np.ndarray,
    trade_px: np.ndarray,
    sessions: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Per-bar causal features aligned to ``bars`` (sorted by bar_index).

    ``bars`` needs bar_index, bar_end, bar_delta, total_volume. All trailing
    windows end at the bar itself (its own delta/volume are known at bar_end);
    they can never touch a bar with ``bar_end`` greater than the event's.
    """
    bar_end = np.asarray(bars["bar_end"], dtype=np.int64)
    delta = np.asarray(bars["bar_delta"], dtype=np.float64)
    volume = np.asarray(bars["total_volume"], dtype=np.float64)

    # Causal bar-close mid: LAST trade with ts <= bar_end (never a future trade).
    mid_close = mid_before(trade_ts, trade_px, bar_end + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        logm = np.log(mid_close)

    out: dict[str, np.ndarray] = {"mid_close": mid_close}
    n = bar_end.shape[0]
    for k in (1, 3, 6):
        lr = np.full(n, np.nan, dtype=np.float64)
        if n > k:
            lr[k:] = logm[k:] - logm[:-k]
        out[f"logret_{k}"] = lr
        out[f"delta_sum_{k}"] = _rolling_sum(delta, k)
        out[f"delta_sign_{k}"] = _rolling_sum(np.sign(delta), k) / float(k)

    r1sq = np.square(out["logret_1"])
    out["rvol_6"] = np.sqrt(_rolling_sum(r1sq, 6))
    out["rvol_24"] = np.sqrt(_rolling_sum(r1sq, 24))

    med24 = _rolling_median_prev(volume, 24)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["vol_ratio_24"] = np.where(med24 > 0, volume / med24, np.nan)

    out["hour_utc"] = ((bar_end // US_HOUR) % 24).astype(np.int64)

    dist_vwap, dist_poc = _prior_session_distances(bar_end, mid_close, sessions or {})
    out["dist_vwap_prior"] = dist_vwap
    out["dist_poc_prior"] = dist_poc
    return out


def compute_bar_labels(
    bar_end: np.ndarray,
    trade_ts: np.ndarray,
    trade_px: np.ndarray,
) -> dict[str, np.ndarray]:
    """Direction-agnostic forward-mark primitives per bar close.

    Entry mark ``m0`` = first trade at/after ``bar_end``. ``fwd_ret_<h>`` uses
    the first trade at/after ``bar_end + horizon``. ``path_min/max_frac`` are
    the min/max fractional excursion vs ``m0`` sampled on a 1-minute forward
    grid over 2h (entry point included, so min <= 0 <= max).
    """
    bar_end = np.asarray(bar_end, dtype=np.int64)
    n = bar_end.shape[0]
    m0 = mid_at_or_after(trade_ts, trade_px, bar_end)
    out: dict[str, np.ndarray] = {"m0": m0}
    with np.errstate(invalid="ignore", divide="ignore"):
        for name, h_us in HORIZONS_US.items():
            mh = mid_at_or_after(trade_ts, trade_px, bar_end + int(h_us))
            out[f"fwd_ret_{name}"] = (mh - m0) / m0

    n_steps = int(MAE_MFE_HORIZON_US // MAE_MFE_STEP_US)
    offsets = (np.arange(1, n_steps + 1, dtype=np.int64)) * int(MAE_MFE_STEP_US)
    if n:
        times = bar_end[:, None] + offsets[None, :]
        mids = mid_at_or_after(trade_ts, trade_px, times.ravel()).reshape(n, n_steps)
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = (mids - m0[:, None]) / m0[:, None]
        # fmin/fmax ignore NaN (grid points past tape end) unless all are NaN.
        path_min = np.fmin(np.fmin.reduce(frac, axis=1), 0.0)
        path_max = np.fmax(np.fmax.reduce(frac, axis=1), 0.0)
        dead = ~np.isfinite(frac).any(axis=1)
        path_min[dead] = np.nan
        path_max[dead] = np.nan
    else:
        path_min = np.empty(0, dtype=np.float64)
        path_max = np.empty(0, dtype=np.float64)
    out["path_min_frac"] = path_min
    out["path_max_frac"] = path_max
    return out


def _sort_bars(bars: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    order = np.argsort(np.asarray(bars["bar_index"], dtype=np.int64), kind="mergesort")
    return {k: np.asarray(v)[order] for k, v in bars.items()}


def build_dataset(
    levels: dict[str, np.ndarray],
    bars: dict[str, np.ndarray],
    trade_ts: np.ndarray,
    trade_px: np.ndarray,
    sessions: dict[str, np.ndarray] | None = None,
    *,
    ratio_thresholds: Sequence[float] = DEFAULT_RATIO_THRESHOLDS,
    min_stack_lengths: Sequence[int] = DEFAULT_MIN_STACK_LENGTHS,
    holdout_cut_us: int | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """One row per (config, stack event). Returns (columns, meta).

    A stack found at a high threshold reappears at lower thresholds — expected;
    downstream filters on the (ratio_threshold, min_stack_length) columns.
    """
    sorted_levels = sort_levels(levels)
    bars = _sort_bars(bars)
    bar_index_arr = np.asarray(bars["bar_index"], dtype=np.int64)
    bar_end_arr = np.asarray(bars["bar_end"], dtype=np.int64)

    feats = compute_bar_features(bars, trade_ts, trade_px, sessions)
    labels = compute_bar_labels(bar_end_arr, trade_ts, trade_px)

    chunks: list[dict[str, np.ndarray]] = []
    meta: dict[str, Any] = {"configs": [], "n_dropped_unmatched_bars": 0, "n_bar_end_mismatch": 0}
    for thr in ratio_thresholds:
        for ms in min_stack_lengths:
            ev = compute_stack_events(
                sorted_levels,
                ratio_threshold=float(thr),
                min_stack_length=int(ms),
                assume_sorted=True,
            )
            pos = np.searchsorted(bar_index_arr, ev["bar_index"])
            pos_c = np.clip(pos, 0, max(bar_index_arr.shape[0] - 1, 0))
            matched = (
                (bar_index_arr.shape[0] > 0)
                & (pos < bar_index_arr.shape[0])
                & (bar_index_arr[pos_c] == ev["bar_index"])
            )
            n_drop = int((~matched).sum())
            meta["n_dropped_unmatched_bars"] += n_drop
            ev = {k: v[matched] for k, v in ev.items()}
            pos = pos_c[matched]
            meta["n_bar_end_mismatch"] += int(
                (np.abs(bar_end_arr[pos] - ev["bar_end"]) > 0).sum()
            )

            n = int(ev["bar_end"].shape[0])
            d = ev["direction"].astype(np.float64)
            band_mid = 0.5 * (ev["price_low"] + ev["price_high"])
            rng = ev["bar_high"] - ev["bar_low"]
            with np.errstate(invalid="ignore", divide="ignore"):
                band_pos = np.where(rng > 0, (band_mid - ev["bar_low"]) / rng, np.nan)

            event_ts = ev["bar_end"]
            cols: dict[str, np.ndarray] = {
                "ratio_threshold": np.full(n, float(thr), dtype=np.float64),
                "min_stack_length": np.full(n, int(ms), dtype=np.int64),
                "event_ts": event_ts,
                "bar_index": ev["bar_index"],
                "is_holdout": (
                    event_ts >= int(holdout_cut_us)
                    if holdout_cut_us is not None
                    else np.zeros(n, dtype=np.bool_)
                ),
                "direction": ev["direction"].astype(np.int64),
                "stack_length": ev["stack_length"].astype(np.int64),
                "ratio_min": ev["ratio_min"],
                "ratio_median": ev["ratio_median"],
                "ratio_max": ev["ratio_max"],
                "band_pos": band_pos,
                "price_low": ev["price_low"],
                "price_high": ev["price_high"],
                "bar_low": ev["bar_low"],
                "bar_high": ev["bar_high"],
            }
            for name in (
                "mid_close",
                "delta_sum_1",
                "delta_sum_3",
                "delta_sum_6",
                "delta_sign_1",
                "delta_sign_3",
                "delta_sign_6",
                "logret_1",
                "logret_3",
                "logret_6",
                "rvol_6",
                "rvol_24",
                "vol_ratio_24",
                "hour_utc",
                "dist_vwap_prior",
                "dist_poc_prior",
            ):
                cols[name] = feats[name][pos]

            cols["entry_px"] = labels["m0"][pos]
            for h in HORIZONS_US:
                fade = -d * labels[f"fwd_ret_{h}"][pos]
                cols[f"fade_ret_{h}"] = fade
                for c in COSTS_BPS:
                    cols[f"fade_net_{h}_{int(c)}bps"] = fade - c * 1e-4
            a = -d * labels["path_min_frac"][pos]
            b = -d * labels["path_max_frac"][pos]
            cols["fade_mfe_2h"] = np.fmax(a, b)
            cols["fade_mae_2h"] = np.fmin(a, b)

            chunks.append(cols)
            n_hold = int(np.asarray(cols["is_holdout"]).sum())
            meta["configs"].append(
                {
                    "ratio_threshold": float(thr),
                    "min_stack_length": int(ms),
                    "n_events": n,
                    "n_tune": n - n_hold,
                    "n_holdout": n_hold,
                }
            )

    if not chunks:
        return {}, meta
    keys = list(chunks[0].keys())
    out = {k: np.concatenate([c[k] for c in chunks]) for k in keys}
    meta["n_rows"] = int(out["event_ts"].shape[0])
    meta["holdout_cut_us"] = holdout_cut_us
    return out, meta


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1: causal stack-close EV dataset")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument(
        "--out", type=Path, default=None, help="default: <data-root>/research/stack_ev_dataset.parquet"
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    out_path = args.out or (args.data_root / "research" / "stack_ev_dataset.parquet")

    from mm_prof.io_parquet import read_columns_parquet, write_columns_parquet
    from mm_prof.research.h11_event_sim import load_h11_bundle
    from mm_prof.research.load import derived_table_path

    print("loading trades + hourly bar_delta (takes ~2-3 min)...", flush=True)
    data = load_h11_bundle(args.data_root, args.symbol)
    sessions = read_columns_parquet(
        derived_table_path(args.data_root, "session_metrics", args.symbol) / "part.parquet"
    )
    print("loading footprint levels...", flush=True)
    levels = load_footprint_levels(args.data_root, args.symbol)
    print(
        f"holdout_cut_us={data.holdout_cut_us} "
        f"({data.holdout_meta.get('n_tune_days')}d tune / "
        f"{data.holdout_meta.get('n_holdout_days')}d holdout)",
        flush=True,
    )

    cols, meta = build_dataset(
        levels,
        data.bar_delta,
        data.trade_ts,
        data.trade_px,
        sessions,
        holdout_cut_us=data.holdout_cut_us,
    )
    n = write_columns_parquet(out_path, cols)
    print(f"wrote {out_path} rows={n}")
    for cfg in meta["configs"]:
        print(
            f"  ratio>={cfg['ratio_threshold']:.1f} min_stack={cfg['min_stack_length']}: "
            f"n={cfg['n_events']} tune={cfg['n_tune']} holdout={cfg['n_holdout']}"
        )
    if meta["n_dropped_unmatched_bars"] or meta["n_bar_end_mismatch"]:
        print(
            f"  quirks: dropped_unmatched_bars={meta['n_dropped_unmatched_bars']} "
            f"bar_end_mismatch={meta['n_bar_end_mismatch']}"
        )

    # Tune-window-only sanity readout (no holdout peeking).
    sel = (
        (cols["ratio_threshold"] == 2.0)
        & (cols["min_stack_length"] == 3)
        & ~cols["is_holdout"]
    )
    fade = cols["fade_ret_1h"][sel]
    fade = fade[np.isfinite(fade)]
    if fade.size:
        print(
            "sanity (TUNE only, ratio=2.0 min_stack=3): "
            f"mean gross fade_ret_1h = {np.mean(fade):+.6f} "
            f"({np.mean(fade) * 1e4:+.2f} bps, n={fade.size})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
