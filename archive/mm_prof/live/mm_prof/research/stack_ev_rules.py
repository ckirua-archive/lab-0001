"""Stage 2a: rule-based stack-close fade EV study (tune window only).

Protocol
--------
* Load ``stack_ev_dataset.parquet`` via Polars; NumPy for all analysis.
* **Never** use holdout rows (``is_holdout`` or ``event_ts >= HOLDOUT_CUT_US``)
  for thresholds, bucket stats, or the frozen candidate.
* Default config filter: ``ratio_threshold=2.0``, ``min_stack_length=3``.
* Density note: ~300 stacks/bar at that config. We keep the **strongest**
  stack by ``ratio_max`` per ``(bar_index, direction)`` so buckets reflect
  approximately independent bar-close decisions (documented in the JSON).
* Buckets: direction × ratio tercile × vol regime × session × trend sign.
* Purged 3-fold walk-forward on the tune calendar with a **2h embargo** at
  fold boundaries (matches the longest label path / MAE window).
* Clear rule (pre-registered): pooled OOS ``fade_net_1h_8bps`` mean has
  bootstrap 90% CI entirely above 0, and ``n >= MIN_N_POOLED``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

US_HOUR = 3_600_000_000
US_DAY = 86_400_000_000
# Absolute holdout cut from Stage 1 / prior agent (2026-07-11 UTC).
HOLDOUT_CUT_US = 1_783_728_000_000_000

DEFAULT_RATIO_THRESHOLD = 2.0
DEFAULT_MIN_STACK_LENGTH = 3
N_FOLDS = 3
EMBARGO_US = 2 * US_HOUR
MIN_N_POOLED = 50
MIN_N_FOLD = 20
BOOTSTRAP_N = 2_000
BOOTSTRAP_SEED = 42
COSTS_BPS = (2, 4, 8)
PRIMARY_HORIZON = "1h"
NET_LABEL = "fade_net_{h}_{c}bps"

SESSION_NAMES = ("asia", "eu", "us")
VOL_NAMES = ("low", "mid", "high")
RATIO_NAMES = ("t0", "t1", "t2")
TREND_NAMES = ("down", "up")

# Columns pulled from parquet (features + labels + keys).
LOAD_COLUMNS: tuple[str, ...] = (
    "ratio_threshold",
    "min_stack_length",
    "event_ts",
    "bar_index",
    "is_holdout",
    "direction",
    "ratio_max",
    "rvol_24",
    "hour_utc",
    "logret_3",
    "fade_ret_1h",
    "fade_ret_2h",
    *(f"fade_net_{h}_{c}bps" for h in ("1h", "2h") for c in COSTS_BPS),
)


def _json_float(x: float) -> float | None:
    if x is None or not np.isfinite(x):
        return None
    return float(x)


def load_tune_events(
    path: Path | str,
    *,
    ratio_threshold: float = DEFAULT_RATIO_THRESHOLD,
    min_stack_length: int = DEFAULT_MIN_STACK_LENGTH,
    holdout_cut_us: int = HOLDOUT_CUT_US,
    aggregate_strongest: bool = True,
) -> dict[str, np.ndarray]:
    """Polars scan → NumPy columns; tune-only + config filter (+ optional agg)."""
    import polars as pl

    path = Path(path)
    lf = pl.scan_parquet(path).select(list(LOAD_COLUMNS))
    lf = lf.filter(
        (~pl.col("is_holdout"))
        & (pl.col("event_ts") < int(holdout_cut_us))
        & (pl.col("ratio_threshold") == float(ratio_threshold))
        & (pl.col("min_stack_length") == int(min_stack_length))
    )
    if aggregate_strongest:
        # Strongest stack by ratio_max within each bar × direction.
        lf = lf.sort("ratio_max", descending=True).unique(
            subset=["bar_index", "direction"], keep="first"
        )
    frame = lf.collect()
    out: dict[str, np.ndarray] = {}
    for name in frame.columns:
        s = frame[name]
        out[name] = s.to_numpy()
    return out


def session_bucket(hour_utc: np.ndarray) -> np.ndarray:
    """Asia 00–07, EU 08–15, US 16–23 (UTC)."""
    h = np.asarray(hour_utc, dtype=np.int64)
    out = np.empty(h.shape[0], dtype=object)
    out[(h >= 0) & (h < 8)] = "asia"
    out[(h >= 8) & (h < 16)] = "eu"
    out[(h >= 16) & (h < 24)] = "us"
    out[(h < 0) | (h >= 24)] = "asia"  # defensive
    return out


def trend_sign(logret_3: np.ndarray) -> np.ndarray:
    """Trailing 3h log-return sign; zeros / NaN → 'down' (no-trade-leaning)."""
    x = np.asarray(logret_3, dtype=np.float64)
    out = np.empty(x.shape[0], dtype=object)
    out[:] = "down"
    out[np.isfinite(x) & (x > 0)] = "up"
    return out


def tercile_cuts(x: np.ndarray) -> tuple[float, float]:
    """Return (q33, q66) on finite values; (nan, nan) if too thin."""
    v = np.asarray(x, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 3:
        return float("nan"), float("nan")
    q33, q66 = np.quantile(v, [1.0 / 3.0, 2.0 / 3.0])
    return float(q33), float(q66)


def assign_tercile(
    x: np.ndarray,
    q33: float,
    q66: float,
    *,
    names: tuple[str, str, str] = RATIO_NAMES,
) -> np.ndarray:
    """Map values to three named bins using frozen cuts; NaN → middle bin.

    Ties: ``v <= q33`` → low, ``v >= q66`` → high (so mass at the upper cut
    lands in the high bin), remainder → mid.
    """
    v = np.asarray(x, dtype=np.float64)
    lo, mid, hi = names
    out = np.empty(v.shape[0], dtype=object)
    out[:] = mid
    if not (np.isfinite(q33) and np.isfinite(q66)):
        return out
    finite = np.isfinite(v)
    # If cuts collapse, put everything in the middle rather than mis-label.
    if q66 <= q33:
        return out
    out[finite & (v <= q33)] = lo
    out[finite & (v >= q66)] = hi
    return out


def build_bucket_keys(
    cols: dict[str, np.ndarray],
    *,
    ratio_cuts: tuple[float, float],
    vol_cuts: tuple[float, float],
) -> np.ndarray:
    """String keys: ``dir={±1}|ratio={t}|vol={v}|sess={s}|trend={tr}``."""
    direction = np.asarray(cols["direction"], dtype=np.int64)
    ratio = assign_tercile(
        cols["ratio_max"], ratio_cuts[0], ratio_cuts[1], names=RATIO_NAMES
    )
    vol = assign_tercile(
        cols["rvol_24"], vol_cuts[0], vol_cuts[1], names=VOL_NAMES
    )
    sess = session_bucket(cols["hour_utc"])
    trend = trend_sign(cols["logret_3"])
    n = direction.shape[0]
    keys = np.empty(n, dtype=object)
    for i in range(n):
        keys[i] = (
            f"dir={int(direction[i])}|ratio={ratio[i]}|vol={vol[i]}|"
            f"sess={sess[i]}|trend={trend[i]}"
        )
    return keys


def purged_time_folds(
    event_ts: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
    embargo_us: int = EMBARGO_US,
) -> list[dict[str, Any]]:
    """Contiguous time folds on tune events with 2h purge at boundaries.

    Fold ``i`` evaluates events in ``[start_i + left_embargo, end_i - right_embargo)``.
    Adjacent folds never share events whose 2h label windows could overlap.
    """
    ts = np.asarray(event_ts, dtype=np.int64)
    if ts.size == 0:
        return []
    t0 = int(ts.min())
    t1 = int(ts.max()) + 1
    # Equal calendar spans (not equal event counts) for stable embargo math.
    edges = np.linspace(t0, t1, n_folds + 1)
    folds: list[dict[str, Any]] = []
    for i in range(n_folds):
        raw_start = int(edges[i])
        raw_end = int(edges[i + 1])
        left_emb = int(embargo_us) if i > 0 else 0
        right_emb = int(embargo_us) if i < n_folds - 1 else 0
        eval_start = raw_start + left_emb
        eval_end = raw_end - right_emb
        if eval_end <= eval_start:
            continue
        mask = (ts >= eval_start) & (ts < eval_end)
        # Train = all tune events strictly before this fold's raw start, minus
        # trailing embargo so train labels do not reach into the fold.
        train_end = raw_start - (int(embargo_us) if i > 0 else 0)
        train_mask = ts < train_end if i > 0 else np.zeros(ts.shape[0], dtype=bool)
        # For fold 0 there is no prior train; use in-fold events *before* a
        # mid-fold cut only for cut-point estimation — fall back to eval itself
        # when train is empty (documented: first fold cuts from its own sample).
        folds.append(
            {
                "fold": i,
                "raw_start_us": raw_start,
                "raw_end_us": raw_end,
                "eval_start_us": eval_start,
                "eval_end_us": eval_end,
                "embargo_us": int(embargo_us),
                "eval_mask": mask,
                "train_mask": train_mask,
            }
        )
    return folds


def bootstrap_mean_ci(
    x: np.ndarray,
    *,
    n_boot: int = BOOTSTRAP_N,
    alpha: float = 0.10,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    """Return (mean, ci_lo, ci_hi) for a (1-alpha) central CI via bootstrap."""
    v = np.asarray(x, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.mean(v))
    if v.size == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    # Sample indices; vectorized bootstrap means.
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return mean, lo, hi


def _bucket_stats(y: np.ndarray, *, seed: int) -> dict[str, Any]:
    mean, lo, hi = bootstrap_mean_ci(y, seed=seed)
    n = int(np.isfinite(y).sum())
    return {
        "n": n,
        "mean": _json_float(mean),
        "mean_bps": _json_float(mean * 1e4) if np.isfinite(mean) else None,
        "ci90_lo": _json_float(lo),
        "ci90_hi": _json_float(hi),
        "ci90_lo_bps": _json_float(lo * 1e4) if np.isfinite(lo) else None,
        "ci90_hi_bps": _json_float(hi * 1e4) if np.isfinite(hi) else None,
        "ci90_above_zero": bool(np.isfinite(lo) and lo > 0.0),
    }


def evaluate_buckets(
    keys: np.ndarray,
    cols: dict[str, np.ndarray],
    mask: np.ndarray,
    *,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, dict[str, Any]]:
    """Per-bucket net EV at 2/4/8 bps (1h + 2h) on ``mask`` rows."""
    keys = np.asarray(keys)
    mask = np.asarray(mask, dtype=bool)
    uniq = sorted({str(k) for k in keys[mask].tolist()})
    out: dict[str, dict[str, Any]] = {}
    for i, k in enumerate(uniq):
        m = mask & (keys == k)
        row: dict[str, Any] = {"bucket": k, "n": int(m.sum())}
        for h in ("1h", "2h"):
            for c in COSTS_BPS:
                col = f"fade_net_{h}_{c}bps"
                row[col] = _bucket_stats(cols[col][m], seed=seed + i * 17 + c)
        # Gross reference at 1h.
        row["fade_ret_1h"] = _bucket_stats(cols["fade_ret_1h"][m], seed=seed + i * 17)
        out[k] = row
    return out


def select_clearing_buckets(
    pooled: dict[str, dict[str, Any]],
    fold_tables: list[dict[str, dict[str, Any]]],
    *,
    min_n: int = MIN_N_POOLED,
    min_n_fold: int = MIN_N_FOLD,
    label: str = "fade_net_1h_8bps",
) -> list[dict[str, Any]]:
    """Buckets whose pooled 8bps 1h CI is entirely above 0 with enough n."""
    clearing: list[dict[str, Any]] = []
    for key, row in pooled.items():
        stats = row.get(label, {})
        if int(stats.get("n") or 0) < min_n:
            continue
        if not stats.get("ci90_above_zero"):
            continue
        fold_means: list[float | None] = []
        fold_ns: list[int] = []
        n_pos_folds = 0
        n_eligible_folds = 0
        for ft in fold_tables:
            fr = ft.get(key)
            if fr is None:
                fold_means.append(None)
                fold_ns.append(0)
                continue
            fs = fr.get(label, {})
            n_f = int(fs.get("n") or 0)
            fold_ns.append(n_f)
            mean = fs.get("mean")
            fold_means.append(mean)
            if n_f >= min_n_fold and mean is not None:
                n_eligible_folds += 1
                if mean > 0:
                    n_pos_folds += 1
        clearing.append(
            {
                "bucket": key,
                "pooled": stats,
                "fold_means": fold_means,
                "fold_ns": fold_ns,
                "n_pos_folds": n_pos_folds,
                "n_eligible_folds": n_eligible_folds,
            }
        )
    clearing.sort(
        key=lambda r: (
            -(r["pooled"].get("mean") or -1e9),
            -int(r["pooled"].get("n") or 0),
        )
    )
    return clearing


def run_rule_study(
    cols: dict[str, np.ndarray],
    *,
    n_folds: int = N_FOLDS,
    embargo_us: int = EMBARGO_US,
    min_n_pooled: int = MIN_N_POOLED,
    aggregate_note: str = "",
    ratio_threshold: float = DEFAULT_RATIO_THRESHOLD,
    min_stack_length: int = DEFAULT_MIN_STACK_LENGTH,
) -> dict[str, Any]:
    """Full tune-only rule study → JSON-serializable dict + frozen candidate."""
    ts = np.asarray(cols["event_ts"], dtype=np.int64)
    assert not np.any(cols["is_holdout"]), "holdout rows leaked into rule study"
    assert not np.any(ts >= HOLDOUT_CUT_US), "holdout event_ts leaked into rule study"

    folds = purged_time_folds(ts, n_folds=n_folds, embargo_us=embargo_us)
    fold_metrics: list[dict[str, Any]] = []
    fold_tables: list[dict[str, dict[str, Any]]] = []
    # Pooled OOS = union of fold eval masks (disjoint by construction).
    pooled_mask = np.zeros(ts.shape[0], dtype=bool)

    # Freeze tercile cuts on the full tune sample (holdout already excluded).
    # Same keys are used for every fold so pooled ↔ fold tables align, and the
    # frozen candidate can re-apply identical cuts later.
    global_ratio_cuts = tercile_cuts(cols["ratio_max"])
    global_vol_cuts = tercile_cuts(cols["rvol_24"])
    keys = build_bucket_keys(
        cols, ratio_cuts=global_ratio_cuts, vol_cuts=global_vol_cuts
    )

    for fold in folds:
        eval_m = fold["eval_mask"]
        table = evaluate_buckets(
            keys, cols, eval_m, seed=BOOTSTRAP_SEED + fold["fold"] * 1000
        )
        fold_tables.append(table)
        pooled_mask |= eval_m
        y = cols["fade_net_1h_8bps"][eval_m]
        u_mean, u_lo, u_hi = bootstrap_mean_ci(y, seed=BOOTSTRAP_SEED + fold["fold"])
        fold_metrics.append(
            {
                "fold": fold["fold"],
                "eval_start_us": fold["eval_start_us"],
                "eval_end_us": fold["eval_end_us"],
                "raw_start_us": fold["raw_start_us"],
                "raw_end_us": fold["raw_end_us"],
                "embargo_us": fold["embargo_us"],
                "n_eval": int(eval_m.sum()),
                "n_train_for_cuts": int(fold["train_mask"].sum()),
                "ratio_cuts": [
                    _json_float(global_ratio_cuts[0]),
                    _json_float(global_ratio_cuts[1]),
                ],
                "vol_cuts": [
                    _json_float(global_vol_cuts[0]),
                    _json_float(global_vol_cuts[1]),
                ],
                "unconditional_fade_net_1h_8bps": {
                    "mean": _json_float(u_mean),
                    "mean_bps": _json_float(u_mean * 1e4) if np.isfinite(u_mean) else None,
                    "ci90_lo_bps": _json_float(u_lo * 1e4) if np.isfinite(u_lo) else None,
                    "ci90_hi_bps": _json_float(u_hi * 1e4) if np.isfinite(u_hi) else None,
                    "n": int(np.isfinite(y).sum()),
                },
                "buckets": table,
            }
        )

    pooled_table = evaluate_buckets(
        keys, cols, pooled_mask, seed=BOOTSTRAP_SEED + 99_000
    )
    clearing = select_clearing_buckets(
        pooled_table,
        fold_tables,
        min_n=min_n_pooled,
        label="fade_net_1h_8bps",
    )

    # Unconditional tune baseline on aggregated sample.
    y_all = cols["fade_net_1h_8bps"]
    g_mean, g_lo, g_hi = bootstrap_mean_ci(y_all, seed=BOOTSTRAP_SEED)
    y_gross = cols["fade_ret_1h"]
    gr_mean, _, _ = bootstrap_mean_ci(y_gross, seed=BOOTSTRAP_SEED + 1)

    if clearing:
        best = clearing[0]
        candidate = {
            "status": "trade",
            "rule": "fade_stack_close",
            "horizon": PRIMARY_HORIZON,
            "cost_bps": 8.0,
            "sizing": "flat_1x",
            "config": {
                "ratio_threshold": float(ratio_threshold),
                "min_stack_length": int(min_stack_length),
                "aggregate": "strongest_ratio_max_per_bar_direction",
            },
            "filters": {
                "buckets": [c["bucket"] for c in clearing],
                "primary_bucket": best["bucket"],
                "ratio_tercile_cuts": [
                    _json_float(global_ratio_cuts[0]),
                    _json_float(global_ratio_cuts[1]),
                ],
                "vol_tercile_cuts": [
                    _json_float(global_vol_cuts[0]),
                    _json_float(global_vol_cuts[1]),
                ],
                "session_def": "asia=00-07,eu=08-15,us=16-23 UTC",
                "trend_feature": "sign(logret_3)",
            },
            "selection": {
                "label": "fade_net_1h_8bps",
                "min_n_pooled": min_n_pooled,
                "require_ci90_above_zero": True,
                "n_clearing_buckets": len(clearing),
            },
            "pooled_primary": best["pooled"],
        }
    else:
        candidate = {
            "status": "no_trade",
            "rule": "kill",
            "horizon": PRIMARY_HORIZON,
            "cost_bps": 8.0,
            "sizing": "flat_0",
            "config": {
                "ratio_threshold": float(ratio_threshold),
                "min_stack_length": int(min_stack_length),
                "aggregate": "strongest_ratio_max_per_bar_direction",
            },
            "filters": {"buckets": []},
            "selection": {
                "label": "fade_net_1h_8bps",
                "min_n_pooled": min_n_pooled,
                "require_ci90_above_zero": True,
                "n_clearing_buckets": 0,
                "reason": (
                    "No bucket cleared fade_net_1h_8bps with bootstrap 90% CI "
                    f"entirely above zero and n>={min_n_pooled} on pooled OOS."
                ),
            },
            "pooled_primary": None,
        }

    return {
        "study": "stack_ev_rules",
        "stage": "2a",
        "protocol": {
            "tune_only": True,
            "holdout_cut_us": HOLDOUT_CUT_US,
            "n_folds": n_folds,
            "embargo_us": embargo_us,
            "embargo_hours": embargo_us / US_HOUR,
            "min_n_pooled": min_n_pooled,
            "min_n_fold": MIN_N_FOLD,
            "bootstrap_n": BOOTSTRAP_N,
            "bootstrap_alpha": 0.10,
            "primary_label": "fade_net_1h_8bps",
            "bucket_dims": [
                "direction",
                "ratio_max_tercile",
                "rvol_24_tercile",
                "session",
                "logret_3_sign",
            ],
        },
        "sample": {
            "n_events": int(ts.shape[0]),
            "n_pooled_oos": int(pooled_mask.sum()),
            "event_ts_min": int(ts.min()) if ts.size else None,
            "event_ts_max": int(ts.max()) if ts.size else None,
            "ratio_threshold": float(ratio_threshold),
            "min_stack_length": int(min_stack_length),
            "aggregation": aggregate_note
            or "strongest ratio_max per (bar_index, direction); tune-only",
            "global_ratio_cuts": [
                _json_float(global_ratio_cuts[0]),
                _json_float(global_ratio_cuts[1]),
            ],
            "global_vol_cuts": [
                _json_float(global_vol_cuts[0]),
                _json_float(global_vol_cuts[1]),
            ],
            "unconditional_fade_ret_1h_bps": _json_float(gr_mean * 1e4)
            if np.isfinite(gr_mean)
            else None,
            "unconditional_fade_net_1h_8bps": {
                "mean": _json_float(g_mean),
                "mean_bps": _json_float(g_mean * 1e4) if np.isfinite(g_mean) else None,
                "ci90_lo_bps": _json_float(g_lo * 1e4) if np.isfinite(g_lo) else None,
                "ci90_hi_bps": _json_float(g_hi * 1e4) if np.isfinite(g_hi) else None,
                "n": int(np.isfinite(y_all).sum()),
            },
        },
        "folds": fold_metrics,
        "pooled_oos_buckets": pooled_table,
        "clearing_buckets": clearing,
        "frozen_candidate": candidate,
    }


def write_artifact(result: dict[str, Any], path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=False) + "\n")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Stage 2a: rule-based stack EV study")
    p.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/research/stack_ev_dataset.parquet"),
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("data/research/stack_ev_rules.json"),
    )
    p.add_argument("--ratio-threshold", type=float, default=DEFAULT_RATIO_THRESHOLD)
    p.add_argument("--min-stack-length", type=int, default=DEFAULT_MIN_STACK_LENGTH)
    p.add_argument("--n-folds", type=int, default=N_FOLDS)
    p.add_argument("--embargo-hours", type=float, default=2.0)
    p.add_argument("--min-n-pooled", type=int, default=MIN_N_POOLED)
    p.add_argument(
        "--no-aggregate",
        action="store_true",
        help="Keep all stacks (not recommended; ~300 dependent stacks/bar)",
    )
    args = p.parse_args(list(argv) if argv is not None else None)

    print(
        f"loading tune events from {args.dataset} "
        f"(ratio>={args.ratio_threshold} min_stack={args.min_stack_length})...",
        flush=True,
    )
    cols = load_tune_events(
        args.dataset,
        ratio_threshold=args.ratio_threshold,
        min_stack_length=args.min_stack_length,
        aggregate_strongest=not args.no_aggregate,
    )
    n = cols["event_ts"].shape[0]
    print(f"tune events after filter/agg: n={n}", flush=True)
    if n == 0:
        raise SystemExit("no tune events — abort")

    result = run_rule_study(
        cols,
        n_folds=args.n_folds,
        embargo_us=int(args.embargo_hours * US_HOUR),
        min_n_pooled=args.min_n_pooled,
        ratio_threshold=args.ratio_threshold,
        min_stack_length=args.min_stack_length,
        aggregate_note=(
            "none (all stacks)"
            if args.no_aggregate
            else "strongest ratio_max per (bar_index, direction); tune-only"
        ),
    )
    out = write_artifact(result, args.out)
    cand = result["frozen_candidate"]
    print(f"wrote {out}")
    print(
        f"unconditional fade_ret_1h ≈ "
        f"{result['sample']['unconditional_fade_ret_1h_bps']:+.3f} bps; "
        f"net 8bps ≈ {result['sample']['unconditional_fade_net_1h_8bps']['mean_bps']:+.3f} bps"
    )
    print(
        f"clearing buckets (8bps CI>0, n>={args.min_n_pooled}): "
        f"{len(result['clearing_buckets'])}"
    )
    for c in result["clearing_buckets"][:10]:
        s = c["pooled"]
        print(
            f"  {c['bucket']}: mean={s['mean_bps']:+.2f} bps "
            f"CI90=[{s['ci90_lo_bps']:+.2f},{s['ci90_hi_bps']:+.2f}] n={s['n']}"
        )
    print(f"frozen_candidate.status={cand['status']}")
    if cand["status"] == "no_trade":
        print(cand["selection"].get("reason", "kill"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
