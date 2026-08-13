"""Distribution summaries, baselines, walk-forward splits (NumPy only)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mm_prof.research.forward import cost_haircut_return


QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)


@dataclass
class DistSummary:
    n: int
    mean: float
    std: float
    quantiles: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "mean": self.mean,
            "std": self.std,
            **{f"q{k}": v for k, v in self.quantiles.items()},
        }


def summarize(x: np.ndarray) -> DistSummary:
    v = np.asarray(x, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        qs = {str(int(q * 100)): float("nan") for q in QUANTILES}
        return DistSummary(0, float("nan"), float("nan"), qs)
    qs = {str(int(q * 100)): float(np.quantile(v, q)) for q in QUANTILES}
    return DistSummary(int(v.size), float(np.mean(v)), float(np.std(v)), qs)


def information_coefficient(signal: np.ndarray, target: np.ndarray) -> float:
    s = np.asarray(signal, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    m = np.isfinite(s) & np.isfinite(t)
    if m.sum() < 5:
        return float("nan")
    s = s[m]
    t = t[m]
    if np.std(s) < 1e-15 or np.std(t) < 1e-15:
        return float("nan")
    return float(np.corrcoef(s, t)[0, 1])


def bucket_conditional(
    labels: np.ndarray,
    target: np.ndarray,
    order: list[str] | None = None,
) -> dict[str, DistSummary]:
    labels = np.asarray(labels)
    target = np.asarray(target, dtype=np.float64)
    keys = order if order is not None else sorted({str(x) for x in labels.tolist()})
    out: dict[str, DistSummary] = {}
    for k in keys:
        mask = labels.astype(str) == str(k)
        out[str(k)] = summarize(target[mask])
    return out


def quantile_buckets(signal: np.ndarray, n: int = 5) -> np.ndarray:
    s = np.asarray(signal, dtype=np.float64)
    out = np.full(s.shape, -1, dtype=np.int8)
    m = np.isfinite(s)
    if m.sum() < n:
        return out
    ranks = np.empty(s.shape, dtype=np.float64)
    ranks[:] = np.nan
    order = np.argsort(s[m], kind="mergesort")
    ranks_m = np.empty(m.sum(), dtype=np.float64)
    ranks_m[order] = np.linspace(0.0, 1.0, m.sum(), endpoint=False)
    ranks[m] = ranks_m
    out[m] = np.clip((ranks[m] * n).astype(np.int8), 0, n - 1)
    return out


@dataclass
class EvalResult:
    hypothesis: str
    status: str  # survive | kill | near_miss | insufficient_data
    rationale: str
    effect_size: float
    decay_horizon: str
    compute_cost: str
    metrics: dict[str, Any] = field(default_factory=dict)
    oos_ok: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis": self.hypothesis,
            "status": self.status,
            "rationale": self.rationale,
            "effect_size": self.effect_size,
            "decay_horizon": self.decay_horizon,
            "compute_cost": self.compute_cost,
            "oos_ok": self.oos_ok,
            "metrics": self.metrics,
        }


# Protocol (RESULTS v2 / Data harden): tune only on [T0, T_hold);
# last HOLDOUT_CALENDAR_DAYS UTC calendar days are held-out and must not
# inform param-grid selection.
HOLDOUT_CALENDAR_DAYS = 30
MIN_TUNE_CALENDAR_DAYS = 20


def day_splits_us(ts: np.ndarray) -> list[tuple[int, int]]:
    """Return [(day_start_us, day_end_us), ...] covering unique UTC days in ts."""
    if ts.size == 0:
        return []
    day = ts // 86_400_000_000
    uniq = np.unique(day)
    out = []
    for d in uniq:
        out.append((int(d * 86_400_000_000), int((d + 1) * 86_400_000_000)))
    return out


def compute_holdout_cut(
    trade_ts: np.ndarray,
    *,
    holdout_calendar_days: int = HOLDOUT_CALENDAR_DAYS,
    min_tune_days: int = MIN_TUNE_CALENDAR_DAYS,
) -> tuple[int | None, dict[str, Any]]:
    """Absolute ``T_hold`` (us) from the trade calendar.

    Train / tune window = ``[T0, T_hold)``; held-out = last
    ``holdout_calendar_days`` UTC days present in ``trade_ts``.
    Returns ``(None, meta)`` when the window is too short for a clean split.
    """
    days = day_splits_us(np.asarray(trade_ts, dtype=np.int64))
    n_days = len(days)
    meta: dict[str, Any] = {
        "n_calendar_days": n_days,
        "holdout_calendar_days": int(holdout_calendar_days),
        "min_tune_days": int(min_tune_days),
        "protocol": "last_N_calendar_days_held_out",
    }
    if n_days == 0:
        meta["note"] = "empty trade_ts"
        return None, meta
    meta["t0_us"] = days[0][0]
    meta["t1_us"] = days[-1][1]
    if n_days < holdout_calendar_days + min_tune_days:
        # Fall back: keep at least min_tune_days for tune when possible.
        n_hold = max(1, n_days - min_tune_days) if n_days > min_tune_days else max(1, n_days // 3)
        meta["fallback"] = "short_window"
        meta["holdout_calendar_days_effective"] = int(n_hold)
    else:
        n_hold = int(holdout_calendar_days)
        meta["holdout_calendar_days_effective"] = n_hold
    cut = days[-n_hold][0]
    meta["holdout_cut_us"] = int(cut)
    meta["n_tune_days"] = int(n_days - n_hold)
    meta["n_holdout_days"] = int(n_hold)
    meta["tune_start_day"] = int(days[0][0] // 86_400_000_000)
    meta["holdout_start_day"] = int(cut // 86_400_000_000)
    meta["end_day"] = int(days[-1][0] // 86_400_000_000)
    meta["note"] = (
        f"Tune on [{meta['n_tune_days']}d, T_hold); "
        f"held-out last {n_hold} UTC calendar days untouched for param grids."
    )
    return int(cut), meta


def walk_forward_mask(
    event_ts: np.ndarray,
    n_train_days: int | None = None,
    *,
    holdout_cut_us: int | None = None,
    holdout_calendar_days: int = HOLDOUT_CALENDAR_DAYS,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Train / held-out split by UTC day for OOS checks.

    Preferred protocol (RESULTS v2): when ``holdout_cut_us`` is set (from the
    full trade calendar), train = ``event_ts < T_hold``, test = remainder.
    Param grids must select cells using **train only**.

    Without an absolute cut, defaults to last ``holdout_calendar_days`` unique
    UTC days in ``event_ts`` as held-out (when the series is long enough).
    Legacy ``n_train_days`` still overrides when explicitly provided.
    """
    event_ts = np.asarray(event_ts, dtype=np.int64)
    days = day_splits_us(event_ts)
    n_days = len(days)
    train = np.zeros(event_ts.shape[0], dtype=bool)
    test = np.zeros(event_ts.shape[0], dtype=bool)

    if holdout_cut_us is not None:
        cut = int(holdout_cut_us)
        train = event_ts < cut
        test = event_ts >= cut
        n_train = int(np.unique(event_ts[train] // 86_400_000_000).size) if train.any() else 0
        n_test = int(np.unique(event_ts[test] // 86_400_000_000).size) if test.any() else 0
        meta: dict[str, Any] = {
            "n_days": n_days,
            "n_train_days": n_train,
            "n_holdout_days": n_test,
            "holdout_cut_us": cut,
            "full_oos_feasible": bool(train.any() and test.any()),
            "protocol": "absolute_T_hold",
            "note": (
                f"Absolute T_hold split: train={n_train}d / held-out={n_test}d "
                f"over {n_days} event calendar days."
            ),
        }
        return train, test, meta

    # Relative last-N held-out on event calendar (default RESULTS v2 protocol).
    if n_train_days is None:
        if n_days >= holdout_calendar_days + MIN_TUNE_CALENDAR_DAYS:
            n_train_days = n_days - holdout_calendar_days
        elif n_days >= 30:
            n_train_days = max(MIN_TUNE_CALENDAR_DAYS, n_days - min(10, holdout_calendar_days))
        elif n_days >= 10:
            n_train_days = max(5, int(0.7 * n_days))
        else:
            n_train_days = max(3, n_days // 2)

    meta = {
        "n_days": n_days,
        "n_train_days": n_train_days,
        "n_holdout_days": max(0, n_days - n_train_days),
        "full_oos_feasible": n_days >= n_train_days + 2,
        "protocol": "last_N_relative",
        "holdout_calendar_days": int(holdout_calendar_days),
        "note": (
            f"Train≈{n_train_days}d / held-out≈{max(0, n_days - n_train_days)}d "
            f"(last-N protocol) over {n_days} calendar days in event_ts."
        ),
    }
    if n_days < n_train_days + 1:
        meta["full_oos_feasible"] = False
        if event_ts.size == 0:
            return train, test, meta
        cut = int(event_ts.min() + int(0.6 * (event_ts.max() - event_ts.min())))
        train = event_ts < cut
        test = event_ts >= cut
        meta["fallback"] = "time_60_40"
        meta["holdout_cut_us"] = cut
        return train, test, meta

    train_end = days[n_train_days - 1][1]
    train = event_ts < train_end
    test = event_ts >= train_end
    meta["train_end_us"] = train_end
    meta["holdout_cut_us"] = int(train_end)
    return train, test, meta


def multi_fold_oos_ok(
    event_ts: np.ndarray,
    edge: np.ndarray,
    *,
    train_days: int = 10,
    test_days: int = 5,
    min_folds: int = 2,
) -> tuple[bool | None, dict[str, Any]]:
    """Expanding/rolling day folds: require positive mean edge on ≥min_folds test windows."""
    days = day_splits_us(event_ts)
    meta: dict[str, Any] = {"folds": [], "n_days": len(days)}
    if len(days) < train_days + test_days:
        return None, {**meta, "note": "insufficient days for multi-fold"}
    fold_ok = 0
    fold_n = 0
    start = 0
    while start + train_days + test_days <= len(days):
        train_end = days[start + train_days - 1][1]
        test_end = days[start + train_days + test_days - 1][1]
        test_start = days[start + train_days][0]
        m = (event_ts >= test_start) & (event_ts < test_end)
        vals = edge[m]
        vals = vals[np.isfinite(vals)]
        mean = float(np.mean(vals)) if vals.size else float("nan")
        ok = bool(np.isfinite(mean) and mean > 0 and vals.size >= 10)
        meta["folds"].append(
            {
                "train_end_us": int(train_end),
                "test_start_us": int(test_start),
                "test_end_us": int(test_end),
                "n": int(vals.size),
                "mean": mean,
                "ok": ok,
            }
        )
        fold_n += 1
        fold_ok += int(ok)
        start += test_days
    meta["folds_ok"] = fold_ok
    meta["folds_n"] = fold_n
    if fold_n < min_folds:
        return None, meta
    return fold_ok >= min_folds, meta


def mean_edge_vs_baseline(
    edge: np.ndarray,
    baseline: np.ndarray,
    roundtrip_bps: float = 2.0,
) -> dict[str, float]:
    e = cost_haircut_return(edge, roundtrip_bps)
    b = cost_haircut_return(baseline, roundtrip_bps)
    se = summarize(e)
    sb = summarize(b)
    return {
        "edge_net_mean": se.mean,
        "baseline_net_mean": sb.mean,
        "lift_net_mean": se.mean - sb.mean if np.isfinite(se.mean) and np.isfinite(sb.mean) else float("nan"),
        "edge_n": float(se.n),
        "baseline_n": float(sb.n),
    }


def decide_status(
    *,
    in_sample_ok: bool,
    oos_ok: bool | None,
    effect: float,
    min_effect: float,
    n: int,
    min_n: int = 30,
    n_days: int | None = None,
    min_days_to_survive: int = 20,
    multi_fold_ok: bool | None = None,
) -> tuple[str, str]:
    """Honest graduation: ``survive`` only when IS+OOS clear on a long enough window."""
    if n < min_n:
        return "insufficient_data", f"n={n} < min_n={min_n}"
    if not in_sample_ok or not np.isfinite(effect) or abs(effect) < min_effect:
        return "kill", "failed in-sample edge vs cost/baseline"
    if oos_ok is False:
        return "kill", "in-sample edge did not hold on held-out days"
    if oos_ok is None:
        return "near_miss", "edge present but OOS fold too thin to promote"
    # oos_ok is True — graduate when the calendar window is long enough.
    if n_days is not None and n_days < min_days_to_survive:
        return (
            "near_miss",
            f"held-out fold agrees but window has only {n_days} days "
            f"(need ≥{min_days_to_survive} to graduate)",
        )
    if multi_fold_ok is False:
        return "near_miss", "single-fold OOS ok but multi-fold stability failed"
    if multi_fold_ok is True:
        return "survive", "in-sample + multi-fold OOS clear"
    return "survive", "in-sample + held-out fold clear"
