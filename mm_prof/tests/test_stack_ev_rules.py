"""Stage 2a rule-based EV study: synthetic selection, embargo, holdout isolation."""

from __future__ import annotations

import numpy as np
import pytest

from mm_prof.research.stack_ev_rules import (
    EMBARGO_US,
    HOLDOUT_CUT_US,
    US_HOUR,
    assign_tercile,
    bootstrap_mean_ci,
    build_bucket_keys,
    purged_time_folds,
    run_rule_study,
    select_clearing_buckets,
    session_bucket,
    tercile_cuts,
    trend_sign,
)


def _base_cols(
    n: int,
    *,
    t0: int = 1_000_000_000_000_000,
    allow_holdout_ts: bool = False,
) -> dict[str, np.ndarray]:
    """Minimal column dict spanning ``n`` hourly events on the tune calendar."""
    ts = t0 + np.arange(n, dtype=np.int64) * US_HOUR
    if not allow_holdout_ts:
        assert ts.max() < HOLDOUT_CUT_US
    direction = np.where(np.arange(n) % 2 == 0, 1, -1).astype(np.int64)
    # Spread ratio_max / rvol so terciles are non-degenerate.
    ratio_max = 2.0 + (np.arange(n) % 9) * 0.5
    rvol_24 = 0.001 + (np.arange(n) % 7) * 0.0005
    hour_utc = (np.arange(n) % 24).astype(np.int64)
    logret_3 = np.where(np.arange(n) % 3 == 0, 0.01, -0.01)
    zero = np.zeros(n, dtype=np.float64)
    cols: dict[str, np.ndarray] = {
        "event_ts": ts,
        "bar_index": np.arange(n, dtype=np.int64),
        "is_holdout": np.zeros(n, dtype=bool),
        "direction": direction,
        "ratio_max": ratio_max.astype(np.float64),
        "rvol_24": rvol_24.astype(np.float64),
        "hour_utc": hour_utc,
        "logret_3": logret_3.astype(np.float64),
        "fade_ret_1h": zero.copy(),
        "fade_ret_2h": zero.copy(),
    }
    for h in ("1h", "2h"):
        for c in (2, 4, 8):
            cols[f"fade_net_{h}_{c}bps"] = zero.copy()
    return cols


def test_session_and_trend_helpers() -> None:
    hours = np.array([0, 7, 8, 15, 16, 23], dtype=np.int64)
    assert session_bucket(hours).tolist() == ["asia", "asia", "eu", "eu", "us", "us"]
    lr = np.array([-0.1, 0.0, 0.2, np.nan])
    assert trend_sign(lr).tolist() == ["down", "down", "up", "down"]


def test_tercile_assignment() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    q33, q66 = tercile_cuts(x)
    labels = assign_tercile(x, q33, q66)
    assert set(labels.tolist()) == {"t0", "t1", "t2"}
    assert labels[0] == "t0"
    assert labels[-1] == "t2"
    vol = assign_tercile(x, q33, q66, names=("low", "mid", "high"))
    assert vol[0] == "low"
    assert vol[-1] == "high"


def test_embargo_drops_boundary_events() -> None:
    n = 90  # 90 hours ≈ 3.75 days → 3 folds with room for 2h embargo
    cols = _base_cols(n)
    folds = purged_time_folds(cols["event_ts"], n_folds=3, embargo_us=EMBARGO_US)
    assert len(folds) == 3
    # Eval masks are pairwise disjoint.
    for i in range(3):
        for j in range(i + 1, 3):
            assert not np.any(folds[i]["eval_mask"] & folds[j]["eval_mask"])
    # Events within embargo of an interior boundary must not appear in either
    # adjacent fold's eval set.
    for i in range(2):
        boundary = folds[i]["raw_end_us"]
        assert boundary == folds[i + 1]["raw_start_us"]
        near = np.abs(cols["event_ts"].astype(np.int64) - boundary) < EMBARGO_US
        # Strict: nothing within embargo of the shared raw boundary is evaluated
        # in fold i (right edge) or fold i+1 (left edge).
        assert not np.any(folds[i]["eval_mask"] & near)
        assert not np.any(folds[i + 1]["eval_mask"] & near)
    # At least some events are dropped relative to raw fold spans.
    raw_n = 0
    eval_n = 0
    for f in folds:
        raw_n += int(
            ((cols["event_ts"] >= f["raw_start_us"]) & (cols["event_ts"] < f["raw_end_us"])).sum()
        )
        eval_n += int(f["eval_mask"].sum())
    assert eval_n < raw_n


def test_holdout_rows_never_enter_fold_metrics() -> None:
    n = 120
    cols = _base_cols(n)
    # Inject holdout-stamped rows that must be stripped before the study.
    hold_n = 10
    hold_ts = HOLDOUT_CUT_US + np.arange(hold_n, dtype=np.int64) * US_HOUR
    hold = _base_cols(hold_n, t0=int(hold_ts[0]), allow_holdout_ts=True)
    hold["event_ts"] = hold_ts
    hold["is_holdout"] = np.ones(hold_n, dtype=bool)
    # Positive edge so a buggy study that includes holdout would inflate means.
    for h in ("1h", "2h"):
        for c in (2, 4, 8):
            hold[f"fade_net_{h}_{c}bps"][:] = 50e-4

    mixed = {k: np.concatenate([cols[k], hold[k]]) for k in cols}

    # Caller contract: filter holdout before run_rule_study (load_tune_events does).
    tune = {k: v[~mixed["is_holdout"] & (mixed["event_ts"] < HOLDOUT_CUT_US)] for k, v in mixed.items()}
    result = run_rule_study(tune, n_folds=3, embargo_us=EMBARGO_US, min_n_pooled=20)

    for fold in result["folds"]:
        assert fold["eval_end_us"] <= HOLDOUT_CUT_US
        assert fold["n_eval"] >= 0
    # No evaluated event_ts reaches holdout.
    assert result["sample"]["event_ts_max"] < HOLDOUT_CUT_US
    # Direct assertion path inside run_rule_study: mixing holdout must raise.
    with pytest.raises(AssertionError, match="holdout"):
        run_rule_study(mixed, n_folds=3, embargo_us=EMBARGO_US)


def test_known_bucket_selected_when_positive_ev() -> None:
    """Plant a strong positive-EV cell and require it to clear + freeze as trade."""
    n = 360  # 15 days of hourly bars → enough for terciles + n>=50
    cols = _base_cols(n)

    # Keep feature diversity for stable tercile cuts, but force a large subset
    # into the target cell: buy / high-ratio / low-vol / Asia / up-trend.
    target = "dir=1|ratio=t2|vol=low|sess=asia|trend=up"
    idx = np.arange(n)
    plant = idx < 200
    noise = ~plant

    cols["direction"][plant] = 1
    cols["ratio_max"][plant] = cols["ratio_max"].max() + 1.0  # high tercile
    cols["rvol_24"][plant] = cols["rvol_24"].min() * 0.5  # low tercile
    cols["hour_utc"][plant] = 3  # asia
    cols["logret_3"][plant] = 0.05  # up

    # Noise: sell / mid features / US / down — negative EV.
    cols["direction"][noise] = -1
    cols["hour_utc"][noise] = 18
    cols["logret_3"][noise] = -0.05

    keys = build_bucket_keys(
        cols,
        ratio_cuts=tercile_cuts(cols["ratio_max"]),
        vol_cuts=tercile_cuts(cols["rvol_24"]),
    )
    target_mask = keys == target
    other_mask = ~target_mask
    assert int(target_mask.sum()) >= 50, int(target_mask.sum())
    assert int(other_mask.sum()) >= 50

    for h in ("1h", "2h"):
        for c in (2, 4, 8):
            cols[f"fade_net_{h}_{c}bps"][target_mask] = 20e-4
            cols[f"fade_net_{h}_{c}bps"][other_mask] = -20e-4
    cols["fade_ret_1h"][target_mask] = 28e-4
    cols["fade_ret_1h"][other_mask] = -12e-4

    result = run_rule_study(cols, n_folds=3, embargo_us=EMBARGO_US, min_n_pooled=50)
    clearing = result["clearing_buckets"]
    assert any(c["bucket"] == target for c in clearing), clearing
    assert result["frozen_candidate"]["status"] == "trade"
    assert target in result["frozen_candidate"]["filters"]["buckets"]
    assert result["frozen_candidate"]["filters"]["primary_bucket"] == target
    assert result["frozen_candidate"]["pooled_primary"]["ci90_above_zero"] is True


def test_no_trade_when_all_negative() -> None:
    n = 180
    cols = _base_cols(n)
    for h in ("1h", "2h"):
        for c in (2, 4, 8):
            cols[f"fade_net_{h}_{c}bps"][:] = -10e-4
    result = run_rule_study(cols, n_folds=3, embargo_us=EMBARGO_US, min_n_pooled=30)
    assert result["clearing_buckets"] == []
    assert result["frozen_candidate"]["status"] == "no_trade"
    assert result["frozen_candidate"]["filters"]["buckets"] == []


def test_bootstrap_ci_basic() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(loc=0.002, scale=0.0001, size=200)
    mean, lo, hi = bootstrap_mean_ci(x, n_boot=500, seed=1)
    assert lo > 0
    assert lo < mean < hi


def test_select_clearing_respects_min_n() -> None:
    pooled = {
        "a": {
            "fade_net_1h_8bps": {
                "n": 10,
                "mean": 0.001,
                "ci90_above_zero": True,
            }
        },
        "b": {
            "fade_net_1h_8bps": {
                "n": 80,
                "mean": 0.001,
                "ci90_above_zero": True,
            }
        },
        "c": {
            "fade_net_1h_8bps": {
                "n": 80,
                "mean": 0.001,
                "ci90_above_zero": False,
            }
        },
    }
    out = select_clearing_buckets(pooled, fold_tables=[{}, {}, {}], min_n=50)
    assert [r["bucket"] for r in out] == ["b"]
