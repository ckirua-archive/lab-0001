from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd


SPEC = importlib.util.spec_from_file_location(
    "profile_mm_calibration", Path(__file__).with_name("deribit_profile_mm_calibration.py")
)
assert SPEC and SPEC.loader
study = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = study
SPEC.loader.exec_module(study)


def rows(*ts_ms: int, price: float = 100.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts_ms": ts_ms,
            "price": [price] * len(ts_ms),
            "size": [0.001] * len(ts_ms),
            "side": ["sell"] * len(ts_ms),
            "bid": [price - 0.5] * len(ts_ms),
            "bid_size": [1.0] * len(ts_ms),
            "ask": [price + 0.5] * len(ts_ms),
            "ask_size": [1.0] * len(ts_ms),
        }
    )


def test_chronological_split_has_strict_train_oos_boundary() -> None:
    frame = rows(40, 10, 20, 30, 50, 60)

    split = study.chronological_split(frame, train_fraction=0.5)

    train, oos = split["train"], split["oos"]
    assert train.ts_ms.tolist() == [10, 20, 30]
    assert oos.ts_ms.tolist() == [40, 50, 60]
    assert set(train.ts_ms).isdisjoint(oos.ts_ms)
    assert train.ts_ms.max() < oos.ts_ms.min()


def test_frozen_train_selection_is_unchanged_by_oos_rows() -> None:
    train = rows(10, 20, 30, 40, price=100.0)
    candidates = (
        {
            "queue_ahead_fraction": 0.0,
            "quote_latency_ms": 0,
            "cancel_latency_ms": 2_000,
            "train_directional_markouts_bps": [1.0],
        },
        {
            "queue_ahead_fraction": 0.5,
            "quote_latency_ms": 50,
            "cancel_latency_ms": 2_000,
            "train_directional_markouts_bps": [-1.0],
        },
    )
    fitted = study.fit_frozen_parameters(train, candidates, horizon_ms=1_000)
    frozen = fitted["frozen"]
    first_oos = {"history_prints": train, "oos_snapshots": rows(50, 60, price=101.0),
                 "oos_prints": rows(50, 60, price=101.0)}
    changed_oos = {"history_prints": train, "oos_snapshots": rows(50, 60, price=10_000.0),
                   "oos_prints": rows(50, 60, price=10_000.0)}
    first = study.evaluate_oos(first_oos, frozen, horizon_ms=1_000)
    changed = study.evaluate_oos(changed_oos, frozen, horizon_ms=1_000)

    assert fitted["status"] == "fitted"
    assert frozen == study.fit_frozen_parameters(train, candidates, horizon_ms=1_000)["frozen"]
    assert first["frozen"] == changed["frozen"]


def test_oos_evaluation_does_not_substitute_a_later_markout_endpoint() -> None:

    history_prints = rows(*range(0, 300_000, 1_000), price=100.0)
    oos = {
        "history_prints": history_prints,
        "oos_snapshots": pd.concat(
            [
                rows(300_000, price=99.25),
                rows(301_000, price=99.25),
                # This book arrives after, not at, the 5-second markout endpoint.
                rows(306_001, price=10_000.0),
            ],
            ignore_index=True,
        ),
        "oos_prints": rows(301_000, price=98.75),
    }
    frozen = {"queue_ahead_fraction": 0.0, "quote_latency_ms": 0, "cancel_latency_ms": 2_000}

    evaluation = study.evaluate_oos(oos, frozen, horizon_ms=5_000)

    fills = evaluation["evaluated"][0]["modeled_fills_sensitivity"]
    assert evaluation["diagnostics"]["no_lookahead"] is True
    assert evaluation["diagnostics"]["unavailable_markout_endpoints"] == 1
    assert fills[0]["markout_endpoint_status"] == "unavailable"
    assert fills[0]["directional_later_executable_markout_bps_sensitivity"] is None


def test_insufficient_input_fails_closed_with_unavailable_pnl() -> None:

    report = study.build_report(pd.DataFrame(), pd.DataFrame())

    assert report["method"]["actual_fill_pnl_status"] == "unavailable"
    assert report["promotion_gate"]["promotion_status"] == "no_promotion"
    assert report["promotion_gate"]["promotion_eligible"] is False


def test_full_engine_calibration_keeps_profile_causality_across_two_blocks() -> None:
    timestamps = list(range(0, 900_000, 1_000))
    prices = [100.0] * 300 + [98.5] * 300 + [97.0] * 300
    # This is the first print strictly after the first profile completes: it
    # retires the first POC, while the second completed profile remains available.
    prices[540] = 100.0
    prints = pd.DataFrame(
        {
            "ts_ms": timestamps,
            "price": prices,
            "size": [0.001] * len(timestamps),
            "side": ["sell"] * len(timestamps),
        }
    )
    snapshots = pd.DataFrame(
        {
            "ts_ms": [300_000, 301_000, 306_000, 600_000, 601_000, 606_000],
            "bid": [98.5, 98.5, 98.5, 97.0, 97.0, 97.0],
            "bid_size": [1.0] * 6,
            "ask": [99.0, 99.0, 99.0, 97.5, 97.5, 97.5],
            "ask_size": [1.0] * 6,
        }
    )
    profile = study._modules()[1]

    unavailable_at_completion = profile.active_profile_state(prints.iloc[:300], 299_000)
    available_before_retouch = profile.active_profile_state(prints.iloc[:300], 300_000)
    retired_after_strictly_later_retouch = profile.active_profile_state(prints.iloc[:541], 540_000)
    scenario = study._evaluate_scenario(
        snapshots.iloc[:3],
        prints.iloc[300:307],
        prints,
        study.FrozenConfiguration(
            queue_ahead_fraction=0.0,
            quote_latency_ms=0,
            cancel_latency_ms=2_000,
            selection_horizon_seconds=5,
        ),
        study.CalibrationConfig(),
    )
    report = study.calibrate_profile_policy(snapshots, prints)

    assert unavailable_at_completion["naked_pocs"] == ()
    assert available_before_retouch["naked_pocs"] == (100.0,)
    assert 100.0 not in retired_after_strictly_later_retouch["naked_pocs"]
    assert report["scenario_counts"]["chronological_splits"] == 1
    assert scenario["diagnostics"]["decisions_with_profile"] >= 1
    assert scenario["status"] == "evaluated"
    assert scenario["summary"]["mean_directional_later_executable_markout_bps_sensitivity"] is None
    assert report["method"]["actual_fill_pnl_status"] == "unavailable"
    assert report["promotion_gate"]["promotion_status"] == "no_promotion"
    assert report["promotion_gate"]["promotion_eligible"] is False
