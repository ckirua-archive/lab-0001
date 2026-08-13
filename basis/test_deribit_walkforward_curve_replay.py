from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pandas as pd

SPEC = importlib.util.spec_from_file_location(
    "walkforward_curve", Path(__file__).with_name("deribit_walkforward_curve_replay.py")
)
assert SPEC and SPEC.loader
study = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = study
SPEC.loader.exec_module(study)


def bucket(decision: int, carries: list[float]) -> list[dict[str, object]]:
    spot_mid = 100_000.0
    rows: list[dict[str, object]] = [{
        "decision_ms": decision,
        "instrument_key": study.curve.SPOT_KEY,
        "received_at_ms": decision - 100,
        "bid": spot_mid - 1.0,
        "ask": spot_mid + 1.0,
        "bid_size": 2.0,
        "ask_size": 2.0,
        "lifecycle_state": "",
    }]
    for index, carry in enumerate(carries, 1):
        expiry = decision + int(study.curve.YEAR_MS * (0.1 * index + 0.5))
        tau = (expiry - decision) / study.curve.YEAR_MS
        mid = spot_mid * math.exp(carry * tau)
        rows.append({
            "decision_ms": decision,
            "instrument_key": f"future:BTC_USDC-{index}JAN30",
            "received_at_ms": decision - 100 - index,
            "bid": mid - 1.0,
            "ask": mid + 1.0,
            "bid_size": 1.0,
            "ask_size": 1.0,
            "expiry_ms": expiry,
            "lifecycle_state": "open",
        })
    return rows


def test_frozen_threshold_uses_training_only_and_oos_selection_does_not_refit() -> None:
    train = pd.DataFrame({"decision_ms": [1, 2], "z_spread": [2.0, 4.0]})
    oos = pd.DataFrame({"decision_ms": [3, 4], "z_spread": [3.0, 10_000.0]})

    frozen = study.fit_entry_threshold(train, quantile=0.5, minimum_z_spread=0.0)
    assert frozen == 3.0
    selected = study.select_oos_pairs(pd.concat([train, oos]), [3, 4], frozen)

    assert selected.decision_ms.tolist() == [3, 4]
    assert study.fit_entry_threshold(train, quantile=0.5, minimum_z_spread=0.0) == frozen


def test_purge_and_embargo_exclude_at_least_holding_horizon_plus_latency() -> None:
    folds = study.build_purged_folds(
        range(0, 10_000, 1_000), train_buckets=2, oos_buckets=1,
        max_holding_ms=2_500, latency_ms=500,
    )

    first = folds[0]
    assert first["train_decisions"] == [0, 1_000]
    assert first["purged_decisions"] == [2_000, 3_000]
    assert first["oos_decisions"] == [4_000]
    assert first["oos_decisions"][0] - first["train_decisions"][-1] >= 3_000


def test_missing_exact_endpoint_is_not_replaced_by_a_later_bucket() -> None:
    entry = 1_000_000
    target = entry + 1_000
    entry_quotes = pd.DataFrame(bucket(entry, [0.02, 0.08, 0.14, 0.45]))
    signals = study.curve.construct_curve_signals(entry_quotes)
    pair = study.curve.candidate_pairs(signals, z_threshold=-math.inf)
    assert len(pair) == 1

    later_only = pd.DataFrame(bucket(target + 1, [0.03, 0.09, 0.15, 0.44]))
    assert study.exact_markouts(signals, pair, pd.concat([entry_quotes, later_only]), {"strict": 1_000}).empty


def test_missing_point_in_time_specs_and_fees_block_net_pnl(tmp_path: Path) -> None:
    quotes = pd.DataFrame(sum((bucket(t, [0.02, 0.08, 0.14, 0.45]) for t in range(0, 6_000, 1_000)), []))
    specs_path = tmp_path / "specs.json"
    specs_path.write_text('{"normalized_instruments": []}')

    report = study.build_report(
        quotes, completed_through=6_000, specs_path=specs_path,
        train_buckets=2, oos_buckets=1, latency_ms=0,
        threshold_quantile=0.5, minimum_z_spread=0.0, horizons_ms={"1s": 1_000},
    )

    assert report["summary"]["trade_pnl_status"] == "unavailable"
    assert report["summary"]["net_pnl_bps"] is None
    assert any("missing instrument specification" in reason for reason in report["summary"]["pnl_blockers"])


def test_adverse_legging_latency_stress_is_diagnostic_not_pnl() -> None:
    markouts = pd.DataFrame([{
        "entry_ms": 1_000,
        "target_ms": 2_000,
        "horizon": "1s",
        "gross_executable_markout_bps": -2.5,
        "entry_crossing_cost_bps": 1.0,
        "exit_crossing_cost_bps": 1.5,
        "exit_receive_skew_ms": 900,
    }])
    pairs = pd.DataFrame([{"receive_skew_ms": 800}])

    stress = study.worst_credible_stress(markouts, pairs)

    assert stress["status"] == "adverse"
    assert stress["diagnostic_only"] is True
    assert stress["scenarios"][0]["gross_executable_markout_bps"] == -2.5
    assert "net_pnl_bps" not in stress["scenarios"][0]
