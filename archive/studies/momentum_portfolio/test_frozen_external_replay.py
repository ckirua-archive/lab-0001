import hashlib
import json
import threading
from contextlib import contextmanager
from datetime import datetime, timezone

import numpy as np
import pytest

import buffered_defensive_replay as buffered
import frozen_external_replay as replay
from binance_frozen_data import ASSETS, FrozenMarketData


def _unix(iso_date):
    return int(datetime.fromisoformat(iso_date).replace(tzinfo=timezone.utc).timestamp())


def _sealed_manifest(tmp_path):
    objects = [
        {"key": f"fixture/{asset}/{day:03d}.zip"}
        for asset in ASSETS
        for day in range(122)
    ]
    manifest = {
        "frozen_window": {
            "folds": [
                {
                    "fold": number,
                    "start_utc": buffered.iso_timestamp(start),
                    "end_exclusive_utc": buffered.iso_timestamp(end),
                }
                for number, _label, start, end in replay.FOLDS
            ],
            "warmup_start_utc": buffered.iso_timestamp(replay.WARMUP_START),
            "scored_start_utc": buffered.iso_timestamp(replay.SCORED_START),
            "scored_end_exclusive_utc": buffered.iso_timestamp(
                replay.SCORED_END_EXCLUSIVE
            ),
            "outcome_status": "UNSEEN",
            "all_required_daily_objects_present": True,
        },
        "guardrail": {
            "returns_constructed": False,
            "signals_or_positions_constructed": False,
            "strategy_outcomes_inspected": False,
        },
        "loader_manifest": {
            "source_id": "binance_vision_usdm_daily_aggtrades",
            "required_date_interval": {
                "start": "2026-04-01",
                "end_exclusive": "2026-08-01",
            },
            "symbols": {asset: f"{asset}USDT" for asset in ASSETS},
            "objects": objects,
        },
    }
    path = tmp_path / "synthetic_manifest.json"
    path.write_text(json.dumps(manifest, sort_keys=True))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    fingerprint = hashlib.sha256(
        json.dumps(
            manifest,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    keys = [item["key"] for item in objects]
    provenance = {
        "manifest_sha256": digest,
        "manifest_fingerprint": fingerprint,
        "manifest_object_count": len(keys),
        "verified_archive_count": len(keys),
        "all_checksums_verified": True,
        "archive_checksums": {key: "a" * 64 for key in keys},
    }
    return path, provenance


def _synthetic_market_data(provenance):
    # Include each month-boundary close. A close at May 1 00:00 belongs to May;
    # the close at June 1 00:00 is excluded from May.
    timestamps = np.arange(
        _unix("2026-04-01") + 300,
        _unix("2026-08-01") + 1,
        300,
        dtype=np.int64,
    )
    rows = len(timestamps)
    price = np.tile(np.asarray([100.0, 200.0, 50.0, 25.0]), (rows, 1))
    return FrozenMarketData(
        close_timestamps=timestamps,
        price=price,
        profile_center=np.full_like(price, 100.0),
        profile_dispersion=np.full_like(price, 0.01),
        trade_counts={asset: rows for asset in ASSETS},
        profile_group_counts={asset: 48 for asset in ASSETS},
        provenance=provenance,
    )


def _simulation_result(net_return, opening_timestamp, drawdown=-0.20, violations=0):
    opening = {
        "timestamp": buffered.iso_timestamp(opening_timestamp),
        "equity_usd": 100.0,
        "cash_usd": 100.0,
        "holdings_usd": {asset: 0.0 for asset in ASSETS},
    }
    return {
        "ending_equity_usd": 100.0 * (1.0 + net_return),
        "return": net_return,
        "max_drawdown": drawdown,
        "total_turnover": 0.0,
        "terminal_liquidation": {},
        "estimated_cost_usd": 0.0,
        "trade_count": 0,
        "rebalance_decision_count": 0,
        "peak_gross_exposure": 0.0,
        "peak_abs_net_exposure": 0.0,
        "peak_single_asset_exposure": 0.0,
        "exposure_limit_violations": violations,
        "queued_reduction_count": 0,
        "overlay_events": {},
        "hard_risk_off_ending_state": False,
        "equity_point_counts": {"market_mark": 1, "post_cost": 0},
        "equity_points": [opening],
        "post_cost_drawdown_points": [],
        "exposure_violations": [],
        "queued_reductions": [],
        "order_executions": [],
    }


def _zero_causal_arrays(data):
    shape = data.price.shape
    return (
        np.zeros(shape),
        np.zeros(shape),
        np.zeros(shape),
        np.zeros(shape),
        0,
    )


def test_fixed_monthly_folds_are_half_open_and_simulations_reset(tmp_path, monkeypatch):
    manifest, provenance = _sealed_manifest(tmp_path)
    data = _synthetic_market_data(provenance)
    expected = [
        (_unix("2026-05-01"), _unix("2026-06-01")),
        (_unix("2026-06-01"), _unix("2026-07-01")),
        (_unix("2026-07-01"), _unix("2026-08-01")),
    ]
    assert [(start, end) for _, _, start, end in replay.FOLDS] == expected
    monkeypatch.setattr(
        replay, "causal_signal", lambda price, center, dispersion: _zero_causal_arrays(data)
    )
    calls = []

    def independent_simulation(
        timestamps, price, returns, direction, strength, edge_z, start, end
    ):
        # No previous fold result is accepted: each call must begin a fresh ledger.
        calls.append((int(timestamps[start]), int(timestamps[end])))
        return _simulation_result(0.01, timestamps[start])

    monkeypatch.setattr(replay, "simulate", independent_simulation)
    report = replay.build_report(data, manifest)

    assert calls == [(start, end - 300) for start, end in expected]
    assert [fold["boundary_start_ts"] for fold in report["folds"]] == [
        item[0] for item in expected
    ]
    assert [fold["boundary_end_exclusive_ts"] for fold in report["folds"]] == [
        item[1] for item in expected
    ]
    assert [fold["close_count"] for fold in report["folds"]] == [31 * 288, 30 * 288, 31 * 288]
    assert [fold["ending_equity_usd"] for fold in report["result"]["folds"]] == [
        101.0,
        101.0,
        101.0,
    ]


def test_non_reset_fold_result_is_rejected_before_any_report_is_returned(
    tmp_path, monkeypatch
):
    manifest, provenance = _sealed_manifest(tmp_path)
    data = _synthetic_market_data(provenance)
    monkeypatch.setattr(
        replay, "causal_signal", lambda price, center, dispersion: _zero_causal_arrays(data)
    )
    invocation = 0

    def simulate(timestamps, price, returns, direction, strength, edge_z, start, end):
        nonlocal invocation
        invocation += 1
        result = _simulation_result(0.01, timestamps[start])
        if invocation == 2:
            result["equity_points"][0]["equity_usd"] = 101.0
            result["equity_points"][0]["cash_usd"] = 101.0
        return result

    monkeypatch.setattr(replay, "simulate", simulate)
    with pytest.raises(RuntimeError, match="independently reset to \\$100 cash"):
        replay.build_report(data, manifest)

    assert invocation == 2


def test_replay_reuses_the_frozen_configuration_and_exact_gate(tmp_path, monkeypatch):
    manifest, provenance = _sealed_manifest(tmp_path)
    data = _synthetic_market_data(provenance)
    assert replay.CONFIGURATION is buffered.CONFIGURATION
    assert replay.causal_signal is buffered.causal_signal
    assert replay.simulate is buffered.simulate
    monkeypatch.setattr(
        replay, "causal_signal", lambda price, center, dispersion: _zero_causal_arrays(data)
    )
    outcomes = iter([(0.01, -0.20, 0), (0.0, -0.10, 0), (0.02, -0.05, 0)])

    def simulate(timestamps, price, returns, direction, strength, edge_z, start, end):
        net_return, drawdown, violations = next(outcomes)
        return _simulation_result(net_return, timestamps[start], drawdown, violations)

    monkeypatch.setattr(replay, "simulate", simulate)
    report = replay.build_report(data, manifest)
    gate = report["result"]["pass_fail_gate"]

    assert replay.CONFIGURATION is buffered.CONFIGURATION
    assert report["configuration"] == buffered.CONFIGURATION
    assert gate == {
        "rule": "all three net fold returns > 0; worst MDD >= -20%; zero exposure violations",
        "all_three_net_fold_returns_gt_zero": False,
        "worst_mdd_gte_negative_20_percent": True,
        "zero_exposure_violations": True,
        "pass": False,
    }


def _publish(tmp_path, monkeypatch, version):
    json_path = tmp_path / "frozen.json"
    report_path = tmp_path / "frozen.md"
    monkeypatch.setattr(replay, "markdown", lambda report: f"report-{report['version']}\n")
    replay.atomic_write_outputs({"version": version}, json_path, report_path)
    return json_path, report_path


def _pair(json_path, report_path):
    return json.loads(json_path.read_text()), report_path.read_text()


def test_first_publish_migrates_regular_outputs_to_one_pointer(tmp_path, monkeypatch):
    json_path = tmp_path / "frozen.json"
    report_path = tmp_path / "frozen.md"
    json_path.write_text('{"version": "old"}\n')
    report_path.write_text("report-old\n")

    _publish(tmp_path, monkeypatch, "new")

    pointer = tmp_path / replay.CURRENT_POINTER_NAME
    assert pointer.is_symlink()
    assert json_path.is_symlink()
    assert report_path.is_symlink()
    assert replay.os.readlink(json_path) == f"{pointer.name}/{json_path.name}"
    assert replay.os.readlink(report_path) == f"{pointer.name}/{report_path.name}"
    assert _pair(json_path, report_path) == ({"version": "new"}, "report-new\n")
    assert [path.name for path in (tmp_path / replay.BUNDLE_DIRECTORY_NAME).iterdir()] == [
        pointer.resolve().name
    ]


def test_publish_has_one_atomic_visibility_switch_and_preserves_open_readers(
    tmp_path, monkeypatch
):
    json_path, report_path = _publish(tmp_path, monkeypatch, "old")
    old_json = json_path.open()
    old_report = report_path.open()
    real_switch = replay._atomic_replace_pointer
    observations = []

    def observe_switch(pointer, bundle, mark_switched):
        observations.append(_pair(json_path, report_path))
        real_switch(pointer, bundle, mark_switched)
        observations.append(_pair(json_path, report_path))

    monkeypatch.setattr(replay, "_atomic_replace_pointer", observe_switch)
    try:
        _publish(tmp_path, monkeypatch, "new")
        assert observations == [
            ({"version": "old"}, "report-old\n"),
            ({"version": "new"}, "report-new\n"),
        ]
        assert json.loads(old_json.read()) == {"version": "old"}
        assert old_report.read() == "report-old\n"
    finally:
        old_json.close()
        old_report.close()


def test_pre_switch_failure_during_regular_file_migration_keeps_old_pair(
    tmp_path, monkeypatch
):
    json_path = tmp_path / "frozen.json"
    report_path = tmp_path / "frozen.md"
    json_path.write_text('{"version": "old"}\n')
    report_path.write_text("report-old\n")
    monkeypatch.setattr(replay, "markdown", lambda report: "report-new\n")
    monkeypatch.setattr(
        replay,
        "_atomic_replace_pointer",
        lambda pointer, bundle, mark_switched: (_ for _ in ()).throw(
            OSError("synthetic pre-switch failure")
        ),
    )

    with pytest.raises(OSError, match="synthetic pre-switch failure"):
        replay.atomic_write_outputs({"version": "new"}, json_path, report_path)

    pointer = tmp_path / replay.CURRENT_POINTER_NAME
    assert pointer.is_symlink()
    assert _pair(json_path, report_path) == ({"version": "old"}, "report-old\n")
    assert [path.name for path in (tmp_path / replay.BUNDLE_DIRECTORY_NAME).iterdir()] == [
        pointer.resolve().name
    ]




def test_pre_switch_failure_leaves_old_pair_and_removes_unreferenced_bundle(
    tmp_path, monkeypatch
):
    json_path, report_path = _publish(tmp_path, monkeypatch, "old")
    pointer = tmp_path / replay.CURRENT_POINTER_NAME
    old_target = replay.os.readlink(pointer)

    def fail_switch(pointer_path, bundle, mark_switched):
        assert _pair(json_path, report_path) == ({"version": "old"}, "report-old\n")
        raise OSError("synthetic pre-switch failure")

    monkeypatch.setattr(replay, "_atomic_replace_pointer", fail_switch)
    with pytest.raises(OSError, match="synthetic pre-switch failure"):
        _publish(tmp_path, monkeypatch, "new")

    assert replay.os.readlink(pointer) == old_target
    assert _pair(json_path, report_path) == ({"version": "old"}, "report-old\n")
    assert [path.name for path in (tmp_path / replay.BUNDLE_DIRECTORY_NAME).iterdir()] == [
        pointer.resolve().name
    ]


def test_post_switch_failure_keeps_new_pair_committed(tmp_path, monkeypatch):
    json_path, report_path = _publish(tmp_path, monkeypatch, "old")
    pointer = tmp_path / replay.CURRENT_POINTER_NAME
    old_target = replay.os.readlink(pointer)

    def fail_cleanup(bundle_root, current_bundle):
        assert _pair(json_path, report_path) == ({"version": "new"}, "report-new\n")
        raise OSError("synthetic post-switch failure")

    monkeypatch.setattr(replay, "_remove_obsolete_bundles", fail_cleanup)
    with pytest.raises(OSError, match="synthetic post-switch failure"):
        _publish(tmp_path, monkeypatch, "new")

    assert replay.os.readlink(pointer) != old_target
    assert _pair(json_path, report_path) == ({"version": "new"}, "report-new\n")
    bundles = tmp_path / replay.BUNDLE_DIRECTORY_NAME
    assert {path.name for path in bundles.iterdir()} == {
        pointer.resolve().name,
        replay.Path(tmp_path / old_target).name,
    }


def test_waiting_failed_first_publisher_does_not_unlink_the_winners_outputs(
    tmp_path, monkeypatch
):
    real_lock = replay._publication_lock
    real_switch = replay._atomic_replace_pointer
    winner_at_switch = threading.Event()
    release_winner = threading.Event()
    loser_attempting_lock = threading.Event()
    errors = {}

    @contextmanager
    def observed_lock(directory):
        if threading.current_thread().name == "loser":
            loser_attempting_lock.set()
        with real_lock(directory):
            yield

    def controlled_switch(pointer, bundle, mark_switched):
        version = json.loads((bundle / "frozen.json").read_text())["version"]
        if version == "winner":
            winner_at_switch.set()
            assert release_winner.wait(timeout=5)
            real_switch(pointer, bundle, mark_switched)
            return
        raise OSError("synthetic waiting-writer failure")

    def publish(version):
        try:
            _publish(tmp_path, monkeypatch, version)
        except BaseException as error:
            errors[version] = error

    monkeypatch.setattr(replay, "_publication_lock", observed_lock)
    monkeypatch.setattr(replay, "_atomic_replace_pointer", controlled_switch)
    winner = threading.Thread(target=publish, args=("winner",), name="winner")
    loser = threading.Thread(target=publish, args=("loser",), name="loser")

    winner.start()
    assert winner_at_switch.wait(timeout=5)
    loser.start()
    assert loser_attempting_lock.wait(timeout=5)
    release_winner.set()
    winner.join(timeout=5)
    loser.join(timeout=5)

    assert not winner.is_alive()
    assert not loser.is_alive()
    assert "winner" not in errors
    assert isinstance(errors.get("loser"), OSError)
    assert str(errors["loser"]) == "synthetic waiting-writer failure"
    json_path = tmp_path / "frozen.json"
    report_path = tmp_path / "frozen.md"
    pointer = tmp_path / replay.CURRENT_POINTER_NAME
    assert _pair(json_path, report_path) == (
        {"version": "winner"},
        "report-winner\n",
    )
    assert json_path.is_symlink()
    assert report_path.is_symlink()
    assert [path.name for path in (tmp_path / replay.BUNDLE_DIRECTORY_NAME).iterdir()] == [
        pointer.resolve().name
    ]


@pytest.mark.parametrize(
    ("pointer_kind", "error_message", "expected_validation_calls"),
    [
        (
            "escaping",
            "publication pointer escapes the bundle directory",
            1,
        ),
        (
            "broken",
            "publication pointer escapes the bundle directory",
            1,
        ),
        (
            "regular-file",
            "publication pointer is not a symlink",
            0,
        ),
    ],
)
def test_invalid_pointer_preserves_validation_error_and_removes_new_bundle(
    tmp_path,
    monkeypatch,
    pointer_kind,
    error_message,
    expected_validation_calls,
):
    json_path = tmp_path / "frozen.json"
    report_path = tmp_path / "frozen.md"
    pointer = tmp_path / replay.CURRENT_POINTER_NAME
    if pointer_kind == "escaping":
        outside = tmp_path / "outside"
        outside.mkdir()
        replay.os.symlink(outside.name, pointer)
    elif pointer_kind == "broken":
        replay.os.symlink("missing", pointer)
    else:
        pointer.write_text("not a symlink")
    replay.os.symlink(f"{pointer.name}/{json_path.name}", json_path)
    replay.os.symlink(f"{pointer.name}/{report_path.name}", report_path)
    real_current_bundle = replay._current_bundle
    validation_calls = 0

    def count_validation(pointer_path, bundle_root):
        nonlocal validation_calls
        validation_calls += 1
        if validation_calls > expected_validation_calls:
            raise AssertionError("cleanup revalidated the invalid pointer")
        return real_current_bundle(pointer_path, bundle_root)

    monkeypatch.setattr(replay, "_current_bundle", count_validation)
    monkeypatch.setattr(replay, "markdown", lambda report: "report-new\n")
    with pytest.raises(RuntimeError, match=error_message):
        replay.atomic_write_outputs({"version": "new"}, json_path, report_path)

    assert validation_calls == expected_validation_calls
    assert pointer.is_symlink() == (pointer_kind != "regular-file")
    assert json_path.is_symlink()
    assert report_path.is_symlink()
    assert list((tmp_path / replay.BUNDLE_DIRECTORY_NAME).iterdir()) == []
