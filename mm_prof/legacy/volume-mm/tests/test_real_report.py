from __future__ import annotations

import json
from pathlib import Path
import pytest

from volume_mm.real_report import RealReportConfig, RealReportError, generate_real_report


def _metrics(*, net_sum: float, net_mean: float, active: int, observations: int = 100) -> dict[str, object]:
    return {
        "observations": observations,
        "active_observations": active,
        "active_rate": active / observations,
        "gross_return": {"sum": net_sum + 0.1, "mean": net_mean + 0.001},
        "net_return": {"sum": net_sum, "mean": net_mean},
        "markout": {
            "mean_active": 0.002 if active else None,
            "median_active": 0.001 if active else None,
        },
        "cost": {"sum": 0.1, "mean": 0.001},
        "tail": {"net_q01": -0.03, "net_q05": -0.02},
    }


def _artifact(*, verdict: str = "accepted", coverage_ms: int = 30 * 86_400_000, folds: int = 2) -> dict[str, object]:
    fold_items = [
        {
            "fold": index,
            "selection": {"parameter_id": "parameter-a" if index == 0 else "parameter-b"},
            "out_of_sample": {
                "signal_metrics": _metrics(net_sum=0.2 + index, net_mean=0.002 + index * 0.001, active=10),
                "baseline_metrics": _metrics(net_sum=0.0, net_mean=0.0, active=0),
            },
        }
        for index in range(folds)
    ]
    return {
        "run_id": "a" * 64,
        "verdict": verdict,
        "reasons": ["predeclared OOS gate failed"] if verdict == "rejected" else [],
        "baseline": {"id": "zero_signal_zero_inventory"},
        "data": {"trade_count": 74_459_346, "coverage_ms": coverage_ms},
        "source_manifest": {"reference": "manifest.json", "sources": [{"checksum_sha256": "b" * 64}]},
        "folds": fold_items,
        "out_of_sample": None
        if verdict == "rejected"
        else {
            "signal_metrics": _metrics(net_sum=1.4, net_mean=0.007, active=20, observations=200),
            "baseline_metrics": _metrics(net_sum=0.0, net_mean=0.0, active=0, observations=200),
        },
        "selected_parameter_ids": ["parameter-a", "parameter-b"],
    }


def _write_inputs(tmp_path, artifact: dict[str, object]):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "status": "completed",
                "row_count": 74_459_346,
                "sources": [{"checksum_sha256": "b" * 64}],
            }
        ),
        encoding="utf-8",
    )
    artifact["source_manifest"]["reference"] = str(manifest)
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    return path, RealReportConfig(source_manifest_path=manifest)


def test_report_aggregates_persisted_oos_evidence_and_is_deterministic(tmp_path) -> None:
    artifact_path, config = _write_inputs(tmp_path, _artifact())

    first = generate_real_report(artifact_path, output_directory=tmp_path / "reports", config=config)
    second = generate_real_report(artifact_path, output_directory=tmp_path / "reports", config=config)

    assert first.json_path.read_bytes() == second.json_path.read_bytes()
    assert first.markdown_path.read_bytes() == second.markdown_path.read_bytes()
    payload = json.loads(first.json_path.read_text(encoding="utf-8"))
    assert payload["assessment"] == {
        "classification": "exploratory_measured",
        "deployment_assessment": "not_demonstrated",
        "reasons": [],
    }
    assert payload["out_of_sample"]["net_return"] == {"mean": 0.007, "sum": 1.4}
    assert payload["out_of_sample"]["baseline_comparison"]["net_return_mean_difference"] == 0.007
    assert payload["out_of_sample"]["activity"] == {"active_observations": 20, "active_rate": 0.1}
    assert payload["fold_dispersion"]["net_return_mean"]["minimum"] == 0.002
    assert payload["fold_dispersion"]["net_return_mean"]["maximum"] == 0.003
    assert payload["parameter_stability"]["parameter_counts"] == {"parameter-a": 1, "parameter-b": 1}
    assert payload["data_coverage"]["source_manifest"]["row_count"] == 74_459_346
    assert "not demonstrate a deployable strategy" in first.markdown


def test_report_marks_accepted_artifact_insufficient_when_report_gates_fail(tmp_path) -> None:
    artifact_path, config = _write_inputs(tmp_path, _artifact(coverage_ms=86_400_000, folds=1))

    report = generate_real_report(artifact_path, config=config)

    assessment = report.payload["assessment"]
    assert assessment["classification"] == "exploratory_insufficient"
    assert assessment["reasons"] == [
        "coverage 86400000ms is below report minimum 2419200000ms",
        "complete OOS folds 1 is below report minimum 2",
    ]


def test_report_never_promotes_rejected_artifact(tmp_path) -> None:
    artifact_path, config = _write_inputs(tmp_path, _artifact(verdict="rejected", folds=0))

    report = generate_real_report(artifact_path, config=config)

    assessment = report.payload["assessment"]
    assert assessment["classification"] == "rejected"
    assert assessment["deployment_assessment"] == "not_demonstrated"
    assert assessment["reasons"][0] == "predeclared OOS gate failed"
    assert "Classification: **rejected**" in report.markdown
    assert "successful" not in report.markdown.lower()


def test_report_accepts_equivalent_relative_and_absolute_source_manifest_references(tmp_path, monkeypatch) -> None:
    artifact_path, _ = _write_inputs(tmp_path, _artifact())
    monkeypatch.chdir(tmp_path)

    report = generate_real_report(
        artifact_path,
        config=RealReportConfig(source_manifest_path=Path("manifest.json")),
    )

    assert report.payload["data_coverage"]["source_manifest"]["row_count"] == 74_459_346


def test_report_rejects_different_source_manifest_file(tmp_path) -> None:
    artifact_path, config = _write_inputs(tmp_path, _artifact())
    other_manifest = tmp_path / "other-manifest.json"
    other_manifest.write_text(
        json.dumps(
            {
                "status": "completed",
                "row_count": 74_459_346,
                "sources": [{"checksum_sha256": "b" * 64}],
            }
        ),
        encoding="utf-8",
    )
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    payload["source_manifest"]["reference"] = str(other_manifest)
    artifact_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(RealReportError, match="does not match required"):
        generate_real_report(artifact_path, config=config)
