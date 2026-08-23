from __future__ import annotations

import json
from pathlib import Path

import pytest

from volume_mm.report_cli import main


def _write_rejected_artifact(tmp_path: Path) -> Path:
    manifest = tmp_path / "results" / "btcusdt-2026-07-10_2026-08-08.fast-manifest.json"
    manifest.parent.mkdir()
    checksum = "b" * 64
    manifest.write_text(
        json.dumps(
            {
                "status": "completed",
                "row_count": 74_459_346,
                "sources": [{"checksum_sha256": checksum}],
            }
        ),
        encoding="utf-8",
    )
    artifact = tmp_path / "experiment.json"
    artifact.write_text(
        json.dumps(
            {
                "run_id": "a" * 64,
                "verdict": "rejected",
                "reasons": ["predeclared OOS gate failed"],
                "data": {"trade_count": 74_459_346, "coverage_ms": 30 * 86_400_000},
                "source_manifest": {
                    "reference": str(manifest.resolve()),
                    "sources": [{"checksum_sha256": checksum}],
                },
                "folds": [],
                "out_of_sample": None,
                "selected_parameter_ids": [],
            }
        ),
        encoding="utf-8",
    )
    return artifact


def test_cli_generates_report_and_keeps_rejected_artifact_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    artifact = _write_rejected_artifact(tmp_path)
    monkeypatch.chdir(tmp_path)

    assert main([str(artifact), "reports"]) == 0

    summary = json.loads(capsys.readouterr().out)
    assert summary == {
        "classification": "rejected",
        "json_path": "reports/experiment.report.json",
        "markdown_path": "reports/experiment.report.md",
    }
    payload = json.loads((tmp_path / summary["json_path"]).read_text(encoding="utf-8"))
    assert payload["artifact_verdict"] == "rejected"
    assert payload["assessment"]["classification"] == "rejected"


def test_cli_surfaces_report_errors_with_nonzero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as error:
        main(["missing-experiment.json", "reports"])

    assert error.value.code == 2
    assert "cannot read experiment artifact missing-experiment.json" in capsys.readouterr().err
