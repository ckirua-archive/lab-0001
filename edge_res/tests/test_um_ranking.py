from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from edge_res.um_ranking import (
    ValidationResultError,
    build_um_ranking_report,
    load_um_validation_results,
    render_um_ranking_markdown,
    write_um_ranking_report,
)


def _measured(signal: str, disposition: str, observed: float, *, cost: int = 100) -> dict[str, object]:
    return {
        "signal": signal,
        "disposition": disposition,
        "target": {"name": "forward_realized_volatility"},
        "coverage": {
            "features": {"rows": 300},
            "targets": {"rows": 300},
            "joined": {
                "rows": 300,
                "complete_observations": 280,
                "distinct_timestamps": 280,
            },
        },
        "conditional_distributions": {
            "all": {"count": 280, "mean": 0.1},
            "lower_decile": {"count": 28, "mean": 0.01},
            "upper_decile": {"count": 28, "mean": 0.11},
        },
        "fold_metrics": [
            {"fold": 3, "observed_contrast": observed / 2},
            {"fold": 4, "observed_contrast": observed / 2},
            {"fold": 5, "observed_contrast": observed},
        ],
        "evidence": {
            "observed_contrast": observed,
            "control_contrast": observed - 0.01,
            "null_contrast": 0.0,
            "bootstrap": {"lower": observed - 0.02, "upper": observed + 0.02},
        },
        "computational_cost": {"feature_rows": cost, "target_rows": cost},
    }


def test_ranking_is_deterministic_and_persists_matching_formats(tmp_path) -> None:
    rows = [
        _measured("zeta", "rejected", 0.9),
        _measured("alpha", "candidate", 0.2),
        _measured("beta", "candidate", 0.8),
    ]

    first = build_um_ranking_report(reversed(rows))
    second = build_um_ranking_report(rows)

    assert [row.signal for row in first.ranked] == ["beta", "alpha", "zeta"]
    assert first.to_dict() == second.to_dict()

    markdown_path = tmp_path / "ranking.md"
    json_path = tmp_path / "ranking.json"
    written = write_um_ranking_report(rows, markdown_path=markdown_path, json_path=json_path)

    assert written.to_dict() == first.to_dict()
    assert json.loads(json_path.read_text(encoding="utf-8")) == first.to_dict()
    assert "| 1 | beta | candidate" in markdown_path.read_text(encoding="utf-8")


def test_unavailable_liquidation_is_listed_with_exact_dependency(tmp_path) -> None:
    dependency = "timestamped UM liquidation events (side, quantity/notional, and complete coverage) spanning both the feature and target windows"
    source = tmp_path / "profile-validation.json"
    source.write_text(
        json.dumps(
            {
                "signals": {
                    "liquidation_reversion": {
                        "disposition": "unavailable",
                        "target": {"name": "forward_return"},
                        "data_dependency": dependency,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    report = build_um_ranking_report(load_um_validation_results([source]))

    assert report.ranked == ()
    assert report.unavailable[0].signal == "liquidation_reversion"
    assert report.unavailable[0].data_dependency == dependency
    assert "liquidation_reversion" in render_um_ranking_markdown(report)


def test_rejected_rows_never_open_the_shadow_gate() -> None:
    report = build_um_ranking_report([_measured("depth_shock", "rejected", 0.7)])

    assert report.ranked[0].shadow_eligible is False
    assert report.shadow_eligible is False
    assert report.shadow_candidates == ()
    assert report.to_dict()["shadow_eligible"] is False


def test_malformed_measured_result_is_rejected() -> None:
    malformed = _measured("hvn_lvn", "candidate", 0.4)
    del malformed["evidence"]

    with pytest.raises(ValidationResultError, match="evidence"):
        build_um_ranking_report([malformed])


def test_cli_converts_real_profile_validation_artifact_and_preserves_measurements(tmp_path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    artifact = project_root / "data/um/runs/may-2025/profile-validation.json"
    json_path = tmp_path / "ranking.json"
    markdown_path = tmp_path / "ranking.md"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "edge_res.um_ranking",
            "--input",
            str(artifact),
            "--json",
            str(json_path),
            "--markdown",
            str(markdown_path),
        ],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    persisted = json.loads(json_path.read_text(encoding="utf-8"))
    source = json.loads(artifact.read_text(encoding="utf-8"))["signals"]
    ranked_by_signal = {row["signal"]: row for row in persisted["ranked"]}
    unavailable_by_signal = {row["signal"]: row for row in persisted["unavailable"]}
    insufficient_by_signal = {row["signal"]: row for row in persisted["insufficient_data"]}

    assert set(ranked_by_signal) == {"cumulative_delta_divergence", "hvn_lvn_location"}
    assert ranked_by_signal["hvn_lvn_location"]["evidence"] == source["hvn_lvn_location"]["evidence"]
    assert ranked_by_signal["hvn_lvn_location"]["coverage"] == source["hvn_lvn_location"]["coverage"]
    assert ranked_by_signal["hvn_lvn_location"]["fold_metrics"] == source["hvn_lvn_location"]["fold_metrics"]
    assert ranked_by_signal["cumulative_delta_divergence"]["shadow_eligible"] is False
    assert persisted["shadow_candidates"] == ["hvn_lvn_location"]
    assert unavailable_by_signal["liquidation_reversion"]["reason"] == source["liquidation_reversion"]["reason"]
    assert insufficient_by_signal["value_area_width_regime"]["reason"] == source["value_area_width_regime"]["reason"]
    assert "hvn_lvn_location" in markdown_path.read_text(encoding="utf-8")


def test_cli_output_is_deterministic_for_real_profile_validation_artifact(tmp_path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    artifact = project_root / "data/um/runs/may-2025/profile-validation.json"

    outputs = []
    for index in range(2):
        json_path = tmp_path / f"ranking-{index}.json"
        markdown_path = tmp_path / f"ranking-{index}.md"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "edge_res.um_ranking",
                "--input",
                str(artifact),
                "--json",
                str(json_path),
                "--markdown",
                str(markdown_path),
            ],
            cwd=project_root,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        outputs.append((json_path.read_text(encoding="utf-8"), markdown_path.read_text(encoding="utf-8")))

    assert outputs[0] == outputs[1]
