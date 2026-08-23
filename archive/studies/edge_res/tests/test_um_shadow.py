from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
import pytest

from edge_res.um_shadow import ShadowPublicationError, publish_um_shadow_snapshot


_ARTIFACT = Path(__file__).parents[1] / "data/um/runs/may-2025/profile-validation.json"
_RANKING_ARTIFACT = Path(__file__).parents[1] / "data/um/runs/may-2025/ranking.json"
_PACKAGE_ROOT = Path(__file__).parents[1]


def _instant(seconds: int) -> datetime:
    return datetime(2025, 6, 1, tzinfo=UTC) + timedelta(seconds=seconds)


def test_candidate_is_published_as_neutral_shadow_state(tmp_path) -> None:
    snapshot = publish_um_shadow_snapshot(
        _ARTIFACT, tmp_path, symbol="BTC-USD", signal="hvn_lvn_location", decision_time=_instant(1)
    )

    state = json.loads(snapshot.read_text(encoding="utf-8"))
    assert state["mode"] == "shadow"
    assert state["provenance"]["signal"] == "hvn_lvn_location"
    assert state["provenance"]["result_disposition"] == "candidate"
    assert state["controls"] == {
        "skew_multiplier_raw": 0.0, "skew_multiplier": 0.0,
        "spread_multiplier_raw": 1.0, "spread_multiplier": 1.0,
        "inventory_unwind_pace_raw": 1.0, "inventory_unwind_pace": 1.0,
        "signal_components": [],
    }


def test_snapshot_includes_expiry_and_artifact_provenance(tmp_path) -> None:
    decision = _instant(10)
    snapshot = publish_um_shadow_snapshot(
        _ARTIFACT, tmp_path, symbol="BTC-USD", signal="hvn_lvn_location", decision_time=decision, ttl=timedelta(seconds=30)
    )

    state = json.loads(snapshot.read_text(encoding="utf-8"))
    assert state["source"]["source_timestamp"] == "2025-05-27T19:55:00.000000Z"
    assert state["expires_at"] == "2025-06-01T00:00:40.000000Z"
    assert state["provenance"]["result_artifact_ref"].startswith("file://")
    assert "sha256=" in state["provenance"]["result_artifact_ref"]
    assert state["source"]["run_path"] == "data/um/runs/may-2025"


def test_latest_snapshot_is_atomically_replaced_while_revisions_remain(tmp_path) -> None:
    first = publish_um_shadow_snapshot(
        _ARTIFACT, tmp_path, symbol="BTC-USD", signal="hvn_lvn_location", decision_time=_instant(1)
    )
    second = publish_um_shadow_snapshot(
        _ARTIFACT, tmp_path, symbol="BTC-USD", signal="hvn_lvn_location", decision_time=_instant(2)
    )

    latest = tmp_path / "BTC-USD/latest.json"
    assert first != second
    assert json.loads(first.read_text())["state_version"] == 1
    assert json.loads(second.read_text())["state_version"] == 2
    assert json.loads(latest.read_text()) == json.loads(second.read_text())
    assert not list((tmp_path / "BTC-USD").glob("*.tmp"))


@pytest.mark.parametrize("signal", ["cumulative_delta_divergence", "cross_session_profile_gap", "liquidation_reversion"])
def test_noncandidate_rows_are_rejected(tmp_path, signal: str) -> None:
    with pytest.raises(ShadowPublicationError, match="not an eligible candidate"):
        publish_um_shadow_snapshot(_ARTIFACT, tmp_path, symbol="BTC-USD", signal=signal, decision_time=_instant(1))



def test_module_cli_publishes_ranking_candidate(tmp_path) -> None:
    output = tmp_path / "shadow"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "edge_res.um_shadow",
            "--artifact",
            str(_RANKING_ARTIFACT),
            "--output",
            str(output),
            "--symbol",
            "BTC-USD",
            "--signal",
            "hvn_lvn_location",
            "--decision-time",
            "2025-06-01T00:00:10.000000Z",
            "--source-timestamp",
            "2025-05-27T19:55:00.000000Z",
            "--expires-at",
            "2025-06-01T00:05:10.000000Z",
        ],
        cwd=_PACKAGE_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    published = json.loads(result.stdout)
    snapshot = Path(published["snapshot_path"])
    assert snapshot.is_file()
    assert snapshot.parent == output / "BTC-USD/snapshots"
    assert json.loads(snapshot.read_text(encoding="utf-8"))["provenance"]["signal"] == "hvn_lvn_location"


def test_module_cli_rejects_ranking_noncandidate_without_publishing(tmp_path) -> None:
    output = tmp_path / "shadow"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "edge_res.um_shadow",
            "--artifact",
            str(_RANKING_ARTIFACT),
            "--output",
            str(output),
            "--symbol",
            "BTC-USD",
            "--signal",
            "cumulative_delta_divergence",
        ],
        cwd=_PACKAGE_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "not an eligible candidate" in result.stderr
    assert not output.exists()