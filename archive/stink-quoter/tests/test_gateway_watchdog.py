"""Unit tests for gateway watchdog (no live gateway / CH required)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.futures.clickhouse import heartbeat_to_tuple
from stink_quoter.gateway import watchdog as wd


def test_build_heartbeat_tolerates_missing_shm_notify_drop() -> None:
    health = {
        "impl": "cpp26",
        "uptime_s": 12.5,
        "http_backend": "curl",
        "shm_on": True,
        "deadman": {"armed": True, "timeout_s": 90},
        "private_ws": {"healthy": True, "last_msg_age_s": 1.2},
        "spot_private_ws": {"healthy": True, "last_msg_age_s": 0.8},
        "ws_reconnect_total": 3,
        "deadman_renew_fail": 1,
        "rpc_handler_error": 2,
    }
    metrics = {
        "ops": {"submit.futures.send_order": {"p99_us": 1500.0}},
        "counters": {"ws_reconnect_total": 3},
    }
    row = wd.build_heartbeat(health, metrics)
    assert row["impl"] == "cpp26"
    assert row["deadman_armed"] is True
    assert row["fut_ws_healthy"] is True
    assert row["shm_notify_drop"] is None
    assert row["submit_p99_us"] == 1500.0
    t = heartbeat_to_tuple(row)
    assert t is not None
    assert t[1] == "cpp26"
    assert t[2] == 1  # deadman_armed
    assert t[12] is None  # shm_notify_drop


def test_evaluate_alerts_deadman_and_stale_msg() -> None:
    health = {
        "own_deadman": True,
        "deadman": {"armed": False},
        "futures_private_ws_enabled": True,
        "spot_private_ws_enabled": False,
        "private_ws": {"healthy": True, "last_msg_age_s": 200.0},
        "ws_reconnect_total": 0,
    }
    state: dict = {}
    alerts = wd.evaluate_alerts(health, {}, state, now=1_000.0, scan_journal=False)
    assert any("deadman not armed" in a for a in alerts)
    assert any("last_msg_age_s" in a for a in alerts)


def test_evaluate_alerts_ws_unhealthy_continuous(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STINK_WATCHDOG_WS_UNHEALTHY_S", "60")
    health = {
        "own_deadman": False,
        "deadman": {"armed": True},
        "futures_private_ws_enabled": True,
        "spot_private_ws_enabled": False,
        "private_ws": {"healthy": False, "last_msg_age_s": 5.0},
        "ws_reconnect_total": 0,
    }
    state: dict = {"private_ws_unhealthy_since": 1_000.0}
    alerts = wd.evaluate_alerts(health, {}, state, now=1_070.0, scan_journal=False)
    assert any("unhealthy > 60s" in a for a in alerts)


def test_dry_run_alert(capsys: pytest.CaptureFixture[str]) -> None:
    assert wd.dry_run_alert() == 0
    out = capsys.readouterr().out
    assert "ALERT synthetic dry-run" in out


def test_state_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    wd.save_state(path, {"reconnect_samples": [[1.0, 2.0]]})
    loaded = wd.load_state(path)
    assert loaded["reconnect_samples"] == [[1.0, 2.0]]
