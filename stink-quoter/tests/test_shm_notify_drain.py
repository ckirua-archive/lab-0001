"""Notify burst drain + cycle-wait integration (no live gateway)."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import stink_quoter.gateway.shm_binder as shm_binder
from stink_quoter.futures.live_runner import _cycle_wait as futures_cycle_wait
from stink_quoter.live.quote_policy import QuotePolicy
from stink_quoter.live.runner import _cycle_wait as spot_cycle_wait


def test_drain_notifications_burst_until_empty(monkeypatch):
    monkeypatch.setattr(shm_binder, "_NOTIFY_OPEN", True)
    calls: list[int] = []

    def fake_poll(*, max_n: int = 64):
        calls.append(max_n)
        if len(calls) == 1:
            return [{"kind": "fill", "seq": i} for i in range(64)]
        if len(calls) == 2:
            return [{"kind": "fill", "seq": i} for i in range(64, 80)]
        return []

    monkeypatch.setattr(shm_binder, "poll_notifications", fake_poll)
    got = shm_binder.drain_notifications(max_burst=256)
    assert len(got) == 80
    assert calls[:2] == [64, 64]
    assert calls[-1] == 64  # terminal empty poll


def test_drain_notifications_respects_burst_cap(monkeypatch):
    monkeypatch.setattr(shm_binder, "_NOTIFY_OPEN", True)

    def always_full(*, max_n: int = 64):
        return [{"kind": "fill", "seq": 1}] * max_n

    monkeypatch.setattr(shm_binder, "poll_notifications", always_full)
    got = shm_binder.drain_notifications(max_burst=100)
    assert len(got) == 100


def test_notify_drain_aggressive_defaults_on_with_notify(monkeypatch):
    monkeypatch.delenv("STINK_GATEWAY_NOTIFY_DRAIN_AGGRESSIVE", raising=False)
    monkeypatch.setenv("STINK_GATEWAY_SHM_NOTIFY", "1")
    assert shm_binder.notify_drain_aggressive() is True


def test_notify_drain_aggressive_explicit_off(monkeypatch):
    monkeypatch.setenv("STINK_GATEWAY_SHM_NOTIFY", "1")
    monkeypatch.setenv("STINK_GATEWAY_NOTIFY_DRAIN_AGGRESSIVE", "0")
    assert shm_binder.notify_drain_aggressive() is False


def test_wait_cycle_notifications_drains_before_and_on_wake(monkeypatch):
    monkeypatch.setattr(shm_binder, "_NOTIFY_OPEN", True)
    monkeypatch.setattr(shm_binder, "notify_ring_available", lambda: True)
    drains: list[str] = []

    def track_drain(**kwargs):
        drains.append("drain")
        return []

    monkeypatch.setattr(shm_binder, "drain_notifications", track_drain)
    monkeypatch.setattr(
        shm_binder,
        "wait_notifications",
        lambda *, timeout_ms: timeout_ms >= 49 and True,
    )
    assert shm_binder.wait_cycle_notifications(remain=0.05) is True
    assert drains == ["drain", "drain"]


def test_wait_cycle_notifications_aggressive_redrains_on_timeout(monkeypatch):
    monkeypatch.setattr(shm_binder, "_NOTIFY_OPEN", True)
    monkeypatch.setenv("STINK_GATEWAY_SHM_NOTIFY", "1")
    monkeypatch.setenv("STINK_GATEWAY_NOTIFY_DRAIN_AGGRESSIVE", "1")
    monkeypatch.setattr(shm_binder, "notify_ring_available", lambda: True)
    waits = {"n": 0}

    def fake_wait(*, timeout_ms: int):
        waits["n"] += 1
        return False

    def second_drain_has_data(**kwargs):
        if waits["n"] >= 1:
            return [{"kind": "fill", "seq": 1}]
        return []

    monkeypatch.setattr(shm_binder, "wait_notifications", fake_wait)
    monkeypatch.setattr(shm_binder, "drain_notifications", second_drain_has_data)
    assert (
        shm_binder.wait_cycle_notifications(
            remain=0.02, armed=True, holding=False
        )
        is True
    )


class _FakeWs:
    def __init__(self) -> None:
        self.wait_calls = 0

    def is_healthy(self) -> bool:
        return True

    def wait(self, timeout: float) -> bool:
        self.wait_calls += 1
        return False

    def status(self) -> dict:
        return {"healthy": True}


def test_spot_armed_uses_wait_cycle_notifications(monkeypatch):
    ws = _FakeWs()
    policy = QuotePolicy(poll_idle_s=45.0, poll_active_s=3.0, poll_holding_s=2.5)
    log = logging.getLogger("test_shm_notify_drain")
    t0 = time.monotonic()
    with mock.patch("stink_quoter.live.runner.time.sleep"):
        with mock.patch(
            "stink_quoter.gateway.shm_binder.notify_ring_available",
            return_value=True,
        ) as ring_ok:
            with mock.patch(
                "stink_quoter.gateway.shm_binder.wait_cycle_notifications",
                return_value=True,
            ) as wait_cycle:
                delay = spot_cycle_wait(
                    ws=ws,
                    quote_policy=policy,
                    rate_clients=[None],
                    armed=True,
                    holding=False,
                    floor_s=2.0,
                    cycle_started=t0,
                    log=log,
                )
    assert delay == 3.0
    ring_ok.assert_called_once()
    wait_cycle.assert_called_once()
    assert wait_cycle.call_args.kwargs["armed"] is True
    assert ws.wait_calls == 0


def test_futures_armed_early_wake_via_notify(monkeypatch):
    ws = _FakeWs()
    log = logging.getLogger("test_shm_notify_drain")
    t0 = time.monotonic()
    with mock.patch("stink_quoter.futures.live_runner.time.sleep"):
        with mock.patch(
            "stink_quoter.gateway.shm_binder.notify_ring_available",
            return_value=True,
        ):
            with mock.patch(
                "stink_quoter.gateway.shm_binder.wait_cycle_notifications",
                return_value=True,
            ):
                delay = futures_cycle_wait(
                    ws=ws,
                    quote_policy=QuotePolicy(),
                    rate_client=None,
                    armed=True,
                    holding=False,
                    floor_s=2.0,
                    cycle_started=t0,
                    log=log,
                )
    assert delay == 2.0
    assert ws.wait_calls == 0
