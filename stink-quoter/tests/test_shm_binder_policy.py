"""Unit tests for shm binder enable policy (no live gateway required)."""

from __future__ import annotations

import stink_quoter.gateway.shm_binder as shm_binder


def test_shm_policy_off(monkeypatch):
    monkeypatch.setenv("STINK_GATEWAY_SHM", "0")
    assert shm_binder.shm_policy() == "off"
    assert shm_binder.shm_enabled() is False


def test_shm_policy_on(monkeypatch):
    monkeypatch.setenv("STINK_GATEWAY_SHM", "1")
    assert shm_binder.shm_policy() == "on"
    assert shm_binder.shm_enabled() is True


def test_shm_policy_auto_with_lib(monkeypatch):
    monkeypatch.delenv("STINK_GATEWAY_SHM", raising=False)
    monkeypatch.setattr(shm_binder, "lib_present", lambda: True)
    assert shm_binder.shm_policy() == "auto"
    assert shm_binder.shm_enabled() is True


def test_shm_policy_auto_without_lib(monkeypatch):
    monkeypatch.delenv("STINK_GATEWAY_SHM", raising=False)
    monkeypatch.setattr(shm_binder, "lib_present", lambda: False)
    assert shm_binder.shm_policy() == "auto"
    assert shm_binder.shm_enabled() is False


def test_poll_notifications_off(monkeypatch):
    monkeypatch.delenv("STINK_GATEWAY_SHM_NOTIFY", raising=False)
    assert shm_binder.poll_notifications() == []
    assert shm_binder.notify_ring_available() is False


def test_wait_notifications_off(monkeypatch):
    monkeypatch.setenv("STINK_GATEWAY_SHM_NOTIFY", "0")
    assert shm_binder.wait_notifications(timeout_ms=1) is False
