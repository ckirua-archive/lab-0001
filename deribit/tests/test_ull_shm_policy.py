"""Policy smoke for shared ull_shm via deribit_mm.shm_binder."""

from __future__ import annotations

import deribit_mm.shm_binder as shm_binder


def test_shm_disabled_by_env(monkeypatch):
    monkeypatch.setenv("DERIBIT_GATEWAY_SHM", "0")
    assert shm_binder.shm_enabled() is False
    assert shm_binder.notify_enabled() is False
    assert shm_binder.poll_notifications() == []
    assert shm_binder.notify_ring_available() is False


def test_notify_can_be_disabled_separately(monkeypatch):
    monkeypatch.setenv("DERIBIT_GATEWAY_SHM", "1")
    monkeypatch.setenv("DERIBIT_GATEWAY_SHM_NOTIFY", "0")
    monkeypatch.setattr(shm_binder._binder, "lib_present", lambda: True)
    assert shm_binder.shm_enabled() is True
    assert shm_binder.notify_enabled() is False


def test_ull_shm_config_symbols():
    from ull_shm import ShmVenueConfig

    cfg = shm_binder._binder.cfg
    assert isinstance(cfg, ShmVenueConfig)
    assert cfg.sym_prefix == "deribit_shm"
    assert cfg.env_prefix == "DERIBIT_GATEWAY"
    assert cfg.default_notify_ring == "deribit_gateway_notify"
