"""Unit tests for Deribit WS URL helpers (Agent-1 parse suite is primary)."""

from __future__ import annotations

from deribit_mm.ws_client import resolve_ws_url, use_prod


def test_default_url_is_testnet(monkeypatch):
    monkeypatch.delenv("DERIBIT_USE_PROD", raising=False)
    assert use_prod() is False
    assert "test.deribit.com" in resolve_ws_url()
