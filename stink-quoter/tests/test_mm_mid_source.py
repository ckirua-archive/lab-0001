"""Tests for gateway MD mid resolution."""

from __future__ import annotations

from unittest import mock

import pytest

from stink_quoter.futures.inventory_mm import mid_source


@pytest.fixture(autouse=True)
def _clear_md_cache() -> None:
    mid_source.clear_md_cache()
    yield
    mid_source.clear_md_cache()


def test_resolve_mid_picows_default(monkeypatch) -> None:
    monkeypatch.delenv("STINK_MD_VIA_GATEWAY", raising=False)
    kraken = mock.Mock()
    kraken.tickers = mock.Mock(return_value={"PF_XBTUSD": mock.Mock(mid=50_000.0)})
    mid, src = mid_source.resolve_mid("PF_XBTUSD", kraken)
    assert mid == pytest.approx(50_000.0)
    assert src == "picows"


def test_resolve_mid_gateway_when_fresh(monkeypatch) -> None:
    monkeypatch.setenv("STINK_MD_VIA_GATEWAY", "1")
    monkeypatch.setenv("STINK_MD_FALLBACK_PICOWS", "1")
    import time

    mid_source._md_cache["PF_XBTUSD"] = (50_100.0, time.monotonic())
    kraken = mock.Mock()
    kraken.tickers = mock.Mock(return_value={"PF_XBTUSD": mock.Mock(mid=50_000.0)})
    mid, src = mid_source.resolve_mid("PF_XBTUSD", kraken)
    assert mid == pytest.approx(50_100.0)
    assert src == "gateway"
