"""Tests for portfolio flex_margin TTL cache (A2 router burst path)."""

from __future__ import annotations

import time
from typing import Any

import pytest

from stink_quoter.futures.portfolio.risk import PortfolioRiskConfig, PortfolioRiskEngine


class CountingFlex:
    def __init__(self) -> None:
        self.flex_calls = 0
        self.pos_calls = 0

    def flex_margin(self) -> dict[str, float]:
        self.flex_calls += 1
        return {"available_margin": 50.0, "balance": 100.0}

    def open_positions(self) -> list[dict[str, Any]]:
        self.pos_calls += 1
        return [{"symbol": "PF_XBTUSD", "size": 0.001, "markPrice": 50000.0}]


def test_flex_margin_cached_within_ttl() -> None:
    client = CountingFlex()
    eng = PortfolioRiskEngine(
        client,
        config=PortfolioRiskConfig(max_portfolio_notional_usd=200.0, max_mm_notional_usd=50.0),
    )
    eng._flex_cache_ttl_s = 2.0
    eng.refresh()
    eng.refresh()
    assert client.flex_calls == 1
    assert client.pos_calls == 2


def test_flex_margin_refreshed_after_ttl() -> None:
    client = CountingFlex()
    eng = PortfolioRiskEngine(client)
    eng._flex_cache_ttl_s = 0.05
    eng.refresh()
    time.sleep(0.06)
    eng.refresh()
    assert client.flex_calls == 2
