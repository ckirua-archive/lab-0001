"""Tests for portfolio risk engine and smart order router."""

from __future__ import annotations

from typing import Any

import pytest

from stink_quoter.futures.portfolio.risk import (
    PortfolioRiskConfig,
    PortfolioRiskEngine,
    StrategySlot,
    classify_strategy,
)
from stink_quoter.futures.portfolio.router import OrderIntent, PairLock, SmartOrderRouter


class FakeFlex:
    def __init__(
        self,
        margin: dict[str, float] | None = None,
        positions: list[dict[str, Any]] | None = None,
    ) -> None:
        self._margin = margin or {"available_margin": 50.0, "balance": 100.0}
        self._positions = list(positions or [])

    def flex_margin(self) -> dict[str, float]:
        return dict(self._margin)

    def open_positions(self) -> list[dict[str, Any]]:
        return list(self._positions)


class FakeGateway:
    def __init__(self) -> None:
        self.orders: list[dict[str, Any]] = []
        self.cancels: list[dict[str, Any]] = []

    def send_order(self, **params: Any) -> dict[str, Any]:
        self.orders.append(dict(params))
        return {"result": "success", "sendStatus": {"order_id": f"oid{len(self.orders)}"}}

    def cancel_order(
        self, *, order_id: str | None = None, cli_ord_id: str | None = None
    ) -> dict[str, Any]:
        self.cancels.append({"order_id": order_id, "cli_ord_id": cli_ord_id})
        return {"result": "success"}

    def cancel_all_orders(self, symbol: str | None = None) -> dict[str, Any]:
        return {"result": "success", "symbol": symbol}


def test_classify_strategy_mvp_vs_stink() -> None:
    assert classify_strategy("PF_XBTUSD") == "mm"
    assert classify_strategy("PF_SOLUSD") == "stink"


def test_portfolio_risk_global_cap() -> None:
    client = FakeFlex(
        positions=[
            {"symbol": "PF_SOLUSD", "size": 1.0, "markPrice": 50.0},
        ]
    )
    cfg = PortfolioRiskConfig(
        max_portfolio_notional_usd=80.0,
        max_mm_notional_usd=30.0,
        max_stink_notional_usd=40.0,
    )
    eng = PortfolioRiskEngine(client, config=cfg)
    snap = eng.refresh()
    assert snap.portfolio_notional_usd == pytest.approx(50.0)
    assert snap.stink_notional_usd == pytest.approx(50.0)
    ok, _ = eng.check_intent("mm", "PF_ETHUSD", delta_notional_usd=20.0, snap=snap)
    assert ok
    ok2, reason2 = eng.check_intent("mm", "PF_ETHUSD", delta_notional_usd=35.0, snap=snap)
    assert not ok2
    assert reason2 == "global cap"


def test_pair_lock_stink_priority_on_mvp() -> None:
    lock = PairLock()
    owner = lock.owner_for_bar(
        "PF_XBTUSD", 1000, stink_has_position=True, stink_has_resting=False
    )
    assert owner == "stink"
    owner2 = lock.owner_for_bar(
        "PF_XBTUSD", 1000, stink_has_position=False, stink_has_resting=False
    )
    assert owner2 == "mm"


def test_router_dry_run_and_reject() -> None:
    gw = FakeGateway()
    client = FakeFlex(positions=[])
    cfg = PortfolioRiskConfig(max_portfolio_notional_usd=100.0, max_mm_notional_usd=50.0)
    risk = PortfolioRiskEngine(client, config=cfg)
    router = SmartOrderRouter(gw, risk, PairLock(), dry_run=True)
    intent = OrderIntent(
        strategy="mm",
        pair="PF_ETHUSD",
        side="buy",
        size=0.01,
        price=3000.0,
    )
    out = router.submit(intent)
    assert out["result"] == "dry_run"
    assert gw.orders == []

    # Over sleeve cap → reject even in dry_run path before submit
    big = OrderIntent(strategy="mm", pair="PF_ETHUSD", side="buy", size=0.02, price=3000.0)
    out2 = router.submit(big)
    assert out2["result"] == "error"
    assert out2["error"] == "mm sleeve cap"


def test_router_reduce_only_bypasses_sleeve_cap() -> None:
    gw = FakeGateway()
    client = FakeFlex(
        positions=[{"symbol": "PF_ZECUSD", "size": -0.07, "markPrice": 565.0}],
    )
    cfg = PortfolioRiskConfig(
        max_portfolio_notional_usd=80.0,
        max_stink_notional_usd=40.0,
    )
    risk = PortfolioRiskEngine(client, config=cfg)
    router = SmartOrderRouter(gw, risk, PairLock(), dry_run=False)
    exit_intent = OrderIntent(
        strategy="stink",
        pair="PF_ZECUSD",
        side="buy",
        size=0.07,
        price=565.0,
        order_type="mkt",
        post_only=False,
        reduce_only=True,
    )
    out = router.submit(exit_intent)
    assert out["result"] == "success"
    assert gw.orders and gw.orders[-1]["reduceOnly"] is True


def test_strategy_slot_pairs_restriction() -> None:
    slot = StrategySlot("mm", 20.0, pairs=frozenset({"PF_XBTUSD"}))
    assert slot.pairs is not None
    assert "PF_XBTUSD" in slot.pairs
