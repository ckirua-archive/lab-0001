"""SmartOrderRouter + PairLock — stink/MM collision safety."""

from __future__ import annotations

import time
from typing import Any

import pytest

from stink_quoter.futures.portfolio.config import portfolio_router_enabled, stink_state_from_file
from stink_quoter.futures.portfolio.risk import PortfolioRiskConfig, PortfolioRiskEngine
from stink_quoter.futures.portfolio.router import OrderIntent, PairLock, SmartOrderRouter


class _FakeFlex:
    def flex_margin(self) -> dict[str, float]:
        return {"available_margin": 500.0, "balance": 500.0}

    def open_positions(self) -> list[dict[str, Any]]:
        return []


class _FakeGateway:
    def __init__(self) -> None:
        self.orders: list[dict[str, Any]] = []
        self.canceled: list[tuple[str | None, str | None]] = []

    def send_order(self, **params: Any) -> dict[str, Any]:
        self.orders.append(params)
        return {"sendStatus": {"status": "placed", "order_id": f"oid-{len(self.orders)}"}}

    def cancel_order(
        self, *, order_id: str | None = None, cli_ord_id: str | None = None
    ) -> dict[str, Any]:
        self.canceled.append((order_id, cli_ord_id))
        return {"cancelStatus": "cancelled"}

    def cancel_all_orders(self, symbol: str | None = None) -> dict[str, Any]:
        return {"cancelStatus": "all_cancelled", "symbol": symbol}


def test_pair_lock_stink_priority_on_resting() -> None:
    lock = PairLock(stink_priority=True)
    stink_busy = lambda _p: (False, True)  # noqa: E731
    owner = lock.owner_for_bar(
        "PF_XBTUSD",
        bar_ts=1_700_000_000,
        stink_has_position=False,
        stink_has_resting=True,
    )
    assert owner == "stink"
    assert not lock.claim("mm", "PF_XBTUSD", 1_700_000_000, stink_state=stink_busy)
    assert lock.claim("stink", "PF_XBTUSD", 1_700_000_000, stink_state=stink_busy)


def test_router_rejects_mm_when_stink_owns_pair() -> None:
    gw = _FakeGateway()
    risk = PortfolioRiskEngine(_FakeFlex(), config=PortfolioRiskConfig())
    stink_state = lambda _p: (True, False)  # noqa: E731
    router = SmartOrderRouter(
        gw,
        risk,
        PairLock(),
        stink_state=stink_state,
        dry_run=False,
    )
    intent = OrderIntent(
        strategy="mm",
        pair="PF_XBTUSD",
        side="buy",
        size=0.001,
        price=50_000.0,
    )
    out = router.submit(intent, bar_ts=1_700_000_060)
    assert out.get("error") == "pair_lock"
    assert router.stats["rejected"] == 1
    assert len(gw.orders) == 0


def test_router_accepts_stink_intent_without_bar_ts() -> None:
    gw = _FakeGateway()
    risk = PortfolioRiskEngine(
        _FakeFlex(),
        config=PortfolioRiskConfig(max_stink_notional_usd=100.0, max_portfolio_notional_usd=200.0),
    )
    router = SmartOrderRouter(gw, risk, PairLock(), dry_run=False)
    intent = OrderIntent(
        strategy="stink",
        pair="PF_XBTUSD",
        side="buy",
        size=0.001,
        price=50_000.0,
        cli_ord_id="skf123456789012",
    )
    out = router.submit(intent, bar_ts=None, marks={"PF_XBTUSD": 50_000.0})
    assert "error" not in out
    assert router.stats["submitted"] == 1
    assert len(gw.orders) == 1
    assert gw.orders[0]["symbol"] == "PF_XBTUSD"


def test_portfolio_router_enabled_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STINK_PORTFOLIO_ROUTER", raising=False)
    monkeypatch.delenv("STINK_MM_LIVE", raising=False)
    assert portfolio_router_enabled() is False

    monkeypatch.setenv("STINK_MM_LIVE", "1")
    assert portfolio_router_enabled() is True

    monkeypatch.setenv("STINK_PORTFOLIO_ROUTER", "0")
    assert portfolio_router_enabled() is False

    monkeypatch.setenv("STINK_PORTFOLIO_ROUTER", "1")
    monkeypatch.delenv("STINK_MM_LIVE", raising=False)
    assert portfolio_router_enabled() is True


def test_stink_state_from_file(tmp_path) -> None:
    p = tmp_path / "stink_futures_live_state.json"
    p.write_text(
        '{"open_positions":[{"pair":"PF_ETHUSD"}],"open_entries":[{"pair":"PF_XBTUSD"}]}'
    )
    fn = stink_state_from_file(p)
    assert fn("PF_ETHUSD") == (True, False)
    assert fn("PF_XBTUSD") == (False, True)
    assert fn("PF_SOLUSD") == (False, False)


def test_stink_state_from_file_rearm_cooldown(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("STINK_FUTURES_MIN_REARM_GAP_S", "180")
    p = tmp_path / "stink_futures_live_state.json"
    p.write_text(
        f'{{"last_exit_ts":{{"PF_HYPEUSD":{time.time() - 30.0}}}}}'
    )
    fn = stink_state_from_file(p)
    assert fn("PF_HYPEUSD") == (True, False)
    assert fn("PF_ETHUSD") == (False, False)
