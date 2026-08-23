"""Phase 2a: tick-aware dirty skip in ``_reconcile_side``."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

from deribit_mm.runner import MarketMakerRunner, layer_within_tick, requote_tick_eps
from deribit_mm.strategy.engine import QuoteLayer


def test_requote_tick_eps_default(monkeypatch):
    monkeypatch.delenv("DERIBIT_MM_REQUOTE_TICK_EPS", raising=False)
    assert requote_tick_eps() == 1.0


def test_requote_tick_eps_env(monkeypatch):
    monkeypatch.setenv("DERIBIT_MM_REQUOTE_TICK_EPS", "2.5")
    assert requote_tick_eps() == 2.5


def test_layer_within_tick_skip_sub_tick():
    # tick=0.5, eps=1.0 → skip if |Δpx| < 0.5
    assert layer_within_tick(
        opx=100.0,
        oamt=10.0,
        price=100.4,  # 0.4 < 0.5
        amount=10.0,
        tick=0.5,
        contract_size=10.0,
        tick_eps=1.0,
    )


def test_layer_within_tick_edit_when_moved_one_tick():
    assert not layer_within_tick(
        opx=100.0,
        oamt=10.0,
        price=100.5,  # exactly 1 tick — not strictly less
        amount=10.0,
        tick=0.5,
        contract_size=10.0,
        tick_eps=1.0,
    )


def test_layer_within_tick_amount_change_forces_edit():
    assert not layer_within_tick(
        opx=100.0,
        oamt=10.0,
        price=100.0,
        amount=20.0,  # one full contract step away
        tick=0.5,
        contract_size=10.0,
        tick_eps=1.0,
    )


def test_layer_within_tick_eps_two_allows_wider_skip():
    assert layer_within_tick(
        opx=100.0,
        oamt=10.0,
        price=100.5,  # 1 tick; eps=2 → threshold 1.0
        amount=10.0,
        tick=0.5,
        contract_size=10.0,
        tick_eps=2.0,
    )


def _runner_with_gw() -> tuple[MarketMakerRunner, MagicMock]:
    gw = MagicMock()
    gw.edit = MagicMock(return_value={"dry_run": True})
    gw.buy = MagicMock(return_value={"dry_run": True})
    gw.sell = MagicMock(return_value={"dry_run": True})
    gw.cancel = MagicMock(return_value={"dry_run": True})
    return MarketMakerRunner(gateway=gw), gw


def test_reconcile_skips_edit_within_tick():
    runner, gw = _runner_with_gw()
    desired = [QuoteLayer("buy", 100.25, 10.0, 0)]  # 0.25 < 0.5 tick
    resting: list[dict[str, Any]] = [
        {"order_id": "oid-1", "price": 100.0, "amount": 10.0, "direction": "buy"}
    ]
    runner._reconcile_side(
        name="BTC-PERPETUAL",
        side="buy",
        desired=desired,
        resting=resting,
        tick=0.5,
        contract_size=10.0,
    )
    gw.edit.assert_not_called()
    gw.buy.assert_not_called()
    gw.cancel.assert_not_called()


def test_reconcile_edits_when_price_moved_one_tick():
    runner, gw = _runner_with_gw()
    desired = [QuoteLayer("buy", 99.5, 10.0, 0)]  # exactly 1 tick below
    resting: list[dict[str, Any]] = [
        {"order_id": "oid-2", "price": 100.0, "amount": 10.0, "direction": "buy"}
    ]
    runner._reconcile_side(
        name="BTC-PERPETUAL",
        side="buy",
        desired=desired,
        resting=resting,
        tick=0.5,
        contract_size=10.0,
    )
    gw.edit.assert_called_once_with(order_id="oid-2", amount=10.0, price=99.5)
    gw.buy.assert_not_called()


def test_apply_intent_threads_tick_from_caller(monkeypatch):
    """Poll path passes instrument meta tick into reconcile via _apply_intent."""
    monkeypatch.delenv("DERIBIT_MM_REQUOTE_TICK_EPS", raising=False)
    runner, gw = _runner_with_gw()
    gw.open_orders = MagicMock(
        return_value=[
            {
                "order_id": "oid-3",
                "price": 100.0,
                "amount": 10.0,
                "direction": "buy",
            }
        ]
    )
    intent = SimpleNamespace(
        instrument_name="BTC-PERPETUAL",
        bids=[QuoteLayer("buy", 100.1, 10.0, 0)],  # < 0.5 tick
        asks=[],
        cancel_all=False,
        cancel_instrument=False,
        no_trade=False,
        flatten_required=False,
        mid=100.0,
        reason="ok",
    )
    runner._apply_intent(intent, tick=0.5, contract_size=10.0)
    gw.edit.assert_not_called()
