"""Tests for inventory MM local position ledger (A2 hot path)."""

from __future__ import annotations

import time
from typing import Any
from unittest import mock

import pytest

from stink_quoter.futures.inventory_mm.broker import InventoryMmBroker, PositionLedger
from stink_quoter.futures.inventory_mm.engine import InventoryMmEngine
from stink_quoter.futures.inventory_mm.signals import InventorySignalEngine
from stink_quoter.futures.rest import FutInstrumentMeta


def _meta() -> dict[str, FutInstrumentMeta]:
    return {
        "PF_XBTUSD": FutInstrumentMeta(
            symbol="PF_XBTUSD",
            tick_size=0.5,
            size_decimals=4,
            contract_size=1.0,
            initial_margin=0.01,
            tradeable=True,
        )
    }


class FakeMmClient:
    def __init__(self) -> None:
        self.fills_ring: list[dict[str, Any]] = []
        self.positions: list[dict[str, Any]] = []
        self.open_positions_calls = 0
        self.fills_since_calls = 0
        self._cursor = 0

    def fills_since(self, cursor: int | None = None) -> dict[str, Any]:
        self.fills_since_calls += 1
        cur = int(cursor or 0)
        fills = [f for f in self.fills_ring if int(f.get("seq") or 0) > cur]
        new_cur = max((int(f["seq"]) for f in self.fills_ring), default=cur)
        return {"cursor": new_cur, "fills": list(fills)}

    def push_fill(self, fill: dict[str, Any]) -> None:
        self._cursor += 1
        row = dict(fill)
        row["seq"] = self._cursor
        self.fills_ring.append(row)

    def open_positions(self) -> list[dict[str, Any]]:
        self.open_positions_calls += 1
        return list(self.positions)


def _broker(client: FakeMmClient, *, reconcile_min_s: float = 300.0) -> InventoryMmBroker:
    sig = InventorySignalEngine(pairs=["PF_XBTUSD"])
    engine = InventoryMmEngine(["PF_XBTUSD"], _meta(), signal_engine=sig, pair_cap_usd=10.0)
    router = mock.Mock()
    router.submit = mock.Mock(return_value={"result": "dry_run"})
    router.cancel_order = mock.Mock(return_value={"result": "ok"})
    return InventoryMmBroker(
        client=client,
        engine=engine,
        router=router,
        dry_run=True,
        position_reconcile_min_s=reconcile_min_s,
    )


def test_apply_fill_wake_updates_ledger() -> None:
    client = FakeMmClient()
    broker = _broker(client)
    client.push_fill(
        {
            "symbol": "PF_XBTUSD",
            "side": "buy",
            "qty": 0.001,
            "price": 50000.0,
            "cliOrdId": "skmm_XBTUSD_b_1",
        }
    )
    n = broker.apply_fill_wake()
    assert n == 1
    assert broker._ledger.sizes["PF_XBTUSD"] == pytest.approx(0.001)
    assert broker.engine._state["PF_XBTUSD"].inv_size == pytest.approx(0.001)
    assert client.fills_since_calls == 1
    assert client.open_positions_calls == 0


def test_sync_positions_skipped_within_reconcile_window() -> None:
    client = FakeMmClient()
    broker = _broker(client, reconcile_min_s=60.0)
    broker._ledger.last_reconcile_mono = time.monotonic()
    broker.sync_positions()
    assert client.open_positions_calls == 0


def test_sync_positions_on_wake_skips_rest_after_fill_ledger() -> None:
    client = FakeMmClient()
    broker = _broker(client, reconcile_min_s=60.0)
    broker._ledger.last_reconcile_mono = time.monotonic()
    client.push_fill({"symbol": "PF_XBTUSD", "side": "buy", "qty": 0.002, "price": 50000.0})
    broker.sync_positions_on_wake("fill")
    assert client.fills_since_calls == 1
    assert client.open_positions_calls == 0
    assert broker._ledger.sizes["PF_XBTUSD"] == pytest.approx(0.002)


def test_sync_positions_force_bypasses_interval() -> None:
    client = FakeMmClient()
    client.positions = [{"symbol": "PF_XBTUSD", "size": 0.005, "markPrice": 51000.0}]
    broker = _broker(client, reconcile_min_s=60.0)
    broker._ledger.last_reconcile_mono = time.monotonic()
    broker.sync_positions(force=True)
    assert client.open_positions_calls == 1
    assert broker._ledger.sizes["PF_XBTUSD"] == pytest.approx(0.005)


def test_position_ledger_dataclass_defaults() -> None:
    ledger = PositionLedger()
    assert ledger.sizes == {}
    assert ledger.fills_cursor == 0
