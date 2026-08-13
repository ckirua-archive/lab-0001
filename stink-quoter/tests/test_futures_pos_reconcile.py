"""Regression: WS fill + lagging exchange positions must not phantom-clear / double-stack."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.futures.live_broker import FuturesLiveBroker, ManagedFutOrder
from stink_quoter.futures.live_engine import (
    FutDesiredOrder,
    FuturesLiveEngine,
    futures_live_params,
)


class _FakeFutClient:
    def __init__(self) -> None:
        self._fills_ring: list[dict[str, Any]] = []
        self._cursor = 0
        self.open_orders_list: list[dict[str, Any]] = []
        self.open_positions_list: list[dict[str, Any]] = []
        self.send_calls: list[dict[str, Any]] = []
        self._oid_n = 0

    def fills_since(self, cursor: int | None = None) -> dict[str, Any]:
        cur = int(cursor or 0)
        fills = [f for f in self._fills_ring if int(f.get("seq") or 0) > cur]
        new_cur = max((int(f["seq"]) for f in self._fills_ring), default=cur)
        return {"cursor": new_cur, "fills": list(fills)}

    def push_ws_fill(self, fill: dict[str, Any]) -> None:
        self._cursor += 1
        row = dict(fill)
        row["seq"] = self._cursor
        self._fills_ring.append(row)

    def private_ws_status(self) -> dict[str, Any]:
        return {"connect_count": 1, "healthy": True}

    def open_orders(self) -> list[dict[str, Any]]:
        return list(self.open_orders_list)

    def open_positions(self) -> list[dict[str, Any]]:
        return list(self.open_positions_list)

    def send_order(self, **kwargs: Any) -> dict[str, Any]:
        self._oid_n += 1
        oid = f"oid-{self._oid_n}"
        self.send_calls.append(dict(kwargs, order_id=oid))
        return {"sendStatus": {"status": "placed", "order_id": oid}}

    def cancel_order(self, **kwargs: Any) -> dict[str, Any]:
        return {"result": "ok"}

    def cancel_all_orders(self) -> dict[str, Any]:
        return {"result": "ok"}

    def cancel_all_orders_after(self, timeout_s: int) -> dict[str, Any]:
        return {"result": "ok"}


def _broker(tmp_path: Path, pair: str = "PF_LINKUSD") -> tuple[_FakeFutClient, FuturesLiveEngine, FuturesLiveBroker]:
    client = _FakeFutClient()
    engine = FuturesLiveEngine(futures_live_params(equity_usd=100.0), [pair], mode="both")
    broker = FuturesLiveBroker(
        client,  # type: ignore[arg-type]
        engine,
        state_path=tmp_path / "state.json",
        trades_log=tmp_path / "trades.jsonl",
        dry_run=False,
    )
    return client, engine, broker


def _desired(pair: str = "PF_LINKUSD") -> FutDesiredOrder:
    return FutDesiredOrder(
        pair=pair,
        side="sell",
        depth=0.02,
        limit=8.697,
        size=4.0,
        ref=8.52,
        risk_usd=35.0,
        sizing="risk",
        mid=8.68,
    )


def test_lagging_exchange_pos_does_not_clear_fresh_fill(tmp_path: Path):
    """LINK case: WS fill then empty positions snapshot must keep local pos."""
    client, engine, broker = _broker(tmp_path)
    oid = "a279cdf5"
    broker.state.open_entries[oid] = ManagedFutOrder(
        order_id=oid,
        cli_ord_id="skf0000000001",
        pair="PF_LINKUSD",
        side="sell",
        price=8.697,
        size=4.0,
        arm_ts=time.time() - 5,
        depth=0.02,
    )
    # Fill arrives via private WS...
    client.push_ws_fill(
        {
            "fill_id": "f1",
            "order_id": oid,
            "cliOrdId": "skf0000000001",
            "price": 8.697,
            "qty": 4.0,
            "side": "sell",
            "fill_type": "maker",
            "fee_paid": 0.01,
        }
    )
    # ...but open_positions snapshot still lags (empty) — the race.
    client.open_orders_list = []
    client.open_positions_list = []

    broker.detect_fills()

    pos = engine.open_position_for("PF_LINKUSD")
    assert pos is not None
    assert pos.open is True
    assert pos.size == 4.0
    assert oid not in broker.state.open_entries

    # Same-cycle re-arm must be blocked (inventory full via local pos).
    broker.reconcile_entries([_desired()])
    assert client.send_calls == []
    assert broker.state.open_entries == {}


def test_exchange_pos_blocks_rearm_even_if_local_empty(tmp_path: Path):
    """max_pos against exchange: local cleared / empty but exchange still short."""
    client, engine, broker = _broker(tmp_path)
    assert engine.open_position_for("PF_LINKUSD") is None
    client.open_positions_list = [
        {"symbol": "PF_LINKUSD", "side": "short", "size": 8.0, "price": 8.697}
    ]
    broker.detect_fills()
    # Sync should adopt exchange inventory.
    pos = engine.open_position_for("PF_LINKUSD")
    assert pos is not None
    assert abs(pos.size - 8.0) < 1e-9

    # Even if we force-clear local, exchange occupancy still blocks place.
    pos.open = False
    pos.size = 0.0
    broker._exchange_pos_syms = {"PF_LINKUSD"}
    broker.reconcile_entries([_desired()])
    assert client.send_calls == []


def test_stale_clear_only_after_grace_and_misses(tmp_path: Path):
    client, engine, broker = _broker(tmp_path)
    broker.pos_confirm_grace_s = 0.05
    broker.stale_clear_miss_cycles = 2
    pos = engine.register_fill(
        "PF_LINKUSD",
        side="short",
        fill_px=8.697,
        size=4.0,
        depth=0.02,
        entry_order_id="old-oid",
        now=time.time() - 1.0,  # past grace
    )
    assert pos.open is True
    client.open_orders_list = []
    client.open_positions_list = []

    broker.detect_fills()
    assert engine.open_position_for("PF_LINKUSD") is not None  # miss 1/2

    broker.detect_fills()
    assert engine.open_position_for("PF_LINKUSD") is None  # cleared after 2 misses


def test_flat_confirm_blocks_rearm_until_exchange_flat(tmp_path: Path):
    client, engine, broker = _broker(tmp_path)
    pos = engine.register_fill(
        "PF_LINKUSD",
        side="short",
        fill_px=8.697,
        size=4.0,
        depth=0.02,
        entry_order_id="e1",
    )
    broker._awaiting_flat_confirm["PF_LINKUSD"] = time.time()
    broker._exchange_pos_syms = {"PF_LINKUSD"}
    pos.open = False
    pos.size = 0.0

    broker.reconcile_entries([_desired()])
    assert client.send_calls == []

    # Exchange flat → drop block and allow place.
    broker._exchange_pos_syms = set()
    broker._awaiting_flat_confirm.clear()
    with mock.patch.object(
        client,
        "send_order",
        wraps=client.send_order,
    ):
        broker.reconcile_entries([_desired()])
    assert len(client.send_calls) == 1


def test_fresh_entry_not_cleared_when_ws_book_lags(tmp_path: Path):
    """HYPE case: REST place then empty WS open_orders must not re-place/stack."""
    client, engine, broker = _broker(tmp_path)
    broker.entry_gone_grace_s = 45.0
    client.open_orders_list = []
    client.open_positions_list = []

    broker.reconcile_entries([_desired()])
    assert len(client.send_calls) == 1
    oid = client.send_calls[0]["order_id"]
    assert oid in broker.state.open_entries

    # Stale/empty WS book on next poll — hold local entry.
    broker.detect_fills()
    assert oid in broker.state.open_entries

    # Still armed → must not stack a second clip.
    broker.reconcile_entries([_desired()])
    assert len(client.send_calls) == 1


def test_exchange_open_order_blocks_rearm(tmp_path: Path):
    """Orphan resting order on exchange occupies the inventory slot."""
    client, engine, broker = _broker(tmp_path)
    client.open_orders_list = [
        {"order_id": "orphan-1", "symbol": "PF_LINKUSD", "side": "sell", "size": 4.0}
    ]
    client.open_positions_list = []
    broker.detect_fills()
    assert "PF_LINKUSD" in broker._exchange_order_pairs
    broker.reconcile_entries([_desired()])
    assert client.send_calls == []
