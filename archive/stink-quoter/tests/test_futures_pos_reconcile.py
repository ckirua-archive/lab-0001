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
    FuturesExecPolicy,
    FuturesLiveEngine,
    futures_live_params,
)
from stink_quoter.futures.rest import FutInstrumentMeta


class _FakeFutClient:
    def __init__(self) -> None:
        self._fills_ring: list[dict[str, Any]] = []
        self._cursor = 0
        self.open_orders_list: list[dict[str, Any]] = []
        self.open_positions_list: list[dict[str, Any]] = []
        self.send_calls: list[dict[str, Any]] = []
        self.cancel_calls: list[dict[str, Any]] = []
        self._oid_n = 0
        self.cancel_fail = False
        self.cancel_not_found = False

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
        self.cancel_calls.append(dict(kwargs))
        if self.cancel_fail:
            raise RuntimeError("cancel rejected")
        oid = kwargs.get("order_id")
        if self.cancel_not_found:
            return {
                "result": "success",
                "cancelStatus": {
                    "status": "notFound",
                    "order_id": oid,
                    "orderEvents": [],
                },
            }
        if oid:
            self.open_orders_list = [
                o for o in self.open_orders_list if str(o.get("order_id")) != str(oid)
            ]
        return {"result": "success", "cancelStatus": {"status": "cancelled"}}

    def cancel_all_orders(self) -> dict[str, Any]:
        return {"result": "ok"}

    def cancel_all_orders_after(self, timeout_s: int) -> dict[str, Any]:
        return {"result": "ok"}


def _broker(tmp_path: Path, pair: str = "PF_LINKUSD") -> tuple[_FakeFutClient, FuturesLiveEngine, FuturesLiveBroker]:
    client = _FakeFutClient()
    meta = {
        pair: FutInstrumentMeta(
            symbol=pair,
            tick_size=0.001,
            size_decimals=0,
            contract_size=1.0,
            initial_margin=0.01,
            tradeable=True,
        )
    }
    engine = FuturesLiveEngine(
        futures_live_params(equity_usd=100.0), [pair], mode="both", meta=meta
    )
    broker = FuturesLiveBroker(
        client,  # type: ignore[arg-type]
        engine,
        state_path=tmp_path / "state.json",
        trades_log=tmp_path / "trades.jsonl",
        dry_run=False,
    )
    return client, engine, broker


def _desired(
    pair: str = "PF_LINKUSD", *, size: float = 4.0, limit: float = 8.697
) -> FutDesiredOrder:
    return FutDesiredOrder(
        pair=pair,
        side="sell",
        depth=0.02,
        limit=limit,
        size=size,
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


def test_tracked_resting_entry_not_inventory_full_cancel(tmp_path: Path):
    """LINK case: tracked resting entry must not trigger inventory-full cancel."""
    client, engine, broker = _broker(tmp_path)
    client.open_orders_list = []
    client.open_positions_list = []

    broker.reconcile_entries([_desired()])
    assert len(client.send_calls) == 1
    oid = client.send_calls[0]["order_id"]
    mo = broker.state.open_entries[oid]

    # Exchange book shows the same resting entry (max_positions=1 occupancy loop).
    client.open_orders_list = [
        {
            "order_id": oid,
            "symbol": "PF_LINKUSD",
            "side": "sell",
            "size": mo.size,
            "limitPrice": mo.price,
            "cliOrdId": mo.cli_ord_id,
        }
    ]
    broker.detect_fills()
    assert "PF_LINKUSD" in broker._exchange_order_pairs
    assert broker._inventory_full() is True
    assert broker._inventory_full(exclude_tracked_entry_pairs=True) is False

    broker.reconcile_entries([_desired()])
    assert client.cancel_calls == []
    assert oid in broker.state.open_entries
    assert len(client.send_calls) == 1


def test_would_not_reduce_clears_ghost_position(tmp_path: Path):
    """Exchange flat + local ghost must not spam reduce-only exit retries."""
    from stink_quoter.live.market import TickerSnap

    client, engine, broker = _broker(tmp_path)
    engine.exec_policy = FuturesExecPolicy(
        min_rearm_gap_s=600.0,
        same_side_rearm_s=900.0,
        rearm_cooldown_s_after_trail=120.0,
    )
    pos = engine.register_fill(
        "PF_LINKUSD",
        side="short",
        fill_px=8.697,
        size=4.0,
        depth=0.02,
        entry_order_id="ghost-e1",
        now=time.time() - 120.0,
    )
    pos.pending_exit_reason = "trail"
    tick = TickerSnap(
        pair="PF_LINKUSD",
        bid=8.50,
        ask=8.52,
        last=8.51,
        mid=8.51,
        ts=time.time(),
    )

    def _reject_reduce(**kwargs: Any) -> dict[str, Any]:
        client._oid_n += 1
        oid = f"oid-{client._oid_n}"
        client.send_calls.append(dict(kwargs, order_id=oid))
        return {
            "result": "success",
            "sendStatus": {
                "status": "wouldNotReducePosition",
                "order_id": oid,
                "cliOrdId": kwargs.get("cliOrdId", ""),
                "orderEvents": [],
            },
        }

    with mock.patch.object(client, "send_order", side_effect=_reject_reduce):
        broker.execute_exits([pos], {"PF_LINKUSD": tick})

    assert pos.open is False
    assert pos.size == 0.0
    assert len(client.send_calls) == 1
    # XRP bug: ghost clear must stamp rearm clocks or same-side reopens immediately.
    assert engine.state.last_exit_ts.get("PF_LINKUSD") is not None
    assert engine.state.last_exit_side.get("PF_LINKUSD") == "short"
    assert "trail" in str(engine.state.last_exit_reason.get("PF_LINKUSD") or "").lower()
    assert engine.state.last_trail_exit_ts.get("PF_LINKUSD") is not None
    assert engine.pair_rearm_blocked("PF_LINKUSD", now=time.time()) is True
    assert (
        engine.entry_rearm_block_reason("PF_LINKUSD", side="sell", now=time.time() + 601.0)
        == "same_side_rearm"
    )


def test_stale_exchange_entry_cancelled_when_signal_rotates(tmp_path: Path):
    """HYPE→SOL: untracked exchange resting on old pair must be cancelled."""
    client = _FakeFutClient()
    meta = {
        "PF_HYPEUSD": FutInstrumentMeta(
            symbol="PF_HYPEUSD",
            tick_size=0.001,
            size_decimals=1,
            contract_size=1.0,
            initial_margin=0.01,
            tradeable=True,
        ),
        "PF_SOLUSD": FutInstrumentMeta(
            symbol="PF_SOLUSD",
            tick_size=0.01,
            size_decimals=1,
            contract_size=1.0,
            initial_margin=0.01,
            tradeable=True,
        ),
    }
    engine = FuturesLiveEngine(
        futures_live_params(equity_usd=100.0),
        ["PF_HYPEUSD", "PF_SOLUSD"],
        mode="both",
        meta=meta,
    )
    broker = FuturesLiveBroker(
        client,  # type: ignore[arg-type]
        engine,
        state_path=tmp_path / "state.json",
        trades_log=tmp_path / "trades.jsonl",
        dry_run=False,
    )
    client.open_orders_list = [
        {
            "order_id": "stale-hype",
            "symbol": "PF_HYPEUSD",
            "side": "sell",
            "size": 0.6,
            "limitPrice": 59.926,
            "cliOrdId": "skf0000000001",
        }
    ]
    client.open_positions_list = []
    broker.detect_fills()

    sol = FutDesiredOrder(
        pair="PF_SOLUSD",
        side="sell",
        depth=0.02,
        limit=79.01,
        size=0.5,
        ref=78.0,
        risk_usd=35.0,
        sizing="risk",
        mid=78.1,
    )
    broker.reconcile_entries([sol])

    assert client.cancel_calls == [{"order_id": "stale-hype", "cli_ord_id": "skf0000000001"}]
    assert len(client.send_calls) == 1
    assert client.send_calls[0]["symbol"] == "PF_SOLUSD"
    assert "PF_SOLUSD" in broker.resting_summary()[0]


def test_mm_resting_does_not_block_stink_on_other_pair(tmp_path: Path):
    """MM HYPE quote must not occupy stink inventory slot for SOL signal."""
    client = _FakeFutClient()
    meta = {
        "PF_HYPEUSD": FutInstrumentMeta(
            symbol="PF_HYPEUSD",
            tick_size=0.001,
            size_decimals=1,
            contract_size=1.0,
            initial_margin=0.01,
            tradeable=True,
        ),
        "PF_SOLUSD": FutInstrumentMeta(
            symbol="PF_SOLUSD",
            tick_size=0.01,
            size_decimals=1,
            contract_size=1.0,
            initial_margin=0.01,
            tradeable=True,
        ),
    }
    engine = FuturesLiveEngine(
        futures_live_params(equity_usd=100.0),
        ["PF_HYPEUSD", "PF_SOLUSD"],
        mode="both",
        meta=meta,
    )
    broker = FuturesLiveBroker(
        client,  # type: ignore[arg-type]
        engine,
        state_path=tmp_path / "state.json",
        trades_log=tmp_path / "trades.jsonl",
        dry_run=False,
    )
    client.open_orders_list = [
        {
            "order_id": "mm-hype",
            "symbol": "PF_HYPEUSD",
            "side": "sell",
            "size": 0.1,
            "limitPrice": 59.273,
            "cliOrdId": "skmm_HYPEUSD_s_123",
        }
    ]
    client.open_positions_list = []
    broker.detect_fills()
    assert broker.resting_summary() == []

    sol = FutDesiredOrder(
        pair="PF_SOLUSD",
        side="buy",
        depth=0.02,
        limit=77.51,
        size=0.45,
        ref=78.0,
        risk_usd=35.0,
        sizing="risk",
        mid=78.1,
    )
    broker.reconcile_entries([sol])

    assert client.cancel_calls == []
    assert len(client.send_calls) == 1
    assert client.send_calls[0]["symbol"] == "PF_SOLUSD"


def test_stale_cancel_all_wrong_pair_in_one_cycle(tmp_path: Path):
    """Signal rotation cancels every stale stink clip in one reconcile pass."""
    client = _FakeFutClient()
    meta = {
        "PF_HYPEUSD": FutInstrumentMeta(
            symbol="PF_HYPEUSD",
            tick_size=0.001,
            size_decimals=1,
            contract_size=1.0,
            initial_margin=0.01,
            tradeable=True,
        ),
        "PF_SOLUSD": FutInstrumentMeta(
            symbol="PF_SOLUSD",
            tick_size=0.01,
            size_decimals=1,
            contract_size=1.0,
            initial_margin=0.01,
            tradeable=True,
        ),
    }
    engine = FuturesLiveEngine(
        futures_live_params(equity_usd=100.0),
        ["PF_HYPEUSD", "PF_SOLUSD"],
        mode="both",
        meta=meta,
    )
    broker = FuturesLiveBroker(
        client,  # type: ignore[arg-type]
        engine,
        state_path=tmp_path / "state.json",
        trades_log=tmp_path / "trades.jsonl",
        dry_run=False,
    )
    client.open_orders_list = [
        {
            "order_id": "stale-1",
            "symbol": "PF_HYPEUSD",
            "side": "sell",
            "size": 0.6,
            "limitPrice": 59.273,
            "cliOrdId": "skf0000000001",
        },
        {
            "order_id": "stale-2",
            "symbol": "PF_HYPEUSD",
            "side": "sell",
            "size": 0.6,
            "limitPrice": 59.289,
            "cliOrdId": "skf0000000002",
        },
    ]
    broker.detect_fills()

    sol = FutDesiredOrder(
        pair="PF_SOLUSD",
        side="buy",
        depth=0.02,
        limit=77.51,
        size=0.45,
        ref=78.0,
        risk_usd=35.0,
        sizing="risk",
        mid=78.1,
    )
    broker.reconcile_entries([sol])

    cancelled = {c["order_id"] for c in client.cancel_calls}
    assert cancelled == {"stale-1", "stale-2"}
    assert len(client.send_calls) == 1
    assert client.send_calls[0]["symbol"] == "PF_SOLUSD"


def test_max_resting_orders_blocks_place_at_cap(tmp_path: Path, monkeypatch):
    """At cap, reconcile does not place another stink entry (config gate only)."""
    monkeypatch.setenv("STINK_FUTURES_MAX_RESTING_ORDERS", "1")
    client, engine, broker = _broker(tmp_path, pair="PF_SOLUSD")
    client.open_orders_list = [
        {
            "order_id": "dup-old",
            "symbol": "PF_SOLUSD",
            "side": "buy",
            "size": 0.45,
            "limitPrice": 77.40,
            "cliOrdId": "skf0000000001",
            "timestamp": 100.0,
        },
    ]
    broker.detect_fills()
    desired = FutDesiredOrder(
        pair="PF_SOLUSD",
        side="buy",
        depth=0.02,
        limit=77.51,
        size=0.45,
        ref=78.0,
        risk_usd=35.0,
        sizing="risk",
        mid=78.1,
    )
    broker.reconcile_entries([desired])

    assert client.cancel_calls == []
    assert client.send_calls == []
    assert len(broker._resting_entries()) == 1


def test_resting_summary_marks_untracked_exchange_orders(tmp_path: Path):
    client, engine, broker = _broker(tmp_path)
    client.open_orders_list = [
        {
            "order_id": "ex-only",
            "symbol": "PF_LINKUSD",
            "side": "sell",
            "limitPrice": 8.697,
        }
    ]
    broker.detect_fills()
    assert broker.resting_summary() == ["sell:PF_LINKUSD@8.697*"]


def test_pair_rearm_blocked_after_any_exit(tmp_path: Path):
    """Cooldown blocks re-arm after trail *and* after sl/timeout exits."""
    pair = "PF_LINKUSD"
    engine = FuturesLiveEngine(
        futures_live_params(equity_usd=100.0),
        [pair],
        mode="both",
        exec_policy=FuturesExecPolicy(
            rearm_cooldown_s_after_trail=120.0,
            min_rearm_gap_s=120.0,
        ),
    )
    now = 1_000_000.0
    pos = engine.register_fill(
        pair,
        side="short",
        fill_px=8.697,
        size=4.0,
        depth=0.02,
        entry_order_id="e1",
        now=now - 60.0,
    )
    engine.close_position(pos, 8.50, "trail", now=now)
    assert engine.state.last_exit_ts.get(pair) == now
    assert engine.state.last_trail_exit_ts.get(pair) == now
    assert engine.state.last_exit_pair == pair
    assert engine.state.last_exit_side.get(pair) == "short"
    assert engine.state.last_exit_reason.get(pair) == "trail"
    assert engine.pair_rearm_blocked(pair, now=now + 30.0) is True
    assert engine.pair_rearm_blocked(pair, now=now + 121.0) is False

    engine2 = FuturesLiveEngine(
        futures_live_params(equity_usd=100.0),
        [pair],
        mode="both",
        exec_policy=FuturesExecPolicy(
            rearm_cooldown_s_after_trail=120.0,
            min_rearm_gap_s=120.0,
        ),
    )
    pos2 = engine2.register_fill(
        pair,
        side="short",
        fill_px=8.697,
        size=4.0,
        depth=0.02,
        entry_order_id="e2",
        now=now,
    )
    engine2.close_position(pos2, 8.90, "sl", now=now + 10.0)
    assert pair not in engine2.state.last_trail_exit_ts
    assert engine2.state.last_exit_side.get(pair) == "short"
    assert engine2.state.last_exit_reason.get(pair) == "sl"
    assert engine2.pair_rearm_blocked(pair, now=now + 11.0) is True
    assert engine2.pair_rearm_blocked(pair, now=now + 131.0) is False


def test_same_side_rearm_after_trail_blocks_same_direction(tmp_path: Path):
    """Trail exit → same side blocked for same_side_rearm_s; opposite allowed after gap."""
    pair = "PF_XRPUSD"
    engine = FuturesLiveEngine(
        futures_live_params(equity_usd=100.0),
        [pair],
        mode="both",
        exec_policy=FuturesExecPolicy(
            min_rearm_gap_s=600.0,
            same_side_rearm_s=900.0,
            rearm_cooldown_s_after_trail=120.0,
        ),
    )
    now = 2_000_000.0
    pos = engine.register_fill(
        pair,
        side="short",
        fill_px=1.1848,
        size=16.0,
        depth=0.02,
        entry_order_id="xrp1",
        now=now - 66.0,
    )
    engine.close_position(pos, 1.1835, "trail", now=now)
    assert engine.state.last_exit_side[pair] == "short"
    assert engine.state.last_exit_reason[pair] == "trail"

    # Within min gap: any side blocked.
    assert engine.pair_rearm_blocked(pair, now=now + 60.0) is True
    assert (
        engine.entry_rearm_block_reason(pair, side="sell", now=now + 60.0)
        == "rearm_cooldown"
    )

    # After min gap, before same-side window: same short blocked, long ok.
    t_mid = now + 601.0
    assert engine.pair_rearm_blocked(pair, now=t_mid) is False
    assert engine.same_side_rearm_blocked(pair, side="short", now=t_mid) is True
    assert engine.same_side_rearm_blocked(pair, side="long", now=t_mid) is False
    assert (
        engine.entry_rearm_block_reason(pair, side="sell", now=t_mid) == "same_side_rearm"
    )
    assert engine.entry_rearm_block_reason(pair, side="buy", now=t_mid) is None

    # After same-side window: both ok.
    t_clear = now + 901.0
    assert engine.same_side_rearm_blocked(pair, side="short", now=t_clear) is False
    assert engine.entry_rearm_block_reason(pair, side="sell", now=t_clear) is None


def test_same_side_rearm_legacy_trail_clock_blocks_both(tmp_path: Path):
    """Pre-persist trail clock without side/reason still blocks same-dir reopen."""
    pair = "PF_XRPUSD"
    engine = FuturesLiveEngine(
        futures_live_params(equity_usd=100.0),
        [pair],
        mode="both",
        exec_policy=FuturesExecPolicy(min_rearm_gap_s=600.0, same_side_rearm_s=900.0),
    )
    now = 4_000_000.0
    engine.state.last_trail_exit_ts[pair] = now
    engine.state.last_exit_ts[pair] = now
    # No last_exit_side / last_exit_reason — legacy file.
    t = now + 700.0
    assert engine.same_side_rearm_blocked(pair, side="short", now=t) is True
    assert engine.same_side_rearm_blocked(pair, side="long", now=t) is True
    assert engine.entry_rearm_block_reason(pair, side="sell", now=t) == "same_side_rearm"


def test_same_side_rearm_persists_across_broker_restart(tmp_path: Path):
    """last_exit_side / reason / ts survive persist → load."""
    pair = "PF_XRPUSD"
    state_path = tmp_path / "state.json"
    engine = FuturesLiveEngine(
        futures_live_params(equity_usd=100.0),
        [pair],
        mode="both",
        exec_policy=FuturesExecPolicy(
            min_rearm_gap_s=600.0,
            same_side_rearm_s=900.0,
        ),
    )
    client = _FakeFutClient()
    broker = FuturesLiveBroker(
        client,
        engine,
        state_path=state_path,
        dry_run=True,
        deadman_s=0,
    )
    now = 3_000_000.0
    pos = engine.register_fill(
        pair,
        side="short",
        fill_px=1.1851,
        size=33.0,
        depth=0.02,
        now=now - 30.0,
    )
    engine.close_position(pos, 1.1840, "trail", now=now)
    broker.persist()

    engine2 = FuturesLiveEngine(
        futures_live_params(equity_usd=100.0),
        [pair],
        mode="both",
        exec_policy=FuturesExecPolicy(
            min_rearm_gap_s=600.0,
            same_side_rearm_s=900.0,
        ),
    )
    FuturesLiveBroker(
        _FakeFutClient(),
        engine2,
        state_path=state_path,
        dry_run=True,
        deadman_s=0,
    )
    assert engine2.state.last_exit_ts.get(pair) == now
    assert engine2.state.last_exit_side.get(pair) == "short"
    assert engine2.state.last_exit_reason.get(pair) == "trail"
    assert (
        engine2.entry_rearm_block_reason(pair, side="sell", now=now + 700.0)
        == "same_side_rearm"
    )


def test_place_path_skips_same_side_rearm_after_trail(tmp_path: Path, caplog):
    """reconcile_entries place path must honor entry_rearm_block_reason."""
    import logging

    client, engine, broker = _broker(tmp_path, pair="PF_XRPUSD")
    engine.exec_policy = FuturesExecPolicy(
        min_rearm_gap_s=10.0,
        same_side_rearm_s=900.0,
    )
    now = time.time()
    engine.stamp_exit_rearm("PF_XRPUSD", side="short", reason="trail", now=now - 30.0)
    # min gap cleared (10s), same-side window still active
    desired = [
        FutDesiredOrder(
            pair="PF_XRPUSD",
            side="sell",
            depth=0.02,
            limit=1.1851,
            size=33.0,
            ref=1.18,
            risk_usd=1.0,
            sizing="test",
            mid=1.181,
            placement="fixed_depth",
        )
    ]
    with caplog.at_level(logging.INFO):
        broker.reconcile_entries(desired)
    assert client.send_calls == []
    assert not broker.state.open_entries
    assert any(
        "skip entry pair=PF_XRPUSD reason=same_side_rearm" in r.message for r in caplog.records
    )


def test_maker_exit_before_market_fallback(tmp_path: Path):
    """Resting post-only limit must precede market reduce-only fallback."""
    from stink_quoter.live.market import TickerSnap

    client, engine, broker = _broker(tmp_path, pair="PF_XBTUSD")
    broker.exit_mkt_fallback_s = 0.05
    pos = engine.register_fill(
        "PF_XBTUSD",
        side="long",
        fill_px=50000.0,
        size=0.01,
        depth=0.02,
        now=time.time() - 120.0,
    )
    pos.pending_exit_reason = "trail"
    tick = TickerSnap(
        pair="PF_XBTUSD",
        bid=50100.0,
        ask=50102.0,
        last=50101.0,
        mid=50101.0,
        ts=time.time(),
    )
    broker.execute_exits([pos], {"PF_XBTUSD": tick})
    assert len(client.send_calls) == 1
    assert client.send_calls[0]["orderType"] == "lmt"
    assert client.send_calls[0].get("postOnly") == "true"
    assert pos.exit_maker_oid
    pos.exit_maker_deadline = time.time() - 1.0
    broker.advance_exit_orders({"PF_XBTUSD": tick})
    assert len(client.send_calls) == 2
    assert client.send_calls[1]["orderType"] == "mkt"


def test_min_hold_blocks_immediate_trail_exit(tmp_path: Path):
    """Trail must not fire until min_hold_s elapsed after fill."""
    from stink_quoter.live.market import TickerSnap

    pair = "PF_HYPEUSD"
    params = futures_live_params(equity_usd=100.0).with_updates(
        exit_min_gross_bps=0.0,
        exit_trail_activate_bps=12.0,
        exit_trail_bps=6.0,
    )
    engine = FuturesLiveEngine(
        params,
        [pair],
        mode="both",
        exec_policy=FuturesExecPolicy(min_hold_s=45.0, exit_trail_arm_delay_s=0.0),
    )
    fill_ts = 1_000_000.0
    pos = engine.register_fill(
        pair,
        side="short",
        fill_px=68.453,
        size=0.1,
        depth=0.02,
        now=fill_ts,
    )
    tick = TickerSnap(
        pair=pair,
        mid=67.83,
        bid=67.80,
        ask=67.86,
        last=67.83,
        ts=fill_ts + 1.0,
    )
    due_early = engine.check_exits({pair: tick}, now=fill_ts + 1.0)
    assert due_early == []
    # First eval after min_hold may arm trail; same-poll guard defers fire one cycle.
    due_arm = engine.check_exits({pair: tick}, now=fill_ts + 46.0)
    assert due_arm == []
    assert pos.exit_book is not None and pos.exit_book.trail_armed
    due_late = engine.check_exits({pair: tick}, now=fill_ts + 47.0)
    assert len(due_late) == 1
    assert due_late[0] is pos


def test_trail_min_armed_s_blocks_engine_exit(tmp_path: Path):
    """Engine must not trail-exit until trail has been armed for trail_min_armed_s."""
    from stink_quoter.live.market import TickerSnap

    pair = "PF_XRPUSD"
    params = futures_live_params(equity_usd=100.0).with_updates(
        exit_min_gross_bps=0.0,
        exit_trail_activate_bps=12.0,
        exit_trail_bps=6.0,
    )
    engine = FuturesLiveEngine(
        params,
        [pair],
        mode="both",
        exec_policy=FuturesExecPolicy(
            min_hold_s=0.0,
            exit_trail_arm_delay_s=0.0,
            trail_min_armed_s=60.0,
        ),
    )
    fill_ts = 1_000_000.0
    pos = engine.register_fill(
        pair,
        side="short",
        fill_px=1.1851,
        size=33.0,
        depth=0.02,
        now=fill_ts,
    )
    # Favorable trough already past activate; ask through trail stop.
    tick = TickerSnap(
        pair=pair,
        mid=1.1830,
        bid=1.1825,
        ask=1.1845,
        last=1.1830,
        ts=fill_ts + 1.0,
    )
    due_arm = engine.check_exits({pair: tick}, now=fill_ts + 1.0)
    assert due_arm == []
    assert pos.exit_book is not None and pos.exit_book.trail_armed
    due_early = engine.check_exits({pair: tick}, now=fill_ts + 30.0)
    assert due_early == []
    due_late = engine.check_exits({pair: tick}, now=fill_ts + 61.0)
    assert len(due_late) == 1 and due_late[0] is pos


def test_futures_live_params_exit_min_gross_wired():
    p = futures_live_params(equity_usd=100.0)
    assert p.exit_min_gross_bps == 18.0
    assert p.exit_trail_activate_bps == 20.0
    assert p.exit_trail_bps == 10.0
    assert p.placement_mode == "poc_or_lvn"


def test_reconcile_cancels_on_size_drift(tmp_path: Path):
    """Resting size 222 with desired 111 triggers cancel, no duplicate place."""
    client, engine, broker = _broker(tmp_path, pair="PF_ADAUSD")
    oid = "full-size-oid"
    broker.state.open_entries[oid] = ManagedFutOrder(
        order_id=oid,
        cli_ord_id="skf0000000002",
        pair="PF_ADAUSD",
        side="sell",
        price=0.45,
        size=222.0,
        arm_ts=time.time() - 10,
        depth=0.02,
    )
    client.open_orders_list = [
        {
            "order_id": oid,
            "symbol": "PF_ADAUSD",
            "side": "sell",
            "size": 222.0,
            "limitPrice": 0.45,
        }
    ]
    broker._cached_orders = list(client.open_orders_list)
    broker._exchange_order_pairs = {"PF_ADAUSD"}

    broker.reconcile_entries([_desired(pair="PF_ADAUSD", size=111.0, limit=0.45)])

    assert len(client.cancel_calls) == 1
    assert client.cancel_calls[0]["order_id"] == oid
    assert client.cancel_calls[0]["cli_ord_id"] == "skf0000000002"
    assert oid not in broker.state.open_entries
    assert len(client.send_calls) == 1
    assert client.send_calls[0]["size"] == 111.0


def test_cancel_entry_retains_tracking_on_failure(tmp_path: Path):
    """Failed cancel keeps ManagedFutOrder in open_entries."""
    client, engine, broker = _broker(tmp_path)
    oid = "fail-cancel-oid"
    broker.state.open_entries[oid] = ManagedFutOrder(
        order_id=oid,
        cli_ord_id="skf0000000003",
        pair="PF_LINKUSD",
        side="sell",
        price=8.697,
        size=4.0,
        arm_ts=time.time() - 10,
        depth=0.02,
    )
    client.cancel_fail = True

    broker._cancel_entry(oid)

    assert oid in broker.state.open_entries
    assert len(client.cancel_calls) == 1
    assert client.cancel_calls[0]["cli_ord_id"] == "skf0000000003"


def test_exchange_sync_skips_during_flat_confirm(tmp_path: Path):
    """Post-exit flat confirm must not re-adopt exchange positions (HYPE churn)."""
    client, engine, broker = _broker(tmp_path)
    client.open_positions_list = [
        {"symbol": "PF_LINKUSD", "side": "short", "size": 4.0, "price": 8.697}
    ]
    broker._awaiting_flat_confirm["PF_LINKUSD"] = time.time()

    broker.detect_fills()

    assert engine.open_position_for("PF_LINKUSD") is None


def test_exchange_sync_skips_during_rearm_gap(tmp_path: Path):
    client, engine, broker = _broker(tmp_path)
    engine.exec_policy = FuturesExecPolicy(min_rearm_gap_s=300.0)
    engine.state.last_exit_ts["PF_LINKUSD"] = time.time() - 30.0
    client.open_positions_list = [
        {"symbol": "PF_LINKUSD", "side": "short", "size": 4.0, "price": 8.697}
    ]

    broker.detect_fills()

    assert engine.open_position_for("PF_LINKUSD") is None


def test_stale_target_pair_orphan_cancelled_when_price_drift(tmp_path: Path):
    """Untracked stink clip on desired pair with wrong limit is cancelled."""
    client, engine, broker = _broker(tmp_path)
    client.open_orders_list = [
        {
            "order_id": "stale-hype",
            "symbol": "PF_LINKUSD",
            "side": "sell",
            "size": 4.0,
            "limitPrice": 6.0,
            "cliOrdId": "skf0000000009",
        }
    ]
    client.open_positions_list = []
    broker._cached_orders = list(client.open_orders_list)

    broker.reconcile_entries([_desired(limit=8.697)])

    assert len(client.cancel_calls) == 1
    assert client.cancel_calls[0]["order_id"] == "stale-hype"


def test_cancel_orphan_notfound_suppresses_spam(tmp_path: Path):
    """REST notFound + lingering WS row must not cancel every poll (ZEC/XRP ghosts)."""
    client, engine, broker = _broker(tmp_path, pair="PF_ZECUSD")
    ghost = {
        "order_id": "a28adff2-ghost",
        "symbol": "PF_ZECUSD",
        "side": "sell",
        "size": 0.05,
        "filled": 0.02,
        "limitPrice": 565.16,
        "cliOrdId": "skf7173462040",
    }
    client.open_orders_list = [dict(ghost)]
    client.cancel_not_found = True
    broker._cached_orders = [dict(ghost)]

    broker.reconcile_entries([])
    assert len(client.cancel_calls) == 1
    assert "a28adff2-ghost" in broker._ws_ghost_oids

    # WS still lists the ghost — next cycles must not spam cancel.
    broker._cached_orders = [dict(ghost)]
    broker.reconcile_entries([])
    broker.reconcile_entries([])
    assert len(client.cancel_calls) == 1

    # Filtered poll drops ghost from local book.
    orders, _ = broker._poll_exchange_book()
    assert orders == []
    assert broker._cached_orders == []
