"""Unit tests: exit fee resolve from synthetic fills + approx_timeout."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.futures.live_broker import (
    EXIT_FEE_WAIT_CYCLES,
    FuturesLiveBroker,
    funding_usd_from_account_log,
)
from stink_quoter.futures.exit_profit import ExitProfitPolicy
from stink_quoter.futures.live_engine import FuturesLiveEngine, futures_live_params
from stink_quoter.live.market import TickerSnap


class _FakeFutClient:
    def __init__(self) -> None:
        self._fills_ring: list[dict[str, Any]] = []
        self._cursor = 0
        self._rest_fills: list[dict[str, Any]] = []
        self._account_logs: list[dict[str, Any]] = []
        self._connect_count = 1
        self.open_orders_list: list[dict[str, Any]] = []
        self.open_positions_list: list[dict[str, Any]] = []
        self.send_resp: dict[str, Any] = {}
        self.send_calls: list[dict[str, Any]] = []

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

    def fills(self, last_fill_time: str | None = None) -> list[dict[str, Any]]:
        return list(self._rest_fills)

    def account_log_since(self, cursor: int | None = None) -> dict[str, Any]:
        return {"cursor": 0, "logs": list(self._account_logs)}

    def private_ws_status(self) -> dict[str, Any]:
        return {"connect_count": self._connect_count, "healthy": True}

    def open_orders(self) -> list[dict[str, Any]]:
        return list(self.open_orders_list)

    def open_positions(self) -> list[dict[str, Any]]:
        return list(self.open_positions_list)

    def send_order(self, **kwargs: Any) -> dict[str, Any]:
        self.send_calls.append(dict(kwargs))
        return dict(self.send_resp)

    def cancel_order(self, **kwargs: Any) -> dict[str, Any]:
        return {"result": "ok"}

    def cancel_all_orders(self) -> dict[str, Any]:
        return {"result": "ok"}

    def cancel_all_orders_after(self, timeout_s: int) -> dict[str, Any]:
        return {"result": "ok"}


def _engine() -> FuturesLiveEngine:
    return FuturesLiveEngine(futures_live_params(equity_usd=100.0), ["PF_XBTUSD"], mode="both")


def _ticker(px: float = 50000.0) -> dict[str, TickerSnap]:
    return {
        "PF_XBTUSD": TickerSnap(
            pair="PF_XBTUSD", bid=px - 1, ask=px + 1, last=px, mid=px, ts=1.0
        )
    }


def test_exit_fee_resolve_from_ws_fill(tmp_path: Path):
    client = _FakeFutClient()
    engine = _engine()
    broker = FuturesLiveBroker(
        client,  # type: ignore[arg-type]
        engine,
        state_path=tmp_path / "state.json",
        trades_log=tmp_path / "trades.jsonl",
        dry_run=False,
    )
    pos = engine.register_fill(
        "PF_XBTUSD",
        side="long",
        fill_px=49000.0,
        size=0.01,
        depth=0.02,
        entry_fee=0.02,
        entry_fill_type="maker",
    )
    pos.pending_exit_reason = "trail"
    client.send_resp = {
        "sendStatus": {
            "status": "placed",
            "order_id": "exit-oid-1",
        }
    }
    broker.execute_exits([pos], _ticker(50100.0))
    assert pos.open is True
    assert client.send_calls[-1]["orderType"] == "lmt"
    assert "exit-oid-1" in broker._pending_exits

    client.push_ws_fill(
        {
            "fill_id": "xf1",
            "order_id": "exit-oid-1",
            "cliOrdId": pos.exit_cli_ord_id,
            "price": 50100.0,
            "qty": 0.01,
            "side": "sell",
            "fill_type": "taker",
            "fee_paid": 0.07,
        }
    )
    broker.detect_fills()
    assert pos.open is False
    assert pos.exit_fee == pytest.approx(0.07)
    assert broker._pending_exits == {}
    line = (tmp_path / "trades.jsonl").read_text().strip().splitlines()[-1]
    assert '"fee_source":"exchange_fees"' in line or '"fee_source": "exchange_fees"' in line


def test_exit_fee_approx_timeout(tmp_path: Path):
    client = _FakeFutClient()
    engine = _engine()
    broker = FuturesLiveBroker(
        client,  # type: ignore[arg-type]
        engine,
        state_path=tmp_path / "state.json",
        trades_log=tmp_path / "trades.jsonl",
        dry_run=False,
    )
    pos = engine.register_fill(
        "PF_XBTUSD",
        side="long",
        fill_px=49000.0,
        size=0.01,
        depth=0.02,
        entry_fee=0.02,
    )
    pos.pending_exit_reason = "timeout"
    client.send_resp = {
        "sendStatus": {
            "status": "placed",
            "order_id": "exit-oid-2",
        }
    }
    broker.execute_exits([pos], _ticker())
    assert pos.open is True
    pos.exit_maker_deadline = time.time() - 1.0
    client.send_resp = {
        "sendStatus": {
            "status": "filled",
            "order_id": "exit-oid-2-mkt",
            "orderEvents": [{"type": "EXECUTION", "price": 50000.0}],
        }
    }
    broker.advance_exit_orders(_ticker())

    # No fee in WS or REST — wait out cycles.
    for _ in range(EXIT_FEE_WAIT_CYCLES):
        broker.detect_fills()
    assert pos.open is False
    assert broker._pending_exits == {}
    line = (tmp_path / "trades.jsonl").read_text().strip().splitlines()[-1]
    assert "approx_timeout" in line


def test_exit_fee_rest_lookup(tmp_path: Path):
    client = _FakeFutClient()
    engine = _engine()
    broker = FuturesLiveBroker(
        client,  # type: ignore[arg-type]
        engine,
        state_path=tmp_path / "state.json",
        trades_log=tmp_path / "trades.jsonl",
        dry_run=False,
    )
    pos = engine.register_fill(
        "PF_XBTUSD",
        side="short",
        fill_px=51000.0,
        size=0.01,
        depth=0.02,
        entry_fee=0.03,
    )
    pos.pending_exit_reason = "trail"
    client.send_resp = {
        "sendStatus": {
            "status": "placed",
            "order_id": "exit-oid-3",
        }
    }
    broker.execute_exits([pos], _ticker(50500.0))
    pos.exit_maker_deadline = time.time() - 1.0
    client.send_resp = {
        "sendStatus": {
            "status": "filled",
            "order_id": "exit-oid-3-mkt",
            "orderEvents": [{"type": "EXECUTION", "price": 50500.0}],
        }
    }
    broker.advance_exit_orders(_ticker())
    client._rest_fills = [
        {
            "fill_id": "r1",
            "order_id": "exit-oid-3-mkt",
            "price": 50500.0,
            "size": 0.01,
            "side": "buy",
            "fillType": "taker",
            "fee_paid": 0.09,
        }
    ]
    # Cycle 1: no REST yet (REST_AFTER=2)
    broker.detect_fills()
    assert pos.open is True
    # Cycle 2: REST lookup fires
    broker.detect_fills()
    assert pos.open is False
    assert pos.exit_fee == pytest.approx(0.09)


def test_funding_from_account_log():
    logs = [
        {
            "ts": 1000.0,
            "asset": "xbt",
            "symbol": "xbt",
            "info": "funding rate change",
            "realized_funding": -0.0015,
        },
        {
            "ts": 1005.0,
            "asset": "eth",
            "info": "funding rate change",
            "realized_funding": 9.0,
        },
        {
            "ts": 50.0,
            "asset": "xbt",
            "info": "funding rate change",
            "realized_funding": -99.0,
        },
    ]
    fund = funding_usd_from_account_log(logs, "PF_XBTUSD", t0=999.0, t1=1010.0)
    assert fund == pytest.approx(-0.0015)


def test_check_exits_skips_pending_exit_order():
    engine = _engine()
    pos = engine.register_fill(
        "PF_XBTUSD", side="long", fill_px=49000.0, size=0.01, depth=0.02
    )
    pos.exit_ts = 0.0  # timed out
    pos.exit_order_id = "pending"
    due = engine.check_exits(_ticker(), now=time.time())
    assert due == []


def test_close_position_includes_arm_telemetry():
    engine = _engine()
    arm = 1_700_000_000.0
    fill_ts = arm + 12.5
    pos = engine.register_fill(
        "PF_XBTUSD",
        side="long",
        fill_px=49000.0,
        size=0.01,
        depth=0.02,
        now=fill_ts,
        arm_ts=arm,
        limit_px=48900.0,
        mid_at_arm=50000.0,
        depth_at_arm=0.022,
        entry_fee=0.02,
        entry_fill_type="maker",
    )
    pos.exit_arm_ts = fill_ts + 100.0
    pos.exit_mid_at_arm = 50100.0
    row = engine.close_position(pos, 50100.0, "trail", now=fill_ts + 100.5)
    assert row["arm_ts"] == pytest.approx(arm)
    assert row["limit_px"] == pytest.approx(48900.0)
    assert row["mid_at_arm"] == pytest.approx(50000.0)
    assert row["depth_at_arm"] == pytest.approx(0.022)
    assert row["time_to_fill_s"] == pytest.approx(12.5)
    assert row["exit_arm_ts"] == pytest.approx(fill_ts + 100.0)
    assert row["exit_mid_at_arm"] == pytest.approx(50100.0)
    assert row["exit_time_to_fill_s"] == pytest.approx(0.5)


def test_arm_telemetry_persisted_across_reload(tmp_path: Path):
    client = _FakeFutClient()
    engine = _engine()
    state_path = tmp_path / "state.json"
    broker = FuturesLiveBroker(
        client,  # type: ignore[arg-type]
        engine,
        state_path=state_path,
        trades_log=tmp_path / "trades.jsonl",
        dry_run=True,
    )
    arm = 1_700_000_100.0
    engine.register_fill(
        "PF_XBTUSD",
        side="long",
        fill_px=49000.0,
        size=0.01,
        depth=0.02,
        now=arm + 5.0,
        arm_ts=arm,
        limit_px=48800.0,
        mid_at_arm=49900.0,
        depth_at_arm=0.025,
    )
    broker.persist()

    engine2 = _engine()
    broker2 = FuturesLiveBroker(
        client,  # type: ignore[arg-type]
        engine2,
        state_path=state_path,
        trades_log=tmp_path / "trades2.jsonl",
        dry_run=True,
    )
    pos = engine2.open_position_for("PF_XBTUSD")
    assert pos is not None
    assert pos.arm_ts == pytest.approx(arm)
    assert pos.limit_px == pytest.approx(48800.0)
    assert pos.mid_at_arm == pytest.approx(49900.0)
    assert pos.depth_at_arm == pytest.approx(0.025)
    row = engine2.close_position(pos, 50000.0, "dry_trail", now=arm + 60.0)
    assert row["time_to_fill_s"] == pytest.approx(5.0)
    assert row["limit_px"] == pytest.approx(48800.0)


def test_fee_assumptions_persisted_across_reload(tmp_path: Path):
    client = _FakeFutClient()
    state_path = tmp_path / "state.json"
    policy = ExitProfitPolicy()
    engine = FuturesLiveEngine(
        futures_live_params(equity_usd=100.0),
        ["PF_XBTUSD"],
        exit_profit_policy=policy,
    )
    broker = FuturesLiveBroker(
        client,  # type: ignore[arg-type]
        engine,
        state_path=state_path,
        trades_log=tmp_path / "trades.jsonl",
        dry_run=True,
    )
    engine.register_fill(
        "PF_XBTUSD",
        side="long",
        fill_px=50000.0,
        size=0.01,
        depth=0.02,
        entry_fill_type="maker",
    )
    broker.persist()

    engine2 = FuturesLiveEngine(
        futures_live_params(equity_usd=100.0),
        ["PF_XBTUSD"],
        exit_profit_policy=policy,
    )
    FuturesLiveBroker(
        client,  # type: ignore[arg-type]
        engine2,
        state_path=state_path,
        trades_log=tmp_path / "trades2.jsonl",
        dry_run=True,
    )
    pos = engine2.open_position_for("PF_XBTUSD")
    assert pos is not None
    assert pos.entry_fee_bps_assumed == pytest.approx(2.0)
    assert pos.expected_exit_fee_bps == pytest.approx(5.0)
