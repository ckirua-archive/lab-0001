"""Unit tests for Deribit MM ClickHouse sink (no live network required)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deribit_mm.clickhouse import (
    account_snapshot_row,
    clickhouse_enabled,
    enrich_fill_row,
    fill_to_tuple,
    fills_from_notify_events,
    fills_from_size_delta,
    heartbeat_to_tuple,
    snapshot_to_tuple,
)
from deribit_mm.strategy.pnl import snapshot_from_account


def test_clickhouse_enabled_requires_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CLICKHOUSE_HOST", raising=False)
    monkeypatch.delenv("DERIBIT_MM_CLICKHOUSE", raising=False)
    assert clickhouse_enabled() is False


def test_clickhouse_kill_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLICKHOUSE_HOST", "127.0.0.1")
    monkeypatch.setenv("DERIBIT_MM_CLICKHOUSE", "0")
    assert clickhouse_enabled() is False
    monkeypatch.setenv("DERIBIT_MM_CLICKHOUSE", "1")
    assert clickhouse_enabled() is True


def test_fill_tuple_and_size_delta() -> None:
    row = enrich_fill_row(
        {
            "instrument_name": "BTC-PERPETUAL",
            "direction": "buy",
            "price": 65000.0,
            "amount": 10.0,
            "fee": 1e-8,
            "trade_id": "t1",
            "order_id": "o1",
            "timestamp": 1_787_000_000_000,
            "liquidity": "M",
        }
    )
    assert row["instrument"] == "BTC-PERPETUAL"
    assert row["side"] == "buy"
    t = fill_to_tuple(row)
    assert t is not None
    assert t[1] == "BTC-PERPETUAL"
    assert t[2] == "buy"

    deltas = fills_from_size_delta(
        {"BTC-PERPETUAL": 0.0},
        {"BTC-PERPETUAL": 0.0001},
        fee_est_per_btc=0.00015,
        trade_id_hint="hint1",
    )
    assert len(deltas) == 1
    assert deltas[0]["side"] == "buy"
    assert abs(deltas[0]["amount_btc"] - 0.0001) < 1e-12


def test_notify_fill_events() -> None:
    rows = fills_from_notify_events(
        [{"kind": "fill", "hint": "tid-9", "ts_ns": 1_787_000_000_000_000_000}]
    )
    assert len(rows) == 1
    assert rows[0]["trade_id"] == "tid-9"


def test_snapshot_from_pnl() -> None:
    snap = snapshot_from_account(
        {"equity": 0.001, "session_upl": 1e-5, "available_funds": 0.0009},
        [],
        equity_btc_init=0.00095,
        fees_est_btc=1e-7,
        day_key="2026-08-20",
        day_open_equity_btc=0.00098,
        daily_pnl_btc=0.00002,
    )
    row = account_snapshot_row(snap)
    t = snapshot_to_tuple(row)
    assert t is not None
    assert abs(t[3] - 0.001) < 1e-12  # equity
    assert abs(t[8] - 5e-5) < 1e-12  # session_pnl
    assert abs(float(t[-4]) - 0.00002) < 1e-12  # daily_pnl
    assert abs(float(t[-3]) - 0.00098) < 1e-12  # day_open_equity
    assert t[-2] == "2026-08-20"
    assert t[-1] == "live"

def test_heartbeat_tuple() -> None:
    t = heartbeat_to_tuple(
        {
            "ts": 1_787_000_000.0,
            "impl": "cpp",
            "component": "mm",
            "ok": True,
            "connected": 1,
            "authed": 0,
            "src": "smoke",
        }
    )
    assert t is not None
    assert t[1] == "cpp"
    assert t[3] == 1


def test_emit_fill_swallows_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLICKHOUSE_HOST", "127.0.0.1")
    monkeypatch.delenv("DERIBIT_MM_CLICKHOUSE", raising=False)
    from deribit_mm import clickhouse as ch

    monkeypatch.setattr(ch, "_emitter", None)
    bad = MagicMock()
    bad.insert_fills.side_effect = RuntimeError("boom")
    with patch.object(ch, "get_emitter", return_value=bad):
        ch.emit_fill({"instrument": "X", "ts": 1.0, "trade_id": "t"})
    bad.insert_fills.assert_called_once()
