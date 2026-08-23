"""Unit tests for futures ClickHouse sink (no live network required)."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.futures.clickhouse import (
    clickhouse_enabled,
    enrich_trade_row,
    futures_flex_snapshot_rows,
    snapshot_to_tuple,
    spot_balance_snapshot_rows,
    trade_to_tuple,
)


def test_clickhouse_enabled_requires_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CLICKHOUSE_HOST", raising=False)
    monkeypatch.delenv("STINK_CLICKHOUSE", raising=False)
    assert clickhouse_enabled() is False


def test_clickhouse_kill_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLICKHOUSE_HOST", "127.0.0.1")
    monkeypatch.setenv("STINK_CLICKHOUSE", "0")
    assert clickhouse_enabled() is False
    monkeypatch.setenv("STINK_CLICKHOUSE", "1")
    assert clickhouse_enabled() is True


def test_enrich_and_tuple() -> None:
    row = enrich_trade_row(
        {
            "pair": "PF_ADAUSD",
            "side": "long",
            "entry_px": 0.2,
            "exit_px": 0.21,
            "size": 100.0,
            "entry_fee": 0.01,
            "exit_fee": 0.02,
            "funding_usd": -0.001,
            "gross_pnl": 1.0,
            "net_pnl": 0.969,
            "entry_order_id": "e1",
            "exit_order_id": "x1",
            "entry_ts": 1_786_192_312.089,
            "exit_ts": 1_786_192_806.443,
            "reason": "trail",
        }
    )
    assert row["src"] == "live"
    assert row["day_key"] == "2026-08-08"
    assert "entry_time" in row and row["entry_time"].endswith("Z")
    t = trade_to_tuple(row)
    assert t is not None
    assert t[1] == "PF_ADAUSD"
    assert t[2] == "long"
    assert t[-1] == "live"


def test_emit_trade_swallows_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLICKHOUSE_HOST", "127.0.0.1")
    monkeypatch.delenv("STINK_CLICKHOUSE", raising=False)
    from stink_quoter.futures import clickhouse as ch

    monkeypatch.setattr(ch, "_emitter", None)
    bad = MagicMock()
    bad.insert_trades.side_effect = RuntimeError("boom")
    with patch.object(ch, "get_emitter", return_value=bad):
        ch.emit_trade({"pair": "PF_X", "exit_ts": 1.0, "entry_px": 1, "exit_px": 1, "size": 1})
    bad.insert_trades.assert_called_once()


def test_append_trade_still_writes_jsonl_when_ch_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from stink_quoter.futures.live_broker import FuturesLiveBroker

    monkeypatch.setenv("CLICKHOUSE_HOST", "127.0.0.1")
    monkeypatch.delenv("STINK_CLICKHOUSE", raising=False)

    class Boom:
        def insert_trades(self, rows):  # noqa: ANN001
            raise RuntimeError("nope")

    import stink_quoter.futures.clickhouse as ch

    monkeypatch.setattr(ch, "get_emitter", lambda: Boom())
    monkeypatch.setattr(ch, "emit_trade", lambda row: (_ for _ in ()).throw(RuntimeError("nope")))
    eng = MagicMock()
    eng.state.day_key = ""
    eng.state.day_pnl = 0.0
    eng.state.realized_pnl = 0.0
    eng.state.open_positions = []
    eng.open_position_for.return_value = None
    broker = FuturesLiveBroker(
        client=MagicMock(),
        engine=eng,
        state_path=tmp_path / "state.json",
        trades_log=tmp_path / "trades.jsonl",
        dry_run=True,
    )
    broker._append_trade(
        {
            "pair": "PF_TEST",
            "side": "long",
            "entry_px": 1.0,
            "exit_px": 1.1,
            "size": 1.0,
            "gross_pnl": 0.1,
            "net_pnl": 0.1,
            "entry_ts": 1_786_192_312.0,
            "exit_ts": 1_786_192_806.0,
            "reason": "dry_trail",
            "entry_order_id": "e",
            "exit_order_id": "x",
        }
    )
    text = (tmp_path / "trades.jsonl").read_text()
    assert "PF_TEST" in text
    assert "dry" in text or "dry_trail" in text


def test_futures_flex_snapshot_rows() -> None:
    rows = futures_flex_snapshot_rows(
        {
            "available_margin": 80.0,
            "portfolio_value": 99.5,
            "balance_value": 100.0,
            "collateral_value": 100.0,
            "pnl": -0.5,
        },
        open_positions_count=1,
        open_orders_count=2,
        realized_pnl=-0.05,
        day_pnl=-0.07,
        ts=1_786_192_806.443,
    )
    assert len(rows) == 1
    r = rows[0]
    assert r["venue"] == "futures_flex"
    assert r["asset"] == ""
    assert r["portfolio_value"] == 99.5
    assert r["unrealized_pnl"] == -0.5
    assert r["open_positions_count"] == 1
    t = snapshot_to_tuple(r)
    assert t is not None
    assert t[1] == "futures_flex"
    assert t[3] == 99.5


def test_spot_balance_snapshot_rows() -> None:
    rows = spot_balance_snapshot_rows(
        {"USDC": 42.5, "XXBT": 0.001, "DUST": 0.0},
        open_orders_count=3,
        ts=1_786_192_806.443,
    )
    by_asset = {r["asset"]: r for r in rows}
    assert "" in by_asset
    assert by_asset[""]["portfolio_value"] == 42.5
    assert by_asset["USDC"]["amount"] == 42.5
    assert by_asset["USDC"]["usd_value"] == 42.5
    assert by_asset["XXBT"]["amount"] == 0.001
    assert by_asset["XXBT"]["usd_value"] is None
    assert "DUST" not in by_asset
