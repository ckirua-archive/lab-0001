"""SharedRiskGate OE coordinator tests (flock budget-epoch)."""

from __future__ import annotations

from pathlib import Path

import pytest

from kraken_mm.strategy.shared_risk import SharedRiskAggregator, SharedRiskConfig
from kraken_mm.strategy.shared_risk_runtime import (
    SharedRiskGate,
    caps_from_soft_tier,
    orders_to_exposure,
    shared_risk_enabled,
)


def test_shared_risk_enabled_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KRAKEN_MM_SHARED_RISK", raising=False)
    assert not shared_risk_enabled()
    monkeypatch.setenv("KRAKEN_MM_SHARED_RISK", "1")
    assert shared_risk_enabled()


def test_caps_from_soft_tier_eth_room_at_500() -> None:
    cfg = caps_from_soft_tier(500.0, btc_mid=77_000.0, eth_mid=2_400.0)
    assert cfg.enabled
    assert cfg.underlying_caps_usd["ETH"] > 100.0
    assert cfg.gross_cap_usd >= 200.0


def test_orders_to_exposure_skips_zero_and_excluded() -> None:
    rows = [
        {"symbol": "PF_XBTUSD", "side": "buy", "qty": 0.0, "order_id": "a"},
        {"symbol": "PF_XBTUSD", "side": "buy", "qty": 0.0001, "order_id": "b"},
        {
            "symbol": "PF_ETHUSD",
            "side": "sell",
            "size": 0.002,
            "orderId": "c",
            "reduceOnly": True,
        },
    ]
    out = orders_to_exposure(rows, exclude_order_id="b")
    assert len(out) == 1
    assert out[0].symbol == "PF_ETHUSD"
    assert out[0].reduce_only is True


def test_gate_epoch_bumps_on_permit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KRAKEN_MM_SHARED_RISK_STATE", str(tmp_path / "state.json"))
    monkeypatch.setenv("KRAKEN_MM_SHARED_RISK_EPOCH", str(tmp_path / "epoch.json"))
    monkeypatch.setenv("KRAKEN_MM_SHARED_RISK_LOCK", str(tmp_path / "lock"))
    gate = SharedRiskGate(unit="test-btc")
    marks = {"XBT": 77_000.0, "ETH": 2_400.0, "PF_XBTUSD": 77_000.0, "PF_ETHUSD": 2_400.0}
    tickers = {"PF_XBTUSD": {"mid": 77_000.0}, "PF_ETHUSD": {"mid": 2_400.0}}
    margin = {"portfolio_value": 500.0, "available_margin": 450.0}
    snap = gate.refresh(
        positions=[],
        open_orders=[],
        tickers=tickers,
        margin=margin,
        connected=True,
        last_mids=marks,
    )
    assert snap.decision is not None
    assert snap.decision.mode == "normal"
    ok, reason, _ = gate.permits(
        symbol="PF_XBTUSD",
        side="buy",
        size=0.0001,
        reduce_only=False,
        positions={},
        open_orders=[],
        tickers=tickers,
        margin=margin,
        connected=True,
        last_mids=marks,
    )
    assert ok, reason
    assert gate.last is not None
    assert gate.last.epoch >= 1


def test_single_underlying_not_concentration_soft() -> None:
    """BTC-only sleeve must not soft-latch solely on concentration=1."""
    cfg = SharedRiskConfig(
        enabled=True,
        gross_cap_usd=500.0,
        correlated_delta_cap_usd=400.0,
        underlying_caps_usd={"XBT": 300.0, "ETH": 200.0},
        min_available_margin_usd=10.0,
        min_liquidation_headroom_usd=10.0,
    )
    agg = SharedRiskAggregator(cfg)
    now = 1_000.0
    decision = agg.evaluate(
        positions={"PF_XBTUSD": 0.0005},
        marks={"XBT": 77_000.0, "ETH": 2_400.0, "PF_XBTUSD": 77_000.0},
        equity_usd=500.0,
        available_margin_usd=450.0,
        open_orders=(),
        now=now,
        market_ts={"XBT": now, "ETH": now},
        account_ts=now,
        connected=True,
    )
    assert decision.mode == "normal"
    assert "concentration" not in decision.reasons
