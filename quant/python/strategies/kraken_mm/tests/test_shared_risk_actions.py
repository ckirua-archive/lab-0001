"""Runner actions for shared_risk soft/hard, gap kill, and kill-file."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any
from unittest.mock import MagicMock

import pytest

from kraken_mm.config import MmConfig
from kraken_mm.runner import MarketMakerRunner
from kraken_mm.strategy.risk import (
    GapKillConfig,
    MidJumpDetector,
    kill_switch_active,
    kill_switch_path,
)
from kraken_mm.strategy.shared_risk import (
    RiskDecision,
    RiskMetrics,
    SharedRiskAggregator,
    SharedRiskConfig,
)


MARKS = {
    "XBT": 100_000.0,
    "ETH": 4_000.0,
    "PF_XBTUSD": 100_000.0,
    "PF_ETHUSD": 4_000.0,
}


def _metrics(**kwargs: Any) -> RiskMetrics:
    base: dict[str, Any] = dict(
        equity_usd=500.0,
        available_margin_usd=400.0,
        gross_usd=100.0,
        net_usd=100.0,
        delta_usd={"XBT": 100.0, "ETH": 0.0},
        correlated_delta_usd=100.0,
        rolling_correlation=0.0,
        stress_beta=1.25,
        estimated_initial_margin_usd=20.0,
        estimated_maintenance_margin_usd=10.0,
        stress_loss_usd=30.0,
        liquidation_headroom_usd=400.0,
        concentration=1.0,
        drawdown_frac=0.0,
    )
    base.update(kwargs)
    return RiskMetrics(**base)


def _decision(
    mode: str,
    *,
    withdraw: dict[str, str] | None = None,
    reasons: tuple[str, ...] = (),
    cancel_all: bool = False,
) -> RiskDecision:
    return RiskDecision(
        mode=mode,  # type: ignore[arg-type]
        metrics=_metrics(),
        reasons=reasons,
        withdraw_add_sides=withdraw or {},
        cancel_all=cancel_all,
    )


@dataclass
class _Snap:
    epoch: int
    decision: RiskDecision
    positions: dict[str, float] = field(default_factory=dict)


class _Gw:
    def __init__(self) -> None:
        self.cancels: list[dict[str, Any]] = []
        self.cancel_alls: list[str] = []
        self.sends: list[dict[str, Any]] = []

    def cancel_order(self, **kwargs: Any) -> dict[str, Any]:
        self.cancels.append(dict(kwargs))
        return {"ok": True}

    def cancel_all_orders(self, symbol: str | None = None) -> dict[str, Any]:
        self.cancel_alls.append(symbol or "*")
        return {"cancelStatus": "cancelled"}

    def send_order(self, **params: Any) -> dict[str, Any]:
        self.sends.append(dict(params))
        return {"sendStatus": {"order_id": "oid", "status": "placed"}}

    def open_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
        return []

    def open_positions(self) -> list[dict[str, Any]]:
        return []


@pytest.fixture(autouse=True)
def _iso(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("KRAKEN_MM_ANTIFARM_STATE_PATH", str(tmp_path / "af.json"))
    monkeypatch.setenv("KRAKEN_MM_FLATTEN_COOLDOWN_S", "0")
    monkeypatch.setenv("KRAKEN_MM_AUTO_FLATTEN", "1")
    monkeypatch.setenv("KRAKEN_MM_CLICKHOUSE", "0")
    monkeypatch.setenv("KRAKEN_MM_SHARED_HARD_FLATTEN", "1")
    monkeypatch.setenv("KRAKEN_MM_SHARED_DD_FLATTEN", "1")
    monkeypatch.delenv("KRAKEN_MM_KILL", raising=False)


def _runner(gw: _Gw | None = None) -> MarketMakerRunner:
    cfg = replace(
        MmConfig.from_env(),
        symbols=("PF_XBTUSD", "FF_XBTUSD_261225"),
        portfolio_mode="all",
        portfolio_min_names=1,
        portfolio_max_n=2,
        clip_coin=0.0001,
        max_net_delta_coin=0.001,
        soft_net_delta_frac=0.6,
    )
    runner = MarketMakerRunner(gateway=gw or _Gw(), cfg=cfg, dry_run=False)  # type: ignore[arg-type]
    runner._selected = runner._select_portfolio()
    runner._book_cancel_cooldown_s = 0.0
    runner._flatten_mono = 0.0
    return runner


def test_withdraw_add_sides_buy_when_long() -> None:
    cfg = SharedRiskConfig(
        gross_cap_usd=250.0,
        correlated_delta_cap_usd=100.0,
        underlying_caps_usd={"XBT": 150.0, "ETH": 100.0},
        min_available_margin_usd=20.0,
        min_liquidation_headroom_usd=15.0,
    )
    risk = SharedRiskAggregator(cfg)
    d = risk.evaluate(
        positions={"PF_XBTUSD": 0.001},
        marks=MARKS,
        equity_usd=500.0,
        available_margin_usd=400.0,
        now=100.0,
        market_ts={"XBT": 100.0, "ETH": 100.0},
        account_ts=100.0,
        connected=True,
    )
    assert d.mode in ("soft", "close_only")
    assert d.withdraw_add_sides.get("XBT") == "buy"
    d_short = SharedRiskAggregator(cfg).evaluate(
        positions={"PF_XBTUSD": -0.001},
        marks=MARKS,
        equity_usd=500.0,
        available_margin_usd=400.0,
        now=100.0,
        market_ts={"XBT": 100.0, "ETH": 100.0},
        account_ts=100.0,
        connected=True,
    )
    assert d_short.withdraw_add_sides.get("XBT") == "sell"


def test_soft_cancels_add_side_only_no_flatten() -> None:
    gw = _Gw()
    runner = _runner(gw)
    runner._shared_risk_oo = [
        {"symbol": "PF_XBTUSD", "side": "buy", "order_id": "b1", "qty": 0.0001},
        {"symbol": "PF_XBTUSD", "side": "sell", "order_id": "s1", "qty": 0.0001},
        {"symbol": "PF_ETHUSD", "side": "buy", "order_id": "e1", "qty": 0.01},
    ]
    runner._auto_flatten = MagicMock()  # type: ignore[method-assign]
    snap = _Snap(
        epoch=3,
        decision=_decision("soft", withdraw={"XBT": "buy"}, reasons=("gross_soft",)),
    )
    stop = runner._apply_shared_risk_book_actions(
        snap, {"PF_XBTUSD": 0.0005}, soft=0.0006, hard=0.001
    )
    assert stop is False
    assert len(gw.cancels) == 1
    assert gw.cancels[0].get("order_id") == "b1"
    assert gw.cancel_alls == []
    runner._auto_flatten.assert_not_called()


def test_soft_no_double_cancel_same_epoch() -> None:
    gw = _Gw()
    runner = _runner(gw)
    runner._shared_risk_oo = [
        {"symbol": "PF_XBTUSD", "side": "buy", "order_id": "b1", "qty": 0.0001},
    ]
    snap = _Snap(
        epoch=7,
        decision=_decision("soft", withdraw={"XBT": "buy"}),
    )
    runner._apply_shared_risk_book_actions(
        snap, {"PF_XBTUSD": 0.0005}, soft=0.0006, hard=0.001
    )
    runner._shared_risk_oo = [
        {"symbol": "PF_XBTUSD", "side": "buy", "order_id": "b2", "qty": 0.0001},
    ]
    runner._apply_shared_risk_book_actions(
        snap, {"PF_XBTUSD": 0.0005}, soft=0.0006, hard=0.001
    )
    assert len(gw.cancels) == 1


def test_hard_triggers_flatten_mock() -> None:
    gw = _Gw()
    runner = _runner(gw)
    runner._auto_flatten = MagicMock()  # type: ignore[method-assign]
    snap = _Snap(
        epoch=4,
        decision=_decision(
            "close_only",
            withdraw={"XBT": "buy"},
            reasons=("correlated_delta_hard",),
        ),
    )
    stop = runner._apply_shared_risk_book_actions(
        snap, {"PF_XBTUSD": 0.0005}, soft=0.0006, hard=0.001
    )
    assert stop is False
    assert gw.cancel_alls == ["PF_XBTUSD", "FF_XBTUSD_261225"]
    runner._auto_flatten.assert_called()
    assert runner._auto_flatten.call_args.kwargs["reason"] == "shared_risk_hard"


def test_drawdown_hard_triggers_flatten() -> None:
    gw = _Gw()
    runner = _runner(gw)
    runner._auto_flatten = MagicMock()  # type: ignore[method-assign]
    snap = _Snap(
        epoch=5,
        decision=_decision(
            "close_only",
            withdraw={"XBT": "buy"},
            reasons=("drawdown_hard",),
        ),
    )
    runner._apply_shared_risk_book_actions(
        snap, {"PF_XBTUSD": 0.0005}, soft=0.0006, hard=0.001
    )
    runner._auto_flatten.assert_called()
    assert runner._auto_flatten.call_args.kwargs["reason"] == "shared_risk_hard"


def test_emergency_flattens_when_net_nonzero() -> None:
    gw = _Gw()
    runner = _runner(gw)
    runner._auto_flatten = MagicMock()  # type: ignore[method-assign]
    snap = _Snap(
        epoch=9,
        decision=_decision(
            "emergency_cancel",
            cancel_all=True,
            reasons=("stale_mark:XBT",),
        ),
    )
    stop = runner._apply_shared_risk_book_actions(
        snap, {"PF_XBTUSD": 0.0005}, soft=0.0006, hard=0.001
    )
    assert stop is True
    assert gw.cancel_alls == ["PF_XBTUSD", "FF_XBTUSD_261225"]
    runner._auto_flatten.assert_called()
    assert runner._auto_flatten.call_args.kwargs["reason"] == "shared_risk_emergency"


def test_gap_bps_trip_and_latch() -> None:
    gw = _Gw()
    runner = _runner(gw)
    runner._gap_cfg = GapKillConfig(
        enabled=True, gap_bps=150.0, window_s=5.0, latch_s=30.0
    )
    runner._gap_detector = MidJumpDetector(runner._gap_cfg)
    runner._auto_flatten = MagicMock()  # type: ignore[method-assign]
    runner._last_mids["PF_XBTUSD"] = 100_000.0
    assert (
        runner._observe_gap_kill({"PF_XBTUSD": 0.0005}, soft=0.0006, hard=0.001)
        is False
    )
    runner._last_mids["PF_XBTUSD"] = 102_000.0  # 200 bps
    assert (
        runner._observe_gap_kill({"PF_XBTUSD": 0.0005}, soft=0.0006, hard=0.001)
        is True
    )
    assert gw.cancel_alls == ["PF_XBTUSD", "FF_XBTUSD_261225"]
    runner._auto_flatten.assert_called()
    n_flat = runner._auto_flatten.call_count
    assert (
        runner._observe_gap_kill({"PF_XBTUSD": 0.0005}, soft=0.0006, hard=0.001)
        is True
    )
    assert runner._auto_flatten.call_count == n_flat


def test_kill_file_trips(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    kill = tmp_path / "KILL"
    monkeypatch.setenv("KRAKEN_MM_KILL_FILE", str(kill))
    monkeypatch.delenv("KRAKEN_MM_KILL", raising=False)
    assert not kill_switch_active()
    kill.write_text("")
    assert kill_switch_path() == kill
    assert kill_switch_active()
    kill.unlink()
    assert not kill_switch_active()
    monkeypatch.setenv("KRAKEN_MM_KILL", "1")
    assert kill_switch_active()


def test_mid_jump_detector_unit() -> None:
    det = MidJumpDetector(GapKillConfig(enabled=True, gap_bps=150.0, window_s=5.0))
    assert det.observe("PF_XBTUSD", 100_000.0, now_mono=1.0) is None
    assert det.observe("PF_XBTUSD", 100_500.0, now_mono=2.0) is None  # 50 bps
    # Jump is vs previous mid (100_500), so +200 bps -> 102_510.
    gap = det.observe("PF_XBTUSD", 102_510.0, now_mono=3.0)
    assert gap is not None and gap >= 150.0
    assert det.observe("PF_XBTUSD", 110_000.0, now_mono=20.0) is None
