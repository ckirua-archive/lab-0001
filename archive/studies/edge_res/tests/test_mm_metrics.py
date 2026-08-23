from __future__ import annotations

import json

import pytest

from edge_res.mm_metrics import (
    IntervalMark,
    LedgerFill,
    SimulationProvenance,
    analyze_ledger,
    adverse_post_fill_move,
)


def _provenance() -> SimulationProvenance:
    return SimulationProvenance(
        strategy_id="passive-baseline",
        config_id="one-minute-v1",
        run_id="20260810T120000Z-0001",
        symbol="BTCUSDT",
        source_tape="binance-um-aggtrades/BTCUSDT/2026-08-10",
        limitations=(
            "Aggregate trades cannot establish queue position, maker fills, BBO, or latency.",
        ),
    )


def test_analyze_ledger_aggregates_pnl_fees_fills_and_inventory() -> None:
    artifact = analyze_ledger(
        _provenance(),
        fills=(
            LedgerFill("one", "buy", price=100.0, quantity=2.0, fee=1.0, post_fill_price=99.0),
            LedgerFill("two", "sell", price=104.0, quantity=1.0, fee=0.5, post_fill_price=105.0),
        ),
        interval_marks=(
            IntervalMark("one", 101.0),
            IntervalMark("two", 103.0),
        ),
        terminal_mark=102.0,
        terminal_close_penalty=0.25,
    )

    metrics = artifact.metrics
    assert metrics.gross_pnl == pytest.approx(6.0)
    assert metrics.net_pnl == pytest.approx(4.25)
    assert metrics.fill_fees == pytest.approx(1.5)
    assert metrics.total_costs == pytest.approx(1.75)
    assert (metrics.fill_count, metrics.buy_fill_count, metrics.sell_fill_count) == (2, 1, 1)
    assert metrics.terminal_inventory == pytest.approx(1.0)
    assert metrics.inventory_distribution == ((1.0, 1), (2.0, 1))
    assert metrics.interval_return_count == 1
    assert metrics.interval_return_volatility == pytest.approx(0.0)


def test_analyze_ledger_reports_peak_to_trough_drawdown() -> None:
    artifact = analyze_ledger(
        _provenance(),
        fills=(LedgerFill("one", "sell", price=100.0, quantity=1.0, fee=0.0),),
        interval_marks=(IntervalMark("one", 99.0), IntervalMark("two", 103.0)),
        terminal_mark=103.0,
    )

    assert artifact.metrics.max_drawdown == pytest.approx(4.0)
    assert artifact.metrics.max_drawdown_fraction == pytest.approx(4.0)


def test_adverse_post_fill_move_uses_side_aware_sign() -> None:
    buy = LedgerFill("one", "buy", price=100.0, quantity=1.0, fee=0.0, post_fill_price=98.0)
    sell = LedgerFill("one", "sell", price=100.0, quantity=1.0, fee=0.0, post_fill_price=102.0)
    favorable_buy = LedgerFill("one", "buy", price=100.0, quantity=1.0, fee=0.0, post_fill_price=102.0)

    assert adverse_post_fill_move(buy) == pytest.approx(2.0)
    assert adverse_post_fill_move(sell) == pytest.approx(2.0)
    assert adverse_post_fill_move(favorable_buy) == pytest.approx(-2.0)


def test_result_artifact_is_json_native_and_never_claims_real_pnl() -> None:
    artifact = analyze_ledger(
        _provenance(),
        fills=(),
        interval_marks=(IntervalMark("one", 100.0),),
        terminal_mark=100.0,
    )

    decoded = json.loads(artifact.to_json())
    assert decoded["is_real_pnl"] is False
    assert "proxy" in decoded["result_label"]
    assert decoded["provenance"]["strategy_id"] == "passive-baseline"
    assert decoded["model"]["limitations"]
    assert decoded["metrics"]["pnl"] == {"gross": 0.0, "net": 0.0}

    with pytest.raises(ValueError, match="limitation"):
        SimulationProvenance(
            strategy_id="strategy",
            config_id="config",
            run_id="run",
            symbol="BTCUSDT",
            source_tape="tape",
            limitations=(),
        )
