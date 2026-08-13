from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import inventory_pingpong_study as inventory_module
from directional_pingpong_study import (
    HIGH_PROBABILITY,
    LOW_PROBABILITY,
    DirectionSignal,
    _comparison,
    _comparison_summary,
    apply_direction_gate,
    render_markdown,
    replay_directional_month,
)
from inventory_pingpong_study import (
    MAKER_FEE_BPS,
    MAX_INVENTORY_FRACTION,
    QuoteDecision,
)
from test_inventory_pingpong_study import _series


def _decision():
    return QuoteDecision(
        index=7,
        strategy="magnet_toxicity_inventory",
        mark=100.0,
        bid=99.0,
        ask=101.0,
        bid_notional=12.5,
        ask_notional=9.0,
        inventory_fraction=0.0,
        reservation_shift=0.0,
        magnet_target=None,
        toxic_side=None,
        regime="normal",
        session="US",
    )


def _signal(probability, *, valid=True, staleness=2.0):
    return DirectionSignal(
        index=7,
        probability_up=probability,
        depth_staleness_seconds=staleness,
        depth_valid=valid,
    )


def _june_series(**kwargs):
    count = kwargs.pop("count", 4)
    start = datetime(2026, 6, 1, tzinfo=timezone.utc)
    times = [start + timedelta(minutes=index) for index in range(count)]
    return _series(count, times=times, **kwargs)


@pytest.mark.parametrize("probability", [LOW_PROBABILITY, HIGH_PROBABILITY, 0.5])
def test_thresholds_are_strict_and_boundary_scores_leave_quote_unchanged(probability):
    decision = _decision()

    gated, reason = apply_direction_gate(decision, _signal(probability))

    assert gated == decision
    assert reason == "neutral_probability_no_change"


def test_low_score_removes_only_bid_without_repricing_or_resizing_ask():
    decision = _decision()

    gated, reason = apply_direction_gate(decision, _signal(LOW_PROBABILITY - 1e-12))

    assert reason == "low_probability_disables_bid"
    assert gated.bid is None
    assert gated.bid_notional == 0.0
    assert gated.ask == decision.ask
    assert gated.ask_notional == decision.ask_notional
    assert gated.mark == decision.mark


def test_high_score_removes_only_ask_without_repricing_or_resizing_bid():
    decision = _decision()

    gated, reason = apply_direction_gate(decision, _signal(HIGH_PROBABILITY + 1e-12))

    assert reason == "high_probability_disables_ask"
    assert gated.ask is None
    assert gated.ask_notional == 0.0
    assert gated.bid == decision.bid
    assert gated.bid_notional == decision.bid_notional
    assert gated.mark == decision.mark


@pytest.mark.parametrize(
    ("signal", "reason"),
    [
        (None, "missing_feature_row"),
        (_signal(0.5, valid=False), "missing_or_invalid_depth"),
        (_signal(0.5, staleness=float("nan")), "missing_or_invalid_depth"),
        (_signal(None), "invalid_probability"),
    ],
)
def test_missing_or_invalid_depth_and_scores_disable_both_sides(signal, reason):
    gated, observed_reason = apply_direction_gate(_decision(), signal)

    assert observed_reason == reason
    assert gated.bid is None and gated.ask is None
    assert gated.bid_notional == 0.0 and gated.ask_notional == 0.0


def test_signal_must_belong_to_same_completed_footprint_as_quote():
    with pytest.raises(ValueError, match="index"):
        apply_direction_gate(_decision(), replace(_signal(0.5), index=8))


def test_neutral_gate_is_exact_baseline_replay_including_fees_and_terminal_close():
    series = _june_series(
        sell_low=[np.nan, 98.0, np.nan, np.nan],
        buy_high=[np.nan, np.nan, np.nan, np.nan],
    )
    signals = {
        index: DirectionSignal(index, 0.5, 1.0, True)
        for index in range(len(series) - 1)
    }

    result = replay_directional_month("BTC", series, "2026-06", signals)

    assert result["gated"] == result["baseline"]
    assert result["comparison"]["both_folds_completed"] is True
    assert all(
        value == pytest.approx(0.0)
        for key, value in result["comparison"].items()
        if key.endswith("_difference")
    )
    assert result["comparison"]["status"] == "comparable"
    assert result["comparison"]["reason"] == "both_variants_completed"
    assert result["baseline"]["maker_fees_usd"] == pytest.approx(
        sum(fill["notional_usd"] for fill in result["baseline"]["fills_detail"])
        * MAKER_FEE_BPS
        / 10_000.0
    )
    assert result["baseline"]["terminal_liquidation_performed"] is True
    assert result["baseline"]["terminal_base_inventory_before_close"] != pytest.approx(0.0)

def test_decision_score_at_i_changes_only_execution_on_i_plus_one():
    series = _june_series(
        count=3,
        sell_low=[np.nan, 98.0, np.nan],
        buy_high=[np.nan, np.nan, np.nan],
    )
    neutral = {
        index: DirectionSignal(index, 0.5, 1.0, True)
        for index in range(len(series) - 1)
    }
    low_at_zero = dict(neutral)
    low_at_zero[0] = DirectionSignal(0, LOW_PROBABILITY - 0.01, 1.0, True)

    baseline = replay_directional_month("BTC", series, "2026-06", neutral)
    gated = replay_directional_month("BTC", series, "2026-06", low_at_zero)

    assert baseline["gated"]["fills_detail"][0]["decision_index"] == 0
    assert baseline["gated"]["fills_detail"][0]["fill_index"] == 1
    assert gated["gated"]["fills"] == 0
    assert gated["diagnostics"]["gate_reason_counts"]["low_probability_disables_bid"] == 1


def test_cap_rejected_fold_is_explicit_and_performance_is_censored(monkeypatch):
    series = _june_series(
        close=[100.0, 105.0, 200.0, 300.0],
        sell_low=[np.nan, 98.0, 98.0, 98.0],
    )
    original = inventory_module.quote_decision

    def oversized(*args, **kwargs):
        return replace(original(*args, **kwargs), bid_notional=50.0)

    monkeypatch.setattr(inventory_module, "quote_decision", oversized)
    signals = {
        index: DirectionSignal(index, 0.5, 0.0, True)
        for index in range(len(series) - 1)
    }
    result = replay_directional_month("BTC", series, "2026-06", signals)

    for variant in ("baseline", "gated"):
        fold = result[variant]
        assert fold["status"] == "cap_violation"
        assert fold["cap_violation"]["absolute_inventory_fraction"] > MAX_INVENTORY_FRACTION
        assert fold["terminal_liquidation_performed"] is False
        assert fold["pnl_usd"] is None
        assert fold["return"] is None
        assert fold["maximum_drawdown"] is None
        assert all(item["observations"] == 0 for item in fold["markouts"].values())
    assert result["comparison"]["both_folds_completed"] is False
    assert result["comparison"]["pnl_usd_difference"] is None
    assert result["comparison"]["status"] == "not_comparable"
    assert result["comparison"]["reason"] == "unequal_censoring_at_inventory_cap"
    assert all(
        value is None
        for key, value in result["comparison"].items()
        if key.endswith("_difference")
    )


def _accounting_row(
    status,
    *,
    fills,
    cycles,
    turnover,
    fees,
    pnl,
    return_value,
    mdd,
    markout_bps,
):
    return {
        "status": status,
        "passes_inventory_cap": status == "completed",
        "fills": fills,
        "completed_cycles": cycles,
        "turnover_usd": turnover,
        "maker_fees_usd": fees,
        "pnl_usd": pnl,
        "return": return_value,
        "maximum_drawdown": mdd,
        "terminal_liquidation_cost_usd": 0.0,
        "ambiguous_bars": 0,
        "cap_violations": int(status != "completed"),
        "markouts": {
            str(horizon): {
                "observations": fills,
                "mean_bps": markout_bps if fills else None,
            }
            for horizon in (1, 3, 10)
        },
    }


def _fold(asset, month, baseline, gated):
    return {
        "asset": asset,
        "month": month,
        "baseline": baseline,
        "gated": gated,
        "comparison": _comparison(baseline, gated),
        "diagnostics": {
            "gate_reason_counts": {},
            "fully_skipped_decisions": 0,
            "skipped_decision_reasons": {},
            "live_sides_removed": {"bid": 0, "ask": 0},
            "depth_staleness_seconds": {
                "count": 0,
                "mean": None,
                "median": None,
                "p95": None,
                "maximum": None,
            },
            "gated_score_side_alignment": {
                "aligned_fills": 0,
                "observations": 0,
                "alignment_rate": None,
                "mean_signed_probability_edge": None,
            },
        },
    }


def test_mixed_completion_nulls_every_difference_and_separates_prefix_activity():
    baseline = _accounting_row(
        "completed",
        fills=4,
        cycles=2,
        turnover=40.0,
        fees=0.004,
        pnl=1.0,
        return_value=0.01,
        mdd=0.02,
        markout_bps=2.0,
    )
    gated = _accounting_row(
        "cap_violation",
        fills=3,
        cycles=1,
        turnover=30.0,
        fees=0.003,
        pnl=None,
        return_value=None,
        mdd=None,
        markout_bps=-1.0,
    )

    fold = _fold("BTC", "2026-06", baseline, gated)
    summary = _comparison_summary([fold])

    assert fold["comparison"]["status"] == "not_comparable"
    assert fold["comparison"]["reason"] == "unequal_censoring_at_inventory_cap"
    assert all(
        value is None
        for key, value in fold["comparison"].items()
        if key.endswith("_difference")
    )
    assert summary["paired_completed_performance"]["fold_count"] == 0
    assert summary["paired_completed_performance"]["difference"]["status"] == "not_available"
    assert summary["unpaired_completed_activity"]["records"][0]["variant"] == "baseline"
    rejected = summary["rejected_prefix_activity"]
    assert rejected["records"][0]["variant"] == "gated"
    assert rejected["totals"]["gated"]["fills"] == 3
    assert rejected["totals"]["gated"]["turnover_usd"] == pytest.approx(30.0)
    assert rejected["totals"]["gated"]["maker_fees_usd"] == pytest.approx(0.003)
    assert rejected["totals"]["gated"]["markouts"]["1"]["mean_bps"] == pytest.approx(-1.0)


def test_paired_completed_summary_and_markdown_keep_censored_btc_separate():
    btc_baseline = _accounting_row(
        "completed",
        fills=4,
        cycles=2,
        turnover=40.0,
        fees=0.004,
        pnl=1.0,
        return_value=0.01,
        mdd=0.02,
        markout_bps=2.0,
    )
    btc_gated = _accounting_row(
        "cap_violation",
        fills=3,
        cycles=1,
        turnover=30.0,
        fees=0.003,
        pnl=None,
        return_value=None,
        mdd=None,
        markout_bps=-1.0,
    )
    hype_baseline = _accounting_row(
        "completed",
        fills=6,
        cycles=3,
        turnover=60.0,
        fees=0.006,
        pnl=2.0,
        return_value=0.02,
        mdd=0.03,
        markout_bps=1.0,
    )
    hype_gated = _accounting_row(
        "completed",
        fills=5,
        cycles=2,
        turnover=50.0,
        fees=0.005,
        pnl=2.5,
        return_value=0.025,
        mdd=0.025,
        markout_bps=1.5,
    )
    folds = [
        _fold("BTC", "2026-06", btc_baseline, btc_gated),
        _fold("HYPE", "2026-06", hype_baseline, hype_gated),
    ]
    summary = _comparison_summary(folds)

    paired = summary["paired_completed_performance"]
    assert paired["folds"] == [{"asset": "HYPE", "month": "2026-06"}]
    assert paired["baseline"]["pnl_usd"] == pytest.approx(2.0)
    assert paired["gated"]["pnl_usd"] == pytest.approx(2.5)
    assert paired["difference"]["status"] == "comparable"
    assert paired["difference"]["pnl_usd_difference"] == pytest.approx(0.5)
    assert paired["difference"]["mean_return_difference"] == pytest.approx(0.005)

    study = {
        "protocol": {
            "assets": ["BTC", "HYPE"],
            "model": "combined",
            "model_horizon_footprints": 1,
            "training_month_utc": "2026-05",
            "l2": 1.0,
            "replay_months_utc": ["2026-06"],
            "baseline_strategy": "magnet_toxicity_inventory",
            "bid_disable_below": LOW_PROBABILITY,
            "ask_disable_above": HIGH_PROBABILITY,
        },
        "rejected_folds": {"baseline": 0, "gated": 1, "any_variant": 1},
        "summary": summary,
        "asset_summary": {
            asset: _comparison_summary(
                [fold for fold in folds if fold["asset"] == asset]
            )
            for asset in ("BTC", "HYPE")
        },
        "models": {"BTC": {}, "HYPE": {}},
        "folds": folds,
    }
    markdown = render_markdown(study)

    assert "BTC: the gate cannot be compared full-fold for 2026-06" in markdown
    assert "HYPE: paired completed deltas are valid for 2026-06" in markdown
    assert "Rejected-prefix activity (not full-fold performance)" in markdown
    assert "Unpaired completed records (not a gate comparison)" in markdown
