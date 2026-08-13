import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import inventory_pingpong_study as study_module

from footprint300 import FootprintSeries
from inventory_pingpong_study import (
    MAKER_FEE_BPS,
    MAX_INVENTORY_FRACTION,
    TERMINAL_LIQUIDATION_BPS,
    ActiveMagnet,
    fill_proxy,
    inventory_plan,
    quote_decision,
    replay_month,
    update_active_magnets,
)


def _series(
    count,
    *,
    times=None,
    close=100.0,
    high=101.0,
    low=99.0,
    poc=100.0,
    vah=101.0,
    val=99.0,
    volume=10.0,
    delta=0.0,
    sell_low=np.nan,
    buy_high=np.nan,
):
    def floats(value):
        if np.isscalar(value):
            value = np.full(count, value)
        return np.asarray(value, dtype=float)

    close = floats(close)
    high = floats(high)
    low = floats(low)
    poc = floats(poc)
    vah = floats(vah)
    val = floats(val)
    volume = floats(volume)
    delta = floats(delta)
    sell_low = floats(sell_low)
    buy_high = floats(buy_high)
    if times is None:
        start = datetime(2026, 5, 1, tzinfo=timezone.utc)
        times = [start + timedelta(minutes=index) for index in range(count)]
    end_ts = np.asarray([int(value.timestamp() * 1000) for value in times], dtype=np.int64)
    return FootprintSeries(
        end_ts=end_ts,
        open=close,
        high=high,
        low=low,
        close=close,
        vwap=close,
        volume=volume,
        buy_volume=(volume + delta) / 2.0,
        sell_volume=(volume - delta) / 2.0,
        delta=delta,
        poc=poc,
        vah=vah,
        val=val,
        sell_low=sell_low,
        buy_high=buy_high,
        largest_gap_low=np.full(count, np.nan),
        largest_gap_high=np.full(count, np.nan),
        largest_gap_ticks=np.zeros(count, dtype=np.int64),
        hour_utc=np.zeros(count, dtype=np.uint8),
        session_id=np.zeros(count, dtype=np.uint8),
        start_ms=end_ts - 1_000,
        end_ms=end_ts,
        duration_ms=np.full(count, 1_000, dtype=np.int64),
        buy_count=np.full(count, 150, dtype=np.int64),
        sell_count=np.full(count, 150, dtype=np.int64),
        notional=volume * close,
        buy_notional=(volume + delta) / 2.0 * close,
        sell_notional=(volume - delta) / 2.0 * close,
        notional_delta=delta * close,
        mean_buy_size=(volume + delta) / 300.0,
        mean_sell_size=(volume - delta) / 300.0,
        max_buy_size=(volume + delta) / 300.0,
        max_sell_size=(volume - delta) / 300.0,
        trades_per_second=np.full(count, 300.0),
        volume_per_second=volume,
        notional_per_second=volume * close,
    )


def _decision(series=None, index=0, strategy="symmetric_value", **state):
    series = series or _series(max(index + 1, 2))
    return quote_decision(
        series,
        index,
        strategy,
        cash=state.get("cash", 100.0),
        base_inventory=state.get("base_inventory", 0.0),
        active_magnets=state.get("active_magnets", ()),
    )


def test_fill_uses_prior_bar_quote_and_only_next_bar_aggressor_extrema():
    series = _series(
        3,
        val=[99.0, 80.0, 70.0],
        vah=[101.0, 120.0, 130.0],
        sell_low=[np.nan, 98.0, np.nan],
    )

    result = replay_month("BTC", series, "symmetric_value", "2026-05")
    fill = result["fills_detail"][0]

    assert fill["decision_index"] == 0
    assert fill["fill_index"] == 1
    assert fill["price"] == pytest.approx(99.0)
    assert fill["price"] != pytest.approx(series.val[1])

    posted = _decision()
    with pytest.raises(ValueError, match="index \\+ 1"):
        fill_proxy(posted, sell_low=98.0, buy_high=np.nan, fill_index=2)
    # A geometric low crossing is not enough: without a finite sell-aggressor
    # extreme the bid is not considered filled (and analogously for the ask).
    no_aggressor = fill_proxy(posted, sell_low=np.nan, buy_high=np.nan)
    assert no_aggressor.side is None
    assert no_aggressor.bid_touched is False
    assert no_aggressor.ask_touched is False


def test_dual_touch_is_ambiguous_and_fills_neither_side_at_most_once_per_bar():
    posted = _decision()

    bid_only = fill_proxy(posted, sell_low=98.0, buy_high=100.0)
    assert bid_only.side == "buy"
    assert bid_only.notional == pytest.approx(posted.bid_notional)

    ask_only = fill_proxy(posted, sell_low=100.0, buy_high=102.0)
    assert ask_only.side == "sell"
    assert ask_only.notional == pytest.approx(posted.ask_notional)

    both = fill_proxy(posted, sell_low=98.0, buy_high=102.0)
    assert both.bid_touched is True
    assert both.ask_touched is True
    assert both.ambiguous is True
    assert both.side is None
    assert both.price is None
    assert both.notional == 0.0


def test_one_bp_maker_fee_and_cash_inventory_reconcile_before_terminal_close():
    series = _series(2, close=[100.0, 100.0], sell_low=[np.nan, 98.0])

    result = replay_month("BTC", series, "symmetric_value", "2026-05")
    fill = result["fills_detail"][0]
    expected_fee = fill["notional_usd"] * MAKER_FEE_BPS / 10_000.0

    assert MAKER_FEE_BPS == 1.0
    assert result["fills"] == 1
    assert fill["maker_fee_usd"] == pytest.approx(expected_fee)
    assert result["maker_fees_usd"] == pytest.approx(expected_fee)
    assert fill["cash_after"] == pytest.approx(100.0 - fill["notional_usd"] - expected_fee)
    assert fill["base_inventory_after"] == pytest.approx(fill["notional_usd"] / fill["price"])
    assert fill["equity_at_fill"] == pytest.approx(
        fill["cash_after"] + fill["base_inventory_after"] * fill["price"]
    )
    expected_terminal_cost = (
        fill["base_inventory_after"]
        * result["terminal_mark"]
        * TERMINAL_LIQUIDATION_BPS
        / 10_000.0
    )
    assert result["terminal_liquidation_cost_usd"] == pytest.approx(expected_terminal_cost)
    assert result["ending_equity_usd"] == pytest.approx(
        fill["cash_after"]
        + fill["base_inventory_after"] * result["terminal_mark"]
        - expected_terminal_cost
    )


def test_linear_inventory_suppresses_only_risk_increasing_side_and_shifts_reservation():
    neutral = _decision(strategy="linear_inventory")
    long = _decision(strategy="linear_inventory", cash=85.0, base_inventory=0.15)
    short = _decision(strategy="linear_inventory", cash=115.0, base_inventory=-0.15)

    assert long.inventory_fraction == pytest.approx(0.15)
    assert long.bid_notional == pytest.approx(neutral.bid_notional / 2.0, rel=2e-3)
    assert long.ask_notional == pytest.approx(neutral.ask_notional)
    assert long.reservation_shift < 0.0
    assert long.bid < neutral.bid
    assert long.ask < neutral.ask

    assert short.inventory_fraction == pytest.approx(-0.15)
    assert short.ask_notional == pytest.approx(neutral.ask_notional / 2.0, rel=2e-3)
    assert short.bid_notional == pytest.approx(neutral.bid_notional)
    assert short.reservation_shift > 0.0
    assert short.bid > neutral.bid
    assert short.ask > neutral.ask


def test_quote_capacity_enforces_thirty_percent_post_fee_inventory_cap():
    at_cap = inventory_plan(
        "symmetric_value", cash=70.0, base_inventory=0.3, mark=100.0, bid=100.0, ask=101.0
    )
    assert at_cap.inventory_fraction == pytest.approx(MAX_INVENTORY_FRACTION)
    assert at_cap.bid_notional == 0.0
    assert at_cap.ask_notional > 0.0

    near_cap = inventory_plan(
        "symmetric_value", cash=71.0, base_inventory=0.29, mark=100.0, bid=99.0, ask=101.0
    )
    fee = near_cap.bid_notional * MAKER_FEE_BPS / 10_000.0
    post_cash = 71.0 - near_cap.bid_notional - fee
    post_base = 0.29 + near_cap.bid_notional / 99.0
    post_equity = post_cash + post_base * 99.0
    assert post_base * 99.0 / post_equity <= MAX_INVENTORY_FRACTION + 1e-12


def test_exact_cap_roundoff_is_allowed_during_quote_planning():
    plan = inventory_plan(
        "symmetric_value",
        cash=0.7,
        base_inventory=0.1 + 0.2,
        mark=1.0,
        bid=0.99,
        ask=1.01,
    )

    assert plan.inventory_fraction == 0.30000000000000004


def test_exact_cap_roundoff_is_allowed_after_fill(monkeypatch):
    target_fraction = 0.30000000000000004
    fee_rate = MAKER_FEE_BPS / 10_000.0
    boundary_notional = (
        target_fraction * 100.0 / (1.0 + target_fraction * fee_rate)
    )
    series = _series(
        2,
        close=[100.0, 99.0],
        sell_low=[np.nan, 98.0],
    )
    original_quote_decision = study_module.quote_decision

    def boundary_decision(*args, **kwargs):
        decision = original_quote_decision(*args, **kwargs)
        return replace(decision, bid_notional=boundary_notional)

    monkeypatch.setattr(study_module, "quote_decision", boundary_decision)
    result = replay_month("BTC", series, "symmetric_value", "2026-05")

    assert result["status"] == "completed"
    assert result["cap_violation"] is None
    assert (
        result["fills_detail"][0]["inventory_fraction_at_fill"]
        == target_fraction
    )


def test_positive_post_fill_cap_excess_terminates_with_unrounded_magnitude(
    monkeypatch,
):
    target_fraction = MAX_INVENTORY_FRACTION + 1e-12
    fee_rate = MAKER_FEE_BPS / 10_000.0
    excessive_notional = (
        target_fraction * 100.0 / (1.0 + target_fraction * fee_rate)
    )
    series = _series(2, sell_low=[np.nan, 98.0])
    original_quote_decision = study_module.quote_decision

    def excessive_decision(*args, **kwargs):
        decision = original_quote_decision(*args, **kwargs)
        return replace(decision, bid_notional=excessive_notional)

    monkeypatch.setattr(study_module, "quote_decision", excessive_decision)
    result = replay_month("BTC", series, "symmetric_value", "2026-05")
    breach = result["cap_violation"]

    assert result["status"] == "cap_violation"
    assert breach["phase"] == "post_fill"
    assert breach["inventory_fraction"] > MAX_INVENTORY_FRACTION
    assert breach["magnitude_fraction"] == (
        breach["absolute_inventory_fraction"] - MAX_INVENTORY_FRACTION
    )


def test_exact_marked_cap_roundoff_is_allowed_but_positive_excess_terminates():
    fee_rate = MAKER_FEE_BPS / 10_000.0
    fill_notional = 10.0
    fill_price = 99.0
    cash_after = 100.0 - fill_notional * (1.0 + fee_rate)
    base_after = fill_notional / fill_price

    def close_for_fraction(fraction):
        return fraction * cash_after / (base_after * (1.0 - fraction))

    boundary_fraction = 0.30000000000000004
    boundary = replay_month(
        "BTC",
        _series(
            2,
            close=[100.0, close_for_fraction(boundary_fraction)],
            sell_low=[np.nan, 98.0],
        ),
        "symmetric_value",
        "2026-05",
    )
    assert boundary["status"] == "completed"
    assert boundary["cap_violation"] is None

    excessive_fraction = MAX_INVENTORY_FRACTION + 1e-12
    excessive = replay_month(
        "BTC",
        _series(
            2,
            close=[100.0, close_for_fraction(excessive_fraction)],
            sell_low=[np.nan, 98.0],
        ),
        "symmetric_value",
        "2026-05",
    )
    breach = excessive["cap_violation"]

    assert excessive["status"] == "cap_violation"
    assert breach["phase"] == "marked"
    assert breach["inventory_fraction"] > MAX_INVENTORY_FRACTION
    assert breach["magnitude_fraction"] == (
        breach["absolute_inventory_fraction"] - MAX_INVENTORY_FRACTION
    )


def test_magnet_target_allows_completed_decision_bar_but_never_future_level():
    series = _series(9)
    prior = ActiveMagnet(tick=1_030, price=103.0, created_index=7)
    decision_bar = ActiveMagnet(tick=1_010, price=101.0, created_index=8)
    future = ActiveMagnet(tick=1_005, price=100.5, created_index=9)

    decision = _decision(
        series,
        index=8,
        strategy="magnet_toxicity_inventory",
        cash=90.0,
        base_inventory=0.1,
        active_magnets=(prior, decision_bar, future),
    )

    assert decision.magnet_target == pytest.approx(101.0)
    assert decision.ask == pytest.approx(101.0)

    active = update_active_magnets(
        {}, poc=100.0, low=99.0, high=101.0, index=0, tick_size=0.1
    )
    repeated = update_active_magnets(
        active, poc=100.0, low=102.0, high=103.0, index=1, tick_size=0.1
    )
    assert repeated[1_000].created_index == 0
    retired = update_active_magnets(
        repeated, poc=105.0, low=99.5, high=100.5, index=2, tick_size=0.1
    )
    assert 1_000 not in retired
    assert retired[1_050].created_index == 2


def test_toxicity_disables_only_the_aligned_adverse_side():
    upward_poc = np.full(9, 100.0)
    upward_poc[0], upward_poc[8] = 99.0, 101.0
    upward_delta = np.zeros(9)
    upward_delta[8] = 4.0
    upward = _decision(
        _series(9, poc=upward_poc, delta=upward_delta),
        index=8,
        strategy="magnet_toxicity_inventory",
    )
    assert upward.toxic_side == "ask"
    assert upward.ask is None
    assert upward.ask_notional == 0.0
    assert upward.bid is not None
    assert upward.bid_notional > 0.0

    misaligned_poc = upward_poc.copy()
    misaligned_poc[0], misaligned_poc[8] = 102.0, 101.0
    misaligned = _decision(
        _series(9, poc=misaligned_poc, delta=upward_delta),
        index=8,
        strategy="magnet_toxicity_inventory",
    )
    assert misaligned.toxic_side is None
    assert misaligned.bid is not None and misaligned.ask is not None

    downward_delta = np.zeros(9)
    downward_delta[8] = -4.0
    downward = _decision(
        _series(9, poc=misaligned_poc, delta=downward_delta),
        index=8,
        strategy="magnet_toxicity_inventory",
    )
    assert downward.toxic_side == "bid"
    assert downward.bid is None
    assert downward.bid_notional == 0.0
    assert downward.ask is not None
    assert downward.ask_notional > 0.0


def test_each_month_resets_to_independent_hundred_dollar_account():
    times = [
        datetime(2026, 5, 1, tzinfo=timezone.utc),
        datetime(2026, 5, 31, tzinfo=timezone.utc),
        datetime(2026, 6, 1, tzinfo=timezone.utc),
        datetime(2026, 6, 30, tzinfo=timezone.utc),
    ]
    series = _series(4, times=times, sell_low=[np.nan, 98.0, np.nan, 98.0])

    may = replay_month("BTC", series, "symmetric_value", "2026-05")
    june = replay_month("BTC", series, "symmetric_value", "2026-06")

    assert may["starting_equity_usd"] == june["starting_equity_usd"] == 100.0
    assert may["fills_detail"][0]["notional_usd"] == pytest.approx(10.0)
    assert june["fills_detail"][0]["notional_usd"] == pytest.approx(10.0)
    assert may["fills_detail"][0]["cash_after"] == pytest.approx(
        june["fills_detail"][0]["cash_after"]
    )


def test_terminal_liquidation_flattens_signed_short_inventory_and_charges_cost():
    series = _series(2, close=[100.0, 100.0], buy_high=[np.nan, 102.0])

    result = replay_month("BTC", series, "symmetric_value", "2026-05")
    fill = result["fills_detail"][0]

    assert fill["side"] == "sell"
    assert fill["base_inventory_after"] < 0.0
    assert result["terminal_base_inventory_before_close"] == pytest.approx(
        fill["base_inventory_after"]
    )
    expected_cost = (
        abs(fill["base_inventory_after"])
        * result["terminal_mark"]
        * TERMINAL_LIQUIDATION_BPS
        / 10_000.0
    )
    assert result["terminal_liquidation_cost_usd"] == pytest.approx(expected_cost)
    assert result["ending_equity_usd"] == pytest.approx(
        fill["cash_after"]
        + fill["base_inventory_after"] * result["terminal_mark"]
        - expected_cost
    )


def test_markouts_reference_later_bars_not_decision_or_fill_bar():
    closes = np.full(12, 99.0)
    closes[0] = 100.0
    closes[1] = 110.0  # Must not enter any post-fill markout.
    closes[2] = 100.0
    closes[4] = 102.0
    closes[11] = 90.0
    sell_low = np.full(12, np.nan)
    sell_low[1] = 98.0
    result = replay_month(
        "BTC", _series(12, close=closes, sell_low=sell_low), "symmetric_value", "2026-05"
    )
    fill = result["fills_detail"][0]

    assert fill["fill_index"] == 1
    assert fill["markout_bps"]["1"] == pytest.approx((100.0 / 99.0 - 1.0) * 10_000.0)
    assert fill["markout_bps"]["3"] == pytest.approx((102.0 / 99.0 - 1.0) * 10_000.0)
    assert fill["markout_bps"]["10"] == pytest.approx((90.0 / 99.0 - 1.0) * 10_000.0)


def test_marked_drift_cap_breach_rejects_only_its_fold_and_remains_explicit(
    monkeypatch,
):
    count = 4
    btc_close = np.asarray([100.0, 500.0, 500.0, 500.0])
    btc_sell_low = np.asarray([np.nan, 98.0, 98.0, 98.0])
    footprints = {
        "BTC": _series(count, close=btc_close, sell_low=btc_sell_low),
        "HYPE": _series(count),
    }
    monkeypatch.setattr(study_module, "REPORT_MONTHS", ("2026-05",))

    study = study_module.build_study(footprints)

    assert study["status"] == "cap_violation"
    assert study["rejected_folds"] == len(study_module.STRATEGIES)
    assert len(study["folds"]) == 2 * len(study_module.STRATEGIES)
    assert all(
        row["status"] == "completed"
        for row in study["folds"]
        if row["asset"] == "HYPE"
    )
    assert all(
        summary["status"] == "cap_violation"
        and summary["passes_inventory_cap"] is False
        and summary["rejected_folds"] == 1
        and summary["completed_folds"] == 1
        for summary in study["strategy_summary"].values()
    )
    assert all(
        summary["performance_folds"] == 1
        and summary["pnl_usd"] == pytest.approx(0.0)
        and summary["rejected_prefix_fills"] == 1
        for summary in study["strategy_summary"].values()
    )

    rejected = next(
        row
        for row in study["folds"]
        if row["asset"] == "BTC" and row["strategy"] == "symmetric_value"
    )
    breach = rejected["cap_violation"]
    fill = rejected["fills_detail"][0]
    expected_inventory_notional = fill["base_inventory_after"] * btc_close[1]
    expected_equity = fill["cash_after"] + expected_inventory_notional
    expected_fraction = expected_inventory_notional / expected_equity

    assert rejected["status"] == "cap_violation"
    assert rejected["fills"] == rejected["decision_count"] == 1
    assert rejected["metrics_scope"] == "through_cap_breach"
    assert rejected["planned_decision_count"] == count - 1
    assert rejected["end_index_exclusive"] == 2
    assert breach["phase"] == "marked"
    assert breach["index"] == 1
    assert breach["timestamp_ms"] == int(footprints["BTC"].end_ts[1])
    assert breach["inventory_notional_usd"] == pytest.approx(expected_inventory_notional)
    assert breach["equity_usd"] == pytest.approx(expected_equity)
    assert breach["inventory_fraction"] == pytest.approx(expected_fraction)
    assert breach["magnitude_fraction"] == pytest.approx(
        abs(expected_fraction) - MAX_INVENTORY_FRACTION
    )
    assert rejected["inventory_max_abs_usd"] == pytest.approx(
        abs(expected_inventory_notional)
    )
    assert abs(breach["inventory_fraction"]) > MAX_INVENTORY_FRACTION

    assert rejected["ending_equity_usd"] is None
    assert rejected["pnl_usd"] is None
    assert rejected["return"] is None
    assert rejected["maximum_drawdown"] is None
    assert rejected["prefix_ending_equity_at_termination_usd"] == pytest.approx(
        expected_equity
    )
    assert rejected["terminal_liquidation_performed"] is False
    assert rejected["terminal_mark"] is None
    assert rejected["ending_base_inventory"] == pytest.approx(
        fill["base_inventory_after"]
    )
    assert all(
        rejected["markouts"][str(horizon)]["observations"] == 0
        and fill["markout_bps"][str(horizon)] is None
        for horizon in study_module.MARKOUT_HORIZONS
    )

    payload = json.dumps(study, allow_nan=False)
    markdown = study_module.render_markdown(study)
    assert '"status": "cap_violation"' in payload
    assert "rejected folds: 3" in markdown
    assert "| marked | 1 |" in markdown


def test_post_fill_cap_breach_returns_a_fold_result_without_later_claims(
    monkeypatch,
):
    series = _series(
        4,
        close=[100.0, 105.0, 200.0, 300.0],
        sell_low=[np.nan, 98.0, 98.0, 98.0],
    )
    original_quote_decision = study_module.quote_decision

    def oversized_decision(*args, **kwargs):
        decision = original_quote_decision(*args, **kwargs)
        return replace(decision, bid_notional=50.0)

    monkeypatch.setattr(study_module, "quote_decision", oversized_decision)
    result = study_module.replay_month(
        "BTC", series, "symmetric_value", "2026-05"
    )

    breach = result["cap_violation"]
    fill = result["fills_detail"][0]
    assert result["status"] == "cap_violation"
    assert breach["phase"] == "post_fill"
    assert breach["index"] == fill["fill_index"] == 1
    assert breach["timestamp_ms"] == int(series.end_ts[1])
    assert breach["mark_price"] == pytest.approx(fill["price"])
    assert breach["magnitude_fraction"] == pytest.approx(
        abs(fill["inventory_fraction_at_fill"]) - MAX_INVENTORY_FRACTION
    )
    assert result["fills"] == result["decision_count"] == 1
    assert result["prefix_ending_equity_at_termination_usd"] == pytest.approx(
        fill["equity_at_fill"]
    )
    assert result["terminal_liquidation_performed"] is False
    assert all(
        value is None for value in fill["markout_bps"].values()
    )


def test_identity_replay_callback_is_exactly_baseline_equivalent():
    series = _series(
        4,
        close=[100.0, 101.0, 99.0, 100.0],
        sell_low=[np.nan, 98.0, np.nan, np.nan],
        buy_high=[np.nan, np.nan, 102.0, np.nan],
    )
    observed_indices = []

    def identity(decision):
        observed_indices.append(decision.index)
        return decision

    baseline = replay_month(
        "BTC", series, "magnet_toxicity_inventory", "2026-05"
    )
    transformed = replay_month(
        "BTC",
        series,
        "magnet_toxicity_inventory",
        "2026-05",
        _decision_transform=identity,
    )

    assert transformed == baseline
    assert observed_indices == list(range(baseline["decision_count"]))