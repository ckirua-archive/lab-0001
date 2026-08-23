from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from footprint300 import FootprintSeries
from naked_poc_magnet_study import extract_naked_poc_events, render_markdown, summarize_events


def _series(
    poc,
    *,
    close=None,
    high=None,
    low=None,
    volume=None,
    delta=None,
    gap_low=None,
    gap_high=None,
    gap_ticks=None,
    session_id=None,
    start=datetime(2026, 5, 1, tzinfo=timezone.utc),
):
    poc = np.asarray(poc, dtype=float)
    count = len(poc)

    def floats(value, default):
        if value is None:
            value = default
        if np.isscalar(value):
            value = np.full(count, value)
        return np.asarray(value, dtype=float)

    close = floats(close, 100.0)
    high = floats(high, close + 1.0)
    low = floats(low, close - 1.0)
    volume = floats(volume, 10.0)
    delta = floats(delta, 2.0)
    gap_low = floats(gap_low, np.nan)
    gap_high = floats(gap_high, np.nan)
    gap_ticks = np.asarray(
        np.full(count, 0 if gap_ticks is None else gap_ticks) if np.isscalar(gap_ticks) or gap_ticks is None else gap_ticks,
        dtype=np.int64,
    )
    session_id = np.asarray(
        np.full(count, 1 if session_id is None else session_id)
        if np.isscalar(session_id) or session_id is None
        else session_id,
        dtype=np.uint8,
    )
    end_ts = np.asarray(
        [int((start + timedelta(minutes=i)).timestamp() * 1000) for i in range(count)],
        dtype=np.int64,
    )
    buy_volume = (volume + delta) / 2.0
    sell_volume = (volume - delta) / 2.0
    notional = close * volume
    buy_notional = close * buy_volume
    sell_notional = close * sell_volume
    return FootprintSeries(
        end_ts=end_ts,
        open=close,
        high=high,
        low=low,
        close=close,
        vwap=close,
        volume=volume,
        buy_volume=buy_volume,
        sell_volume=sell_volume,
        delta=delta,
        poc=poc,
        vah=close + 0.5,
        val=close - 0.5,
        sell_low=np.full(count, np.nan),
        buy_high=np.full(count, np.nan),
        largest_gap_low=gap_low,
        largest_gap_high=gap_high,
        largest_gap_ticks=gap_ticks,
        hour_utc=np.full(count, start.hour, dtype=np.uint8),
        session_id=session_id,
        start_ms=end_ts - 1_000,
        end_ms=end_ts,
        duration_ms=np.full(count, 1_000, dtype=np.int64),
        buy_count=np.full(count, 150, dtype=np.int64),
        sell_count=np.full(count, 150, dtype=np.int64),
        notional=notional,
        buy_notional=buy_notional,
        sell_notional=sell_notional,
        notional_delta=buy_notional - sell_notional,
        mean_buy_size=buy_volume / 150.0,
        mean_sell_size=sell_volume / 150.0,
        max_buy_size=buy_volume / 150.0,
        max_sell_size=sell_volume / 150.0,
        trades_per_second=np.full(count, 300.0),
        volume_per_second=volume,
        notional_per_second=notional,
    )


def _event(events, created_index, price):
    return next(
        event
        for event in events
        if event.created_index == created_index and event.price == pytest.approx(price)
    )


def test_level_activates_after_creation_bar_then_retires_at_first_later_touch():
    series = _series(
        [100.0, 101.0, 102.0, 103.0],
        low=[99.0, 99.5, 99.5, 99.5],
        high=[101.0, 100.5, 100.5, 100.5],
    )

    level = _event(extract_naked_poc_events(series, "BTC"), 0, 100.0)

    # The creation footprint contains its own POC, but cannot touch a level that
    # does not become live until that footprint has completed.
    assert level.touched_index == 1
    assert level.touch_bars == 1
    assert level.censored is False
    # Later crossings cannot overwrite the first touch of a retired level.
    assert level.touched_index != 2


def test_repeated_active_poc_is_deduplicated_instead_of_creating_a_second_level():
    series = _series(
        [100.0, 100.0, 102.0],
        # Synthetic row 1 deliberately repeats the POC without crossing 100.
        # FootprintSeries does not enforce profile consistency, which lets this
        # isolate lifecycle deduplication from touch handling.
        low=[99.0, 101.0, 99.5],
        high=[101.0, 102.0, 100.5],
    )

    events = extract_naked_poc_events(series, "BTC")
    levels = [event for event in events if event.price == pytest.approx(100.0)]

    assert len(levels) == 1
    assert levels[0].created_index == 0
    assert levels[0].touched_index == 2
    assert levels[0].touch_bars == 2


def test_touch_horizons_and_censoring_use_only_observable_followup():
    touched_one = _event(
        extract_naked_poc_events(
            _series(
                [100.0, 110.0, 120.0],
                low=[99.0, 99.5, 115.0],
                high=[101.0, 100.5, 125.0],
            ),
            "BTC",
        ),
        0,
        100.0,
    )
    touched_four = _event(
        extract_naked_poc_events(
            _series(
                [200.0, 210.0, 220.0, 230.0, 240.0],
                low=[199.0, 205.0, 215.0, 225.0, 199.5],
                high=[201.0, 215.0, 225.0, 235.0, 200.5],
            ),
            "BTC",
        ),
        0,
        200.0,
    )
    censored_two = _event(
        extract_naked_poc_events(
            _series(
                [300.0, 310.0, 320.0],
                low=[299.0, 305.0, 315.0],
                high=[301.0, 315.0, 325.0],
            ),
            "BTC",
        ),
        0,
        300.0,
    )

    assert touched_one.touch_bars == 1
    assert touched_four.touch_bars == 4
    assert censored_two.touched_index is None
    assert censored_two.touch_bars is None
    assert censored_two.censored is True
    assert censored_two.max_followup == 2

    summary = summarize_events([touched_one, touched_four, censored_two])
    endpoint = summary["naked_poc"]
    assert summary["event_count"] == 3
    assert endpoint["observed_touch_count"] == 2
    assert endpoint["right_censored_count"] == 1
    assert endpoint["km_median_touch_bars"] == 4
    assert endpoint["horizons"]["1"]["hit_count"] == 1
    assert endpoint["horizons"]["1"]["km_survival_probability"] == pytest.approx(2.0 / 3.0)
    # The two-bar censor is not silently counted as a ten-bar miss. Kaplan-Meier
    # survival reaches zero when the remaining at-risk level touches at bar 4.
    assert endpoint["horizons"]["3"]["censored_before_horizon"] == 1
    assert endpoint["horizons"]["3"]["km_survival_probability"] == pytest.approx(2.0 / 3.0)
    assert endpoint["horizons"]["10"]["km_survival_probability"] == pytest.approx(0.0)


def test_mirror_price_and_creation_features_are_fixed_before_outcomes_exist():
    count = 54
    poc = 80.0 + np.arange(count, dtype=float) * 0.1
    poc[48] = 102.0
    close = np.full(count, 100.0)
    high = np.full(count, 101.0)
    low = np.full(count, 99.0)
    volume = np.full(count, 10.0)
    delta = np.full(count, 2.0)
    delta[48] = 4.0
    gap_low = np.full(count, np.nan)
    gap_high = np.full(count, np.nan)
    gap_ticks = np.zeros(count, dtype=np.int64)
    gap_low[48], gap_high[48], gap_ticks[48] = 100.5, 101.0, 5

    baseline = _series(
        poc,
        close=close,
        high=high,
        low=low,
        volume=volume,
        delta=delta,
        gap_low=gap_low,
        gap_high=gap_high,
        gap_ticks=gap_ticks,
        session_id=1,
    )
    future_changed = _series(
        poc,
        close=np.r_[close[:49], np.full(count - 49, 500.0)],
        high=np.r_[high[:49], np.full(count - 49, 510.0)],
        low=np.r_[low[:49], np.full(count - 49, 490.0)],
        volume=np.r_[volume[:49], np.full(count - 49, 1_000.0)],
        delta=np.r_[delta[:49], np.full(count - 49, -900.0)],
        gap_low=np.r_[gap_low[:49], np.full(count - 49, 450.0)],
        gap_high=np.r_[gap_high[:49], np.full(count - 49, 460.0)],
        gap_ticks=np.r_[gap_ticks[:49], np.full(count - 49, 99)],
        session_id=np.r_[np.full(49, 1), np.full(count - 49, 3)],
    )

    first = _event(extract_naked_poc_events(baseline, "BTC"), 48, 102.0)
    changed = _event(extract_naked_poc_events(future_changed, "BTC"), 48, 102.0)
    first_values = asdict(first)
    changed_values = asdict(changed)
    numeric_creation_fields = (
        "price",
        "mirror_price",
        "distance_bps",
        "atr_units",
        "normalized_delta",
        "migration_8",
    )
    categorical_creation_fields = (
        "side",
        "range_regime",
        "gap_present",
        "gap_direction",
        "session",
        "asset",
    )
    assert {name: first_values[name] for name in numeric_creation_fields} == pytest.approx(
        {name: changed_values[name] for name in numeric_creation_fields}
    )
    assert {name: first_values[name] for name in categorical_creation_fields} == {
        name: changed_values[name] for name in categorical_creation_fields
    }
    assert first.mirror_price == pytest.approx(98.0)
    assert first.side == "above"
    assert first.distance_bps == pytest.approx(200.0)
    assert first.normalized_delta == pytest.approx(0.4)
    assert first.gap_present is True
    assert first.gap_direction == "above"
    assert first.session == "London"
    assert first.asset == "BTC"


def test_mirrored_control_uses_creation_close_and_cannot_touch_on_creation_bar():
    touched = _series(
        [98.0, 110.0, 120.0],
        close=[100.0, 102.0, 102.0],
        low=[97.0, 101.5, 119.0],
        high=[103.0, 102.5, 121.0],
    )
    not_touched = _series(
        [98.0, 110.0, 120.0],
        close=[100.0, 106.0, 106.0],
        low=[97.0, 105.0, 119.0],
        high=[103.0, 107.0, 121.0],
    )

    event = _event(extract_naked_poc_events(touched, "BTC"), 0, 98.0)
    changed = _event(extract_naked_poc_events(not_touched, "BTC"), 0, 98.0)

    assert event.mirror_price == changed.mirror_price == pytest.approx(102.0)
    assert event.mirror_touched_index == 1
    assert event.mirror_touch_bars == 1
    assert changed.mirror_touched_index is None
    # Its creation bar spans 102; a same-bar control touch would be lookahead.
    assert event.mirror_touch_bars != 0



def test_bootstrap_interval_targets_matched_complete_case_difference_not_km():
    template = _event(
        extract_naked_poc_events(
            _series(
                [100.0, 110.0, 120.0, 130.0],
                low=[99.0, 105.0, 115.0, 125.0],
                high=[101.0, 115.0, 125.0, 135.0],
            ),
            "BTC",
        ),
        0,
        100.0,
    )

    def outcome(day, touch_bars, mirror_touch_bars, max_followup):
        return replace(
            template,
            creation_day=day,
            touched_index=touch_bars,
            touch_bars=touch_bars,
            mirror_touched_index=mirror_touch_bars,
            mirror_touch_bars=mirror_touch_bars,
            censored=touch_bars is None,
            mirror_censored=mirror_touch_bars is None,
            max_followup=max_followup,
        )

    events = [
        # The mirror is censored before bar 3, so this POC hit contributes to
        # Kaplan--Meier but not to the matched complete-case effect.
        outcome("2026-05-01", 1, None, 2),
        outcome("2026-05-01", None, None, 3),
        outcome("2026-05-02", None, 1, 3),
    ]
    summary = summarize_events(events, bootstrap_replicates=400, bootstrap_seed=7)
    effect = summary["paired_effects"]["3"]
    bootstrap = summary["day_cluster_bootstrap"]
    horizon_bootstrap = bootstrap["horizons"]["3"]

    assert effect["matched_eligible_denominator"] == 2
    assert effect["matched_hit_rate_difference"] == pytest.approx(-0.5)
    assert effect["km_touch_probability_difference"] == pytest.approx(0.0)
    assert bootstrap["estimand"] == (
        "matched complete-case hit-rate difference (naked POC minus mirrored control)"
    )
    assert (
        bootstrap["point_estimate_path"]
        == "paired_effects.<horizon>.matched_hit_rate_difference"
    )
    assert (
        horizon_bootstrap[
            "matched_hit_rate_difference_percentile_95_interval"
        ]
        is not None
    )
    assert "percentile_95_interval" not in horizon_bootstrap
    assert not any("km" in field for field in horizon_bootstrap)

    markdown = render_markdown(
        {
            "overall": summary,
            "breakdowns": {"asset": {}, "creation_month": {}},
            "limitations": [],
        }
    )
    matched_section, km_section = markdown.split(
        "#### Kaplan–Meier touch estimates (no bootstrap interval)", maxsplit=1
    )
    assert "Matched hit-rate difference (POC − mirror)" in matched_section
    assert "Day-cluster bootstrap 95% interval for matched hit-rate difference" in (
        matched_section
    )
    assert "| 3 | 2 | -50.0% | [" in matched_section
    assert "| 3 | 33.3% | 33.3% | 0.0% |" in km_section
    assert "95% interval" not in km_section