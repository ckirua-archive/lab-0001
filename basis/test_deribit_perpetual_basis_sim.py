from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

MODULE_PATH = Path(__file__).with_name("deribit_perpetual_basis_sim.py")
SPEC = importlib.util.spec_from_file_location("deribit_perpetual_basis_sim", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
SIM = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = SIM
SPEC.loader.exec_module(SIM)


def test_funding_cash_pnl_and_unknown_unit_fail_closed() -> None:
    audit = {
        "funding_perpetuals_and_indexes": {
            "funding_usability": {
                "usable_for_funding_cash_pnl": False,
                "usable_as_uninterpreted_numeric_feature": True,
            }
        }
    }

    assert SIM.funding_cash_pnl_supported(audit) is False
    assert SIM.funding_cash_pnl_supported({}) is False
    with pytest.raises(ValueError, match="unit is unknown"):
        SIM.sensitivity_accrual_usdc(
            notional_usdc=100_000,
            observed_value=0.0001,
            holding_hours=8,
            assumed_cadence_hours=8,
            assumed_rate_unit=None,
            position_cashflow_sign=-1,
        )
    with pytest.raises(ValueError, match="unit is unknown"):
        SIM.sensitivity_accrual_usdc(
            notional_usdc=100_000,
            observed_value=0.0001,
            holding_hours=8,
            assumed_cadence_hours=8,
            assumed_rate_unit="percent_per_day",
            position_cashflow_sign=-1,
        )


def test_sensitivity_accrual_math_is_explicit_about_units_and_cadence() -> None:
    decimal_cashflow = SIM.sensitivity_accrual_usdc(
        notional_usdc=100_000,
        observed_value=0.0002,
        holding_hours=24,
        assumed_cadence_hours=8,
        assumed_rate_unit="decimal_per_cadence",
        position_cashflow_sign=-1,
    )
    bps_cashflow = SIM.sensitivity_accrual_usdc(
        notional_usdc=100_000,
        observed_value=2.0,
        holding_hours=24,
        assumed_cadence_hours=8,
        assumed_rate_unit="basis_points_per_cadence",
        position_cashflow_sign=1,
    )

    assert decimal_cashflow == pytest.approx(-60.0)
    assert bps_cashflow == pytest.approx(60.0)


def test_point_in_time_alignment_is_backward_only_and_age_bounded() -> None:
    decisions = pd.DataFrame({"ts_ms": [1_000, 1_250, 2_000]})
    observations = pd.DataFrame(
        {
            "source_ts_ms": [900, 1_100, 2_010],
            "raw_funding": [1.0, 2.0, 999.0],
        }
    )

    result = SIM.align_point_in_time(decisions, observations, max_age_ms=200)

    assert result.raw_funding.iloc[0] == 1.0
    assert result.raw_funding.iloc[1] == 2.0
    assert pd.isna(result.raw_funding.iloc[2])
    assert result.context_age_ms.iloc[0] == 100
    assert result.context_age_ms.iloc[1] == 150
    assert (result.loc[result.source_ts_ms.notna(), "source_ts_ms"] <= result.loc[result.source_ts_ms.notna(), "ts_ms"]).all()


def test_executable_basis_uses_bid_for_sale_and_ask_for_purchase() -> None:
    sides = SIM.executable_basis_sides(
        perpetual_bid=101.0,
        perpetual_ask=102.0,
        hedge_bid=99.0,
        hedge_ask=100.0,
    )

    assert sides["short_perpetual_long_hedge_bps"] == pytest.approx(100.0)
    assert sides["long_perpetual_short_hedge_bps"] == pytest.approx((102.0 / 99.0 - 1.0) * 10_000)
    with pytest.raises(ValueError, match="Crossed BBO"):
        SIM.executable_basis_sides(102.0, 101.0, 99.0, 100.0)


def test_empty_funding_feed_attaches_null_diagnostics_and_reports_zero_coverage() -> None:
    quotes = pd.DataFrame([
        {
            "ts_ms": 10_000,
            "source_ts_ms": 9_999,
            "instrument_key": SIM.PERPETUAL,
            "bid": 100.0,
            "ask": 101.0,
        },
        {
            "ts_ms": 10_000,
            "source_ts_ms": 9_998,
            "instrument_key": SIM.SPOT,
            "bid": 99.0,
            "ask": 100.0,
        },
    ])
    empty_funding = pd.DataFrame(columns=["source_ts_ms", "raw_funding"])

    panel = SIM._pair_panel(quotes, SIM.SPOT, empty_funding, pd.DataFrame())
    report = SIM.build_report(
        quotes,
        empty_funding,
        pd.DataFrame(),
        audit={},
        specs={},
    )

    assert pd.api.types.is_float_dtype(panel["funding_source_ts_ms"])
    assert pd.api.types.is_float_dtype(panel["raw_funding"])
    assert pd.api.types.is_float_dtype(panel["funding_age_ms"])
    assert panel[["funding_source_ts_ms", "raw_funding", "funding_age_ms"]].isna().all().all()
    alignment = report["results"]["basis_distributions"][0]["point_in_time_alignment"]
    assert alignment["funding_aligned_rows"] == 0
    assert alignment["funding_unmatched_rows"] == 1
    assert alignment["funding_age_ms"]["observations"] == 0
    assert report["coverage"]["funding_observations"] == 0
    assert report["results"]["raw_funding_distribution"]["observations"] == 0
    assert all(
        row["envelope_usdc"] is None
        for row in report["scenarios"]["rows"]
    )
