from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

SPEC = importlib.util.spec_from_file_location(
    "binance_profile_reference", Path(__file__).with_name("binance_profile_reference_study.py")
)
assert SPEC and SPEC.loader
study = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = study
SPEC.loader.exec_module(study)


def trades() -> pd.DataFrame:
    # Asia session: POC 100, value area includes 100 and 110 at 70% volume.
    return pd.DataFrame({
        "price": [100.0, 100.0, 100.0, 110.0, 110.0, 120.0],
        "quantity": [5.0, 5.0, 5.0, 3.0, 3.0, 1.0],
        "quote_quantity": [500.0, 500.0, 500.0, 330.0, 330.0, 120.0],
        "time_us": [
            1_704_067_200_000_000, 1_704_067_201_000_000, 1_704_067_202_000_000,
            1_704_067_203_000_000, 1_704_067_204_000_000, 1_704_067_205_000_000,
        ],
    })


def test_value_area_expands_from_poc_to_target_volume() -> None:
    levels = pd.DataFrame({"price_bin": [90.0, 100.0, 110.0, 120.0], "quantity": [1.0, 15.0, 6.0, 1.0]})
    poc, val, vah = study._value_area(levels, fraction=0.70)

    assert (poc, val, vah) == (100.0, 100.0, 110.0)


def test_completed_session_profile_is_unavailable_before_session_close() -> None:
    profiles = study.completed_session_profiles(trades(), price_bin_usd=10.0)
    spot = pd.DataFrame({
        "ts_ms": [1_704_095_199_000, 1_704_096_000_000],
        "instrument_key": [study.DERIBIT_SPOT, study.DERIBIT_SPOT],
        "bid": [100.0, 100.0], "ask": [102.0, 102.0],
    })
    frame = study.attach_completed_profiles(study.deribit_spot_frame(spot), profiles)

    assert frame.loc[frame.ts_ms < profiles.iloc[0].profile_available_ms, "poc"].isna().all()
    assert frame.loc[frame.ts_ms >= profiles.iloc[0].profile_available_ms, "poc"].notna().all()


def test_profile_report_is_reference_only_and_fails_closed_on_short_holdout() -> None:
    quotes = pd.DataFrame({
        "ts_ms": range(1_704_096_000_000, 1_704_096_000_000 + 12 * study.BUCKET_MS, study.BUCKET_MS),
        "instrument_key": [study.DERIBIT_SPOT] * 12,
        "bid": [100.0 + index for index in range(12)],
        "ask": [102.0 + index for index in range(12)],
    })
    report = study.make_report(quotes, trades())

    assert report["summary"]["decision"] == "remove"
    assert report["coverage"]["completed_profiles"] < report["summary"]["independent_profile_requirement"]
    assert report["summary"]["profile_mean_reversion_signal_supported"] is False
    assert "no Binance BBO" in report["method"]["venue"]
