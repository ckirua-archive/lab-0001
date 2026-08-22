from __future__ import annotations

import pytest

from volume_mm.constants import MarketType
from volume_mm.models import OpenInterestFunding
from volume_mm.um_oi_funding import align_open_interest_funding, normalize_um_oi_funding_rows


_LINEAGE = {
    "source_file": "api-export/open-interest-and-funding.csv",
    "source_sha256": "a" * 64,
    "ingest_version": "test-v1",
}


def test_normalizes_rising_and_falling_open_interest_at_native_timestamps() -> None:
    observations = normalize_um_oi_funding_rows(
        [
            {"symbol": "BTCUSDT", "timestamp": "1700000000000", "sumOpenInterest": "100.25"},
            {"symbol": "BTCUSDT", "timestamp": "1700000300000", "sumOpenInterest": "125.50"},
            {
                "symbol": "BTCUSDT",
                "timestamp": "1700000600000",
                "sumOpenInterest": "80.00",
                "sumOpenInterestValue": "2_400_000.00",
            },
        ],
        **_LINEAGE,
    )

    assert [record.event_time_ms for record in observations] == [1700000000000, 1700000300000, 1700000600000]
    assert [record.open_interest_base_qty for record in observations] == [100.25, 125.5, 80.0]
    assert [record.open_interest_quote_qty for record in observations] == [None, None, 2_400_000.0]
    assert all(record.open_interest_contracts_qty is None for record in observations)


def test_preserves_funding_timestamp_separately_from_observation_timestamp() -> None:
    (observation,) = normalize_um_oi_funding_rows(
        [
            {
                "symbol": "BTCUSDT",
                "timestamp": "1700000700000",
                "fundingRate": "-0.000125",
                "fundingTime": "1700000800000",
            }
        ],
        **_LINEAGE,
    )

    assert observation.event_time_ms == 1700000700000
    assert observation.funding_time_ms == 1700000800000
    assert observation.funding_rate == -0.000125
    assert observation.open_interest_base_qty is None
    assert observation.open_interest_quote_qty is None


def test_rejects_quote_only_um_open_interest_in_canonical_model_and_normalizer() -> None:
    with pytest.raises(
        ValueError, match="open_interest_base_qty is required when UM open interest is present"
    ):
        OpenInterestFunding(
            venue="binance",
            market_type=MarketType.UM,
            symbol="BTCUSDT",
            event_time_ms=1_700_000_700_000,
            open_interest_quote_qty=2_400_000.0,
            funding_rate=-0.000125,
            funding_time_ms=1_700_000_800_000,
            **_LINEAGE,
        )

    with pytest.raises(
        ValueError,
        match="row 1: open interest base quantity is required when open-interest value is present",
    ):
        normalize_um_oi_funding_rows(
            [
                {
                    "symbol": "BTCUSDT",
                    "timestamp": "1700000700000",
                    "sumOpenInterestValue": "2400000",
                    "fundingRate": "-0.000125",
                    "fundingTime": "1700000800000",
                }
            ],
            **_LINEAGE,
        )


def test_alignment_marks_stale_observation_unavailable_but_retains_its_lineage() -> None:
    (observation,) = normalize_um_oi_funding_rows(
        [{"symbol": "BTCUSDT", "timestamp": "1700000000000", "sumOpenInterest": "100"}],
        **_LINEAGE,
    )

    aligned = align_open_interest_funding(
        [observation], event_time_ms=1700000600001, max_age_ms=600_000
    )

    assert aligned.observation is observation
    assert aligned.age_ms == 600_001
    assert not aligned.available
    assert aligned.fresh_observation is None


def test_alignment_never_uses_a_future_observation() -> None:
    observations = normalize_um_oi_funding_rows(
        [
            {"symbol": "BTCUSDT", "timestamp": "1700000000000", "sumOpenInterest": "100"},
            {"symbol": "BTCUSDT", "timestamp": "1700001200000", "sumOpenInterest": "200"},
        ],
        **_LINEAGE,
    )

    aligned = align_open_interest_funding(
        observations, event_time_ms=1700000600000, max_age_ms=600_000
    )
    before_any_observation = align_open_interest_funding(
        observations, event_time_ms=1699999999999, max_age_ms=600_000
    )

    assert aligned.available
    assert aligned.observation is observations[0]
    assert aligned.age_ms == 600_000
    assert before_any_observation.observation is None
    assert before_any_observation.age_ms is None
    assert not before_any_observation.available
