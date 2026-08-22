from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from volume_mm.constants import DepthKind
from volume_mm.models import DepthSample
from volume_mm.um_depth import (
    DepthSourceLineage,
    bid_ask_imbalance,
    depths_to_numpy,
    parse_um_book_depth,
    total_depth,
)


@pytest.fixture
def lineage() -> DepthSourceLineage:
    return DepthSourceLineage(
        venue="binance",
        symbol="BTCUSDT",
        source_file="BTCUSDT-bookDepth-2024-01-01.csv",
        source_sha256="a" * 64,
        ingest_version="test",
    )


def test_parses_fixture_as_provenanced_sampled_aggregates(
    binance_um_book_depth_path,
    binance_um_expected_facts,
    lineage,
) -> None:
    samples = parse_um_book_depth(binance_um_book_depth_path, lineage=lineage)

    book_depth_facts = binance_um_expected_facts["book_depth"]
    assert len(samples) == book_depth_facts["sample_count"]
    assert [(sample.event_time_ms, sample.depth_percentage) for sample in samples] == [
        (book_depth_facts["source_timestamp_ms"], band) for band in book_depth_facts["percentage_bands"]
    ]
    assert [(sample.aggregate_base_qty, sample.aggregate_quote_qty) for sample in samples] == [
        (8073.733, 515478831.1423),
        (567.877, 36805263.3735),
        (607.316, 39448031.5158),
        (13143.035, 867413742.3012),
    ]
    assert all(sample.depth_kind is DepthKind.SAMPLED_AGGREGATE for sample in samples)
    assert all(sample.source_file == lineage.source_file for sample in samples)
    assert all(sample.source_sha256 == lineage.source_sha256 for sample in samples)

def test_preserves_signed_percentage_bands_without_assigning_book_sides(lineage) -> None:
    samples = parse_um_book_depth(
        (
            "timestamp,percentage,depth,notional\n"
            "1704067200000,-5.00,12.5,525000\n"
            "1704067200000,+5.00,65,2730000\n"
        ),
        lineage=lineage,
    )

    assert [sample.depth_percentage for sample in samples] == [-5.0, 5.0]
    compact = depths_to_numpy(samples)
    assert compact["percentage"].tolist() == [-5.0, 5.0]
    assert compact["depth_kind"].tolist() == [DepthKind.SAMPLED_AGGREGATE.value] * 2


def test_depth_sample_retains_signed_bands_and_rejects_nonfinite_values(lineage) -> None:
    sample = DepthSample(
        venue="binance",
        market_type="um",
        symbol="BTCUSDT",
        event_time_ms=1704067200000,
        source_file=lineage.source_file,
        source_sha256=lineage.source_sha256,
        ingest_version=lineage.ingest_version,
        depth_percentage=-5.0,
        aggregate_base_qty=12.5,
        aggregate_quote_qty=525000.0,
    )

    assert sample.depth_percentage == -5.0
    with pytest.raises(ValueError, match="finite number"):
        replace(sample, depth_percentage=float("inf"))

def test_fixture_cannot_be_reinterpreted_as_l2_or_bbo(binance_um_book_depth_path, lineage) -> None:
    samples = parse_um_book_depth(binance_um_book_depth_path, lineage=lineage)
    compact = depths_to_numpy(samples)

    assert compact.flags.writeable is False
    assert compact["depth_kind"].tolist() == [DepthKind.SAMPLED_AGGREGATE.value] * len(samples)
    assert "price" not in compact.dtype.names
    assert "bid" not in compact.dtype.names
    assert "ask" not in compact.dtype.names
    assert total_depth(None, None) is None
    assert bid_ask_imbalance(None, None) is None

    with pytest.raises(ValueError, match="never L2/BBO"):
        DepthSample(
            venue="binance",
            market_type="um",
            symbol="BTCUSDT",
            event_time_ms=1704067200000,
            source_file=lineage.source_file,
            source_sha256=lineage.source_sha256,
            ingest_version=lineage.ingest_version,
            depth_percentage=0.10,
            aggregate_base_qty=12.5,
            aggregate_quote_qty=525000.0,
            depth_kind=DepthKind.L2,
        )


def test_side_features_require_observed_side_aggregates() -> None:
    total = total_depth(np.array([3.0, 0.0]), np.array([1.0, 0.0]))
    imbalance = bid_ask_imbalance([3.0, 0.0], [1.0, 0.0])

    assert total is not None
    assert imbalance is not None
    assert total.flags.writeable is False
    assert imbalance.flags.writeable is False
    assert total["depth_kind"].tolist() == [DepthKind.SAMPLED_AGGREGATE.value] * 2
    assert imbalance["depth_kind"].tolist() == [DepthKind.SAMPLED_AGGREGATE.value] * 2
    np.testing.assert_array_equal(total["value"], np.array([4.0, 0.0]))
    np.testing.assert_array_equal(imbalance["value"], np.array([0.5, 0.0]))


def test_rejects_unmapped_header_variations(lineage) -> None:
    data = "time,percentage,depth,notional\n1704067200000,0.1,1,2\n"

    with pytest.raises(ValueError, match="unexpected UM bookDepth CSV header"):
        parse_um_book_depth(data, lineage=lineage)
