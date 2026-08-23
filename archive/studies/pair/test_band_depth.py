import hashlib
import io
import zipfile
from datetime import date, datetime, timezone

import numpy as np
import pytest

import band_depth as depth


_DAY = "2026-04-01"
_DATE = date.fromisoformat(_DAY)
_HEADER = "timestamp,percentage,depth,notional\n"


def _timestamp_ms(value):
    return int(
        datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
        .replace(tzinfo=timezone.utc)
        .timestamp()
        * 1000
    )


def _snapshot_rows(timestamp, mid, depth_offset=0):
    rows = []
    # Deliberately interleave and reverse band order. Signed percentage, not
    # CSV row position, determines bid/ask and the fixed BANDS column.
    for band_index in reversed(range(len(depth.BANDS))):
        band = depth.BANDS[band_index]
        for sign, side_offset in ((1, 11), (-1, 1)):
            percentage = sign * band
            base_depth = depth_offset + side_offset + band_index
            band_price = mid * (1.0 + percentage / 100.0)
            notional = base_depth * band_price
            rows.append(
                f"{timestamp},{percentage:+.2f},{base_depth:.8f},{notional:.12f}\n"
            )
    return rows


def _csv(rows):
    return io.StringIO(_HEADER + "".join(rows))


def _archive_fixture(tmp_path, rows):
    tmp_path.mkdir(parents=True, exist_ok=True)
    archive_path = tmp_path / f"BTCUSDT-bookDepth-{_DAY}.zip"
    member = archive_path.with_suffix(".csv").name
    payload = io.BytesIO()
    info = zipfile.ZipInfo(member, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr(info, _HEADER + "".join(rows))
    archive_path.write_bytes(payload.getvalue())
    checksum_path = archive_path.with_name(archive_path.name + ".CHECKSUM")
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    checksum_path.write_text(f"{digest}  {archive_path.name}\n", encoding="ascii")
    return archive_path, checksum_path


def test_archive_parser_maps_signed_bands_sizes_and_stores_sorted_snapshots(tmp_path):
    early = "2026-04-01 00:00:08"
    late = "2026-04-01 00:00:18"
    rows = _snapshot_rows(late, 200.0, 100) + _snapshot_rows(early, 100.0)
    archive_path, checksum_path = _archive_fixture(tmp_path, rows)

    series = depth.parse_book_depth_archive(
        archive_path, checksum_path, expected_date=_DATE
    )

    assert depth.BANDS == (0.2, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0)
    assert series.timestamp_ms.tolist() == [_timestamp_ms(early), _timestamp_ms(late)]
    assert series.bid_depth.shape == series.ask_depth.shape == (2, len(depth.BANDS))
    assert series.bid_notional.shape == series.ask_notional.shape == (
        2,
        len(depth.BANDS),
    )
    np.testing.assert_allclose(series.bid_depth[0], np.arange(1.0, 8.0))
    np.testing.assert_allclose(series.ask_depth[0], np.arange(11.0, 18.0))
    np.testing.assert_allclose(series.bid_depth[1], np.arange(101.0, 108.0))
    np.testing.assert_allclose(series.ask_depth[1], np.arange(111.0, 118.0))

    bands = np.asarray(depth.BANDS)
    np.testing.assert_allclose(
        series.bid_notional[0], np.arange(1.0, 8.0) * 100.0 * (1.0 - bands / 100.0)
    )
    np.testing.assert_allclose(
        series.ask_notional[0], np.arange(11.0, 18.0) * 100.0 * (1.0 + bands / 100.0)
    )
    np.testing.assert_allclose(
        series.bid_notional[1],
        np.arange(101.0, 108.0) * 200.0 * (1.0 - bands / 100.0),
    )
    np.testing.assert_allclose(
        series.ask_notional[1],
        np.arange(111.0, 118.0) * 200.0 * (1.0 + bands / 100.0),
    )


def test_parser_distinguishes_missing_from_zero_and_rejects_invalid_snapshots():
    timestamp = "2026-04-01 00:00:08"
    valid = _snapshot_rows(timestamp, 100.0)

    missing = depth.parse_book_depth_csv(
        _csv(valid[:-1]), source_name="missing.csv", expected_date=_DATE
    )
    assert np.isnan(missing.bid_depth[0, 0])
    assert np.isnan(missing.bid_notional[0, 0])
    assert np.isfinite(missing.bid_depth[0, 1:]).all()
    assert np.isfinite(missing.ask_depth[0]).all()
    zero_size = list(valid)
    zero_fields = zero_size[12].rstrip("\n").split(",")
    zero_fields[2:4] = ["0", "0"]
    zero_size[12] = ",".join(zero_fields) + "\n"
    zero_series = depth.parse_book_depth_csv(
        _csv(zero_size), source_name="zero-size.csv", expected_date=_DATE
    )
    assert zero_series.ask_depth[0, 0] == 0.0
    assert zero_series.ask_notional[0, 0] == 0.0
    assert not np.isnan(zero_series.ask_depth[0, 0])

    mismatched_zero = list(valid)
    mismatched_fields = mismatched_zero[12].rstrip("\n").split(",")
    mismatched_fields[2] = "0"
    mismatched_zero[12] = ",".join(mismatched_fields) + "\n"
    with pytest.raises(depth.BandDepthDataError, match="zero|inconsistent"):
        depth.parse_book_depth_csv(
            _csv(mismatched_zero),
            source_name="mismatched-zero.csv",
            expected_date=_DATE,
        )


    with pytest.raises(depth.BandDepthDataError, match="duplicate"):
        depth.parse_book_depth_csv(
            _csv(valid + [valid[0]]),
            source_name="duplicate.csv",
            expected_date=_DATE,
        )
    with pytest.raises(depth.BandDepthDataError, match="duplicate|reordered"):
        depth.parse_book_depth_csv(
            _csv(
                valid
                + _snapshot_rows("2026-04-01 00:00:09", 101.0)
                + valid
            ),
            source_name="duplicate-snapshot.csv",
            expected_date=_DATE,
        )


    noncumulative = list(valid)
    fields = noncumulative[1].rstrip("\n").split(",")
    fields[3] = f"{float(fields[3]) * 2.0:.12f}"
    noncumulative[1] = ",".join(fields) + "\n"
    with pytest.raises(depth.BandDepthDataError, match="average prices|cumulative"):
        depth.parse_book_depth_csv(
            _csv(noncumulative),
            source_name="noncumulative-price.csv",
            expected_date=_DATE,
        )


def test_archive_checksum_and_derived_cache_tamper_are_rejected(tmp_path):
    timestamp = "2026-04-01 00:00:08"
    archive_path, checksum_path = _archive_fixture(
        tmp_path / "source", _snapshot_rows(timestamp, 100.0)
    )
    valid_checksum = checksum_path.read_bytes()
    checksum_path.write_text(
        f"{'0' * 64}  {archive_path.name}\n", encoding="ascii"
    )
    with pytest.raises(depth.BandDepthDataError, match="checksum|SHA-256|digest"):
        depth.parse_book_depth_archive(
            archive_path, checksum_path, expected_date=_DATE
        )
    checksum_path.write_bytes(valid_checksum)

    series = depth.parse_book_depth_archive(
        archive_path, checksum_path, expected_date=_DATE
    )
    object_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    checksum_sha = hashlib.sha256(checksum_path.read_bytes()).hexdigest()
    source_metadata = {
        "source": "Binance Vision USD-M bookDepth aggregate percentage bands, not BBO/L2 queue sizes",
        "objects": [
            {
                "asset": "BTC",
                "date": _DAY,
                "object_sha256": object_sha,
                "checksum_sha256": checksum_sha,
            }
        ],
        "missing_days": {"BTC": [], "HYPE": []},
    }
    cache_path = tmp_path / "derived" / "band-depth.npz"
    metadata = depth.save_band_depth_cache(
        cache_path,
        {"BTC": series, "HYPE": series},
        source_metadata=source_metadata,
    )
    loaded, loaded_metadata = depth.load_band_depth_cache(
        cache_path, return_metadata=True
    )
    assert metadata == loaded_metadata
    assert loaded_metadata["source_metadata"] == source_metadata
    for asset in ("BTC", "HYPE"):
        for field_name in series.__dataclass_fields__:
            np.testing.assert_array_equal(
                getattr(loaded[asset], field_name), getattr(series, field_name)
            )
            assert getattr(loaded[asset], field_name).flags.writeable is False

    payload = bytearray(cache_path.read_bytes())
    payload[len(payload) // 2] ^= 1
    cache_path.write_bytes(payload)
    with pytest.raises(depth.BandDepthDataError, match="SHA-256|digest|tamper"):
        depth.load_band_depth_cache(cache_path)


def test_alignment_is_latest_prior_exact_timestamp_eligible_and_stale_after_60s():
    first = "2026-04-01 00:00:08"
    second = "2026-04-01 00:01:48"
    series = depth.parse_book_depth_csv(
        _csv(_snapshot_rows(first, 100.0) + _snapshot_rows(second, 200.0, 100)),
        source_name="alignment.csv",
        expected_date=_DATE,
    )
    first_ms = _timestamp_ms(first)
    second_ms = _timestamp_ms(second)
    footprint_end_ms = np.array(
        [
            first_ms - 1,
            first_ms,
            first_ms + 60_000,
            first_ms + 60_001,
            second_ms - 1,
            second_ms,
        ],
        dtype=np.int64,
    )

    aligned = depth.align_depth(series, footprint_end_ms)

    np.testing.assert_array_equal(aligned.footprint_end_ms, footprint_end_ms)
    assert aligned.valid.tolist() == [False, True, True, False, False, True]
    assert aligned.timestamp_ms.tolist() == [
        -1,
        first_ms,
        first_ms,
        first_ms,
        first_ms,
        second_ms,
    ]
    assert aligned.staleness_ms.tolist() == [-1, 0, 60_000, 60_001, 99_999, 0]

    # The pre-first footprint cannot receive a future snapshot. Values that are
    # missing or too stale remain unusable rather than being future-backfilled.
    assert np.isnan(aligned.bid_depth[[0, 3, 4]]).all()
    assert np.isnan(aligned.ask_depth[[0, 3, 4]]).all()
    assert np.isnan(aligned.bid_notional[[0, 3, 4]]).all()
    assert np.isnan(aligned.ask_notional[[0, 3, 4]]).all()
    assert np.isnan(aligned.imbalance[[0, 3, 4]]).all()

    np.testing.assert_allclose(aligned.bid_depth[1], np.arange(1.0, 8.0))
    np.testing.assert_allclose(aligned.bid_depth[2], np.arange(1.0, 8.0))
    np.testing.assert_allclose(aligned.bid_depth[5], np.arange(101.0, 108.0))
    expected_imbalance = (np.arange(1.0, 8.0) - np.arange(11.0, 18.0)) / (
        np.arange(1.0, 8.0) + np.arange(11.0, 18.0)
    )
    np.testing.assert_allclose(aligned.imbalance[1], expected_imbalance)
    np.testing.assert_allclose(aligned.imbalance[2], expected_imbalance)
