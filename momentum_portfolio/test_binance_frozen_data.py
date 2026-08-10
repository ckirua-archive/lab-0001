import hashlib
import io
import json
import zipfile
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pytest

import binance_frozen_data as frozen


HEADER = (
    "agg_trade_id,price,quantity,first_trade_id,last_trade_id,"
    "transact_time,is_buyer_maker\n"
)


def _day_ms(day):
    return int(
        datetime.combine(date.fromisoformat(day), datetime.min.time(), tzinfo=timezone.utc)
        .timestamp()
        * 1000
    )


def _row(agg_id, price, quantity, timestamp_ms, buyer_maker="false"):
    return (
        f"{agg_id},{price},{quantity},{agg_id},{agg_id},"
        f"{timestamp_ms},{buyer_maker}\n"
    )


def _verified_archive(tmp_path, asset, day, rows):
    symbol = frozen.SYMBOLS[asset]
    key = frozen._expected_key(symbol, day)
    member = Path(key).name.removesuffix(".zip") + ".csv"
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member, HEADER + "".join(rows))
    archive_bytes = payload.getvalue()
    archive_path = tmp_path / asset / day / Path(key).name
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    archive_path.write_bytes(archive_bytes)
    digest = hashlib.sha256(archive_bytes).hexdigest()
    etag = hashlib.md5(archive_bytes, usedforsecurity=False).hexdigest()
    checksum_path = archive_path.with_name(archive_path.name + ".CHECKSUM")
    checksum_payload = f"{digest}  {archive_path.name}\n".encode()
    checksum_path.write_bytes(checksum_payload)
    spec = frozen._ObjectSpec(
        asset=asset,
        symbol=symbol,
        day=day,
        key=key,
        url="https://data.binance.vision/" + key,
        compressed_bytes=len(archive_bytes),
        etag=etag,
    )
    return frozen._VerifiedObject(
        spec=spec,
        archive_path=archive_path,
        checksum_path=checksum_path,
        published_sha256=digest,
        checksum_sha256=hashlib.sha256(checksum_payload).hexdigest(),
        observed_etag=etag,
    )


def _write_acquisition_metadata(spec, archive, checksum, observed_etag=None):
    if observed_etag is None:
        observed_etag = spec.etag
    checksum_payload = checksum.read_bytes()
    published = frozen._parse_checksum(checksum_payload, archive.name)
    metadata = {
        "key": spec.key,
        "url": spec.url,
        "compressed_bytes": spec.compressed_bytes,
        "pinned_etag": spec.etag,
        "observed_etag": observed_etag,
        "published_sha256": published,
        "checksum_url": spec.url + ".CHECKSUM",
        "checksum_sha256": hashlib.sha256(checksum_payload).hexdigest(),
    }
    metadata_path = archive.with_name(archive.name + ".metadata.json")
    metadata_path.write_text(json.dumps(metadata))
    return metadata_path


def _cached_object(tmp_path, rows):
    verified = _verified_archive(tmp_path / "source", "BTC", "2026-04-01", rows)
    root = tmp_path / "cache"
    archive = root / verified.spec.key
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_bytes(verified.archive_path.read_bytes())
    checksum = archive.with_name(archive.name + ".CHECKSUM")
    checksum.write_bytes(verified.checksum_path.read_bytes())
    _write_acquisition_metadata(verified.spec, archive, checksum)
    return verified.spec, root, archive, checksum


def _manifest_document(items, start="2026-04-01", end_exclusive="2026-04-02"):
    return {
        "loader_manifest": {
            "contract_version": 1,
            "source_id": "binance_vision_usdm_daily_aggtrades",
            "archive_format": "ZIP containing one CSV",
            "price_column": "price",
            "base_quantity_column": "quantity",
            "timestamp_column": "transact_time",
            "timestamp_unit": "milliseconds since Unix epoch UTC",
            "object_granularity": "one UTC day per symbol",
            "object_integrity": "Verify the adjacent .CHECKSUM published by Binance before parsing the full archive.",
            "aggressor_side_rule": "is_buyer_maker=false is buyer-initiated (+quantity); true is seller-initiated (-quantity)",
            "columns": list(frozen._COLUMNS),
            "symbols": dict(frozen.SYMBOLS),
            "required_date_interval": {
                "start": start,
                "end_exclusive": end_exclusive,
            },
            "objects": [
                {
                    "symbol": item.spec.symbol,
                    "date": item.spec.day,
                    "key": item.spec.key,
                    "url": item.spec.url,
                    "compressed_bytes": item.spec.compressed_bytes,
                    "etag": item.spec.etag,
                }
                for item in items
            ],
        }
    }


def test_public_loader_verifies_every_manifest_zip_and_preserves_asset_columns(
    tmp_path,
):
    base = _day_ms("2026-04-01")
    items = [
        _verified_archive(
            tmp_path / "source",
            asset,
            "2026-04-01",
            [
                _row(1, 10 * (column + 1), 1, base + 1000, "false"),
                _row(2, 20 * (column + 1), 3, base + 2000, "true"),
            ],
        )
        for column, asset in enumerate(frozen.ASSETS)
    ]
    document = _manifest_document(items)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(document))
    spec = frozen._validate_manifest(document)
    cache_dir = tmp_path / "external-cache"
    object_root = cache_dir / spec.fingerprint / "objects"
    for item in items:
        archive = object_root / item.spec.key
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(item.archive_path.read_bytes())
        archive.with_name(archive.name + ".CHECKSUM").write_bytes(
            item.checksum_path.read_bytes()
        )
        _write_acquisition_metadata(item.spec, archive, archive.with_name(archive.name + ".CHECKSUM"))

    data = frozen.load_frozen_market_data(
        manifest_path=manifest_path,
        cache_dir=cache_dir,
        acquire=False,
    )

    reused = frozen.load_frozen_market_data(
        manifest_path=manifest_path,
        cache_dir=cache_dir,
        acquire=False,
    )

    assert frozen.ASSETS == ("BTC", "ETH", "SOL", "HYPE")
    assert data.close_timestamps.tolist() == [base // 1000 + 300]
    assert data.price.shape == (1, 4)
    assert data.price[0].tolist() == pytest.approx([17.5, 35.0, 52.5, 70.0])
    assert data.trade_counts == {asset: 2 for asset in frozen.ASSETS}
    assert data.profile_group_counts == {asset: 0 for asset in frozen.ASSETS}
    assert data.provenance["verified_archive_count"] == 4
    assert data.provenance["all_checksums_verified"] is True
    assert data.provenance["aggressor_side_rule"] == (
        "is_buyer_maker=false is buyer-initiated (+quantity); "
        "true is seller-initiated (-quantity)"
    )
    assert set(data.provenance["archive_checksums"]) == {
        item.spec.key for item in items
    }
    assert np.array_equal(reused.close_timestamps, data.close_timestamps)
    assert np.array_equal(reused.price, data.price)



@pytest.mark.parametrize("etag", [None, "not-an-etag"])
def test_manifest_rejects_missing_or_malformed_etag(tmp_path, etag):
    base = _day_ms("2026-04-01")
    items = [
        _verified_archive(
            tmp_path, asset, "2026-04-01", [_row(1, 100, 1, base + 1000)]
        )
        for asset in frozen.ASSETS
    ]
    document = _manifest_document(items)
    document["loader_manifest"]["objects"][0]["etag"] = etag

    with pytest.raises(frozen.FrozenDataError, match="etag is missing or malformed"):
        frozen._validate_manifest(document)

def test_cached_archive_checksum_mismatch_is_rejected(tmp_path):
    base = _day_ms("2026-04-01")
    spec, root, archive, checksum = _cached_object(
        tmp_path, [_row(1, 100, 1, base + 1000)]
    )
    checksum.write_text(f"{'0' * 64}  {archive.name}\n")

    with pytest.raises(frozen.FrozenDataError, match="fails Binance checksum"):
        frozen._acquire_and_verify_object(spec, root, acquire=False)


def test_cached_archive_size_and_checksum_filename_substitution_are_rejected(tmp_path):
    base = _day_ms("2026-04-01")
    spec, root, archive, checksum = _cached_object(
        tmp_path, [_row(1, 100, 1, base + 1000)]
    )

    with pytest.raises(frozen.FrozenDataError, match="size does not match"):
        frozen._acquire_and_verify_object(
            replace(spec, compressed_bytes=spec.compressed_bytes + 1), root, acquire=False
        )

    checksum.write_text(
        f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  substituted.zip\n"
    )
    with pytest.raises(frozen.FrozenDataError, match="substituted object"):
        frozen._acquire_and_verify_object(spec, root, acquire=False)


def test_same_size_zip_with_self_authored_checksum_and_metadata_fails_pinned_md5(tmp_path):
    base = _day_ms("2026-04-01")
    spec, root, archive, checksum = _cached_object(
        tmp_path, [_row(1, 100, 1, base + 1000)]
    )
    replacement = bytearray(archive.read_bytes())
    replacement[10] ^= 1
    with zipfile.ZipFile(io.BytesIO(replacement)) as candidate:
        assert candidate.testzip() is None
    assert len(replacement) == spec.compressed_bytes
    archive.write_bytes(replacement)
    checksum.write_text(
        f"{hashlib.sha256(replacement).hexdigest()}  {archive.name}\n"
    )
    _write_acquisition_metadata(spec, archive, checksum)

    with pytest.raises(frozen.FrozenDataError, match="MD5 does not match pinned ETag"):
        frozen._acquire_and_verify_object(spec, root, acquire=False)


def test_zip_and_checksum_without_acquisition_metadata_cannot_bootstrap_trust(tmp_path):
    base = _day_ms("2026-04-01")
    spec, root, archive, checksum = _cached_object(
        tmp_path, [_row(1, 100, 1, base + 1000)]
    )
    replacement = b"x" * spec.compressed_bytes
    archive.write_bytes(replacement)
    checksum.write_text(f"{hashlib.sha256(replacement).hexdigest()}  {archive.name}\n")
    archive.with_name(archive.name + ".metadata.json").unlink()

    with pytest.raises(frozen.FrozenDataError, match="missing complete acquisition metadata"):
        frozen._acquire_and_verify_object(spec, root, acquire=False)


def test_multipart_etag_fails_offline_and_revalidates_cached_zip_online(
    tmp_path, monkeypatch
):
    base = _day_ms("2026-04-01")
    single_part, root, archive, checksum = _cached_object(
        tmp_path, [_row(1, 100, 1, base + 1000)]
    )
    spec = replace(single_part, etag=f"{single_part.etag}-2")
    checksum_payload = checksum.read_bytes()
    calls = []

    class Response(io.BytesIO):
        status = 200

        def __init__(self, payload, url, headers):
            super().__init__(payload)
            self._url = url
            self.headers = headers

        def geturl(self):
            return self._url

    def urlopen(request, timeout):
        calls.append((request.method, request.full_url))
        if request.full_url == spec.url:
            return Response(
                b"",
                spec.url,
                {
                    "Content-Length": str(spec.compressed_bytes),
                    "ETag": f'"{spec.etag}"',
                },
            )
        assert request.full_url == spec.url + ".CHECKSUM"
        return Response(checksum_payload, request.full_url, {})

    monkeypatch.setattr(frozen.urllib.request, "urlopen", urlopen)

    with pytest.raises(frozen.FrozenDataError, match="cannot be verified offline"):
        frozen._acquire_and_verify_object(spec, root, acquire=False)

    verified = frozen._acquire_and_verify_object(spec, root, acquire=True)

    assert verified.published_sha256 == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert verified.observed_etag == spec.etag
    assert calls == [
        ("HEAD", spec.url),
        ("GET", spec.url + ".CHECKSUM"),
    ]


def test_substituted_npz_and_self_authored_compact_metadata_cannot_change_returned_arrays(
    tmp_path,
):
    base = _day_ms("2026-04-01")
    items = [
        _verified_archive(
            tmp_path / "source",
            asset,
            "2026-04-01",
            [_row(1, 10 * (column + 1), 1, base + 1000)],
        )
        for column, asset in enumerate(frozen.ASSETS)
    ]
    document = _manifest_document(items)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(document))
    spec = frozen._validate_manifest(document)
    cache_dir = tmp_path / "external-cache"
    cache_base = cache_dir / spec.fingerprint
    object_root = cache_base / "objects"
    for item in items:
        archive = object_root / item.spec.key
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(item.archive_path.read_bytes())
        checksum = archive.with_name(archive.name + ".CHECKSUM")
        checksum.write_bytes(item.checksum_path.read_bytes())
        _write_acquisition_metadata(item.spec, archive, checksum)

    expected = frozen.load_frozen_market_data(
        manifest_path=manifest_path,
        cache_dir=cache_dir,
        acquire=False,
    )
    compact = cache_base / "frozen_market_data.npz"
    compact_metadata_path = cache_base / "frozen_market_data.json"
    with np.load(compact, allow_pickle=False) as cached:
        arrays = {name: cached[name].copy() for name in cached.files}
    arrays["price"][0, 0] += 1.0
    with compact.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    compact_metadata = json.loads(compact_metadata_path.read_text())
    compact_metadata["npz_sha256"] = hashlib.sha256(compact.read_bytes()).hexdigest()
    compact_metadata_path.write_text(json.dumps(compact_metadata))
    for item in items:
        archive = object_root / item.spec.key
        assert archive.with_name(archive.name + ".metadata.json").is_file()

    rebuilt = frozen.load_frozen_market_data(
        manifest_path=manifest_path,
        cache_dir=cache_dir,
        acquire=False,
    )

    assert np.array_equal(rebuilt.close_timestamps, expected.close_timestamps)
    assert np.array_equal(rebuilt.price, expected.price)
    np.testing.assert_equal(rebuilt.profile_center, expected.profile_center)
    np.testing.assert_equal(rebuilt.profile_dispersion, expected.profile_dispersion)
    assert rebuilt.trade_counts == expected.trade_counts
    assert rebuilt.profile_group_counts == expected.profile_group_counts


def test_cross_day_stream_order_is_stable_and_vwap_buckets_are_chronological(tmp_path):
    first_base = _day_ms("2026-04-01")
    second_base = _day_ms("2026-04-02")
    first = _verified_archive(
        tmp_path,
        "BTC",
        "2026-04-01",
        [
            _row(10, 100, 1, first_base + 86_100_000),
            _row(11, 110, 1, first_base + 86_200_000),
        ],
    )
    second = _verified_archive(
        tmp_path,
        "BTC",
        "2026-04-02",
        [
            _row(12, 200, 1, second_base + 1000),
            _row(13, 220, 1, second_base + 2000),
        ],
    )

    result = frozen._aggregate_symbol(
        [first, second], start_ms=first_base, end_ms=second_base + 86_400_000
    )

    assert np.all(np.diff(result.bucket_opens) > 0)
    assert result.bucket_opens.tolist() == [first_base // 1000 + 86_100, second_base // 1000]
    assert result.vwap.tolist() == pytest.approx([105.0, 210.0])
    assert result.trade_count == 4

    with pytest.raises(frozen.FrozenDataError, match="duplicate or reordered"):
        frozen._aggregate_symbol(
            [second, first],
            start_ms=first_base,
            end_ms=second_base + 86_400_000,
        )


@pytest.mark.parametrize("ids", [(1, 1), (2, 1)])
def test_duplicate_or_reordered_aggtrade_ids_are_rejected(tmp_path, ids):
    base = _day_ms("2026-04-01")
    item = _verified_archive(
        tmp_path,
        "BTC",
        "2026-04-01",
        [
            _row(ids[0], 100, 1, base + 1000),
            _row(ids[1], 101, 1, base + 2000),
        ],
    )

    with pytest.raises(frozen.FrozenDataError, match="duplicate.*reordered"):
        frozen._aggregate_symbol(
            [item], start_ms=base, end_ms=base + 86_400_000
        )


def test_five_minute_vwap_and_binance_aggressor_side_semantics(tmp_path):
    base = _day_ms("2026-04-01")
    item = _verified_archive(
        tmp_path,
        "BTC",
        "2026-04-01",
        [
            _row(1, 10, 1, base + 1000, "false"),
            _row(2, 20, 3, base + 2000, "true"),
        ],
    )

    result = frozen._aggregate_symbol(
        [item], start_ms=base, end_ms=base + 300_000
    )

    assert result.bucket_opens.tolist() == [base // 1000]
    assert result.vwap.tolist() == pytest.approx([17.5])
    assert result.signed_flow.tolist() == pytest.approx([-2.0])

    malformed = _verified_archive(
        tmp_path / "malformed",
        "BTC",
        "2026-04-01",
        [_row(1, 10, 1, base + 1000, "False")],
    )
    with pytest.raises(frozen.FrozenDataError, match="malformed is_buyer_maker"):
        frozen._aggregate_symbol(
            [malformed], start_ms=base, end_ms=base + 300_000
        )


def test_300_aggtrade_group_continues_across_daily_archives(tmp_path):
    first_base = _day_ms("2026-04-01")
    second_base = _day_ms("2026-04-02")
    first = _verified_archive(
        tmp_path,
        "BTC",
        "2026-04-01",
        [
            _row(agg_id, 100 + agg_id / 1000, 1, first_base + agg_id * 1000)
            for agg_id in range(1, 151)
        ],
    )
    second = _verified_archive(
        tmp_path,
        "BTC",
        "2026-04-02",
        [
            _row(agg_id, 100 + agg_id / 1000, 1, second_base + (agg_id - 150) * 1000)
            for agg_id in range(151, 301)
        ],
    )

    result = frozen._aggregate_symbol(
        [first, second], start_ms=first_base, end_ms=second_base + 86_400_000
    )

    assert result.trade_count == 300
    assert result.profile_group_count == 1
    assert result.dropped_incomplete_group_trades == 0


def test_profile_needs_48_complete_groups_and_waits_for_group_final_timestamp(tmp_path):
    base = _day_ms("2026-04-01")
    rows = []
    for index in range(14_399):
        agg_id = index + 1
        group = index // 300
        rows.append(_row(agg_id, 100 + group, 1, base + index * 20))
    # The 48th group's last aggTrade crosses the first five-minute close. A
    # forward-looking implementation would expose the 48-group profile early.
    rows.append(_row(14_400, 147, 1, base + 301_000))
    item = _verified_archive(tmp_path, "BTC", "2026-04-01", rows)

    result = frozen._aggregate_symbol(
        [item], start_ms=base, end_ms=base + 600_000
    )

    assert result.profile_group_count == 48
    assert result.profile_close_timestamps.tolist() == [
        base // 1000 + 300,
        base // 1000 + 600,
    ]
    assert np.isnan(result.profile_center[0])
    assert np.isnan(result.profile_dispersion[0])
    assert np.isfinite(result.profile_center[1])
    assert np.isfinite(result.profile_dispersion[1])
