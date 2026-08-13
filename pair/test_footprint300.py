import hashlib
import io
import json
import zipfile
from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

import footprint300 as footprint


_HEADER = (
    "agg_trade_id,price,quantity,first_trade_id,last_trade_id,"
    "transact_time,is_buyer_maker\n"
)
_ALL_SYMBOLS = {
    "BTC": "BTCUSDT",
    "ETH": "ETHUSDT",
    "SOL": "SOLUSDT",
    "HYPE": "HYPEUSDT",
}
_COLUMNS = (
    "agg_trade_id",
    "price",
    "quantity",
    "first_trade_id",
    "last_trade_id",
    "transact_time",
    "is_buyer_maker",
)


def _day_ms(day):
    return int(
        datetime.combine(date.fromisoformat(day), datetime.min.time(), tzinfo=timezone.utc)
        .timestamp()
        * 1000
    )


def _row(agg_id, price, quantity, timestamp_ms, buyer_maker=False):
    maker = "true" if buyer_maker else "false"
    return (
        f"{agg_id},{price},{quantity},{agg_id},{agg_id},"
        f"{timestamp_ms},{maker}\n"
    )


def _zip_bytes(symbol, day, rows):
    member = f"{symbol}-aggTrades-{day}.csv"
    payload = io.BytesIO()
    info = zipfile.ZipInfo(member, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr(info, _HEADER + "".join(rows))
    return payload.getvalue()


def _key(symbol, day):
    name = f"{symbol}-aggTrades-{day}.zip"
    return f"data/futures/um/daily/aggTrades/{symbol}/{name}"


def _canonical_sha(document):
    encoded = json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _source_fixture(tmp_path, rows_by_asset_day):
    tmp_path.mkdir(parents=True, exist_ok=True)
    days = sorted({day for days in rows_by_asset_day.values() for day in days})
    assert days
    assert days == [
        (date.fromisoformat(days[0]) + timedelta(days=offset)).isoformat()
        for offset in range(len(days))
    ]
    end_exclusive = (date.fromisoformat(days[-1]) + timedelta(days=1)).isoformat()

    archives = {}
    objects = []
    for asset, symbol in _ALL_SYMBOLS.items():
        for day in days:
            key = _key(symbol, day)
            if asset in footprint.ASSETS:
                payload = _zip_bytes(symbol, day, rows_by_asset_day[asset][day])
                archives[key] = payload
                compressed_bytes = len(payload)
                etag = hashlib.md5(payload, usedforsecurity=False).hexdigest()
            else:
                # The footprint contract must not acquire or verify ETH/SOL. Their
                # pinned manifest entries are deliberately not present in the cache.
                compressed_bytes = 1
                etag = "0" * 32
            objects.append(
                {
                    "symbol": symbol,
                    "date": day,
                    "key": key,
                    "url": "https://data.binance.vision/" + key,
                    "compressed_bytes": compressed_bytes,
                    "etag": etag,
                }
            )

    document = {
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
            "columns": list(_COLUMNS),
            "symbols": dict(_ALL_SYMBOLS),
            "required_date_interval": {
                "start": days[0],
                "end_exclusive": end_exclusive,
            },
            "objects": objects,
        }
    }
    fingerprint = _canonical_sha(document)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(document, sort_keys=True), encoding="utf-8")
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    cache_dir = tmp_path / "external-cache"

    for item in objects:
        payload = archives.get(item["key"])
        if payload is None:
            continue
        archive_path = cache_dir / fingerprint / "objects" / item["key"]
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        archive_path.write_bytes(payload)
        published_sha256 = hashlib.sha256(payload).hexdigest()
        checksum = archive_path.with_name(archive_path.name + ".CHECKSUM")
        checksum_payload = f"{published_sha256}  {archive_path.name}\n".encode()
        checksum.write_bytes(checksum_payload)
        metadata = {
            "key": item["key"],
            "url": item["url"],
            "compressed_bytes": item["compressed_bytes"],
            "pinned_etag": item["etag"],
            "observed_etag": item["etag"],
            "published_sha256": published_sha256,
            "checksum_url": item["url"] + ".CHECKSUM",
            "checksum_sha256": hashlib.sha256(checksum_payload).hexdigest(),
        }
        archive_path.with_name(archive_path.name + ".metadata.json").write_text(
            json.dumps(metadata, sort_keys=True), encoding="utf-8"
        )

    return manifest_path, cache_dir, fingerprint, manifest_sha256


def _constant_group(start_id, price, timestamp_ms, *, maker=False):
    return [
        _row(start_id + offset, price, "1", timestamp_ms, maker)
        for offset in range(300)
    ]


def _build(tmp_path, rows_by_asset_day):
    manifest, cache_dir, fingerprint, manifest_sha256 = _source_fixture(
        tmp_path, rows_by_asset_day
    )
    result = footprint.build_footprints(
        manifest_path=manifest, cache_dir=cache_dir, acquire=False
    )
    return result, fingerprint, manifest_sha256


def test_exact_groups_carry_across_zip_boundary_and_drop_only_final_tail(tmp_path):
    first_day = "2026-04-01"
    second_day = "2026-04-02"
    first_ms = _day_ms(first_day) + 86_399_000
    second_ms = _day_ms(second_day) + 250

    hype = []
    levels = (
        ("1.000", "5", False, 40),
        ("1.000", "5", True, 20),
        ("1.001", "20", True, 60),
        ("1.002", "40", False, 30),
        ("1.002", "40", True, 30),
        ("1.003", "20", False, 60),
        ("1.004", "15", False, 20),
        ("1.004", "15", True, 40),
    )
    agg_id = 1
    for price, quantity, maker, count in levels:
        for _ in range(count):
            timestamp = first_ms if len(hype) < 123 else second_ms
            hype.append(_row(agg_id, price, quantity, timestamp, maker))
            agg_id += 1
    hype_tail = [
        _row(301, "9.999", "1000", second_ms + 1, False),
        _row(302, "0.001", "1000", second_ms + 2, True),
    ]

    btc_first = [
        _row(i, "100.0", "10000", first_ms) for i in range(1, 124)
    ]
    btc_second = [
        _row(i, "100.0", "10000", second_ms) for i in range(124, 301)
    ]
    btc_second.extend(
        _row(i, "101.0", "25000", second_ms + 1, True)
        for i in range(301, 601)
    )
    rows = {
        "BTC": {first_day: btc_first, second_day: btc_second},
        "HYPE": {first_day: hype[:123], second_day: hype[123:] + hype_tail},
    }
    built, _, _ = _build(tmp_path, rows)

    assert footprint.ASSETS == ("BTC", "HYPE")
    assert footprint.TICK_SIZES == {"BTC": 0.1, "HYPE": 0.001}
    assert set(built) == set(footprint.ASSETS)
    series = built["HYPE"]
    assert isinstance(series, footprint.FootprintSeries)
    assert all(getattr(series, name).shape == (1,) for name in series.__dataclass_fields__)
    assert series.end_ts.tolist() == [second_ms]
    assert series.open.tolist() == pytest.approx([1.000])
    assert series.high.tolist() == pytest.approx([1.004])
    assert series.low.tolist() == pytest.approx([1.000])
    assert series.close.tolist() == pytest.approx([1.004])
    assert series.volume.tolist() == pytest.approx([6000.0])
    assert series.vwap.tolist() == pytest.approx([1.0022])
    assert series.buy_volume.tolist() == pytest.approx([2900.0])
    assert series.sell_volume.tolist() == pytest.approx([3100.0])
    assert series.delta.tolist() == pytest.approx([-200.0])
    assert series.poc.tolist() == pytest.approx([1.002])
    assert series.val.tolist() == pytest.approx([1.001])
    assert series.vah.tolist() == pytest.approx([1.003])
    assert series.sell_low.tolist() == pytest.approx([1.000])
    assert series.buy_high.tolist() == pytest.approx([1.004])
    assert series.largest_gap_ticks.tolist() == [0]
    assert np.isnan(series.largest_gap_low[0])
    assert np.isnan(series.largest_gap_high[0])
    assert series.hour_utc.tolist() == [0]
    assert series.session_id.tolist() == [0]
    btc_series = built["BTC"]
    assert btc_series.end_ts.shape == (2,)
    assert np.isnan(btc_series.sell_low[0])
    assert btc_series.buy_high[0] == pytest.approx(100.0)
    assert btc_series.sell_low[1] == pytest.approx(101.0)
    assert np.isnan(btc_series.buy_high[1])
    with pytest.raises(FrozenInstanceError):
        series.volume = np.empty(0)


def test_poc_ties_use_vwap_then_lower_price_and_gap_is_untraded_tick_run(tmp_path):
    day = "2026-04-01"
    timestamp = _day_ms(day) + 1_000

    btc = []
    btc.extend(_row(i, "100.0", "1", timestamp) for i in range(1, 101))
    btc.extend(_row(i, "100.2", "1", timestamp) for i in range(101, 201))
    btc.extend(_row(i, "100.4", "0.1", timestamp) for i in range(201, 301))

    hype = []
    agg_id = 1
    for price, quantity, count in (
        ("1.000", "2.5", 80),
        ("1.001", "3.75", 80),
        ("1.005", "3.75", 80),
        ("1.008", "2", 60),
    ):
        hype.extend(
            _row(i, price, quantity, timestamp)
            for i in range(agg_id, agg_id + count)
        )
        agg_id += count

    built, _, _ = _build(tmp_path, {"BTC": {day: btc}, "HYPE": {day: hype}})

    # Equal maximum-volume BTC bins are resolved by proximity to VWAP.
    assert built["BTC"].vwap[0] == pytest.approx(100.11428571428571)
    assert built["BTC"].poc[0] == pytest.approx(100.2)
    # HYPE has two equally close maximum bins around VWAP; lower price wins.
    assert built["HYPE"].vwap[0] == pytest.approx(1.003)
    assert built["HYPE"].poc[0] == pytest.approx(1.001)
    assert built["HYPE"].largest_gap_low[0] == pytest.approx(1.002)
    assert built["HYPE"].largest_gap_high[0] == pytest.approx(1.004)
    assert built["HYPE"].largest_gap_ticks[0] == 3


def test_equal_timestamps_keep_csv_order_and_duplicate_or_reordered_ids_fail(tmp_path):
    first_day = "2026-04-01"
    second_day = "2026-04-02"
    first_ms = _day_ms(first_day) + 86_399_000
    second_ms = _day_ms(second_day)
    ordered = [
        _row(i, "100.0" if i == 1 else "100.1" if i == 300 else "100.2", "1", first_ms)
        for i in range(1, 151)
    ] + [
        _row(i, "100.1" if i == 300 else "100.2", "1", second_ms)
        for i in range(151, 301)
    ]
    hype_first = [
        _row(i, "1.000", "1", first_ms) for i in range(1, 151)
    ]
    hype_second = [
        _row(i, "1.000", "1", second_ms) for i in range(151, 301)
    ]
    valid_rows = {
        "BTC": {first_day: ordered[:150], second_day: ordered[150:]},
        "HYPE": {first_day: hype_first, second_day: hype_second},
    }
    built, _, _ = _build(tmp_path / "stable", valid_rows)
    assert built["BTC"].open[0] == pytest.approx(100.0)
    assert built["BTC"].close[0] == pytest.approx(100.1)

    duplicate = list(ordered)
    duplicate[150] = _row(150, "100.2", "1", second_ms)
    invalid_rows = {
        "BTC": {first_day: duplicate[:150], second_day: duplicate[150:]},
        "HYPE": {first_day: hype_first, second_day: hype_second},
    }
    manifest, cache_dir, _, _ = _source_fixture(tmp_path / "duplicate", invalid_rows)
    with pytest.raises(footprint.FootprintDataError, match="duplicate|order|increasing"):
        footprint.build_footprints(
            manifest_path=manifest, cache_dir=cache_dir, acquire=False
        )

    reordered = list(ordered)
    reordered[150], reordered[151] = reordered[151], reordered[150]
    reordered_rows = {
        "BTC": {first_day: reordered[:150], second_day: reordered[150:]},
        "HYPE": {first_day: hype_first, second_day: hype_second},
    }
    manifest, cache_dir, _, _ = _source_fixture(
        tmp_path / "reordered", reordered_rows
    )
    with pytest.raises(footprint.FootprintDataError, match="duplicate|order|increasing"):
        footprint.build_footprints(
            manifest_path=manifest, cache_dir=cache_dir, acquire=False
        )


@pytest.mark.parametrize(
    ("asset", "off_tick"), (("BTC", "100.05"), ("HYPE", "1.0005"))
)
def test_price_strings_must_map_exactly_to_configured_integer_ticks(
    tmp_path, asset, off_tick
):
    day = "2026-04-01"
    timestamp = _day_ms(day) + 1_000
    rows = {
        "BTC": {day: _constant_group(1, "100.0", timestamp)},
        "HYPE": {day: _constant_group(1, "1.000", timestamp)},
    }
    rows[asset][day][149] = _row(150, off_tick, "1", timestamp)
    manifest, cache_dir, _, _ = _source_fixture(tmp_path, rows)

    with pytest.raises(footprint.FootprintDataError, match="tick|price"):
        footprint.build_footprints(
            manifest_path=manifest, cache_dir=cache_dir, acquire=False
        )


def test_utc_session_boundaries_use_footprint_end_timestamp(tmp_path):
    day = "2026-04-01"
    base = _day_ms(day)
    end_times = (
        base + (7 * 60 + 59) * 60_000,
        base + 8 * 60 * 60_000,
        base + 13 * 60 * 60_000,
        base + 21 * 60 * 60_000,
    )
    rows = {}
    for asset, price in (("BTC", "100.0"), ("HYPE", "1.000")):
        groups = []
        for group, timestamp in enumerate(end_times):
            groups.extend(_constant_group(group * 300 + 1, price, timestamp))
        rows[asset] = {day: groups}

    built, _, _ = _build(tmp_path, rows)

    for asset in footprint.ASSETS:
        assert built[asset].end_ts.tolist() == list(end_times)
        assert built[asset].hour_utc.tolist() == [7, 8, 13, 21]
        assert built[asset].session_id.tolist() == [0, 1, 2, 3]


def test_schema_v3_flow_speed_notional_and_side_empty_contracts(tmp_path):
    day = "2026-04-01"
    start_ms = _day_ms(day) + 1_000

    btc = [
        _row(
            agg_id,
            "100.0",
            "4" if agg_id == 150 else "2",
            start_ms if agg_id == 1 else start_ms + 1_000,
            False,
        )
        for agg_id in range(1, 151)
    ]
    btc.extend(
        _row(
            agg_id,
            "100.0",
            "6" if agg_id == 300 else "3",
            start_ms + 2_500 if agg_id == 300 else start_ms + 1_000,
            True,
        )
        for agg_id in range(151, 301)
    )
    # Same-millisecond one-sided footprints exercise both the finite-rate
    # denominator floor and undefined statistics on each empty aggressor side.
    hype = _constant_group(1, "1.000", start_ms)
    hype.extend(
        _constant_group(301, "1.000", start_ms + 100, maker=True)
    )

    built, _, _ = _build(
        tmp_path, {"BTC": {day: btc}, "HYPE": {day: hype}}
    )

    expected_v3_fields = (
        "start_ms",
        "end_ms",
        "duration_ms",
        "buy_count",
        "sell_count",
        "notional",
        "buy_notional",
        "sell_notional",
        "notional_delta",
        "mean_buy_size",
        "mean_sell_size",
        "max_buy_size",
        "max_sell_size",
        "trades_per_second",
        "volume_per_second",
        "notional_per_second",
    )
    assert footprint.FEATURE_SCHEMA_VERSION == 3
    assert tuple(built["BTC"].__dataclass_fields__)[-len(expected_v3_fields) :] == (
        expected_v3_fields
    )

    btc_series = built["BTC"]
    for name in ("start_ms", "end_ms", "duration_ms", "buy_count", "sell_count"):
        assert getattr(btc_series, name).dtype == np.dtype(np.int64)
    for name in expected_v3_fields[5:]:
        assert getattr(btc_series, name).dtype == np.dtype(np.float64)
    assert btc_series.start_ms.tolist() == [start_ms]
    assert btc_series.end_ms.tolist() == [start_ms + 2_500]
    assert btc_series.end_ts.tolist() == btc_series.end_ms.tolist()
    assert btc_series.duration_ms.tolist() == pytest.approx([2_500.0])
    assert btc_series.buy_count.tolist() == [150]
    assert btc_series.sell_count.tolist() == [150]
    assert btc_series.buy_volume.tolist() == pytest.approx([302.0])
    assert btc_series.sell_volume.tolist() == pytest.approx([453.0])
    assert btc_series.notional.tolist() == pytest.approx([75_500.0])
    assert btc_series.buy_notional.tolist() == pytest.approx([30_200.0])
    assert btc_series.sell_notional.tolist() == pytest.approx([45_300.0])
    assert btc_series.notional_delta.tolist() == pytest.approx([-15_100.0])
    assert btc_series.mean_buy_size.tolist() == pytest.approx([302.0 / 150.0])
    assert btc_series.mean_sell_size.tolist() == pytest.approx([453.0 / 150.0])
    assert btc_series.max_buy_size.tolist() == pytest.approx([4.0])
    assert btc_series.max_sell_size.tolist() == pytest.approx([6.0])
    assert btc_series.trades_per_second.tolist() == pytest.approx([120.0])
    assert btc_series.volume_per_second.tolist() == pytest.approx([302.0])
    assert btc_series.notional_per_second.tolist() == pytest.approx([30_200.0])

    hype_series = built["HYPE"]
    assert hype_series.start_ms.tolist() == [start_ms, start_ms + 100]
    assert hype_series.end_ms.tolist() == [start_ms, start_ms + 100]
    assert hype_series.duration_ms.tolist() == [0, 0]
    assert hype_series.buy_count.tolist() == [300, 0]
    assert hype_series.sell_count.tolist() == [0, 300]
    assert hype_series.notional.tolist() == pytest.approx([300.0, 300.0])
    assert hype_series.buy_notional.tolist() == pytest.approx([300.0, 0.0])
    assert hype_series.sell_notional.tolist() == pytest.approx([0.0, 300.0])
    assert hype_series.notional_delta.tolist() == pytest.approx([300.0, -300.0])
    assert hype_series.mean_buy_size[0] == pytest.approx(1.0)
    assert hype_series.max_buy_size[0] == pytest.approx(1.0)
    assert np.isnan(hype_series.mean_sell_size[0])
    assert np.isnan(hype_series.max_sell_size[0])
    assert np.isnan(hype_series.mean_buy_size[1])
    assert np.isnan(hype_series.max_buy_size[1])
    assert hype_series.mean_sell_size[1] == pytest.approx(1.0)
    assert hype_series.max_sell_size[1] == pytest.approx(1.0)
    expected_rates = np.full((2, 3), 300_000.0)
    observed_rates = np.column_stack(
        (
            hype_series.trades_per_second,
            hype_series.volume_per_second,
            hype_series.notional_per_second,
        )
    )
    np.testing.assert_allclose(observed_rates, expected_rates)
    # Floating summation can place an all-equal side mean one ULP above its
    # observed maximum; validation accepts only that numerically equal case.
    one_ulp_high = np.nextafter(1.0, np.inf)
    tolerated = replace(
        hype_series,
        mean_buy_size=np.array([one_ulp_high, np.nan]),
        max_buy_size=np.array([1.0, np.nan]),
    )
    assert tolerated.mean_buy_size[0] == one_ulp_high
    with pytest.raises(footprint.FootprintDataError, match="size summaries"):
        replace(
            hype_series,
            mean_buy_size=np.array([1.001, np.nan]),
            max_buy_size=np.array([1.0, np.nan]),
        )
    assert np.isfinite(observed_rates).all()


def test_cache_metadata_digest_round_trip_and_tamper_rejection(tmp_path):
    day = "2026-04-01"
    timestamp = _day_ms(day) + 1_000
    rows = {
        "BTC": {day: _constant_group(1, "100.0", timestamp)},
        "HYPE": {day: _constant_group(1, "1.000", timestamp)},
    }
    built, fingerprint, manifest_sha256 = _build(tmp_path / "source", rows)
    cache_path = tmp_path / "derived" / "footprint300.npz"

    metadata = footprint.save_footprint_cache(
        cache_path,
        built,
        manifest_fingerprint=fingerprint,
        manifest_sha256=manifest_sha256,
    )
    sidecar_path = cache_path.with_suffix(".json")
    raw_sidecar = sidecar_path.read_bytes()
    sidecar = json.loads(raw_sidecar)

    assert metadata == sidecar
    assert metadata["manifest_fingerprint"] == fingerprint
    assert metadata["manifest_sha256"] == manifest_sha256
    assert metadata["assets"] == ["BTC", "HYPE"]
    assert metadata["asset_counts"] == {"BTC": 1, "HYPE": 1}
    assert isinstance(metadata["cache_schema_version"], int)
    assert metadata["cache_schema_version"] == footprint.FEATURE_SCHEMA_VERSION == 3
    assert metadata["feature_schema_version"] == footprint.FEATURE_SCHEMA_VERSION
    assert metadata["feature_schema"]
    expected_schema_sha = hashlib.sha256(
        json.dumps(
            metadata["feature_schema"], sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    assert metadata["feature_schema_sha256"] == expected_schema_sha
    assert metadata["npz_sha256"] == hashlib.sha256(cache_path.read_bytes()).hexdigest()

    v2_metadata = dict(sidecar)
    v2_metadata["cache_schema_version"] = 2
    v2_metadata["feature_schema_version"] = 2
    sidecar_path.write_text(json.dumps(v2_metadata), encoding="utf-8")
    with pytest.raises(footprint.FootprintDataError, match="schema version"):
        footprint.load_footprint_cache(
            cache_path, manifest_fingerprint=fingerprint
        )
    sidecar_path.write_bytes(raw_sidecar)

    loaded = footprint.load_footprint_cache(
        cache_path, manifest_fingerprint=fingerprint
    )
    assert set(loaded) == set(built)
    for asset in footprint.ASSETS:
        for name in built[asset].__dataclass_fields__:
            expected = getattr(built[asset], name)
            observed = getattr(loaded[asset], name)
            np.testing.assert_array_equal(observed, expected)
            assert observed.flags.writeable is False
    with pytest.raises(
        footprint.FootprintDataError, match="different source manifest|fingerprint"
    ):
        footprint.load_footprint_cache(
            cache_path, manifest_fingerprint="0" * 64
        )


    payload = bytearray(cache_path.read_bytes())
    payload[len(payload) // 2] ^= 1
    cache_path.write_bytes(payload)
    with pytest.raises(footprint.FootprintDataError, match="SHA-256|digest|tamper"):
        footprint.load_footprint_cache(
            cache_path, manifest_fingerprint=fingerprint
        )
