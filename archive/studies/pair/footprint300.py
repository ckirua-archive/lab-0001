#!/usr/bin/env python3
"""Verified 300-aggTrade BTC/HYPE footprint dataset builder.

The source is Binance Vision USD-M daily ``aggTrades``.  Daily ZIP members are
streamed in manifest order and a partial 300-trade group is deliberately kept
across archive boundaries.  This module contains data construction only; it
makes no queue, fill, or strategy-performance claims.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, fields
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, DecimalException
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import sys
from types import MappingProxyType
from typing import Any, Iterator, Mapping, Sequence
import zipfile

import numpy as np

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from momentum_portfolio import binance_frozen_data as _source

ASSETS = ("BTC", "HYPE")
TICK_SIZES = {"BTC": 0.1, "HYPE": 0.001}
SYMBOLS = {asset: f"{asset}USDT" for asset in ASSETS}
TRADES_PER_FOOTPRINT = 300
FEATURE_SCHEMA_VERSION = 3
SESSION_NAMES = ("Asia", "London", "US", "Off")
_DEFAULT_MANIFEST = (
    Path(__file__).resolve().parents[1]
    / "momentum_portfolio"
    / "untouched_window_assessment.json"
)
_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_ETAG_RE = re.compile(r"[0-9a-fA-F]{32}(?:-[1-9][0-9]*)?")
_COLUMNS = (
    "agg_trade_id",
    "price",
    "quantity",
    "first_trade_id",
    "last_trade_id",
    "transact_time",
    "is_buyer_maker",
)
_ARRAY_DTYPES: Mapping[str, Any] = MappingProxyType(
    {
        "end_ts": np.int64,
        "open": np.float64,
        "high": np.float64,
        "low": np.float64,
        "close": np.float64,
        "vwap": np.float64,
        "volume": np.float64,
        "buy_volume": np.float64,
        "sell_volume": np.float64,
        "delta": np.float64,
        "poc": np.float64,
        "vah": np.float64,
        "val": np.float64,
        "sell_low": np.float64,
        "buy_high": np.float64,
        "largest_gap_low": np.float64,
        "largest_gap_high": np.float64,
        "largest_gap_ticks": np.int64,
        "hour_utc": np.uint8,
        "session_id": np.uint8,
        "start_ms": np.int64,
        "end_ms": np.int64,
        "duration_ms": np.int64,
        "buy_count": np.int64,
        "sell_count": np.int64,
        "notional": np.float64,
        "buy_notional": np.float64,
        "sell_notional": np.float64,
        "notional_delta": np.float64,
        "mean_buy_size": np.float64,
        "mean_sell_size": np.float64,
        "max_buy_size": np.float64,
        "max_sell_size": np.float64,
        "trades_per_second": np.float64,
        "volume_per_second": np.float64,
        "notional_per_second": np.float64,
    }
)
_FEATURE_SCHEMA = tuple((name, np.dtype(dtype).name) for name, dtype in _ARRAY_DTYPES.items())
_FEATURE_SCHEMA_SHA256 = hashlib.sha256(
    json.dumps(_FEATURE_SCHEMA, separators=(",", ":")).encode("ascii")
).hexdigest()
_FLOW_FEATURE_METADATA: Mapping[str, Any] = MappingProxyType(
    {
        "trade_group_size": TRADES_PER_FOOTPRINT,
        "transaction_timestamp_unit": "milliseconds",
        "duration_definition": "raw last-minus-first transaction milliseconds",
        "rate_duration_floor_ms": 1,
        "notional_definition": "sum of each aggTrade price times quantity",
        "buyer_aggressor_when_is_buyer_maker": False,
    }
)


class FootprintDataError(ValueError):
    """The footprint input or cache cannot be verified against its contract."""


def _readonly_array(value: Any, dtype: Any) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True, order="C")
    if result.ndim != 1:
        raise FootprintDataError("FootprintSeries arrays must be one-dimensional")
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class FootprintSeries:
    end_ts: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    vwap: np.ndarray
    volume: np.ndarray
    buy_volume: np.ndarray
    sell_volume: np.ndarray
    delta: np.ndarray
    poc: np.ndarray
    vah: np.ndarray
    val: np.ndarray
    sell_low: np.ndarray
    buy_high: np.ndarray
    largest_gap_low: np.ndarray
    largest_gap_high: np.ndarray
    largest_gap_ticks: np.ndarray
    hour_utc: np.ndarray
    session_id: np.ndarray
    start_ms: np.ndarray
    end_ms: np.ndarray
    duration_ms: np.ndarray
    buy_count: np.ndarray
    sell_count: np.ndarray
    notional: np.ndarray
    buy_notional: np.ndarray
    sell_notional: np.ndarray
    notional_delta: np.ndarray
    mean_buy_size: np.ndarray
    mean_sell_size: np.ndarray
    max_buy_size: np.ndarray
    max_sell_size: np.ndarray
    trades_per_second: np.ndarray
    volume_per_second: np.ndarray
    notional_per_second: np.ndarray

    def __post_init__(self) -> None:
        lengths: set[int] = set()
        for item in fields(self):
            array = _readonly_array(getattr(self, item.name), _ARRAY_DTYPES[item.name])
            object.__setattr__(self, item.name, array)
            lengths.add(array.size)
        if len(lengths) != 1:
            raise FootprintDataError("FootprintSeries arrays have unequal lengths")
        if self.end_ts.size and np.any(np.diff(self.end_ts) < 0):
            raise FootprintDataError("footprint end timestamps are reordered")
        if np.any(self.largest_gap_ticks < 0):
            raise FootprintDataError("largest gap tick counts cannot be negative")
        if np.any(self.hour_utc > 23) or np.any(self.session_id > 3):
            raise FootprintDataError("hour/session features are outside their fixed ranges")
        if np.any(self.start_ms > self.end_ms):
            raise FootprintDataError("footprint transaction timestamps are reversed")
        if not np.array_equal(self.end_ms, self.end_ts):
            raise FootprintDataError("end_ms must retain the end_ts transaction milliseconds")
        if not np.array_equal(self.duration_ms, self.end_ms - self.start_ms):
            raise FootprintDataError("duration_ms must be raw last-minus-first transaction milliseconds")
        if np.any(self.buy_count < 0) or np.any(self.sell_count < 0):
            raise FootprintDataError("aggressor-side counts cannot be negative")
        if np.any(self.buy_count + self.sell_count != TRADES_PER_FOOTPRINT):
            raise FootprintDataError("aggressor-side counts must total 300 aggTrades")
        finite_nonnegative = (
            self.notional,
            self.buy_notional,
            self.sell_notional,
            self.trades_per_second,
            self.volume_per_second,
            self.notional_per_second,
        )
        if any(np.any(~np.isfinite(value)) or np.any(value < 0.0) for value in finite_nonnegative):
            raise FootprintDataError("notional and rate features must be finite and nonnegative")
        if not np.allclose(
            self.notional_delta,
            self.buy_notional - self.sell_notional,
            rtol=1e-12,
            atol=0.0,
        ):
            raise FootprintDataError("notional_delta is inconsistent with aggressor-side notional")
        duration_seconds = np.maximum(self.duration_ms, 1).astype(np.float64) / 1000.0
        expected_rates = (
            np.full(len(self), TRADES_PER_FOOTPRINT, dtype=np.float64) / duration_seconds,
            self.volume / duration_seconds,
            self.notional / duration_seconds,
        )
        observed_rates = (
            self.trades_per_second,
            self.volume_per_second,
            self.notional_per_second,
        )
        if any(
            not np.allclose(observed, expected, rtol=1e-12, atol=0.0)
            for observed, expected in zip(observed_rates, expected_rates)
        ):
            raise FootprintDataError("rate features are inconsistent with max(duration_ms, 1 ms)")
        side_features = (
            (self.buy_count, self.mean_buy_size, self.max_buy_size),
            (self.sell_count, self.mean_sell_size, self.max_sell_size),
        )
        for counts, means, maxima in side_features:
            empty = counts == 0
            if np.any(~np.isnan(means[empty])) or np.any(~np.isnan(maxima[empty])):
                raise FootprintDataError("empty aggressor sides must have NaN size summaries")
            populated = ~empty
            below_mean = maxima[populated] < means[populated]
            materially_below_mean = below_mean & ~np.isclose(
                maxima[populated], means[populated], rtol=1e-12, atol=0.0
            )
            if (
                np.any(~np.isfinite(means[populated]))
                or np.any(~np.isfinite(maxima[populated]))
                or np.any(means[populated] <= 0.0)
                or np.any(materially_below_mean)
            ):
                raise FootprintDataError("populated aggressor-side size summaries are invalid")

    def __len__(self) -> int:
        return int(self.end_ts.size)


@dataclass(frozen=True, slots=True)
class _Manifest:
    raw_sha256: str
    fingerprint: str
    start: date
    end_exclusive: date
    objects: tuple[Any, ...]
    source_id: str
    aggressor_side_rule: str


@dataclass(frozen=True, slots=True)
class _Trade:
    agg_id: int
    tick: int
    quantity: float
    transact_time: int
    buyer_maker: bool


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _iso_date(value: Any, field: str) -> date:
    if not isinstance(value, str):
        raise FootprintDataError(f"{field} must be an ISO date")
    try:
        result = date.fromisoformat(value)
    except ValueError as exc:
        raise FootprintDataError(f"invalid {field}: {value!r}") from exc
    if result.isoformat() != value:
        raise FootprintDataError(f"non-canonical {field}: {value!r}")
    return result


def _dates(start: date, end: date) -> tuple[date, ...]:
    return tuple(start + timedelta(days=i) for i in range((end - start).days))


def _load_manifest(path: str | os.PathLike[str]) -> _Manifest:
    manifest_path = Path(path).expanduser().resolve()
    try:
        raw = manifest_path.read_bytes()
        document = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FootprintDataError(f"cannot read valid manifest {manifest_path}: {exc}") from exc
    if not isinstance(document, Mapping) or not isinstance(document.get("loader_manifest"), Mapping):
        raise FootprintDataError("manifest has no loader_manifest object")
    loader = document["loader_manifest"]
    exact = {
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
    }
    for field_name, expected in exact.items():
        if loader.get(field_name) != expected:
            raise FootprintDataError(f"manifest {field_name} is missing or substituted")
    if tuple(loader.get("columns", ())) != _COLUMNS:
        raise FootprintDataError("manifest aggTrades columns are missing, reordered, or substituted")
    symbols = loader.get("symbols")
    if not isinstance(symbols, Mapping) or any(symbols.get(a) != SYMBOLS[a] for a in ASSETS):
        raise FootprintDataError("manifest BTC/HYPE symbols are missing or substituted")
    interval = loader.get("required_date_interval")
    if not isinstance(interval, Mapping):
        raise FootprintDataError("manifest required_date_interval is missing")
    start = _iso_date(interval.get("start"), "required_date_interval.start")
    end = _iso_date(interval.get("end_exclusive"), "required_date_interval.end_exclusive")
    if end <= start:
        raise FootprintDataError("required date interval is empty or reversed")
    raw_objects = loader.get("objects")
    if not isinstance(raw_objects, list):
        raise FootprintDataError("manifest objects must be a list")

    selected: list[Any] = []
    selected_raw: list[Mapping[str, Any]] = []
    for item in raw_objects:
        if isinstance(item, Mapping) and item.get("symbol") in SYMBOLS.values():
            selected_raw.append(item)
    expected_pairs = [(asset, day.isoformat()) for asset in ASSETS for day in _dates(start, end)]
    if len(selected_raw) != len(expected_pairs):
        raise FootprintDataError("manifest is missing or duplicates required BTC/HYPE daily objects")
    seen: set[str] = set()
    for index, (item, (asset, day)) in enumerate(zip(selected_raw, expected_pairs)):
        symbol = SYMBOLS[asset]
        if item.get("symbol") != symbol or item.get("date") != day:
            raise FootprintDataError(
                f"BTC/HYPE manifest object {index} is missing, duplicated, or reordered"
            )
        key = _source._expected_key(symbol, day)
        if item.get("key") != key or key in seen:
            raise FootprintDataError(f"BTC/HYPE manifest object {index} key is duplicated or substituted")
        seen.add(key)
        try:
            url = _source._object_url(item.get("url"), key)
            size = _source._plain_int(
                item.get("compressed_bytes"), f"objects[{index}].compressed_bytes", 1
            )
        except _source.FrozenDataError as exc:
            raise FootprintDataError(str(exc)) from exc
        etag = item.get("etag")
        if not isinstance(etag, str) or not _ETAG_RE.fullmatch(etag):
            raise FootprintDataError(f"objects[{index}].etag is missing or malformed")
        selected.append(_source._ObjectSpec(asset, symbol, day, key, url, size, etag.lower()))
    return _Manifest(
        hashlib.sha256(raw).hexdigest(),
        hashlib.sha256(_canonical_json(document)).hexdigest(),
        start,
        end,
        tuple(selected),
        exact["source_id"],
        exact["aggressor_side_rule"],
    )


def _cache_root(cache_dir: str | os.PathLike[str] | None) -> Path:
    if cache_dir is None:
        xdg = os.environ.get("XDG_CACHE_HOME")
        root = (Path(xdg).expanduser() if xdg else Path.home() / ".cache") / "pair" / "footprint300"
    else:
        root = Path(cache_dir).expanduser()
    result = root.resolve()
    try:
        result.relative_to(_REPOSITORY_ROOT)
    except ValueError:
        return result
    raise FootprintDataError("footprint and acquisition caches must live outside the repository")


def _parse_nonnegative_int(value: str, field: str, key: str, row: int) -> int:
    if not value or value.strip() != value or not value.isascii():
        raise FootprintDataError(f"malformed {field} in {key} row {row}")
    try:
        parsed = int(value, 10)
    except ValueError as exc:
        raise FootprintDataError(f"malformed {field} in {key} row {row}") from exc
    if parsed < 0:
        raise FootprintDataError(f"negative {field} in {key} row {row}")
    return parsed


def _parse_quantity(value: str, key: str, row: int) -> float:
    if not value or value.strip() != value or not value.isascii():
        raise FootprintDataError(f"malformed quantity in {key} row {row}")
    try:
        result = float(value)
    except ValueError as exc:
        raise FootprintDataError(f"malformed quantity in {key} row {row}") from exc
    if not math.isfinite(result) or result <= 0.0:
        raise FootprintDataError(f"non-positive or non-finite quantity in {key} row {row}")
    return result


def _price_tick(value: str, asset: str, key: str, row: int) -> int:
    if not value or value.strip() != value or not value.isascii():
        raise FootprintDataError(f"malformed price in {key} row {row}")
    try:
        price = Decimal(value)
        scaled = price / Decimal(str(TICK_SIZES[asset]))
        integral = scaled.to_integral_value()
        valid = price.is_finite() and price > 0 and scaled == integral
    except (DecimalException, ValueError) as exc:
        raise FootprintDataError(f"malformed price in {key} row {row}") from exc
    if not valid:
        raise FootprintDataError(
            f"price does not map exactly to the configured {asset} tick in {key} row {row}"
        )
    if integral > Decimal(9_223_372_036_854_775_807):
        raise FootprintDataError(f"price tick is outside int64 range in {key} row {row}")
    return int(integral)


def _iter_archive(item: Any) -> Iterator[_Trade]:
    spec = item.spec
    member = Path(spec.key).name.removesuffix(".zip") + ".csv"
    day_start = int(
        datetime.combine(date.fromisoformat(spec.day), datetime.min.time(), tzinfo=timezone.utc).timestamp()
        * 1000
    )
    day_end = day_start + 86_400_000
    try:
        with zipfile.ZipFile(item.archive_path) as archive:
            infos = archive.infolist()
            if len(infos) != 1 or infos[0].filename != member or infos[0].is_dir():
                raise FootprintDataError(
                    f"archive member is missing, duplicated, or substituted for {spec.key}"
                )
            info = infos[0]
            if info.flag_bits & 1 or info.compress_type not in (
                zipfile.ZIP_STORED,
                zipfile.ZIP_DEFLATED,
            ):
                raise FootprintDataError(f"encrypted or unsupported ZIP member for {spec.key}")
            with archive.open(info) as raw, io.TextIOWrapper(
                raw, encoding="utf-8-sig", newline=""
            ) as text:
                reader = csv.reader(text, strict=True)
                try:
                    header = next(reader)
                except StopIteration as exc:
                    raise FootprintDataError(f"empty CSV in {spec.key}") from exc
                if tuple(header) != _COLUMNS:
                    raise FootprintDataError(
                        f"CSV columns are missing, reordered, or substituted in {spec.key}"
                    )
                count = 0
                for row_number, row in enumerate(reader, 2):
                    if len(row) != 7:
                        raise FootprintDataError(
                            f"expected seven columns in {spec.key} row {row_number}"
                        )
                    agg_id = _parse_nonnegative_int(row[0], "agg_trade_id", spec.key, row_number)
                    tick = _price_tick(row[1], spec.asset, spec.key, row_number)
                    quantity = _parse_quantity(row[2], spec.key, row_number)
                    first_id = _parse_nonnegative_int(row[3], "first_trade_id", spec.key, row_number)
                    last_id = _parse_nonnegative_int(row[4], "last_trade_id", spec.key, row_number)
                    transact_time = _parse_nonnegative_int(
                        row[5], "transact_time", spec.key, row_number
                    )
                    if first_id > last_id:
                        raise FootprintDataError(
                            f"reversed trade-id range in {spec.key} row {row_number}"
                        )
                    if row[6] == "true":
                        buyer_maker = True
                    elif row[6] == "false":
                        buyer_maker = False
                    else:
                        raise FootprintDataError(
                            f"malformed is_buyer_maker in {spec.key} row {row_number}"
                        )
                    if not day_start <= transact_time < day_end:
                        raise FootprintDataError(
                            f"out-of-day transact_time in {spec.key} row {row_number}"
                        )
                    count += 1
                    yield _Trade(agg_id, tick, quantity, transact_time, buyer_maker)
                if count == 0:
                    raise FootprintDataError(f"CSV contains no aggTrades in {spec.key}")
    except FootprintDataError:
        raise
    except (OSError, UnicodeError, csv.Error, zipfile.BadZipFile, RuntimeError) as exc:
        raise FootprintDataError(f"malformed ZIP/CSV for {spec.key}: {exc}") from exc


def _session_id(hour: int) -> int:
    if hour < 8:
        return 0
    if hour < 13:
        return 1
    if hour < 21:
        return 2
    return 3


def _tick_price(asset: str, tick: int) -> float:
    return float(Decimal(tick) * Decimal(str(TICK_SIZES[asset])))


def _profile_levels(
    tick_volume: Mapping[int, float], total: float, weighted_tick: float
) -> tuple[int, int, int]:
    maximum = max(tick_volume.values())
    candidates = [tick for tick, volume in tick_volume.items() if volume == maximum]
    poc = min(candidates, key=lambda tick: (abs(tick - weighted_tick), tick))
    low = high = poc
    included = tick_volume[poc]
    target = total * 0.70
    minimum, maximum_tick = min(tick_volume), max(tick_volume)
    while included < target and (low > minimum or high < maximum_tick):
        choices: list[tuple[int, float]] = []
        if low > minimum:
            choices.append((low - 1, tick_volume.get(low - 1, 0.0)))
        if high < maximum_tick:
            choices.append((high + 1, tick_volume.get(high + 1, 0.0)))
        chosen, chosen_volume = min(
            choices, key=lambda pair: (-pair[1], abs(pair[0] - weighted_tick), pair[0])
        )
        if chosen < low:
            low = chosen
        else:
            high = chosen
        included += chosen_volume
    return poc, high, low


def _largest_gap(ticks: Sequence[int], weighted_tick: float) -> tuple[int | None, int | None, int]:
    unique = sorted(set(ticks))
    choices: list[tuple[int, int, int]] = []
    for left, right in zip(unique, unique[1:]):
        count = right - left - 1
        if count:
            choices.append((left + 1, right - 1, count))
    if not choices:
        return None, None, 0
    low, high, count = min(
        choices,
        key=lambda gap: (-gap[2], abs((gap[0] + gap[1]) / 2.0 - weighted_tick), gap[0]),
    )
    return low, high, count


def _finish_group(asset: str, trades: Sequence[_Trade], columns: dict[str, list[Any]]) -> None:
    quantities = [trade.quantity for trade in trades]
    total = math.fsum(quantities)
    buy = math.fsum(trade.quantity for trade in trades if not trade.buyer_maker)
    sell = math.fsum(trade.quantity for trade in trades if trade.buyer_maker)
    buy_count = sum(not trade.buyer_maker for trade in trades)
    sell_count = len(trades) - buy_count
    notionals = [
        _tick_price(asset, trade.tick) * trade.quantity
        for trade in trades
    ]
    buy_notional = math.fsum(
        trade_notional
        for trade_notional, trade in zip(notionals, trades)
        if not trade.buyer_maker
    )
    sell_notional = math.fsum(
        trade_notional
        for trade_notional, trade in zip(notionals, trades)
        if trade.buyer_maker
    )
    notional = math.fsum(notionals)
    start_ms = trades[0].transact_time
    end_ms = trades[-1].transact_time
    duration_ms = end_ms - start_ms
    rate_seconds = max(duration_ms, 1) / 1000.0
    weighted_tick = math.fsum(
        trade.tick * trade.quantity for trade in trades
    ) / total
    tick_volume: dict[int, float] = {}
    sell_low_tick: int | None = None
    buy_high_tick: int | None = None
    for trade in trades:
        tick_volume[trade.tick] = tick_volume.get(trade.tick, 0.0) + trade.quantity
        if trade.buyer_maker:
            if sell_low_tick is None or trade.tick < sell_low_tick:
                sell_low_tick = trade.tick
        elif buy_high_tick is None or trade.tick > buy_high_tick:
            buy_high_tick = trade.tick
    low_tick, high_tick = min(tick_volume), max(tick_volume)
    poc_tick, vah_tick, val_tick = _profile_levels(tick_volume, total, weighted_tick)
    gap_low, gap_high, gap_count = _largest_gap(tuple(tick_volume), weighted_tick)
    end_ts = trades[-1].transact_time
    hour = int((end_ts // 3_600_000) % 24)
    price = lambda tick: _tick_price(asset, tick)
    columns["end_ts"].append(end_ts)
    columns["open"].append(price(trades[0].tick))
    columns["high"].append(price(high_tick))
    columns["low"].append(price(low_tick))
    columns["close"].append(price(trades[-1].tick))
    columns["vwap"].append(weighted_tick * TICK_SIZES[asset])
    columns["volume"].append(total)
    columns["buy_volume"].append(buy)
    columns["sell_volume"].append(sell)
    columns["delta"].append(buy - sell)
    columns["poc"].append(price(poc_tick))
    columns["vah"].append(price(vah_tick))
    columns["val"].append(price(val_tick))
    columns["sell_low"].append(
        math.nan if sell_low_tick is None else price(sell_low_tick)
    )
    columns["buy_high"].append(
        math.nan if buy_high_tick is None else price(buy_high_tick)
    )
    columns["largest_gap_low"].append(math.nan if gap_low is None else price(gap_low))
    columns["largest_gap_high"].append(math.nan if gap_high is None else price(gap_high))
    columns["largest_gap_ticks"].append(gap_count)
    columns["hour_utc"].append(hour)
    columns["session_id"].append(_session_id(hour))
    columns["start_ms"].append(start_ms)
    columns["end_ms"].append(end_ms)
    columns["duration_ms"].append(duration_ms)
    columns["buy_count"].append(buy_count)
    columns["sell_count"].append(sell_count)
    columns["notional"].append(notional)
    columns["buy_notional"].append(buy_notional)
    columns["sell_notional"].append(sell_notional)
    columns["notional_delta"].append(buy_notional - sell_notional)
    columns["mean_buy_size"].append(math.nan if buy_count == 0 else buy / buy_count)
    columns["mean_sell_size"].append(math.nan if sell_count == 0 else sell / sell_count)
    columns["max_buy_size"].append(
        max(
            (trade.quantity for trade in trades if not trade.buyer_maker),
            default=math.nan,
        )
    )
    columns["max_sell_size"].append(
        max(
            (trade.quantity for trade in trades if trade.buyer_maker),
            default=math.nan,
        )
    )
    columns["trades_per_second"].append(len(trades) / rate_seconds)
    columns["volume_per_second"].append(total / rate_seconds)
    columns["notional_per_second"].append(notional / rate_seconds)


def _build_verified(
    manifest_path: str | os.PathLike[str],
    cache_dir: str | os.PathLike[str] | None,
    *,
    acquire: bool,
) -> tuple[dict[str, FootprintSeries], dict[str, Any]]:
    manifest = _load_manifest(manifest_path)
    base = _cache_root(cache_dir) / manifest.fingerprint
    by_asset: dict[str, list[Any]] = {asset: [] for asset in ASSETS}
    try:
        for spec in manifest.objects:
            verified = _source._acquire_and_verify_object(
                spec, base / "objects", acquire=bool(acquire)
            )
            by_asset[spec.asset].append(verified)
    except _source.FrozenDataError as exc:
        raise FootprintDataError(str(exc)) from exc

    output: dict[str, FootprintSeries] = {}
    trade_counts: dict[str, int] = {}
    dropped_counts: dict[str, int] = {}
    object_provenance: dict[str, list[dict[str, Any]]] = {asset: [] for asset in ASSETS}
    for asset in ASSETS:
        columns = {name: [] for name in _ARRAY_DTYPES}
        pending: list[_Trade] = []
        previous_key: tuple[int, int] | None = None
        previous_id: int | None = None
        count = 0
        for item in by_asset[asset]:
            object_provenance[asset].append(
                {
                    "key": item.spec.key,
                    "published_sha256": item.published_sha256,
                    "checksum_sha256": item.checksum_sha256,
                    "pinned_etag": item.spec.etag,
                    "observed_etag": item.observed_etag,
                }
            )
            for trade in _iter_archive(item):
                key = (trade.transact_time, trade.agg_id)
                if previous_key is not None and (
                    key <= previous_key or trade.agg_id <= previous_id
                ):
                    raise FootprintDataError(
                        f"duplicate or reordered aggTrade for {asset}: {key!r} after {previous_key!r}"
                    )
                previous_key, previous_id = key, trade.agg_id
                pending.append(trade)
                count += 1
                if len(pending) == TRADES_PER_FOOTPRINT:
                    _finish_group(asset, pending, columns)
                    pending.clear()
        if count == 0:
            raise FootprintDataError(f"no verified aggTrades for {asset}")
        output[asset] = FootprintSeries(**columns)
        trade_counts[asset] = count
        dropped_counts[asset] = len(pending)
        if len(output[asset]) != count // TRADES_PER_FOOTPRINT:
            raise FootprintDataError(f"complete footprint count is inconsistent for {asset}")
    provenance = {
        "source_id": manifest.source_id,
        "aggressor_side_rule": manifest.aggressor_side_rule,
        "flow_feature_metadata": dict(_FLOW_FEATURE_METADATA),
        "manifest_sha256": manifest.raw_sha256,
        "manifest_fingerprint": manifest.fingerprint,
        "required_date_interval": {
            "start": manifest.start.isoformat(),
            "end_exclusive": manifest.end_exclusive.isoformat(),
        },
        "trade_counts": trade_counts,
        "dropped_acquisition_tail_trades": dropped_counts,
        "verified_objects": object_provenance,
    }
    return output, provenance


def build_footprints(
    manifest_path: str | os.PathLike[str] = _DEFAULT_MANIFEST,
    cache_dir: str | os.PathLike[str] | None = None,
    *,
    acquire: bool = True,
) -> dict[str, FootprintSeries]:
    """Verify BTC/HYPE source objects and build continuous 300-trade footprints."""
    footprints, _ = _build_verified(manifest_path, cache_dir, acquire=acquire)
    return footprints


def _cache_paths(path: str | os.PathLike[str]) -> tuple[Path, Path]:
    npz = Path(path).expanduser().resolve()
    if npz.suffix != ".npz":
        npz = npz / "footprint300.npz"
    return npz, npz.with_suffix(".json")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, document: Mapping[str, Any]) -> None:
    payload = _canonical_json(document) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        temporary_path.unlink(missing_ok=True)
        raise


def _validate_assets(footprints: Mapping[str, FootprintSeries]) -> None:
    if not isinstance(footprints, Mapping) or set(footprints) != set(ASSETS):
        raise FootprintDataError(f"footprints must contain exactly {ASSETS!r}")
    if any(not isinstance(footprints[asset], FootprintSeries) for asset in ASSETS):
        raise FootprintDataError("cache values must be FootprintSeries instances")


def save_footprint_cache(
    path: str | os.PathLike[str],
    footprints: Mapping[str, FootprintSeries],
    metadata: Mapping[str, Any] | None = None,
    *,
    manifest_fingerprint: str | None = None,
    manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Atomically save footprints and a SHA-bound, source-bound JSON sidecar."""
    _validate_assets(footprints)
    supplied = dict(metadata or {})
    fingerprint = manifest_fingerprint or supplied.get("manifest_fingerprint")
    raw_sha = manifest_sha256 or supplied.get("manifest_sha256")
    if not isinstance(fingerprint, str) or not _SHA256_RE.fullmatch(fingerprint):
        raise FootprintDataError("a valid source manifest_fingerprint is required")
    if raw_sha is not None and (
        not isinstance(raw_sha, str) or not _SHA256_RE.fullmatch(raw_sha)
    ):
        raise FootprintDataError("manifest_sha256 is malformed")
    npz_path, metadata_path = _cache_paths(path)
    try:
        npz_path.relative_to(_REPOSITORY_ROOT)
    except ValueError:
        pass
    else:
        raise FootprintDataError("derived cache must live outside the repository")
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        f"{asset}__{field_name}": getattr(footprints[asset], field_name)
        for asset in ASSETS
        for field_name in _ARRAY_DTYPES
    }
    fd, temporary = tempfile.mkstemp(prefix=f".{npz_path.name}.", dir=npz_path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        digest = _sha256_file(temporary_path)
        os.replace(temporary_path, npz_path)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        temporary_path.unlink(missing_ok=True)
        raise
    reserved = {
        "cache_schema_version",
        "feature_schema_version",
        "feature_schema",
        "feature_schema_sha256",
        "assets",
        "asset_counts",
        "manifest_fingerprint",
        "manifest_sha256",
        "npz_sha256",
        "cache_sha256",
    }
    provenance = {key: value for key, value in supplied.items() if key not in reserved}
    document: dict[str, Any] = {
        "cache_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_schema": [list(item) for item in _FEATURE_SCHEMA],
        "feature_schema_sha256": _FEATURE_SCHEMA_SHA256,
        "assets": list(ASSETS),
        "asset_counts": {asset: len(footprints[asset]) for asset in ASSETS},
        "manifest_fingerprint": fingerprint,
        "npz_sha256": digest,
        "cache_sha256": digest,
        "provenance": provenance,
    }
    if raw_sha is not None:
        document["manifest_sha256"] = raw_sha
    _atomic_json(metadata_path, document)
    return document


def load_footprint_cache(
    path: str | os.PathLike[str], *, manifest_fingerprint: str | None = None
) -> dict[str, FootprintSeries]:
    """Load a derived cache only after metadata, schema, counts, and SHA verification."""
    npz_path, metadata_path = _cache_paths(path)
    try:
        raw_metadata = metadata_path.read_bytes()
        document = json.loads(raw_metadata)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FootprintDataError(f"cannot read cache metadata {metadata_path}: {exc}") from exc
    if not isinstance(document, Mapping):
        raise FootprintDataError("cache metadata is not an object")
    if (
        document.get("cache_schema_version") != FEATURE_SCHEMA_VERSION
        or document.get("feature_schema_version") != FEATURE_SCHEMA_VERSION
    ):
        raise FootprintDataError("cache schema version is unsupported")
    expected_schema = [list(item) for item in _FEATURE_SCHEMA]
    if (
        document.get("feature_schema") != expected_schema
        or document.get("feature_schema_sha256") != _FEATURE_SCHEMA_SHA256
    ):
        raise FootprintDataError("cache feature schema is substituted")
    if document.get("assets") != list(ASSETS):
        raise FootprintDataError("cache assets are missing, reordered, or substituted")
    fingerprint = document.get("manifest_fingerprint")
    if not isinstance(fingerprint, str) or not _SHA256_RE.fullmatch(fingerprint):
        raise FootprintDataError("cache manifest fingerprint is malformed")
    if manifest_fingerprint is not None and fingerprint != manifest_fingerprint:
        raise FootprintDataError("cache was built from a different source manifest")
    raw_manifest_sha = document.get("manifest_sha256")
    if raw_manifest_sha is not None and (
        not isinstance(raw_manifest_sha, str) or not _SHA256_RE.fullmatch(raw_manifest_sha)
    ):
        raise FootprintDataError("cache manifest SHA-256 is malformed")
    expected_digest = document.get("npz_sha256")
    if (
        not isinstance(expected_digest, str)
        or not _SHA256_RE.fullmatch(expected_digest)
        or document.get("cache_sha256") != expected_digest
    ):
        raise FootprintDataError("cache NPZ SHA-256 is malformed or inconsistent")
    try:
        observed_digest = _sha256_file(npz_path)
    except OSError as exc:
        raise FootprintDataError(f"cannot read cache {npz_path}: {exc}") from exc
    if observed_digest != expected_digest:
        raise FootprintDataError("cache NPZ SHA-256 mismatch")
    expected_keys = {
        f"{asset}__{field_name}" for asset in ASSETS for field_name in _ARRAY_DTYPES
    }
    try:
        with np.load(npz_path, allow_pickle=False) as archive:
            if set(archive.files) != expected_keys:
                raise FootprintDataError("cache arrays are missing or substituted")
            loaded: dict[str, dict[str, np.ndarray]] = {}
            for asset in ASSETS:
                loaded[asset] = {}
                for field_name, dtype in _ARRAY_DTYPES.items():
                    value = archive[f"{asset}__{field_name}"]
                    if value.ndim != 1 or value.dtype != np.dtype(dtype):
                        raise FootprintDataError(
                            f"cache array {asset}__{field_name} has a substituted shape or dtype"
                        )
                    loaded[asset][field_name] = value
            result = {
                asset: FootprintSeries(**loaded[asset])
                for asset in ASSETS
            }
    except FootprintDataError:
        raise
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise FootprintDataError(f"malformed cache {npz_path}: {exc}") from exc
    counts = document.get("asset_counts")
    if not isinstance(counts, Mapping) or set(counts) != set(ASSETS):
        raise FootprintDataError("cache asset counts are missing or substituted")
    for asset in ASSETS:
        value = counts.get(asset)
        if isinstance(value, bool) or not isinstance(value, int) or value != len(result[asset]):
            raise FootprintDataError(f"cache asset count is inconsistent for {asset}")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=_DEFAULT_MANIFEST)
    parser.add_argument("--cache-dir", type=Path, default=None, help="external acquisition/cache root")
    parser.add_argument("--cache-path", type=Path, default=None, help="derived .npz or external directory")
    parser.add_argument(
        "--no-acquire",
        dest="acquire",
        action="store_false",
        help="fail closed unless every pinned source object is already verified locally",
    )
    parser.set_defaults(acquire=True)
    args = parser.parse_args(argv)
    footprints, provenance = _build_verified(
        args.manifest, args.cache_dir, acquire=args.acquire
    )
    if args.cache_path is None:
        cache_path = _cache_root(args.cache_dir) / provenance["manifest_fingerprint"] / "footprint300.npz"
    else:
        cache_path = args.cache_path
    cache_metadata = save_footprint_cache(
        cache_path,
        footprints,
        provenance,
        manifest_fingerprint=provenance["manifest_fingerprint"],
        manifest_sha256=provenance["manifest_sha256"],
    )
    report = {
        "assets": list(ASSETS),
        "footprint_counts": {asset: len(footprints[asset]) for asset in ASSETS},
        "trade_counts": provenance["trade_counts"],
        "dropped_acquisition_tail_trades": provenance["dropped_acquisition_tail_trades"],
        "source_id": provenance["source_id"],
        "manifest_fingerprint": provenance["manifest_fingerprint"],
        "manifest_sha256": provenance["manifest_sha256"],
        "verified_object_counts": {
            asset: len(provenance["verified_objects"][asset]) for asset in ASSETS
        },
        "cache": str(_cache_paths(cache_path)[0]),
        "cache_sha256": cache_metadata["npz_sha256"],
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_schema": [list(item) for item in _FEATURE_SCHEMA],
        "feature_schema_sha256": _FEATURE_SCHEMA_SHA256,
        "flow_feature_metadata": dict(_FLOW_FEATURE_METADATA),
    }
    print(json.dumps(report, sort_keys=True))
    return 0


__all__ = [
    "ASSETS",
    "TICK_SIZES",
    "FootprintSeries",
    "build_footprints",
    "save_footprint_cache",
    "load_footprint_cache",
]


if __name__ == "__main__":
    raise SystemExit(main())
