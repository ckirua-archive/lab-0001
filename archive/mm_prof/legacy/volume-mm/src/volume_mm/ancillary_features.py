"""Coverage-aware ancillary features from Binance Vision sampled-depth and liquidations.

``bookDepth`` is a sampled, side-less aggregate at a documented percentage band.
This store preserves that meaning: it exposes the reported aggregate base quantity and
notional only; it never manufactures quotes, levels, bid/ask totals, or imbalance.
Liquidation totals are emitted only for windows continuously covered by successfully
read ``liquidationSnapshot`` archives.  A covered empty archive is therefore zero,
while an unavailable archive is represented by missing values and a false coverage
flag, never by synthetic zeros.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Final

import duckdb
import numpy as np

from .constants import DepthKind, MarketType
from .models import DepthSample
from .um_depth import DepthSourceLineage
from .um_liquidations import LiquidationCoverageState, LiquidationSnapshot


class AncillaryFeatureError(ValueError):
    """Raised when ancillary inputs cannot support an auditable reduction."""


_DEPTH_FIELDS: Final[tuple[tuple[str, object], ...]] = (
    ("depth_available", np.bool_),
    ("depth_sample_time_ms", np.float64),
    ("depth_age_ms", np.float64),
    ("depth_base_qty", np.float64),
    ("depth_quote_notional", np.float64),
)
_LIQUIDATION_VALUE_NAMES: Final[tuple[str, ...]] = (
    "event_count",
    "buy_event_count",
    "sell_event_count",
    "notional",
    "buy_notional",
    "sell_notional",
    "net_notional",
    "direction",
)
_DEPTH_CSV_COLUMNS: Final[tuple[str, ...]] = ("timestamp", "percentage", "depth", "notional")
_EPOCH_MILLISECONDS_RE: Final = r"[1-9][0-9]{12}"
_UTC_SECONDS_RE: Final = r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}"
_UNSIGNED_DECIMAL_RE: Final = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_SIGNED_DECIMAL_RE: Final = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"




@dataclass(frozen=True, slots=True)
class DepthFeatureSpec:
    """The one reported ``bookDepth`` percentage band usable by a feature row."""

    percentage: float
    max_age_ms: int

    def __post_init__(self) -> None:
        if isinstance(self.percentage, bool) or not isinstance(self.percentage, (int, float)):
            raise AncillaryFeatureError("percentage must be a finite non-negative number")
        if not isfinite(float(self.percentage)) or float(self.percentage) < 0.0:
            raise AncillaryFeatureError("percentage must be a finite non-negative number")
        if isinstance(self.max_age_ms, bool) or not isinstance(self.max_age_ms, int) or self.max_age_ms < 0:
            raise AncillaryFeatureError("max_age_ms must be a non-negative integer")
        object.__setattr__(self, "percentage", float(self.percentage))


@dataclass(frozen=True, slots=True)
class AncillaryFeatureSpec:
    """Causal alignment settings for one ancillary feature reduction."""

    depth: DepthFeatureSpec
    liquidation_windows_ms: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.depth, DepthFeatureSpec):
            raise TypeError("depth must be a DepthFeatureSpec")
        windows = tuple(self.liquidation_windows_ms)
        if not windows:
            raise AncillaryFeatureError("liquidation_windows_ms must not be empty")
        if len(set(windows)) != len(windows):
            raise AncillaryFeatureError("liquidation_windows_ms must be unique")
        for window_ms in windows:
            if isinstance(window_ms, bool) or not isinstance(window_ms, int) or window_ms <= 0:
                raise AncillaryFeatureError("liquidation windows must be positive integers")
        object.__setattr__(self, "liquidation_windows_ms", tuple(sorted(windows)))


def _market(value: MarketType | str) -> MarketType:
    try:
        return value if isinstance(value, MarketType) else MarketType(value)
    except (TypeError, ValueError) as error:
        raise AncillaryFeatureError("market_type must be 'um' or 'cm'") from error


def _identity(market_type: MarketType | str, symbol: str) -> tuple[MarketType, str]:
    market = _market(market_type)
    if not isinstance(symbol, str) or not symbol.strip():
        raise AncillaryFeatureError("symbol must be a non-empty string")
    return market, symbol


def _anchor_times(anchor_time_ms: Iterable[int] | np.ndarray) -> np.ndarray:
    raw = tuple(anchor_time_ms) if not isinstance(anchor_time_ms, np.ndarray) else anchor_time_ms
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1:
            raise AncillaryFeatureError("anchor_time_ms must be one-dimensional")
        raw = tuple(raw.tolist())
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in raw):
        raise AncillaryFeatureError("anchor_time_ms must contain positive UTC epoch-millisecond integers")
    values = np.asarray(raw, dtype=np.int64)
    if (values <= 0).any():
        raise AncillaryFeatureError("anchor_time_ms must contain positive UTC epoch-millisecond integers")
    return values




class AncillaryFeatureStore:
    """DuckDB-backed, source-lineaged cache for causal ancillary reductions.

    The store accepts canonical records, not guessed CSV columns.  Its depth table
    retains only the fields officially present in ``bookDepth`` and each
    liquidation coverage interval is retained alongside its normalized events.
    """

    def __init__(self, database: str | Path = ":memory:") -> None:
        self._connection = duckdb.connect(str(database))
        self._create_schema()

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> AncillaryFeatureStore:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> None:
        self.close()

    def _create_schema(self) -> None:
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS ancillary_depth_samples (
                market_type VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                event_time_ms BIGINT NOT NULL,
                percentage DOUBLE NOT NULL,
                aggregate_base_qty DOUBLE NOT NULL,
                aggregate_quote_qty DOUBLE NOT NULL,
                venue VARCHAR NOT NULL,
                source_file VARCHAR NOT NULL,
                source_sha256 VARCHAR NOT NULL,
                ingest_version VARCHAR NOT NULL,
                PRIMARY KEY (market_type, symbol, event_time_ms, percentage, source_sha256)
            );
            CREATE TABLE IF NOT EXISTS ancillary_liquidation_coverage (
                market_type VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                start_time_ms BIGINT NOT NULL,
                end_time_ms BIGINT NOT NULL,
                coverage_state VARCHAR NOT NULL,
                source_file VARCHAR NOT NULL,
                source_sha256 VARCHAR,
                record_count BIGINT NOT NULL,
                CHECK (end_time_ms > start_time_ms),
                CHECK (coverage_state IN ('observed', 'empty', 'unavailable')),
                PRIMARY KEY (market_type, symbol, start_time_ms, end_time_ms, source_file)
            );
            CREATE TABLE IF NOT EXISTS ancillary_liquidations (
                market_type VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                event_time_ms BIGINT NOT NULL,
                liquidation_id VARCHAR NOT NULL,
                side VARCHAR NOT NULL,
                price DOUBLE NOT NULL,
                base_qty DOUBLE NOT NULL,
                venue VARCHAR NOT NULL,
                source_file VARCHAR NOT NULL,
                source_sha256 VARCHAR NOT NULL,
                ingest_version VARCHAR NOT NULL,
                PRIMARY KEY (market_type, symbol, liquidation_id, source_sha256)
            );
            """
        )

    def add_depth_samples(self, samples: Iterable[DepthSample]) -> int:
        """Persist sampled aggregate depth, rejecting non-UM/L2/BBO or conflicts."""

        rows = tuple(samples)
        if not rows:
            return 0
        first_market, first_symbol = _identity(rows[0].market_type, rows[0].symbol)
        prepared: list[tuple[object, ...]] = []
        for sample in rows:
            if not isinstance(sample, DepthSample):
                raise AncillaryFeatureError("samples must contain only DepthSample records")
            if sample.market_type is not MarketType.UM:
                raise AncillaryFeatureError("sampled-depth reducer accepts only USDⓈ-M samples")
            if sample.depth_kind is not DepthKind.SAMPLED_AGGREGATE:
                raise AncillaryFeatureError("sampled-depth reducer never accepts L2/BBO data")
            if sample.market_type is not first_market or sample.symbol != first_symbol:
                raise AncillaryFeatureError("each depth batch must contain one market and symbol")
            if sample.aggregate_base_qty is None or sample.aggregate_quote_qty is None:
                raise AncillaryFeatureError("sampled-depth records require aggregate base quantity and notional")
            prepared.append(
                (
                    sample.market_type.value,
                    sample.symbol,
                    sample.event_time_ms,
                    sample.depth_percentage,
                    sample.aggregate_base_qty,
                    sample.aggregate_quote_qty,
                    sample.venue,
                    sample.source_file,
                    sample.source_sha256,
                    sample.ingest_version,
                )
            )
        self._connection.execute("BEGIN TRANSACTION")
        try:
            for row in prepared:
                existing = self._connection.execute(
                    """SELECT aggregate_base_qty, aggregate_quote_qty
                       FROM ancillary_depth_samples
                       WHERE market_type = ? AND symbol = ? AND event_time_ms = ? AND percentage = ?""",
                    [row[0], row[1], row[2], row[3]],
                ).fetchall()
                if any(tuple(stored) != (row[4], row[5]) for stored in existing):
                    raise AncillaryFeatureError("conflicting sampled-depth values at one timestamp and percentage")
            self._connection.executemany(
                """INSERT OR IGNORE INTO ancillary_depth_samples VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                prepared,
            )
            self._connection.execute("COMMIT")
        except BaseException:
            self._connection.execute("ROLLBACK")
            raise
        return len(prepared)

    def add_depth_csv(self, csv_path: str | Path, *, lineage: DepthSourceLineage) -> int:
        """Bulk-load one validated ``bookDepth`` CSV without materializing Python rows.

        The caller owns secure ZIP handling.  This method retains the parser's
        source-order, signed-band, finite-number, and cross-source conflict
        checks before committing this one archive, so a long materialization can
        resume from previously committed archives.
        """

        if not isinstance(lineage, DepthSourceLineage):
            raise TypeError("lineage must be a DepthSourceLineage")
        path = Path(csv_path)
        if not path.is_file():
            raise AncillaryFeatureError(f"bookDepth CSV is missing: {path}")
        table = "_ancillary_depth_csv"
        converted = f"""
            SELECT
                source_row_number,
                CASE
                    WHEN regexp_full_match(timestamp, '{_EPOCH_MILLISECONDS_RE}')
                        THEN try_cast(timestamp AS BIGINT)
                    WHEN regexp_full_match(timestamp, '{_UTC_SECONDS_RE}')
                        THEN epoch_ms(try_strptime(timestamp, '%Y-%m-%d %H:%M:%S'))
                END AS event_time_ms,
                percentage,
                depth,
                notional
            FROM {table}
        """
        try:
            self._connection.execute(
                f"""CREATE OR REPLACE TEMP TABLE {table} AS
                    SELECT row_number() OVER () AS source_row_number, *
                    FROM read_csv(?, header = true, all_varchar = true, strict_mode = true)""",
                [str(path)],
            )
            columns = tuple(row[1] for row in self._connection.execute(f"PRAGMA table_info('{table}')").fetchall())
            if columns != ("source_row_number", *_DEPTH_CSV_COLUMNS):
                raise AncillaryFeatureError(
                    "unexpected UM bookDepth CSV header; expected " + ",".join(_DEPTH_CSV_COLUMNS)
                )
            invalid = self._connection.execute(
                f"""
                WITH converted AS ({converted})
                SELECT EXISTS (
                    SELECT 1
                    FROM converted
                    WHERE event_time_ms IS NULL OR event_time_ms <= 0
                       OR regexp_full_match(percentage, '{_SIGNED_DECIMAL_RE}') IS NOT TRUE
                       OR isfinite(try_cast(percentage AS DOUBLE)) IS NOT TRUE
                       OR regexp_full_match(depth, '{_UNSIGNED_DECIMAL_RE}') IS NOT TRUE
                       OR isfinite(try_cast(depth AS DOUBLE)) IS NOT TRUE
                       OR regexp_full_match(notional, '{_UNSIGNED_DECIMAL_RE}') IS NOT TRUE
                       OR isfinite(try_cast(notional AS DOUBLE)) IS NOT TRUE
                )
                """
            ).fetchone()
            if invalid is not None and invalid[0]:
                raise AncillaryFeatureError("bookDepth CSV contains an invalid timestamp or finite numeric value")
            unordered = self._connection.execute(
                f"""
                WITH converted AS ({converted}),
                ordered AS (
                    SELECT event_time_ms,
                           lag(event_time_ms) OVER (ORDER BY source_row_number) AS previous_time_ms
                    FROM converted
                )
                SELECT EXISTS (
                    SELECT 1 FROM ordered
                    WHERE previous_time_ms IS NOT NULL AND event_time_ms < previous_time_ms
                )
                """
            ).fetchone()
            if unordered is not None and unordered[0]:
                raise AncillaryFeatureError("bookDepth timestamps must not decrease within a source")
            conflict = self._connection.execute(
                f"""
                WITH converted AS ({converted})
                SELECT EXISTS (
                    SELECT 1
                    FROM converted AS source
                    JOIN ancillary_depth_samples AS stored
                      ON stored.market_type = ?
                     AND stored.symbol = ?
                     AND stored.event_time_ms = source.event_time_ms
                     AND stored.percentage = cast(source.percentage AS DOUBLE)
                    WHERE stored.aggregate_base_qty IS DISTINCT FROM cast(source.depth AS DOUBLE)
                       OR stored.aggregate_quote_qty IS DISTINCT FROM cast(source.notional AS DOUBLE)
                )
                """,
                [MarketType.UM.value, lineage.symbol],
            ).fetchone()
            if conflict is not None and conflict[0]:
                raise AncillaryFeatureError("conflicting sampled-depth values at one timestamp and percentage")
            count = self._connection.execute(f"SELECT count(*) FROM {table}").fetchone()
            self._connection.execute("BEGIN TRANSACTION")
            try:
                self._connection.execute(
                    f"""
                    INSERT OR IGNORE INTO ancillary_depth_samples
                    SELECT ?, ?, event_time_ms, cast(percentage AS DOUBLE), cast(depth AS DOUBLE),
                           cast(notional AS DOUBLE), ?, ?, ?, ?
                    FROM ({converted})
                    """,
                    [
                        MarketType.UM.value,
                        lineage.symbol,
                        lineage.venue,
                        lineage.source_file,
                        lineage.source_sha256,
                        lineage.ingest_version,
                    ],
                )
                self._connection.execute("COMMIT")
            except BaseException:
                self._connection.execute("ROLLBACK")
                raise
            return int(count[0]) if count is not None else 0
        finally:
            self._connection.execute(f"DROP TABLE IF EXISTS {table}")



    def add_liquidation_snapshot(
        self,
        snapshot: LiquidationSnapshot,
        *,
        market_type: MarketType | str,
        symbol: str,
    ) -> int:
        """Persist one source snapshot and its archive coverage without gap filling."""

        if not isinstance(snapshot, LiquidationSnapshot):
            raise TypeError("snapshot must be a LiquidationSnapshot")
        market, normalized_symbol = _identity(market_type, symbol)
        if market is not MarketType.UM:
            raise AncillaryFeatureError("liquidation reducer accepts only USDⓈ-M snapshots")
        coverage = snapshot.coverage
        for interval in coverage:
            if interval.state is not LiquidationCoverageState.UNAVAILABLE and interval.source_sha256 is None:
                raise AncillaryFeatureError("covered liquidation intervals require source_sha256")
        events: list[tuple[object, ...]] = []
        for record in snapshot.records:
            if record.market_type is not market or record.symbol != normalized_symbol:
                raise AncillaryFeatureError("liquidation records must match the supplied market and symbol")
            if record.base_qty is None:
                raise AncillaryFeatureError("USDⓈ-M liquidation record requires base_qty")
            events.append(
                (
                    market.value,
                    normalized_symbol,
                    record.event_time_ms,
                    record.liquidation_id,
                    record.side.value,
                    record.price,
                    record.base_qty,
                    record.venue,
                    record.source_file,
                    record.source_sha256,
                    record.ingest_version,
                )
            )
        coverage_rows = [
            (
                market.value,
                normalized_symbol,
                interval.start_time_ms,
                interval.end_time_ms,
                interval.state.value,
                interval.source_file,
                interval.source_sha256,
                interval.record_count,
            )
            for interval in coverage
        ]
        self._connection.execute("BEGIN TRANSACTION")
        try:
            for row in coverage_rows:
                overlaps = self._connection.execute(
                    """SELECT start_time_ms, end_time_ms, coverage_state, source_file, source_sha256, record_count
                       FROM ancillary_liquidation_coverage
                       WHERE market_type = ? AND symbol = ?
                         AND start_time_ms < ? AND end_time_ms > ?""",
                    [row[0], row[1], row[3], row[2]],
                ).fetchall()
                for existing in overlaps:
                    if tuple(existing) != (row[2], row[3], row[4], row[5], row[6], row[7]):
                        raise AncillaryFeatureError("liquidation coverage intervals must not overlap")
            if coverage_rows:
                self._connection.executemany(
                    """INSERT OR IGNORE INTO ancillary_liquidation_coverage VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    coverage_rows,
                )
            if events:
                for row in events:
                    existing = self._connection.execute(
                        """SELECT event_time_ms, side, price, base_qty, venue, source_file, ingest_version
                           FROM ancillary_liquidations
                           WHERE market_type = ? AND symbol = ? AND liquidation_id = ? AND source_sha256 = ?""",
                        [row[0], row[1], row[3], row[9]],
                    ).fetchone()
                    if existing is not None and tuple(existing) != (row[2], row[4], row[5], row[6], row[7], row[8], row[10]):
                        raise AncillaryFeatureError("conflicting liquidation record with identical source identity")
                self._connection.executemany(
                    """INSERT OR IGNORE INTO ancillary_liquidations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    events,
                )
            self._connection.execute("COMMIT")
        except BaseException:
            self._connection.execute("ROLLBACK")
            raise
        return len(events)

    def reduce(
        self,
        anchor_time_ms: Iterable[int] | np.ndarray,
        *,
        market_type: MarketType | str,
        symbol: str,
        spec: AncillaryFeatureSpec,
        exclude_unavailable: bool = False,
    ) -> np.ndarray:
        """Causally align depth and coverage-proven liquidation windows to anchors.

        Depth uses the most recent sample with ``sample_time <= anchor_time`` and
        accepts it only through ``max_age_ms``.  Each liquidation window is
        ``[anchor - window_ms, anchor]`` and appears only when every instant in
        that window is covered by available archive intervals.  Missing depth or
        an uncovered window has NaN values, never zero values.  Set
        ``exclude_unavailable`` to remove anchors missing any requested input.
        """

        if not isinstance(spec, AncillaryFeatureSpec):
            raise TypeError("spec must be an AncillaryFeatureSpec")
        market, normalized_symbol = _identity(market_type, symbol)
        if market is not MarketType.UM:
            raise AncillaryFeatureError("ancillary reducer accepts only USDⓈ-M data")
        anchors = _anchor_times(anchor_time_ms)
        result = self._empty_result(anchors, spec)
        if anchors.size == 0:
            return result
        self._connection.execute("DROP TABLE IF EXISTS _ancillary_anchors")
        self._connection.execute("CREATE TEMP TABLE _ancillary_anchors (ordinal BIGINT, anchor_time_ms BIGINT)")
        self._connection.executemany(
            "INSERT INTO _ancillary_anchors VALUES (?, ?)",
            [(index, int(value)) for index, value in enumerate(anchors)],
        )
        try:
            self._reduce_depth(result, market, normalized_symbol, spec.depth)
            self._reduce_liquidations(result, market, normalized_symbol, spec)
        finally:
            self._connection.execute("DROP TABLE _ancillary_anchors")
        result.setflags(write=False)
        if exclude_unavailable:
            mask = result["depth_available"].copy()
            for window_ms in spec.liquidation_windows_ms:
                mask &= result[f"liquidation_{window_ms}_covered"]
            filtered = result[mask].copy()
            filtered.setflags(write=False)
            return filtered
        return result

    @staticmethod
    def _empty_result(anchors: np.ndarray, spec: AncillaryFeatureSpec) -> np.ndarray:
        dtype: list[tuple[str, object]] = [("anchor_time_ms", np.int64), *_DEPTH_FIELDS]
        for window_ms in spec.liquidation_windows_ms:
            dtype.append((f"liquidation_{window_ms}_covered", np.bool_))
            dtype.extend((f"liquidation_{window_ms}_{name}", np.float64) for name in _LIQUIDATION_VALUE_NAMES)
        result = np.empty(anchors.size, dtype=np.dtype(dtype))
        result["anchor_time_ms"] = anchors
        result["depth_available"] = False
        for field_name in ("depth_sample_time_ms", "depth_age_ms", "depth_base_qty", "depth_quote_notional"):
            result[field_name] = np.nan
        for window_ms in spec.liquidation_windows_ms:
            result[f"liquidation_{window_ms}_covered"] = False
            for name in _LIQUIDATION_VALUE_NAMES:
                result[f"liquidation_{window_ms}_{name}"] = np.nan
        return result

    def _reduce_depth(self, result: np.ndarray, market: MarketType, symbol: str, spec: DepthFeatureSpec) -> None:
        rows = self._connection.execute(
            """
            SELECT a.ordinal, d.event_time_ms, d.aggregate_base_qty, d.aggregate_quote_qty
            FROM _ancillary_anchors AS a
            ASOF LEFT JOIN ancillary_depth_samples AS d
              ON d.market_type = ?
             AND d.symbol = ?
             AND d.percentage = ?
             AND a.anchor_time_ms >= d.event_time_ms
            ORDER BY a.ordinal
            """,
            [market.value, symbol, spec.percentage],
        ).fetchall()
        for ordinal, sample_time_ms, base_qty, quote_qty in rows:
            if sample_time_ms is None:
                continue
            age_ms = int(result["anchor_time_ms"][ordinal]) - int(sample_time_ms)
            if age_ms > spec.max_age_ms:
                continue
            result["depth_available"][ordinal] = True
            result["depth_sample_time_ms"][ordinal] = float(sample_time_ms)
            result["depth_age_ms"][ordinal] = float(age_ms)
            result["depth_base_qty"][ordinal] = float(base_qty)
            result["depth_quote_notional"][ordinal] = float(quote_qty)

    def _reduce_liquidations(self, result: np.ndarray, market: MarketType, symbol: str, spec: AncillaryFeatureSpec) -> None:
        coverage = self._connection.execute(
            """SELECT start_time_ms, end_time_ms, coverage_state
               FROM ancillary_liquidation_coverage
               WHERE market_type = ? AND symbol = ? ORDER BY start_time_ms""",
            [market.value, symbol],
        ).fetchall()
        if not coverage:
            return
        coverage_intervals = tuple((int(start), int(end), str(state)) for start, end, state in coverage)
        for window_ms in spec.liquidation_windows_ms:
            covered = self._covered_ordinals(result["anchor_time_ms"], window_ms, coverage_intervals)
            result[f"liquidation_{window_ms}_covered"] = covered
            if not covered.any():
                continue
            rows = self._connection.execute(
                """
                SELECT a.ordinal,
                       count(l.liquidation_id) AS event_count,
                       coalesce(sum(CASE WHEN l.side = 'buy' THEN 1 ELSE 0 END), 0) AS buy_event_count,
                       coalesce(sum(CASE WHEN l.side = 'sell' THEN 1 ELSE 0 END), 0) AS sell_event_count,
                       coalesce(sum(l.price * l.base_qty), 0.0) AS notional,
                       coalesce(sum(CASE WHEN l.side = 'buy' THEN l.price * l.base_qty ELSE 0.0 END), 0.0) AS buy_notional,
                       coalesce(sum(CASE WHEN l.side = 'sell' THEN l.price * l.base_qty ELSE 0.0 END), 0.0) AS sell_notional
                FROM _ancillary_anchors AS a
                LEFT JOIN ancillary_liquidations AS l
                  ON l.market_type = ? AND l.symbol = ?
                 AND l.event_time_ms >= a.anchor_time_ms - ?
                 AND l.event_time_ms <= a.anchor_time_ms
                GROUP BY a.ordinal
                ORDER BY a.ordinal
                """,
                [market.value, symbol, window_ms],
            ).fetchall()
            for row in rows:
                ordinal = int(row[0])
                if not covered[ordinal]:
                    continue
                count, buy_count, sell_count, notional, buy_notional, sell_notional = map(float, row[1:])
                if count != buy_count + sell_count or not np.isclose(
                    notional, buy_notional + sell_notional, rtol=1e-12, atol=1e-9
                ):
                    raise RuntimeError("liquidation feature reconciliation failed")
                prefix = f"liquidation_{window_ms}_"
                result[prefix + "event_count"][ordinal] = count
                result[prefix + "buy_event_count"][ordinal] = buy_count
                result[prefix + "sell_event_count"][ordinal] = sell_count
                result[prefix + "notional"][ordinal] = notional
                result[prefix + "buy_notional"][ordinal] = buy_notional
                result[prefix + "sell_notional"][ordinal] = sell_notional
                net_notional = buy_notional - sell_notional
                result[prefix + "net_notional"][ordinal] = net_notional
                result[prefix + "direction"][ordinal] = float(np.sign(net_notional))

    @staticmethod
    def _covered_ordinals(
        anchors: np.ndarray,
        window_ms: int,
        intervals: tuple[tuple[int, int, str], ...],
    ) -> np.ndarray:
        covered = np.zeros(anchors.size, dtype=np.bool_)
        for ordinal, anchor in enumerate(anchors):
            start = int(anchor) - window_ms
            if start <= 0:
                continue
            # Half-open archive coverage must extend beyond the inclusive anchor.
            end = int(anchor) + 1
            cursor = start
            for interval_start, interval_end, state in intervals:
                if interval_end <= cursor:
                    continue
                if interval_start > cursor or state == LiquidationCoverageState.UNAVAILABLE.value:
                    break
                cursor = min(end, interval_end)
                if cursor == end:
                    covered[ordinal] = True
                    break
        return covered


def reduce_ancillary_features(
    anchor_time_ms: Iterable[int] | np.ndarray,
    *,
    depth_samples: Iterable[DepthSample],
    liquidation_snapshot: LiquidationSnapshot | None = None,
    market_type: MarketType | str,
    symbol: str,
    spec: AncillaryFeatureSpec,
    exclude_unavailable: bool = False,
) -> np.ndarray:
    """Reduce canonical ancillary cache values without requiring a persistent store."""

    with AncillaryFeatureStore() as store:
        store.add_depth_samples(depth_samples)
        if liquidation_snapshot is not None:
            store.add_liquidation_snapshot(liquidation_snapshot, market_type=market_type, symbol=symbol)
        return store.reduce(
            anchor_time_ms,
            market_type=market_type,
            symbol=symbol,
            spec=spec,
            exclude_unavailable=exclude_unavailable,
        )


__all__ = [
    "AncillaryFeatureError",
    "AncillaryFeatureSpec",
    "AncillaryFeatureStore",
    "DepthFeatureSpec",
    "reduce_ancillary_features",
]
