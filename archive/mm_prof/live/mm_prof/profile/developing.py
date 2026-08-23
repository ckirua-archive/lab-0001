"""Causal developing profile snapshots (NumPy compute core)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable

import numpy as np

from mm_prof.core.kernels import histogram_from_trades
from mm_prof.profile.initial_balance import DEFAULT_IB_MINUTES, US_MINUTE
from mm_prof.profile.session_context import SessionContext, calendar_session_contexts
from mm_prof.profile.va import value_area
from mm_prof.research.profile_contracts import CONTRACT_VERSION, canonical_hash

UTC = timezone.utc
PROFILE_SNAPSHOT_SCHEMA_VERSION = "profile_snapshots.v1"
DEVELOPING_CODE_VERSION = "developing.v1"


@dataclass(frozen=True, slots=True)
class SnapshotCadence:
    track: str
    minutes: int
    include_session_close: bool = True

    def __post_init__(self) -> None:
        if not self.track:
            raise ValueError("track must be non-empty")
        if self.minutes <= 0:
            raise ValueError("minutes must be positive")


DEFAULT_SNAPSHOT_CADENCES: tuple[SnapshotCadence, ...] = (
    SnapshotCadence("scalp", 5),
    SnapshotCadence("swing", 15),
)


def _snapshot_times(context: SessionContext, cadence: SnapshotCadence) -> list[int]:
    step = cadence.minutes * US_MINUTE
    values = list(
        range(
            context.session_start + step,
            context.scheduled_session_end,
            step,
        )
    )
    if cadence.include_session_close:
        values.append(context.scheduled_session_end)
    return values


def _merge_histogram(
    prices: np.ndarray,
    volumes: np.ndarray,
    new_prices: np.ndarray,
    new_volumes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    chunk_prices, chunk_volumes = histogram_from_trades(new_prices, new_volumes)
    if prices.size == 0:
        return chunk_prices, chunk_volumes
    return histogram_from_trades(
        np.concatenate((prices, chunk_prices)),
        np.concatenate((volumes, chunk_volumes)),
    )


def _optional_float(value: float | None) -> float:
    return np.nan if value is None else float(value)


def _empty_ib_fields(duration: int, ib_end_ts: int) -> dict[str, Any]:
    prefix = f"ib_{duration}"
    return {
        f"{prefix}_end_ts": ib_end_ts,
        f"{prefix}_high": np.nan,
        f"{prefix}_low": np.nan,
        f"{prefix}_range": np.nan,
        f"{prefix}_n_trades": 0,
        f"{prefix}_is_final": False,
    }


def build_developing_snapshots(
    trades: dict[str, np.ndarray],
    *,
    symbol: str,
    contexts: Iterable[SessionContext] | None = None,
    cadences: tuple[SnapshotCadence, ...] = DEFAULT_SNAPSHOT_CADENCES,
    ib_minutes: tuple[int, ...] = DEFAULT_IB_MINUTES,
    value_area_fraction: float = 0.70,
    config_hash: str = "",
) -> dict[str, np.ndarray]:
    """Build immutable snapshots using only trades known by each cutoff.

    ``ts`` is the economic/source timestamp. Optional input ``known_ts`` is the
    first arrival time; if absent, exchange trades are assumed known at ``ts``.
    Session membership uses source time, while visibility uses ``known_ts``.
    """

    for name in ("ts", "price", "quantity", "aggressor_side"):
        if name not in trades:
            raise ValueError(f"missing required column: {name}")
    if not 0.0 < value_area_fraction <= 1.0:
        raise ValueError("value_area_fraction must be in (0, 1]")
    if len({(item.track, item.minutes) for item in cadences}) != len(cadences):
        raise ValueError("cadences must be unique by track and minutes")
    if any(minutes <= 0 for minutes in ib_minutes):
        raise ValueError("ib_minutes must be positive")

    source = np.asarray(trades["ts"], dtype=np.int64)
    known = np.asarray(trades.get("known_ts", source), dtype=np.int64)
    price = np.asarray(trades["price"], dtype=np.float64)
    quantity = np.asarray(trades["quantity"], dtype=np.float64)
    side = np.asarray(trades["aggressor_side"], dtype=np.int8)
    n = source.size
    if any(values.shape[0] != n for values in (known, price, quantity, side)):
        raise ValueError("trade columns must have equal lengths")
    if np.any(known < source):
        raise ValueError("trade known_ts must be >= source ts")
    if np.any(quantity < 0.0) or np.any(~np.isfinite(price)) or np.any(~np.isfinite(quantity)):
        raise ValueError("prices must be finite and quantities finite/non-negative")

    if "symbol" in trades:
        symbol_mask = np.asarray(trades["symbol"]).astype(str) == symbol
        source, known, price, quantity, side = (
            values[symbol_mask] for values in (source, known, price, quantity, side)
        )
    if source.size == 0:
        return _records_to_columns([])

    source_order = np.argsort(source, kind="mergesort")
    source, known, price, quantity, side = (
        values[source_order] for values in (source, known, price, quantity, side)
    )
    if contexts is None:
        start_day = datetime.fromtimestamp(int(source[0]) / 1e6, tz=UTC).date()
        end_day = datetime.fromtimestamp(int(source[-1]) / 1e6, tz=UTC).date()
        contexts = calendar_session_contexts(start_day, end_day)

    records: list[dict[str, Any]] = []
    for context in contexts:
        lo = int(np.searchsorted(source, context.session_start, side="left"))
        hi = int(np.searchsorted(source, context.scheduled_session_end, side="left"))
        if hi <= lo:
            continue
        session_source = source[lo:hi]
        session_known = known[lo:hi]
        session_price = price[lo:hi]
        session_quantity = quantity[lo:hi]
        session_side = side[lo:hi]
        arrival_order = np.argsort(session_known, kind="mergesort")
        session_source, session_known, session_price, session_quantity, session_side = (
            values[arrival_order]
            for values in (
                session_source,
                session_known,
                session_price,
                session_quantity,
                session_side,
            )
        )

        by_cutoff: dict[int, list[SnapshotCadence]] = {}
        for cadence in cadences:
            for cutoff in _snapshot_times(context, cadence):
                by_cutoff.setdefault(cutoff, []).append(cadence)

        hist_price = np.empty(0, dtype=np.float64)
        hist_volume = np.empty(0, dtype=np.float64)
        cursor = 0
        sum_q = 0.0
        sum_pq = 0.0
        sum_p2q = 0.0
        session_delta = 0.0
        high = -np.inf
        low = np.inf
        asof_trade_ts = -1
        ib_state = {
            duration: {"high": -np.inf, "low": np.inf, "n": 0}
            for duration in ib_minutes
        }

        for cutoff in sorted(by_cutoff):
            next_cursor = int(np.searchsorted(session_known, cutoff, side="right"))
            if cutoff == context.scheduled_session_end:
                # Session intervals are half-open even if an arrival is stamped at close.
                eligible = session_source[cursor:next_cursor] < context.scheduled_session_end
            else:
                eligible = session_source[cursor:next_cursor] <= cutoff
            idx = np.flatnonzero(eligible) + cursor
            if idx.size:
                new_price = session_price[idx]
                new_quantity = session_quantity[idx]
                hist_price, hist_volume = _merge_histogram(
                    hist_price,
                    hist_volume,
                    new_price,
                    new_quantity,
                )
                sum_q += float(np.sum(new_quantity))
                sum_pq += float(np.dot(new_price, new_quantity))
                sum_p2q += float(np.dot(new_price * new_price, new_quantity))
                session_delta += float(np.dot(new_quantity, session_side[idx]))
                high = max(high, float(np.max(new_price)))
                low = min(low, float(np.min(new_price)))
                asof_trade_ts = max(asof_trade_ts, int(np.max(session_source[idx])))
                for duration, state in ib_state.items():
                    ib_end = context.session_start + duration * US_MINUTE
                    ib_mask = session_source[idx] < ib_end
                    if np.any(ib_mask):
                        ib_prices = new_price[ib_mask]
                        state["high"] = max(float(state["high"]), float(np.max(ib_prices)))
                        state["low"] = min(float(state["low"]), float(np.min(ib_prices)))
                        state["n"] = int(state["n"]) + int(ib_prices.size)
            cursor = next_cursor
            if hist_price.size == 0:
                continue

            poc, vah, val, total_volume = value_area(
                hist_price,
                hist_volume,
                value_area_fraction,
            )
            vwap = sum_pq / sum_q if sum_q > 0.0 else np.nan
            variance = max(sum_p2q / sum_q - vwap * vwap, 0.0) if sum_q > 0.0 else np.nan
            vwap_std = float(np.sqrt(variance))
            is_final = cutoff == context.scheduled_session_end

            for cadence in by_cutoff[cutoff]:
                row: dict[str, Any] = {
                    "symbol": symbol,
                    "track": cadence.track,
                    "cadence_minutes": cadence.minutes,
                    "session_family": context.session_family,
                    "session_id": context.session_id,
                    "session_start": context.session_start,
                    "scheduled_session_end": context.scheduled_session_end,
                    "snapshot_ts": cutoff,
                    "source_ts": asof_trade_ts,
                    "known_ts": cutoff,
                    "event_ts": cutoff,
                    "asof_trade_ts": asof_trade_ts,
                    "is_final": is_final,
                    "snapshot_kind": "final" if is_final else "developing",
                    "poc": _optional_float(poc),
                    "vah": _optional_float(vah),
                    "val": _optional_float(val),
                    "value_area_fraction": value_area_fraction,
                    "vwap": vwap,
                    "vwap_std": vwap_std,
                    "high": high,
                    "low": low,
                    "total_volume": total_volume,
                    "session_delta": session_delta,
                    "n_trades": cursor,
                    "n_bins": int(hist_price.size),
                    "schema_version": PROFILE_SNAPSHOT_SCHEMA_VERSION,
                    "contract_version": CONTRACT_VERSION,
                    "code_version": DEVELOPING_CODE_VERSION,
                    "config_hash": config_hash,
                }
                for duration, state in ib_state.items():
                    ib_end = context.session_start + duration * US_MINUTE
                    if int(state["n"]) == 0:
                        row.update(_empty_ib_fields(duration, ib_end))
                    else:
                        prefix = f"ib_{duration}"
                        ib_high = float(state["high"])
                        ib_low = float(state["low"])
                        row.update(
                            {
                                f"{prefix}_end_ts": ib_end,
                                f"{prefix}_high": ib_high,
                                f"{prefix}_low": ib_low,
                                f"{prefix}_range": ib_high - ib_low,
                                f"{prefix}_n_trades": int(state["n"]),
                                f"{prefix}_is_final": cutoff >= ib_end,
                            }
                        )
                hash_payload = {
                    key: (
                        None
                        if isinstance(value, (float, np.floating)) and not np.isfinite(value)
                        else value.item()
                        if isinstance(value, np.generic)
                        else value
                    )
                    for key, value in row.items()
                    if key != "config_hash"
                }
                row["snapshot_hash"] = canonical_hash(hash_payload)
                row["version"] = PROFILE_SNAPSHOT_SCHEMA_VERSION
                row["hash"] = row["snapshot_hash"]
                records.append(row)

    records.sort(
        key=lambda row: (
            row["snapshot_ts"],
            row["session_family"],
            row["track"],
            row["session_id"],
        )
    )
    return _records_to_columns(records)


_OBJECT_COLUMNS = {
    "symbol",
    "track",
    "session_family",
    "session_id",
    "snapshot_kind",
    "schema_version",
    "contract_version",
    "code_version",
    "config_hash",
    "snapshot_hash",
    "version",
    "hash",
}
_BOOL_SUFFIXES = ("is_final",)
_INT_COLUMNS = {
    "cadence_minutes",
    "session_start",
    "scheduled_session_end",
    "snapshot_ts",
    "source_ts",
    "known_ts",
    "event_ts",
    "asof_trade_ts",
    "n_trades",
    "n_bins",
}


def _records_to_columns(records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    base_columns = [
        "symbol", "track", "cadence_minutes", "session_family", "session_id",
        "session_start", "scheduled_session_end", "snapshot_ts", "source_ts",
        "known_ts", "event_ts", "asof_trade_ts", "is_final", "snapshot_kind",
        "poc", "vah", "val", "value_area_fraction", "vwap", "vwap_std", "high",
        "low", "total_volume", "session_delta", "n_trades", "n_bins",
        "schema_version", "contract_version", "code_version", "config_hash",
        "snapshot_hash", "version", "hash",
    ]
    ib_columns = [
        f"ib_{duration}_{suffix}"
        for duration in DEFAULT_IB_MINUTES
        for suffix in ("end_ts", "high", "low", "range", "n_trades", "is_final")
    ]
    names = list(records[0]) if records else base_columns + ib_columns
    columns: dict[str, np.ndarray] = {}
    for name in names:
        values = [row[name] for row in records]
        if name in _OBJECT_COLUMNS:
            columns[name] = np.asarray(values, dtype=object)
        elif name in _INT_COLUMNS or name.endswith("_end_ts") or name.endswith("_n_trades"):
            columns[name] = np.asarray(values, dtype=np.int64)
        elif name.endswith(_BOOL_SUFFIXES):
            columns[name] = np.asarray(values, dtype=np.bool_)
        else:
            columns[name] = np.asarray(values, dtype=np.float64)
    return columns


__all__ = [
    "DEFAULT_SNAPSHOT_CADENCES",
    "DEVELOPING_CODE_VERSION",
    "PROFILE_SNAPSHOT_SCHEMA_VERSION",
    "SnapshotCadence",
    "build_developing_snapshots",
]
