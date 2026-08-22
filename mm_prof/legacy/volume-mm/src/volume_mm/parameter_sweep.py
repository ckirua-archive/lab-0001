"""Deterministic, immutable parameter grids for reproducible research sweeps.

A sweep configuration is a complete executable identity: signal identifier, bar
configuration, and every signal parameter are encoded in its canonical ID.  The
module deliberately keeps market regimes separate and returns tuples/read-only
arrays so a completed-run decision cannot be changed after it is made.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import product
import json
from math import isfinite
from numbers import Integral, Real
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .constants import MarketType

ParameterValue: TypeAlias = bool | int | float | str
ParameterChoices: TypeAlias = Mapping[str, Iterable[ParameterValue]] | Iterable[tuple[str, Iterable[ParameterValue]]]


def _text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def _parameter_value(value: object, field_name: str) -> ParameterValue:
    """Return a JSON-safe scalar while rejecting values with mutable identity."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{field_name} must be a non-empty string")
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        value = float(value)
        if not isfinite(value):
            raise ValueError(f"{field_name} must be finite")
        return value
    raise ValueError(f"{field_name} must be an immutable scalar (bool, int, float, or str)")


def _bar_size(value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError("bar_size must be a finite positive number")
    size = float(value)
    if not isfinite(size) or size <= 0.0:
        raise ValueError("bar_size must be a finite positive number")
    return size


def _canonical_value(value: ParameterValue) -> bool | int | float | str:
    """Produce the value representation passed to canonical JSON serialization."""
    return value


def _canonical_payload(
    signal_id: str,
    bar_type: str,
    bar_size: float,
    parameters: tuple[tuple[str, ParameterValue], ...],
) -> bytes:
    payload = {
        "bar_size": bar_size,
        "bar_type": bar_type,
        "parameters": [[name, _canonical_value(value)] for name, value in parameters],
        "signal_id": signal_id,
        "version": 1,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


@dataclass(frozen=True, slots=True)
class ParameterSet:
    """One complete and immutable signal/bar configuration in a parameter sweep."""

    signal_id: str
    bar_type: str
    bar_size: float
    parameters: tuple[tuple[str, ParameterValue], ...] = ()
    parameter_id: str = field(init=False)

    def __post_init__(self) -> None:
        signal_id = _text(self.signal_id, "signal_id")
        bar_type = _text(self.bar_type, "bar_type")
        bar_size = _bar_size(self.bar_size)

        try:
            pairs = tuple(self.parameters)
        except TypeError as exc:
            raise ValueError("parameters must be an iterable of name/value pairs") from exc
        normalized: list[tuple[str, ParameterValue]] = []
        names: set[str] = set()
        for pair in pairs:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError("parameters must contain immutable (name, value) pairs")
            name = _text(pair[0], "parameter name")
            if name in names:
                raise ValueError(f"duplicate parameter name: {name}")
            names.add(name)
            normalized.append((name, _parameter_value(pair[1], f"parameter {name}")))
        normalized.sort(key=lambda pair: pair[0])
        immutable_parameters = tuple(normalized)

        object.__setattr__(self, "signal_id", signal_id)
        object.__setattr__(self, "bar_type", bar_type)
        object.__setattr__(self, "bar_size", bar_size)
        object.__setattr__(self, "parameters", immutable_parameters)
        object.__setattr__(
            self,
            "parameter_id",
            sha256(_canonical_payload(signal_id, bar_type, bar_size, immutable_parameters)).hexdigest(),
        )


def _parameter_choices(specifications: ParameterChoices) -> tuple[tuple[str, tuple[ParameterValue, ...]], ...]:
    if isinstance(specifications, Mapping):
        raw_items = tuple(specifications.items())
    else:
        try:
            raw_items = tuple(specifications)
        except TypeError as exc:
            raise ValueError("signal_parameters must be a mapping or iterable of name/value choices") from exc

    names: set[str] = set()
    normalized: list[tuple[str, tuple[ParameterValue, ...]]] = []
    for item in raw_items:
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError("signal_parameters must contain (name, choices) pairs")
        name = _text(item[0], "parameter name")
        if name in names:
            raise ValueError(f"duplicate parameter name: {name}")
        names.add(name)
        choices_source = item[1]
        if isinstance(choices_source, (str, bytes)):
            raise ValueError(f"parameter {name} choices must be an iterable of scalar values")
        try:
            values = tuple(_parameter_value(value, f"parameter {name}") for value in choices_source)
        except TypeError as exc:
            raise ValueError(f"parameter {name} choices must be iterable") from exc
        if not values:
            raise ValueError(f"parameter {name} must have at least one value")
        canonical_values = {json.dumps(_canonical_value(value), separators=(",", ":"), ensure_ascii=True) for value in values}
        if len(canonical_values) != len(values):
            raise ValueError(f"parameter {name} contains duplicate values")
        normalized.append((name, values))
    normalized.sort(key=lambda item: item[0])
    return tuple(normalized)


def parameter_grid(
    signal_id: str,
    *,
    bar_types: Iterable[str],
    bar_sizes: Iterable[Real],
    signal_parameters: ParameterChoices = (),
) -> tuple[ParameterSet, ...]:
    """Build the complete Cartesian product of bars and signal parameters.

    The supplied sequence order defines the execution order for bar types, bar
    sizes, and each parameter's candidate values.  Parameter *names* are sorted
    before construction, making IDs stable across equivalent mapping orders.
    """
    normalized_signal_id = _text(signal_id, "signal_id")
    if isinstance(bar_types, (str, bytes)):
        raise ValueError("bar_types must be an iterable of non-empty strings")
    if isinstance(bar_sizes, (str, bytes)):
        raise ValueError("bar_sizes must be an iterable of positive numbers")
    try:
        types = tuple(_text(value, "bar_type") for value in bar_types)
        sizes = tuple(_bar_size(value) for value in bar_sizes)
    except TypeError as exc:
        raise ValueError("bar_types and bar_sizes must be iterable") from exc
    if not types:
        raise ValueError("bar_types must not be empty")
    if not sizes:
        raise ValueError("bar_sizes must not be empty")
    if len(set(types)) != len(types):
        raise ValueError("bar_types must not contain duplicates")
    if len(set(sizes)) != len(sizes):
        raise ValueError("bar_sizes must not contain duplicates")

    choices = _parameter_choices(signal_parameters)
    candidate_sets = product(*(values for _, values in choices))
    parameter_combinations = tuple(candidate_sets)
    return tuple(
        ParameterSet(
            signal_id=normalized_signal_id,
            bar_type=bar_type,
            bar_size=bar_size,
            parameters=tuple(zip((name for name, _ in choices), values, strict=True)),
        )
        for bar_type, bar_size, values in product(types, sizes, parameter_combinations)
    )


def filter_completed_runs(
    parameter_sets: Iterable[ParameterSet],
    completed: Iterable[str | ParameterSet],
) -> tuple[ParameterSet, ...]:
    """Return uncompleted configurations in deterministic source order.

    ``completed`` may be parameter IDs retrieved from persistent storage or prior
    immutable ``ParameterSet`` instances.  Unknown completed IDs are harmless,
    enabling a run to resume after the grid has expanded.
    """
    if isinstance(parameter_sets, (str, bytes)) or isinstance(completed, (str, bytes, Mapping)):
        raise ValueError("parameter_sets and completed must be iterables, not scalar or mapping results")
    try:
        candidates = tuple(parameter_sets)
        completed_items = tuple(completed)
    except TypeError as exc:
        raise ValueError("parameter_sets and completed must be iterable") from exc
    if any(not isinstance(candidate, ParameterSet) for candidate in candidates):
        raise ValueError("parameter_sets must contain ParameterSet instances")
    ids = tuple(candidate.parameter_id for candidate in candidates)
    if len(set(ids)) != len(ids):
        raise ValueError("parameter_sets must have unique parameter IDs")

    completed_ids: set[str] = set()
    for item in completed_items:
        if isinstance(item, ParameterSet):
            completed_ids.add(item.parameter_id)
        elif isinstance(item, str) and item.strip():
            completed_ids.add(item)
        else:
            raise ValueError("completed entries must be non-empty parameter IDs or ParameterSet instances")
    return tuple(candidate for candidate in candidates if candidate.parameter_id not in completed_ids)


def _timestamps(values: ArrayLike) -> NDArray[np.float64]:
    timestamps = np.asarray(values)
    if timestamps.ndim != 1 or timestamps.size == 0:
        raise ValueError("timestamps_ms must be a non-empty one-dimensional array")
    if not np.issubdtype(timestamps.dtype, np.number):
        raise ValueError("timestamps_ms must be numeric")
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if not np.isfinite(timestamps).all():
        raise ValueError("timestamps_ms must be finite")
    if np.any(np.diff(timestamps) < 0.0):
        raise ValueError("timestamps_ms must be nondecreasing")
    return timestamps


def _labels(values: Sequence[str] | NDArray[np.str_], field_name: str, size: int) -> tuple[str, ...]:
    if isinstance(values, str):
        raise ValueError(f"{field_name} must be an iterable of labels")
    try:
        labels = tuple(_text(value, field_name) for value in values)
    except TypeError as exc:
        raise ValueError(f"{field_name} must be an iterable of labels") from exc
    if len(labels) != size:
        raise ValueError("timestamps_ms, regimes, sessions, and market_types must have matching shapes")
    return labels


def _market_labels(values: MarketType | str | Sequence[MarketType | str], size: int) -> tuple[str, ...]:
    if isinstance(values, (str, MarketType)):
        raw = (values,) * size
    else:
        raw = tuple(values)
    if len(raw) != size:
        raise ValueError("timestamps_ms, regimes, sessions, and market_types must have matching shapes")
    labels = tuple(_text(value.value if isinstance(value, MarketType) else value, "market_type") for value in raw)
    unsupported = set(labels).difference({MarketType.UM.value, MarketType.CM.value})
    if unsupported:
        raise ValueError("market_types must contain only um or cm")
    if len(set(labels)) != 1:
        raise ValueError("market_types must not mix UM and CM observations")
    return labels


def _validate_values(values: ArrayLike | None, size: int) -> None:
    if values is None:
        return
    array = np.asarray(values)
    if array.ndim == 0 or array.shape[0] != size:
        raise ValueError("values must have the same first dimension as timestamps_ms")
    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
        raise ValueError("values must be numeric and finite")


@dataclass(frozen=True, slots=True)
class RegimeSessionStratum:
    """One market-preserving chronological subset of sample indices."""

    market_type: str
    regime: str
    session: str
    indices: NDArray[np.intp]

    def __post_init__(self) -> None:
        market_type = _market_labels(self.market_type, 1)[0]
        regime = _text(self.regime, "regime")
        session = _text(self.session, "session")
        indices = np.asarray(self.indices)
        if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("indices must be a one-dimensional integer array")
        if indices.size == 0 or np.any(indices < 0) or np.any(np.diff(indices) <= 0):
            raise ValueError("indices must be non-empty, non-negative, and strictly increasing")
        immutable_indices = np.array(indices, dtype=np.intp, copy=True)
        immutable_indices.setflags(write=False)
        object.__setattr__(self, "market_type", market_type)
        object.__setattr__(self, "regime", regime)
        object.__setattr__(self, "session", session)
        object.__setattr__(self, "indices", immutable_indices)


def stratify_regime_session(
    timestamps_ms: ArrayLike,
    regimes: Sequence[str] | NDArray[np.str_],
    sessions: Sequence[str] | NDArray[np.str_],
    *,
    market_types: MarketType | str | Sequence[MarketType | str],
    values: ArrayLike | None = None,
) -> tuple[RegimeSessionStratum, ...]:
    """Group aligned samples by regime and session without mixing market types.

    ``values`` is optional generic feature/return data.  When supplied it is not
    copied or returned; it is validated solely to ensure its sample axis aligns
    with the timestamped labels.  Returned index arrays are private read-only
    copies suitable for deterministic downstream slicing.
    """
    timestamps = _timestamps(timestamps_ms)
    size = timestamps.size
    regime_labels = _labels(regimes, "regimes", size)
    session_labels = _labels(sessions, "sessions", size)
    market_labels = _market_labels(market_types, size)
    _validate_values(values, size)

    positions: dict[tuple[str, str, str], list[int]] = {}
    for index, key in enumerate(zip(market_labels, regime_labels, session_labels, strict=True)):
        positions.setdefault(key, []).append(index)
    return tuple(
        RegimeSessionStratum(market_type, regime, session, np.asarray(indices, dtype=np.intp))
        for (market_type, regime, session), indices in sorted(positions.items())
    )


__all__ = [
    "ParameterSet",
    "ParameterValue",
    "RegimeSessionStratum",
    "filter_completed_runs",
    "parameter_grid",
    "stratify_regime_session",
]
