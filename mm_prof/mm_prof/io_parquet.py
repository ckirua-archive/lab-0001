"""Thin Polars Parquet I/O bridge for NumPy column-dicts (optional dep)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _require_polars():
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError(
            "polars is required for Parquet I/O; install mm-prof[parquet] or mm-prof[dev]"
        ) from exc
    return pl


def columns_to_frame(columns: dict[str, np.ndarray]) -> Any:
    pl = _require_polars()
    if not columns:
        return pl.DataFrame()
    series: list[Any] = []
    for key, values in columns.items():
        arr = np.asarray(values)
        if arr.dtype == object:
            # Avoid giant Python list materialization on multi-10M string cols.
            series.append(pl.Series(name=key, values=arr, dtype=pl.Utf8))
        elif arr.dtype == np.bool_ or arr.dtype == bool:
            series.append(pl.Series(name=key, values=arr))
        else:
            series.append(pl.Series(name=key, values=arr))
    return pl.DataFrame(series)


def frame_to_columns(frame: Any) -> dict[str, np.ndarray]:
    cols: dict[str, np.ndarray] = {}
    for name in frame.columns:
        series = frame[name]
        dtype = series.dtype
        # Polars datetime → int64 us
        pl = _require_polars()
        if dtype == pl.Datetime("us", time_zone="UTC") or str(dtype).startswith("Datetime"):
            # to_numpy may yield datetime64[us]
            vals = series.to_numpy()
            if np.issubdtype(vals.dtype, np.datetime64):
                cols[name] = vals.astype("datetime64[us]").astype(np.int64)
            else:
                cols[name] = np.asarray(
                    [int(v.timestamp() * 1_000_000) if v is not None else -1 for v in series.to_list()],
                    dtype=np.int64,
                )
        elif dtype == pl.Boolean:
            cols[name] = series.to_numpy().astype(np.bool_)
        else:
            cols[name] = series.to_numpy()
    return cols


def write_columns_parquet(path: Path, columns: dict[str, np.ndarray]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = columns_to_frame(columns)
    frame.write_parquet(path)
    return int(next(iter(columns.values())).shape[0]) if columns else 0


def read_columns_parquet(path: Path | str) -> dict[str, np.ndarray]:
    pl = _require_polars()
    path = Path(path)
    if path.is_dir():
        parts = sorted(path.rglob("part.parquet"))
        if not parts:
            return {}
        frames = [pl.read_parquet(p) for p in parts]
        frame = frames[0] if len(frames) == 1 else pl.concat(frames, how="diagonal_relaxed")
        return frame_to_columns(frame)
    frame = pl.read_parquet(path)
    return frame_to_columns(frame)
