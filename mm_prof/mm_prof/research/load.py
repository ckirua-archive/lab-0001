"""Load Phase 0 derived tables into NumPy column-dicts (Polars I/O only)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from mm_prof.io_parquet import frame_to_columns, read_columns_parquet


def _require_polars():
    import polars as pl

    return pl


@dataclass
class ResearchData:
    """In-memory research tables for the materialised BTCUSDT window."""

    root: Path
    symbol: str
    trades: dict[str, np.ndarray]
    sessions: dict[str, np.ndarray]
    profiles: dict[str, np.ndarray]
    zones: dict[str, np.ndarray]
    oi: dict[str, np.ndarray]
    funding: dict[str, np.ndarray]
    bar_delta: dict[str, np.ndarray]
    depth: dict[str, np.ndarray] = field(default_factory=dict)
    window_metrics: dict[str, np.ndarray] = field(default_factory=dict)
    n_calendar_days: int = 0
    # Absolute T_hold (us): tune/param grids on [T0, T_hold); last N calendar days held-out.
    holdout_cut_us: int | None = None
    holdout_calendar_days: int = 30
    holdout_meta: dict = field(default_factory=dict)
    # Lazy / filtered stack events keyed by (bar_type, bar_size)
    stack_cache: dict[tuple[str, str], dict[str, np.ndarray]] = field(default_factory=dict)

    @property
    def trade_ts(self) -> np.ndarray:
        return self.trades["ts"]

    @property
    def trade_px(self) -> np.ndarray:
        return self.trades["price"]

    @property
    def trade_qty(self) -> np.ndarray:
        return self.trades["quantity"]

    @property
    def trade_side(self) -> np.ndarray:
        return self.trades["aggressor_side"].astype(np.int8, copy=False)


def derived_table_path(root: Path, table: str, symbol: str) -> Path:
    """Directory for a derived table (may contain nested hive part.parquet files)."""
    return root / "derived" / f"table={table}" / f"symbol={symbol}"


def load_table(root: Path, table: str, symbol: str) -> dict[str, np.ndarray]:
    path = derived_table_path(root, table, symbol)
    single = path / "part.parquet"
    if single.exists():
        return read_columns_parquet(single)
    if path.exists() and any(path.rglob("part.parquet")):
        return read_columns_parquet(path)
    raise FileNotFoundError(path)


def load_table_optional(root: Path, table: str, symbol: str) -> dict[str, np.ndarray]:
    path = derived_table_path(root, table, symbol)
    single = path / "part.parquet"
    if single.exists():
        return read_columns_parquet(single)
    if path.exists() and any(path.rglob("part.parquet")):
        return read_columns_parquet(path)
    return {}


def load_research_data(
    data_root: Path | str,
    symbol: str = "BTCUSDT",
    *,
    profile_window_types: tuple[str, ...] = ("session",),
) -> ResearchData:
    root = Path(data_root)
    trades = load_table(root, "classified_trades", symbol)
    # Ensure sorted by ts for searchsorted mid lookups.
    order = np.argsort(trades["ts"], kind="mergesort")
    if not np.all(order == np.arange(order.shape[0])):
        trades = {k: v[order] for k, v in trades.items()}

    from mm_prof.research.stats import HOLDOUT_CALENDAR_DAYS, compute_holdout_cut

    profiles = _load_profiles_filtered(root, symbol, profile_window_types)
    n_days = int(np.unique(trades["ts"] // 86_400_000_000).size)
    cut, holdout_meta = compute_holdout_cut(
        trades["ts"], holdout_calendar_days=HOLDOUT_CALENDAR_DAYS
    )
    return ResearchData(
        root=root,
        symbol=symbol,
        trades=trades,
        sessions=load_table(root, "session_metrics", symbol),
        profiles=profiles,
        zones=load_table(root, "untested_zones", symbol),
        oi=load_table(root, "open_interest", symbol),
        funding=load_table(root, "funding", symbol),
        bar_delta=load_table(root, "bar_delta", symbol),
        depth=load_table_optional(root, "depth_features", symbol),
        window_metrics=load_table_optional(root, "window_metrics", symbol),
        n_calendar_days=n_days,
        holdout_cut_us=cut,
        holdout_calendar_days=HOLDOUT_CALENDAR_DAYS,
        holdout_meta=holdout_meta,
    )


def _load_profiles_filtered(
    root: Path,
    symbol: str,
    window_types: tuple[str, ...],
) -> dict[str, np.ndarray]:
    """Load profile_histogram rows for selected window_types (Polars filter)."""
    pl = _require_polars()
    path = derived_table_path(root, "profile_histogram", symbol)
    single = path / "part.parquet"
    src = single if single.exists() else path
    if not (single.exists() or (path.exists() and any(path.rglob("part.parquet")))):
        raise FileNotFoundError(path)
    lf = pl.scan_parquet(str(src) if single.exists() else str(path / "**" / "part.parquet"))
    if "window_type" in lf.collect_schema().names():
        lf = lf.filter(pl.col("window_type").is_in(list(window_types)))
    return frame_to_columns(lf.collect())



def list_bar_specs(bar_delta: dict[str, np.ndarray]) -> list[tuple[str, str]]:
    types = bar_delta["bar_type"].astype(str)
    sizes = bar_delta["bar_size"].astype(str)
    keys = sorted(set(zip(types.tolist(), sizes.tolist())))
    return keys


def filter_bar_delta(
    bar_delta: dict[str, np.ndarray],
    bar_type: str,
    bar_size: str,
) -> dict[str, np.ndarray]:
    mask = (bar_delta["bar_type"].astype(str) == bar_type) & (
        bar_delta["bar_size"].astype(str) == bar_size
    )
    idx = np.flatnonzero(mask)
    out = {k: v[idx] for k, v in bar_delta.items()}
    order = np.argsort(out["bar_index"], kind="mergesort")
    return {k: v[order] for k, v in out.items()}


def load_stack_events(
    data: ResearchData,
    bar_type: str,
    bar_size: str,
    min_stack_length: int = 3,
) -> dict[str, np.ndarray]:
    """Load unique stacked-imbalance events for one bar spec (Polars filter → NumPy)."""
    cache_key = (bar_type, f"{bar_size}|{min_stack_length}")
    if cache_key in data.stack_cache:
        return data.stack_cache[cache_key]

    pl = _require_polars()
    path = derived_table_path(data.root, "imbalance_levels", data.symbol)
    # Nested hive: filter by partition columns when present; else scan all parts.
    lf = pl.scan_parquet(str(path / "**" / "part.parquet"))
    lf = lf.filter(
        (pl.col("bar_type") == bar_type)
        & (pl.col("bar_size").cast(pl.Utf8) == str(bar_size))
        & (pl.col("stack_length") >= min_stack_length)
        & pl.col("stack_id").is_not_null()
    )
    frame = (
        lf.group_by("stack_id")
        .agg(
            [
                pl.col("bar_index").max().alias("bar_index"),
                pl.col("bar_end").max().alias("bar_end"),
                pl.col("bar_start").min().alias("bar_start"),
                pl.col("price").min().alias("price_low"),
                pl.col("price").max().alias("price_high"),
                pl.col("stack_length").max().alias("stack_length"),
                pl.col("stack_direction").first().alias("stack_direction"),
                pl.col("imbalance_ratio").max().alias("imbalance_ratio"),
            ]
        )
        .sort("bar_end")
        .collect()
    )
    cols = frame_to_columns(frame)
    data.stack_cache[cache_key] = cols
    return cols


def unique_sorted(values: Iterable[str]) -> list[str]:
    return sorted({str(v) for v in values if v is not None})
