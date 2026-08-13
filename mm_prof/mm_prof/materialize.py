"""Phase 0 derived-table materialization (NumPy/Numba compute core).

Footprint / imbalance / bar_delta are written per bar_type×bar_size partition
so the full roadmap grid fits in memory on multi-week BTCUSDT windows.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

from mm_prof.flow.aggressor import (
    classify_trades,
    validate_aggressor,
    write_aggressor_validation_report,
)
from mm_prof.flow.depth import build_depth_features
from mm_prof.flow.footprint import (
    DEFAULT_TICK_SIZES,
    BarSpec,
    build_bar_delta,
    build_footprint_levels,
)
from mm_prof.flow.imbalance import detect_stacked_imbalance
from mm_prof.oi.native import load_funding, load_open_interest
from mm_prof.profile.sessions import list_calendar_sessions
from mm_prof.profile.untested import track_untested_zones
from mm_prof.profile.va import profile_histogram_from_trades, session_metrics_from_trades
from mm_prof.profile.windows import (
    DEFAULT_COMPOSITE_WINDOWS,
    DEFAULT_ROLLING_WINDOWS,
    annotate_session_histograms,
    build_composite_profiles,
    build_rolling_profiles,
)
from mm_prof.vision.storage import read_raw_dataset, write_derived_table


DEFAULT_VOLUME_SIZES: tuple[float, ...] = (25.0, 50.0, 100.0, 200.0, 500.0, 1000.0)
DEFAULT_DOLLAR_SIZES: tuple[float, ...] = (
    500_000.0,
    1_000_000.0,
    2_500_000.0,
    5_000_000.0,
    15_000_000.0,
    25_000_000.0,
)
DEFAULT_TIME_SIZES_S: tuple[float, ...] = (60.0, 300.0, 900.0, 3600.0)


@dataclass(frozen=True, slots=True)
class MaterializeResult:
    classified_trades: dict[str, np.ndarray]
    session_metrics: dict[str, np.ndarray]
    profile_histogram: dict[str, np.ndarray]
    window_metrics: dict[str, np.ndarray]
    depth_features: dict[str, np.ndarray]
    untested_zones: dict[str, np.ndarray]
    open_interest: dict[str, np.ndarray]
    funding: dict[str, np.ndarray]
    aggressor_validation: dict
    bar_specs_written: tuple[str, ...]
    footprint_rows: int
    bar_delta_rows: int
    imbalance_rows: int


def _concat_column_dicts(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    parts = [p for p in parts if p and next(iter(p.values())).shape[0] > 0]
    if not parts:
        return {}
    keys = parts[0].keys()
    out: dict[str, np.ndarray] = {}
    for key in keys:
        out[key] = np.concatenate([p[key] for p in parts])
    return out


def default_bar_specs() -> list[BarSpec]:
    """Full roadmap bar grid — never smoke-scoped."""
    specs = [BarSpec("tick", float(size)) for size in DEFAULT_TICK_SIZES]
    specs.extend(BarSpec("volume", float(s)) for s in DEFAULT_VOLUME_SIZES)
    specs.extend(BarSpec("dollar", float(s)) for s in DEFAULT_DOLLAR_SIZES)
    specs.extend(BarSpec("time", float(s)) for s in DEFAULT_TIME_SIZES_S)
    return specs


def _n(d: dict[str, np.ndarray]) -> int:
    if not d:
        return 0
    return int(next(iter(d.values())).shape[0])


def materialize_symbol(
    root: Path,
    symbol: str,
    *,
    value_area_fraction: float = 0.70,
    bar_specs: list[BarSpec] | None = None,
    imbalance_ratio: float = 3.0,
    min_stack_length: int = 3,
    write: bool = True,
    validation_report_path: Path | None = None,
    skip_footprint: bool = False,
    rolling_histograms: bool | None = None,
    skip_composite: bool | None = None,
) -> MaterializeResult:
    trades = read_raw_dataset(root, dataset="aggTrades", symbol=symbol)
    if not trades:
        raise FileNotFoundError(f"no aggTrades parquet under {root} for {symbol}")

    print(f"[materialize] classified trades n={trades['ts'].shape[0]}", flush=True)
    classified = classify_trades(trades)

    n = classified["ts"].shape[0]
    if n > 2_000_000:
        step = max(n // 2_000_000, 1)
        sample = {k: v[::step] for k, v in classified.items()}
    else:
        sample = classified
    aggressor_report = validate_aggressor(sample)
    report_path = validation_report_path or (
        Path(root).parent / "AGGRESSOR_VALIDATION.md"
        if Path(root).name == "data"
        else Path(root) / "AGGRESSOR_VALIDATION.md"
    )
    if write:
        write_aggressor_validation_report(
            aggressor_report,
            Path(str(report_path).replace(".md", ".json")),
        )
        write_derived_table(root, "classified_trades", classified, symbol=symbol)
        print(
            f"[materialize] aggressor trust_flag="
            f"{aggressor_report.get('trust_exchange_flag_for_production')} "
            f"agree={aggressor_report.get('flag_vs_tick', {}).get('agree')}",
            flush=True,
        )

    specs = bar_specs if bar_specs is not None else default_bar_specs()
    footprint_rows = 0
    bar_delta_rows = 0
    imbalance_rows = 0
    written_labels: list[str] = []

    if skip_footprint:
        written_labels = [f"{s.bar_type}:{s.label()}" for s in specs]
        print(
            f"[materialize] skip_footprint=True; assuming existing grid "
            f"({len(written_labels)} specs)",
            flush=True,
        )
    else:
        for i, spec in enumerate(specs):
            label = f"{spec.bar_type}:{spec.label()}"
            print(f"[materialize] footprint {i+1}/{len(specs)} {label}", flush=True)
            levels = build_footprint_levels(classified, spec)
            delta = build_bar_delta(levels) if levels else {}
            imb = (
                detect_stacked_imbalance(
                    levels,
                    ratio_threshold=imbalance_ratio,
                    min_stack_length=min_stack_length,
                )
                if levels
                else {}
            )
            footprint_rows += _n(levels)
            bar_delta_rows += _n(delta)
            imbalance_rows += _n(imb)
            written_labels.append(label)
            if write and levels:
                parts = {"bar_type": spec.bar_type, "bar_size": spec.label()}
                write_derived_table(
                    root, "footprint_levels", levels, symbol=symbol, extra_partitions=parts
                )
                write_derived_table(
                    root, "bar_delta", delta, symbol=symbol, extra_partitions=parts
                )
                write_derived_table(
                    root, "imbalance_levels", imb, symbol=symbol, extra_partitions=parts
                )
            # Drop large arrays before next spec
            del levels, delta, imb

    print("[materialize] sessions + profiles", flush=True)
    # Calendar enumeration — never expand per-trade session matches on full ticks.
    sessions = list_calendar_sessions(classified["ts"])
    print(f"[materialize] calendar sessions n={len(sessions)}", flush=True)

    # Pre-filter + sort once so each session is a searchsorted slice (not a full scan).
    sym_mask = np.asarray(classified["symbol"]).astype(str) == symbol
    if not np.all(sym_mask):
        classified_sym = {k: v[sym_mask] for k, v in classified.items()}
    else:
        classified_sym = classified
    order = np.argsort(classified_sym["ts"], kind="mergesort")
    if not np.all(order == np.arange(order.shape[0])):
        classified_sym = {k: v[order] for k, v in classified_sym.items()}
    ts_sorted = classified_sym["ts"].astype(np.int64)

    metrics_parts: list[dict[str, np.ndarray]] = []
    hist_parts: list[dict[str, np.ndarray]] = []
    for i, sess in enumerate(sessions):
        if (i + 1) % 50 == 0 or i == 0:
            print(f"[materialize] session profile {i+1}/{len(sessions)}", flush=True)
        s0 = int(sess["session_start"])  # type: ignore[arg-type]
        s1 = int(sess["session_end"])  # type: ignore[arg-type]
        lo = int(np.searchsorted(ts_sorted, s0, side="left"))
        hi = int(np.searchsorted(ts_sorted, s1, side="left"))
        if hi <= lo:
            continue
        slice_cols = {k: v[lo:hi] for k, v in classified_sym.items()}
        metrics_parts.append(
            session_metrics_from_trades(
                slice_cols,
                symbol=symbol,
                session_id=str(sess["session_id"]),
                session_name=str(sess["session_name"]),
                session_start=s0,
                session_end=s1,
                value_area_fraction=value_area_fraction,
            )
        )
        hist_parts.append(
            profile_histogram_from_trades(
                slice_cols,
                symbol=symbol,
                profile_id=str(sess["session_id"]),
                profile_start=s0,
                profile_end=s1,
            )
        )

    session_metrics = _concat_column_dicts(metrics_parts)
    del metrics_parts
    session_hist = annotate_session_histograms(_concat_column_dicts(hist_parts))
    del hist_parts

    # Default: drop rolling histogram rows above ~40M trades (metrics still written).
    if rolling_histograms is None:
        rolling_histograms = n <= 40_000_000
    print(
        f"[materialize] rolling profiles (histograms={rolling_histograms})",
        flush=True,
    )
    roll_hist, roll_metrics = build_rolling_profiles(
        classified,
        symbol=symbol,
        specs=DEFAULT_ROLLING_WINDOWS,
        value_area_fraction=value_area_fraction,
        include_histograms=bool(rolling_histograms),
    )
    # Composite hist merges are O(n_sessions × bins); skip on long windows
    # (Phase 2 harness loads session profiles only).
    if skip_composite is None:
        skip_composite = len(sessions) > 200
    if skip_composite:
        print(
            f"[materialize] skip_composite=True (sessions={len(sessions)}); "
            "window_metrics from rolling only",
            flush=True,
        )
        comp_hist, comp_metrics = {}, {}
    else:
        print("[materialize] composite profiles", flush=True)
        comp_hist, comp_metrics = build_composite_profiles(
            session_metrics,
            session_hist,
            symbol=symbol,
            specs=DEFAULT_COMPOSITE_WINDOWS,
            value_area_fraction=value_area_fraction,
        )
    profile_histogram = _concat_column_dicts(
        [p for p in (session_hist, roll_hist, comp_hist) if p]
    )
    window_metrics = _concat_column_dicts(
        [p for p in (roll_metrics, comp_metrics) if p]
    )

    print("[materialize] untested zones", flush=True)
    untested = (
        track_untested_zones(
            session_metrics, classified, profile_histograms=session_hist
        )
        if session_metrics
        else {}
    )
    print(f"[materialize] untested zones n={_n(untested)}", flush=True)

    print("[materialize] depth features", flush=True)
    book = read_raw_dataset(root, dataset="bookDepth", symbol=symbol)
    depth_features = build_depth_features(book, symbol=symbol) if book else {}

    oi = load_open_interest(root)
    funding = load_funding(root)

    if write:
        print("[materialize] writing derived tables", flush=True)
        write_derived_table(root, "session_metrics", session_metrics, symbol=symbol)
        write_derived_table(root, "profile_histogram", profile_histogram, symbol=symbol)
        if window_metrics:
            write_derived_table(root, "window_metrics", window_metrics, symbol=symbol)
        if depth_features:
            write_derived_table(root, "depth_features", depth_features, symbol=symbol)
        write_derived_table(root, "untested_zones", untested, symbol=symbol)
        if oi and next(iter(oi.values())).shape[0]:
            write_derived_table(root, "open_interest", oi, symbol=symbol)
        if funding and next(iter(funding.values())).shape[0]:
            write_derived_table(root, "funding", funding, symbol=symbol)
        print("[materialize] write complete", flush=True)

    return MaterializeResult(
        classified_trades=classified,
        session_metrics=session_metrics,
        profile_histogram=profile_histogram,
        window_metrics=window_metrics,
        depth_features=depth_features,
        untested_zones=untested,
        open_interest=oi,
        funding=funding,
        aggressor_validation=aggressor_report,
        bar_specs_written=tuple(written_labels),
        footprint_rows=footprint_rows,
        bar_delta_rows=bar_delta_rows,
        imbalance_rows=imbalance_rows,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Materialize Phase 0 derived tables.")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--value-area-fraction", type=float, default=0.70)
    parser.add_argument(
        "--skip-footprint",
        action="store_true",
        help="Skip footprint/bar_delta/imbalance rebuild (resume profiles after a prior run).",
    )
    parser.add_argument(
        "--rolling-histograms",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Store full rolling histogram rows (default: off when trades > 40M).",
    )
    parser.add_argument(
        "--skip-composite",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Skip composite last-N session profiles (default: on when sessions > 200).",
    )
    args = parser.parse_args(argv)

    try:
        result = materialize_symbol(
            Path(args.data_root),
            args.symbol,
            value_area_fraction=args.value_area_fraction,
            skip_footprint=bool(args.skip_footprint),
            rolling_histograms=args.rolling_histograms,
            skip_composite=args.skip_composite,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        {
            "classified_trades": _n(result.classified_trades),
            "footprint_rows": result.footprint_rows,
            "bar_delta_rows": result.bar_delta_rows,
            "imbalance_rows": result.imbalance_rows,
            "bar_specs": list(result.bar_specs_written),
            "session_metrics": _n(result.session_metrics),
            "profile_histogram": _n(result.profile_histogram),
            "window_metrics": _n(result.window_metrics),
            "depth_features": _n(result.depth_features),
            "untested_zones": _n(result.untested_zones),
            "open_interest": _n(result.open_interest),
            "funding": _n(result.funding),
            "aggressor_trust_flag": result.aggressor_validation.get(
                "trust_exchange_flag_for_production"
            ),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
