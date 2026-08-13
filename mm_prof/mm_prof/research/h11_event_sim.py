"""Causal H11 absorbed-stack fade event book (not MM).

Entry is at confirmation bar close (``i0 + J``) unless ``entry_mode='lookahead'``,
which timestamps at stack close while still using the J-bar filter (the notebook
paper-sim timing — not tradable).

Stack: NumPy. Polars only via ``load_research_data`` / parquet column select.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from itertools import product
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from mm_prof.research.forward import mid_at_or_after
from mm_prof.research.h11_signal import H11SignalParams, h11_absorbed_rows
from mm_prof.research.load import (
    ResearchData,
    derived_table_path,
    filter_bar_delta,
    load_table,
)
from mm_prof.research.stats import compute_holdout_cut

try:
    from mm_prof.io_parquet import frame_to_columns
except ImportError:  # pragma: no cover
    frame_to_columns = None  # type: ignore[misc, assignment]


US_DAY = 86_400_000_000
SECONDS_PER_YEAR = 365.25 * 24 * 3600.0

EntryMode = Literal["causal", "lookahead", "immediate"]
OverlapMode = Literal["skip", "replace"]


@dataclass(frozen=True, slots=True)
class H11EventParams:
    """Event-book knobs. Costs are round-trip bps charged on each fill pair."""

    bar_type: str = "time"
    bar_size: str = "3600s"
    min_stack: int = 3
    ratio_thresh: float = 2.0
    j: int = 3
    delta_bps: float = 5.0
    hold_bars: int = 2
    roundtrip_bps: float = 8.0
    entry_mode: EntryMode = "causal"
    overlap: OverlapMode = "skip"
    invalidate: bool = True
    size: float = 1.0


@dataclass
class H11EventResult:
    params: H11EventParams
    entry_ts: np.ndarray
    exit_ts: np.ndarray
    sign: np.ndarray
    pnl: np.ndarray
    equity: np.ndarray
    drawdown: np.ndarray
    entry_px: np.ndarray
    exit_px: np.ndarray
    invalidated: np.ndarray
    stats: dict[str, Any] = field(default_factory=dict)
    stats_is: dict[str, Any] = field(default_factory=dict)
    stats_oos: dict[str, Any] = field(default_factory=dict)
    daily_ts: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    daily_pnl: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    daily_equity: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))


def _empty_cols() -> dict[str, np.ndarray]:
    return {
        "ts": np.empty(0, dtype=np.int64),
        "price": np.empty(0, dtype=np.float64),
    }


def _minimal_data(
    root: Path,
    symbol: str,
    trades: dict[str, np.ndarray],
    bar_delta: dict[str, np.ndarray],
) -> ResearchData:
    from mm_prof.research.stats import HOLDOUT_CALENDAR_DAYS

    n_days = int(np.unique(trades["ts"] // US_DAY).size) if trades["ts"].size else 0
    cut, meta = compute_holdout_cut(trades["ts"], holdout_calendar_days=HOLDOUT_CALENDAR_DAYS)
    empty_i = np.empty(0, dtype=np.int64)
    empty_f = np.empty(0, dtype=np.float64)
    return ResearchData(
        root=root,
        symbol=symbol,
        trades=trades,
        sessions={
            "session_start": empty_i,
            "session_end": empty_i,
            "vwap": empty_f,
            "vwap_std": empty_f,
            "poc": empty_f,
        },
        profiles={},
        zones={},
        oi={"ts": empty_i, "sum_open_interest": empty_f},
        funding={"ts": empty_i, "funding_rate": empty_f},
        bar_delta=bar_delta,
        n_calendar_days=n_days,
        holdout_cut_us=cut,
        holdout_calendar_days=HOLDOUT_CALENDAR_DAYS,
        holdout_meta=meta,
    )


def load_h11_bundle(
    data_root: Path | str,
    symbol: str = "BTCUSDT",
    *,
    bar_type: str = "time",
    bar_size: str = "3600s",
) -> ResearchData:
    """Load trades (ts, price) + one bar_delta spec. Skips MM tables."""
    root = Path(data_root)
    pl = None
    try:
        import polars as pl  # type: ignore
    except ImportError:
        pl = None

    trade_path = derived_table_path(root, "classified_trades", symbol) / "part.parquet"
    if pl is not None and trade_path.exists() and frame_to_columns is not None:
        frame = pl.scan_parquet(str(trade_path)).select(["ts", "price"]).collect()
        trades = frame_to_columns(frame)
    else:
        full = load_table(root, "classified_trades", symbol)
        trades = {"ts": full["ts"], "price": full["price"]}
    order = np.argsort(trades["ts"], kind="mergesort")
    if not np.all(order == np.arange(order.shape[0])):
        trades = {k: v[order] for k, v in trades.items()}

    bar_path = (
        derived_table_path(root, "bar_delta", symbol)
        / f"bar_type={bar_type}"
        / f"bar_size={bar_size}"
        / "part.parquet"
    )
    if bar_path.exists():
        from mm_prof.io_parquet import read_columns_parquet

        bar_delta = read_columns_parquet(bar_path)
    else:
        all_bars = load_table(root, "bar_delta", symbol)
        bar_delta = filter_bar_delta(all_bars, bar_type, bar_size)
    return _minimal_data(root, symbol, trades, bar_delta)


def _signal_params(p: H11EventParams) -> H11SignalParams:
    return H11SignalParams(
        bar_type=p.bar_type,
        bar_size=p.bar_size,
        min_stack=p.min_stack,
        j=p.j,
        m=p.hold_bars + p.j,
        delta_bps=p.delta_bps,
        ratio_thresh=p.ratio_thresh,
        require_absorption=p.entry_mode != "immediate",
    )


def _bar_mids(data: ResearchData, bars: dict[str, np.ndarray]) -> np.ndarray:
    return mid_at_or_after(data.trade_ts, data.trade_px, bars["bar_end"].astype(np.int64))


def _first_invalidation(
    mid: np.ndarray,
    start_i: int,
    stop_i: int,
    sign: float,
    mid0: float,
    thr: float,
) -> int | None:
    """First bar in (start_i, stop_i] that breaks absorption. None if none."""
    if stop_i <= start_i:
        return None
    if sign < 0:
        # short: continuation = new high vs stack mid
        for i in range(start_i + 1, stop_i + 1):
            if np.isfinite(mid[i]) and float(mid[i]) >= mid0 + thr:
                return i
    else:
        for i in range(start_i + 1, stop_i + 1):
            if np.isfinite(mid[i]) and float(mid[i]) <= mid0 - thr:
                return i
    return None


def _trade_stats(
    entry_ts: np.ndarray,
    exit_ts: np.ndarray,
    pnl: np.ndarray,
    *,
    window_start: int,
    window_end: int,
    n_calendar_days: int,
) -> dict[str, Any]:
    mask = (
        (entry_ts >= int(window_start))
        & (entry_ts < int(window_end))
        & np.isfinite(pnl)
    )
    p = pnl[mask]
    et = entry_ts[mask]
    xt = exit_ts[mask]
    n = int(p.size)
    total = float(np.sum(p)) if n else 0.0
    win = float(np.mean(p > 0.0)) if n else float("nan")
    if n == 0 or window_end <= window_start:
        return {
            "n_trades": 0,
            "total_pnl": 0.0,
            "win_rate": float("nan"),
            "mean_pnl": float("nan"),
            "sharpe_ann": float("nan"),
            "max_drawdown": 0.0,
            "time_in_market": 0.0,
            "n_days": 0,
        }
    day0 = int(window_start // US_DAY)
    day1 = int((window_end - 1) // US_DAY)
    n_days = int(day1 - day0 + 1)
    daily = np.zeros(n_days, dtype=np.float64)
    for i in range(n):
        d = int(et[i] // US_DAY) - day0
        if 0 <= d < n_days:
            daily[d] += float(p[i])
    mu = float(np.mean(daily))
    sd = float(np.std(daily))
    sharpe = float(mu / sd * np.sqrt(365.25)) if sd > 1e-15 else float("nan")
    eq = np.cumsum(p)
    peak = np.maximum.accumulate(eq)
    dd = eq - peak
    max_dd = float(np.min(dd)) if dd.size else 0.0
    span = float(max(window_end - window_start, 1))
    tim = float(np.sum(np.clip(xt.astype(np.float64) - et.astype(np.float64), 0, None)) / span)
    return {
        "n_trades": n,
        "total_pnl": total,
        "win_rate": win,
        "mean_pnl": float(np.mean(p)) if n else float("nan"),
        "sharpe_ann": sharpe,
        "max_drawdown": max_dd,
        "time_in_market": tim,
        "n_days": int(n_calendar_days if n_calendar_days > 0 else n_days),
        "n_days_window": n_days,
    }


def run_h11_event_sim(
    data: ResearchData,
    params: H11EventParams | None = None,
    *,
    bars: dict[str, np.ndarray] | None = None,
    mid: np.ndarray | None = None,
    absorbed: dict[str, np.ndarray] | None = None,
) -> H11EventResult:
    """Path-dependent event book on absorbed H11 stacks."""
    p = params or H11EventParams()
    sp = _signal_params(p)
    if bars is None:
        bars = filter_bar_delta(data.bar_delta, p.bar_type, p.bar_size)
    if mid is None:
        mid = _bar_mids(data, bars)
    bar_end = bars["bar_end"].astype(np.int64)
    n_bars = int(bar_end.shape[0])
    if absorbed is None:
        absorbed = h11_absorbed_rows(data, sp, bars=bars, mid=mid)

    i0s = absorbed["i0"]
    signs = absorbed["sign"]
    mid0s = absorbed["mid0"]
    J = int(p.j)
    hold = int(p.hold_bars)
    cost = float(p.roundtrip_bps) * 1e-4
    thr = float(p.delta_bps) * 1e-4

    planned: list[tuple[int, int, float, float]] = []
    for k in range(i0s.shape[0]):
        i0 = int(i0s[k])
        sign = float(signs[k])
        mid0 = float(mid0s[k])
        if p.entry_mode == "causal":
            entry_i = i0 + J
        else:
            # lookahead (filtered) and immediate (all stacks) enter at stack close
            entry_i = i0
        if entry_i < 0 or entry_i >= n_bars or not np.isfinite(mid[entry_i]):
            continue
        planned_exit = min(entry_i + hold, n_bars - 1)
        if planned_exit <= entry_i:
            continue
        exit_i = planned_exit
        invalidated = False
        if p.invalidate:
            inv = _first_invalidation(
                mid, entry_i, planned_exit, sign, mid0, thr * mid0
            )
            if inv is not None:
                exit_i = int(inv)
                invalidated = True
        if exit_i <= entry_i or not np.isfinite(mid[exit_i]):
            continue
        planned.append((entry_i, exit_i, sign, 1.0 if invalidated else 0.0))

    planned.sort(key=lambda t: t[0])
    taken: list[tuple[int, int, float, float]] = []
    busy_until = -1
    for entry_i, exit_i, sign, inv in planned:
        if p.overlap == "skip":
            if entry_i <= busy_until:
                continue
            taken.append((entry_i, exit_i, sign, inv))
            busy_until = exit_i
        else:
            if taken and entry_i <= taken[-1][1]:
                prev = taken[-1]
                taken[-1] = (prev[0], entry_i, prev[2], prev[3])
            taken.append((entry_i, exit_i, sign, inv))

    n = len(taken)
    entry_ts = np.empty(n, dtype=np.int64)
    exit_ts = np.empty(n, dtype=np.int64)
    sign_a = np.empty(n, dtype=np.float64)
    pnl = np.empty(n, dtype=np.float64)
    entry_px = np.empty(n, dtype=np.float64)
    exit_px = np.empty(n, dtype=np.float64)
    invalidated = np.empty(n, dtype=np.bool_)
    for i, (ei, xi, sign, inv) in enumerate(taken):
        px0 = float(mid[ei])
        px1 = float(mid[xi])
        entry_ts[i] = int(bar_end[ei])
        exit_ts[i] = int(bar_end[xi])
        sign_a[i] = sign
        entry_px[i] = px0
        exit_px[i] = px1
        invalidated[i] = bool(inv)
        gross = sign * (px1 - px0) / px0 if px0 > 0 else 0.0
        pnl[i] = float(p.size) * (gross - cost)

    equity = np.cumsum(pnl) if n else np.empty(0, dtype=np.float64)
    if n:
        peak = np.maximum.accumulate(equity)
        drawdown = equity - peak
    else:
        drawdown = np.empty(0, dtype=np.float64)

    t0 = int(bar_end[0]) if n_bars else 0
    t1 = int(bar_end[-1]) + 1 if n_bars else 1
    cut = int(data.holdout_cut_us) if data.holdout_cut_us is not None else t1
    stats = _trade_stats(
        entry_ts, exit_ts, pnl, window_start=t0, window_end=t1, n_calendar_days=data.n_calendar_days
    )
    stats_is = _trade_stats(
        entry_ts, exit_ts, pnl, window_start=t0, window_end=cut, n_calendar_days=0
    )
    stats_oos = _trade_stats(
        entry_ts, exit_ts, pnl, window_start=cut, window_end=t1, n_calendar_days=0
    )
    stats["holdout_cut_us"] = cut
    stats["entry_mode"] = p.entry_mode

    day0 = t0 // US_DAY
    day1 = (t1 - 1) // US_DAY
    n_days = int(day1 - day0 + 1)
    daily_pnl = np.zeros(max(n_days, 0), dtype=np.float64)
    for i in range(n):
        d = int(entry_ts[i] // US_DAY) - int(day0)
        if 0 <= d < daily_pnl.shape[0]:
            daily_pnl[d] += float(pnl[i])
    daily_ts = (np.arange(daily_pnl.shape[0], dtype=np.int64) + int(day0)) * US_DAY
    daily_equity = np.cumsum(daily_pnl) if daily_pnl.size else np.empty(0, dtype=np.float64)

    return H11EventResult(
        params=p,
        entry_ts=entry_ts,
        exit_ts=exit_ts,
        sign=sign_a,
        pnl=pnl,
        equity=equity,
        drawdown=drawdown,
        entry_px=entry_px,
        exit_px=exit_px,
        invalidated=invalidated,
        stats=stats,
        stats_is=stats_is,
        stats_oos=stats_oos,
        daily_ts=daily_ts,
        daily_pnl=daily_pnl,
        daily_equity=daily_equity,
    )


def _row_from_result(res: H11EventResult) -> dict[str, Any]:
    p = res.params
    row: dict[str, Any] = {
        "entry_mode": p.entry_mode,
        "min_stack": p.min_stack,
        "ratio_thresh": p.ratio_thresh,
        "j": p.j,
        "hold_bars": p.hold_bars,
        "roundtrip_bps": p.roundtrip_bps,
        "overlap": p.overlap,
        "invalidate": p.invalidate,
        "sharpe_ann": res.stats.get("sharpe_ann"),
        "total_pnl": res.stats.get("total_pnl"),
        "n_trades": res.stats.get("n_trades"),
        "win_rate": res.stats.get("win_rate"),
        "max_drawdown": res.stats.get("max_drawdown"),
        "time_in_market": res.stats.get("time_in_market"),
        "sharpe_is": res.stats_is.get("sharpe_ann"),
        "pnl_is": res.stats_is.get("total_pnl"),
        "n_is": res.stats_is.get("n_trades"),
        "sharpe_oos": res.stats_oos.get("sharpe_ann"),
        "pnl_oos": res.stats_oos.get("total_pnl"),
        "n_oos": res.stats_oos.get("n_trades"),
    }
    return row


def sweep_h11_event(
    data: ResearchData,
    grid: dict[str, Sequence[Any]],
    *,
    base: H11EventParams | None = None,
) -> tuple[list[dict[str, Any]], list[H11EventResult]]:
    """Cartesian sweep. Stacks/mids cached per (min_stack, ratio, j)."""
    base = base or H11EventParams()
    keys = list(grid.keys())
    values = [list(grid[k]) for k in keys]
    bars = filter_bar_delta(data.bar_delta, base.bar_type, base.bar_size)
    mid = _bar_mids(data, bars)
    absorbed_cache: dict[tuple[Any, ...], dict[str, np.ndarray]] = {}
    rows: list[dict[str, Any]] = []
    results: list[H11EventResult] = []
    for combo in product(*values):
        kw = dict(zip(keys, combo))
        p = H11EventParams(**{**asdict(base), **kw})
        ck = (p.min_stack, p.ratio_thresh, p.j, p.delta_bps, p.entry_mode != "immediate")
        if ck not in absorbed_cache:
            absorbed_cache[ck] = h11_absorbed_rows(
                data, _signal_params(p), bars=bars, mid=mid
            )
        res = run_h11_event_sim(
            data, p, bars=bars, mid=mid, absorbed=absorbed_cache[ck]
        )
        rows.append(_row_from_result(res))
        results.append(res)
    return rows, results


def select_best(
    rows: Sequence[dict[str, Any]],
    *,
    min_is_trades: int = 30,
    key: str = "sharpe_is",
) -> dict[str, Any] | None:
    """Pick on in-sample Sharpe only (holdout protocol)."""
    eligible = [
        r
        for r in rows
        if r.get("entry_mode") == "causal"
        and int(r.get("n_is") or 0) >= min_is_trades
        and r.get(key) == r.get(key)
    ]
    if not eligible:
        return None
    return max(eligible, key=lambda r: float(r[key]))


def _json_ready(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_ready(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def default_grid() -> dict[str, list[Any]]:
    return {
        "entry_mode": ["causal", "lookahead"],
        "min_stack": [3, 5],
        "ratio_thresh": [2.0, 3.0, 4.0, 5.0],
        "j": [1, 2, 3],
        "hold_bars": [1, 2, 4],
        "roundtrip_bps": [2.0, 8.0],
        "invalidate": [True, False],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="H11 causal event-fade sweep")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument(
        "--write-json",
        type=Path,
        default=Path("data/research/h11_event_sweep.json"),
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    data = load_h11_bundle(args.data_root, args.symbol)
    rows, results = sweep_h11_event(data, default_grid())
    best = select_best(rows)
    named: dict[str, H11EventParams] = {
        "causal_8bps": H11EventParams(
            entry_mode="causal",
            ratio_thresh=2.0,
            min_stack=3,
            j=3,
            hold_bars=2,
            roundtrip_bps=8.0,
            invalidate=True,
        ),
        "lookahead_8bps": H11EventParams(
            entry_mode="lookahead",
            ratio_thresh=2.0,
            min_stack=3,
            j=3,
            hold_bars=2,
            roundtrip_bps=8.0,
            invalidate=True,
        ),
        "causal_2bps": H11EventParams(
            entry_mode="causal",
            ratio_thresh=2.0,
            min_stack=3,
            j=3,
            hold_bars=2,
            roundtrip_bps=2.0,
            invalidate=True,
        ),
    }
    if best is not None:
        named["best_is"] = H11EventParams(
            entry_mode="causal",
            min_stack=int(best["min_stack"]),
            ratio_thresh=float(best["ratio_thresh"]),
            j=int(best["j"]),
            hold_bars=int(best["hold_bars"]),
            roundtrip_bps=float(best["roundtrip_bps"]),
            invalidate=bool(best["invalidate"]),
        )
    bars = filter_bar_delta(data.bar_delta, "time", "3600s")
    mid = _bar_mids(data, bars)
    equities: dict[str, Any] = {}
    for name, p in named.items():
        res = run_h11_event_sim(data, p, bars=bars, mid=mid)
        equities[name] = {
            "params": asdict(p),
            "stats": res.stats,
            "stats_is": res.stats_is,
            "stats_oos": res.stats_oos,
            "daily_ts": [int(x) for x in res.daily_ts.tolist()],
            "daily_equity": [float(x) for x in res.daily_equity.tolist()],
            "daily_pnl": [float(x) for x in res.daily_pnl.tolist()],
        }
    payload = {
        "symbol": args.symbol,
        "n_calendar_days": data.n_calendar_days,
        "holdout_cut_us": data.holdout_cut_us,
        "holdout_meta": data.holdout_meta,
        "n_cells": len(rows),
        "best_causal_is": best,
        "rows": rows,
        "equities": equities,
    }
    args.write_json.parent.mkdir(parents=True, exist_ok=True)
    args.write_json.write_text(json.dumps(_json_ready(payload), indent=2))
    print(f"wrote {args.write_json} cells={len(rows)}")
    if best is not None:
        print(
            "best IS causal: "
            f"ratio={best['ratio_thresh']} stack={best['min_stack']} "
            f"J={best['j']} hold={best['hold_bars']} "
            f"cost={best['roundtrip_bps']} inv={best['invalidate']} "
            f"sharpe_is={best['sharpe_is']:.3f} sharpe_oos={best['sharpe_oos']}"
        )
    _ = results
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
