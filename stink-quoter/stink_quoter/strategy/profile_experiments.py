"""HVN/LVN profile placement grid vs fixed 2% time-bar baseline.

Usage:
  /home/dev/.venvs/dev/bin/python -m stink_quoter.strategy.profile_experiments
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _fmt_row(label: str, m: dict) -> tuple[str, ...]:
    return (
        label[:34],
        str(int(m.get("fills", 0))),
        f"{float(m.get('win_rate', 0)) * 100:.1f}",
        f"{float(m.get('net_pnl_usd', 0)):.2f}",
        f"{float(m.get('avg_pnl_bps', 0)):.1f}",
        f"{float(m.get('sharpe_like', 0)):.2f}",
        f"{float(m.get('max_dd_usd', 0)):.2f}",
    )


def _table(rows: list[tuple[str, ...]], headers: tuple[str, ...]) -> str:
    all_rows = [headers, *rows]
    widths = [max(len(all_rows[i][j]) for i in range(len(all_rows))) for j in range(len(headers))]
    lines = []
    for i, row in enumerate(all_rows):
        lines.append("  ".join(str(cell).rjust(widths[j]) for j, cell in enumerate(row)))
        if i == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


def run_profile_backtest(bars, trades, params):
    """Build info bars + profile limits, then backtest with existing gates."""
    from stink_quoter.strategy.bars import build_info_bars
    from stink_quoter.strategy.profile import compute_profile_limits
    from stink_quoter.strategy.sim import _compute_features, run_backtest

    info = build_info_bars(
        trades,
        kind=params.info_bar_kind,
        tick_n=params.tick_n,
        volume_v=params.volume_v,
    )
    feat = _compute_features(bars, params)
    limits = compute_profile_limits(
        info,
        bars.ts,
        bars.close,
        feat.ref_high,
        mode=params.placement_mode,
        lookback_bars=params.profile_lookback_bars,
        bin_size=params.profile_bin_size,
        bin_mode=params.profile_bin_mode,
        atr_mult=params.profile_atr_mult,
        top_hvn=params.profile_top_hvn,
        min_depth=params.profile_min_depth,
        max_depth=params.profile_max_depth,
        below_hvn_offset_bps=params.below_hvn_offset_bps,
        ref_lookback_bars=params.lookback_w,
    )
    res = run_backtest(bars, params, profile_limits=limits)
    return res, info, limits


def small_grid_configs(base):
    """Compact grid: bar construction × lookback × placement mode."""
    configs = []
    # Tick bars
    for n in (50, 100, 200):
        for lb in (24, 48):
            for mode in ("lvn", "below_hvn"):
                configs.append(
                    base.with_updates(
                        placement_mode=mode,
                        info_bar_kind="tick",
                        tick_n=n,
                        profile_lookback_bars=lb,
                        profile_bin_mode="fixed",
                        profile_bin_size=50.0,
                        profile_min_depth=0.01,
                        profile_max_depth=0.03,
                    )
                )
    # Volume bars ("salad")
    for v in (5.0, 10.0, 25.0):
        for lb in (24, 48):
            for mode in ("lvn", "below_hvn"):
                configs.append(
                    base.with_updates(
                        placement_mode=mode,
                        info_bar_kind="volume",
                        volume_v=v,
                        profile_lookback_bars=lb,
                        profile_bin_mode="fixed",
                        profile_bin_size=50.0,
                        profile_min_depth=0.01,
                        profile_max_depth=0.03,
                    )
                )
    return configs


def _label(p) -> str:
    if p.placement_mode.lower() in ("fixed_depth", "fixed"):
        return "baseline_2pct"
    kind = p.info_bar_kind.lower()
    if kind == "tick":
        core = f"tick{p.tick_n}"
    else:
        core = f"vol{p.volume_v:g}"
    return f"{core}_lb{p.profile_lookback_bars}_{p.placement_mode}"


def run_grid(trades, bars, base, *, configs=None) -> list[dict]:
    from stink_quoter.strategy.sim import run_backtest

    rows: list[dict] = []
    # Baseline fixed 2% on time bars.
    t0 = time.perf_counter()
    base_res = run_backtest(bars, base)
    rows.append(
        {
            "label": "baseline_2pct",
            **base_res.summary(),
            "avg_hold_m": base_res.avg_hold_m,
            "n_info_bars": None,
            "limits_finite": None,
            "elapsed_s": time.perf_counter() - t0,
            "params": base.to_dict(),
        }
    )
    print(
        f"  baseline_2pct fills={base_res.fills} net_usd={base_res.net_pnl_usd:.2f} "
        f"avg_bps={base_res.avg_pnl_bps:.1f} sharpe={base_res.sharpe_like:.2f}"
    )

    cfgs = configs if configs is not None else small_grid_configs(base)
    # Cache info bars by (kind, threshold).
    info_cache: dict[tuple, object] = {}
    from stink_quoter.strategy.bars import build_info_bars
    from stink_quoter.strategy.profile import compute_profile_limits
    from stink_quoter.strategy.sim import _compute_features

    feat = _compute_features(bars, base)

    for p in cfgs:
        lab = _label(p)
        t0 = time.perf_counter()
        kind = p.info_bar_kind.lower()
        thr = float(p.tick_n if kind == "tick" else p.volume_v)
        key = (kind if kind != "salad" else "volume", thr)
        if key not in info_cache:
            info_cache[key] = build_info_bars(
                trades, kind=p.info_bar_kind, tick_n=p.tick_n, volume_v=p.volume_v
            )
        info = info_cache[key]
        limits = compute_profile_limits(
            info,
            bars.ts,
            bars.close,
            feat.ref_high,
            mode=p.placement_mode,
            lookback_bars=p.profile_lookback_bars,
            bin_size=p.profile_bin_size,
            bin_mode=p.profile_bin_mode,
            atr_mult=p.profile_atr_mult,
            top_hvn=p.profile_top_hvn,
            min_depth=p.profile_min_depth,
            max_depth=p.profile_max_depth,
            below_hvn_offset_bps=p.below_hvn_offset_bps,
            ref_lookback_bars=p.lookback_w,
        )
        res = run_backtest(bars, p, profile_limits=limits)
        elapsed = time.perf_counter() - t0
        row = {
            "label": lab,
            **res.summary(),
            "avg_hold_m": res.avg_hold_m,
            "n_info_bars": len(info),
            "limits_finite": int(np.isfinite(limits).sum()),
            "elapsed_s": elapsed,
            "params": {
                "placement_mode": p.placement_mode,
                "info_bar_kind": p.info_bar_kind,
                "tick_n": p.tick_n,
                "volume_v": p.volume_v,
                "profile_lookback_bars": p.profile_lookback_bars,
                "profile_bin_size": p.profile_bin_size,
                "profile_min_depth": p.profile_min_depth,
                "profile_max_depth": p.profile_max_depth,
            },
        }
        rows.append(row)
        print(
            f"  {lab:34s} fills={res.fills:3d} win%={res.win_rate*100:5.1f} "
            f"net_usd={res.net_pnl_usd:9.2f} avg_bps={res.avg_pnl_bps:6.1f} "
            f"sharpe={res.sharpe_like:5.2f} maxDD={res.max_dd_usd:9.2f} "
            f"info={len(info):,} ({elapsed:.1f}s)"
        )
    return rows


def main() -> int:
    from stink_quoter.data import load_trades
    from stink_quoter.strategy import build_dense_bars, tuned_params

    pair, start, end = "XBTUSD", "2026-01-01", "2026-04-01"
    print(f"loading {pair} {start}→{end} …")
    tr = load_trades(pair, start=start, end=end, source="local", limit=None)
    bars = build_dense_bars(tr, interval=1)
    print(f"trades={len(tr):,}  dense_1m={len(bars):,}")
    print(
        "FILL MODEL: bar low ≤ limit → fill at limit (no L2/queue). "
        "Optimistic vs live resting / trade-touch realism."
    )

    base = tuned_params()
    print("\n=== HVN/LVN profile grid vs fixed 2% ===")
    rows = run_grid(tr, bars, base)

    headers = ("label", "fills", "win%", "net_usd", "avg_bps", "sharpe", "maxDD")
    table_rows = [_fmt_row(r["label"], r) for r in rows]
    print("\n" + _table(table_rows, headers))

    # Rank by sharpe-like then net_usd (exclude baseline for "best profile").
    prof = [r for r in rows if r["label"] != "baseline_2pct" and int(r["fills"]) >= 5]
    if prof:
        best = max(prof, key=lambda r: (float(r["sharpe_like"]), float(r["net_pnl_usd"])))
        base_row = rows[0]
        print("\nBEST PROFILE (fills>=5, by sharpe then net_usd):", best["label"])
        print(
            f"  vs baseline: net_usd {best['net_pnl_usd']:.2f} vs {base_row['net_pnl_usd']:.2f}, "
            f"sharpe {best['sharpe_like']:.2f} vs {base_row['sharpe_like']:.2f}, "
            f"fills {best['fills']} vs {base_row['fills']}"
        )
    else:
        best = None
        print("\nNo profile config produced >=5 fills.")

    out_path = _ROOT / "research" / "out" / "profile_experiments_out.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pair": pair,
        "start": start,
        "end": end,
        "baseline_params": base.to_dict(),
        "rows": rows,
        "best_label": None if best is None else best["label"],
        "fill_model": "bar_low_touch_optimistic",
    }
    out_path.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
