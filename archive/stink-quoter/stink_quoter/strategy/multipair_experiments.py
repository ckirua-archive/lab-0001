"""Multipair Q1 2026 stink-quote experiments ($100 risk, global max_pos=1).

Usage:
  /home/dev/.venvs/dev/bin/python -m stink_quoter.strategy.multipair_experiments
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


CORE_PAIRS = ("XBTUSD", "ETHUSD", "SOLUSD", "XRPUSD", "HYPEUSD")
EXTRA_PAIRS = ("ADAUSD", "LINKUSD")


def _fmt_row(label: str, m: dict) -> tuple[str, ...]:
    return (
        label[:22],
        str(int(m.get("fills", 0))),
        f"{float(m.get('win_rate', 0)) * 100:.1f}",
        f"{float(m.get('net_pnl_usd', 0)):.2f}",
        f"{float(m.get('avg_pnl_bps', 0)):.1f}",
        f"{float(m.get('max_dd_usd', 0)):.2f}",
        f"{float(m.get('avg_notional', 0)):.2f}",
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


def _try_load(pair: str, start: str, end: str):
    from stink_quoter.data import load_trades, resolve_pair

    resolved = resolve_pair(pair)
    try:
        tr = load_trades(resolved, start=start, end=end, source="local", limit=None)
    except Exception as e:  # noqa: BLE001 — report skip
        return None, resolved, f"load failed: {type(e).__name__}: {e}"
    if tr is None or len(tr) == 0:
        return None, resolved, "empty / missing local trades"
    return tr, resolved, None


def _profile_params(base, *, mode: str, kind: str, tick_n: int, volume_v: float, bin_size: float):
    return base.with_updates(
        placement_mode=mode,
        info_bar_kind=kind,
        tick_n=tick_n,
        volume_v=volume_v,
        profile_lookback_bars=48,
        profile_bin_mode="fixed",
        profile_bin_size=bin_size,
        profile_min_depth=0.01,
        profile_max_depth=0.03,
    )


def main() -> int:
    from stink_quoter.strategy import build_dense_bars
    from stink_quoter.strategy.bars import build_info_bars
    from stink_quoter.strategy.multipair import (
        combine_equal_risk,
        multipair_paper_params,
        prepare_pair,
        run_independent_pair,
        run_multipair_backtest,
        scaled_profile_bin_size,
        scaled_volume_v,
    )
    from stink_quoter.strategy.profile import compute_profile_limits
    from stink_quoter.strategy.sim import _compute_features

    start, end = "2026-01-01", "2026-04-01"
    candidates = list(CORE_PAIRS) + list(EXTRA_PAIRS)
    print(f"multipair Q1 window {start}→{end}")
    print("FILL MODEL: bar low ≤ limit (optimistic, no L2/queue)")
    print(
        "CAPITAL: preferred = equity=$100 risk sizing + max_positions=1 GLOBAL; "
        "also independent $100/pair and equal-risk ($100/N)."
    )

    loaded: dict[str, object] = {}
    skipped: dict[str, str] = {}
    for pair in candidates:
        t0 = time.perf_counter()
        tr, resolved, err = _try_load(pair, start, end)
        if err:
            skipped[pair] = err
            print(f"  SKIP {pair} ({resolved}): {err}")
            continue
        bars = build_dense_bars(tr, interval=1)
        first = datetime.fromtimestamp(float(tr.ts[0]), tz=timezone.utc)
        last = datetime.fromtimestamp(float(tr.ts[-1]), tz=timezone.utc)
        mid = float(bars.close[len(bars) // 2])
        print(
            f"  OK   {resolved}: trades={len(tr):,} bars={len(bars):,} "
            f"{first.date()}→{last.date()} mid≈{mid:.4g} ({time.perf_counter()-t0:.1f}s)"
        )
        loaded[resolved] = {"trades": tr, "bars": bars, "mid": mid}
        if resolved == "HYPEUSD" and first.date().isoformat() > "2026-01-01":
            print(
                f"       note: HYPEUSD local history starts {first.isoformat()} "
                "(not full Q1 from Jan 1)"
            )

    if "XBTUSD" not in loaded:
        print("XBTUSD required as BTC-only baseline; aborting")
        return 1

    pairs = [p for p in candidates if p in loaded]
    # Prefer core order; extras only if loaded
    pairs = [p for p in CORE_PAIRS if p in loaded] + [p for p in EXTRA_PAIRS if p in loaded]

    params = multipair_paper_params(equity_usd=100.0)
    btc_mid = float(loaded["XBTUSD"]["mid"])

    # --- BTC-only baseline (same multipair params) ---
    print("\n=== BTC-only baseline (risk $100, max_base_qty=None) ===")
    btc_res = run_independent_pair(loaded["XBTUSD"]["bars"], params)
    btc_row = {
        "fills": btc_res.fills,
        "win_rate": btc_res.win_rate,
        "net_pnl_usd": btc_res.net_pnl_usd,
        "avg_pnl_bps": btc_res.avg_pnl_bps,
        "max_dd_usd": btc_res.max_dd_usd,
        "avg_notional": btc_res.avg_notional,
        "sharpe_like": btc_res.sharpe_like,
        "avg_risk_usd": btc_res.avg_risk_usd,
        "avg_size": btc_res.avg_size,
    }
    print(
        f"  XBTUSD fills={btc_res.fills} win%={btc_res.win_rate*100:.1f} "
        f"net_usd={btc_res.net_pnl_usd:.2f} avg_bps={btc_res.avg_pnl_bps:.1f} "
        f"maxDD={btc_res.max_dd_usd:.2f}"
    )

    # --- Independent per-pair (equity=$100 each) ---
    print("\n=== Independent per-pair (equity=$100 each, concurrent OK) ===")
    indep: dict[str, object] = {}
    indep_rows: list[dict] = []
    for pair in pairs:
        res = run_independent_pair(loaded[pair]["bars"], params)
        indep[pair] = res
        row = {
            "label": pair,
            "fills": res.fills,
            "win_rate": res.win_rate,
            "net_pnl_usd": res.net_pnl_usd,
            "avg_pnl_bps": res.avg_pnl_bps,
            "max_dd_usd": res.max_dd_usd,
            "avg_notional": res.avg_notional,
            "sharpe_like": res.sharpe_like,
            "avg_risk_usd": res.avg_risk_usd,
            "avg_size": res.avg_size,
        }
        indep_rows.append(row)
        print(
            f"  {pair:8s} fills={res.fills:3d} win%={res.win_rate*100:5.1f} "
            f"net_usd={res.net_pnl_usd:7.2f} avg_bps={res.avg_pnl_bps:6.1f} "
            f"maxDD={res.max_dd_usd:7.2f} avg_not={res.avg_notional:6.2f}"
        )

    headers = ("label", "fills", "win%", "net_usd", "avg_bps", "maxDD", "avg_not")
    print("\n" + _table([_fmt_row(r["label"], r) for r in indep_rows], headers))

    # --- Global max_positions=1 ---
    print("\n=== Combined GLOBAL max_positions=1 (equity=$100 shared) ===")
    states = [prepare_pair(p, loaded[p]["bars"], params) for p in pairs]
    t0 = time.perf_counter()
    global_res = run_multipair_backtest(states, params, max_positions_global=1)
    print(f"  elapsed {time.perf_counter()-t0:.1f}s")
    print(f"  note: {global_res.notes}")
    g_row = {
        "label": "COMBINED_global1",
        "fills": global_res.fills,
        "win_rate": global_res.win_rate,
        "net_pnl_usd": global_res.net_pnl_usd,
        "avg_pnl_bps": global_res.avg_pnl_bps,
        "max_dd_usd": global_res.max_dd_usd,
        "avg_notional": global_res.avg_notional,
        "sharpe_like": global_res.sharpe_like,
        "avg_risk_usd": global_res.avg_risk_usd,
        "avg_size": global_res.avg_size,
    }
    print(
        f"  COMBINED fills={global_res.fills} win%={global_res.win_rate*100:.1f} "
        f"net_usd={global_res.net_pnl_usd:.2f} avg_bps={global_res.avg_pnl_bps:.1f} "
        f"maxDD={global_res.max_dd_usd:.2f}"
    )
    print("  per-pair attribution (under global inventory):")
    g_per_rows = []
    for pair in pairs:
        m = global_res.per_pair.get(pair, {})
        g_per_rows.append({"label": pair, **m})
        print(
            f"    {pair:8s} fills={int(m.get('fills', 0)):3d} "
            f"win%={float(m.get('win_rate', 0))*100:5.1f} "
            f"net_usd={float(m.get('net_pnl_usd', 0)):7.2f} "
            f"avg_bps={float(m.get('avg_pnl_bps', 0)):6.1f}"
        )

    # --- Equal-risk ($100 / N) ---
    print("\n=== Equal-risk combine (equity=$100/N each, concurrent OK) ===")
    n_p = len(pairs)
    eq_params = multipair_paper_params(equity_usd=100.0 / n_p)
    # Also scale max_notional / max_loss proportionally for fairness
    eq_params = eq_params.with_updates(
        max_notional=(40.0 / n_p) if params.max_notional else None,
        max_loss_usd=(2.0 / n_p) if params.max_loss_usd else None,
        max_open_risk=(50.0 / n_p) if params.max_open_risk else None,
    )
    eq_indep = {}
    for pair in pairs:
        eq_indep[pair] = run_independent_pair(loaded[pair]["bars"], eq_params)
    eq_comb = combine_equal_risk(eq_indep, equity_total=100.0)
    print(f"  note: {eq_comb.notes}")
    e_row = {
        "label": "COMBINED_eqrisk",
        "fills": eq_comb.fills,
        "win_rate": eq_comb.win_rate,
        "net_pnl_usd": eq_comb.net_pnl_usd,
        "avg_pnl_bps": eq_comb.avg_pnl_bps,
        "max_dd_usd": eq_comb.max_dd_usd,
        "avg_notional": eq_comb.avg_notional,
        "sharpe_like": eq_comb.sharpe_like,
        "avg_risk_usd": eq_comb.avg_risk_usd,
        "avg_size": eq_comb.avg_size,
    }
    print(
        f"  COMBINED fills={eq_comb.fills} win%={eq_comb.win_rate*100:.1f} "
        f"net_usd={eq_comb.net_pnl_usd:.2f} avg_bps={eq_comb.avg_pnl_bps:.1f} "
        f"maxDD={eq_comb.max_dd_usd:.2f}"
    )

    print("\n=== Summary vs BTC-only ===")
    summary_rows = [
        {"label": "BTC_only", **btc_row},
        g_row,
        e_row,
        {
            "label": "indep_sum",
            "fills": sum(r["fills"] for r in indep_rows),
            "win_rate": (
                sum(int(indep[p].wins) for p in pairs)
                / max(1, sum(int(indep[p].fills) for p in pairs))
            ),
            "net_pnl_usd": sum(r["net_pnl_usd"] for r in indep_rows),
            "avg_pnl_bps": float(
                np.mean([x for p in pairs for x in indep[p].trade_pnl_bps.tolist()] or [0.0])
            ),
            "max_dd_usd": float("nan"),  # not meaningful when capital is N×$100
            "avg_notional": float(np.mean([r["avg_notional"] for r in indep_rows] or [0.0])),
        },
    ]
    print(_table([_fmt_row(r["label"], r) for r in summary_rows], headers))
    print(
        f"\n  vs BTC-only ${btc_res.net_pnl_usd:.2f}: "
        f"global1 ${global_res.net_pnl_usd:.2f} "
        f"({global_res.net_pnl_usd - btc_res.net_pnl_usd:+.2f}), "
        f"fills {global_res.fills} vs {btc_res.fills}"
    )

    # --- Profile configs (tick200 below_hvn + vol5-scaled lvn) ---
    print("\n=== Profile placement (per-pair + global1) ===")
    profile_tables: dict[str, list[dict]] = {}
    for cfg_name, mode, kind in (
        ("tick200_lb48_below_hvn", "below_hvn", "tick"),
        ("vol5_lb48_lvn", "lvn", "volume"),
    ):
        print(f"\n-- {cfg_name} --")
        rows_p: list[dict] = []
        states_p = []
        indep_p = {}
        for pair in pairs:
            bars = loaded[pair]["bars"]
            tr = loaded[pair]["trades"]
            mid = loaded[pair]["mid"]
            bin_sz = scaled_profile_bin_size(pair_mid=mid, btc_mid=btc_mid)
            vol_v = scaled_volume_v(pair_mid=mid, btc_mid=btc_mid, base_v=5.0)
            pp = _profile_params(
                params,
                mode=mode,
                kind=kind,
                tick_n=200,
                volume_v=vol_v,
                bin_size=bin_sz,
            )
            info = build_info_bars(tr, kind=kind, tick_n=200, volume_v=vol_v)
            feat = _compute_features(bars, pp)
            limits = compute_profile_limits(
                info,
                bars.ts,
                bars.close,
                feat.ref_high,
                mode=mode,
                lookback_bars=48,
                bin_size=bin_sz,
                bin_mode="fixed",
                atr_mult=0.25,
                top_hvn=3,
                min_depth=0.01,
                max_depth=0.03,
                below_hvn_offset_bps=5.0,
                ref_lookback_bars=pp.lookback_w,
            )
            res = run_independent_pair(bars, pp, profile_limits=limits)
            indep_p[pair] = res
            rows_p.append(
                {
                    "label": pair,
                    "fills": res.fills,
                    "win_rate": res.win_rate,
                    "net_pnl_usd": res.net_pnl_usd,
                    "avg_pnl_bps": res.avg_pnl_bps,
                    "max_dd_usd": res.max_dd_usd,
                    "avg_notional": res.avg_notional,
                    "bin_size": bin_sz,
                    "volume_v": vol_v,
                    "n_info_bars": len(info),
                }
            )
            states_p.append(prepare_pair(pair, bars, pp, profile_limits=limits))
            print(
                f"  {pair:8s} fills={res.fills:3d} net_usd={res.net_pnl_usd:7.2f} "
                f"avg_bps={res.avg_pnl_bps:6.1f} bin={bin_sz:.4g} "
                f"info={len(info):,}"
            )

        g = run_multipair_backtest(states_p, _profile_params(
            params, mode=mode, kind=kind, tick_n=200, volume_v=5.0, bin_size=50.0
        ), max_positions_global=1)
        # Note: params on multipair walk only need placement_mode/gates; limits already baked in PairState
        rows_p.append(
            {
                "label": "COMBINED_global1",
                "fills": g.fills,
                "win_rate": g.win_rate,
                "net_pnl_usd": g.net_pnl_usd,
                "avg_pnl_bps": g.avg_pnl_bps,
                "max_dd_usd": g.max_dd_usd,
                "avg_notional": g.avg_notional,
            }
        )
        print(
            f"  COMBINED fills={g.fills} net_usd={g.net_pnl_usd:.2f} "
            f"avg_bps={g.avg_pnl_bps:.1f} maxDD={g.max_dd_usd:.2f}"
        )
        profile_tables[cfg_name] = {
            "independent": rows_p,
            "global": g.summary(),
            "per_pair_global": g.per_pair,
        }

    out = {
        "start": start,
        "end": end,
        "pairs": pairs,
        "skipped": skipped,
        "capital_assumption": {
            "preferred": "equity=$100 risk sizing, max_positions=1 global across pairs",
            "also": "independent $100/pair; equal-risk $100/N with concurrent fills",
            "max_base_qty": None,
            "note": "max_base_qty cleared (BTC-unit cap); max_notional/risk caps kept",
        },
        "params": params.to_dict(),
        "btc_only": btc_row,
        "independent": indep_rows,
        "global_max1": g_row,
        "global_max1_per_pair": {r["label"]: r for r in g_per_rows},
        "equal_risk": e_row,
        "summary": summary_rows,
        "profile": profile_tables,
        "fill_model": "bar_low_touch_optimistic",
        "hype_note": (
            "HYPEUSD present in 2026Q1 zip as HYPEUSD.csv; "
            "local history starts 2026-01-28 (not full Jan 1)."
            if "HYPEUSD" in loaded
            else "HYPEUSD missing from local zips"
        ),
    }
    path = _ROOT / "research" / "out" / "multipair_experiments_out.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
