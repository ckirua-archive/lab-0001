"""Profile multipair deep dive: attribution, ablations, WF, sensitivity, stress.

Usage:
  /home/dev/.venvs/dev/bin/python -m stink_quoter.strategy.profile_multipair_deep
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


ALL_PAIRS = ("XBTUSD", "ETHUSD", "SOLUSD", "XRPUSD", "HYPEUSD", "ADAUSD", "LINKUSD")
WINNERS = (
    ("tick200_lb48_below_hvn", "below_hvn", "tick", 200, 5.0, 48, 1.0),
    ("vol5_lb48_lvn", "lvn", "volume", 200, 5.0, 48, 1.0),
)


def _fmt_row(label: str, m: dict) -> tuple[str, ...]:
    return (
        label[:28],
        str(int(m.get("fills", 0))),
        f"{float(m.get('win_rate', 0)) * 100:.1f}",
        f"{float(m.get('net_pnl_usd', 0)):.2f}",
        f"{float(m.get('avg_pnl_bps', 0)):.1f}",
        f"{float(m.get('sharpe_like', 0)):.2f}",
        f"{float(m.get('max_dd_usd', 0)):.2f}",
    )


def _table(rows: list[tuple[str, ...]], headers: tuple[str, ...]) -> str:
    all_rows = [headers, *rows]
    widths = [max(len(str(all_rows[i][j])) for i in range(len(all_rows))) for j in range(len(headers))]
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
    except Exception as e:  # noqa: BLE001
        return None, resolved, f"load failed: {type(e).__name__}: {e}"
    if tr is None or len(tr) == 0:
        return None, resolved, "empty / missing local trades"
    return tr, resolved, None


def _metrics(res) -> dict[str, float | int]:
    return {
        "fills": int(res.fills),
        "win_rate": float(res.win_rate),
        "net_pnl_usd": float(res.net_pnl_usd),
        "avg_pnl_bps": float(res.avg_pnl_bps),
        "sharpe_like": float(res.sharpe_like),
        "max_dd_usd": float(res.max_dd_usd),
        "avg_notional": float(res.avg_notional),
    }


def _ts_cut(iso_date: str) -> int:
    return int(datetime.fromisoformat(iso_date).replace(tzinfo=timezone.utc).timestamp())


def _slice_metrics_from_positions(res, *, start_ts: int | None = None, end_ts: int | None = None) -> dict:
    """Aggregate closed multipair positions in [start_ts, end_ts)."""
    pos = list(res.positions)
    if start_ts is not None:
        pos = [c for c in pos if int(c.fill_ts) >= start_ts]
    if end_ts is not None:
        pos = [c for c in pos if int(c.fill_ts) < end_ts]
    if not pos:
        return {
            "fills": 0,
            "win_rate": 0.0,
            "net_pnl_usd": 0.0,
            "avg_pnl_bps": 0.0,
            "sharpe_like": 0.0,
            "max_dd_usd": 0.0,
            "per_pair": {},
        }
    pnl_usd = np.asarray([c.pnl_usd for c in pos], dtype=np.float64)
    pnl_bps = np.asarray([c.pnl_bps for c in pos], dtype=np.float64)
    fills = len(pos)
    wins = int(np.sum(pnl_usd > 0))
    avg_bps = float(np.mean(pnl_bps))
    std_bps = float(np.std(pnl_bps, ddof=1)) if fills > 1 else 0.0
    sharpe = (avg_bps / std_bps * np.sqrt(fills)) if std_bps > 1e-12 else 0.0
    # Trade-path DD (cumsum of closed PnL in fill order).
    eq = np.cumsum(pnl_usd)
    peak = np.maximum.accumulate(eq)
    max_dd = float((eq - peak).min()) if fills else 0.0
    per_pair: dict[str, dict[str, float | int]] = {}
    for pair in sorted({c.pair for c in pos}):
        m = [c for c in pos if c.pair == pair]
        pu = np.asarray([c.pnl_usd for c in m], dtype=np.float64)
        pb = np.asarray([c.pnl_bps for c in m], dtype=np.float64)
        f = len(m)
        w = int(np.sum(pu > 0))
        ab = float(np.mean(pb)) if f else 0.0
        sb = float(np.std(pb, ddof=1)) if f > 1 else 0.0
        sh = (ab / sb * np.sqrt(f)) if sb > 1e-12 else 0.0
        per_pair[pair] = {
            "fills": f,
            "win_rate": w / f if f else 0.0,
            "net_pnl_usd": float(pu.sum()),
            "avg_pnl_bps": ab,
            "sharpe_like": sh,
        }
    return {
        "fills": fills,
        "win_rate": wins / fills,
        "net_pnl_usd": float(pnl_usd.sum()),
        "avg_pnl_bps": avg_bps,
        "sharpe_like": float(sharpe),
        "max_dd_usd": max_dd,
        "per_pair": per_pair,
    }


def _profile_params(
    base,
    *,
    mode: str,
    kind: str,
    tick_n: int,
    volume_v: float,
    lookback: int,
    bin_size: float,
    fee_bps: float = 0.0,
):
    return base.with_updates(
        placement_mode=mode,
        info_bar_kind=kind,
        tick_n=tick_n,
        volume_v=volume_v,
        profile_lookback_bars=lookback,
        profile_bin_mode="fixed",
        profile_bin_size=bin_size,
        profile_min_depth=0.01,
        profile_max_depth=0.03,
        fee_bps=fee_bps,
    )


def _build_pair_bundle(
    pair: str,
    loaded: dict,
    params,
    *,
    mode: str,
    kind: str,
    tick_n: int,
    base_volume_v: float,
    lookback: int,
    bin_scale: float,
    btc_mid: float,
    fee_bps: float = 0.0,
):
    from stink_quoter.strategy.bars import build_info_bars
    from stink_quoter.strategy.multipair import (
        prepare_pair,
        scaled_profile_bin_size,
        scaled_volume_v,
    )
    from stink_quoter.strategy.profile import compute_profile_limits
    from stink_quoter.strategy.sim import _compute_features

    bars = loaded[pair]["bars"]
    tr = loaded[pair]["trades"]
    mid = loaded[pair]["mid"]
    bin_sz = scaled_profile_bin_size(pair_mid=mid, btc_mid=btc_mid) * bin_scale
    vol_v = scaled_volume_v(pair_mid=mid, btc_mid=btc_mid, base_v=base_volume_v)
    pp = _profile_params(
        params,
        mode=mode,
        kind=kind,
        tick_n=tick_n,
        volume_v=vol_v,
        lookback=lookback,
        bin_size=bin_sz,
        fee_bps=fee_bps,
    )
    info = build_info_bars(tr, kind=kind, tick_n=tick_n, volume_v=vol_v)
    feat = _compute_features(bars, pp)
    limits = compute_profile_limits(
        info,
        bars.ts,
        bars.close,
        feat.ref_high,
        mode=mode,
        lookback_bars=lookback,
        bin_size=bin_sz,
        bin_mode="fixed",
        atr_mult=0.25,
        top_hvn=3,
        min_depth=0.01,
        max_depth=0.03,
        below_hvn_offset_bps=5.0,
        ref_lookback_bars=pp.lookback_w,
    )
    state = prepare_pair(pair, bars, pp, profile_limits=limits)
    return {
        "params": pp,
        "state": state,
        "limits": limits,
        "bin_size": bin_sz,
        "volume_v": vol_v,
        "n_info_bars": len(info),
    }


def _run_global(
    pairs: list[str],
    loaded: dict,
    params,
    *,
    mode: str,
    kind: str,
    tick_n: int,
    base_volume_v: float,
    lookback: int,
    bin_scale: float,
    btc_mid: float,
    fee_bps: float = 0.0,
    fill_mode: str = "bar_low",
):
    from stink_quoter.strategy.multipair import run_multipair_backtest

    bundles = []
    for pair in pairs:
        bundles.append(
            _build_pair_bundle(
                pair,
                loaded,
                params,
                mode=mode,
                kind=kind,
                tick_n=tick_n,
                base_volume_v=base_volume_v,
                lookback=lookback,
                bin_scale=bin_scale,
                btc_mid=btc_mid,
                fee_bps=fee_bps,
            )
        )
    # Params on walk only need gates/fees/placement flag; limits are in PairState.
    walk_p = bundles[0]["params"] if bundles else params
    res = run_multipair_backtest(
        [b["state"] for b in bundles],
        walk_p,
        max_positions_global=1,
        fill_mode=fill_mode,
    )
    return res, bundles


def main() -> int:
    from stink_quoter.strategy import build_dense_bars
    from stink_quoter.strategy.multipair import multipair_paper_params, run_independent_pair

    start, end = "2026-01-01", "2026-04-01"
    print(f"profile multipair deep dive {start}→{end}")
    print("FILL MODEL default: bar_low (optimistic); stress includes close_le_limit / sell_aggression")
    print("CAPITAL: equity=$100 risk + max_positions=1 global")

    loaded: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    for pair in ALL_PAIRS:
        t0 = time.perf_counter()
        tr, resolved, err = _try_load(pair, start, end)
        if err:
            skipped[pair] = err
            print(f"  SKIP {pair}: {err}")
            continue
        bars = build_dense_bars(tr, interval=1)
        mid = float(bars.close[len(bars) // 2])
        print(
            f"  OK {resolved}: trades={len(tr):,} bars={len(bars):,} "
            f"mid≈{mid:.4g} ({time.perf_counter()-t0:.1f}s)"
        )
        loaded[resolved] = {"trades": tr, "bars": bars, "mid": mid}

    if "XBTUSD" not in loaded:
        print("XBTUSD required; aborting")
        return 1

    pairs = [p for p in ALL_PAIRS if p in loaded]
    params = multipair_paper_params(equity_usd=100.0)
    btc_mid = float(loaded["XBTUSD"]["mid"])
    headers = ("label", "fills", "win%", "net_usd", "avg_bps", "sharpe", "maxDD")

    out: dict[str, Any] = {
        "start": start,
        "end": end,
        "pairs": pairs,
        "skipped": skipped,
        "capital": "equity=$100 risk, max_positions=1 global",
        "fill_model_default": "bar_low_touch_optimistic",
    }

    # --- 1) Decomposition for winners ---
    print("\n=== 1) PnL decomposition (global max1) ===")
    decomp: dict[str, Any] = {}
    winner_results: dict[str, Any] = {}
    for name, mode, kind, tick_n, vol_v, lb, bin_scale in WINNERS:
        t0 = time.perf_counter()
        res, _ = _run_global(
            pairs,
            loaded,
            params,
            mode=mode,
            kind=kind,
            tick_n=tick_n,
            base_volume_v=vol_v,
            lookback=lb,
            bin_scale=bin_scale,
            btc_mid=btc_mid,
        )
        winner_results[name] = res
        row = _metrics(res)
        per = {p: res.per_pair.get(p, {}) for p in pairs}
        # Rank pairs by net under shared inventory
        ranked = sorted(
            ((p, float(per[p].get("net_pnl_usd", 0)), int(per[p].get("fills", 0))) for p in pairs),
            key=lambda x: x[1],
            reverse=True,
        )
        decomp[name] = {"global": row, "per_pair": per, "ranked": ranked}
        print(f"\n-- {name} COMBINED fills={res.fills} net=${res.net_pnl_usd:.2f} "
              f"({time.perf_counter()-t0:.1f}s) --")
        print(_table(
            [
                _fmt_row(
                    p,
                    {
                        "fills": per[p].get("fills", 0),
                        "win_rate": per[p].get("win_rate", 0),
                        "net_pnl_usd": per[p].get("net_pnl_usd", 0),
                        "avg_pnl_bps": per[p].get("avg_pnl_bps", 0),
                        "sharpe_like": per[p].get("sharpe_like", 0),
                        "max_dd_usd": 0.0,
                    },
                )
                for p in pairs
            ]
            + [_fmt_row("COMBINED", row)],
            headers,
        ))
        edge = [r for r in ranked if r[1] > 0]
        drag = [r for r in ranked if r[1] <= 0]
        print(
            f"  edge: {', '.join(f'{p} ${n:+.2f} ({f}f)' for p,n,f in edge) or 'none'}; "
            f"drag: {', '.join(f'{p} ${n:+.2f} ({f}f)' for p,n,f in drag) or 'none'}"
        )
    out["decomposition"] = decomp

    # --- 2) Ablations ---
    print("\n=== 2) Ablations (pair sets) ===")
    ablations_spec = {
        "all7": pairs,
        "btc_only_profile": ["XBTUSD"],
        "no_hype": [p for p in pairs if p != "HYPEUSD"],
        "no_ada_link": [p for p in pairs if p not in ("ADAUSD", "LINKUSD")],
        "core5_no_extras": [p for p in pairs if p in ("XBTUSD", "ETHUSD", "SOLUSD", "XRPUSD", "HYPEUSD")],
        "majors4": [p for p in pairs if p in ("XBTUSD", "ETHUSD", "SOLUSD", "XRPUSD")],
    }
    ablation_out: dict[str, Any] = {}
    for name, mode, kind, tick_n, vol_v, lb, bin_scale in WINNERS:
        ablation_out[name] = {}
        print(f"\n-- {name} --")
        rows_print = []
        for abl_name, abl_pairs in ablations_spec.items():
            if not abl_pairs:
                continue
            res, _ = _run_global(
                abl_pairs,
                loaded,
                params,
                mode=mode,
                kind=kind,
                tick_n=tick_n,
                base_volume_v=vol_v,
                lookback=lb,
                bin_scale=bin_scale,
                btc_mid=btc_mid,
            )
            m = _metrics(res)
            m["pairs"] = list(abl_pairs)
            m["per_pair"] = {p: res.per_pair.get(p, {}) for p in abl_pairs}
            ablation_out[name][abl_name] = m
            rows_print.append(_fmt_row(abl_name, m))
            print(
                f"  {abl_name:22s} n={len(abl_pairs)} fills={res.fills:3d} "
                f"net=${res.net_pnl_usd:7.2f} avg_bps={res.avg_pnl_bps:6.1f}"
            )
        print(_table(rows_print, headers))
        # HYPE help/hurt
        all_m = ablation_out[name]["all7"]
        no_h = ablation_out[name].get("no_hype")
        if no_h:
            delta = float(all_m["net_pnl_usd"]) - float(no_h["net_pnl_usd"])
            print(
                f"  HYPE effect on net: all7 − no_hype = ${delta:+.2f} "
                f"(positive ⇒ HYPE helps under global1)"
            )
    out["ablations"] = ablation_out

    # --- 3) Walk-forward ---
    print("\n=== 3) Walk-forward (Jan warm / Feb–Mar OOS + months) ===")
    feb1 = _ts_cut("2026-02-01")
    mar1 = _ts_cut("2026-03-01")
    apr1 = _ts_cut("2026-04-01")
    wf_out: dict[str, Any] = {}
    for name, mode, kind, tick_n, vol_v, lb, bin_scale in WINNERS:
        res = winner_results[name]
        full = _metrics(res)
        oos = _slice_metrics_from_positions(res, start_ts=feb1, end_ts=apr1)
        jan = _slice_metrics_from_positions(res, start_ts=_ts_cut("2026-01-01"), end_ts=feb1)
        feb = _slice_metrics_from_positions(res, start_ts=feb1, end_ts=mar1)
        mar = _slice_metrics_from_positions(res, start_ts=mar1, end_ts=apr1)
        wf_out[name] = {
            "full_q1": full,
            "jan_is": jan,
            "feb_mar_oos": oos,
            "months": {"2026-01": jan, "2026-02": feb, "2026-03": mar},
        }
        print(f"\n-- {name} --")
        print(_table(
            [
                _fmt_row("full_q1", full),
                _fmt_row("jan_is", jan),
                _fmt_row("feb_mar_oos", oos),
                _fmt_row("feb", feb),
                _fmt_row("mar", mar),
            ],
            headers,
        ))
        print(
            f"  OOS vs full: net ${oos['net_pnl_usd']:.2f} / ${full['net_pnl_usd']:.2f}; "
            f"fills {oos['fills']} / {full['fills']}; "
            f"avg_bps OOS {oos['avg_pnl_bps']:.1f}"
        )
    out["walk_forward"] = wf_out

    # --- 4) Sensitivity ---
    print("\n=== 4) Param sensitivity (small grid, global1 all pairs) ===")
    sens_cfgs: list[tuple[str, str, str, int, float, int, float]] = []
    # Around tick200 below_hvn
    for tn in (100, 200, 400):
        sens_cfgs.append((f"tick{tn}_lb48_below_hvn", "below_hvn", "tick", tn, 5.0, 48, 1.0))
    for lb in (24, 48, 96):
        if lb == 48:
            continue
        sens_cfgs.append((f"tick200_lb{lb}_below_hvn", "below_hvn", "tick", 200, 5.0, lb, 1.0))
    sens_cfgs.append(("tick200_lb48_lvn", "lvn", "tick", 200, 5.0, 48, 1.0))
    for bs, tag in ((0.5, "bin0.5x"), (2.0, "bin2x")):
        sens_cfgs.append((f"tick200_lb48_below_hvn_{tag}", "below_hvn", "tick", 200, 5.0, 48, bs))
    # Around vol5 lvn
    for vv in (2.5, 5.0, 10.0):
        tag = f"vol{vv:g}"
        sens_cfgs.append((f"{tag}_lb48_lvn", "lvn", "volume", 200, vv, 48, 1.0))
    for lb in (24, 96):
        sens_cfgs.append((f"vol5_lb{lb}_lvn", "lvn", "volume", 200, 5.0, lb, 1.0))
    sens_cfgs.append(("vol5_lb48_below_hvn", "below_hvn", "volume", 200, 5.0, 48, 1.0))
    for bs, tag in ((0.5, "bin0.5x"), (2.0, "bin2x")):
        sens_cfgs.append((f"vol5_lb48_lvn_{tag}", "lvn", "volume", 200, 5.0, 48, bs))

    # Deduplicate by label
    seen: set[str] = set()
    uniq_cfgs = []
    for c in sens_cfgs:
        if c[0] in seen:
            continue
        seen.add(c[0])
        uniq_cfgs.append(c)

    sens_rows: list[dict] = []
    for label, mode, kind, tick_n, vol_v, lb, bin_scale in uniq_cfgs:
        t0 = time.perf_counter()
        res, _ = _run_global(
            pairs,
            loaded,
            params,
            mode=mode,
            kind=kind,
            tick_n=tick_n,
            base_volume_v=vol_v,
            lookback=lb,
            bin_scale=bin_scale,
            btc_mid=btc_mid,
        )
        m = _metrics(res)
        m["label"] = label
        m["mode"] = mode
        m["kind"] = kind
        m["tick_n"] = tick_n
        m["base_volume_v"] = vol_v
        m["lookback"] = lb
        m["bin_scale"] = bin_scale
        sens_rows.append(m)
        print(
            f"  {label:34s} fills={res.fills:3d} net=${res.net_pnl_usd:7.2f} "
            f"bps={res.avg_pnl_bps:6.1f} sh={res.sharpe_like:5.2f} ({time.perf_counter()-t0:.1f}s)"
        )
    sens_rows_sorted = sorted(sens_rows, key=lambda r: (r["sharpe_like"], r["net_pnl_usd"]), reverse=True)
    print("\nSensitivity ranked by sharpe then net:")
    print(_table([_fmt_row(r["label"], r) for r in sens_rows_sorted], headers))
    # Stability: fraction of configs with net>0 and sharpe>0.5
    n_ok = sum(1 for r in sens_rows if r["net_pnl_usd"] > 0 and r["sharpe_like"] > 0.5)
    out["sensitivity"] = {
        "rows": sens_rows,
        "ranked": sens_rows_sorted,
        "n_positive_stable": n_ok,
        "n_total": len(sens_rows),
        "stability_frac": n_ok / max(1, len(sens_rows)),
    }
    print(f"  stability: {n_ok}/{len(sens_rows)} configs with net>0 and sharpe>0.5 "
          f"({100*n_ok/max(1,len(sens_rows)):.0f}%)")

    # --- 5) Stress ---
    print("\n=== 5) Stress (fee 2bps + stricter fills) ===")
    stress_out: dict[str, Any] = {}
    stress_specs = [
        ("bar_low_fee0", "bar_low", 0.0),
        ("bar_low_fee2", "bar_low", 2.0),
        ("close_le_limit_fee0", "close_le_limit", 0.0),
        ("close_le_limit_fee2", "close_le_limit", 2.0),
        ("sell_aggression_fee0", "sell_aggression", 0.0),
        ("sell_aggression_fee2", "sell_aggression", 2.0),
    ]
    for name, mode, kind, tick_n, vol_v, lb, bin_scale in WINNERS:
        stress_out[name] = {}
        print(f"\n-- {name} --")
        rows_print = []
        for sname, fmode, fee in stress_specs:
            res, _ = _run_global(
                pairs,
                loaded,
                params,
                mode=mode,
                kind=kind,
                tick_n=tick_n,
                base_volume_v=vol_v,
                lookback=lb,
                bin_scale=bin_scale,
                btc_mid=btc_mid,
                fee_bps=fee,
                fill_mode=fmode,
            )
            m = _metrics(res)
            m["fill_mode"] = fmode
            m["fee_bps"] = fee
            m["oos_feb_mar"] = _slice_metrics_from_positions(res, start_ts=feb1, end_ts=apr1)
            stress_out[name][sname] = m
            rows_print.append(_fmt_row(sname, m))
            print(
                f"  {sname:24s} fills={res.fills:3d} net=${res.net_pnl_usd:7.2f} "
                f"bps={res.avg_pnl_bps:6.1f} OOS_net=${m['oos_feb_mar']['net_pnl_usd']:.2f}"
            )
        print(_table(rows_print, headers))
    out["stress"] = stress_out

    # BTC-only profile baselines for recommendation context
    print("\n=== BTC-only profile baselines ===")
    btc_prof: dict[str, Any] = {}
    for name, mode, kind, tick_n, vol_v, lb, bin_scale in WINNERS:
        bundle = _build_pair_bundle(
            "XBTUSD",
            loaded,
            params,
            mode=mode,
            kind=kind,
            tick_n=tick_n,
            base_volume_v=vol_v,
            lookback=lb,
            bin_scale=bin_scale,
            btc_mid=btc_mid,
        )
        res = run_independent_pair(
            loaded["XBTUSD"]["bars"], bundle["params"], profile_limits=bundle["limits"]
        )
        btc_prof[name] = _metrics(res)
        print(
            f"  {name}: fills={res.fills} net=${res.net_pnl_usd:.2f} "
            f"bps={res.avg_pnl_bps:.1f} sharpe={res.sharpe_like:.2f}"
        )
    out["btc_only_profile"] = btc_prof

    # --- 6) Recommendation ---
    # Prefer configs that survive fee2 + remain OOS positive; else note caveats.
    rec_candidates = []
    for name in [w[0] for w in WINNERS]:
        base = decomp[name]["global"]
        fee2 = stress_out[name]["bar_low_fee2"]
        oos = wf_out[name]["feb_mar_oos"]
        no_h = ablation_out[name]["no_hype"]
        strict = stress_out[name]["sell_aggression_fee2"]
        score = (
            float(fee2["net_pnl_usd"])
            + 0.5 * float(oos["net_pnl_usd"])
            + 0.25 * float(base["sharpe_like"])
        )
        rec_candidates.append(
            {
                "config": name,
                "score": score,
                "full_net": base["net_pnl_usd"],
                "full_fills": base["fills"],
                "fee2_net": fee2["net_pnl_usd"],
                "fee2_fills": fee2["fills"],
                "oos_net": oos["net_pnl_usd"],
                "oos_fills": oos["fills"],
                "no_hype_net": no_h["net_pnl_usd"],
                "strict_fee2_net": strict["net_pnl_usd"],
                "strict_fee2_fills": strict["fills"],
            }
        )
    rec_candidates.sort(key=lambda x: x["score"], reverse=True)
    best = rec_candidates[0]
    # Prefer pair set from ablations: pick best net among all7 / no_hype / majors4 / no_ada_link
    best_name = best["config"]
    abl = ablation_out[best_name]
    pair_choice = max(
        (
            ("all7", abl["all7"]),
            ("no_hype", abl["no_hype"]),
            ("no_ada_link", abl["no_ada_link"]),
            ("majors4", abl["majors4"]),
        ),
        key=lambda kv: (float(kv[1]["net_pnl_usd"]), float(kv[1]["sharpe_like"])),
    )
    # Meta for winner config
    meta = next(w for w in WINNERS if w[0] == best_name)
    recommendation = {
        "config_label": best_name,
        "placement_mode": meta[1],
        "info_bar_kind": meta[2],
        "tick_n": meta[3],
        "base_volume_v": meta[4],
        "profile_lookback_bars": meta[5],
        "bin_scale": meta[6],
        "pair_set_label": pair_choice[0],
        "pairs": pair_choice[1]["pairs"],
        "gates": "tuned_params: vol q50, sell-flow, min_dd_to_arm=0.8%, exit 15m",
        "sizing": "multipair_paper_params equity=$100, risk_bps=100, max_notional=$40, max_positions=1 global, max_base_qty=None",
        "expected_full_q1_bar_low_fee0": {
            "fills": pair_choice[1]["fills"],
            "net_usd": pair_choice[1]["net_pnl_usd"],
            "avg_bps": pair_choice[1]["avg_pnl_bps"],
            "sharpe_like": pair_choice[1]["sharpe_like"],
            "max_dd_usd": pair_choice[1]["max_dd_usd"],
        },
        "stress_bar_low_fee2_all7": {
            "fills": stress_out[best_name]["bar_low_fee2"]["fills"],
            "net_usd": stress_out[best_name]["bar_low_fee2"]["net_pnl_usd"],
        },
        "stress_sell_aggression_fee2_all7": {
            "fills": stress_out[best_name]["sell_aggression_fee2"]["fills"],
            "net_usd": stress_out[best_name]["sell_aggression_fee2"]["net_pnl_usd"],
        },
        "oos_feb_mar_all7": {
            "fills": wf_out[best_name]["feb_mar_oos"]["fills"],
            "net_usd": wf_out[best_name]["feb_mar_oos"]["net_pnl_usd"],
            "avg_bps": wf_out[best_name]["feb_mar_oos"]["avg_pnl_bps"],
        },
        "candidates_ranked": rec_candidates,
        "caveats": [
            "Optimistic bar-low fill (no L2/queue) overstates fill rate.",
            "Maker fee ~2bps round-trip haircut (~4bps if charged both sides in model) material vs avg edge.",
            "Stricter fill models cut fills sharply; treat fee0 bar_low as upper bound.",
            "HYPE history starts 2026-01-28 — incomplete Jan.",
            "Single Q1 window; OOS is same season, not a new regime.",
        ],
    }
    # Verdict: ablation btc_only vs all7 under fee0
    btc_p = float(ablation_out[best_name]["btc_only_profile"]["net_pnl_usd"])
    all_p = float(ablation_out[best_name]["all7"]["net_pnl_usd"])
    fee2_net = float(stress_out[best_name]["bar_low_fee2"]["net_pnl_usd"])
    oos_net = float(wf_out[best_name]["feb_mar_oos"]["net_pnl_usd"])
    strict_net = float(stress_out[best_name]["sell_aggression_fee2"]["net_pnl_usd"])
    still_best = (
        all_p > btc_p
        and fee2_net > 0
        and oos_net > 0
    )
    if strict_net <= 0:
        verdict = (
            f"Profile multipair ({best_name}) beats BTC-only profile on optimistic fills "
            f"(${all_p:.2f} vs ${btc_p:.2f}) and stays positive under 2bps fee "
            f"(${fee2_net:.2f}) with OOS ${oos_net:.2f}, but collapses under sell-aggression+fee "
            f"(${strict_net:.2f}). Best research path for fill count, not proven live EV — "
            f"paper with fee haircut; prefer {pair_choice[0]} pair set."
        )
        still_best_label = "conditional"
    elif still_best:
        verdict = (
            f"Profile multipair remains best among checked $100 paths: {best_name} / "
            f"{pair_choice[0]} ≈ ${float(pair_choice[1]['net_pnl_usd']):.2f} Q1 "
            f"({int(pair_choice[1]['fills'])} fills), fee2 ≈ ${fee2_net:.2f}, "
            f"OOS ≈ ${oos_net:.2f}. Survives stricter fill+fee at ${strict_net:.2f}."
        )
        still_best_label = "yes"
    else:
        verdict = (
            f"After deeper checks, profile multipair is NOT a clear promote: "
            f"full ${all_p:.2f} vs BTC-profile ${btc_p:.2f}, fee2 ${fee2_net:.2f}, "
            f"OOS ${oos_net:.2f}, strict+fee ${strict_net:.2f}. Prefer BTC-only or wait for L2."
        )
        still_best_label = "no"

    recommendation["verdict"] = verdict
    recommendation["still_best_after_deep_dive"] = still_best_label
    out["recommendation"] = recommendation

    print("\n=== 6) Recommendation ===")
    print(f"  config: {best_name}")
    print(f"  pairs:  {pair_choice[0]} → {pair_choice[1]['pairs']}")
    print(
        f"  expected (bar_low fee0, chosen set): fills={pair_choice[1]['fills']} "
        f"net=${pair_choice[1]['net_pnl_usd']:.2f} "
        f"bps={pair_choice[1]['avg_pnl_bps']:.1f}"
    )
    print(
        f"  stress all7 bar_low fee2: fills={stress_out[best_name]['bar_low_fee2']['fills']} "
        f"net=${fee2_net:.2f}"
    )
    print(
        f"  stress all7 sell_agg fee2: fills={stress_out[best_name]['sell_aggression_fee2']['fills']} "
        f"net=${strict_net:.2f}"
    )
    print(f"  OOS Feb–Mar all7: fills={wf_out[best_name]['feb_mar_oos']['fills']} net=${oos_net:.2f}")
    print(f"  still_best: {still_best_label}")
    print(f"  VERDICT: {verdict}")

    path = _ROOT / "research" / "out" / "profile_multipair_deep_out.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
