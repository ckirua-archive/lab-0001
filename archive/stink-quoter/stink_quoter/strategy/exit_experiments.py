"""Exit-strategy grid on vol5_lb48_lvn (Q1 2026, $100 risk).

Variants vs baseline timed 15m market:
  timeout       — legacy 15m close
  hvn_tp        — nearest HVN above fill (5–80 bps), else 15m
  reclaim_mid   — mid reclaim vs ref_high at fill, else 15m
  trail         — trail after +12 bps by 6 bps, else 15m
  scale_hvn     — 50% at HVN, rest at 15m timeout
  soft_hvn      — HVN TP with 30m horizon

Usage:
  /home/dev/.venvs/dev/bin/python -m stink_quoter.strategy.exit_experiments
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

ALL_PAIRS = ("XBTUSD", "ETHUSD", "SOLUSD", "XRPUSD", "HYPEUSD", "ADAUSD", "LINKUSD")

EXIT_VARIANTS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("timeout_15m", {"exit_mode": "timeout", "exit_horizon_m": 15}),
    (
        "hvn_tp_15m",
        {
            "exit_mode": "hvn_tp",
            "exit_horizon_m": 15,
            "exit_hvn_min_bps": 5.0,
            "exit_hvn_max_bps": 80.0,
        },
    ),
    (
        "reclaim_mid_15m",
        {
            "exit_mode": "reclaim_mid",
            "exit_horizon_m": 15,
            "exit_reclaim_frac": 0.50,
        },
    ),
    (
        "trail_12_6",
        {
            "exit_mode": "trail",
            "exit_horizon_m": 15,
            "exit_trail_activate_bps": 12.0,
            "exit_trail_bps": 6.0,
        },
    ),
    (
        "scale_hvn_50",
        {
            "exit_mode": "scale_hvn",
            "exit_horizon_m": 15,
            "exit_scale_frac": 0.50,
            "exit_hvn_min_bps": 5.0,
            "exit_hvn_max_bps": 80.0,
        },
    ),
    (
        "soft_hvn_30m",
        {
            "exit_mode": "soft_hvn",
            "exit_horizon_m": 30,
            "exit_hvn_min_bps": 5.0,
            "exit_hvn_max_bps": 80.0,
        },
    ),
)


def _fmt_row(label: str, m: dict) -> tuple[str, ...]:
    return (
        label[:22],
        str(int(m.get("fills", 0))),
        f"{float(m.get('win_rate', 0)) * 100:.1f}",
        f"{float(m.get('net_pnl_usd', 0)):.2f}",
        f"{float(m.get('avg_pnl_bps', 0)):.1f}",
        f"{float(m.get('avg_hold_m', 0)):.1f}",
        f"{float(m.get('max_dd_usd', 0)):.2f}",
        f"{float(m.get('sharpe_like', 0)):.2f}",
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
        "avg_hold_m": float(res.avg_hold_m),
        "avg_notional": float(res.avg_notional),
    }


def _exit_reasons(res) -> dict[str, int]:
    counts: dict[str, int] = {}
    for c in res.positions:
        key = str(getattr(c, "exit_reason", "") or "?")
        counts[key] = counts.get(key, 0) + 1
    return counts


def _vol5_base(*, fee_bps: float = 0.0):
    from stink_quoter.strategy.multipair import multipair_paper_params

    return multipair_paper_params(equity_usd=100.0).with_updates(
        placement_mode="lvn",
        info_bar_kind="volume",
        tick_n=200,
        volume_v=5.0,
        profile_lookback_bars=48,
        profile_bin_mode="fixed",
        profile_bin_size=50.0,
        profile_min_depth=0.01,
        profile_max_depth=0.03,
        max_positions=1,
        fee_bps=fee_bps,
        take_profit=None,
        stop_loss=None,
    )


def _build_bundle(pair: str, loaded: dict, params, *, btc_mid: float):
    from stink_quoter.strategy.bars import build_info_bars
    from stink_quoter.strategy.multipair import (
        prepare_pair,
        scaled_profile_bin_size,
        scaled_volume_v,
    )
    from stink_quoter.strategy.profile import compute_hvn_levels, compute_profile_limits
    from stink_quoter.strategy.sim import _compute_features
    from stink_quoter.strategy.exit_logic import needs_hvn_levels

    bars = loaded[pair]["bars"]
    tr = loaded[pair]["trades"]
    mid = loaded[pair]["mid"]
    bin_sz = scaled_profile_bin_size(pair_mid=mid, btc_mid=btc_mid)
    vol_v = scaled_volume_v(pair_mid=mid, btc_mid=btc_mid, base_v=float(params.volume_v))
    pp = params.with_updates(volume_v=vol_v, profile_bin_size=bin_sz)
    info = build_info_bars(tr, kind=pp.info_bar_kind, tick_n=pp.tick_n, volume_v=vol_v)
    feat = _compute_features(bars, pp)
    limits = compute_profile_limits(
        info,
        bars.ts,
        bars.close,
        feat.ref_high,
        mode=pp.placement_mode,
        lookback_bars=pp.profile_lookback_bars,
        bin_size=bin_sz,
        bin_mode="fixed",
        atr_mult=0.25,
        top_hvn=pp.profile_top_hvn,
        min_depth=pp.profile_min_depth,
        max_depth=pp.profile_max_depth,
        below_hvn_offset_bps=pp.below_hvn_offset_bps,
        ref_lookback_bars=pp.lookback_w,
    )
    hvn = None
    if needs_hvn_levels(pp):
        hvn = compute_hvn_levels(
            info,
            bars.ts,
            lookback_bars=pp.profile_lookback_bars,
            bin_size=bin_sz,
            bin_mode="fixed",
            atr_mult=0.25,
            top_hvn=pp.profile_top_hvn,
        )
    state = prepare_pair(pair, bars, pp, profile_limits=limits, hvn_levels=hvn)
    return pp, state


def main() -> int:
    from stink_quoter.strategy.multipair import run_multipair_backtest
    from stink_quoter.strategy.sim import build_dense_bars, run_backtest

    start, end = "2026-01-01", "2026-04-01"
    print(f"=== Exit experiments vol5_lb48_lvn Q1 2026 ($100) ===")
    print(f"window {start} → {end}\n")

    loaded: dict[str, dict] = {}
    for pair in ALL_PAIRS:
        tr, resolved, err = _try_load(pair, start, end)
        if err:
            print(f"  SKIP {pair}: {err}")
            continue
        assert tr is not None
        bars = build_dense_bars(tr, interval=1)
        mid = float(np.nanmedian(bars.close))
        loaded[pair] = {"trades": tr, "bars": bars, "mid": mid, "resolved": resolved}
        print(f"  loaded {pair:8s} bars={len(bars)} mid≈{mid:.4g}")

    if "XBTUSD" not in loaded:
        print("XBTUSD required — abort")
        return 1
    btc_mid = loaded["XBTUSD"]["mid"]
    pairs = [p for p in ALL_PAIRS if p in loaded]

    out: dict[str, Any] = {
        "window": {"start": start, "end": end},
        "pairs": pairs,
        "btc": {},
        "multipair": {},
        "fee2_multipair": {},
    }
    headers = ("label", "fills", "win%", "net_usd", "avg_bps", "hold_m", "maxDD", "sharpe")

    # --- BTC-only ---
    print("\n=== BTC-only (vol5_lb48_lvn, $100 risk) ===")
    btc_rows = []
    for label, updates in EXIT_VARIANTS:
        base = _vol5_base(fee_bps=0.0).with_updates(**updates)
        t0 = time.perf_counter()
        pp, state = _build_bundle("XBTUSD", loaded, base, btc_mid=btc_mid)
        res = run_backtest(
            state.bars,
            pp,
            profile_limits=state.profile_limits,
            hvn_levels=state.hvn_levels,
        )
        m = _metrics(res)
        m["exit_reasons"] = _exit_reasons(res)
        m["elapsed_s"] = round(time.perf_counter() - t0, 2)
        out["btc"][label] = m
        btc_rows.append(_fmt_row(label, m))
        print(
            f"  {label:18s} fills={m['fills']:3d} win%={m['win_rate']*100:5.1f} "
            f"net=${m['net_pnl_usd']:7.2f} bps={m['avg_pnl_bps']:5.1f} "
            f"hold={m['avg_hold_m']:4.1f}m dd={m['max_dd_usd']:6.2f} "
            f"reasons={m['exit_reasons']}"
        )
    print("\n" + _table(btc_rows, headers))

    # --- Multipair global1 ---
    print("\n=== Multipair global max1 (vol5_lb48_lvn, $100 shared) ===")
    mp_rows = []
    for label, updates in EXIT_VARIANTS:
        base = _vol5_base(fee_bps=0.0).with_updates(**updates)
        t0 = time.perf_counter()
        states = []
        pp = base
        for pair in pairs:
            pp, st = _build_bundle(pair, loaded, base, btc_mid=btc_mid)
            states.append(st)
        res = run_multipair_backtest(states, pp, max_positions_global=1)
        m = _metrics(res)
        m["exit_reasons"] = _exit_reasons(res)
        m["elapsed_s"] = round(time.perf_counter() - t0, 2)
        out["multipair"][label] = m
        mp_rows.append(_fmt_row(label, m))
        print(
            f"  {label:18s} fills={m['fills']:3d} win%={m['win_rate']*100:5.1f} "
            f"net=${m['net_pnl_usd']:7.2f} bps={m['avg_pnl_bps']:5.1f} "
            f"hold={m['avg_hold_m']:4.1f}m dd={m['max_dd_usd']:6.2f} "
            f"reasons={m['exit_reasons']}"
        )
    print("\n" + _table(mp_rows, headers))

    # --- Fee stress 2 bps (multipair) ---
    print("\n=== Fee stress fee_bps=2 (multipair global1) ===")
    fee_rows = []
    for label, updates in EXIT_VARIANTS:
        base = _vol5_base(fee_bps=2.0).with_updates(**updates)
        states = []
        pp = base
        for pair in pairs:
            pp, st = _build_bundle(pair, loaded, base, btc_mid=btc_mid)
            states.append(st)
        res = run_multipair_backtest(states, pp, max_positions_global=1)
        m = _metrics(res)
        m["exit_reasons"] = _exit_reasons(res)
        out["fee2_multipair"][label] = m
        fee_rows.append(_fmt_row(label, m))
        print(
            f"  {label:18s} fills={m['fills']:3d} net=${m['net_pnl_usd']:7.2f} "
            f"bps={m['avg_pnl_bps']:5.1f} dd={m['max_dd_usd']:6.2f}"
        )
    print("\n" + _table(fee_rows, headers))

    # Pick best: prefer multipair fee0 net, then sharpe, require fills >= baseline*0.8
    base_fills = int(out["multipair"]["timeout_15m"]["fills"])
    ranked = sorted(
        out["multipair"].items(),
        key=lambda kv: (
            float(kv[1]["net_pnl_usd"]),
            float(kv[1]["sharpe_like"]),
            float(kv[1]["avg_pnl_bps"]),
        ),
        reverse=True,
    )
    best_label, best_m = ranked[0]
    # Prefer a variant that doesn't collapse fills unless hugely better.
    for lab, m in ranked:
        if int(m["fills"]) >= max(5, int(0.7 * base_fills)):
            best_label, best_m = lab, m
            break
    best_updates = dict(dict(EXIT_VARIANTS)[best_label])
    out["recommendation"] = {
        "label": best_label,
        "updates": best_updates,
        "multipair_fee0": best_m,
        "multipair_fee2": out["fee2_multipair"].get(best_label, {}),
        "btc_fee0": out["btc"].get(best_label, {}),
        "vs_baseline_net": float(best_m["net_pnl_usd"])
        - float(out["multipair"]["timeout_15m"]["net_pnl_usd"]),
    }
    print("\n=== Recommendation ===")
    print(json.dumps(out["recommendation"], indent=2, default=str))

    out_path = _ROOT / "research" / "out" / "exit_experiments_out.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
