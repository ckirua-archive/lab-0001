"""Trail 8/4 vs 12/6 stress on the live 10-name PF_ book.

Clean path (existing optimistic model) + Monte Carlo futures-like noise
(wick inflate, basis, touch-miss, adverse entry). Offline only.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from stink_quoter.futures.experiments import _load_states, _params, _row
from stink_quoter.futures.fees import default_cost_model
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.noise import PathNoiseConfig, noisy_book
from stink_quoter.futures.sim import run_futures_backtest

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "research"
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "futures_trail_stress_out.json"
OUT_MD = RESEARCH / "FUTURES_TRAIL_STRESS.md"

TRAIL_GRID = (
    (8.0, 4.0),
    (12.0, 6.0),
    (12.0, 4.0),
    (16.0, 8.0),
)


def _key(act: float, trail: float) -> str:
    return f"trail_{act:g}_{trail:g}"


def run(
    *,
    n_mc: int = 12,
    seed: int = 42,
    start: str = "2026-01-01",
    end: str = "2026-04-01",
) -> dict[str, Any]:
    t0 = time.time()
    symbols = tuple(DEFAULT_LIVE_PF)
    params = _params()
    costs = default_cost_model()
    cfg = PathNoiseConfig()

    print(f"=== Load live book ({len(symbols)}) ===", flush=True)
    states, notes = _load_states(symbols, start=start, end=end, params=params)
    if not states:
        raise RuntimeError("no states")
    print(f"  loaded={[st.pair for st in states]}", flush=True)

    clean: dict[str, Any] = {}
    print("\n=== Clean path (optimistic touch) ===", flush=True)
    for act, trail in TRAIL_GRID:
        pp = _params(exit_trail_activate_bps=act, exit_trail_bps=trail)
        res = run_futures_backtest(states, pp, mode="both", costs=costs, leverage=1.0)
        clean[_key(act, trail)] = _row(res)
        print(
            f"  {_key(act, trail)}: fills={res.fills} net=${res.net_pnl_usd:.2f} "
            f"bps={res.avg_pnl_bps:.1f} maxDD={res.max_dd_usd:.2f} sharpe={res.sharpe_like:.2f}",
            flush=True,
        )

    print(f"\n=== Noisy MC n={n_mc} ({cfg}) ===", flush=True)
    mc: dict[str, list[dict[str, Any]]] = { _key(a, t): [] for a, t in TRAIL_GRID }
    base_rng = np.random.default_rng(seed)
    for i in range(n_mc):
        seed_i = int(base_rng.integers(0, 2**31 - 1))
        rng = np.random.default_rng(seed_i)
        noisy = noisy_book(states, params, rng, cfg)
        print(f"  -- seed={seed_i} ({i+1}/{n_mc}) --", flush=True)
        for act, trail in TRAIL_GRID:
            pp = _params(exit_trail_activate_bps=act, exit_trail_bps=trail)
            # fresh rng stream for fills so trails share same path noise
            fill_rng = np.random.default_rng(seed_i + 17)
            res = run_futures_backtest(
                noisy,
                pp,
                mode="both",
                costs=costs,
                leverage=1.0,
                rng=fill_rng,
                touch_fill_prob=cfg.touch_fill_prob,
                adverse_entry_bps=cfg.adverse_entry_bps,
            )
            row = _row(res)
            row["seed"] = seed_i
            mc[_key(act, trail)].append(row)
            print(
                f"    {_key(act, trail)}: fills={res.fills} net=${res.net_pnl_usd:.2f} "
                f"bps={res.avg_pnl_bps:.1f}",
                flush=True,
            )

    summary: dict[str, Any] = {}
    for k, rows in mc.items():
        nets = np.array([r["net_pnl_usd"] for r in rows], dtype=np.float64)
        fills = np.array([r["fills"] for r in rows], dtype=np.float64)
        dds = np.array([r["max_dd_usd"] for r in rows], dtype=np.float64)
        summary[k] = {
            "clean": clean[k],
            "mc_n": len(rows),
            "net_mean": float(nets.mean()),
            "net_std": float(nets.std(ddof=1)) if len(nets) > 1 else 0.0,
            "net_p10": float(np.quantile(nets, 0.10)),
            "net_p50": float(np.quantile(nets, 0.50)),
            "net_p90": float(np.quantile(nets, 0.90)),
            "frac_positive": float(np.mean(nets > 0)),
            "fills_mean": float(fills.mean()),
            "maxDD_mean": float(dds.mean()),
            "beats_12_6_mean": None,
        }

    base_mean = summary["trail_12_6"]["net_mean"]
    for k, s in summary.items():
        s["beats_12_6_mean"] = bool(s["net_mean"] > base_mean + 1e-9)
        s["delta_vs_12_6_mean"] = float(s["net_mean"] - base_mean)

    # Decision rule: prefer 8/4 if clean better AND MC mean better AND p10 not worse by >15%
    c8 = summary["trail_8_4"]
    c12 = summary["trail_12_6"]
    promote_8_4 = (
        c8["clean"]["net_pnl_usd"] > c12["clean"]["net_pnl_usd"]
        and c8["net_mean"] > c12["net_mean"]
        and c8["net_p10"] >= c12["net_p10"] - abs(c12["net_p10"]) * 0.15
        and c8["frac_positive"] >= 0.8
    )
    recommendation = (
        "Switch live futures trail to +8/−4"
        if promote_8_4
        else "Keep live futures trail at +12/−6 (8/4 not robust enough under stress)"
    )

    out = {
        "symbols": [st.pair for st in states],
        "window": {"start": start, "end": end},
        "noise": {
            "range_inflate": cfg.range_inflate,
            "basis_bps_sigma": cfg.basis_bps_sigma,
            "basis_rho": cfg.basis_rho,
            "touch_fill_prob": cfg.touch_fill_prob,
            "adverse_entry_bps": cfg.adverse_entry_bps,
            "n_mc": n_mc,
            "seed": seed,
        },
        "clean": clean,
        "mc_summary": summary,
        "promote_8_4": promote_8_4,
        "recommendation": recommendation,
        "load_notes": notes,
        "elapsed_s": time.time() - t0,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, default=str))
    _write_md(out)
    print(f"\n=== {recommendation} ===", flush=True)
    print(f"wrote {OUT_JSON} and {OUT_MD}", flush=True)
    return out


def _write_md(out: dict[str, Any]) -> None:
    lines = [
        "# Futures trail stress (live 10-name book)",
        "",
        f"**Window:** {out['window']['start']} → {out['window']['end']}  ",
        f"**Symbols:** {', '.join(out['symbols'])}  ",
        f"**Mode:** both @1x fees+funding  ",
        f"**Noise:** range×{out['noise']['range_inflate']}, basis σ={out['noise']['basis_bps_sigma']}bps, "
        f"touch_p={out['noise']['touch_fill_prob']}, adverse_entry={out['noise']['adverse_entry_bps']}bps, "
        f"MC n={out['noise']['n_mc']}  ",
        f"**Recommendation:** {out['recommendation']}  ",
        "",
        "## Clean path",
        "",
        "| trail | fills | net_usd | avg_bps | sharpe | maxDD |",
        "|-------|------:|--------:|--------:|-------:|------:|",
    ]
    for k, r in out["clean"].items():
        lines.append(
            f"| {k} | {r['fills']} | {r['net_pnl_usd']:.2f} | {r['avg_pnl_bps']:.1f} | "
            f"{r['sharpe_like']:.2f} | {r['max_dd_usd']:.2f} |"
        )
    lines += [
        "",
        "## Noisy Monte Carlo",
        "",
        "| trail | net mean | p10 | p50 | p90 | %>+0 | fills mean | Δ vs 12/6 |",
        "|-------|---------:|----:|----:|----:|-----:|-----------:|----------:|",
    ]
    for k, s in out["mc_summary"].items():
        lines.append(
            f"| {k} | {s['net_mean']:.2f} | {s['net_p10']:.2f} | {s['net_p50']:.2f} | "
            f"{s['net_p90']:.2f} | {100*s['frac_positive']:.0f}% | {s['fills_mean']:.0f} | "
            f"{s['delta_vs_12_6_mean']:+.2f} |"
        )
    lines += [
        "",
        "## Notes",
        "",
        "- Path noise fattens wicks + small AR(1) basis on PF_ OHLC; profile/flow still from spot proxy.",
        "- Touch-miss + adverse entry approximate queue / maker slippage — still not L2.",
        "- Promote 8/4 only if clean *and* MC mean beat 12/6 and p10 is not much worse.",
        "",
    ]
    OUT_MD.write_text("\n".join(lines))


def main() -> int:
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
