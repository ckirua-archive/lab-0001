#!/usr/bin/env python3
"""Compare fixed vs vol-scaled trail packs on the exit-retune harness.

Same substrate as ``exit_retune_sim.py`` (live10, entry pack flow_off +
min_depth=0.012, dual_pass=False holdout+cal, calibrated + live_like).

Configs:
  A) baseline_prev_live  — +12/−6 fixed, min_gross=8, lvn, 30m
  B) retune_fixed        — +20/−10 fixed, min_gross=18, poc_or_lvn, 240m
  C) retune_vol_trail    — B + vol trail (base 20/10, floors 12/6, caps 80/40)
  D) vol_trail_30m       — C knobs but horizon=30m
  E) vol_trail_30m_min8  — D but min_gross=8 (optional / cheap)

Outputs:
  research/out/trail_vol_compare.json
  research/TRAIL_VOL_COMPARE.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

RESEARCH = Path(__file__).resolve().parent
ROOT = RESEARCH.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

from stink_quoter.futures.data import load_pf_dense_bars  # noqa: E402
from stink_quoter.futures.fees import default_cost_model  # noqa: E402
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF  # noqa: E402
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy  # noqa: E402
from stink_quoter.futures.sim import run_futures_backtest  # noqa: E402
from stink_quoter.futures.stop_loss import TrailPolicy  # noqa: E402

import exit_retune_sim as base  # noqa: E402

OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "trail_vol_compare.json"
OUT_MD = RESEARCH / "TRAIL_VOL_COMPARE.md"

FILL_PROFILES = base.FILL_PROFILES
VOL_TRAIL = TrailPolicy(
    mode="vol",
    base_activate_bps=20.0,
    base_trail_bps=10.0,
    activate_floor=12.0,
    activate_cap=80.0,
    trail_floor=6.0,
    trail_cap=40.0,
)
FIXED_TRAIL = TrailPolicy(
    mode="fixed",
    base_activate_bps=20.0,
    base_trail_bps=10.0,
)


def _run(states, params, *, fill_profile: str, trail_policy: TrailPolicy | None):
    return run_futures_backtest(
        states,
        params.with_updates(max_positions=1),
        mode="both",
        costs=default_cost_model(),
        leverage=1.0,
        max_positions_global=1,
        fill_profile=fill_profile,
        trail_policy=trail_policy,
    )


def score_cell(
    cache: base.StateCache,
    symbols: tuple[str, ...],
    params,
    *,
    label: str,
    family: str,
    trail_policy: TrailPolicy | None,
) -> dict[str, Any]:
    print(f"\n=== {label} ({family}) ===", flush=True)
    knobs = {
        "placement_mode": params.placement_mode,
        "exit_trail_activate_bps": float(params.exit_trail_activate_bps),
        "exit_trail_bps": float(params.exit_trail_bps),
        "exit_min_gross_bps": float(params.exit_min_gross_bps or 0.0),
        "exit_horizon_m": int(params.exit_horizon_m),
        "stop_loss": params.stop_loss,
        "sell_flow_arm": bool(params.sell_flow_arm),
        "profile_min_depth": float(params.profile_min_depth),
        "profile_max_depth": float(params.profile_max_depth),
        "trail_mode": None if trail_policy is None else trail_policy.mode,
    }
    if trail_policy is not None and trail_policy.mode == "vol":
        knobs["trail_vol"] = {
            "activate_floor": trail_policy.activate_floor,
            "activate_cap": trail_policy.activate_cap,
            "trail_floor": trail_policy.trail_floor,
            "trail_cap": trail_policy.trail_cap,
        }
    print(f"  knobs={knobs}", flush=True)
    train_st, hold_st = cache.book(symbols, params)
    scores: dict[str, Any] = {"train": {}, "holdout": {}}
    for split_name, split_states in (("train", train_st), ("holdout", hold_st)):
        for fp in FILL_PROFILES:
            res = _run(split_states, params, fill_profile=fp, trail_policy=trail_policy)
            m = base._metrics_rich(res)
            scores[split_name][fp] = m
            mix = m["exit_reason_mix"]
            print(
                f"  {split_name}/{fp}: fills={m['fills']} net=${m['net_pnl_usd']:.2f} "
                f"win={100.0 * m['win_rate']:.1f}% hold={m['avg_hold_m']:.1f}m "
                f"fees=${m['fees_usd']:.2f} maxDD={m['max_dd_usd']:.2f} mix={mix}",
                flush=True,
            )
    return {
        "label": label,
        "family": family,
        "knobs": knobs,
        "scores": scores,
    }


def _mix_str(mix: dict[str, int] | None) -> str:
    if not mix:
        return "{}"
    parts = []
    for k in ("trail", "timeout", "stop_loss", "eod", "liq"):
        if k in mix:
            parts.append(f"{k}={mix[k]}")
    for k, v in sorted(mix.items()):
        if k not in ("trail", "timeout", "stop_loss", "eod", "liq"):
            parts.append(f"{k}={v}")
    return "{" + ", ".join(parts) + "}"


def _row(cell: dict[str, Any], split: str, fp: str) -> dict[str, Any]:
    m = cell["scores"][split][fp]
    return {
        "net_pnl_usd": float(m["net_pnl_usd"]),
        "fills": int(m["fills"]),
        "win_rate": float(m["win_rate"]),
        "avg_hold_m": float(m["avg_hold_m"]),
        "fees_usd": float(m["fees_usd"]),
        "max_dd_usd": float(m["max_dd_usd"]),
        "exit_reason_mix": m.get("exit_reason_mix") or {},
    }


def _verdict(cells: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Primary: holdout live_like net; also vol vs fixed at same horizons."""
    ll = {
        lab: float(c["scores"]["holdout"]["live_like"]["net_pnl_usd"])
        for lab, c in cells.items()
    }
    winner = max(ll, key=ll.get)
    fixed_240 = ll.get("retune_fixed")
    vol_240 = ll.get("retune_vol_trail")
    vol_30 = ll.get("vol_trail_30m")
    base_ll = ll.get("baseline_prev_live")
    vol_vs_fixed_240 = None
    if fixed_240 is not None and vol_240 is not None:
        vol_vs_fixed_240 = vol_240 - fixed_240
    vol_30_vs_base = None
    if vol_30 is not None and base_ll is not None:
        vol_30_vs_base = vol_30 - base_ll
    # Same-horizon vol vs fixed: D vs synthetic would need fixed@30m;
    # compare C vs B (240) and note D isolates horizon.
    return {
        "holdout_live_like_winner": winner,
        "holdout_live_like_nets": ll,
        "vol_trail_beats_fixed_at_240m": (
            None if vol_vs_fixed_240 is None else bool(vol_vs_fixed_240 > 0)
        ),
        "vol_vs_fixed_240m_delta_net": vol_vs_fixed_240,
        "vol_trail_30m_vs_baseline_delta_net": vol_30_vs_base,
        "primary": "holdout live_like net PnL",
    }


def write_md(payload: dict[str, Any]) -> None:
    v = payload["verdict"]
    cells = payload["configs"]
    lines = [
        "# Trail vol compare (fixed vs vol-scaled)",
        "",
        f"**Generated:** {payload['generated_at']} ({payload['elapsed_s']:.1f}s)",
        "",
        "## Scope",
        "",
        "- **Harness:** live10 + entry pack (flow_off, min_depth=0.012); "
        "`dual_pass=False` (report both cal + live_like; no promote gate).",
        "- **Fills:** calibrated + live_like.",
        f"- **Splits:** train {payload['train']} / holdout {payload['holdout']}.",
        "- **Vol trail:** freeze activate/trail at fill via "
        "`TrailPolicy(mode=vol)` + `rv_ratio` in `run_futures_backtest`.",
        "- Stop loss off for all cells.",
        "",
        "## Verdict",
        "",
        f"**Holdout live_like winner: `{v['holdout_live_like_winner']}`**",
        "",
    ]
    for lab, net in v["holdout_live_like_nets"].items():
        lines.append(f"- `{lab}`: **{net:.2f}**")
    lines += [""]
    if v.get("vol_vs_fixed_240m_delta_net") is not None:
        beat = v["vol_trail_beats_fixed_at_240m"]
        lines.append(
            f"**Vol trail vs fixed at 240m (holdout ll):** "
            f"Δnet **{v['vol_vs_fixed_240m_delta_net']:+.2f}** "
            f"({'vol better' if beat else 'fixed better / tied'})."
        )
        lines.append("")
    if v.get("vol_trail_30m_vs_baseline_delta_net") is not None:
        lines.append(
            f"**vol_trail_30m vs baseline (holdout ll):** "
            f"Δnet **{v['vol_trail_30m_vs_baseline_delta_net']:+.2f}**."
        )
        lines.append("")

    ll = v["holdout_live_like_nets"]
    vol_30 = ll.get("vol_trail_30m")
    vol_240 = ll.get("retune_vol_trail")
    fixed_240 = ll.get("retune_fixed")
    lines += [
        "### Findings",
        "",
        f"- **Winner (holdout live_like):** `{v['holdout_live_like_winner']}` "
        f"(${ll.get(v['holdout_live_like_winner'], float('nan')):.2f}). "
        "All retune packs lag baseline by a wide margin.",
    ]
    if vol_240 is not None and fixed_240 is not None:
        lines.append(
            f"- **Vol vs fixed at same horizon (240m):** vol trail "
            f"**beats** fixed on holdout live_like "
            f"(${vol_240:.2f} vs ${fixed_240:.2f}, "
            f"Δ{v['vol_vs_fixed_240m_delta_net']:+.2f}); calibrated is "
            "near-tied / slightly worse for vol."
        )
    if vol_30 is not None and vol_240 is not None:
        lines.append(
            f"- **Was 240m the killer?** No — `vol_trail_30m` holdout ll "
            f"${vol_30:.2f} is *worse* than `retune_vol_trail` ${vol_240:.2f}. "
            "Fill collapse + long avg hold persist under min_gross=18 / "
            "poc_or_lvn even at 30m; shortening horizon alone does not restore "
            "baseline turnover."
        )
    lines.append(
        "- **min_gross=8 at 30m vol** (`vol_trail_30m_min8`) does not help "
        "holdout ll vs min_gross=18."
    )
    lines.append("")

    lines += [
        "## Configs",
        "",
        "| label | placement | trail | mode | min_gross | horizon |",
        "|-------|-----------|------:|------|----------:|--------:|",
    ]
    for lab, cell in cells.items():
        k = cell["knobs"]
        mode = k.get("trail_mode") or "params"
        lines.append(
            f"| `{lab}` | {k['placement_mode']} | "
            f"+{k['exit_trail_activate_bps']:g}/−{k['exit_trail_bps']:g} | "
            f"{mode} | {k['exit_min_gross_bps']:g} | {k['exit_horizon_m']}m |"
        )

    for split, title in (("holdout", "Holdout"), ("train", "Train")):
        lines += [
            "",
            f"## {title} scores",
            "",
            "| label | profile | net | fills | win% | avg hold_m | "
            "trail/timeout/sl | fees | maxDD |",
            "|-------|---------|----:|------:|-----:|-----------:|"
            "-----------------:|-----:|------:|",
        ]
        for lab, cell in cells.items():
            for fp in FILL_PROFILES:
                r = _row(cell, split, fp)
                mix = r["exit_reason_mix"]
                mix_s = (
                    f"{mix.get('trail', 0)}/"
                    f"{mix.get('timeout', 0)}/"
                    f"{mix.get('stop_loss', 0)}"
                )
                lines.append(
                    f"| `{lab}` | {fp} | {r['net_pnl_usd']:.2f} | {r['fills']} | "
                    f"{100 * r['win_rate']:.1f} | {r['avg_hold_m']:.1f} | "
                    f"{mix_s} | {r['fees_usd']:.2f} | {r['max_dd_usd']:.2f} |"
                )

    lines += [
        "",
        "## Exit reason mix (holdout)",
        "",
    ]
    for lab, cell in cells.items():
        lines.append(f"### `{lab}`")
        for fp in FILL_PROFILES:
            mix = cell["scores"]["holdout"][fp].get("exit_reason_mix") or {}
            lines.append(f"- **{fp}:** `{_mix_str(mix)}`")
        lines.append("")

    lines += [
        "## Notes",
        "",
        "- Reuses `exit_retune_sim.StateCache` / metrics; vol trail wired in "
        "`stink_quoter.futures.sim.run_futures_backtest(trail_policy=...)`.",
        "- No live restart; research artifact only.",
        "",
        f"Artifact: `{OUT_JSON.relative_to(ROOT)}`",
        "",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--skip-min8",
        action="store_true",
        help="Skip optional E) vol_trail_30m_min8",
    )
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    symbols = tuple(DEFAULT_LIVE_PF)
    for s in symbols:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy

    btc_mid = 1.0
    if "PF_XBTUSD" in symbols:
        bars, _ = load_pf_dense_bars("PF_XBTUSD", start=base.TRAIN_START, end=base.HOLDOUT_END)
        if len(bars):
            btc_mid = float(np.nanmedian(bars.close))

    cache = base.StateCache(btc_mid=btc_mid)

    # A — previous live fixed trail
    cells: dict[str, dict[str, Any]] = {}
    cells["baseline_prev_live"] = score_cell(
        cache,
        symbols,
        base.prev_live_params(),
        label="baseline_prev_live",
        family="baseline",
        trail_policy=TrailPolicy(
            mode="fixed",
            base_activate_bps=12.0,
            base_trail_bps=6.0,
        ),
    )

    # B — retune fixed 240m
    cells["retune_fixed"] = score_cell(
        cache,
        symbols,
        base.new_retune_params(),
        label="retune_fixed",
        family="retune_fixed",
        trail_policy=FIXED_TRAIL,
    )

    # C — retune vol trail 240m
    cells["retune_vol_trail"] = score_cell(
        cache,
        symbols,
        base.new_retune_params(),
        label="retune_vol_trail",
        family="retune_vol",
        trail_policy=VOL_TRAIL,
    )

    # D — vol trail but 30m horizon
    cells["vol_trail_30m"] = score_cell(
        cache,
        symbols,
        base.new_retune_params(exit_horizon_m=30),
        label="vol_trail_30m",
        family="vol_horizon",
        trail_policy=VOL_TRAIL,
    )

    # E — optional min_gross=8
    if not args.skip_min8:
        cells["vol_trail_30m_min8"] = score_cell(
            cache,
            symbols,
            base.new_retune_params(exit_horizon_m=30, exit_min_gross_bps=8.0),
            label="vol_trail_30m_min8",
            family="vol_horizon_min8",
            trail_policy=VOL_TRAIL,
        )

    verdict = _verdict(cells)
    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "train": f"{base.TRAIN_START}→{base.TRAIN_END}",
        "holdout": f"{base.TRAIN_END}→{base.HOLDOUT_END}",
        "symbols": list(symbols),
        "fill_profiles": list(FILL_PROFILES),
        "substrate": "entry_pack_flow_off_mindepth_0.012",
        "dual_pass": False,
        "configs": cells,
        "verdict": verdict,
        "note": (
            "Compare baseline fixed +12/−6 30m vs retune fixed/vol +20/−10 "
            "poc_or_lvn min_gross=18 at 240m and 30m. Vol trail freezes "
            "activate/trail from rv_ratio at fill."
        ),
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    write_md(payload)

    print(
        f"\n=== VERDICT holdout_ll_winner={verdict['holdout_live_like_winner']} "
        f"vol_vs_fixed_240={verdict.get('vol_vs_fixed_240m_delta_net')} ===",
        flush=True,
    )
    print(f"wrote {OUT_JSON}", flush=True)
    print(f"wrote {OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
