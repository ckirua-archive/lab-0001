#!/usr/bin/env python3
"""Exit retune dual-pass: previous live (+12/−6) vs new (+20/−10, poc_or_lvn, 240m).

Uses the same live10 / entry-pack substrate and cal + live_like fill profiles as
prior promote gates (FUTURES_EXIT_MICRO / futures_research_loop). Offline only —
does not touch live services.

Outputs:
  research/out/exit_retune_sim.json
  research/EXIT_RETUNE_SIM.md
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

try:
    from dotenv import load_dotenv

    load_dotenv(Path.home() / ".env")
except Exception:
    pass

for _k, _v in (
    ("S3_URL", "http://localhost"),
    ("S3_REGION", "us-east-1"),
    ("S3_ACCESS_KEY", "local"),
    ("S3_SECRET_KEY", "local"),
):
    os.environ.setdefault(_k, _v)

RESEARCH = Path(__file__).resolve().parent
ROOT = RESEARCH.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

from stink_quoter.futures.data import load_pf_dense_bars  # noqa: E402
from stink_quoter.futures.experiments import slice_fut_pair  # noqa: E402
from stink_quoter.futures.fees import default_cost_model  # noqa: E402
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF, futures_live_params  # noqa: E402
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy  # noqa: E402
from stink_quoter.futures.sim import prepare_fut_pair, run_futures_backtest  # noqa: E402

import futures_research_loop as harness  # noqa: E402

OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "exit_retune_sim.json"
OUT_MD = RESEARCH / "EXIT_RETUNE_SIM.md"

TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END
FILL_PROFILES = ("calibrated", "live_like")


def _entry_pack_base(**overlays: Any):
    """Live entry pack (flow_off + min_depth=0.012) with fee model via costs."""
    p = futures_live_params(equity_usd=100.0).with_updates(
        fee_bps=0.0,
        sell_flow_arm=False,
        profile_min_depth=0.012,
        profile_max_depth=0.03,
        max_positions=1,
        stop_loss=None,
    )
    if overlays:
        p = p.with_updates(**overlays)
    return p


def prev_live_params(**overlays: Any):
    """Previous live exit pack before 2026-08-20 retune."""
    knobs = dict(
        placement_mode="lvn",
        exit_trail_activate_bps=12.0,
        exit_trail_bps=6.0,
        exit_min_gross_bps=8.0,
        exit_horizon_m=30,
    )
    knobs.update(overlays)
    return _entry_pack_base(**knobs)


def new_retune_params(**overlays: Any):
    """New live exit / placement pack (horizon 240m as requested for this sim)."""
    knobs = dict(
        placement_mode="poc_or_lvn",
        exit_trail_activate_bps=20.0,
        exit_trail_bps=10.0,
        exit_min_gross_bps=18.0,
        exit_horizon_m=240,
    )
    knobs.update(overlays)
    return _entry_pack_base(**knobs)


def _reason_mix(res) -> dict[str, int]:
    c: Counter[str] = Counter()
    for pos in res.positions:
        raw = str(pos.exit_reason or "unknown").lower()
        # Normalize composites (scale+timeout etc.) to primary bucket.
        if "sl" in raw or raw.startswith("stop") or "stop_loss" in raw:
            key = "stop_loss"
        elif "trail" in raw:
            key = "trail"
        elif "timeout" in raw or "early_flatten" in raw:
            key = "timeout"
        elif "liq" in raw:
            key = "liq"
        else:
            key = raw or "unknown"
        c[key] += 1
    return dict(sorted(c.items()))


def _metrics_rich(res) -> dict[str, Any]:
    m = harness._metrics(res)
    m["status"] = "ok"
    m["exit_reason_mix"] = _reason_mix(res)
    m["per_pair"] = {
        pair: {
            "fills": int(v.get("fills") or 0),
            "win_rate": float(v.get("win_rate") or 0.0),
            "net_pnl_usd": float(v.get("net_pnl_usd") or 0.0),
            "avg_pnl_bps": float(v.get("avg_pnl_bps") or 0.0),
        }
        for pair, v in (res.per_pair or {}).items()
    }
    # Fee drag vs gross-ish: fees / (|net| + fees) when informative
    fees = float(m["fees_usd"])
    net = float(m["net_pnl_usd"])
    m["fee_drag_usd"] = fees
    m["fee_to_abs_net"] = (fees / abs(net)) if abs(net) > 1e-9 else None
    return m


def _run(states, params, *, fill_profile: str):
    return run_futures_backtest(
        states,
        params.with_updates(max_positions=1),
        mode="both",
        costs=default_cost_model(),
        leverage=1.0,
        max_positions_global=1,
        fill_profile=fill_profile,
    )


class StateCache:
    """Cache prepared books keyed by placement_mode + depth (limits depend on both)."""

    def __init__(self, *, btc_mid: float):
        self.btc_mid = btc_mid
        self._bars: dict[str, Any] = {}
        self._cache: dict[tuple[str, str, float, float], Any] = {}

    def _load_bars(self, symbol: str):
        if symbol not in self._bars:
            self._bars[symbol] = load_pf_dense_bars(
                symbol, start=TRAIN_START, end=HOLDOUT_END
            )
        return self._bars[symbol]

    def get(self, symbol: str, params) -> Any:
        mode = str(params.placement_mode).lower().strip()
        key = (
            symbol,
            mode,
            float(params.profile_min_depth),
            float(params.profile_max_depth),
        )
        if key in self._cache:
            return self._cache[key]
        bars, funding = self._load_bars(symbol)
        st = prepare_fut_pair(
            symbol,
            bars,
            funding,
            params,
            start=TRAIN_START,
            end=HOLDOUT_END,
            btc_mid=self.btc_mid,
        )
        self._cache[key] = st
        return st

    def book(self, symbols: tuple[str, ...], params):
        states = [self.get(sym, params) for sym in symbols]
        train = [slice_fut_pair(st, TRAIN_START, TRAIN_END) for st in states]
        hold = [slice_fut_pair(st, TRAIN_END, HOLDOUT_END) for st in states]
        return train, hold


def _gate(cand: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    if cand.get("status") != "ok" or base.get("status") != "ok":
        return {
            "promote": False,
            "net_beats": False,
            "maxdd_beats": False,
            "reason": "missing ok scores",
        }
    c_net = float(cand["net_pnl_usd"])
    b_net = float(base["net_pnl_usd"])
    c_dd = float(cand["max_dd_usd"])
    b_dd = float(base["max_dd_usd"])
    net_ok = c_net > b_net
    dd_ok = c_dd > b_dd  # less negative is larger
    return {
        "promote": bool(net_ok and dd_ok),
        "net_beats": net_ok,
        "maxdd_beats": dd_ok,
        "delta_net": c_net - b_net,
        "delta_maxdd": c_dd - b_dd,
        "holdout_net_candidate": c_net,
        "holdout_net_baseline": b_net,
        "holdout_maxdd_candidate": c_dd,
        "holdout_maxdd_baseline": b_dd,
    }


def score_cell(
    cache: StateCache,
    symbols: tuple[str, ...],
    params,
    *,
    label: str,
    family: str,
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
    }
    print(f"  knobs={knobs}", flush=True)
    train_st, hold_st = cache.book(symbols, params)
    scores: dict[str, Any] = {"train": {}, "holdout": {}}
    for split_name, split_states in (("train", train_st), ("holdout", hold_st)):
        for fp in FILL_PROFILES:
            res = _run(split_states, params, fill_profile=fp)
            m = _metrics_rich(res)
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


def apply_gates(cell: dict[str, Any], baseline_scores: dict[str, Any]) -> None:
    gates: dict[str, Any] = {}
    for fp in FILL_PROFILES:
        gates[fp] = _gate(
            (cell["scores"].get("holdout") or {}).get(fp) or {},
            (baseline_scores.get("holdout") or {}).get(fp) or {},
        )
    cell["gates"] = gates
    cell["dual_pass"] = bool(
        gates["calibrated"].get("promote") and gates["live_like"].get("promote")
    )


def _fmt_nd(block: dict[str, Any] | None) -> str:
    if not block or block.get("status") != "ok":
        return "n/a"
    return f"{block['net_pnl_usd']:.2f} / {block['max_dd_usd']:.2f}"


def _verdict(payload: dict[str, Any]) -> dict[str, Any]:
    base = payload["baseline"]["scores"]["holdout"]
    new = payload["new_sl_off"]["scores"]["holdout"]
    ll_b = float(base["live_like"]["net_pnl_usd"])
    ll_n = float(new["live_like"]["net_pnl_usd"])
    cal_b = float(base["calibrated"]["net_pnl_usd"])
    cal_n = float(new["calibrated"]["net_pnl_usd"])
    dual = bool(payload["new_sl_off"].get("dual_pass"))
    better_ll = ll_n > ll_b
    better_cal = cal_n > cal_b
    if better_ll and better_cal:
        label = "better"
    elif better_ll and not better_cal:
        label = "mixed_better_live_like"
    elif not better_ll and better_cal:
        label = "mixed_better_calibrated"
    else:
        label = "worse"
    return {
        "holdout_verdict": label,
        "dual_pass": dual,
        "holdout_live_like_delta_net": ll_n - ll_b,
        "holdout_calibrated_delta_net": cal_n - cal_b,
        "holdout_live_like_new": ll_n,
        "holdout_live_like_baseline": ll_b,
        "holdout_calibrated_new": cal_n,
        "holdout_calibrated_baseline": cal_b,
        "primary": "holdout live_like net vs previous-live baseline",
    }


def write_md(payload: dict[str, Any]) -> None:
    v = payload["verdict"]
    base = payload["baseline"]
    new = payload["new_sl_off"]
    new_sl = payload.get("new_sl_vol")
    lines = [
        "# Exit retune sim (previous live vs +20/−10 poc_or_lvn 240m)",
        "",
        f"**Generated:** {payload['generated_at']} ({payload['elapsed_s']:.1f}s)",
        "",
        "## Scope",
        "",
        "- **Harness:** `run_futures_backtest` via live10 + entry pack "
        "(flow_off, min_depth=0.012) — same substrate as prior promote gates.",
        "- **Fills:** calibrated + live_like (arm_delay / post_only / taker-on-cross).",
        "- **Splits:** train 2026-01-01→2026-02-15 / holdout 2026-02-15→2026-04-01.",
        "- **Baseline horizon:** **30m** (previous live). **New horizon:** **240m**.",
        "- **Exits:** immediate taker (live default); maker-first is entry fill profile only.",
        "",
        "## Verdict",
        "",
        f"**Holdout vs baseline: `{v['holdout_verdict']}`** "
        f"(dual_pass={v['dual_pass']}).",
        "",
        f"- live_like Δnet **{v['holdout_live_like_delta_net']:+.2f}** "
        f"({v['holdout_live_like_baseline']:.2f} → {v['holdout_live_like_new']:.2f})",
        f"- calibrated Δnet **{v['holdout_calibrated_delta_net']:+.2f}** "
        f"({v['holdout_calibrated_baseline']:.2f} → {v['holdout_calibrated_new']:.2f})",
        "",
        "## Configs",
        "",
        "| label | placement | trail | min_gross | horizon | stop_loss |",
        "|-------|-----------|------:|----------:|--------:|-----------|",
    ]
    for cell in (base, new, new_sl):
        if cell is None:
            continue
        k = cell["knobs"]
        lines.append(
            f"| `{cell['label']}` | {k['placement_mode']} | "
            f"+{k['exit_trail_activate_bps']:g}/−{k['exit_trail_bps']:g} | "
            f"{k['exit_min_gross_bps']:g} | {k['exit_horizon_m']}m | "
            f"{k['stop_loss']!r} |"
        )
    lines += [
        "",
        "## Holdout scores",
        "",
        "| label | cal net/DD | ll net/DD | cal fills | ll fills | "
        "cal win% | ll win% | cal hold_m | ll hold_m | cal fees | ll fees | "
        "gate cal | gate ll | dual |",
        "|-------|-----------:|----------:|----------:|---------:|"
        "---------:|--------:|-----------:|---------:|---------:|--------:|"
        ":--------:|:-------:|:----:|",
    ]
    for cell in (base, new, new_sl):
        if cell is None:
            continue
        ho = cell["scores"]["holdout"]
        cal, ll = ho["calibrated"], ho["live_like"]
        g = cell.get("gates") or {}
        gc = "Y" if (g.get("calibrated") or {}).get("promote") else ("—" if cell is base else "N")
        gl = "Y" if (g.get("live_like") or {}).get("promote") else ("—" if cell is base else "N")
        dual = "—" if cell is base else ("Y" if cell.get("dual_pass") else "N")
        lines.append(
            f"| `{cell['label']}` | {_fmt_nd(cal)} | {_fmt_nd(ll)} | "
            f"{cal['fills']} | {ll['fills']} | "
            f"{100 * cal['win_rate']:.1f} | {100 * ll['win_rate']:.1f} | "
            f"{cal['avg_hold_m']:.1f} | {ll['avg_hold_m']:.1f} | "
            f"{cal['fees_usd']:.2f} | {ll['fees_usd']:.2f} | "
            f"{gc} | {gl} | {dual} |"
        )

    lines += ["", "## Exit reason mix (holdout)", ""]
    for cell in (base, new, new_sl):
        if cell is None:
            continue
        lines.append(f"### `{cell['label']}`")
        for fp in FILL_PROFILES:
            mix = cell["scores"]["holdout"][fp].get("exit_reason_mix") or {}
            lines.append(f"- **{fp}:** `{mix}`")
        lines.append("")

    lines += [
        "## Per-pair holdout (live_like)",
        "",
        "| pair | baseline net | new net | Δnet | baseline fills | new fills |",
        "|------|-------------:|--------:|-----:|---------------:|----------:|",
    ]
    bp = base["scores"]["holdout"]["live_like"].get("per_pair") or {}
    np_ = new["scores"]["holdout"]["live_like"].get("per_pair") or {}
    for pair in sorted(set(bp) | set(np_)):
        bn = float((bp.get(pair) or {}).get("net_pnl_usd") or 0.0)
        nn = float((np_.get(pair) or {}).get("net_pnl_usd") or 0.0)
        bf = int((bp.get(pair) or {}).get("fills") or 0)
        nf = int((np_.get(pair) or {}).get("fills") or 0)
        lines.append(f"| {pair} | {bn:.2f} | {nn:.2f} | {nn - bn:+.2f} | {bf} | {nf} |")

    if new_sl is not None:
        lines += [
            "",
            "## Stop-loss sweep (new pack)",
            "",
            f"- `sl_off` dual_pass={new.get('dual_pass')}; "
            f"holdout ll {_fmt_nd(new['scores']['holdout']['live_like'])}",
            f"- `sl_vol_base_1pct` (params.stop_loss=risk_stop_frac=0.01; sim has no "
            f"rv_ratio vol scale) dual_pass={new_sl.get('dual_pass')}; "
            f"holdout ll {_fmt_nd(new_sl['scores']['holdout']['live_like'])}",
        ]

    lines += [
        "",
        "## Notes",
        "",
        "- `poc_or_lvn` already wired in `strategy/profile.py` / `prepare_fut_pair` "
        "(POC → LVN); OFIF gap preference is live-engine placement helper; sim "
        "profile path matches POC-then-LVN.",
        "- No live services restarted; research artifact only.",
        "",
        f"Artifact: `{OUT_JSON.relative_to(ROOT)}`",
        "",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--skip-sl-sweep",
        action="store_true",
        help="Skip stop_loss=0.01 cell on new pack",
    )
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    symbols = tuple(DEFAULT_LIVE_PF)
    for s in symbols:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy

    # BTC mid for scaled profile bins (median of XBT if present).
    btc_mid = 1.0
    if "PF_XBTUSD" in symbols:
        bars, _ = load_pf_dense_bars("PF_XBTUSD", start=TRAIN_START, end=HOLDOUT_END)
        if len(bars):
            btc_mid = float(np.nanmedian(bars.close))

    cache = StateCache(btc_mid=btc_mid)

    baseline = score_cell(
        cache, symbols, prev_live_params(), label="baseline_prev_live", family="baseline"
    )
    new_cell = score_cell(
        cache, symbols, new_retune_params(), label="new_retune_240m", family="candidate"
    )
    apply_gates(new_cell, baseline["scores"])

    new_sl = None
    if not args.skip_sl_sweep:
        risk = float(new_retune_params().risk_stop_frac or 0.01)
        new_sl = score_cell(
            cache,
            symbols,
            new_retune_params(stop_loss=risk),
            label="new_retune_240m_sl_vol_base",
            family="sl_sweep",
        )
        apply_gates(new_sl, baseline["scores"])

    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "train": f"{TRAIN_START}→{TRAIN_END}",
        "holdout": f"{TRAIN_END}→{HOLDOUT_END}",
        "symbols": list(symbols),
        "fill_profiles": list(FILL_PROFILES),
        "substrate": "entry_pack_flow_off_mindepth_0.012",
        "baseline_horizon_m": 30,
        "new_horizon_m": 240,
        "baseline": baseline,
        "new_sl_off": new_cell,
        "new_sl_vol": new_sl,
        "note": (
            "Baseline = previous live exits (+12/−6, min_gross=8, lvn, horizon 30m) "
            "on entry-pack substrate. New = +20/−10, min_gross=18, poc_or_lvn, "
            "horizon 240m. Fill profiles calibrated+live_like."
        ),
    }
    payload["verdict"] = _verdict(payload)

    OUT_JSON.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    write_md(payload)

    v = payload["verdict"]
    print(
        f"\n=== VERDICT holdout={v['holdout_verdict']} dual_pass={v['dual_pass']} "
        f"ll_Δ={v['holdout_live_like_delta_net']:+.2f} "
        f"cal_Δ={v['holdout_calibrated_delta_net']:+.2f} ===",
        flush=True,
    )
    print(f"wrote {OUT_JSON}", flush=True)
    print(f"wrote {OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
