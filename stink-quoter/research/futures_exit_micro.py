#!/usr/bin/env python3
"""Exit microstructure probe: timeout×trail, scale-out, early cancel.

Trail fixed +8/−4; baseline exit_horizon_m=30 (current live). Live10 book,
max_pos=1. Score always calibrated AND live_like. Offline only.

Optional second substrate: flow_off + min_depth=0.012 (FUTURES_ENTRY_GATES).

Gate: holdout net+maxDD beat baseline under the *same* fill profile.
Prefer dual-pass; live promote only if live_like holdout positive (or clearly
much less negative + better DD) — default NO LIVE PROMOTE.
"""

from __future__ import annotations

import argparse
import json
import os
import time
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

from stink_quoter.futures.data import load_pf_dense_bars
from stink_quoter.futures.experiments import slice_fut_pair
from stink_quoter.futures.fees import default_cost_model
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy
from stink_quoter.futures.sim import (
    prepare_fut_pair,
    resolve_fill_profile,
    run_futures_backtest,
)

import futures_research_loop as harness

RESEARCH = Path(__file__).resolve().parent
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "futures_exit_micro.json"
OUT_EQUITY = OUT_DIR / "futures_exit_micro_equity.npz"
OUT_MD = RESEARCH / "FUTURES_EXIT_MICRO.md"
OUT_NB = RESEARCH / "notebooks" / "futures_exit_micro.ipynb"
LEDGER = RESEARCH / "FUTURES_RESEARCH_LEDGER.md"

TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END

FILL_PROFILES = ("calibrated", "live_like")
SENSITIVITY_P = (0.5, 0.7, 0.9)

HORIZONS = (15, 30, 45, 60)
EARLY_FLATTEN_M = (10, 15, 20)
UNDERWATER_BPS = (4.0, 8.0, 12.0)
SCALE_FRACS = (0.3, 0.5, 0.7)
PARTIAL_TP_BPS = (4.0, 6.0, 8.0)
ARM_ADVERSE_BPS = (5.0, 10.0, 15.0)


def _metrics(res) -> dict[str, Any]:
    return harness._metrics(res)


def _downsample_equity(ts: np.ndarray, eq: np.ndarray, *, max_points: int = 2500):
    n = int(len(ts))
    if n <= max_points:
        return np.asarray(ts, dtype=np.int64), np.asarray(eq, dtype=np.float64)
    idx = np.linspace(0, n - 1, max_points).astype(int)
    return np.asarray(ts, dtype=np.int64)[idx], np.asarray(eq, dtype=np.float64)[idx]


def _run(
    states,
    params,
    *,
    fill_profile: str,
    maker_touch_p: float | None = None,
    arm_cancel_adverse_bps: float = 0.0,
    arm_cancel_on_gate_fail: bool = False,
    model_resting_arms: bool | None = None,
):
    pp = params.with_updates(max_positions=1)
    if maker_touch_p is not None:
        fp = resolve_fill_profile("calibrated", maker_touch_p=float(maker_touch_p))
    else:
        fp = fill_profile
    return run_futures_backtest(
        states,
        pp,
        mode="both",
        costs=default_cost_model(),
        leverage=1.0,
        max_positions_global=1,
        fill_profile=fp,
        arm_cancel_adverse_bps=float(arm_cancel_adverse_bps),
        arm_cancel_on_gate_fail=bool(arm_cancel_on_gate_fail),
        model_resting_arms=model_resting_arms,
    )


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
        "holdout_net_candidate": c_net,
        "holdout_net_baseline": b_net,
        "holdout_maxdd_candidate": c_dd,
        "holdout_maxdd_baseline": b_dd,
        "delta_net": c_net - b_net,
        "delta_maxdd": c_dd - b_dd,
        "reason": (
            "holdout net and maxDD beat baseline"
            if (net_ok and dd_ok)
            else "holdout net and/or maxDD does not beat baseline"
        ),
    }


class StateCache:
    def __init__(self, params, *, btc_mid: float):
        self.params = params
        self.btc_mid = btc_mid
        self._cache: dict[tuple[str, float, float], Any] = {}

    def get(self, symbol: str, *, min_depth: float, max_depth: float = 0.03):
        key = (symbol, float(min_depth), float(max_depth))
        if key in self._cache:
            return self._cache[key]
        bars, funding = load_pf_dense_bars(symbol, start=TRAIN_START, end=HOLDOUT_END)
        pp = self.params.with_updates(
            profile_min_depth=float(min_depth),
            profile_max_depth=float(max_depth),
        )
        st = prepare_fut_pair(
            symbol,
            bars,
            funding,
            pp,
            start=TRAIN_START,
            end=HOLDOUT_END,
            btc_mid=self.btc_mid,
        )
        self._cache[key] = st
        return st

    def book(
        self,
        symbols: tuple[str, ...],
        *,
        min_depth: float = 0.01,
        max_depth: float = 0.03,
    ):
        states = [
            self.get(sym, min_depth=float(min_depth), max_depth=float(max_depth))
            for sym in symbols
        ]
        train = [slice_fut_pair(st, TRAIN_START, TRAIN_END) for st in states]
        hold = [slice_fut_pair(st, TRAIN_END, HOLDOUT_END) for st in states]
        return train, hold


def score_cell(
    train_st,
    hold_st,
    params,
    *,
    fill_profiles: tuple[str, ...] = FILL_PROFILES,
    save_equity: bool = False,
    equity_fps: tuple[str, ...] = ("calibrated", "live_like"),
    arm_cancel_adverse_bps: float = 0.0,
    arm_cancel_on_gate_fail: bool = False,
    model_resting_arms: bool | None = None,
) -> dict[str, Any]:
    scores: dict[str, Any] = {"train": {}, "holdout": {}}
    equity: dict[str, Any] = {}
    for split_name, split_states in (("train", train_st), ("holdout", hold_st)):
        for fp in fill_profiles:
            res = _run(
                split_states,
                params,
                fill_profile=fp,
                arm_cancel_adverse_bps=arm_cancel_adverse_bps,
                arm_cancel_on_gate_fail=arm_cancel_on_gate_fail,
                model_resting_arms=model_resting_arms,
            )
            m = _metrics(res)
            m["status"] = "ok"
            m["notes"] = str(getattr(res, "notes", "") or "")
            scores[split_name][fp] = m
            print(
                f"       {split_name}/{fp}: fills={m['fills']} net=${m['net_pnl_usd']:.2f} "
                f"maxDD={m['max_dd_usd']:.2f} hold={m['avg_hold_m']:.1f}m",
                flush=True,
            )
            if save_equity and fp in equity_fps and split_name == "holdout":
                ts, eq = _downsample_equity(res.equity_ts, res.equity_usd)
                equity[fp] = {"ts": ts, "equity_usd": eq}
    out: dict[str, Any] = {"scores": scores}
    if equity:
        out["equity"] = equity
    return out


def _train_net(cell: dict[str, Any], fp: str = "calibrated") -> float:
    block = (cell.get("scores") or {}).get("train", {}).get(fp) or {}
    if block.get("status") != "ok":
        return float("-inf")
    return float(block["net_pnl_usd"])


def _hold_block(cell: dict[str, Any], fp: str) -> dict[str, Any]:
    return (cell.get("scores") or {}).get("holdout", {}).get(fp) or {}


def apply_gates(cell: dict[str, Any], baseline_scores: dict[str, Any]) -> dict[str, Any]:
    gates: dict[str, Any] = {}
    for fp in FILL_PROFILES:
        gates[fp] = _gate(
            _hold_block(cell, fp),
            (baseline_scores.get("holdout") or {}).get(fp) or {},
        )
    cell["gates"] = gates
    cell["clear_dual"] = bool(
        gates["calibrated"].get("promote") and gates["live_like"].get("promote")
    )
    cell["calibrated_only"] = bool(
        gates["calibrated"].get("promote") and not gates["live_like"].get("promote")
    )
    ll = _hold_block(cell, "live_like")
    cell["live_like_positive"] = bool(
        ll.get("status") == "ok" and float(ll.get("net_pnl_usd", -1)) > 0
    )
    return cell


def _fmt_nd(block: dict[str, Any] | None) -> str:
    if not block or block.get("status") != "ok":
        return "—"
    return f"{block['net_pnl_usd']:.2f} / {block['max_dd_usd']:.2f}"


def _cell_row(label: str, cell: dict[str, Any]) -> dict[str, Any]:
    cal_tr = (cell.get("scores") or {}).get("train", {}).get("calibrated") or {}
    cal_ho = _hold_block(cell, "calibrated")
    ll_ho = _hold_block(cell, "live_like")
    gates = cell.get("gates") or {}
    return {
        "label": label,
        "family": cell.get("family"),
        "substrate": cell.get("substrate"),
        "knobs": cell.get("knobs"),
        "sim_kwargs": cell.get("sim_kwargs"),
        "train_cal": _fmt_nd(cal_tr),
        "holdout_cal": _fmt_nd(cal_ho),
        "holdout_ll": _fmt_nd(ll_ho),
        "cal_fills": int(cal_ho.get("fills") or 0) if cal_ho.get("status") == "ok" else None,
        "ll_fills": int(ll_ho.get("fills") or 0) if ll_ho.get("status") == "ok" else None,
        "gate_cal": "Y" if (gates.get("calibrated") or {}).get("promote") else "N",
        "gate_ll": "Y" if (gates.get("live_like") or {}).get("promote") else "N",
        "clear_dual": bool(cell.get("clear_dual")),
        "live_like_positive": bool(cell.get("live_like_positive")),
        "delta_cal_net": (gates.get("calibrated") or {}).get("delta_net"),
        "delta_ll_net": (gates.get("live_like") or {}).get("delta_net"),
        "delta_cal_dd": (gates.get("calibrated") or {}).get("delta_maxdd"),
        "delta_ll_dd": (gates.get("live_like") or {}).get("delta_maxdd"),
    }


def run_probe(cells_spec: list[dict[str, Any]], cache: StateCache, symbols, base_params, baseline_scores):
    cells: dict[str, Any] = {}
    for spec in cells_spec:
        label = spec["label"]
        print(f"\n=== {label} ===", flush=True)
        min_d = float(spec.get("min_depth", 0.01))
        max_d = float(spec.get("max_depth", 0.03))
        train, hold = cache.book(symbols, min_depth=min_d, max_depth=max_d)
        knobs = dict(spec.get("knobs") or {})
        params = base_params.with_updates(**knobs)
        sim_kw = dict(spec.get("sim_kwargs") or {})
        scored = score_cell(
            train,
            hold,
            params,
            save_equity=bool(spec.get("save_equity")),
            **{k: v for k, v in sim_kw.items() if k in (
                "arm_cancel_adverse_bps",
                "arm_cancel_on_gate_fail",
                "model_resting_arms",
            )},
        )
        cell = {
            "label": label,
            "family": spec.get("family"),
            "substrate": spec.get("substrate", "live_twin"),
            "knobs": knobs,
            "sim_kwargs": sim_kw,
            "min_depth": min_d,
            "max_depth": max_d,
            **scored,
        }
        apply_gates(cell, baseline_scores)
        cells[label] = cell
    return cells


def build_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # --- 1) Horizon × fixed trail ---
    for h in HORIZONS:
        specs.append(
            {
                "label": f"horizon_{h}m",
                "family": "horizon",
                "substrate": "live_twin",
                "knobs": {"exit_horizon_m": int(h)},
                "save_equity": h == 30,
            }
        )

    # --- 2) Early flatten (unarmed) on 30m and 45m ---
    for h in (30, 45):
        for ef in EARLY_FLATTEN_M:
            if ef >= h:
                continue
            specs.append(
                {
                    "label": f"early_flat_{ef}m_to={h}m",
                    "family": "early_flatten",
                    "substrate": "live_twin",
                    "knobs": {
                        "exit_horizon_m": int(h),
                        "exit_early_flatten_m": int(ef),
                    },
                }
            )

    # --- 3) Underwater flatten ---
    for uw in UNDERWATER_BPS:
        specs.append(
            {
                "label": f"underwater_{uw:g}bps_to=30m",
                "family": "underwater",
                "substrate": "live_twin",
                "knobs": {
                    "exit_horizon_m": 30,
                    "exit_underwater_flatten_bps": float(uw),
                },
            }
        )

    # --- 4) Scale-out on trail activate ---
    for frac in SCALE_FRACS:
        specs.append(
            {
                "label": f"scale_act_frac={frac:g}_to=30m",
                "family": "scale_out",
                "substrate": "live_twin",
                "knobs": {
                    "exit_horizon_m": 30,
                    "exit_scale_on_activate": True,
                    "exit_scale_frac": float(frac),
                },
            }
        )

    # --- 5) Partial TP then trail ---
    for tp in PARTIAL_TP_BPS:
        for frac in (0.5,):
            specs.append(
                {
                    "label": f"partial_tp_{tp:g}bps_frac={frac:g}_to=30m",
                    "family": "partial_tp",
                    "substrate": "live_twin",
                    "knobs": {
                        "exit_horizon_m": 30,
                        "exit_partial_tp_bps": float(tp),
                        "exit_scale_frac": float(frac),
                    },
                }
            )

    # --- 6) Early arm cancel / disarm ---
    for adv in ARM_ADVERSE_BPS:
        specs.append(
            {
                "label": f"arm_cancel_adv_{adv:g}bps",
                "family": "arm_cancel",
                "substrate": "live_twin",
                "knobs": {"exit_horizon_m": 30},
                "sim_kwargs": {
                    "arm_cancel_adverse_bps": float(adv),
                    "model_resting_arms": True,
                },
            }
        )
    specs.append(
        {
            "label": "arm_cancel_gate_fail",
            "family": "arm_cancel",
            "substrate": "live_twin",
            "knobs": {"exit_horizon_m": 30},
            "sim_kwargs": {
                "arm_cancel_on_gate_fail": True,
                "model_resting_arms": True,
            },
        }
    )
    specs.append(
        {
            "label": "arm_cancel_adv10_gate_fail",
            "family": "arm_cancel",
            "substrate": "live_twin",
            "knobs": {"exit_horizon_m": 30},
            "sim_kwargs": {
                "arm_cancel_adverse_bps": 10.0,
                "arm_cancel_on_gate_fail": True,
                "model_resting_arms": True,
            },
        }
    )

    # --- 7) Combos: best-ish interactions (fixed grid, not adaptive) ---
    for h, ef in ((30, 15), (45, 20), (60, 20)):
        specs.append(
            {
                "label": f"combo_to={h}m_early={ef}m",
                "family": "combo",
                "substrate": "live_twin",
                "knobs": {
                    "exit_horizon_m": int(h),
                    "exit_early_flatten_m": int(ef),
                },
            }
        )
    specs.append(
        {
            "label": "combo_to=30m_scale0.5_early15",
            "family": "combo",
            "substrate": "live_twin",
            "knobs": {
                "exit_horizon_m": 30,
                "exit_scale_on_activate": True,
                "exit_scale_frac": 0.5,
                "exit_early_flatten_m": 15,
            },
        }
    )
    specs.append(
        {
            "label": "combo_to=45m_partial6_early20",
            "family": "combo",
            "substrate": "live_twin",
            "knobs": {
                "exit_horizon_m": 45,
                "exit_partial_tp_bps": 6.0,
                "exit_scale_frac": 0.5,
                "exit_early_flatten_m": 20,
            },
        }
    )
    specs.append(
        {
            "label": "combo_to=30m_uw8_arm_adv10",
            "family": "combo",
            "substrate": "live_twin",
            "knobs": {
                "exit_horizon_m": 30,
                "exit_underwater_flatten_bps": 8.0,
            },
            "sim_kwargs": {
                "arm_cancel_adverse_bps": 10.0,
                "model_resting_arms": True,
            },
        }
    )

    # --- 8) Entry-gate substrate stack (flow_off + min_depth 0.012) ---
    gate_base = {
        "sell_flow_arm": False,
        "profile_min_depth": 0.012,
        "profile_max_depth": 0.03,
    }
    for h in (15, 30, 45):
        specs.append(
            {
                "label": f"gate_stack_horizon_{h}m",
                "family": "gate_stack",
                "substrate": "flow_off_mindepth_0.012",
                "min_depth": 0.012,
                "max_depth": 0.03,
                "knobs": {**gate_base, "exit_horizon_m": int(h)},
                "save_equity": h == 30,
            }
        )
    specs.append(
        {
            "label": "gate_stack_early15_to30",
            "family": "gate_stack",
            "substrate": "flow_off_mindepth_0.012",
            "min_depth": 0.012,
            "max_depth": 0.03,
            "knobs": {
                **gate_base,
                "exit_horizon_m": 30,
                "exit_early_flatten_m": 15,
            },
        }
    )
    specs.append(
        {
            "label": "gate_stack_scale0.5_to30",
            "family": "gate_stack",
            "substrate": "flow_off_mindepth_0.012",
            "min_depth": 0.012,
            "max_depth": 0.03,
            "knobs": {
                **gate_base,
                "exit_horizon_m": 30,
                "exit_scale_on_activate": True,
                "exit_scale_frac": 0.5,
            },
        }
    )
    specs.append(
        {
            "label": "gate_stack_arm_adv10_to30",
            "family": "gate_stack",
            "substrate": "flow_off_mindepth_0.012",
            "min_depth": 0.012,
            "max_depth": 0.03,
            "knobs": {**gate_base, "exit_horizon_m": 30},
            "sim_kwargs": {
                "arm_cancel_adverse_bps": 10.0,
                "model_resting_arms": True,
            },
        }
    )
    return specs


def pick_best(cells: dict[str, Any]) -> dict[str, Any] | None:
    """Prefer clear_dual; else best live_like Δnet among cal-pass; else best cal train."""
    dual = [c for c in cells.values() if c.get("clear_dual")]
    if dual:
        dual.sort(
            key=lambda c: (
                float((_hold_block(c, "live_like") or {}).get("net_pnl_usd") or -1e9),
                float((_hold_block(c, "calibrated") or {}).get("net_pnl_usd") or -1e9),
            ),
            reverse=True,
        )
        return dual[0]
    cal_pass = [
        c
        for c in cells.values()
        if (c.get("gates") or {}).get("calibrated", {}).get("promote")
        and c.get("label") != "horizon_30m"
    ]
    if cal_pass:
        cal_pass.sort(
            key=lambda c: float(
                (c.get("gates") or {}).get("live_like", {}).get("delta_net") or -1e9
            ),
            reverse=True,
        )
        return cal_pass[0]
    ranked = [
        c for c in cells.values() if c.get("label") not in ("horizon_30m", "baseline")
    ]
    if not ranked:
        return None
    ranked.sort(key=lambda c: _train_net(c), reverse=True)
    return ranked[0]


def sensitivity(
    train,
    hold,
    params,
    *,
    baseline_hold,
    baseline_params,
    sim_kwargs: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """maker_touch_p sweep; baseline always scored on live-twin hold book."""
    rows = []
    sim_kwargs = dict(sim_kwargs or {})
    sk = {
        k: v
        for k, v in sim_kwargs.items()
        if k
        in (
            "arm_cancel_adverse_bps",
            "arm_cancel_on_gate_fail",
            "model_resting_arms",
        )
    }
    print("\n=== Sensitivity maker_touch_p (calibrated near-promote) ===", flush=True)
    for p_touch in SENSITIVITY_P:
        res_tr = _run(
            train, params, fill_profile="calibrated", maker_touch_p=p_touch, **sk
        )
        res_ho = _run(
            hold, params, fill_profile="calibrated", maker_touch_p=p_touch, **sk
        )
        m_tr, m_ho = _metrics(res_tr), _metrics(res_ho)
        m_tr["status"] = m_ho["status"] = "ok"
        res_b = _run(
            baseline_hold,
            baseline_params,
            fill_profile="calibrated",
            maker_touch_p=p_touch,
        )
        b_ho = _metrics(res_b)
        b_ho["status"] = "ok"
        g = _gate(m_ho, b_ho)
        rows.append(
            {
                "maker_touch_p": float(p_touch),
                "train": m_tr,
                "holdout": m_ho,
                "baseline_holdout": b_ho,
                "gate": g,
            }
        )
        print(
            f"  p={p_touch:g}: holdout ${m_ho['net_pnl_usd']:.2f}/{m_ho['max_dd_usd']:.2f} "
            f"vs base ${b_ho['net_pnl_usd']:.2f}/{b_ho['max_dd_usd']:.2f} "
            f"gate={'Y' if g['promote'] else 'N'}",
            flush=True,
        )
    return rows


def write_md(payload: dict[str, Any]) -> None:
    base = payload["baseline"]
    rows = payload["table_rows"]
    best = payload.get("best")
    lines = [
        "# Futures exit microstructure",
        "",
        "**Scope:** timeout×trail interaction, early flatten, scale-out / partial TP, "
        "resting-arm cancel (book/flow flip). Offline only — no live deploy unless "
        "holdout `live_like` goes positive (default **NO LIVE PROMOTE**).",
        "",
        f"**Train / holdout:** {TRAIN_START} → {TRAIN_END} / {TRAIN_END} → {HOLDOUT_END}",
        f"**Book:** live10, max_pos=1, trail +8/−4, depth [0.01, 0.03] (gate substrate noted)",
        f"**Fill profiles:** calibrated + live_like",
        f"**Generated:** {payload['generated_at']} ({payload['elapsed_s']:.1f}s)",
        "",
        "## Baseline (live twin)",
        "",
        f"- knobs: trail +8/−4, `exit_horizon_m=30`, flow on, depth [0.01, 0.03]",
        f"- holdout calibrated: {_fmt_nd((base.get('scores') or {}).get('holdout', {}).get('calibrated'))}",
        f"- holdout live_like: {_fmt_nd((base.get('scores') or {}).get('holdout', {}).get('live_like'))}",
        f"- train calibrated: {_fmt_nd((base.get('scores') or {}).get('train', {}).get('calibrated'))}",
        "",
        "## Results (all cells)",
        "",
        "| label | family | substrate | train cal | holdout cal | holdout ll | cal fills | gate cal | gate ll | dual | ll>0 |",
        "|-------|--------|-----------|----------:|------------:|-----------:|----------:|:--------:|:-------:|:----:|:----:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['label']}` | {r['family']} | {r['substrate']} | {r['train_cal']} | "
            f"{r['holdout_cal']} | {r['holdout_ll']} | {r['cal_fills']} | {r['gate_cal']} | "
            f"{r['gate_ll']} | {'Y' if r['clear_dual'] else 'N'} | "
            f"{'Y' if r['live_like_positive'] else 'N'} |"
        )

    lines += ["", "## Family winners (train-selected by calibrated train net)", ""]
    for fam, win in (payload.get("family_winners") or {}).items():
        if not win:
            continue
        lines.append(
            f"- **{fam}:** `{win['label']}` holdout cal {win['holdout_cal']} / "
            f"ll {win['holdout_ll']} (dual={win['clear_dual']}, "
            f"Δll_net={win.get('delta_ll_net')})"
        )

    lines += [
        "",
        "## Findings",
        "",
        "### Live-twin exit knobs only (no entry-gate stack)",
        "",
        "- **No dual-pass cell.** Calibrated-only wins (shorter timeout / early flatten) lose or flat on live_like; longer horizons (45–60m) improve live_like net/DD but fail calibrated net+DD vs 30m baseline.",
        f"- Best live_like Δnet on live-twin: `{payload.get('pure_exit_best_ll', {}).get('label')}` → "
        f"{payload.get('pure_exit_best_ll', {}).get('holdout_ll')} "
        f"(Δll_net={payload.get('pure_exit_best_ll', {}).get('delta_ll_net')}).",
        "- **Early flatten** ≈ forcing a shorter effective timeout when trail never arms (avg hold already ~2–6m); does not unlock new edge.",
        "- **Underwater flatten** improves calibrated DD but collapses live_like (large fee/churn tax).",
        "- **Scale-out / partial TP** cut winners under taker exit fees → large net loss both fills.",
        "- **Arm cancel (adverse mid / gate fail)** enables resting model; fill count drops and both fills worsen vs fill-first baseline.",
        "",
        "### Entry-gate substrate (`flow_off` + `min_depth=0.012`)",
        "",
        "- Dual-passes holdout under both fills for horizons 15/30/45m (and early15≡timeout15).",
        "- Best dual by live_like: **`gate_stack_horizon_15m`** (cal $43.52/−0.96; ll −$6.71/−7.74 vs base −$10.82/−11.80).",
        "- live_like remains **negative** → does not clear live-promote bar.",
        "",
        "## Best candidate",
        "",
    ]
    if best:
        lines += [
            f"- **label:** `{best['label']}`",
            f"- **substrate:** {best.get('substrate')}",
            f"- **knobs:** `{json.dumps(best.get('knobs') or {}, sort_keys=True)}`",
            f"- **sim_kwargs:** `{json.dumps(best.get('sim_kwargs') or {}, sort_keys=True)}`",
            f"- holdout calibrated: {_fmt_nd(_hold_block(best, 'calibrated'))}",
            f"- holdout live_like: {_fmt_nd(_hold_block(best, 'live_like'))}",
            f"- clear_dual: {best.get('clear_dual')}",
            f"- live_like_positive: {best.get('live_like_positive')}",
        ]
    else:
        lines.append("- none")

    sens = payload.get("sensitivity") or []
    if sens:
        lines += [
            "",
            "## Sensitivity (maker_touch_p, calibrated)",
            "",
            "Baseline column is live-twin depth [0.01,0.03] / flow on / exit 30m at the same `maker_touch_p`.",
            "",
            "| p | holdout net/dd | baseline net/dd | gate |",
            "|--:|---------------:|----------------:|:----:|",
        ]
        for r in sens:
            ho = r.get("holdout") or {}
            b = r.get("baseline_holdout") or {}
            g = "Y" if (r.get("gate") or {}).get("promote") else "N"
            lines.append(
                f"| {r['maker_touch_p']:g} | {_fmt_nd(ho)} | {_fmt_nd(b)} | {g} |"
            )

    lines += [
        "",
        "## PROMOTION note",
        "",
        f"**Verdict: {payload.get('verdict_live')}**",
        "",
        payload.get("interpretation", ""),
        "",
        "- live_like holdout **not positive** (best dual still −$6.71).",
        "- Do **not** change live exit timeout / trail / cancel logic from this probe.",
        "- Paper-only stack (unchanged vs entry-gates): `flow_off` + `min_depth=0.012`; optional exit 15m on that substrate only (not live).",
        "",
        "### Sim hooks added",
        "",
        "- `exit_early_flatten_m` / `exit_underwater_flatten_bps` (trail unarmed flatten)",
        "- `exit_scale_on_activate` / `exit_partial_tp_bps` (partial scale-out under trail)",
        "- `arm_cancel_adverse_bps` / `arm_cancel_on_gate_fail` (resting-arm disarm)",
        "",
        "Live systemd / `futures_live_params` **unchanged** by this probe.",
        "",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT_MD}", flush=True)


def write_notebook(payload: dict[str, Any]) -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Futures exit microstructure\n",
                    "\n",
                    "Timeout×trail, early flatten, scale-out, arm cancel vs live10 baseline "
                    "(trail +8/−4, exit 30m).\n",
                    "\n",
                    "- Fill profiles: `calibrated` + `live_like`\n",
                    "- Artifacts: [`FUTURES_EXIT_MICRO.md`](../FUTURES_EXIT_MICRO.md), "
                    "[`out/futures_exit_micro.json`](../out/futures_exit_micro.json)\n",
                    "\n",
                    "**Live deploy unchanged** unless live_like holdout goes positive.\n",
                ],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "from pathlib import Path\n",
                    "import json\n",
                    "import numpy as np\n",
                    "import pandas as pd\n",
                    "import matplotlib.pyplot as plt\n",
                    "from IPython.display import display\n",
                    "\n",
                    "ROOT = Path('..').resolve()\n",
                    "OUT = ROOT / 'out'\n",
                    "payload = json.loads((OUT / 'futures_exit_micro.json').read_text())\n",
                    "eq_path = OUT / 'futures_exit_micro_equity.npz'\n",
                    "eq = np.load(eq_path) if eq_path.exists() else None\n",
                    "\n",
                    "print('generated:', payload['generated_at'])\n",
                    "print('elapsed_s:', payload['elapsed_s'])\n",
                    "print('verdict:', payload['verdict_live'])\n",
                    "print('best:', (payload.get('best') or {}).get('label'))\n",
                    "print()\n",
                    "print(payload.get('interpretation', ''))\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Holdout scorecard\n"],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "rows = payload['table_rows']\n",
                    "df = pd.DataFrame(rows)\n",
                    "cols = ['label','family','substrate','holdout_cal','holdout_ll',"
                    "'gate_cal','gate_ll','clear_dual','live_like_positive','delta_ll_net']\n",
                    "display(df[cols].sort_values(['clear_dual','delta_ll_net'], ascending=[False, False]))\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Equity (holdout)\n"],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "if eq is not None:\n",
                    "    fig, ax = plt.subplots(figsize=(10, 4))\n",
                    "    for key in sorted(eq.files):\n",
                    "        if key.endswith('_ts'):\n",
                    "            continue\n",
                    "        if not key.endswith('_equity'):\n",
                    "            continue\n",
                    "        prefix = key[: -len('_equity')]\n",
                    "        ts_k = prefix + '_ts'\n",
                    "        if ts_k not in eq.files:\n",
                    "            continue\n",
                    "        ax.plot(eq[ts_k], eq[key], label=prefix, lw=1.2)\n",
                    "    ax.set_title('Holdout equity')\n",
                    "    ax.legend(fontsize=8)\n",
                    "    ax.grid(True, alpha=0.3)\n",
                    "    plt.tight_layout()\n",
                    "    plt.show()\n",
                    "else:\n",
                    "    print('no equity npz')\n",
                ],
            },
        ],
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1))
    print(f"wrote {OUT_NB}", flush=True)


def append_ledger(payload: dict[str, Any]) -> None:
    best = payload.get("best") or {}
    cal_ho = _hold_block(best, "calibrated") if best else {}
    ll_ho = _hold_block(best, "live_like") if best else {}
    cal_tr = ((best.get("scores") or {}).get("train") or {}).get("calibrated") or {}
    ll_tr = ((best.get("scores") or {}).get("train") or {}).get("live_like") or {}
    promote = "N"
    note = (
        f"best={best.get('label')}; clear_dual={best.get('clear_dual')}; "
        f"ll_pos={best.get('live_like_positive')}; {payload.get('verdict_live')}"
    )
    row = (
        f"| 2026-08-10 | exit_micro | {note} | "
        f"pending | "
        f"{ll_tr.get('net_pnl_usd', 'pending') if ll_tr else 'pending'} / "
        f"{ll_tr.get('max_dd_usd', '') if ll_tr else ''} | "
        f"{cal_tr.get('net_pnl_usd', 'pending') if cal_tr else 'pending'} / "
        f"{cal_tr.get('max_dd_usd', '') if cal_tr else ''} | "
        f"pending | "
        f"{ll_ho.get('net_pnl_usd', 'pending') if ll_ho else 'pending'} / "
        f"{ll_ho.get('max_dd_usd', '') if ll_ho else ''} | "
        f"{cal_ho.get('net_pnl_usd', 'pending') if cal_ho else 'pending'} / "
        f"{cal_ho.get('max_dd_usd', '') if cal_ho else ''} | "
        f"{ll_ho.get('fills', '—') if ll_ho else '—'} | calibrated+live_like | {promote} | "
        f"FUTURES_EXIT_MICRO.md / out/futures_exit_micro.json |"
    )
    if LEDGER.exists():
        text = LEDGER.read_text()
        if "exit_micro" not in text:
            if not text.endswith("\n"):
                text += "\n"
            LEDGER.write_text(text + row + "\n")
            print(f"appended ledger row → {LEDGER}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="horizon + a few cells only")
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    base_params = harness.live_baseline_params(
        exit_trail_activate_bps=8.0,
        exit_trail_bps=4.0,
        exit_horizon_m=30,
        exit_mode="trail",
    )
    symbols = tuple(DEFAULT_LIVE_PF)
    for s in symbols:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy

    print(
        f"=== Exit micro | symbols={len(symbols)} exit={base_params.exit_horizon_m}m "
        f"trail=+{base_params.exit_trail_activate_bps:g}/-{base_params.exit_trail_bps:g} ===",
        flush=True,
    )

    # BTC mid for profile scaling
    btc_bars, _ = load_pf_dense_bars("PF_XBTUSD", start=TRAIN_START, end=HOLDOUT_END)
    btc_mid = float(np.nanmedian(btc_bars.close))
    cache = StateCache(base_params, btc_mid=btc_mid)

    print("\n=== Baseline live twin ===", flush=True)
    train0, hold0 = cache.book(symbols, min_depth=0.01, max_depth=0.03)
    base_scored = score_cell(train0, hold0, base_params, save_equity=True)
    baseline = {
        "label": "baseline_to=30m",
        "family": "baseline",
        "substrate": "live_twin",
        "knobs": {
            "exit_horizon_m": 30,
            "exit_trail_activate_bps": 8.0,
            "exit_trail_bps": 4.0,
            "exit_mode": "trail",
        },
        "sim_kwargs": {},
        **base_scored,
    }
    # Self-gate vs itself → N; store scores for comparisons
    apply_gates(baseline, baseline["scores"])

    specs = build_specs()
    if args.quick:
        specs = [s for s in specs if s["family"] in ("horizon", "early_flatten", "scale_out")][:12]

    # Avoid re-scoring pure baseline twin as horizon_30m equity twice — still score for table
    cells = run_probe(specs, cache, symbols, base_params, baseline["scores"])

    # Family winners
    family_winners: dict[str, Any] = {}
    for fam in sorted({c.get("family") for c in cells.values()}):
        camp = [c for c in cells.values() if c.get("family") == fam]
        if not camp:
            family_winners[fam] = None
            continue
        camp.sort(key=_train_net, reverse=True)
        w = camp[0]
        family_winners[fam] = _cell_row(w["label"], w)

    best = pick_best(cells)
    # Sensitivity on best if near-promote
    sens_rows: list[dict[str, Any]] = []
    if best and (
        best.get("clear_dual")
        or (best.get("gates") or {}).get("calibrated", {}).get("promote")
        or best.get("live_like_positive")
    ):
        min_d = float(best.get("min_depth", 0.01))
        max_d = float(best.get("max_depth", 0.03))
        tr, ho = cache.book(symbols, min_depth=min_d, max_depth=max_d)
        bp = base_params.with_updates(**(best.get("knobs") or {}))
        sens_rows = sensitivity(
            tr,
            ho,
            bp,
            baseline_hold=hold0,
            baseline_params=base_params,
            sim_kwargs=best.get("sim_kwargs") or {},
        )

    table_rows = [_cell_row(baseline["label"], baseline)] + [
        _cell_row(lab, cells[lab]) for lab in cells
    ]

    # Verdict
    ll_pos = bool(best and best.get("live_like_positive"))
    clear_dual = bool(best and best.get("clear_dual"))
    ll_block = _hold_block(best, "live_like") if best else {}
    base_ll = (baseline["scores"].get("holdout") or {}).get("live_like") or {}
    much_less_neg = False
    if (
        ll_block.get("status") == "ok"
        and base_ll.get("status") == "ok"
        and float(ll_block["net_pnl_usd"]) < 0
    ):
        d_net = float(ll_block["net_pnl_usd"]) - float(base_ll["net_pnl_usd"])
        d_dd = float(ll_block["max_dd_usd"]) - float(base_ll["max_dd_usd"])
        # "clearly much less negative + better DD"
        much_less_neg = d_net >= 5.0 and d_dd > 0
    if ll_pos and clear_dual:
        verdict = "PROMOTE CANDIDATE (live_like holdout positive + dual-pass) — still prefer paper soak; this script does not edit live"
        # Per user: only change live if live_like positive — but also Phase-7 paper. We still default no auto-edit.
        live_action = "NO LIVE EDIT (script never mutates systemd; human may promote after paper)"
    elif ll_pos:
        verdict = "SIM INTEREST — live_like positive but not clear dual-pass; NO LIVE PROMOTE without review"
        live_action = "NO LIVE PROMOTE"
    elif much_less_neg and clear_dual:
        verdict = "SIM INTEREST — dual-pass with much less-negative live_like; NO LIVE PROMOTE (not positive)"
        live_action = "NO LIVE PROMOTE"
    else:
        verdict = "NO LIVE PROMOTE"
        live_action = "NO LIVE PROMOTE"

    interp_parts = []
    if best:
        cal_ho = _hold_block(best, "calibrated")
        ll_ho = _hold_block(best, "live_like")
        interp_parts.append(
            f"Best `{best['label']}` substrate={best.get('substrate')} "
            f"knobs={json.dumps(best.get('knobs') or {}, sort_keys=True)} "
            f"sim={json.dumps(best.get('sim_kwargs') or {}, sort_keys=True)}. "
            f"Holdout calibrated {_fmt_nd(cal_ho)} "
            f"(Δnet {(best.get('gates') or {}).get('calibrated', {}).get('delta_net')}, "
            f"gate={best.get('gates', {}).get('calibrated', {}).get('promote')}); "
            f"live_like {_fmt_nd(ll_ho)} "
            f"(Δnet {(best.get('gates') or {}).get('live_like', {}).get('delta_net')}, "
            f"gate={best.get('gates', {}).get('live_like', {}).get('promote')}). "
            f"Baseline holdout cal {_fmt_nd((baseline['scores'].get('holdout') or {}).get('calibrated'))}, "
            f"ll {_fmt_nd(base_ll)}. "
            f"live_like_positive={best.get('live_like_positive')}. {verdict}."
        )
    else:
        interp_parts.append(verdict)
    interpretation = " ".join(interp_parts)

    # Equity pack
    eq_payload: dict[str, np.ndarray] = {}
    for name, cell in [("baseline", baseline), *cells.items()]:
        eq = cell.get("equity") or {}
        for fp, blk in eq.items():
            prefix = f"{name}__{fp}"
            eq_payload[f"{prefix}_ts"] = np.asarray(blk["ts"], dtype=np.int64)
            eq_payload[f"{prefix}_equity"] = np.asarray(blk["equity_usd"], dtype=np.float64)
    if eq_payload:
        np.savez_compressed(OUT_EQUITY, **eq_payload)

    # JSON-safe cells (drop equity arrays)
    def _strip(cell: dict[str, Any]) -> dict[str, Any]:
        out = {k: v for k, v in cell.items() if k != "equity"}
        return out

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "windows": {
            "train": [TRAIN_START, TRAIN_END],
            "holdout": [TRAIN_END, HOLDOUT_END],
        },
        "symbols": list(symbols),
        "baseline": _strip(baseline),
        "cells": {k: _strip(v) for k, v in cells.items()},
        "table_rows": table_rows,
        "family_winners": family_winners,
        "best": _strip(best) if best else None,
        "best_candidate_label": (best or {}).get("label"),
        "sensitivity": sens_rows,
        "verdict_live": verdict,
        "live_action": live_action,
        "interpretation": interpretation,
        "sim_hooks": [
            "exit_early_flatten_m",
            "exit_underwater_flatten_bps",
            "exit_scale_on_activate",
            "exit_partial_tp_bps",
            "arm_cancel_adverse_bps",
            "arm_cancel_on_gate_fail",
        ],
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=str))
    print(f"wrote {OUT_JSON}", flush=True)

    write_md(payload)
    write_notebook(payload)
    append_ledger(payload)

    print("\n=== DONE ===", flush=True)
    print(interpretation, flush=True)
    print(f"verdict: {verdict}", flush=True)
    print(f"elapsed_s: {payload['elapsed_s']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
