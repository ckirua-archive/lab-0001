#!/usr/bin/env python3
"""Entry-gate probe: depth / flow / vol under calibrated + live_like.

Trail fixed +8/−4, exit_horizon_m=30 (current live), live10 book, max_pos=1.
Offline only — does not touch live systemd / env.

Select free knobs on train; gate on holdout net+maxDD vs live baseline under
the *same* fill profile. Prefer dual-pass (calibrated AND live_like).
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
OUT_JSON = OUT_DIR / "futures_entry_gates.json"
OUT_EQUITY = OUT_DIR / "futures_entry_gates_equity.npz"
OUT_MD = RESEARCH / "FUTURES_ENTRY_GATES.md"
OUT_NB = RESEARCH / "notebooks" / "futures_entry_gates.ipynb"

TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END

FILL_PROFILES = ("calibrated", "live_like")
SENSITIVITY_P = (0.5, 0.7, 0.9)

# Tighter camps vs live [0.01, 0.03] — exclude wide max=0.04 (known DD fail).
DEPTH_MIN = (0.008, 0.01, 0.012, 0.015)
DEPTH_MAX = (0.025, 0.03)

# Flow arm
SHARE_GRID = (0.55, 0.60, 0.65)
RATIO_GRID = (1.5, 2.0, 3.0)
MIN_FLOW_VOL = (0.0, 2.0, 5.0)

# Vol / rally gates (live: vol_gate=True, rv_q=0.50, min_dd=0.008)
RV_Q_GRID = (0.40, 0.50, 0.66, 0.75)
MIN_DD_GRID = (0.005, 0.008, 0.012)


def _metrics(res) -> dict[str, Any]:
    return harness._metrics(res)


def _downsample_equity(ts: np.ndarray, eq: np.ndarray, *, max_points: int = 2500):
    n = int(len(ts))
    if n <= max_points:
        return np.asarray(ts, dtype=np.int64), np.asarray(eq, dtype=np.float64)
    idx = np.linspace(0, n - 1, max_points).astype(int)
    return np.asarray(ts, dtype=np.int64)[idx], np.asarray(eq, dtype=np.float64)[idx]


def _run(states, params, *, fill_profile: str, maker_touch_p: float | None = None):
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
    dd_ok = c_dd > b_dd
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
    """Cache FutPairState by (symbol, min_depth, max_depth, rv_quantile)."""

    def __init__(self, params, *, btc_mid: float):
        self.params = params
        self.btc_mid = btc_mid
        self._cache: dict[tuple[str, float, float, float], Any] = {}

    def get(
        self,
        symbol: str,
        *,
        min_depth: float,
        max_depth: float = 0.03,
        rv_quantile: float | None = None,
    ):
        rq = float(self.params.rv_quantile if rv_quantile is None else rv_quantile)
        key = (symbol, float(min_depth), float(max_depth), rq)
        if key in self._cache:
            return self._cache[key]
        bars, funding = load_pf_dense_bars(
            symbol, start=TRAIN_START, end=HOLDOUT_END
        )
        pp = self.params.with_updates(
            profile_min_depth=float(min_depth),
            profile_max_depth=float(max_depth),
            rv_quantile=rq,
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
        rv_quantile: float | None = None,
    ):
        states = [
            self.get(
                sym,
                min_depth=float(min_depth),
                max_depth=float(max_depth),
                rv_quantile=rv_quantile,
            )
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
    equity_fps: tuple[str, ...] = ("calibrated",),
) -> dict[str, Any]:
    scores: dict[str, Any] = {"train": {}, "holdout": {}}
    equity: dict[str, Any] = {}
    for split_name, split_states in (("train", train_st), ("holdout", hold_st)):
        for fp in fill_profiles:
            res = _run(split_states, params, fill_profile=fp)
            m = _metrics(res)
            m["status"] = "ok"
            scores[split_name][fp] = m
            print(
                f"       {split_name}/{fp}: fills={m['fills']} net=${m['net_pnl_usd']:.2f} "
                f"maxDD={m['max_dd_usd']:.2f} fees=${m['fees_usd']:.2f}",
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


def apply_gates(
    cell: dict[str, Any], baseline_scores: dict[str, Any]
) -> dict[str, Any]:
    gates: dict[str, Any] = {}
    for fp in FILL_PROFILES:
        gates[fp] = _gate(
            _hold_block(cell, fp),
            (baseline_scores.get("holdout") or {}).get(fp) or {},
        )
    cell["gates"] = gates
    cell["dual_pass"] = bool(
        gates["calibrated"].get("promote") and gates["live_like"].get("promote")
    )
    cell["calibrated_only"] = bool(
        gates["calibrated"].get("promote") and not gates["live_like"].get("promote")
    )
    return cell


def _fmt_nd(block: dict[str, Any] | None) -> str:
    if not block or block.get("status") != "ok":
        return "pending"
    return f"{block['net_pnl_usd']:.2f} / {block['max_dd_usd']:.2f}"


def _yn(ok: bool) -> str:
    return "Y" if ok else "N"


# ---------------------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------------------


def score_baseline(cache: StateCache, symbols: tuple[str, ...], params) -> dict[str, Any]:
    print("\n=== Baseline live twin (depth [0.01,0.03], flow on, exit 30m) ===", flush=True)
    train, hold = cache.book(symbols, min_depth=0.01, max_depth=0.03)
    cell = score_cell(train, hold, params, save_equity=True, equity_fps=FILL_PROFILES)
    cell.update(
        {
            "label": "baseline_live10",
            "family": "baseline",
            "pass": 0,
            "knobs": {
                "profile_min_depth": 0.01,
                "profile_max_depth": 0.03,
                "sell_flow_arm": True,
                "sell_share_5m_min": float(params.sell_share_5m_min),
                "sell_vol_ratio_min": float(params.sell_vol_ratio_min),
                "vol_gate": True,
                "rv_quantile": float(params.rv_quantile),
                "min_dd_to_arm": float(params.min_dd_to_arm),
                "exit_horizon_m": 30,
            },
            "is_baseline": True,
        }
    )
    return cell


def sweep_depth(
    cache: StateCache, symbols: tuple[str, ...], params, *, pass_id: int = 1
) -> list[dict[str, Any]]:
    print("\n=== Pass1 depth camps (tighter vs live) ===", flush=True)
    cells: list[dict[str, Any]] = []
    for dmin in DEPTH_MIN:
        for dmax in DEPTH_MAX:
            if dmax <= dmin:
                continue
            is_base = abs(dmin - 0.01) < 1e-12 and abs(dmax - 0.03) < 1e-12
            if is_base:
                continue  # scored as baseline
            label = f"depth_min={dmin:g}_max={dmax:g}"
            print(f"  → {label}", flush=True)
            train, hold = cache.book(symbols, min_depth=dmin, max_depth=dmax)
            run_p = params.with_updates(
                profile_min_depth=float(dmin), profile_max_depth=float(dmax)
            )
            cell = score_cell(train, hold, run_p)
            cell.update(
                {
                    "label": label,
                    "family": "depth",
                    "pass": pass_id,
                    "knobs": {
                        "profile_min_depth": float(dmin),
                        "profile_max_depth": float(dmax),
                    },
                }
            )
            cells.append(cell)
    return cells


def sweep_flow(
    cache: StateCache, symbols: tuple[str, ...], params, *, pass_id: int = 1
) -> list[dict[str, Any]]:
    print("\n=== Pass1 flow arm gate ===", flush=True)
    train, hold = cache.book(symbols, min_depth=0.01, max_depth=0.03)
    cells: list[dict[str, Any]] = []

    # flow off
    print("  → flow_off", flush=True)
    run_p = params.with_updates(sell_flow_arm=False)
    cell = score_cell(train, hold, run_p)
    cell.update(
        {
            "label": "flow_off",
            "family": "flow",
            "pass": pass_id,
            "knobs": {"sell_flow_arm": False},
        }
    )
    cells.append(cell)

    for share in SHARE_GRID:
        for ratio in RATIO_GRID:
            if abs(share - 0.60) < 1e-12 and abs(ratio - 2.0) < 1e-12:
                continue  # live default
            label = f"flow_share={share:g}_ratio={ratio:g}"
            print(f"  → {label}", flush=True)
            run_p = params.with_updates(
                sell_flow_arm=True,
                sell_share_5m_min=float(share),
                sell_vol_ratio_min=float(ratio),
            )
            cell = score_cell(train, hold, run_p)
            cell.update(
                {
                    "label": label,
                    "family": "flow",
                    "pass": pass_id,
                    "knobs": {
                        "sell_flow_arm": True,
                        "sell_share_5m_min": float(share),
                        "sell_vol_ratio_min": float(ratio),
                    },
                }
            )
            cells.append(cell)

    for mf in MIN_FLOW_VOL:
        if mf <= 0:
            continue
        label = f"min_flow_vol={mf:g}"
        print(f"  → {label}", flush=True)
        run_p = params.with_updates(min_flow_vol_5m=float(mf))
        cell = score_cell(train, hold, run_p)
        cell.update(
            {
                "label": label,
                "family": "flow",
                "pass": pass_id,
                "knobs": {"min_flow_vol_5m": float(mf)},
            }
        )
        cells.append(cell)

    return cells


def sweep_vol(
    cache: StateCache, symbols: tuple[str, ...], params, *, pass_id: int = 1
) -> list[dict[str, Any]]:
    print("\n=== Pass1 vol / rally gates ===", flush=True)
    cells: list[dict[str, Any]] = []

    # vol_gate off (reuse baseline depth features)
    train0, hold0 = cache.book(symbols, min_depth=0.01, max_depth=0.03)
    print("  → vol_gate_off", flush=True)
    run_p = params.with_updates(vol_gate=False)
    cell = score_cell(train0, hold0, run_p)
    cell.update(
        {
            "label": "vol_gate_off",
            "family": "vol",
            "pass": pass_id,
            "knobs": {"vol_gate": False},
        }
    )
    cells.append(cell)

    for rq in RV_Q_GRID:
        if abs(rq - float(params.rv_quantile)) < 1e-12:
            continue  # live default scored via baseline
        label = f"rv_q={rq:g}"
        print(f"  → {label}", flush=True)
        train, hold = cache.book(
            symbols, min_depth=0.01, max_depth=0.03, rv_quantile=float(rq)
        )
        run_p = params.with_updates(vol_gate=True, rv_quantile=float(rq))
        cell = score_cell(train, hold, run_p)
        cell.update(
            {
                "label": label,
                "family": "vol",
                "pass": pass_id,
                "knobs": {"vol_gate": True, "rv_quantile": float(rq)},
            }
        )
        cells.append(cell)

    for dd in MIN_DD_GRID:
        if abs(dd - float(params.min_dd_to_arm)) < 1e-12:
            continue
        label = f"min_dd={dd:g}"
        print(f"  → {label}", flush=True)
        run_p = params.with_updates(min_dd_to_arm=float(dd))
        cell = score_cell(train0, hold0, run_p)
        cell.update(
            {
                "label": label,
                "family": "vol",
                "pass": pass_id,
                "knobs": {"min_dd_to_arm": float(dd)},
            }
        )
        cells.append(cell)

    return cells


def build_combo_cases(pass1_cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Smarter second-pass combos from train-selected univariate winners."""
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for c in pass1_cells:
        by_fam.setdefault(c["family"], []).append(c)

    def best(fam: str) -> dict[str, Any] | None:
        xs = by_fam.get(fam) or []
        if not xs:
            return None
        return max(xs, key=lambda c: _train_net(c))

    best_depth = best("depth")
    best_flow = best("flow")
    best_vol = best("vol")

    cases: list[dict[str, Any]] = []

    # Always try the historically interesting duals (prior research).
    cases.append(
        {
            "label": "combo_flow_off_mindepth_0.012",
            "knobs": {
                "sell_flow_arm": False,
                "profile_min_depth": 0.012,
                "profile_max_depth": 0.03,
            },
            "needs_depth": (0.012, 0.03),
            "needs_rq": None,
        }
    )
    cases.append(
        {
            "label": "combo_flow_off_mindepth_0.015",
            "knobs": {
                "sell_flow_arm": False,
                "profile_min_depth": 0.015,
                "profile_max_depth": 0.03,
            },
            "needs_depth": (0.015, 0.03),
            "needs_rq": None,
        }
    )
    cases.append(
        {
            "label": "combo_rv_q0.66_depth_live",
            "knobs": {"vol_gate": True, "rv_quantile": 0.66},
            "needs_depth": (0.01, 0.03),
            "needs_rq": 0.66,
        }
    )
    cases.append(
        {
            "label": "combo_flow_off_vol_off",
            "knobs": {"sell_flow_arm": False, "vol_gate": False},
            "needs_depth": (0.01, 0.03),
            "needs_rq": None,
        }
    )
    cases.append(
        {
            "label": "combo_share0.55_ratio1.5_mindepth_0.012",
            "knobs": {
                "sell_flow_arm": True,
                "sell_share_5m_min": 0.55,
                "sell_vol_ratio_min": 1.5,
                "profile_min_depth": 0.012,
                "profile_max_depth": 0.03,
            },
            "needs_depth": (0.012, 0.03),
            "needs_rq": None,
        }
    )
    cases.append(
        {
            "label": "combo_vol_off_mindepth_0.012",
            "knobs": {
                "vol_gate": False,
                "profile_min_depth": 0.012,
                "profile_max_depth": 0.03,
            },
            "needs_depth": (0.012, 0.03),
            "needs_rq": None,
        }
    )
    # Secondary: exit 15 vs 30 only if stacked with a strong flow gate.
    cases.append(
        {
            "label": "combo_flow_off_exit15",
            "knobs": {"sell_flow_arm": False, "exit_horizon_m": 15},
            "needs_depth": (0.01, 0.03),
            "needs_rq": None,
        }
    )

    # Stack train winners if they differ from the canned set.
    if best_flow is not None and best_depth is not None:
        fk = dict(best_flow.get("knobs") or {})
        dk = dict(best_depth.get("knobs") or {})
        label = f"combo_train_{best_flow['label']}__{best_depth['label']}"
        if not any(c["label"] == label for c in cases):
            knobs = {**fk, **dk}
            dmin = float(dk.get("profile_min_depth", 0.01))
            dmax = float(dk.get("profile_max_depth", 0.03))
            cases.append(
                {
                    "label": label,
                    "knobs": knobs,
                    "needs_depth": (dmin, dmax),
                    "needs_rq": None,
                }
            )

    if best_vol is not None and best_flow is not None:
        vk = dict(best_vol.get("knobs") or {})
        fk = dict(best_flow.get("knobs") or {})
        label = f"combo_train_{best_flow['label']}__{best_vol['label']}"
        if not any(c["label"] == label for c in cases):
            rq = vk.get("rv_quantile")
            cases.append(
                {
                    "label": label,
                    "knobs": {**fk, **vk},
                    "needs_depth": (0.01, 0.03),
                    "needs_rq": float(rq) if rq is not None else None,
                }
            )

    return cases


def sweep_pass2(
    cache: StateCache,
    symbols: tuple[str, ...],
    params,
    pass1_cells: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    print("\n=== Pass2 smarter combinations ===", flush=True)
    cells: list[dict[str, Any]] = []
    for case in build_combo_cases(pass1_cells):
        label = case["label"]
        print(f"  → {label}", flush=True)
        dmin, dmax = case["needs_depth"]
        rq = case["needs_rq"]
        train, hold = cache.book(
            symbols,
            min_depth=float(dmin),
            max_depth=float(dmax),
            rv_quantile=rq,
        )
        run_p = params.with_updates(**case["knobs"])
        cell = score_cell(train, hold, run_p)
        cell.update(
            {
                "label": label,
                "family": "combo",
                "pass": 2,
                "knobs": dict(case["knobs"]),
            }
        )
        cells.append(cell)
    return cells


def sensitivity_near_promote(
    cache: StateCache,
    symbols: tuple[str, ...],
    params,
    candidates: list[dict[str, Any]],
    baseline_scores: dict[str, Any],
) -> list[dict[str, Any]]:
    """maker_touch_p ∈ {0.5,0.7,0.9} under calibrated for calibrated gate passers."""
    near = [
        c
        for c in candidates
        if (c.get("gates") or {}).get("calibrated", {}).get("promote")
    ]
    if not near:
        return []
    print("\n=== Sensitivity maker_touch_p (calibrated near-promote) ===", flush=True)
    out: list[dict[str, Any]] = []
    for c in near[:6]:  # time-box
        knobs = dict(c.get("knobs") or {})
        dmin = float(knobs.get("profile_min_depth", 0.01))
        dmax = float(knobs.get("profile_max_depth", 0.03))
        rq = knobs.get("rv_quantile")
        train, hold = cache.book(
            symbols,
            min_depth=dmin,
            max_depth=dmax,
            rv_quantile=float(rq) if rq is not None else None,
        )
        run_p = params.with_updates(**knobs)
        sens_rows: list[dict[str, Any]] = []
        all_pass = True
        for p_touch in SENSITIVITY_P:
            print(f"  → {c['label']} p={p_touch:g}", flush=True)
            res_tr = _run(train, run_p, fill_profile="calibrated", maker_touch_p=p_touch)
            res_ho = _run(hold, run_p, fill_profile="calibrated", maker_touch_p=p_touch)
            m_tr, m_ho = _metrics(res_tr), _metrics(res_ho)
            m_tr["status"] = m_ho["status"] = "ok"
            g = _gate(
                m_ho,
                (baseline_scores.get("holdout") or {}).get("calibrated") or {},
            )
            # Re-gate vs baseline at *same* p: re-score baseline at p for fairness.
            # Faster approx: compare to default-p baseline only when p==0.7; else
            # also score baseline twin at this p.
            if abs(p_touch - 0.7) > 1e-12:
                b_ho = _metrics(
                    _run(
                        hold,
                        params,
                        fill_profile="calibrated",
                        maker_touch_p=p_touch,
                    )
                )
                b_ho["status"] = "ok"
                g = _gate(m_ho, b_ho)
            sens_rows.append(
                {
                    "maker_touch_p": float(p_touch),
                    "train": m_tr,
                    "holdout": m_ho,
                    "gate": g,
                }
            )
            all_pass = all_pass and bool(g.get("promote"))
            print(
                f"       holdout net=${m_ho['net_pnl_usd']:.2f} "
                f"maxDD={m_ho['max_dd_usd']:.2f} gate={_yn(g.get('promote'))}",
                flush=True,
            )
        out.append(
            {
                "label": c["label"],
                "knobs": knobs,
                "rows": sens_rows,
                "all_p_pass": all_pass,
            }
        )
    return out


def pick_best(cells: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Prefer dual-pass; else best calibrated gate Δnet among calibrated passers;
    else best train calibrated net."""
    if not cells:
        return None
    dual = [c for c in cells if c.get("dual_pass")]
    if dual:
        return max(
            dual,
            key=lambda c: float(
                (c["gates"]["calibrated"].get("delta_net") or 0)
                + (c["gates"]["live_like"].get("delta_net") or 0)
            ),
        )
    cal = [
        c
        for c in cells
        if (c.get("gates") or {}).get("calibrated", {}).get("promote")
    ]
    if cal:
        return max(
            cal,
            key=lambda c: float(c["gates"]["calibrated"].get("delta_net") or 0),
        )
    return max(cells, key=lambda c: _train_net(c))


def write_md(payload: dict[str, Any]) -> None:
    base = payload["baseline"]
    b_cal = base["scores"]["holdout"]["calibrated"]
    b_ll = base["scores"]["holdout"]["live_like"]
    best = payload.get("best_candidate")
    verdict = payload["verdict_live"]
    lines: list[str] = [
        "# Futures entry gates",
        "",
        f"**Generated:** {payload['generated_at']}",
        f"**Elapsed:** {payload['elapsed_s']:.1f}s",
        "",
        "## Setup",
        "",
        "- **Book:** live10 `DEFAULT_LIVE_PF`",
        "- **Trail:** +8/−4 (fixed)",
        "- **Exit:** `exit_horizon_m=30` (current live baseline)",
        "- **Capital:** equity $100, max_positions=1",
        "- **Windows:** train 2026-01-01→2026-02-15 / holdout 2026-02-15→2026-04-01",
        "- **Fill profiles:** `calibrated` + `live_like` (always)",
        "- **Live deploy:** unchanged unless dual-pass + sensitivity clear",
        "",
        "## Baseline (live twin)",
        "",
        "| fill | holdout net | maxDD | fills | fees |",
        "|------|------------:|------:|------:|-----:|",
        (
            f"| calibrated | {b_cal['net_pnl_usd']:.2f} | {b_cal['max_dd_usd']:.2f} | "
            f"{b_cal['fills']} | {b_cal['fees_usd']:.2f} |"
        ),
        (
            f"| live_like | {b_ll['net_pnl_usd']:.2f} | {b_ll['max_dd_usd']:.2f} | "
            f"{b_ll['fills']} | {b_ll['fees_usd']:.2f} |"
        ),
        "",
        (
            f"Train calibrated: {_fmt_nd(base['scores']['train']['calibrated'])}; "
            f"train live_like: {_fmt_nd(base['scores']['train']['live_like'])}."
        ),
        "",
        "## Verdict",
        "",
        f"**{verdict}**",
        "",
        payload.get("interpretation", ""),
        "",
    ]

    if best:
        lines += [
            "### Best candidate",
            "",
            f"- **label:** `{best['label']}`",
            f"- **family / pass:** {best.get('family')} / {best.get('pass')}",
            f"- **knobs:** `{json.dumps(best.get('knobs') or {}, sort_keys=True)}`",
            f"- **dual_pass:** {best.get('dual_pass')}",
            "",
            "| fill | holdout net/dd | Δnet | ΔmaxDD | gate |",
            "|------|---------------:|-----:|-------:|:----:|",
        ]
        for fp in FILL_PROFILES:
            g = (best.get("gates") or {}).get(fp) or {}
            ho = _hold_block(best, fp)
            lines.append(
                f"| {fp} | {_fmt_nd(ho)} | {g.get('delta_net', float('nan')):+.2f} | "
                f"{g.get('delta_maxdd', float('nan')):+.2f} | {_yn(bool(g.get('promote')))} |"
            )
        lines.append("")

    def table_family(fam: str, title: str) -> None:
        xs = [c for c in payload["cells"] if c.get("family") == fam]
        if not xs:
            return
        lines.extend(
            [
                f"## {title}",
                "",
                "| label | train cal net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |",
                "|-------|-----------------:|------------:|-----------:|:--------:|:-------:|:----:|",
            ]
        )
        for c in sorted(xs, key=lambda z: -_train_net(z)):
            g = c.get("gates") or {}
            lines.append(
                f"| `{c['label']}` | {_fmt_nd(c['scores']['train'].get('calibrated'))} | "
                f"{_fmt_nd(_hold_block(c, 'calibrated'))} | "
                f"{_fmt_nd(_hold_block(c, 'live_like'))} | "
                f"{_yn(bool(g.get('calibrated', {}).get('promote')))} | "
                f"{_yn(bool(g.get('live_like', {}).get('promote')))} | "
                f"{_yn(bool(c.get('dual_pass')))} |"
            )
        lines.append("")

    table_family("depth", "Depth camps")
    table_family("flow", "Flow arm")
    table_family("vol", "Vol / rally gates")
    table_family("combo", "Pass-2 combinations")

    sens = payload.get("sensitivity") or []
    if sens:
        lines += ["## Sensitivity (maker_touch_p, calibrated)", ""]
        for s in sens:
            lines.append(
                f"### `{s['label']}` — all_p_pass={s.get('all_p_pass')}"
            )
            lines.append("")
            lines.append("| p | holdout net/dd | gate |")
            lines.append("|--:|---------------:|:----:|")
            for r in s.get("rows") or []:
                lines.append(
                    f"| {r['maker_touch_p']:g} | {_fmt_nd(r.get('holdout'))} | "
                    f"{_yn(bool((r.get('gate') or {}).get('promote')))} |"
                )
            lines.append("")

    lines += [
        "## Artifacts",
        "",
        f"- JSON: [`out/{OUT_JSON.name}`](out/{OUT_JSON.name})",
        f"- Equity: [`out/{OUT_EQUITY.name}`](out/{OUT_EQUITY.name})",
        f"- Notebook: [`notebooks/{OUT_NB.name}`](notebooks/{OUT_NB.name})",
        "",
        "**Live decision:** see [`FUTURES_PROMOTION_DECISION.md`](FUTURES_PROMOTION_DECISION.md).",
        "",
    ]
    OUT_MD.write_text("\n".join(lines))
    print(f"Wrote {OUT_MD}", flush=True)


def write_notebook(payload: dict[str, Any]) -> None:
    """Minimal executed-style notebook that reloads JSON/equity artifacts."""
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Futures entry gates\n",
                    "\n",
                    "Depth / flow / vol entry gates vs live10 baseline "
                    "(trail +8/−4, exit 30m).\n",
                    "\n",
                    "- Fill profiles: `calibrated` + `live_like`\n",
                    "- Artifacts: [`FUTURES_ENTRY_GATES.md`](../FUTURES_ENTRY_GATES.md), "
                    "[`out/futures_entry_gates.json`](../out/futures_entry_gates.json)\n",
                    "\n",
                    "**Live deploy unchanged** unless dual-pass + sensitivity clear.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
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
                    "payload = json.loads((OUT / 'futures_entry_gates.json').read_text())\n",
                    "eq = np.load(OUT / 'futures_entry_gates_equity.npz')\n",
                    "\n",
                    "print('generated:', payload['generated_at'])\n",
                    "print('elapsed_s:', payload['elapsed_s'])\n",
                    "print('verdict:', payload['verdict_live'])\n",
                    "print('best:', payload.get('best_candidate_label'))\n",
                    "print()\n",
                    "print(payload.get('interpretation', ''))\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Baseline vs candidates (holdout)\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "rows = []\n",
                    "for c in [payload['baseline']] + payload['cells']:\n",
                    "    for fp in ('calibrated', 'live_like'):\n",
                    "        ho = c['scores']['holdout'][fp]\n",
                    "        g = (c.get('gates') or {}).get(fp) or {}\n",
                    "        rows.append({\n",
                    "            'label': c['label'],\n",
                    "            'family': c.get('family'),\n",
                    "            'pass': c.get('pass'),\n",
                    "            'fill': fp,\n",
                    "            'net': ho['net_pnl_usd'],\n",
                    "            'maxDD': ho['max_dd_usd'],\n",
                    "            'fills': ho['fills'],\n",
                    "            'fees': ho['fees_usd'],\n",
                    "            'gate': bool(g.get('promote')) if g else (c.get('is_baseline')),\n",
                    "            'dual': c.get('dual_pass'),\n",
                    "        })\n",
                    "df = pd.DataFrame(rows)\n",
                    "piv = df.pivot_table(index=['label','family'], columns='fill',\n",
                    "                    values=['net','maxDD','fills','fees'])\n",
                    "display(piv.sort_values(('net','calibrated'), ascending=False).head(40))\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Holdout equity: baseline vs best (calibrated + live_like)\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)\n",
                    "for ax, fp in zip(axes, ('calibrated', 'live_like')):\n",
                    "    for key, style in (\n",
                    "        (f'baseline__{fp}', dict(label='baseline', lw=2)),\n",
                    "        (f'best__{fp}', dict(label='best', lw=2, ls='--')),\n",
                    "    ):\n",
                    "        if f'{key}_eq' not in eq.files:\n",
                    "            continue\n",
                    "        ts = eq[f'{key}_ts']\n",
                    "        y = eq[f'{key}_eq']\n",
                    "        t0 = ts[0] if len(ts) else 0\n",
                    "        ax.plot((ts - t0) / 86400.0, y, **style)\n",
                    "    ax.set_title(fp)\n",
                    "    ax.set_xlabel('holdout days')\n",
                    "    ax.set_ylabel('equity $')\n",
                    "    ax.legend()\n",
                    "    ax.grid(True, alpha=0.3)\n",
                    "fig.suptitle('Entry gates — holdout equity')\n",
                    "fig.tight_layout()\n",
                    "plt.show()\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Fees / transaction cost drag\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "fee_rows = []\n",
                    "labels = ['baseline_live10']\n",
                    "if payload.get('best_candidate_label'):\n",
                    "    labels.append(payload['best_candidate_label'])\n",
                    "for lab in labels:\n",
                    "    c = payload['baseline'] if lab == 'baseline_live10' else next(\n",
                    "        x for x in payload['cells'] if x['label'] == lab)\n",
                    "    for fp in ('calibrated', 'live_like'):\n",
                    "        ho = c['scores']['holdout'][fp]\n",
                    "        fee_rows.append({\n",
                    "            'label': lab, 'fill': fp,\n",
                    "            'fees_usd': ho['fees_usd'], 'fills': ho['fills'],\n",
                    "            'net': ho['net_pnl_usd'],\n",
                    "            'fee_per_fill': ho['fees_usd'] / max(ho['fills'], 1),\n",
                    "        })\n",
                    "display(pd.DataFrame(fee_rows))\n",
                ],
            },
        ],
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1))
    print(f"Wrote {OUT_NB}", flush=True)


def run(*, quick: bool = False) -> dict[str, Any]:
    t_wall = time.time()
    for s in DEFAULT_LIVE_PF:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy

    params = harness.live_baseline_params()
    symbols = tuple(DEFAULT_LIVE_PF)
    print(
        f"=== Entry gates | symbols={len(symbols)} exit={params.exit_horizon_m}m "
        f"trail=+{params.exit_trail_activate_bps:g}/-{params.exit_trail_bps:g} ===",
        flush=True,
    )

    # BTC mid for profile scaling
    btc_bars, _ = load_pf_dense_bars("PF_XBTUSD", start=TRAIN_START, end=HOLDOUT_END)
    btc_mid = float(np.nanmedian(btc_bars.close))
    cache = StateCache(params, btc_mid=btc_mid)

    baseline = score_baseline(cache, symbols, params)
    baseline_scores = baseline["scores"]

    cells: list[dict[str, Any]] = []
    cells.extend(sweep_depth(cache, symbols, params))
    if not quick:
        cells.extend(sweep_flow(cache, symbols, params))
        cells.extend(sweep_vol(cache, symbols, params))
    else:
        # Minimal flow/vol for smoke.
        train, hold = cache.book(symbols)
        for label, knobs in (
            ("flow_off", {"sell_flow_arm": False}),
            ("vol_gate_off", {"vol_gate": False}),
        ):
            print(f"  → quick {label}", flush=True)
            cell = score_cell(train, hold, params.with_updates(**knobs))
            cell.update(
                {
                    "label": label,
                    "family": "flow" if "flow" in label else "vol",
                    "pass": 1,
                    "knobs": knobs,
                }
            )
            cells.append(cell)

    for c in cells:
        apply_gates(c, baseline_scores)

    dual_passers = [c for c in cells if c.get("dual_pass")]
    # Always run a smarter second pass (unless --quick): first-grid dual-passes
    # can be noise-thin on live_like; combos often dominate.
    if not quick:
        pass2 = sweep_pass2(cache, symbols, params, cells)
        for c in pass2:
            apply_gates(c, baseline_scores)
        cells.extend(pass2)
        dual_passers = [c for c in cells if c.get("dual_pass")]

    CLEAR_LL_NET = 0.50  # $ holdout live_like Δnet for "clear" dual-pass
    clear_dual = [
        c
        for c in dual_passers
        if float(c["gates"]["live_like"].get("delta_net") or 0) >= CLEAR_LL_NET
        and float(c["gates"]["calibrated"].get("delta_net") or 0) > 0
    ]
    best = (
        max(
            clear_dual,
            key=lambda c: float(c["gates"]["live_like"]["delta_net"])
            + float(c["gates"]["calibrated"]["delta_net"]),
        )
        if clear_dual
        else pick_best(cells)
    )
    sens: list[dict[str, Any]] = []
    if best is not None and not quick:
        # Sensitivity when calibrated promotes (near-promote or dual).
        sens = sensitivity_near_promote(
            cache, symbols, params, [best], baseline_scores
        )

    # Equity for best under both fills
    eq_payload: dict[str, Any] = {}
    for fp in FILL_PROFILES:
        block = (baseline.get("equity") or {}).get(fp)
        if block:
            eq_payload[f"baseline__{fp}_ts"] = np.asarray(block["ts"])
            eq_payload[f"baseline__{fp}_eq"] = np.asarray(block["equity_usd"])

    if best is not None:
        knobs = dict(best.get("knobs") or {})
        dmin = float(knobs.get("profile_min_depth", 0.01))
        dmax = float(knobs.get("profile_max_depth", 0.03))
        rq = knobs.get("rv_quantile")
        _, hold = cache.book(
            symbols,
            min_depth=dmin,
            max_depth=dmax,
            rv_quantile=float(rq) if rq is not None else None,
        )
        run_p = params.with_updates(**knobs)
        for fp in FILL_PROFILES:
            res = _run(hold, run_p, fill_profile=fp)
            ts, eq = _downsample_equity(res.equity_ts, res.equity_usd)
            eq_payload[f"best__{fp}_ts"] = ts
            eq_payload[f"best__{fp}_eq"] = eq

    # Verdict — never edit live deploy from this harness; Phase 7 paper soak still required.
    dual_any = bool(dual_passers)
    clear = bool(clear_dual)
    cal_only = [
        c
        for c in cells
        if (c.get("gates") or {}).get("calibrated", {}).get("promote")
        and not c.get("dual_pass")
    ]
    live_promote = False
    if clear and dual_any:
        sens_ok = all(bool(s.get("all_p_pass")) for s in sens) if sens else True
        live_note = (
            "NO LIVE PROMOTE (clear sim dual-pass + sensitivity; deploy frozen "
            "pending paper soak / Phase 7)"
            if sens_ok
            else "NO LIVE PROMOTE (sensitivity fail)"
        )
    elif dual_any and not clear:
        live_note = (
            "NO LIVE PROMOTE — dual-pass exists but live_like margin is noise-thin "
            f"(ll Δnet < ${CLEAR_LL_NET:g}); not a clear promote"
        )
    elif cal_only:
        live_note = (
            "NO LIVE PROMOTE — calibrated-only gate pass(es); live_like fails dual-pass rule"
        )
    else:
        live_note = (
            "NO LIVE PROMOTE — no entry-gate candidate beats baseline on holdout net+maxDD"
        )

    # Interpretation paragraph
    if best is None:
        interp = "No candidate cells produced."
    else:
        gcal = best["gates"]["calibrated"]
        gll = best["gates"]["live_like"]
        interp = (
            f"Best `{best['label']}` knobs={json.dumps(best.get('knobs') or {}, sort_keys=True)}. "
            f"Holdout calibrated {_fmt_nd(_hold_block(best, 'calibrated'))} "
            f"(Δnet {gcal.get('delta_net', 0):+.2f}, ΔDD {gcal.get('delta_maxdd', 0):+.2f}, "
            f"gate={_yn(gcal.get('promote'))}); "
            f"live_like {_fmt_nd(_hold_block(best, 'live_like'))} "
            f"(Δnet {gll.get('delta_net', 0):+.2f}, ΔDD {gll.get('delta_maxdd', 0):+.2f}, "
            f"gate={_yn(gll.get('promote'))}). "
            f"Baseline holdout cal {_fmt_nd(baseline_scores['holdout']['calibrated'])}, "
            f"ll {_fmt_nd(baseline_scores['holdout']['live_like'])}. "
            f"Clear dual-pass (ll Δnet≥${CLEAR_LL_NET:g}): {clear}. {live_note}."
        )

    elapsed = time.time() - t_wall
    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(elapsed, 1),
        "windows": {
            "train": [TRAIN_START, TRAIN_END],
            "holdout": [TRAIN_END, HOLDOUT_END],
        },
        "fixed": {
            "pairs": list(symbols),
            "trail": [8.0, 4.0],
            "exit_horizon_m": 30,
            "max_positions": 1,
            "equity_usd": 100.0,
            "fill_profiles": list(FILL_PROFILES),
        },
        "baseline": {
            k: v for k, v in baseline.items() if k != "equity"
        },
        "cells": [
            {k: v for k, v in c.items() if k != "equity"} for c in cells
        ],
        "best_candidate_label": None if best is None else best["label"],
        "best_candidate": None
        if best is None
        else {k: v for k, v in best.items() if k != "equity"},
        "dual_pass_labels": [c["label"] for c in dual_passers],
        "clear_dual_pass_labels": [c["label"] for c in clear_dual],
        "calibrated_only_labels": [c["label"] for c in cal_only],
        "sensitivity": sens,
        "verdict_live": live_note,
        "sim_dual_pass": dual_any,
        "clear_dual_pass": clear,
        "live_promote": live_promote,
        "interpretation": interp,
        "note": live_note,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=str))
    print(f"Wrote {OUT_JSON}", flush=True)
    if eq_payload:
        np.savez_compressed(OUT_EQUITY, **eq_payload)
        print(f"Wrote {OUT_EQUITY}", flush=True)

    write_md(payload)
    write_notebook(payload)

    # Ledger-friendly return for harness
    scores = best["scores"] if best is not None else baseline_scores
    gate = {
        "promote": False,  # never auto-promote live from this harness
        "sim_dual_pass": dual_any,
        "calibrated": (best or baseline).get("gates", {}).get("calibrated")
        if best
        else {"promote": False},
        "live_like": (best or baseline).get("gates", {}).get("live_like")
        if best
        else {"promote": False},
        "reason": live_note,
    }
    return {
        "elapsed_s": payload["elapsed_s"],
        "scores": scores,
        "baseline_scores": baseline_scores,
        "gate": gate,
        "note": (
            f"best={payload['best_candidate_label']}; dual={dual_any}; {live_note}"
        ),
        "report_md": OUT_MD.name,
        "payload_path": OUT_JSON.name,
        "ledger_extra": [],
        "payload": payload,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="smoke: depth + flow_off + vol_off")
    args = ap.parse_args(argv)
    out = run(quick=args.quick)
    print("\n=== DONE ===", flush=True)
    print(out["note"], flush=True)
    print(f"verdict: {out['gate']['reason']}", flush=True)


if __name__ == "__main__":
    main()
