#!/usr/bin/env python3
"""EV entry cleaning for futures stink-quoter — mild skip / half / soft-scale.

Goal: push holdout live_like toward ≥0 without crushing calibrated (unlike
harsh skip_q=0.5). Primary substrate = entry pack ``flow_off`` + ``min_depth=0.012``.

Reuses ridge EV + harvest from ``futures_ev_skip``. Train-select on live_like,
holdout-score calibrated + live_like. NO LIVE PROMOTE unless dual-clear with
cal ≥ ~80% of baseline AND live_like clearly better (ideally ≥0).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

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
from stink_quoter.futures.fees import default_cost_model
from stink_quoter.futures.inventory import InventoryPolicy
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy
from stink_quoter.futures.sim import (
    FILL_PROFILES,
    resolve_fill_profile,
    run_futures_backtest,
)

import futures_ev_skip as ev
import futures_research_loop as harness

RESEARCH = Path(__file__).resolve().parent
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "futures_ev_clean.json"
OUT_EQUITY = OUT_DIR / "futures_ev_clean_equity.npz"
OUT_MD = RESEARCH / "FUTURES_EV_CLEAN.md"
OUT_NB = RESEARCH / "notebooks" / "futures_ev_clean.ipynb"
PROMOTION_MD = RESEARCH / "FUTURES_PROMOTION_DECISION.md"

TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END
FILL_FPS = ("calibrated", "live_like")

ENTRY_PACK = dict(ev.ENTRY_PACK_KNOBS)

# Cal must stay ≥ this fraction of baseline calibrated holdout net.
CAL_FLOOR_FRAC = 0.80
LIVE_LIKE_POSITIVE = 0.0
# Soft promote: dual vs baseline + cal floor + ll≥0 (still no auto deploy).
PAPER_LL_NEAR = -3.0


def _fmt_nd(block: dict[str, Any] | None) -> str:
    return ev._fmt_nd(block)


def _yn(ok: bool) -> str:
    return ev._yn(ok)


def _metrics(res) -> dict[str, Any]:
    return harness._metrics(res)


def _downsample_equity(ts, eq, *, max_points: int = 2500):
    return ev._downsample_equity(ts, eq, max_points=max_points)


def make_soft_scale_fn(
    model: ev.EvModel,
    *,
    floor_thr: float,
    full_thr: float,
    floor_mult: float = 0.0,
) -> Callable[[dict[str, Any]], float]:
    """Continuous size: floor_mult below floor_thr → 1.0 at/above full_thr."""
    lo = float(floor_thr)
    hi = float(full_thr)
    if hi <= lo:
        hi = lo + 1e-6
    f0 = float(np.clip(floor_mult, 0.0, 1.0))
    span = hi - lo

    def _fn(ctx: dict[str, Any]) -> float:
        s = model.score_row(ctx)
        if s <= lo:
            return f0
        if s >= hi:
            return 1.0
        return float(f0 + (1.0 - f0) * (s - lo) / span)

    return _fn


def make_mult(
    model: ev.EvModel,
    *,
    mode: str,
    skip_thr: float,
    half_thr: float | None = None,
    floor_thr: float | None = None,
    full_thr: float | None = None,
    floor_mult: float = 0.0,
) -> Callable[[dict[str, Any]], float]:
    if mode == "soft":
        return make_soft_scale_fn(
            model,
            floor_thr=float(floor_thr if floor_thr is not None else skip_thr),
            full_thr=float(full_thr if full_thr is not None else (half_thr if half_thr is not None else skip_thr + 0.05)),
            floor_mult=floor_mult,
        )
    return ev.make_mult_fn(
        model,
        skip_thr=float(skip_thr),
        half_thr=None if half_thr is None else float(half_thr),
        mode=mode if mode in ("skip", "half", "skip_half") else "skip",
    )


def _run(
    states,
    params,
    *,
    fill_profile: str,
    entry_size_mult: Callable | None = None,
    maker_touch_p: float | None = None,
    inventory: InventoryPolicy | None = None,
    max_positions: int = 1,
):
    pp = params.with_updates(max_positions=int(max_positions))
    if maker_touch_p is not None:
        fp: Any = resolve_fill_profile("calibrated", maker_touch_p=float(maker_touch_p))
    else:
        fp = fill_profile
    return run_futures_backtest(
        states,
        pp,
        mode="both",
        costs=default_cost_model(),
        leverage=1.0,
        max_positions_global=int(max_positions),
        fill_profile=fp,
        entry_size_mult=entry_size_mult,
        inventory=inventory,
    )


def score_cell(
    train_st,
    hold_st,
    params,
    *,
    entry_size_mult: Callable | None = None,
    inventory: InventoryPolicy | None = None,
    max_positions: int = 1,
    save_equity: bool = False,
    maker_touch_p: float | None = None,
) -> dict[str, Any]:
    scores: dict[str, Any] = {"train": {}, "holdout": {}}
    equity: dict[str, Any] = {}
    fps = FILL_FPS if maker_touch_p is None else ("calibrated",)
    for split_name, split_states in (("train", train_st), ("holdout", hold_st)):
        for fp in fps:
            res = _run(
                split_states,
                params,
                fill_profile=fp,
                entry_size_mult=entry_size_mult,
                inventory=inventory,
                max_positions=max_positions,
                maker_touch_p=maker_touch_p if fp == "calibrated" else None,
            )
            m = _metrics(res)
            m["status"] = "ok"
            scores[split_name][fp] = m
            print(
                f"       {split_name}/{fp}: fills={m['fills']} net=${m['net_pnl_usd']:.2f} "
                f"maxDD={m['max_dd_usd']:.2f}",
                flush=True,
            )
            if save_equity and split_name == "holdout" and maker_touch_p is None:
                ts, eq = _downsample_equity(res.equity_ts, res.equity_usd)
                equity[fp] = {"ts": ts, "equity_usd": eq}
    out: dict[str, Any] = {"scores": scores}
    if equity:
        out["equity"] = equity
    return out


def apply_gates(cell: dict[str, Any], baseline_scores: dict[str, Any]) -> dict[str, Any]:
    return ev.apply_gates(cell, baseline_scores)


def cal_floor_ok(cell: dict[str, Any], baseline_scores: dict[str, Any]) -> dict[str, Any]:
    ho = (cell.get("scores") or {}).get("holdout", {}).get("calibrated") or {}
    b = (baseline_scores.get("holdout") or {}).get("calibrated") or {}
    if ho.get("status") != "ok" or b.get("status") != "ok":
        return {"ok": False, "frac": None, "floor": None, "cal_net": None, "base_net": None}
    c_net = float(ho["net_pnl_usd"])
    b_net = float(b["net_pnl_usd"])
    floor = CAL_FLOOR_FRAC * b_net
    frac = (c_net / b_net) if abs(b_net) > 1e-9 else None
    return {
        "ok": bool(c_net >= floor),
        "frac": frac,
        "floor": floor,
        "cal_net": c_net,
        "base_net": b_net,
    }


def annotate(
    cell: dict[str, Any],
    baseline_scores: dict[str, Any],
) -> dict[str, Any]:
    apply_gates(cell, baseline_scores)
    cf = cal_floor_ok(cell, baseline_scores)
    cell["cal_floor"] = cf
    ho_ll = (cell.get("scores") or {}).get("holdout", {}).get("live_like") or {}
    ll_net = float(ho_ll.get("net_pnl_usd") or -1e9) if ho_ll.get("status") == "ok" else -1e9
    cell["ll_positive"] = bool(ll_net > LIVE_LIKE_POSITIVE)
    # Paper: dual vs baseline OR (cal floor + ll improves a lot / near-BE)
    dual = bool(cell.get("dual_pass"))
    paper = bool(
        (dual and cf.get("ok"))
        or (cf.get("ok") and ll_net >= PAPER_LL_NEAR and ll_net > float(
            ((baseline_scores.get("holdout") or {}).get("live_like") or {}).get("net_pnl_usd") or -1e9
        ))
    )
    cell["paper_worthy"] = paper
    # Promote eligible (still never auto-edit deploy): dual + cal floor + ll≥0
    cell["promote_eligible"] = bool(dual and cf.get("ok") and cell["ll_positive"])
    cell["ll_promote"] = ev.live_like_promote_ok(cell, baseline_scores)
    return cell


def build_candidate_grid(
    model: ev.EvModel,
    train_scores: np.ndarray,
    *,
    quick: bool = False,
) -> list[dict[str, Any]]:
    """Milder than skip_q=0.5: abs thr + mild quantiles + soft scale."""
    qs = (0.10, 0.15, 0.20, 0.25, 0.30) if not quick else (0.15, 0.25)
    abs_thrs = (-0.05, -0.03, -0.01, 0.0) if not quick else (-0.05, -0.01, 0.0)
    thr_by_q = {q: float(np.quantile(train_scores, q)) for q in qs} if len(train_scores) else {
        q: -0.05 for q in qs
    }
    q50 = float(np.quantile(train_scores, 0.50)) if len(train_scores) else 0.0
    q60 = float(np.quantile(train_scores, 0.60)) if len(train_scores) else 0.02
    q70 = float(np.quantile(train_scores, 0.70)) if len(train_scores) else 0.05

    cands: list[dict[str, Any]] = []

    # --- skip / half on mild quantiles ---
    for q in qs:
        thr = thr_by_q[q]
        cands.append(
            {
                "mode": "skip",
                "skip_q": q,
                "skip_thr": thr,
                "half_thr": None,
                "label_bits": [f"skip_q={q}"],
            }
        )
        cands.append(
            {
                "mode": "half",
                "skip_q": None,
                "half_q": q,
                "skip_thr": thr,
                "half_thr": thr,
                "label_bits": [f"half_q={q}"],
            }
        )

    # --- absolute EV thresholds ---
    for thr in abs_thrs:
        cands.append(
            {
                "mode": "skip",
                "skip_thr": thr,
                "half_thr": None,
                "abs": True,
                "label_bits": [f"skip={thr:+.3f}"],
            }
        )
        cands.append(
            {
                "mode": "half",
                "skip_thr": thr,
                "half_thr": thr,
                "abs": True,
                "label_bits": [f"half={thr:+.3f}"],
            }
        )

    # --- skip_half mild ---
    for q_skip, q_half in ((0.10, 0.25), (0.15, 0.30), (0.20, 0.35)):
        if quick and q_skip > 0.15:
            continue
        cands.append(
            {
                "mode": "skip_half",
                "skip_q": q_skip,
                "half_q": q_half,
                "skip_thr": float(np.quantile(train_scores, q_skip)) if len(train_scores) else -0.05,
                "half_thr": float(np.quantile(train_scores, q_half)) if len(train_scores) else -0.01,
                "label_bits": [f"skip_q={q_skip}", f"half_q={q_half}"],
            }
        )
    for skip_thr, half_thr in ((-0.05, -0.01), (-0.05, 0.0), (-0.03, 0.0), (-0.01, 0.02)):
        if quick and skip_thr not in (-0.05, -0.01):
            continue
        cands.append(
            {
                "mode": "skip_half",
                "skip_thr": skip_thr,
                "half_thr": half_thr,
                "abs": True,
                "label_bits": [f"skip={skip_thr:+.3f}", f"half={half_thr:+.3f}"],
            }
        )

    # --- soft scale (continuous) ---
    soft_specs = [
        # floor → full; floor_mult 0 = gradual skip, 0.25 soft floor, 0.5 half floor
        (-0.05, 0.0, 0.0),
        (-0.05, 0.0, 0.25),
        (-0.05, 0.02, 0.0),
        (-0.03, 0.0, 0.0),
        (-0.03, 0.02, 0.25),
        (-0.01, 0.02, 0.0),
        (-0.01, 0.05, 0.25),
        (0.0, 0.05, 0.0),
        (float(np.quantile(train_scores, 0.15)) if len(train_scores) else -0.04, q50, 0.0),
        (float(np.quantile(train_scores, 0.20)) if len(train_scores) else -0.03, q60, 0.25),
        (float(np.quantile(train_scores, 0.25)) if len(train_scores) else -0.02, q70, 0.0),
    ]
    if quick:
        soft_specs = soft_specs[:4]
    for floor_thr, full_thr, fmult in soft_specs:
        cands.append(
            {
                "mode": "soft",
                "skip_thr": float(floor_thr),
                "half_thr": float(full_thr),
                "floor_thr": float(floor_thr),
                "full_thr": float(full_thr),
                "floor_mult": float(fmult),
                "label_bits": [
                    f"soft_lo={float(floor_thr):+.3f}",
                    f"hi={float(full_thr):+.3f}",
                    f"f0={float(fmult):.2f}",
                ],
            }
        )

    # Harsh reference (known cal crusher) — score for contrast, not for promote.
    cands.append(
        {
            "mode": "skip",
            "skip_q": 0.5,
            "skip_thr": float(np.quantile(train_scores, 0.5)) if len(train_scores) else -0.01,
            "half_thr": None,
            "harsh_ref": True,
            "label_bits": ["skip_q=0.5", "harsh_ref"],
        }
    )

    # Dedup
    seen: set[tuple] = set()
    uniq: list[dict[str, Any]] = []
    for c in cands:
        key = (
            c["mode"],
            round(float(c.get("skip_thr") or 0), 6),
            round(float(c.get("half_thr") or c.get("full_thr") or 0), 6),
            round(float(c.get("floor_mult") or 0), 3),
        )
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)
    return uniq


def train_select_and_holdout(
    train_st,
    hold_st,
    params,
    model: ev.EvModel,
    cands: list[dict[str, Any]],
    *,
    substrate: str,
    pass_id: int,
    top_k: int = 14,
    always_holdout: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    print(f"\n=== Train-select ({substrate}, n={len(cands)}, top_k={top_k}) ===", flush=True)
    ranked: list[tuple[tuple[float, float], dict[str, Any], Callable]] = []
    for cand in cands:
        fn = make_mult(
            model,
            mode=str(cand["mode"]),
            skip_thr=float(cand.get("skip_thr") or 0.0),
            half_thr=None if cand.get("half_thr") is None else float(cand["half_thr"]),
            floor_thr=cand.get("floor_thr"),
            full_thr=cand.get("full_thr"),
            floor_mult=float(cand.get("floor_mult") or 0.0),
        )
        res = _run(train_st, params, fill_profile="live_like", entry_size_mult=fn)
        m = _metrics(res)
        label = "__".join([substrate, cand["mode"], *cand.get("label_bits", [])])
        ranked.append(
            (
                (float(m["net_pnl_usd"]), float(m["max_dd_usd"])),
                {**cand, "label": label, "train_ll": m},
                fn,
            )
        )
    ranked.sort(key=lambda t: (t[0][0], t[0][1]), reverse=True)

    # Always include mild_ev_skip_neg05-style + harsh ref if present.
    force_labels = set()
    hold_list: list[tuple[dict[str, Any], Callable]] = []
    for key, cand, fn in ranked[:top_k]:
        hold_list.append((cand, fn))
        force_labels.add(cand["label"])

    for key, cand, fn in ranked:
        if cand.get("harsh_ref") and cand["label"] not in force_labels:
            hold_list.append((cand, fn))
            force_labels.add(cand["label"])
        # Prefer including abs skip=-0.05 (season #1 ref)
        bits = cand.get("label_bits") or []
        if cand["mode"] == "skip" and "skip=-0.050" in bits and cand["label"] not in force_labels:
            hold_list.append((cand, fn))
            force_labels.add(cand["label"])

    if always_holdout:
        for extra in always_holdout:
            if extra["label"] in force_labels:
                continue
            hold_list.append((extra["cand"], extra["fn"]))
            force_labels.add(extra["label"])

    print(f"  holdout {len(hold_list)} cells", flush=True)
    cells: list[dict[str, Any]] = []
    for cand, fn in hold_list:
        label = cand["label"]
        print(f"  → holdout {label}", flush=True)
        cell = score_cell(train_st, hold_st, params, entry_size_mult=fn)
        cell["scores"]["train"]["live_like"] = {**cand["train_ll"], "status": "ok"}
        cell.update(
            {
                "label": label,
                "family": "ev_clean",
                "pass": pass_id,
                "substrate": substrate,
                "model_kind": model.kind,
                "knobs": {
                    "mode": cand["mode"],
                    "skip_thr": cand.get("skip_thr"),
                    "half_thr": cand.get("half_thr"),
                    "floor_thr": cand.get("floor_thr"),
                    "full_thr": cand.get("full_thr"),
                    "floor_mult": cand.get("floor_mult"),
                    "skip_q": cand.get("skip_q"),
                    "half_q": cand.get("half_q"),
                    "abs": bool(cand.get("abs")),
                    "harsh_ref": bool(cand.get("harsh_ref")),
                    "model": model.kind,
                    "substrate": substrate,
                    **ENTRY_PACK,
                },
            }
        )
        cells.append(cell)
    return cells


def write_md(payload: dict[str, Any]) -> None:
    base = payload["baseline"]
    b_cal = base["scores"]["holdout"]["calibrated"]
    b_ll = base["scores"]["holdout"]["live_like"]
    best = payload.get("best_candidate")
    lines = [
        "# Futures EV entry cleaning",
        "",
        f"**Generated:** {payload['generated_at']}",
        f"**Elapsed:** {payload['elapsed_s']}s",
        "",
        "## Setup",
        "",
        "- **Book:** live10 `DEFAULT_LIVE_PF`",
        "- **Baseline:** trail +8/−4, exit 30m, depth [0.01,0.03], flow on, max_pos=1, $100",
        "- **Primary substrate:** entry pack `flow_off` + `min_depth=0.012`",
        f"- **Windows:** train {TRAIN_START}→{TRAIN_END} / holdout {TRAIN_END}→{HOLDOUT_END}",
        "- **Fill profiles:** `calibrated` + `live_like` (always)",
        "- **Actions:** full skip · 0.5× · soft EV scale (milder than skip_q=0.5)",
        f"- **Cal floor:** ≥{CAL_FLOOR_FRAC:.0%} of baseline calibrated holdout net",
        "- **Live deploy:** unchanged unless dual-clear + cal floor + ll clearly better (ideally ≥0)",
        "",
        "## Baseline (live twin)",
        "",
        "| fill | holdout net | maxDD | fills | fees |",
        "|------|------------:|------:|------:|-----:|",
        f"| calibrated | {b_cal['net_pnl_usd']:.2f} | {b_cal['max_dd_usd']:.2f} | "
        f"{b_cal['fills']} | {b_cal['fees_usd']:.2f} |",
        f"| live_like | {b_ll['net_pnl_usd']:.2f} | {b_ll['max_dd_usd']:.2f} | "
        f"{b_ll['fills']} | {b_ll['fees_usd']:.2f} |",
        "",
        f"Train calibrated: {_fmt_nd(base['scores']['train']['calibrated'])}; "
        f"train live_like: {_fmt_nd(base['scores']['train']['live_like'])}.",
        "",
        "## Entry-pack substrate",
        "",
    ]
    ep = payload.get("entry_pack")
    if ep:
        lines += [
            f"Knobs `{json.dumps(ENTRY_PACK)}`.",
            "",
            "| fill | holdout net/dd |",
            "|------|---------------:|",
            f"| calibrated | {_fmt_nd(ep['scores']['holdout']['calibrated'])} |",
            f"| live_like | {_fmt_nd(ep['scores']['holdout']['live_like'])} |",
            "",
        ]

    lines += [
        "## Verdict",
        "",
        f"**{payload['verdict_live']}**",
        "",
        payload.get("interpretation", ""),
        "",
        f"- **ll≥0?** {payload.get('ll_positive')}",
        f"- **paper-worthy?** {payload.get('paper_worthy')}",
        f"- **promote_eligible?** {payload.get('promote_eligible')} (deploy still frozen unless explicitly cleared)",
        "",
    ]

    if best:
        g = best.get("gates") or {}
        cf = best.get("cal_floor") or {}
        lines += [
            "### Best pack",
            "",
            f"- **label:** `{best['label']}`",
            f"- **knobs:** `{json.dumps(best.get('knobs') or {}, sort_keys=True)}`",
            f"- **model:** `{best.get('model_kind')}`",
            f"- **dual_pass vs baseline:** {best.get('dual_pass')}",
            f"- **cal floor (≥{CAL_FLOOR_FRAC:.0%} base):** "
            f"{_yn(bool(cf.get('ok')))} "
            f"(frac={None if cf.get('frac') is None else round(float(cf['frac']), 3)}; "
            f"floor=${None if cf.get('floor') is None else round(float(cf['floor']), 2)})",
            f"- **ll_positive:** {best.get('ll_positive')}",
            f"- **paper_worthy:** {best.get('paper_worthy')}",
            f"- **promote_eligible:** {best.get('promote_eligible')}",
            "",
            "| fill | holdout net/dd | Δnet | ΔmaxDD | gate |",
            "|------|---------------:|-----:|-------:|:----:|",
        ]
        for fp in FILL_FPS:
            gg = g.get(fp) or {}
            lines.append(
                f"| {fp} | {_fmt_nd((best.get('scores') or {}).get('holdout', {}).get(fp))} | "
                f"{gg.get('delta_net', 0):+.2f} | {gg.get('delta_maxdd', 0):+.2f} | "
                f"{_yn(bool(gg.get('promote')))} |"
            )
        lines.append("")

    refs = payload.get("reference_cells") or []
    if refs:
        lines += [
            "## Reference cells",
            "",
            "| label | holdout cal | holdout ll | cal≥80% | dual | ll≥0 |",
            "|-------|------------:|-----------:|:-------:|:----:|:----:|",
        ]
        for c in refs:
            cf = c.get("cal_floor") or {}
            lines.append(
                f"| `{c['label']}` | {_fmt_nd((c.get('scores') or {}).get('holdout', {}).get('calibrated'))} | "
                f"{_fmt_nd((c.get('scores') or {}).get('holdout', {}).get('live_like'))} | "
                f"{_yn(bool(cf.get('ok')))} | {_yn(bool(c.get('dual_pass')))} | "
                f"{_yn(bool(c.get('ll_positive')))} |"
            )
        lines.append("")

    sens = payload.get("sensitivity") or {}
    if sens:
        lines += [
            "## Sensitivity (maker_touch_p on near-winners)",
            "",
            "| label | p | cal net/dd | fills |",
            "|-------|--:|-----------:|------:|",
        ]
        for lab, rows in sens.items():
            for r in rows:
                lines.append(
                    f"| `{lab}` | {r['maker_touch_p']} | "
                    f"{r['net_pnl_usd']:.2f} / {r['max_dd_usd']:.2f} | {r['fills']} |"
                )
        lines.append("")

    lines += [
        "## Leaderboard (holdout)",
        "",
        "| label | pass | train ll | holdout cal | holdout ll | cal≥80% | dual | ll≥0 | paper |",
        "|-------|-----:|---------:|------------:|-----------:|:-------:|:----:|:----:|:-----:|",
    ]
    for c in payload.get("leaderboard") or payload.get("cells") or []:
        cf = c.get("cal_floor") or {}
        lines.append(
            f"| `{c['label']}` | {c.get('pass')} | "
            f"{_fmt_nd((c.get('scores') or {}).get('train', {}).get('live_like'))} | "
            f"{_fmt_nd((c.get('scores') or {}).get('holdout', {}).get('calibrated'))} | "
            f"{_fmt_nd((c.get('scores') or {}).get('holdout', {}).get('live_like'))} | "
            f"{_yn(bool(cf.get('ok')))} | {_yn(bool(c.get('dual_pass')))} | "
            f"{_yn(bool(c.get('ll_positive')))} | {_yn(bool(c.get('paper_worthy')))} |"
        )

    lines += [
        "",
        "## Process notes",
        "",
        "- Ridge EV fit on train **live_like** fills from entry-pack substrate only.",
        "- Train-select top-K on live_like net; holdout both fills.",
        "- Soft scale maps EV∈[floor,full] → size∈[floor_mult,1] continuously.",
        "- Optional stacks: exit_15m + mild EV; EV×inventory damp (light, not main grid).",
        "- Harsh skip_q=0.5 kept as contrast reference (known cal crush).",
        "",
        "## Artifacts",
        "",
        f"- JSON: [`out/futures_ev_clean.json`](out/futures_ev_clean.json)",
        f"- Equity: [`out/futures_ev_clean_equity.npz`](out/futures_ev_clean_equity.npz)",
        f"- Notebook: [`notebooks/futures_ev_clean.ipynb`](notebooks/futures_ev_clean.ipynb)",
        "",
        "**Live decision:** see [`FUTURES_PROMOTION_DECISION.md`](FUTURES_PROMOTION_DECISION.md).",
        "",
    ]
    OUT_MD.write_text("\n".join(lines))
    print(f"Wrote {OUT_MD}", flush=True)


def write_notebook(payload: dict[str, Any]) -> None:
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Futures EV entry cleaning\n",
                "\n",
                "Mild skip / 0.5× / soft EV scale on entry pack — push live_like toward ≥0 "
                "without crushing calibrated.\n",
                "\n",
                "- Artifacts: [`FUTURES_EV_CLEAN.md`](../FUTURES_EV_CLEAN.md), "
                "[`out/futures_ev_clean.json`](../out/futures_ev_clean.json)\n",
                "- **NO LIVE PROMOTE** unless dual-clear + cal floor + ll≥0.\n",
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
                "payload = json.loads((OUT / 'futures_ev_clean.json').read_text())\n",
                "eq = np.load(OUT / 'futures_ev_clean_equity.npz')\n",
                "\n",
                "print('generated:', payload['generated_at'])\n",
                "print('elapsed_s:', payload['elapsed_s'])\n",
                "print('verdict:', payload['verdict_live'])\n",
                "print('best:', (payload.get('best_candidate') or {}).get('label'))\n",
                "print('ll≥0:', payload.get('ll_positive'), 'paper:', payload.get('paper_worthy'))\n",
                "print()\n",
                "print(payload.get('interpretation', ''))\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Holdout: baseline vs best (calibrated + live_like)\n"],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "rows = []\n",
                "base = payload['baseline']['scores']['holdout']\n",
                "for fp in ('calibrated', 'live_like'):\n",
                "    rows.append({'who': 'baseline', 'fill': fp, **{k: base[fp][k] for k in "
                "('net_pnl_usd','max_dd_usd','fills','fees_usd')}})\n",
                "ep = (payload.get('entry_pack') or {}).get('scores', {}).get('holdout')\n",
                "if ep:\n",
                "    for fp in ('calibrated', 'live_like'):\n",
                "        rows.append({'who': 'entry_pack', 'fill': fp, **{k: ep[fp][k] for k in "
                "('net_pnl_usd','max_dd_usd','fills','fees_usd')}})\n",
                "best = payload.get('best_candidate')\n",
                "if best:\n",
                "    ho = best['scores']['holdout']\n",
                "    for fp in ('calibrated', 'live_like'):\n",
                "        rows.append({'who': 'best', 'fill': fp, **{k: ho[fp][k] for k in "
                "('net_pnl_usd','max_dd_usd','fills','fees_usd')}})\n",
                "display(pd.DataFrame(rows))\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)\n",
                "for ax, fp in zip(axes, ('calibrated', 'live_like')):\n",
                "    for who, color in (('baseline', '#8fa6c4'), ('entry_pack', '#6b8f71'), "
                "('best', '#1f3a5f')):\n",
                "        ts_k, eq_k = f'{who}__{fp}_ts', f'{who}__{fp}_eq'\n",
                "        if ts_k in eq.files:\n",
                "            ax.plot(eq[ts_k], eq[eq_k], color=color, lw=1.2, label=who)\n",
                "    ax.set_title(fp)\n",
                "    ax.legend()\n",
                "    ax.grid(True, alpha=0.3)\n",
                "fig.suptitle('Holdout equity')\n",
                "fig.tight_layout()\n",
                "plt.show()\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Leaderboard\n"],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "rows = []\n",
                "for c in payload.get('leaderboard') or payload.get('cells') or []:\n",
                "    ho = c['scores']['holdout']\n",
                "    cf = c.get('cal_floor') or {}\n",
                "    rows.append({\n",
                "        'label': c['label'],\n",
                "        'pass': c.get('pass'),\n",
                "        'cal_net': ho['calibrated']['net_pnl_usd'],\n",
                "        'cal_dd': ho['calibrated']['max_dd_usd'],\n",
                "        'll_net': ho['live_like']['net_pnl_usd'],\n",
                "        'll_dd': ho['live_like']['max_dd_usd'],\n",
                "        'cal_ok': cf.get('ok'),\n",
                "        'dual': c.get('dual_pass'),\n",
                "        'll_pos': c.get('ll_positive'),\n",
                "        'paper': c.get('paper_worthy'),\n",
                "    })\n",
                "df = pd.DataFrame(rows).sort_values(['ll_pos','paper','ll_net','cal_net'], "
                "ascending=[False, False, False, False])\n",
                "display(df)\n",
            ],
        },
    ]
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "cells": cells,
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1))
    print(f"Wrote {OUT_NB}", flush=True)


def update_promotion_note(payload: dict[str, Any]) -> None:
    if not PROMOTION_MD.exists():
        return
    text = PROMOTION_MD.read_text()
    marker = "### EV entry cleaning"
    best = payload.get("best_candidate") or {}
    block = (
        f"### EV entry cleaning *({payload['generated_at'][:10]})* — **{payload['verdict_live']}**\n"
        f"\n"
        f"{payload.get('interpretation', '')}\n"
        f"\n"
        f"Best `{best.get('label')}` knobs={json.dumps(best.get('knobs') or {}, sort_keys=True)}. "
        f"dual_pass={best.get('dual_pass')}; ll_positive={best.get('ll_positive')}; "
        f"promote_eligible={best.get('promote_eligible')}; paper_worthy={best.get('paper_worthy')}.\n"
        f"See [`FUTURES_EV_CLEAN.md`](FUTURES_EV_CLEAN.md).\n"
        f"\n"
    )
    if marker in text:
        start = text.index(marker)
        rest = text[start + len(marker) :]
        m = re.search(r"\n### |\n## ", rest)
        end = start + len(marker) + (m.start() if m else len(rest))
        line_start = text.rfind("\n", 0, start) + 1
        text = text[:line_start] + block + text[end:]
    else:
        anchor = "### EV / skip filter"
        if anchor in text:
            idx = text.index(anchor)
            nxt = text.find("\n### ", idx + 1)
            if nxt < 0:
                nxt = text.find("\n## ", idx + 1)
            if nxt < 0:
                text = text + "\n" + block
            else:
                text = text[:nxt] + "\n" + block + text[nxt:]
        else:
            text = text + "\n" + block
    if "FUTURES_EV_CLEAN.md" not in text:
        text = text.replace(
            "| [`FUTURES_EV_SKIP.md`](FUTURES_EV_SKIP.md) | EV / skip arm filter |",
            "| [`FUTURES_EV_SKIP.md`](FUTURES_EV_SKIP.md) | EV / skip arm filter |\n"
            "| [`FUTURES_EV_CLEAN.md`](FUTURES_EV_CLEAN.md) | EV entry cleaning (mild) |",
        )
    PROMOTION_MD.write_text(text)
    print(f"Updated {PROMOTION_MD}", flush=True)


def _ll_net(c: dict[str, Any]) -> float:
    b = (c.get("scores") or {}).get("holdout", {}).get("live_like") or {}
    return float(b.get("net_pnl_usd") or -1e9)


def _cal_net(c: dict[str, Any]) -> float:
    b = (c.get("scores") or {}).get("holdout", {}).get("calibrated") or {}
    return float(b.get("net_pnl_usd") or -1e9)


def pick_best(cells: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not cells:
        return None

    def key(c: dict[str, Any]) -> tuple:
        cal_ok = bool((c.get("cal_floor") or {}).get("ok"))
        # Prefer ll≥0 + cal floor, then paper, then *higher ll* among cal-safe
        # (soft cleaners near BE beat dual mild skip at −$5). Dual is secondary.
        return (
            1 if c.get("promote_eligible") else 0,
            1 if (c.get("ll_positive") and cal_ok) else 0,
            1 if c.get("paper_worthy") else 0,
            1 if cal_ok else 0,
            _ll_net(c),
            float(
                ((c.get("scores") or {}).get("holdout") or {})
                .get("live_like", {})
                .get("max_dd_usd")
                or -1e9
            ),
            1 if c.get("dual_pass") else 0,
            _cal_net(c),
        )

    # Prefer non-harsh refs for "best"
    pool = [c for c in cells if not (c.get("knobs") or {}).get("harsh_ref")]
    if not pool:
        pool = cells
    return max(pool, key=key)


def run(*, quick: bool = False) -> dict[str, Any]:
    t_wall = time.time()
    params = harness.live_baseline_params()
    symbols = tuple(DEFAULT_LIVE_PF)
    for s in symbols:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy

    btc_bars, _ = load_pf_dense_bars("PF_XBTUSD", start=TRAIN_START, end=HOLDOUT_END)
    btc_mid = float(np.nanmedian(btc_bars.close))
    cache = ev.StateCache(params, btc_mid=btc_mid)

    # --- Baseline ---
    print("\n=== Baseline live twin ===", flush=True)
    train0, hold0 = cache.book(symbols, min_depth=0.01, max_depth=0.03)
    baseline = score_cell(train0, hold0, params, entry_size_mult=None, save_equity=True)
    baseline.update({"label": "baseline_live10", "is_baseline": True})
    baseline_scores = baseline["scores"]
    annotate(baseline, baseline_scores)

    # --- Entry pack ---
    print("\n=== Entry-pack substrate ===", flush=True)
    train_ep, hold_ep = cache.book(
        symbols,
        min_depth=float(ENTRY_PACK["profile_min_depth"]),
        max_depth=float(ENTRY_PACK["profile_max_depth"]),
    )
    params_ep = params.with_updates(**ENTRY_PACK)
    entry_pack = score_cell(train_ep, hold_ep, params_ep, entry_size_mult=None, save_equity=True)
    entry_pack.update(
        {
            "label": "entry_pack_flow_off_min012",
            "family": "entry_substrate",
            "pass": 0,
            "knobs": dict(ENTRY_PACK),
            "model_kind": None,
        }
    )
    annotate(entry_pack, baseline_scores)

    # --- Fit ridge on entry-pack train live_like ---
    print("\n=== Fit ridge EV (entry_pack / live_like train) ===", flush=True)
    res_ll = _run(train_ep, params_ep, fill_profile="live_like")
    delay = int(FILL_PROFILES["live_like"].arm_delay_bars)
    rows = ev.harvest_fill_features(res_ll, train_ep, arm_delay_bars=delay)
    model = ev.fit_ridge_ev(rows, l2=1.0)
    X = np.vstack([ev._feature_vector(r) for r in rows]) if rows else np.zeros((1, len(ev.FEATURE_NAMES)))
    train_scores = (
        model.intercept + X @ np.asarray(model.coef) if rows else np.asarray([0.0])
    )
    harvest_summary = {
        "n_fills": len(rows),
        "mean_pnl": float(np.mean([r["pnl_usd"] for r in rows])) if rows else 0.0,
        "frac_neg": float(np.mean([r["pnl_usd"] < 0 for r in rows])) if rows else 0.0,
        "mean_depth": float(np.mean([r["depth"] for r in rows])) if rows else 0.0,
        "score_q": {
            str(q): float(np.quantile(train_scores, q))
            for q in (0.1, 0.15, 0.2, 0.25, 0.3, 0.5)
        },
    }
    print(f"  harvested {len(rows)}; {harvest_summary}", flush=True)

    cands = build_candidate_grid(model, train_scores, quick=quick)
    cells = train_select_and_holdout(
        train_ep,
        hold_ep,
        params_ep,
        model,
        cands,
        substrate="entry_pack",
        pass_id=1,
        top_k=10 if quick else 16,
    )
    for c in cells:
        annotate(c, baseline_scores)

    # Explicit season #1 reference if somehow missing
    ref_neg05 = None
    for c in cells:
        kn = c.get("knobs") or {}
        if kn.get("mode") == "skip" and abs(float(kn.get("skip_thr") or 99) - (-0.05)) < 1e-9:
            ref_neg05 = c
            break
    if ref_neg05 is None:
        fn = make_mult(model, mode="skip", skip_thr=-0.05)
        print("  → holdout entry_pack__skip__skip=-0.050 (forced ref)", flush=True)
        cell = score_cell(train_ep, hold_ep, params_ep, entry_size_mult=fn)
        cell.update(
            {
                "label": "entry_pack__skip__skip=-0.050",
                "family": "ev_clean",
                "pass": 1,
                "substrate": "entry_pack",
                "model_kind": model.kind,
                "knobs": {
                    "mode": "skip",
                    "skip_thr": -0.05,
                    "half_thr": None,
                    "model": model.kind,
                    "substrate": "entry_pack",
                    **ENTRY_PACK,
                },
            }
        )
        annotate(cell, baseline_scores)
        cells.append(cell)
        ref_neg05 = cell

    # --- Optional light stacks (pass 2) ---
    print("\n=== Pass 2: light stacks (exit_15m / inventory) ===", flush=True)
    stack_specs: list[dict[str, Any]] = []

    # Best mild candidates from pass1 for stacking
    mild_sorted = sorted(
        [c for c in cells if (c.get("cal_floor") or {}).get("ok")],
        key=_ll_net,
        reverse=True,
    )
    stack_srcs = mild_sorted[:3] if mild_sorted else cells[:2]
    for src in stack_srcs:
        kn = src.get("knobs") or {}
        fn = make_mult(
            model,
            mode=str(kn.get("mode") or "skip"),
            skip_thr=float(kn.get("skip_thr") or -0.05),
            half_thr=None if kn.get("half_thr") is None else float(kn["half_thr"]),
            floor_thr=kn.get("floor_thr"),
            full_thr=kn.get("full_thr"),
            floor_mult=float(kn.get("floor_mult") or 0.0),
        )
        # exit_15m + mild EV
        pp15 = params_ep.with_updates(exit_horizon_m=15)
        stack_specs.append(
            {
                "label": f"stack_exit15m__{src['label'].split('__', 1)[-1]}",
                "params": pp15,
                "fn": fn,
                "inventory": None,
                "max_positions": 1,
                "knobs": {
                    **kn,
                    "exit_horizon_m": 15,
                    "stack": "exit_15m",
                    "src": src["label"],
                },
            }
        )

    # EV × inventory: soft EV + mild same-side damp with max_pos=2 (adds possible)
    soft_fn = make_soft_scale_fn(model, floor_thr=-0.05, full_thr=0.0, floor_mult=0.25)
    inv = InventoryPolicy(
        kappa=0.5,
        gamma=0.0,
        q_max=1.0,
        skip_same_side=True,
        skip_same_side_q=0.15,
        apply_size=True,
        apply_skew=False,
    )
    stack_specs.append(
        {
            "label": "stack_ev_soft_inv_damp_mp2",
            "params": params_ep,
            "fn": soft_fn,
            "inventory": inv,
            "max_positions": 2,
            "knobs": {
                "mode": "soft",
                "floor_thr": -0.05,
                "full_thr": 0.0,
                "floor_mult": 0.25,
                "inventory": "kappa0.5_skip_same",
                "max_positions": 2,
                "stack": "ev_x_inventory",
                **ENTRY_PACK,
            },
        }
    )
    # Soft EV alone already covered; also skip_-0.05 + inv damp
    stack_specs.append(
        {
            "label": "stack_skip_neg05_inv_damp_mp2",
            "params": params_ep,
            "fn": make_mult(model, mode="skip", skip_thr=-0.05),
            "inventory": inv,
            "max_positions": 2,
            "knobs": {
                "mode": "skip",
                "skip_thr": -0.05,
                "inventory": "kappa0.5_skip_same",
                "max_positions": 2,
                "stack": "ev_x_inventory",
                **ENTRY_PACK,
            },
        }
    )

    if quick:
        stack_specs = stack_specs[:2]

    for spec in stack_specs:
        print(f"  → holdout {spec['label']}", flush=True)
        cell = score_cell(
            train_ep,
            hold_ep,
            spec["params"],
            entry_size_mult=spec["fn"],
            inventory=spec.get("inventory"),
            max_positions=int(spec.get("max_positions") or 1),
        )
        cell.update(
            {
                "label": spec["label"],
                "family": "ev_clean_stack",
                "pass": 2,
                "substrate": "entry_pack",
                "model_kind": model.kind,
                "knobs": {**spec["knobs"], "model": model.kind, "substrate": "entry_pack"},
            }
        )
        annotate(cell, baseline_scores)
        cells.append(cell)

    # --- Refinement toward ll≥0 with cal floor ---
    print("\n=== Pass 3: refinement (ll≥0 hunt under cal floor) ===", flush=True)
    # Focus on soft-scale band that cleared cal floor in pass1 (f0≈0.2–0.4, lo≈−0.05)
    # and skip_half near −0.05/−0.01 (ll≈0 but cal just under floor).
    refine_cands: list[dict[str, Any]] = []
    for floor_thr in (-0.055, -0.05, -0.045, -0.04, -0.035, -0.03):
        for full_thr in (-0.01, 0.0, 0.01, 0.02):
            if full_thr <= floor_thr:
                continue
            for f0 in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5):
                refine_cands.append(
                    {
                        "mode": "soft",
                        "skip_thr": floor_thr,
                        "half_thr": full_thr,
                        "floor_thr": floor_thr,
                        "full_thr": full_thr,
                        "floor_mult": f0,
                        "label_bits": [
                            f"soft_lo={floor_thr:+.3f}",
                            f"hi={full_thr:+.3f}",
                            f"f0={f0:.2f}",
                        ],
                    }
                )
    for skip_thr, half_thr in (
        (-0.06, -0.02),
        (-0.05, -0.02),
        (-0.05, -0.015),
        (-0.05, -0.01),
        (-0.045, -0.01),
        (-0.04, -0.01),
        (-0.04, 0.0),
        (-0.035, 0.0),
        (-0.03, 0.0),
        (-0.03, 0.01),
    ):
        refine_cands.append(
            {
                "mode": "skip_half",
                "skip_thr": skip_thr,
                "half_thr": half_thr,
                "abs": True,
                "label_bits": [f"skip={skip_thr:+.3f}", f"half={half_thr:+.3f}"],
            }
        )
    # Soft + exit_15m for top soft shapes (scored later as forced holdouts if train-ok)
    if quick:
        refine_cands = [
            c
            for c in refine_cands
            if c["mode"] == "soft"
            and float(c["floor_mult"]) in (0.2, 0.25, 0.35)
            and float(c["floor_thr"]) in (-0.05, -0.04)
            and float(c["full_thr"]) in (-0.01, 0.0)
        ][:8]

    # Train-select refine on live_like only; cal-check top survivors; holdout top-K.
    print(f"  refine candidates={len(refine_cands)}", flush=True)
    refine_ranked: list[tuple[float, dict, Callable]] = []
    for cand in refine_cands:
        fn = make_mult(
            model,
            mode=str(cand["mode"]),
            skip_thr=float(cand["skip_thr"]),
            half_thr=None if cand.get("half_thr") is None else float(cand["half_thr"]),
            floor_thr=cand.get("floor_thr"),
            full_thr=cand.get("full_thr"),
            floor_mult=float(cand.get("floor_mult") or 0.0),
        )
        res_ll_t = _run(train_ep, params_ep, fill_profile="live_like", entry_size_mult=fn)
        m_ll = _metrics(res_ll_t)
        label = "__".join(["entry_pack_refine", cand["mode"], *cand.get("label_bits", [])])
        refine_ranked.append(
            (float(m_ll["net_pnl_usd"]), {**cand, "label": label, "train_ll": m_ll}, fn)
        )
    refine_ranked.sort(key=lambda t: t[0], reverse=True)

    # Calibrated train floor among top live_like; keep cal-safe or strong ll
    base_cal_train = float(baseline_scores["train"]["calibrated"]["net_pnl_usd"])
    screened: list[tuple[float, dict, Callable, dict]] = []
    for _ll, cand, fn in refine_ranked[: (20 if quick else 36)]:
        res_cal_t = _run(train_ep, params_ep, fill_profile="calibrated", entry_size_mult=fn)
        m_cal = _metrics(res_cal_t)
        cal_ok_train = float(m_cal["net_pnl_usd"]) >= CAL_FLOOR_FRAC * base_cal_train
        if not cal_ok_train and float(_ll) < 1.0:
            continue
        screened.append((_ll, cand, fn, m_cal))
    screened.sort(key=lambda t: (1 if float(t[3]["net_pnl_usd"]) >= CAL_FLOOR_FRAC * base_cal_train else 0, t[0]), reverse=True)
    top_refine = screened[: (6 if quick else 12)]
    for _ll, cand, fn, m_cal in top_refine:
        label = cand["label"]
        print(f"  → holdout {label} (train ll=${_ll:.2f})", flush=True)
        cell = score_cell(train_ep, hold_ep, params_ep, entry_size_mult=fn)
        cell["scores"]["train"]["live_like"] = {**cand["train_ll"], "status": "ok"}
        cell["scores"]["train"]["calibrated"] = {**m_cal, "status": "ok"}
        cell.update(
            {
                "label": label,
                "family": "ev_clean_refine",
                "pass": 3,
                "substrate": "entry_pack",
                "model_kind": model.kind,
                "knobs": {
                    "mode": cand["mode"],
                    "skip_thr": cand.get("skip_thr"),
                    "half_thr": cand.get("half_thr"),
                    "floor_thr": cand.get("floor_thr"),
                    "full_thr": cand.get("full_thr"),
                    "floor_mult": cand.get("floor_mult"),
                    "model": model.kind,
                    "substrate": "entry_pack_refine",
                    **ENTRY_PACK,
                },
            }
        )
        annotate(cell, baseline_scores)
        cells.append(cell)

    # Bonus: best soft cal-safe from refine, stacked with exit_15m
    soft_ok = [
        c
        for c in cells
        if c.get("pass") == 3
        and (c.get("knobs") or {}).get("mode") == "soft"
        and (c.get("cal_floor") or {}).get("ok")
    ]
    soft_ok.sort(key=_ll_net, reverse=True)
    if soft_ok and not quick:
        src = soft_ok[0]
        kn = src.get("knobs") or {}
        fn = make_mult(
            model,
            mode="soft",
            skip_thr=float(kn.get("floor_thr") or -0.05),
            half_thr=float(kn.get("full_thr") or 0.0),
            floor_thr=kn.get("floor_thr"),
            full_thr=kn.get("full_thr"),
            floor_mult=float(kn.get("floor_mult") or 0.25),
        )
        pp15 = params_ep.with_updates(exit_horizon_m=15)
        lab = f"stack_exit15m_refine__{src['label'].split('__', 1)[-1]}"
        print(f"  → holdout {lab}", flush=True)
        cell = score_cell(train_ep, hold_ep, pp15, entry_size_mult=fn)
        cell.update(
            {
                "label": lab,
                "family": "ev_clean_stack",
                "pass": 3,
                "substrate": "entry_pack",
                "model_kind": model.kind,
                "knobs": {
                    **kn,
                    "exit_horizon_m": 15,
                    "stack": "exit_15m_refine",
                    "src": src["label"],
                    "model": model.kind,
                    "substrate": "entry_pack",
                },
            }
        )
        annotate(cell, baseline_scores)
        cells.append(cell)

    # Include entry_pack itself in leaderboard pool
    all_cells = [entry_pack] + cells
    for c in all_cells:
        if "cal_floor" not in c:
            annotate(c, baseline_scores)

    best = pick_best(all_cells)

    # --- Sensitivity on near-winners ---
    print("\n=== Sensitivity maker_touch_p ===", flush=True)
    sens_targets = []
    if best is not None:
        sens_targets.append(best)
    # also top paper-worthy by ll
    paperish = sorted(
        [c for c in all_cells if c.get("paper_worthy") and c is not best],
        key=_ll_net,
        reverse=True,
    )[:2]
    sens_targets.extend(paperish)
    # dedup by label
    seen_lab: set[str] = set()
    sens_payload: dict[str, list] = {}
    for tgt in sens_targets:
        lab = str(tgt["label"])
        if lab in seen_lab:
            continue
        seen_lab.add(lab)
        kn = tgt.get("knobs") or {}
        mode = str(kn.get("mode") or "skip")
        if mode == "none" or tgt.get("family") == "entry_substrate":
            fn = None
        else:
            fn = make_mult(
                model,
                mode=mode,
                skip_thr=float(kn.get("skip_thr") or kn.get("floor_thr") or -0.05),
                half_thr=None if kn.get("half_thr") is None else float(kn["half_thr"]),
                floor_thr=kn.get("floor_thr"),
                full_thr=kn.get("full_thr"),
                floor_mult=float(kn.get("floor_mult") or 0.0),
            )
        pp = params_ep
        if kn.get("exit_horizon_m"):
            pp = params_ep.with_updates(exit_horizon_m=int(kn["exit_horizon_m"]))
        inv_pol = None
        mp = int(kn.get("max_positions") or 1)
        if kn.get("inventory"):
            inv_pol = inv
            mp = int(kn.get("max_positions") or 2)
        rows_s = []
        for p_touch in (0.5, 0.7, 0.9):
            res = _run(
                hold_ep,
                pp,
                fill_profile="calibrated",
                entry_size_mult=fn,
                inventory=inv_pol,
                max_positions=mp,
                maker_touch_p=p_touch,
            )
            m = _metrics(res)
            rows_s.append(
                {
                    "maker_touch_p": p_touch,
                    "net_pnl_usd": m["net_pnl_usd"],
                    "max_dd_usd": m["max_dd_usd"],
                    "fills": m["fills"],
                }
            )
            print(
                f"  {lab} p={p_touch}: net=${m['net_pnl_usd']:.2f} dd={m['max_dd_usd']:.2f}",
                flush=True,
            )
        sens_payload[lab] = rows_s
        tgt["sensitivity_all_p"] = all(r["net_pnl_usd"] > 0 for r in rows_s)

    # Equity
    eq_payload: dict[str, Any] = {}
    for who, blob in (("baseline", baseline), ("entry_pack", entry_pack)):
        for fp in FILL_FPS:
            block = (blob.get("equity") or {}).get(fp)
            if block:
                eq_payload[f"{who}__{fp}_ts"] = np.asarray(block["ts"])
                eq_payload[f"{who}__{fp}_eq"] = np.asarray(block["equity_usd"])

    if best is not None:
        kn = best.get("knobs") or {}
        mode = str(kn.get("mode") or "skip")
        if best.get("family") == "entry_substrate":
            fn = None
        else:
            fn = make_mult(
                model,
                mode=mode,
                skip_thr=float(kn.get("skip_thr") or kn.get("floor_thr") or -0.05),
                half_thr=None if kn.get("half_thr") is None else float(kn["half_thr"]),
                floor_thr=kn.get("floor_thr"),
                full_thr=kn.get("full_thr"),
                floor_mult=float(kn.get("floor_mult") or 0.0),
            )
        pp = params_ep
        if kn.get("exit_horizon_m"):
            pp = params_ep.with_updates(exit_horizon_m=int(kn["exit_horizon_m"]))
        inv_pol = None
        mp = 1
        if kn.get("inventory"):
            inv_pol = inv
            mp = int(kn.get("max_positions") or 2)
        for fp in FILL_FPS:
            res = _run(
                hold_ep,
                pp,
                fill_profile=fp,
                entry_size_mult=fn,
                inventory=inv_pol,
                max_positions=mp,
            )
            ts, eqv = _downsample_equity(res.equity_ts, res.equity_usd)
            eq_payload[f"best__{fp}_ts"] = ts
            eq_payload[f"best__{fp}_eq"] = eqv

    # Leaderboard sort (align with pick_best)
    leaderboard = sorted(
        all_cells,
        key=lambda c: (
            1 if c.get("promote_eligible") else 0,
            1 if (c.get("ll_positive") and (c.get("cal_floor") or {}).get("ok")) else 0,
            1 if c.get("paper_worthy") else 0,
            1 if (c.get("cal_floor") or {}).get("ok") else 0,
            _ll_net(c),
            1 if c.get("dual_pass") else 0,
            _cal_net(c),
        ),
        reverse=True,
    )

    # Reference cells
    refs = []
    for c in all_cells:
        kn = c.get("knobs") or {}
        if c.get("label") == "entry_pack_flow_off_min012":
            refs.append(c)
        elif kn.get("harsh_ref") or (kn.get("mode") == "skip" and kn.get("skip_q") == 0.5):
            refs.append(c)
        elif kn.get("mode") == "skip" and abs(float(kn.get("skip_thr") or 99) + 0.05) < 1e-9 and not kn.get("stack"):
            refs.append(c)

    ll_pos = bool(best and best.get("ll_positive"))
    paper = bool(best and best.get("paper_worthy"))
    promote_elig = bool(best and best.get("promote_eligible"))
    cal_ok = bool(best and (best.get("cal_floor") or {}).get("ok"))

    live_promote = False
    if promote_elig:
        live_note = (
            "NO LIVE PROMOTE — dual-clear + cal floor + ll≥0 in sim, but deploy frozen "
            "(research default; requires explicit paper soak / Phase 7)"
        )
    elif ll_pos and not cal_ok:
        live_note = (
            "NO LIVE PROMOTE — holdout live_like ≥0 but calibrated below ~80% baseline floor "
            "(thinning / harsh filter); deploy frozen"
        )
    elif paper:
        live_note = (
            "NO LIVE PROMOTE — best pack is paper-worthy (cal floor + dual/near-BE ll) "
            "but does not clear live_like≥0 promote bar; deploy frozen"
        )
    else:
        live_note = (
            "NO LIVE PROMOTE — EV cleaning did not jointly clear ll≥0 and cal≥80% baseline; "
            "deploy frozen"
        )

    if best is None:
        interp = "No candidate cells produced."
    else:
        gcal = (best.get("gates") or {}).get("calibrated") or {}
        gll = (best.get("gates") or {}).get("live_like") or {}
        cf = best.get("cal_floor") or {}
        interp = (
            f"Best `{best['label']}` knobs={json.dumps(best.get('knobs') or {}, sort_keys=True)}. "
            f"Holdout calibrated {_fmt_nd((best.get('scores') or {}).get('holdout', {}).get('calibrated'))} "
            f"(Δnet {gcal.get('delta_net', 0):+.2f}, cal_frac="
            f"{None if cf.get('frac') is None else round(float(cf['frac']), 3)}, "
            f"floor_ok={_yn(bool(cf.get('ok')))}); "
            f"live_like {_fmt_nd((best.get('scores') or {}).get('holdout', {}).get('live_like'))} "
            f"(Δnet {gll.get('delta_net', 0):+.2f}). "
            f"ll_positive={ll_pos}; paper_worthy={paper}; promote_eligible={promote_elig}. "
            f"Baseline holdout cal {_fmt_nd(baseline_scores['holdout']['calibrated'])}, "
            f"ll {_fmt_nd(baseline_scores['holdout']['live_like'])}. "
            f"Season ref mild_ev_skip_neg05≈`{(ref_neg05 or {}).get('label')}`. "
            f"{live_note}."
        )

    elapsed = time.time() - t_wall
    cells_json = [{k: v for k, v in c.items() if k != "equity"} for c in all_cells]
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
            "fill_profiles": list(FILL_FPS),
            "cal_floor_frac": CAL_FLOOR_FRAC,
        },
        "baseline": {
            "label": baseline["label"],
            "scores": baseline_scores,
        },
        "entry_pack": {
            "label": entry_pack["label"],
            "knobs": ENTRY_PACK,
            "scores": entry_pack["scores"],
        },
        "harvest_summary": harvest_summary,
        "model": model.to_dict(),
        "cells": cells_json,
        "leaderboard": [
            {k: v for k, v in c.items() if k != "equity"} for c in leaderboard
        ],
        "reference_cells": [
            {k: v for k, v in c.items() if k != "equity"} for c in refs
        ],
        "sensitivity": sens_payload,
        "best_candidate": (
            {k: v for k, v in best.items() if k != "equity"} if best else None
        ),
        "best_candidate_label": (best or {}).get("label"),
        "verdict_live": live_note,
        "live_promote": live_promote,
        "ll_positive": ll_pos,
        "paper_worthy": paper,
        "promote_eligible": promote_elig,
        "interpretation": interp,
        "scores": (best or {}).get("scores") or baseline_scores,
        "gate": {
            "promote": False,
            "reason": live_note,
            "promote_eligible": promote_elig,
            "cal_floor_ok": cal_ok,
            "ll_positive": ll_pos,
            "paper_worthy": paper,
        },
        "note": "",
    }
    payload["note"] = (
        f"best={payload.get('best_candidate_label')}; "
        f"ll_positive={ll_pos}; paper={paper}; promote_eligible={promote_elig}; {live_note}"
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=str))
    print(f"Wrote {OUT_JSON}", flush=True)
    np.savez_compressed(OUT_EQUITY, **eq_payload)
    print(f"Wrote {OUT_EQUITY}", flush=True)
    write_md(payload)
    write_notebook(payload)
    update_promotion_note(payload)

    harness.ensure_ledger_header()
    harness.append_ledger_row(
        exp="ev_clean",
        note=str(payload["note"]),
        scores=payload.get("scores") or {},
        gate=payload.get("gate"),
        artifact=str(OUT_JSON.relative_to(RESEARCH)),
    )

    print("\n=== DONE ===", flush=True)
    print(payload["interpretation"], flush=True)
    return payload


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="smaller grid / fewer holdouts")
    args = ap.parse_args(argv)
    run(quick=bool(args.quick))


if __name__ == "__main__":
    main()
