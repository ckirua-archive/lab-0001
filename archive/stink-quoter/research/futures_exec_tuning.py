#!/usr/bin/env python3
"""Futures execution tuning: re-arm cooldown / don't-chase / mid-walk cancel.

Implements autopsy top-3 hooks as real sim knobs (see ``stink_quoter.futures.sim``):
  - ``rearm_cooldown_s_after_trail``  (sweep 30/60/120/180/300)
  - ``min_rearm_gap_s``               (sweep 15/30/60)  — don't chase
  - ``arm_cancel_mid_walk_bps``       (sweep 15/25/40)  — mid walks into quote

Train-select, holdout-score under calibrated AND live_like vs live10 baseline.
Optional stack on entry_pack (flow_off + min_depth=0.012).

Offline only — does not touch live systemd / env. Default promote = NO.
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
OUT_JSON = OUT_DIR / "futures_exec_tuning.json"
OUT_EQUITY = OUT_DIR / "futures_exec_tuning_equity.npz"
OUT_MD = RESEARCH / "FUTURES_EXEC_TUNING.md"
OUT_NB = RESEARCH / "notebooks" / "futures_exec_tuning.ipynb"

TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END

FILL_PROFILES = ("calibrated", "live_like")
SENSITIVITY_P = (0.5, 0.7, 0.9)

COOLDOWN_GRID = (30.0, 60.0, 120.0, 180.0, 300.0)
DONT_CHASE_GRID = (15.0, 30.0, 60.0)
MID_WALK_GRID = (15.0, 25.0, 40.0)

# entry_pack substrate from FUTURES_ENTRY_GATES.md
ENTRY_PACK = {
    "sell_flow_arm": False,
    "profile_min_depth": 0.012,
    "profile_max_depth": 0.03,
}

CLEAR_LL_NET = 0.5  # dual-pass clarity floor ($ live_like Δnet)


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
    exec_kw: dict[str, Any] | None = None,
):
    pp = params.with_updates(max_positions=1)
    if maker_touch_p is not None:
        fp: Any = resolve_fill_profile("calibrated", maker_touch_p=float(maker_touch_p))
    else:
        fp = fill_profile
    kw = dict(exec_kw or {})
    return run_futures_backtest(
        states,
        pp,
        mode="both",
        costs=default_cost_model(),
        leverage=1.0,
        max_positions_global=1,
        fill_profile=fp,
        **kw,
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
    exec_kw: dict[str, Any],
    fill_profiles: tuple[str, ...] = FILL_PROFILES,
    save_equity: bool = False,
) -> dict[str, Any]:
    scores: dict[str, Any] = {"train": {}, "holdout": {}}
    equity: dict[str, Any] = {}
    for split_name, split_states in (("train", train_st), ("holdout", hold_st)):
        for fp in fill_profiles:
            res = _run(split_states, params, fill_profile=fp, exec_kw=exec_kw)
            m = _metrics(res)
            m["status"] = "ok"
            m["notes"] = str(getattr(res, "notes", "") or "")
            scores[split_name][fp] = m
            print(
                f"       {split_name}/{fp}: fills={m['fills']} net=${m['net_pnl_usd']:.2f} "
                f"maxDD={m['max_dd_usd']:.2f}",
                flush=True,
            )
            if save_equity and split_name == "holdout":
                ts, eq = _downsample_equity(res.equity_ts, res.equity_usd)
                equity[fp] = {"ts": ts, "equity_usd": eq}
    out: dict[str, Any] = {"scores": scores, "exec_kw": dict(exec_kw)}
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
    cell["dual_pass"] = bool(
        gates["calibrated"].get("promote") and gates["live_like"].get("promote")
    )
    return cell


def _fmt_nd(block: dict[str, Any] | None) -> str:
    if not block or block.get("status") != "ok":
        return "pending"
    return f"{block['net_pnl_usd']:.2f} / {block['max_dd_usd']:.2f}"


def _yn(ok: bool) -> str:
    return "Y" if ok else "N"


def _label_exec(exec_kw: dict[str, Any], *, substrate: str = "baseline") -> str:
    bits = [substrate]
    if exec_kw.get("rearm_cooldown_s_after_trail"):
        bits.append(f"cool={exec_kw['rearm_cooldown_s_after_trail']:.0f}s")
    if exec_kw.get("min_rearm_gap_s"):
        bits.append(f"gap={exec_kw['min_rearm_gap_s']:.0f}s")
    if exec_kw.get("arm_cancel_mid_walk_bps"):
        bits.append(f"walk={exec_kw['arm_cancel_mid_walk_bps']:.0f}bps")
    if len(bits) == 1:
        bits.append("none")
    return "__".join(bits)


def score_baseline(cache: StateCache, symbols: tuple[str, ...], params) -> dict[str, Any]:
    print("\n=== Baseline live twin ===", flush=True)
    train, hold = cache.book(symbols, min_depth=0.01, max_depth=0.03)
    cell = score_cell(train, hold, params, exec_kw={}, save_equity=True)
    cell["label"] = "baseline"
    cell["family"] = "baseline"
    cell["substrate"] = "baseline"
    return cell


def score_entry_pack_baseline(
    cache: StateCache, symbols: tuple[str, ...], params
) -> dict[str, Any]:
    print("\n=== Entry-pack substrate (flow_off + min_depth=0.012) ===", flush=True)
    train, hold = cache.book(
        symbols,
        min_depth=float(ENTRY_PACK["profile_min_depth"]),
        max_depth=float(ENTRY_PACK["profile_max_depth"]),
    )
    pp = params.with_updates(**ENTRY_PACK)
    cell = score_cell(train, hold, pp, exec_kw={}, save_equity=True)
    cell["label"] = "entry_pack"
    cell["family"] = "substrate"
    cell["substrate"] = "entry_pack"
    cell["param_knobs"] = dict(ENTRY_PACK)
    return cell


def univariate_sweep(
    cache: StateCache,
    symbols: tuple[str, ...],
    params,
    *,
    family: str,
    key: str,
    grid: tuple[float, ...],
    substrate: str,
    baseline_scores: dict[str, Any],
) -> list[dict[str, Any]]:
    print(f"\n=== Univariate {family} on {substrate} ===", flush=True)
    if substrate == "entry_pack":
        train, hold = cache.book(
            symbols,
            min_depth=float(ENTRY_PACK["profile_min_depth"]),
            max_depth=float(ENTRY_PACK["profile_max_depth"]),
        )
        run_p = params.with_updates(**ENTRY_PACK)
    else:
        train, hold = cache.book(symbols, min_depth=0.01, max_depth=0.03)
        run_p = params

    cells: list[dict[str, Any]] = []
    for val in grid:
        exec_kw = {key: float(val)}
        label = _label_exec(exec_kw, substrate=substrate)
        print(f"  → {label}", flush=True)
        cell = score_cell(train, hold, run_p, exec_kw=exec_kw)
        cell["label"] = label
        cell["family"] = family
        cell["substrate"] = substrate
        cell["knobs"] = dict(exec_kw)
        apply_gates(cell, baseline_scores)
        cells.append(cell)
    return cells


def refine_combos(
    cache: StateCache,
    symbols: tuple[str, ...],
    params,
    *,
    uni_cells: list[dict[str, Any]],
    substrate: str,
    baseline_scores: dict[str, Any],
    top_k: int = 2,
) -> list[dict[str, Any]]:
    """Combine near-winners carefully — cooldown ⊇ don't-chase when exit=trail.

    Prefer: best cooldown alone, best mid-walk alone, best gap alone,
    then cooldown+mid_walk and gap+mid_walk (not cooldown+gap unless gap > cool).
    """
    print(f"\n=== Refine combos on {substrate} ===", flush=True)
    by_fam: dict[str, list[dict[str, Any]]] = {"cooldown": [], "dont_chase": [], "mid_walk": []}
    for c in uni_cells:
        if c.get("substrate") != substrate:
            continue
        fam = c.get("family")
        if fam in by_fam:
            by_fam[fam].append(c)

    def _top(fam: str) -> list[dict[str, Any]]:
        rows = sorted(by_fam[fam], key=lambda x: _train_net(x), reverse=True)
        return rows[:top_k]

    cool_top = _top("cooldown")
    gap_top = _top("dont_chase")
    walk_top = _top("mid_walk")

    combos: list[dict[str, Any]] = []

    def _add(exec_kw: dict[str, Any], note: str) -> None:
        combos.append({"exec_kw": dict(exec_kw), "note": note})

    for c in cool_top:
        _add(c["knobs"], "top cooldown")
    for c in gap_top:
        _add(c["knobs"], "top dont_chase")
    for c in walk_top:
        _add(c["knobs"], "top mid_walk")

    for c in cool_top[:1]:
        for w in walk_top[:1]:
            kw = {**c["knobs"], **w["knobs"]}
            _add(kw, "cooldown+mid_walk")
    for g in gap_top[:1]:
        for w in walk_top[:1]:
            kw = {**g["knobs"], **w["knobs"]}
            _add(kw, "dont_chase+mid_walk")

    # Only stack cooldown+gap when gap > cooldown (gap is stricter); else redundant.
    if cool_top and gap_top:
        cool_v = float(cool_top[0]["knobs"].get("rearm_cooldown_s_after_trail") or 0)
        gap_v = float(gap_top[0]["knobs"].get("min_rearm_gap_s") or 0)
        if gap_v > cool_v:
            _add(
                {
                    "rearm_cooldown_s_after_trail": cool_v,
                    "min_rearm_gap_s": gap_v,
                },
                "gap>cool stack (gap stricter)",
            )
        else:
            print(
                f"  skip cool+gap stack (gap={gap_v:g} ≤ cool={cool_v:g}; "
                "don't double-count trail exits)",
                flush=True,
            )

    # Dedup by frozenset of knobs
    seen: set[tuple[tuple[str, float], ...]] = set()
    uniq: list[dict[str, Any]] = []
    for c in combos:
        key = tuple(sorted((k, float(v)) for k, v in c["exec_kw"].items()))
        if key in seen or not key:
            continue
        seen.add(key)
        uniq.append(c)

    if substrate == "entry_pack":
        train, hold = cache.book(
            symbols,
            min_depth=float(ENTRY_PACK["profile_min_depth"]),
            max_depth=float(ENTRY_PACK["profile_max_depth"]),
        )
        run_p = params.with_updates(**ENTRY_PACK)
    else:
        train, hold = cache.book(symbols, min_depth=0.01, max_depth=0.03)
        run_p = params

    cells: list[dict[str, Any]] = []
    for item in uniq:
        exec_kw = item["exec_kw"]
        label = _label_exec(exec_kw, substrate=substrate) + f"__{item['note'].replace(' ', '_')}"
        # Keep label shorter for tables
        label = _label_exec(exec_kw, substrate=f"refine_{substrate}")
        print(f"  → {label} ({item['note']})", flush=True)
        cell = score_cell(train, hold, run_p, exec_kw=exec_kw)
        cell["label"] = label
        cell["family"] = "refine"
        cell["substrate"] = substrate
        cell["knobs"] = dict(exec_kw)
        cell["refine_note"] = item["note"]
        apply_gates(cell, baseline_scores)
        cells.append(cell)
    return cells


def sensitivity_near_winners(
    cache: StateCache,
    symbols: tuple[str, ...],
    params,
    winners: list[dict[str, Any]],
    baseline_scores: dict[str, Any],
) -> list[dict[str, Any]]:
    print("\n=== maker_touch_p sensitivity on near-winners ===", flush=True)
    out: list[dict[str, Any]] = []
    for w in winners:
        substrate = w.get("substrate") or "baseline"
        exec_kw = dict(w.get("knobs") or w.get("exec_kw") or {})
        if substrate == "entry_pack":
            train, hold = cache.book(
                symbols,
                min_depth=float(ENTRY_PACK["profile_min_depth"]),
                max_depth=float(ENTRY_PACK["profile_max_depth"]),
            )
            run_p = params.with_updates(**ENTRY_PACK)
        else:
            train, hold = cache.book(symbols, min_depth=0.01, max_depth=0.03)
            run_p = params
        row: dict[str, Any] = {
            "label": w["label"],
            "knobs": exec_kw,
            "substrate": substrate,
            "by_p": {},
        }
        all_pass = True
        for p_touch in SENSITIVITY_P:
            print(f"  → {w['label']} maker_touch_p={p_touch}", flush=True)
            res = _run(
                hold,
                run_p,
                fill_profile="calibrated",
                maker_touch_p=float(p_touch),
                exec_kw=exec_kw,
            )
            m = _metrics(res)
            m["status"] = "ok"
            base = (baseline_scores.get("holdout") or {}).get("calibrated") or {}
            # Re-score baseline at same p for fair gate
            base_res = _run(
                hold,
                params if substrate == "baseline" else run_p,
                fill_profile="calibrated",
                maker_touch_p=float(p_touch),
                exec_kw={},
            )
            base_m = _metrics(base_res)
            base_m["status"] = "ok"
            g = _gate(m, base_m)
            row["by_p"][str(p_touch)] = {
                "candidate": m,
                "baseline": base_m,
                "gate": g,
            }
            if not g.get("promote"):
                all_pass = False
            print(
                f"       p={p_touch}: cand={m['net_pnl_usd']:.2f}/{m['max_dd_usd']:.2f} "
                f"base={base_m['net_pnl_usd']:.2f}/{base_m['max_dd_usd']:.2f} "
                f"gate={_yn(g.get('promote'))}",
                flush=True,
            )
        row["all_p_pass"] = all_pass
        out.append(row)
    return out


def pick_best(cells: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Train-select on calibrated net; prefer dual_pass, then cal gate, then train net."""
    scored = [c for c in cells if c.get("family") != "baseline"]
    if not scored:
        return None

    def key(c: dict[str, Any]):
        g = c.get("gates") or {}
        dual = 1 if c.get("dual_pass") else 0
        cal_p = 1 if (g.get("calibrated") or {}).get("promote") else 0
        ll_p = 1 if (g.get("live_like") or {}).get("promote") else 0
        # Holdout cal Δnet as secondary after train
        hold_net = float((_hold_block(c, "calibrated") or {}).get("net_pnl_usd") or -1e18)
        return (dual, cal_p, ll_p, _train_net(c), hold_net)

    return max(scored, key=key)


def write_md(payload: dict[str, Any]) -> None:
    bas = payload["baseline"]["scores"]
    best = payload.get("best")
    lines: list[str] = []
    lines.append("# Futures execution tuning")
    lines.append("")
    lines.append(f"**Generated:** {payload['generated_at']}")
    lines.append(f"**Elapsed:** {payload['elapsed_s']}s")
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append("- **Book:** live10 `DEFAULT_LIVE_PF`")
    lines.append("- **Trail:** +8/−4 (fixed)")
    lines.append("- **Exit:** `exit_horizon_m=30`")
    lines.append("- **Capital:** equity $100, max_positions=1, depth [0.01,0.03]")
    lines.append(
        f"- **Windows:** train {TRAIN_START}→{TRAIN_END} / "
        f"holdout {TRAIN_END}→{HOLDOUT_END}"
    )
    lines.append("- **Fill profiles:** `calibrated` + `live_like` (always)")
    lines.append(
        "- **Hooks:** `rearm_cooldown_s_after_trail`, `min_rearm_gap_s`, "
        "`arm_cancel_mid_walk_bps`"
    )
    lines.append(
        "- **Overlap note:** trail cooldown and don't-chase both block same-pair "
        "re-arms after trail exits; refine avoids stacking unless gap > cooldown."
    )
    lines.append("- **Live deploy:** unchanged (default NO PROMOTE)")
    lines.append("")
    lines.append("## Baseline (live twin)")
    lines.append("")
    lines.append("| fill | holdout net | maxDD | fills | fees |")
    lines.append("|------|------------:|------:|------:|-----:|")
    for fp in FILL_PROFILES:
        b = bas["holdout"][fp]
        lines.append(
            f"| {fp} | {b['net_pnl_usd']:.2f} | {b['max_dd_usd']:.2f} | "
            f"{b['fills']} | {b['fees_usd']:.2f} |"
        )
    lines.append("")
    lines.append(
        f"Train calibrated: {_fmt_nd(bas['train']['calibrated'])}; "
        f"train live_like: {_fmt_nd(bas['train']['live_like'])}."
    )
    lines.append("")

    ep = payload.get("entry_pack_baseline")
    if ep:
        lines.append("## Entry-pack substrate")
        lines.append("")
        lines.append(
            "Optional substrate `flow_off` + `min_depth=0.012` "
            "(from FUTURES_ENTRY_GATES)."
        )
        lines.append("")
        lines.append("| fill | holdout net/dd | fills |")
        lines.append("|------|---------------:|------:|")
        for fp in FILL_PROFILES:
            b = ep["scores"]["holdout"][fp]
            lines.append(
                f"| {fp} | {b['net_pnl_usd']:.2f} / {b['max_dd_usd']:.2f} | {b['fills']} |"
            )
        lines.append("")

    lines.append("## Verdict")
    lines.append("")
    lines.append(f"**{payload['promotion']['verdict']}**")
    lines.append("")
    lines.append(payload["promotion"]["summary"])
    lines.append("")

    if best:
        lines.append("### Best pack")
        lines.append("")
        lines.append(f"- **label:** `{best['label']}`")
        lines.append(f"- **family / substrate:** {best.get('family')} / {best.get('substrate')}")
        lines.append(f"- **knobs:** `{json.dumps(best.get('knobs') or {}, sort_keys=True)}`")
        lines.append(f"- **dual_pass:** {best.get('dual_pass')}")
        lines.append("")
        lines.append("| fill | holdout net/dd | Δnet | ΔmaxDD | gate |")
        lines.append("|------|---------------:|-----:|-------:|:----:|")
        for fp in FILL_PROFILES:
            g = best["gates"][fp]
            lines.append(
                f"| {fp} | {_fmt_nd(_hold_block(best, fp))} | "
                f"{g.get('delta_net', 0):+.2f} | {g.get('delta_maxdd', 0):+.2f} | "
                f"{_yn(g.get('promote'))} |"
            )
        lines.append("")

    def _table(title: str, cells: list[dict[str, Any]]) -> None:
        if not cells:
            return
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            "| label | train cal net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |"
        )
        lines.append(
            "|-------|-----------------:|------------:|-----------:|:--------:|:-------:|:----:|"
        )
        rows = sorted(cells, key=_train_net, reverse=True)
        for c in rows:
            g = c.get("gates") or {}
            lines.append(
                f"| `{c['label']}` | {_fmt_nd((c['scores']['train']).get('calibrated'))} | "
                f"{_fmt_nd(_hold_block(c, 'calibrated'))} | "
                f"{_fmt_nd(_hold_block(c, 'live_like'))} | "
                f"{_yn((g.get('calibrated') or {}).get('promote'))} | "
                f"{_yn((g.get('live_like') or {}).get('promote'))} | "
                f"{_yn(bool(c.get('dual_pass')))} |"
            )
        lines.append("")

    cells = payload.get("cells") or []
    _table(
        "Cooldown after trail",
        [c for c in cells if c.get("family") == "cooldown"],
    )
    _table(
        "Don't chase (min re-arm gap)",
        [c for c in cells if c.get("family") == "dont_chase"],
    )
    _table(
        "Cancel mid-walk into quote",
        [c for c in cells if c.get("family") == "mid_walk"],
    )
    _table("Refine combos", [c for c in cells if c.get("family") == "refine"])

    sens = payload.get("sensitivity") or []
    if sens:
        lines.append("## maker_touch_p sensitivity")
        lines.append("")
        lines.append("| pack | p=0.5 gate | p=0.7 gate | p=0.9 gate | all_pass |")
        lines.append("|------|:----------:|:----------:|:----------:|:--------:|")
        for s in sens:
            by = s.get("by_p") or {}
            lines.append(
                f"| `{s['label']}` | "
                + " | ".join(
                    _yn((by.get(str(p)) or {}).get("gate", {}).get("promote"))
                    for p in SENSITIVITY_P
                )
                + f" | {_yn(bool(s.get('all_p_pass')))} |"
            )
        lines.append("")

    lines.append("## Promotion note")
    lines.append("")
    lines.append(payload["promotion"]["note"])
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    lines.append(f"- `{OUT_JSON.relative_to(RESEARCH)}`")
    lines.append(f"- `{OUT_MD.relative_to(RESEARCH)}`")
    lines.append(f"- `{OUT_NB.relative_to(RESEARCH)}`")
    lines.append(f"- `{OUT_EQUITY.relative_to(RESEARCH)}`")
    lines.append("")
    OUT_MD.write_text("\n".join(lines))
    print(f"Wrote {OUT_MD}", flush=True)


def write_notebook(payload: dict[str, Any]) -> None:
    import nbformat as nbf

    nb = nbf.v4.new_notebook()
    cells = []
    cells.append(
        nbf.v4.new_markdown_cell(
            "# Futures execution tuning\n\n"
            "Re-arm cooldown / don't-chase / mid-walk cancel vs live10 baseline.\n"
            f"Generated `{payload['generated_at']}`."
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "\n"
            "ROOT = Path('..') if Path('futures_exec_tuning.json').exists() else Path('.')\n"
            "OUT = ROOT / 'out' if (ROOT / 'out' / 'futures_exec_tuning.json').exists() else ROOT\n"
            "if not (OUT / 'futures_exec_tuning.json').exists():\n"
            "    OUT = Path('../out')\n"
            "payload = json.loads((OUT / 'futures_exec_tuning.json').read_text())\n"
            "eq = np.load(OUT / 'futures_exec_tuning_equity.npz', allow_pickle=True)\n"
            "payload['promotion']"
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            "rows = []\n"
            "for c in payload.get('cells', []):\n"
            "    cal = c['scores']['holdout']['calibrated']\n"
            "    ll = c['scores']['holdout']['live_like']\n"
            "    g = c.get('gates') or {}\n"
            "    rows.append({\n"
            "        'label': c['label'],\n"
            "        'family': c.get('family'),\n"
            "        'substrate': c.get('substrate'),\n"
            "        'cal_net': cal['net_pnl_usd'],\n"
            "        'cal_dd': cal['max_dd_usd'],\n"
            "        'll_net': ll['net_pnl_usd'],\n"
            "        'll_dd': ll['max_dd_usd'],\n"
            "        'cal_gate': (g.get('calibrated') or {}).get('promote'),\n"
            "        'll_gate': (g.get('live_like') or {}).get('promote'),\n"
            "        'dual': c.get('dual_pass'),\n"
            "        'knobs': c.get('knobs'),\n"
            "    })\n"
            "df = pd.DataFrame(rows).sort_values('cal_net', ascending=False)\n"
            "df"
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            "fig, ax = plt.subplots(figsize=(10, 4))\n"
            "for key, label in [\n"
            "    ('baseline__calibrated', 'baseline cal'),\n"
            "    ('baseline__live_like', 'baseline ll'),\n"
            "    ('best__calibrated', 'best cal'),\n"
            "    ('best__live_like', 'best ll'),\n"
            "]:\n"
            "    ts_k, eq_k = f'{key}_ts', f'{key}_eq'\n"
            "    if ts_k in eq.files:\n"
            "        ax.plot(eq[ts_k], eq[eq_k], label=label, lw=1.2)\n"
            "ax.set_title('Holdout equity')\n"
            "ax.legend()\n"
            "ax.grid(True, alpha=0.3)\n"
            "plt.tight_layout()\n"
            "plt.show()"
        )
    )
    nb["cells"] = cells
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT_NB)
    print(f"Wrote {OUT_NB}", flush=True)


def run(*, quick: bool = False) -> dict[str, Any]:
    t_wall = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    params = harness.live_baseline_params()
    symbols = tuple(DEFAULT_LIVE_PF)
    for s in symbols:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy

    # BTC mid for relative sizing (same pattern as entry gates)
    btc_bars, _ = load_pf_dense_bars("PF_XBTUSD", start=TRAIN_START, end=HOLDOUT_END)
    btc_mid = float(np.nanmedian(btc_bars.close))
    cache = StateCache(params, btc_mid=btc_mid)

    baseline = score_baseline(cache, symbols, params)
    baseline_scores = baseline["scores"]
    apply_gates(baseline, baseline_scores)  # vs self → not used for promote

    entry_pack_base = score_entry_pack_baseline(cache, symbols, params)
    # Gate entry_pack vs live baseline (not vs itself)
    apply_gates(entry_pack_base, baseline_scores)

    cool_g = COOLDOWN_GRID if not quick else (120.0,)
    gap_g = DONT_CHASE_GRID if not quick else (30.0,)
    walk_g = MID_WALK_GRID if not quick else (25.0,)
    substrates = ("baseline", "entry_pack") if not quick else ("baseline",)

    cells: list[dict[str, Any]] = []
    for substrate in substrates:
        base_for_gate = baseline_scores
        cells.extend(
            univariate_sweep(
                cache,
                symbols,
                params,
                family="cooldown",
                key="rearm_cooldown_s_after_trail",
                grid=cool_g,
                substrate=substrate,
                baseline_scores=base_for_gate,
            )
        )
        cells.extend(
            univariate_sweep(
                cache,
                symbols,
                params,
                family="dont_chase",
                key="min_rearm_gap_s",
                grid=gap_g,
                substrate=substrate,
                baseline_scores=base_for_gate,
            )
        )
        cells.extend(
            univariate_sweep(
                cache,
                symbols,
                params,
                family="mid_walk",
                key="arm_cancel_mid_walk_bps",
                grid=walk_g,
                substrate=substrate,
                baseline_scores=base_for_gate,
            )
        )
        cells.extend(
            refine_combos(
                cache,
                symbols,
                params,
                uni_cells=cells,
                substrate=substrate,
                baseline_scores=base_for_gate,
                top_k=1 if quick else 2,
            )
        )

    best = pick_best(cells)
    dual_passers = [c for c in cells if c.get("dual_pass")]
    clear_dual = [
        c
        for c in dual_passers
        if float((c.get("gates") or {}).get("live_like", {}).get("delta_net") or 0)
        >= CLEAR_LL_NET
    ]

    near = []
    if best is not None:
        near.append(best)
    # Also sensitize top dual / top cal holdout
    for c in sorted(
        cells,
        key=lambda x: float(
            (_hold_block(x, "calibrated") or {}).get("net_pnl_usd") or -1e18
        ),
        reverse=True,
    )[:3]:
        if c not in near:
            near.append(c)
    near = near[:2]

    sens: list[dict[str, Any]] = []
    if near and not quick:
        sens = sensitivity_near_winners(cache, symbols, params, near, baseline_scores)

    # Equity payload
    eq_payload: dict[str, Any] = {}
    for fp in FILL_PROFILES:
        block = (baseline.get("equity") or {}).get(fp)
        if block:
            eq_payload[f"baseline__{fp}_ts"] = np.asarray(block["ts"])
            eq_payload[f"baseline__{fp}_eq"] = np.asarray(block["equity_usd"])
    if best is not None:
        substrate = best.get("substrate") or "baseline"
        exec_kw = dict(best.get("knobs") or {})
        if substrate == "entry_pack":
            _, hold = cache.book(
                symbols,
                min_depth=float(ENTRY_PACK["profile_min_depth"]),
                max_depth=float(ENTRY_PACK["profile_max_depth"]),
            )
            run_p = params.with_updates(**ENTRY_PACK)
        else:
            _, hold = cache.book(symbols, min_depth=0.01, max_depth=0.03)
            run_p = params
        for fp in FILL_PROFILES:
            res = _run(hold, run_p, fill_profile=fp, exec_kw=exec_kw)
            ts, eq = _downsample_equity(res.equity_ts, res.equity_usd)
            eq_payload[f"best__{fp}_ts"] = ts
            eq_payload[f"best__{fp}_eq"] = eq

    # Promotion decision — research default NO LIVE PROMOTE
    live_promote = False
    paper_worthy = False
    if clear_dual and best is not None and best.get("dual_pass"):
        sens_ok = all(bool(s.get("all_p_pass")) for s in sens) if sens else True
        paper_worthy = bool(sens_ok)
        verdict = "NO LIVE PROMOTE"
        note = (
            "Clear sim dual-pass + sensitivity; deploy frozen pending paper soak. "
            "Exec knobs exist on FuturesExecPolicy (defaults 0 = live unchanged)."
            if sens_ok
            else "Dual-pass in sim but maker_touch_p sensitivity failed — no paper yet."
        )
        summary = (
            f"Best `{best['label']}` dual-pass={best.get('dual_pass')}; "
            f"paper_worthy={paper_worthy}; promote_eligible=False. {note}"
        )
    elif dual_passers:
        paper_worthy = True
        verdict = "NO LIVE PROMOTE"
        note = (
            "Dual-pass exists but live_like margin may be thin or best pack "
            "not clear; paper optional, no live deploy."
        )
        summary = (
            f"Best `{best['label'] if best else 'n/a'}`; "
            f"n_dual={len(dual_passers)}; paper_worthy={paper_worthy}. {note}"
        )
    elif best is not None and (best.get("gates") or {}).get("calibrated", {}).get(
        "promote"
    ):
        verdict = "NO LIVE PROMOTE"
        note = "Calibrated-only gate pass; live_like fails dual-pass rule."
        summary = (
            f"Best `{best['label']}` calibrated promotes but live_like does not. {note}"
        )
    else:
        verdict = "NO LIVE PROMOTE"
        note = "No exec pack beats holdout net+maxDD on both fills vs live baseline."
        summary = (
            f"Best `{best['label'] if best else 'n/a'}` does not clear dual gate. {note}"
        )

    # Richer summary with holdout numbers
    if best is not None:
        gcal = best["gates"]["calibrated"]
        gll = best["gates"]["live_like"]
        summary = (
            f"Best `{best['label']}` knobs={json.dumps(best.get('knobs') or {}, sort_keys=True)}. "
            f"Holdout calibrated {_fmt_nd(_hold_block(best, 'calibrated'))} "
            f"(Δnet {gcal.get('delta_net', 0):+.2f}, ΔDD {gcal.get('delta_maxdd', 0):+.2f}, "
            f"gate={_yn(gcal.get('promote'))}); "
            f"live_like {_fmt_nd(_hold_block(best, 'live_like'))} "
            f"(Δnet {gll.get('delta_net', 0):+.2f}, ΔDD {gll.get('delta_maxdd', 0):+.2f}, "
            f"gate={_yn(gll.get('promote'))}). "
            f"Baseline holdout cal {_fmt_nd(baseline_scores['holdout']['calibrated'])}, "
            f"ll {_fmt_nd(baseline_scores['holdout']['live_like'])}. "
            f"paper_worthy={paper_worthy}; promote_eligible={live_promote}. {note}"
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
            "depth": [0.01, 0.03],
            "fill_profiles": list(FILL_PROFILES),
            "grids": {
                "rearm_cooldown_s_after_trail": list(cool_g),
                "min_rearm_gap_s": list(gap_g),
                "arm_cancel_mid_walk_bps": list(walk_g),
            },
            "entry_pack": dict(ENTRY_PACK),
        },
        "baseline": {
            "label": "baseline",
            "scores": baseline_scores,
        },
        "entry_pack_baseline": {
            "label": "entry_pack",
            "scores": entry_pack_base["scores"],
            "gates": entry_pack_base.get("gates"),
            "param_knobs": dict(ENTRY_PACK),
        },
        "cells": [
            {
                "label": c["label"],
                "family": c.get("family"),
                "substrate": c.get("substrate"),
                "knobs": c.get("knobs"),
                "refine_note": c.get("refine_note"),
                "scores": c["scores"],
                "gates": c.get("gates"),
                "dual_pass": c.get("dual_pass"),
            }
            for c in cells
        ],
        "best": (
            {
                "label": best["label"],
                "family": best.get("family"),
                "substrate": best.get("substrate"),
                "knobs": best.get("knobs"),
                "scores": best["scores"],
                "gates": best.get("gates"),
                "dual_pass": best.get("dual_pass"),
            }
            if best
            else None
        ),
        "sensitivity": sens,
        "promotion": {
            "verdict": verdict,
            "summary": summary,
            "note": note,
            "paper_worthy": paper_worthy,
            "promote_eligible": live_promote,
            "live_deploy_changed": False,
            "n_dual_pass": len(dual_passers),
            "n_clear_dual": len(clear_dual),
        },
        "sim_hooks": {
            "rearm_cooldown_s_after_trail": "sim + FuturesExecPolicy",
            "min_rearm_gap_s": "sim + FuturesExecPolicy",
            "arm_cancel_mid_walk_bps": "sim + FuturesExecPolicy.mid_walk_cancel_resting",
        },
    }

    # JSON-serializable scrub
    def _scrub(o: Any) -> Any:
        if isinstance(o, dict):
            return {k: _scrub(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_scrub(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return float(o)
        if isinstance(o, (np.integer, int)):
            return int(o)
        if isinstance(o, (np.bool_, bool)):
            return bool(o)
        return o

    OUT_JSON.write_text(json.dumps(_scrub(payload), indent=2))
    print(f"Wrote {OUT_JSON}", flush=True)
    if eq_payload:
        np.savez_compressed(OUT_EQUITY, **eq_payload)
        print(f"Wrote {OUT_EQUITY}", flush=True)

    write_md(payload)
    try:
        write_notebook(payload)
    except Exception as e:
        print(f"Notebook write skipped: {e}", flush=True)

    # Ledger row
    try:
        harness.append_ledger_row(
            exp="exec_tuning",
            note=(
                f"best={best['label'] if best else 'n/a'}; "
                f"dual={bool(best and best.get('dual_pass'))}; "
                f"paper={paper_worthy}; promote_eligible={live_promote}; "
                f"{verdict}"
            ),
            scores={
                "train": (best or baseline)["scores"]["train"],
                "holdout": (best or baseline)["scores"]["holdout"],
            },
            gate={
                "fill_profile": "calibrated+live_like",
                "promote": live_promote,
                "paper_worthy": paper_worthy,
            },
            artifact=f"{OUT_MD.name} / {OUT_JSON.relative_to(RESEARCH)}",
        )
    except Exception as e:
        print(f"Ledger append skipped: {e}", flush=True)

    print("\n=== DONE ===", flush=True)
    print(summary, flush=True)
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--quick",
        action="store_true",
        help="Smaller grids (120s / 30s / 25bps) on baseline substrate only",
    )
    args = ap.parse_args(argv)
    run(quick=bool(args.quick))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
