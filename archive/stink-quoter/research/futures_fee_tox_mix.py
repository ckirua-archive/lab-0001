#!/usr/bin/env python3
"""Simulate mixing fee hurdle + UM toxicity on the same stink arm.

Research only. Screens composition rules A/B/C, backtests on entry_pack
substrate vs fee-hurdle-only / tox-only / baseline, and writes artifacts.
Does not enable toxicity in live or restart services.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from dotenv import load_dotenv

    load_dotenv(Path.home() / ".env")
except Exception:
    pass

for _key, _default in (
    ("S3_URL", "http://localhost"),
    ("S3_REGION", "us-east-1"),
    ("S3_ACCESS_KEY", "local"),
    ("S3_SECRET_KEY", "local"),
):
    os.environ.setdefault(_key, _default)

from stink_quoter.futures.experiments import slice_fut_pair
from stink_quoter.futures.fee_hurdle import FeeHurdlePolicy
from stink_quoter.futures.fees import FuturesCostModel, default_cost_model
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy
from stink_quoter.futures.sim import run_futures_backtest

import futures_ev_skip as ev
import futures_fee_hurdle_edge as edge
import futures_fee_hurdle_robust as fee
import futures_recency_rolling as recency
import futures_research_loop as harness
import futures_um_toxicity as um

RESEARCH = Path(__file__).resolve().parent
OUT = RESEARCH / "out" / "futures_fee_tox_mix.json"
DOC = RESEARCH / "FUTURES_FEE_TOX_MIX.md"
NB = RESEARCH / "notebooks" / "futures_fee_tox_mix.ipynb"

START, END = "2026-01-01", "2026-04-01"
PROFILES = ("calibrated", "live_like")
MIX_RULES = ("A_sequential_tighten", "B_multiply_clamp", "C_tox_skip_if_fee_marginal")

COMPOSITION_RULES = {
    "A_sequential_tighten": {
        "label": "Option A — sequential tighten",
        "rule": (
            "Fee hurdle decides first (skip=0 / half=0.5 / full=1). "
            "Toxicity may only tighten via min(fee, tox); a fee skip stays skip "
            "and toxicity never loosens size."
        ),
    },
    "B_multiply_clamp": {
        "label": "Option B — multiply then clamp",
        "rule": (
            "size_mult = clamp_{0,0.5,1}(fee_mult × tox_mult) with "
            "product≥1→1, ≥0.5→0.5, else→0. Distinct from A when both are half "
            "(0.5×0.5=0.25→0)."
        ),
    },
    "C_tox_skip_if_fee_marginal": {
        "label": "Option C — tox hard-skip only if fee marginal",
        "rule": (
            "Keep the fee-hurdle size unless fee is half (marginal) AND toxicity "
            "votes skip; then hard-skip. Toxicity never halves a fee-full arm "
            "and never overrides a fee skip."
        ),
    },
}


def serial(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    return value


def clamp_discrete(x: float) -> float:
    if x >= 1.0:
        return 1.0
    if x >= 0.5:
        return 0.5
    return 0.0


def compose(rule: str, fee_mult: float, tox_mult: float) -> float:
    f = clamp_discrete(float(fee_mult))
    t = clamp_discrete(float(tox_mult))
    if rule == "A_sequential_tighten":
        return min(f, t)
    if rule == "B_multiply_clamp":
        return clamp_discrete(f * t)
    if rule == "C_tox_skip_if_fee_marginal":
        if f <= 0.0:
            return 0.0
        if f < 1.0 and t <= 0.0:
            return 0.0
        return f
    raise ValueError(rule)


def tox_action_safe(cleaner: um.Cleaner, row: Mapping[str, Any]) -> float:
    """Missing/invalid UM features pass through (1.0); only valid tox may tighten."""
    if not row.get("valid", False):
        return 1.0
    return float(cleaner.action(row))


def run(states, params, profile, callback=None, *, costs=None):
    return run_futures_backtest(
        states,
        params.with_updates(max_positions=1),
        mode="both",
        costs=costs or default_cost_model(),
        leverage=1.0,
        max_positions_global=1,
        fill_profile=profile,
        entry_size_mult=callback,
        entry_context_completed=callback is not None,
    )


def metrics(rows):
    return fee.metrics_rows(rows)


def position_rows(result, fold: str, profile: str):
    return fee.position_rows(result, fold, profile)


def fee_callback(model: fee.Ridge, policy: FeeHurdlePolicy) -> Callable[[Mapping[str, Any]], float]:
    lo, hi = policy.skip_below_bps, policy.full_above_bps

    def callback(context: Mapping[str, Any]) -> float:
        score = model.predict(context)
        if not np.isfinite(score) or score < lo:
            return 0.0
        return 0.5 if score < hi else 1.0

    return callback


def tox_callback(
    cleaner: um.Cleaner,
    states,
    depths,
    ticks,
) -> Callable[[Mapping[str, Any]], float]:
    by_pair = {state.pair: state for state in states}

    def callback(context: Mapping[str, Any]) -> float:
        row = um.feature_row(context, by_pair, depths, ticks)
        return tox_action_safe(cleaner, row)

    return callback


def mix_callback(
    rule: str,
    fee_fn: Callable[[Mapping[str, Any]], float],
    tox_fn: Callable[[Mapping[str, Any]], float],
) -> Callable[[Mapping[str, Any]], float]:
    def callback(context: Mapping[str, Any]) -> float:
        return compose(rule, fee_fn(context), tox_fn(context))

    return callback


@dataclass(frozen=True)
class FittedCleaners:
    fee_model: fee.Ridge
    fee_policy: FeeHurdlePolicy
    fee_reserve: dict[str, Any]
    tox_cleaner: um.Cleaner


def fit_cleaners(
    train_states,
    params,
    depths,
    ticks,
) -> FittedCleaners:
    harvested: dict[str, list[dict[str, Any]]] = {}
    tox_rows: list[dict[str, Any]] = []
    for profile in PROFILES:
        raw = run(train_states, params, profile)
        harvested[profile] = edge.harvest(raw, train_states, profile)
        tox_rows.extend(um.augment_harvest(raw, train_states, profile, depths, ticks))
    pooled = harvested["calibrated"] + harvested["live_like"]
    fee_model = fee.fit_ridge(pooled, fee.SIMPLE_NAMES)
    fee_policy, reserve = fee.policy_from_train(fee_model, harvested)
    # Pure UM trade toxicity (not the joint fee_toxicity ridge).
    tox_cleaner = um.cleaner_from_train(tox_rows, um.TRADE_NAMES, fee_hurdle=False)
    return FittedCleaners(fee_model, fee_policy, reserve, tox_cleaner)


def callbacks_for(
    fitted: FittedCleaners,
    states,
    depths,
    ticks,
) -> dict[str, Callable[[Mapping[str, Any]], float] | None]:
    fee_fn = fee_callback(fitted.fee_model, fitted.fee_policy)
    tox_fn = tox_callback(fitted.tox_cleaner, states, depths, ticks)
    out: dict[str, Callable[[Mapping[str, Any]], float] | None] = {
        "baseline": None,
        "entry_pack": None,
        "fee_hurdle": fee_fn,
        "tox_only": tox_fn,
    }
    for rule in MIX_RULES:
        out[rule] = mix_callback(rule, fee_fn, tox_fn)
    return out


def score_window(
    name: str,
    train_entry,
    train_base,
    test_entry,
    test_base,
    params_entry,
    params_live,
    depths,
    ticks,
    *,
    screen_on_train: bool,
) -> tuple[dict[str, Any], FittedCleaners]:
    fitted = fit_cleaners(train_entry, params_entry, depths, ticks)
    train_cbs = callbacks_for(fitted, train_entry, depths, ticks)
    test_cbs = callbacks_for(fitted, test_entry, depths, ticks)
    block: dict[str, Any] = {
        "name": name,
        "fee_thresholds_bps": {
            "skip": fitted.fee_policy.skip_below_bps,
            "full": fitted.fee_policy.full_above_bps,
            "reserve": fitted.fee_reserve,
        },
        "tox_thresholds": {
            "skip": fitted.tox_cleaner.skip,
            "full": fitted.tox_cleaner.full,
            "features": list(fitted.tox_cleaner.model.names),
        },
        "train": {},
        "oos": {},
    }
    candidates = (
        "baseline",
        "entry_pack",
        "fee_hurdle",
        "tox_only",
        *MIX_RULES,
    )
    if screen_on_train:
        for candidate in candidates:
            block["train"][candidate] = {}
            for profile in PROFILES:
                if candidate == "baseline":
                    result = run(train_base, params_live, profile)
                elif candidate == "entry_pack":
                    result = run(train_entry, params_entry, profile)
                else:
                    result = run(train_entry, params_entry, profile, train_cbs[candidate])
                block["train"][candidate][profile] = metrics(
                    position_rows(result, f"{name}:train", profile)
                )
    for candidate in candidates:
        block["oos"][candidate] = {}
        oos_rows: dict[str, list] = {p: [] for p in PROFILES}
        for profile in PROFILES:
            if candidate == "baseline":
                result = run(test_base, params_live, profile)
            elif candidate == "entry_pack":
                result = run(test_entry, params_entry, profile)
            else:
                result = run(test_entry, params_entry, profile, test_cbs[candidate])
            rows = position_rows(result, name, profile)
            oos_rows[profile] = rows
            block["oos"][candidate][profile] = metrics(rows)
        block["oos"][candidate]["rows"] = {
            profile: oos_rows[profile] for profile in PROFILES
        }
    return block, fitted


def aggregate_rows(blocks: list[dict[str, Any]], candidate: str, profile: str):
    rows = []
    for block in blocks:
        rows.extend(block["oos"][candidate]["rows"][profile])
    return rows, metrics(rows)


def pick_train_robust(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick mix rule on train only: max min-fold live_like, then cal retention."""
    board = []
    for rule in MIX_RULES:
        ll_folds = [
            block["train"][rule]["live_like"]["net_pnl_usd"] for block in blocks
        ]
        cal_folds = [
            block["train"][rule]["calibrated"]["net_pnl_usd"] for block in blocks
        ]
        fee_ll = [
            block["train"]["fee_hurdle"]["live_like"]["net_pnl_usd"] for block in blocks
        ]
        fee_cal = [
            block["train"]["fee_hurdle"]["calibrated"]["net_pnl_usd"] for block in blocks
        ]
        entry_cal = [
            block["train"]["entry_pack"]["calibrated"]["net_pnl_usd"] for block in blocks
        ]
        board.append(
            {
                "rule": rule,
                "train_live_like_min": float(min(ll_folds)),
                "train_live_like_sum": float(sum(ll_folds)),
                "train_calibrated_min": float(min(cal_folds)),
                "train_calibrated_sum": float(sum(cal_folds)),
                "vs_fee_ll_sum_delta": float(sum(ll_folds) - sum(fee_ll)),
                "cal_retention_vs_entry": float(
                    sum(cal_folds) / sum(entry_cal) if sum(entry_cal) else 0.0
                ),
                "cal_retention_vs_fee": float(
                    sum(cal_folds) / sum(fee_cal) if sum(fee_cal) else 0.0
                ),
            }
        )
    # Robust: highest train live_like floor; break ties on sum then cal retention.
    ranked = sorted(
        board,
        key=lambda r: (
            r["train_live_like_min"],
            r["train_live_like_sum"],
            r["cal_retention_vs_fee"],
            r["train_calibrated_sum"],
        ),
        reverse=True,
    )
    return {"board": ranked, "selected": ranked[0]["rule"]}


def fmt_m(m: Mapping[str, Any]) -> str:
    ratio = m.get("fee_to_gross")
    ratio_s = "n/a" if ratio is None else f"{100 * ratio:.1f}%"
    return (
        f"{m['net_pnl_usd']:.2f}/{m['max_dd_usd']:.2f}/{m['fills']} "
        f"(fee/gross {ratio_s})"
    )


def write_notebook(payload: dict[str, Any]) -> None:
    import nbformat as nbf

    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Fee hurdle × UM toxicity mix\n\n"
            f"Executed artifact. **Verdict: {payload['verdict']}**\n\n"
            "Research only — toxicity not enabled in live."
        ),
        nbf.v4.new_code_cell(
            "import json\nfrom pathlib import Path\n"
            "p = json.loads((Path('..')/'out'/'futures_fee_tox_mix.json').read_text())\n"
            "p['verdict'], p['selected_rule'], p['promotion']"
        ),
        nbf.v4.new_code_cell("p['composition_rules']"),
        nbf.v4.new_code_cell("p['train_screen']"),
        nbf.v4.new_code_cell("p['rolling']['aggregate']"),
        nbf.v4.new_code_cell("p['holdout']['oos']"),
        nbf.v4.new_code_cell("p['stress'], p['pair_loo']"),
        nbf.v4.new_code_cell("p['comparison_vs_fee_hurdle']"),
    ]
    values = [
        {
            "verdict": payload["verdict"],
            "selected_rule": payload["selected_rule"],
            "promotion": payload["promotion"],
        },
        payload["composition_rules"],
        payload["train_screen"],
        payload["rolling"]["aggregate"],
        payload["holdout"]["oos"],
        {"stress": payload["stress"], "pair_loo": payload["pair_loo"]},
        payload["comparison_vs_fee_hurdle"],
    ]
    for i, (cell, value) in enumerate(zip(cells[1:], values), 1):
        cell.execution_count = i
        cell.outputs = [
            nbf.v4.new_output(
                "execute_result",
                data={"text/plain": json.dumps(serial(value), indent=2)},
                execution_count=i,
            )
        ]
    nb.cells = cells
    NB.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NB)


def write_doc(payload: dict[str, Any]) -> None:
    sel = payload["selected_rule"]
    lines = [
        "# Fee hurdle × UM toxicity mix",
        "",
        f"**Generated:** {payload['generated_at']}",
        f"**Verdict: {payload['verdict']}**",
        "",
        "## Decision",
        "",
        payload["decision"],
        "",
        f"**Selected mix rule (train-robust):** `{sel}` — "
        f"{COMPOSITION_RULES[sel]['label']}.",
        "",
        "Research / shadow simulation only. Toxicity was **not** enabled in live "
        "and no services were restarted.",
        "",
        "## Composition rules",
        "",
    ]
    for key, meta in COMPOSITION_RULES.items():
        mark = " **← selected**" if key == sel else ""
        lines += [
            f"### {meta['label']} (`{key}`){mark}",
            "",
            meta["rule"],
            "",
        ]
    lines += [
        "Invalid/missing UM toxicity features pass through at tox_mult=1.0 "
        "(no invented skip). Discrete size set remains `{0, 0.5, 1}`.",
        "",
        "## Windows",
        "",
        "- Primary: rolling 6w train / 4w validation (recency harness), refresh 2w.",
        f"- Canonical holdout: {harness.TRAIN_START}→{harness.TRAIN_END} train / "
        f"{harness.TRAIN_END}→{harness.HOLDOUT_END} OOS.",
        "- Substrate: entry_pack (`flow_off`, `min_depth=0.012`).",
        "- Profiles: always `calibrated` and `live_like`.",
        "",
        "## Train screen (A/B/C)",
        "",
        "| rule | train LL min | train LL sum | cal retention vs fee |",
        "|---|---:|---:|---:|",
    ]
    for row in payload["train_screen"]["board"]:
        lines.append(
            f"| {row['rule']} | {row['train_live_like_min']:.2f} | "
            f"{row['train_live_like_sum']:.2f} | {row['cal_retention_vs_fee']:.2%} |"
        )
    lines += [
        "",
        "## Rolling OOS aggregate",
        "",
        "| candidate | profile | net | DD | fills | fee/gross | avg/trade |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for cand, profiles in payload["rolling"]["aggregate"].items():
        for profile, m in profiles.items():
            ratio = "n/a" if m.get("fee_to_gross") is None else f"{100*m['fee_to_gross']:.1f}%"
            lines.append(
                f"| {cand} | {profile} | {m['net_pnl_usd']:.2f} | {m['max_dd_usd']:.2f} | "
                f"{m['fills']} | {ratio} | {m['avg_net_per_trade']:.4f} |"
            )
    lines += [
        "",
        "## Canonical holdout",
        "",
        "| candidate | profile | net | DD | fills | fee/gross |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for cand, profiles in payload["holdout"]["oos"].items():
        if cand == "rows":
            continue
        for profile in PROFILES:
            m = profiles[profile]
            ratio = "n/a" if m.get("fee_to_gross") is None else f"{100*m['fee_to_gross']:.1f}%"
            lines.append(
                f"| {cand} | {profile} | {m['net_pnl_usd']:.2f} | {m['max_dd_usd']:.2f} | "
                f"{m['fills']} | {ratio} |"
            )
    cmp_ = payload["comparison_vs_fee_hurdle"]
    lines += [
        "",
        "## Mix vs fee-hurdle-only",
        "",
        f"- Rolling live_like: mix {fmt_m(cmp_['rolling']['mix_live_like'])} vs fee "
        f"{fmt_m(cmp_['rolling']['fee_live_like'])} "
        f"(Δnet={cmp_['rolling']['delta_live_like_net']:+.2f}).",
        f"- Rolling calibrated: mix {fmt_m(cmp_['rolling']['mix_calibrated'])} vs fee "
        f"{fmt_m(cmp_['rolling']['fee_calibrated'])} "
        f"(Δnet={cmp_['rolling']['delta_calibrated_net']:+.2f}).",
        f"- Holdout live_like: mix {fmt_m(cmp_['holdout']['mix_live_like'])} vs fee "
        f"{fmt_m(cmp_['holdout']['fee_live_like'])} "
        f"(Δnet={cmp_['holdout']['delta_live_like_net']:+.2f}).",
        f"- Holdout calibrated: mix {fmt_m(cmp_['holdout']['mix_calibrated'])} vs fee "
        f"{fmt_m(cmp_['holdout']['fee_calibrated'])} "
        f"(Δnet={cmp_['holdout']['delta_calibrated_net']:+.2f}).",
        "",
        "## +25% fee stress (live_like, rolling OOS)",
        "",
        f"`{json.dumps(payload['stress'], sort_keys=True)}`",
        "",
        "## Pair leave-one-out (selected mix, rolling live_like)",
        "",
        f"`{json.dumps(payload['pair_loo'], sort_keys=True)}`",
        "",
        "## Promotion",
        "",
        payload["promotion"],
        "",
        "## Notes",
        "",
        "- Fee hurdle: fold-fit ridge on causal arm features + explicit fee/reserve thresholds.",
        "- Tox-only: fold-fit UM aggTrade ridge (TRADE_NAMES) with train quantiles; Vision "
        "bookDepth is not required for the tox leg used here.",
        "- Prior OOS: fee hurdle stronger; tox alone fragile under +25% fees — this campaign "
        "tests whether a disciplined mix recovers fee strength without calibrated crush.",
    ]
    DOC.write_text("\n".join(lines) + "\n")


def strip_rows(block: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in block.items() if k not in ("oos", "train")}
    out["train"] = {
        cand: {p: m for p, m in profiles.items()}
        for cand, profiles in block.get("train", {}).items()
    }
    out["oos"] = {}
    for cand, profiles in block["oos"].items():
        out["oos"][cand] = {p: profiles[p] for p in PROFILES if p in profiles}
    return out


def main() -> int:
    started = time.time()
    params_live = harness.live_baseline_params()
    params_entry = params_live.with_updates(**ev.ENTRY_PACK_KNOBS)
    symbols = tuple(DEFAULT_LIVE_PF)
    for symbol in symbols:
        proxy = default_spot_proxy(symbol)
        if proxy:
            PF_TO_SPOT[symbol] = proxy

    btc, _ = edge.load_pf_dense_bars("PF_XBTUSD", start=START, end=END)
    mid = float(np.nanmedian(btc.close))
    cache = ev.StateCache(params_entry, btc_mid=mid)
    base_cache = ev.StateCache(params_live, btc_mid=mid)
    full_entry = [cache.get(symbol, min_depth=0.012, max_depth=0.03) for symbol in symbols]
    full_base = [base_cache.get(symbol, min_depth=0.01, max_depth=0.03) for symbol in symbols]

    print("building UM toxicity feature sources…", flush=True)
    depths, ticks, data_audit = um.build_feature_sources(full_entry)

    rolling_folds = recency.folds_for(6, 4, 2)
    print(f"rolling folds: {[f.name for f in rolling_folds]}", flush=True)
    rolling_blocks: list[dict[str, Any]] = []
    rolling_fitted: list[FittedCleaners] = []
    for fold in rolling_folds:
        print(f"rolling {fold.name}…", flush=True)
        train = [slice_fut_pair(s, fold.train_start, fold.train_end) for s in full_entry]
        train_base = [
            slice_fut_pair(s, fold.train_start, fold.train_end) for s in full_base
        ]
        test = [
            slice_fut_pair(s, fold.validation_start, fold.validation_end)
            for s in full_entry
        ]
        test_base = [
            slice_fut_pair(s, fold.validation_start, fold.validation_end)
            for s in full_base
        ]
        block, fitted = score_window(
            fold.name,
            train,
            train_base,
            test,
            test_base,
            params_entry,
            params_live,
            depths,
            ticks,
            screen_on_train=True,
        )
        rolling_blocks.append(block)
        rolling_fitted.append(fitted)

    train_screen = pick_train_robust(rolling_blocks)
    selected = train_screen["selected"]
    print(f"train-selected mix: {selected}", flush=True)

    print("canonical holdout…", flush=True)
    hold_train = [
        slice_fut_pair(s, harness.TRAIN_START, harness.TRAIN_END) for s in full_entry
    ]
    hold_train_base = [
        slice_fut_pair(s, harness.TRAIN_START, harness.TRAIN_END) for s in full_base
    ]
    hold_test = [
        slice_fut_pair(s, harness.TRAIN_END, harness.HOLDOUT_END) for s in full_entry
    ]
    hold_base = [
        slice_fut_pair(s, harness.TRAIN_END, harness.HOLDOUT_END) for s in full_base
    ]
    holdout_block, _hold_fitted = score_window(
        "canonical_holdout",
        hold_train,
        hold_train_base,
        hold_test,
        hold_base,
        params_entry,
        params_live,
        depths,
        ticks,
        screen_on_train=False,
    )

    candidates = (
        "baseline",
        "entry_pack",
        "fee_hurdle",
        "tox_only",
        *MIX_RULES,
    )
    rolling_agg = {}
    rolling_rows = {}
    for cand in candidates:
        rolling_agg[cand] = {}
        rolling_rows[cand] = {}
        for profile in PROFILES:
            rows, m = aggregate_rows(rolling_blocks, cand, profile)
            rolling_agg[cand][profile] = m
            rolling_rows[cand][profile] = rows

    print("+25% fee stress…", flush=True)
    stress = {"fee_mult": {}, "note": "live_like rolling OOS with FuturesCostModel×mult"}
    for mult in (1.0, 1.25):
        stressed = {c: [] for c in (selected, "fee_hurdle", "tox_only")}
        for fold, fitted in zip(rolling_folds, rolling_fitted):
            test = [
                slice_fut_pair(s, fold.validation_start, fold.validation_end)
                for s in full_entry
            ]
            cbs = callbacks_for(fitted, test, depths, ticks)
            costs = FuturesCostModel(maker_bps=2.0 * mult, taker_bps=5.0 * mult)
            for cand in stressed:
                result = run(test, params_entry, "live_like", cbs[cand], costs=costs)
                stressed[cand].extend(position_rows(result, fold.name, "live_like"))
        stress["fee_mult"][str(mult)] = {
            cand: metrics(rows) for cand, rows in stressed.items()
        }

    mix_ll_rows = rolling_rows[selected]["live_like"]
    pair_loo = fee.concentration(mix_ll_rows)

    comparison = {
        "selected_rule": selected,
        "rolling": {
            "mix_live_like": rolling_agg[selected]["live_like"],
            "fee_live_like": rolling_agg["fee_hurdle"]["live_like"],
            "mix_calibrated": rolling_agg[selected]["calibrated"],
            "fee_calibrated": rolling_agg["fee_hurdle"]["calibrated"],
            "delta_live_like_net": (
                rolling_agg[selected]["live_like"]["net_pnl_usd"]
                - rolling_agg["fee_hurdle"]["live_like"]["net_pnl_usd"]
            ),
            "delta_calibrated_net": (
                rolling_agg[selected]["calibrated"]["net_pnl_usd"]
                - rolling_agg["fee_hurdle"]["calibrated"]["net_pnl_usd"]
            ),
            "fills_live_like": {
                "mix": rolling_agg[selected]["live_like"]["fills"],
                "fee": rolling_agg["fee_hurdle"]["live_like"]["fills"],
            },
        },
        "holdout": {
            "mix_live_like": holdout_block["oos"][selected]["live_like"],
            "fee_live_like": holdout_block["oos"]["fee_hurdle"]["live_like"],
            "mix_calibrated": holdout_block["oos"][selected]["calibrated"],
            "fee_calibrated": holdout_block["oos"]["fee_hurdle"]["calibrated"],
            "delta_live_like_net": (
                holdout_block["oos"][selected]["live_like"]["net_pnl_usd"]
                - holdout_block["oos"]["fee_hurdle"]["live_like"]["net_pnl_usd"]
            ),
            "delta_calibrated_net": (
                holdout_block["oos"][selected]["calibrated"]["net_pnl_usd"]
                - holdout_block["oos"]["fee_hurdle"]["calibrated"]["net_pnl_usd"]
            ),
            "fills_live_like": {
                "mix": holdout_block["oos"][selected]["live_like"]["fills"],
                "fee": holdout_block["oos"]["fee_hurdle"]["live_like"]["fills"],
            },
        },
    }

    fee_ll = rolling_agg["fee_hurdle"]["live_like"]["net_pnl_usd"]
    mix_ll = rolling_agg[selected]["live_like"]["net_pnl_usd"]
    fee_cal = rolling_agg["fee_hurdle"]["calibrated"]["net_pnl_usd"]
    mix_cal = rolling_agg[selected]["calibrated"]["net_pnl_usd"]
    hold_fee_ll = holdout_block["oos"]["fee_hurdle"]["live_like"]["net_pnl_usd"]
    hold_mix_ll = holdout_block["oos"][selected]["live_like"]["net_pnl_usd"]
    hold_fee_cal = holdout_block["oos"]["fee_hurdle"]["calibrated"]["net_pnl_usd"]
    hold_mix_cal = holdout_block["oos"][selected]["calibrated"]["net_pnl_usd"]
    stress_ok = (
        stress["fee_mult"]["1.25"][selected]["net_pnl_usd"]
        >= stress["fee_mult"]["1.25"]["fee_hurdle"]["net_pnl_usd"] - 0.5
    )
    beats_fee_ll = mix_ll > fee_ll + 0.25 and hold_mix_ll > hold_fee_ll + 0.25
    cal_ok = (
        mix_cal >= 0.85 * fee_cal
        and hold_mix_cal >= 0.85 * hold_fee_cal
    )
    if beats_fee_ll and cal_ok and stress_ok and mix_ll > 0 and hold_mix_ll > 0:
        verdict = "SHADOW CANDIDATE"
        promotion = (
            "Mix beats fee-hurdle-only on live_like (rolling + holdout) without crushing "
            "calibrated and without collapsing under +25% fees. Promote only to "
            "shadow-as-live-candidate (log size_mult); do NOT enable toxicity in live orders."
        )
        decision = (
            f"Train-robust rule `{selected}` is worth shadow promotion as a live candidate "
            "cleaner stack. Keep fee hurdle as the live control; toxicity stays shadow-only."
        )
    elif mix_ll >= fee_ll - 0.5 and hold_mix_ll >= hold_fee_ll - 0.5 and cal_ok:
        verdict = "REJECT — NO LIFT"
        promotion = (
            "Mix does not materially beat fee-hurdle-only on live_like. Reject as a "
            "shadow-as-live-candidate; keep fee hurdle live and toxicity shadow-only."
        )
        decision = (
            f"Selected `{selected}` is roughly fee-hurdle-equivalent or weaker. Mixing "
            "UM toxicity adds complexity without a clear edge."
        )
    else:
        verdict = "REJECT"
        promotion = (
            "Mix loses to fee-hurdle-only on live_like and/or crushes calibrated / fee "
            "stress. Reject — do not promote toxicity into the live cleaner path."
        )
        decision = (
            f"Selected `{selected}` fails the mix-vs-fee bar. Fee hurdle remains the "
            "stronger cleaner; tox mixing is not worth promoting."
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - started, 1),
        "verdict": verdict,
        "decision": decision,
        "promotion": promotion,
        "selected_rule": selected,
        "composition_rules": COMPOSITION_RULES,
        "architecture": {
            "substrate": "entry_pack flow_off min_depth=0.012",
            "fee_leg": "fold-fit ridge gross_bps + FeeHurdlePolicy",
            "tox_leg": "fold-fit UM TRADE_NAMES ridge; invalid→pass-through 1.0",
            "actions": [0.0, 0.5, 1.0],
            "live_toxicity_enabled": False,
        },
        "train_screen": train_screen,
        "rolling": {
            "folds": [serial(strip_rows(b)) for b in rolling_blocks],
            "fold_meta": [serial(f.__dict__) for f in rolling_folds],
            "aggregate": serial(rolling_agg),
        },
        "holdout": {
            "train": [harness.TRAIN_START, harness.TRAIN_END],
            "oos_window": [harness.TRAIN_END, harness.HOLDOUT_END],
            "oos": serial(strip_rows(holdout_block)["oos"]),
            "fee_thresholds_bps": serial(holdout_block["fee_thresholds_bps"]),
            "tox_thresholds": serial(holdout_block["tox_thresholds"]),
        },
        "comparison_vs_fee_hurdle": serial(comparison),
        "stress": serial(stress),
        "pair_loo": serial(
            {
                "by_pair_net": pair_loo["by_pair_net"],
                "leave_one_pair_out_net": pair_loo["leave_one_pair_out_net"],
                "min_leave_one_pair_out": pair_loo["min_leave_one_pair_out"],
            }
        ),
        "data_audit": serial(data_audit),
        "shadow_context": {
            "note": "Live fee hurdle + entry pack; toxicity shadow-only",
            "six_shadow_fills_hint": {
                "fee_hurdle_scaled": 0.06,
                "tox": -0.04,
                "deployed": -0.18,
            },
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(serial(payload), indent=2) + "\n")
    write_doc(payload)
    write_notebook(payload)
    print(json.dumps({"verdict": verdict, "selected": selected, "out": str(OUT)}, indent=2))
    print(f"elapsed_s={payload['elapsed_s']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
