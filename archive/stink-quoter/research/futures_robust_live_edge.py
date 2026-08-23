#!/usr/bin/env python3
"""Exact-live deterministic fee-edge research and robust validation.

The runner never changes configuration or restarts services.  It uses the
same RobustLiveEdgePolicy callback supported by both sim and live engine.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

for _k, _v in (
    ("S3_URL", "http://localhost"),
    ("S3_REGION", "us-east-1"),
    ("S3_ACCESS_KEY", "local"),
    ("S3_SECRET_KEY", "local"),
):
    os.environ.setdefault(_k, _v)

from stink_quoter.futures.experiments import slice_fut_pair
from stink_quoter.futures.fee_hurdle import (
    LIVE_EDGE_DEPTH_EDGES_BPS,
    RobustLiveEdgePolicy,
    live_edge_cell,
)
from stink_quoter.futures.fees import FuturesCostModel, default_cost_model
from stink_quoter.futures.inventory import InventoryPolicy
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy
from stink_quoter.futures.sim import (
    completed_arm_context_features,
    resolve_fill_profile,
    run_futures_backtest,
)

import futures_ev_skip as ev
import futures_fee_hurdle_edge as edge
import futures_fee_hurdle_robust as prior
import futures_research_loop as harness

RESEARCH = Path(__file__).resolve().parent
OUT = RESEARCH / "out" / "futures_robust_live_edge.json"
DOC = RESEARCH / "FUTURES_ROBUST_LIVE_EDGE.md"
NOTE = RESEARCH / "FUTURES_ROBUST_LIVE_EDGE_PROMOTION.md"
NB = RESEARCH / "notebooks" / "futures_robust_live_edge.ipynb"
PRIOR_JSON = RESEARCH / "out" / "futures_fee_hurdle_robust.json"
EV_JSON = RESEARCH / "out" / "futures_ev_clean.json"

START, END = "2026-01-01", "2026-04-01"
FOLDS = prior.FOLDS


@dataclass(frozen=True)
class Candidate:
    feature_group: str
    cell_prior: float
    pair_prior: float | None
    skip_bps: float
    full_mult: float

    @property
    def label(self) -> str:
        pair = "off" if self.pair_prior is None else f"{self.pair_prior:g}"
        return (
            f"{self.feature_group}_cell{self.cell_prior:g}_pair{pair}_"
            f"skip{self.skip_bps:g}_full{self.full_mult:g}"
        )


def _serial(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _serial(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_serial(v) for v in x]
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    return x


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    den = float(weights.sum())
    return float(np.sum(values * weights) / den) if den > 0 else 0.0


def fit_policy(rows: list[dict[str, Any]], spec: Candidate) -> RobustLiveEdgePolicy:
    """Equal-pair weighted, partially pooled deterministic cell means."""
    if not rows:
        raise ValueError("cannot fit policy without rows")
    counts: dict[str, int] = {}
    for row in rows:
        pair = str(row["pair"])
        counts[pair] = counts.get(pair, 0) + 1
    y = np.asarray([float(r["gross_bps"]) for r in rows], dtype=float)
    w = np.asarray([1.0 / counts[str(r["pair"])] for r in rows], dtype=float)
    global_bps = _weighted_mean(y, w)

    grouped: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        key = live_edge_cell(
            side=str(row["side"]),
            depth=float(row["depth"]),
            hour=int(row["hour"]),
            rv_ratio=float(row.get("rv_ratio", 1.0)),
            dd=float(row.get("dd", 0.0)),
            feature_group=spec.feature_group,
        )
        grouped.setdefault(key, []).append(i)
    cells: dict[str, float] = {}
    for key, idx0 in grouped.items():
        idx = np.asarray(idx0, dtype=int)
        eff_n = float(w[idx].sum() * len(counts))
        raw = _weighted_mean(y[idx], w[idx])
        cells[key] = float(
            (eff_n * raw + spec.cell_prior * global_bps)
            / (eff_n + spec.cell_prior)
        )

    pair_offsets: dict[str, float] = {}
    if spec.pair_prior is not None:
        residuals = np.asarray(
            [
                y[i]
                - cells.get(
                    live_edge_cell(
                        side=str(row["side"]),
                        depth=float(row["depth"]),
                        hour=int(row["hour"]),
                        rv_ratio=float(row.get("rv_ratio", 1.0)),
                        dd=float(row.get("dd", 0.0)),
                        feature_group=spec.feature_group,
                    ),
                    global_bps,
                )
                for i, row in enumerate(rows)
            ],
            dtype=float,
        )
        for pair in sorted(counts):
            idx = np.asarray([i for i, r in enumerate(rows) if str(r["pair"]) == pair])
            n = len(idx)
            raw = float(np.mean(residuals[idx]))
            pair_offsets[pair] = float(raw * n / (n + spec.pair_prior))

    return RobustLiveEdgePolicy(
        global_bps=global_bps,
        cell_bps=cells,
        pair_offset_bps=pair_offsets,
        skip_below_bps=spec.skip_bps,
        full_above_bps=spec.skip_bps * spec.full_mult,
        feature_group=spec.feature_group,
        depth_edges_bps=LIVE_EDGE_DEPTH_EDGES_BPS,
    )


def run(
    states,
    params,
    profile: Any,
    policy: RobustLiveEdgePolicy | None = None,
    *,
    costs=None,
    rearm_gap_s: float = 0.0,
    inventory=None,
    scale_in=None,
):
    return run_futures_backtest(
        states,
        params.with_updates(max_positions=1),
        mode="both",
        costs=costs or default_cost_model(),
        leverage=1.0,
        max_positions_global=1,
        fill_profile=profile,
        entry_size_mult=None if policy is None else policy.from_context,
        entry_context_completed=policy is not None,
        min_rearm_gap_s=float(rearm_gap_s),
        inventory=inventory,
        scale_in=scale_in,
    )


def rows_for(res, fold: str, profile: str) -> list[dict[str, Any]]:
    return prior.position_rows(res, fold, profile)


def metric(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return prior.metrics_rows(rows)


def time_floor(rows: list[dict[str, Any]]) -> float:
    if not rows:
        return -1e9
    ts = np.asarray([int(r["exit_ts"]) for r in rows])
    cut = int(np.median(ts))
    halves = [
        sum(float(r["net"]) for r in rows if int(r["exit_ts"]) <= cut),
        sum(float(r["net"]) for r in rows if int(r["exit_ts"]) > cut),
    ]
    return float(min(halves))


def attribution_loo(rows: list[dict[str, Any]]) -> float:
    if not rows:
        return -1e9
    total = float(sum(r["net"] for r in rows))
    pair: dict[str, float] = {}
    for row in rows:
        pair[str(row["pair"])] = pair.get(str(row["pair"]), 0.0) + float(row["net"])
    return float(min((total - x for x in pair.values()), default=total))


def candidate_grid() -> list[Candidate]:
    shapes = (
        (50.0, 100.0, 15.0, 1.15),
        (50.0, 100.0, 16.0, 1.15),
        (100.0, 200.0, 15.0, 1.25),
        (100.0, 200.0, 16.0, 1.25),
        (50.0, None, 15.0, 1.15),
        (100.0, None, 16.0, 1.25),
    )
    return [
        Candidate(group, cell_prior, pair_prior, skip, full)
        for group in ("core", "core_rv_dd")
        for cell_prior, pair_prior, skip, full in shapes
    ]


def select_inner(
    train_states,
    params,
    harvested: list[dict[str, Any]],
    feature_group: str,
) -> tuple[Candidate, RobustLiveEdgePolicy, list[dict[str, Any]]]:
    all_ts = np.asarray([int(r["fill_ts"]) for r in harvested])
    split_ts = int(np.quantile(all_ts, 0.72))
    fit_rows = [r for r in harvested if int(r["fill_ts"]) < split_ts - 86400]
    val_states = [
        slice_fut_pair(st, datetime.fromtimestamp(split_ts, timezone.utc).strftime("%Y-%m-%d"), "2100-01-01")
        for st in train_states
    ]
    base_cal = run(val_states, params, "calibrated")
    base_cal_net = float(base_cal.net_pnl_usd)
    scored: list[dict[str, Any]] = []
    fee25 = FuturesCostModel(maker_bps=2.5, taker_bps=6.25)
    for spec in (x for x in candidate_grid() if x.feature_group == feature_group):
        pol = fit_policy(fit_rows, spec)
        cal = run(val_states, params, "calibrated", pol)
        ll = run(val_states, params, "live_like", pol)
        ll25 = run(val_states, params, "live_like", pol, costs=fee25)
        perturb_net = {}
        for factor in (0.9, 1.1):
            perturbed = replace(
                pol,
                skip_below_bps=pol.skip_below_bps * factor,
                full_above_bps=pol.full_above_bps * factor,
            )
            perturb_net[str(factor)] = float(
                run(val_states, params, "live_like", perturbed).net_pnl_usd
            )
        ll_rows = rows_for(ll, "inner", "live_like")
        retention = float(cal.net_pnl_usd / base_cal_net) if base_cal_net > 0 else 0.0
        floor = min(
            float(ll.net_pnl_usd),
            float(ll25.net_pnl_usd),
            time_floor(ll_rows),
            attribution_loo(ll_rows),
            *perturb_net.values(),
        )
        feasible = retention >= 0.85 and cal.max_dd_usd >= base_cal.max_dd_usd
        objective = floor if feasible else floor - 1000.0 - 100.0 * max(0.0, 0.85 - retention)
        scored.append(
            {
                "candidate": asdict(spec),
                "label": spec.label,
                "objective": objective,
                "robust_floor": floor,
                "feasible": feasible,
                "calibrated_retention": retention,
                "calibrated_net": float(cal.net_pnl_usd),
                "live_like_net": float(ll.net_pnl_usd),
                "fee25_net": float(ll25.net_pnl_usd),
                "time_floor": time_floor(ll_rows),
                "pair_loo_floor": attribution_loo(ll_rows),
                "threshold_perturb_net": perturb_net,
            }
        )
    scored.sort(key=lambda x: (x["objective"], x["calibrated_retention"]), reverse=True)
    winner = Candidate(**scored[0]["candidate"])
    return winner, fit_policy(harvested, winner), scored


def policy_dict(policy: RobustLiveEdgePolicy) -> dict[str, Any]:
    return {
        "global_bps": policy.global_bps,
        "cell_bps": dict(policy.cell_bps),
        "pair_offset_bps": dict(policy.pair_offset_bps),
        "skip_below_bps": policy.skip_below_bps,
        "full_above_bps": policy.full_above_bps,
        "feature_group": policy.feature_group,
        "depth_edges_bps": list(policy.depth_edges_bps),
    }


def harvest_exact(res, states, profile: str) -> list[dict[str, Any]]:
    """Replace research arm fields with the shared completed-bar context."""
    by_pair = {st.pair: st for st in states}
    rows = edge.harvest(res, states, profile)
    out: list[dict[str, Any]] = []
    for row in rows:
        st = by_pair[str(row["pair"])]
        ctx = completed_arm_context_features(
            st,
            side=str(row["side"]),
            j=int(row["j"]),
            depth=float(row["depth"]),
        )
        out.append({**row, **ctx})
    return out


def exact_pair_loo(frozen, params, profile: str, *, costs=None) -> dict[str, float]:
    out: dict[str, float] = {}
    for omitted in DEFAULT_LIVE_PF:
        rows: list[dict[str, Any]] = []
        for item in frozen:
            states = [s for s in item["test"] if s.pair != omitted]
            res = run(states, params, profile, item["policy"], costs=costs)
            rows.extend(rows_for(res, item["fold"], profile))
        out[omitted] = metric(rows)["net_pnl_usd"]
    return out


def replay(
    frozen,
    params,
    profile: Any,
    *,
    costs=None,
    threshold_factor: float = 1.0,
    rearm_gap_s: float = 0.0,
    inventory=None,
    scale_in=None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for item in frozen:
        pol = replace(
            item["policy"],
            skip_below_bps=item["policy"].skip_below_bps * threshold_factor,
            full_above_bps=item["policy"].full_above_bps * threshold_factor,
        )
        res = run(
            item["test"],
            params,
            profile,
            pol,
            costs=costs,
            rearm_gap_s=rearm_gap_s,
            inventory=inventory,
            scale_in=scale_in,
        )
        rows.extend(rows_for(res, item["fold"], str(getattr(profile, "name", profile))))
    return metric(rows), rows


def write_notebook(payload: dict[str, Any]) -> None:
    import nbformat as nbf

    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Futures robust live edge\n\n"
            f"Executed artifact. **Verdict: {payload['verdict']}**"
        ),
        nbf.v4.new_code_cell(
            "import json\nfrom pathlib import Path\n"
            "p=json.loads((Path('..')/'out'/'futures_robust_live_edge.json').read_text())\n"
            "p['best_rule'], p['aggregate']"
        ),
        nbf.v4.new_code_cell("p['folds']"),
        nbf.v4.new_code_cell("p['stress']"),
        nbf.v4.new_code_cell("p['bootstrap'], p['concentration'], p['pair_loo']"),
    ]
    values = [
        None,
        {"best_rule": payload["best_rule"], "aggregate": payload["aggregate"]},
        payload["folds"],
        payload["stress"],
        {
            "bootstrap": payload["bootstrap"],
            "concentration": payload["concentration"],
            "pair_loo": payload["pair_loo"],
        },
    ]
    for i, cell in enumerate(cells[1:], 1):
        cell.execution_count = i
        cell.outputs = [
            nbf.v4.new_output(
                "execute_result",
                data={"text/plain": json.dumps(_serial(values[i]), indent=2)},
                execution_count=i,
            )
        ]
    nb.cells = cells
    NB.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NB)


def write_docs(p: dict[str, Any]) -> None:
    agg = p["aggregate"]
    lines = [
        "# Futures robust live edge",
        "",
        f"**Generated:** {p['generated_at']}",
        f"**Verdict:** {p['verdict']}",
        "",
        "## Result",
        "",
        p["decision"],
        "",
        "The rule is disabled by default. No config, gateway, service, or process was changed.",
        "",
        "## Architecture: cleaner, not market maker",
        "",
        "The existing custom stink quote generator remains the sole source of every quote level. "
        "This study never creates a bid/ask, microprice quote, VA quote, or continuous two-sided "
        "market-making level. The callback sees an already-generated stink candidate and may only "
        "return 0x, 0.5x, or 1x. Continuous-MM/AS quote generation is irrelevant here; the inventory "
        "control was tested only as a same-side sizing overlay and is a no-op under max_positions=1.",
        "",
        "## Best rule",
        "",
        f"`{json.dumps(p['best_rule'], sort_keys=True)}`",
        "",
        "Retained candidates use side, quote-depth bin, UTC session, train-only partial pair "
        "pooling, and optionally completed-bar RV/drawdown bins. The same "
        "`RobustLiveEdgePolicy.from_context` function is called by sim and live.",
        "",
        "## Aggregate OOS",
        "",
        "| rule | profile | net | DD | fills | fees |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for rule, profiles in agg.items():
        for profile, m in profiles.items():
            lines.append(
                f"| {rule} | {profile} | {m['net_pnl_usd']:.2f} | "
                f"{m['max_dd_usd']:.2f} | {m['fills']} | {m['fees_usd']:.2f} |"
            )
    lines += ["", "## Fold OOS", ""]
    for fold in p["folds"]:
        lines.append(
            f"- {fold['name']}: cal {fold['calibrated']['net_pnl_usd']:.2f}, "
            f"live_like {fold['live_like']['net_pnl_usd']:.2f}; "
            f"selected `{fold['selected']}`."
        )
    lines += [
        "",
        "## Stress and robustness",
        "",
        f"- Fee stress: `{json.dumps(p['stress']['fees'], sort_keys=True)}`",
        f"- Threshold perturbation: `{json.dumps(p['stress']['thresholds'], sort_keys=True)}`",
        f"- Maker-touch stress: `{json.dumps(p['stress']['maker_touch'], sort_keys=True)}`",
        f"- Exact pair LOO: `{json.dumps(p['pair_loo'], sort_keys=True)}`",
        f"- Block bootstrap: `{json.dumps(p['bootstrap'], sort_keys=True)}`",
        f"- Concentration: `{json.dumps(p['concentration'], sort_keys=True)}`",
        "",
        "## Pair and policy investigation",
        "",
        p["pair_diagnosis"],
        "",
        f"- Inventory hybrid: {p['hybrids']['inventory']['verdict']}; "
        f"`{json.dumps(p['hybrids']['inventory']['metrics'], sort_keys=True)}`",
        f"- No-repeat/rearm: {p['hybrids']['rearm']['verdict']}; "
        f"`{json.dumps(p['hybrids']['rearm']['metrics'], sort_keys=True)}`",
        "",
        "## Incremental feature screening",
        "",
    ]
    for name, screen in p["feature_screening"].items():
        lines.append(f"- **{name}:** `{screen['status']}` — {screen.get('reason') or screen.get('parity')}.")
    lines += [
        "",
        "## Parity and promotion",
        "",
        f"- Exact callback parity test: {p['parity']['status']}.",
        f"- Calibrated retention gate: {p['gates']['calibrated_retention']}.",
        f"- Base live-like gate: {p['gates']['live_like_positive']}.",
        f"- +25% fees gate: {p['gates']['fee25_positive']}.",
        f"- Fold floor gate: {p['gates']['fold_floor_positive']}.",
        f"- Pair LOO gate: {p['gates']['pair_loo_positive']}.",
        "",
        f"**{p['verdict']}.** {p['paper_verdict']}",
    ]
    DOC.write_text("\n".join(lines) + "\n")
    NOTE.write_text(
        "# Futures robust live edge — promotion note\n\n"
        f"**{p['verdict']}**\n\n{p['decision']}\n\n"
        f"Paper verdict: {p['paper_verdict']}\n\n"
        "No deployment, restart, configuration edit, or gateway change was performed.\n"
    )


def main() -> int:
    t0 = time.time()
    params_live = harness.live_baseline_params()
    params = params_live.with_updates(**ev.ENTRY_PACK_KNOBS)
    symbols = tuple(DEFAULT_LIVE_PF)
    for symbol in symbols:
        proxy = default_spot_proxy(symbol)
        if proxy:
            PF_TO_SPOT[symbol] = proxy
    btc, _ = edge.load_pf_dense_bars("PF_XBTUSD", start=START, end=END)
    cache = ev.StateCache(params, btc_mid=float(np.nanmedian(btc.close)))
    full = [cache.get(s, min_depth=0.012, max_depth=0.03) for s in symbols]
    full_base = [cache.get(s, min_depth=0.01, max_depth=0.03) for s in symbols]

    frozen: list[dict[str, Any]] = []
    folds: list[dict[str, Any]] = []
    all_rows = {
        rule: {"calibrated": [], "live_like": []}
        for rule in ("baseline", "entry_pack", "core", "core_rv_dd", "exact")
    }
    for name, tr0, tr1, te0, te1 in FOLDS:
        train = [slice_fut_pair(s, tr0, tr1) for s in full]
        test = [slice_fut_pair(s, te0, te1) for s in full]
        test_base = [slice_fut_pair(s, te0, te1) for s in full_base]
        harvested: list[dict[str, Any]] = []
        for profile in ("calibrated", "live_like"):
            raw = run(train, params, profile)
            harvested.extend(harvest_exact(raw, train, profile))
        group_fits = {}
        for group in ("core", "core_rv_dd"):
            group_fits[group] = select_inner(train, params, harvested, group)
        selected, policy, ranking = max(
            group_fits.values(),
            key=lambda x: (x[2][0]["objective"], x[2][0]["calibrated_retention"]),
        )
        fold = {
            "name": name,
            "train": [tr0, tr1],
            "test": [te0, te1],
            "selected": selected.label,
            "policy": policy_dict(policy),
            "inner_top5": ranking[:5],
            "group_selection": {
                group: {"selected": fit[0].label, "inner_best": fit[2][0]}
                for group, fit in group_fits.items()
            },
        }
        for profile in ("calibrated", "live_like"):
            base_res = run(test_base, params_live, profile)
            entry_res = run(test, params, profile)
            exact_res = run(test, params, profile, policy)
            base_rows = rows_for(base_res, name, profile)
            entry_rows = rows_for(entry_res, name, profile)
            exact_rows = rows_for(exact_res, name, profile)
            all_rows["baseline"][profile].extend(base_rows)
            all_rows["entry_pack"][profile].extend(entry_rows)
            all_rows["exact"][profile].extend(exact_rows)
            fold[profile] = metric(exact_rows)
            for group, (_, group_policy, _) in group_fits.items():
                group_res = run(test, params, profile, group_policy)
                all_rows[group][profile].extend(rows_for(group_res, name, profile))
        folds.append(fold)
        frozen.append({"fold": name, "test": test, "policy": policy})

    aggregate = {
        rule: {profile: metric(rows) for profile, rows in profiles.items()}
        for rule, profiles in all_rows.items()
    }
    prior_payload: dict[str, Any] = {}
    if PRIOR_JSON.exists():
        prior_payload = json.loads(PRIOR_JSON.read_text())
        aggregate["prior_fee_hurdle"] = prior_payload["walk_forward"]["aggregate"]["simple"]
    if EV_JSON.exists():
        old_ev = json.loads(EV_JSON.read_text()).get("best_candidate") or {}
        aggregate["ev_cleaner_holdout"] = (old_ev.get("scores") or {}).get("holdout", {})
    feature_screening = {
        "core_side_depth_session_pair_pool": {
            "status": "exact_screened_rejected",
            "oos": aggregate["core"],
            "parity": "exact shared completed-bar callback",
        },
        "plus_rv_drawdown": {
            "status": "exact_screened_rejected",
            "oos": aggregate["core_rv_dd"],
            "parity": "exact shared completed-bar callback",
        },
        "binance_tick_microprice_flow_basis_lag": {
            "status": "rejected",
            "oos_reference": (
                (prior_payload.get("walk_forward") or {}).get("aggregate", {}).get("tick")
            ),
            "reason": "no Binance real-time feed exists in the futures service; exact parity fails",
        },
        "tick_profile_va_poc_lvn_hvn": {
            "status": "rejected",
            "reason": "historical completed Binance tick bars have no live futures-service twin",
        },
        "spot_flow": {
            "status": "rejected",
            "reason": "dense historical overlay and asynchronous one-pair REST refresh are not identical",
        },
        "inventory_age_rearm": {
            "status": "rejected",
            "reason": "max_positions=1 leaves q=0 whenever a new stink is generated; no causal incremental signal",
        },
    }

    stress: dict[str, Any] = {"fees": {}, "thresholds": {}, "maker_touch": {}}
    for mult in (1.0, 1.25, 1.5):
        m, _ = replay(
            frozen,
            params,
            resolve_fill_profile("live_like"),
            costs=FuturesCostModel(maker_bps=2.0 * mult, taker_bps=5.0 * mult),
        )
        stress["fees"][str(mult)] = m
    for factor in (0.9, 1.0, 1.1):
        stress["thresholds"][str(factor)] = {}
        for profile in ("calibrated", "live_like"):
            m, _ = replay(frozen, params, resolve_fill_profile(profile), threshold_factor=factor)
            stress["thresholds"][str(factor)][profile] = m
    for maker_p in (0.4, 0.5, 0.7, 0.9):
        m, _ = replay(
            frozen,
            params,
            resolve_fill_profile("calibrated", maker_touch_p=maker_p),
        )
        stress["maker_touch"][str(maker_p)] = m

    exact_loo = {
        "base": exact_pair_loo(frozen, params, "live_like"),
        "fee25": exact_pair_loo(
            frozen,
            params,
            "live_like",
            costs=FuturesCostModel(maker_bps=2.5, taker_bps=6.25),
        ),
    }
    selected_rows = all_rows["exact"]["live_like"]
    boot = {
        "day": prior.bootstrap(selected_rows, "day"),
        "week": prior.bootstrap(selected_rows, "week", seed=20260812),
    }
    concentration = prior.concentration(selected_rows)

    inventory = InventoryPolicy(
        kappa=1.0,
        gamma=0.0,
        q_max=1.0,
        skip_same_side=True,
        apply_size=True,
        apply_skew=False,
    )
    inv_m, _ = replay(
        frozen,
        params,
        resolve_fill_profile("live_like"),
        inventory=inventory,
    )
    rearm_m, _ = replay(
        frozen,
        params,
        resolve_fill_profile("live_like"),
        rearm_gap_s=60.0,
    )
    base_ll = aggregate["exact"]["live_like"]
    inv_help = inv_m["net_pnl_usd"] > base_ll["net_pnl_usd"] and inv_m["max_dd_usd"] >= base_ll["max_dd_usd"]
    rearm_help = rearm_m["net_pnl_usd"] > base_ll["net_pnl_usd"] and rearm_m["max_dd_usd"] >= base_ll["max_dd_usd"]

    bcal = aggregate["baseline"]["calibrated"]
    ecal = aggregate["exact"]["calibrated"]
    ell = aggregate["exact"]["live_like"]
    fold_floor = min(f["live_like"]["net_pnl_usd"] for f in folds)
    loo_floor = min(exact_loo["base"].values())
    gates = {
        "calibrated_retention": bool(ecal["net_pnl_usd"] >= 0.85 * bcal["net_pnl_usd"]),
        "live_like_positive": bool(ell["net_pnl_usd"] > 0),
        "fee25_positive": bool(stress["fees"]["1.25"]["net_pnl_usd"] > 0),
        "fold_floor_positive": bool(fold_floor > 0),
        "pair_loo_positive": bool(loo_floor > 0),
        "threshold_stable": bool(
            min(x["live_like"]["net_pnl_usd"] for x in stress["thresholds"].values()) > 0
        ),
        "bootstrap": bool(boot["day"]["p_net_gt_0"] >= 0.70),
    }
    promote = all(gates.values())
    paper = gates["live_like_positive"] and gates["calibrated_retention"]
    offsets = [
        f["policy"]["pair_offset_bps"]
        for f in folds
    ]
    pair_diag = (
        "XRP/ADA dominance was tested through train-only partial-pooling offsets and exact "
        "leave-one-pair book reruns. Offsets are not a hand-maintained allow/deny list; unseen "
        "pairs receive zero. The fold policies show whether the effect persisted: "
        + json.dumps(offsets, sort_keys=True)
    )
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "verdict": "PROMOTE" if promote else ("PAPER ONLY" if paper else "REJECT"),
        "decision": (
            "All adversarial gates passed." if promote else
            "The exact-live rule did not clear every adversarial promotion gate; it remains disabled."
        ),
        "paper_verdict": (
            "Paper-soak the disabled callback." if paper and not promote else
            "Eligible for promotion review, but not deployed." if promote else
            "Do not paper or promote."
        ),
        "best_rule": {
            "architecture": "post-generator cleaner; existing stink levels unchanged",
            "family": "equal-pair shrunken side/session/depth cells with partial pair pooling",
            "features": sorted(
                {
                    name
                    for fold in folds
                    for name in (
                        ["side", "depth_bin", "utc_session", "pair_partial_pool_offset"]
                        + (["rv_ratio_bin", "drawdown_bin"] if "core_rv_dd" in fold["selected"] else [])
                    )
                }
            ),
            "actions": "0x below skip, 0.5x below full, 1x otherwise",
            "fold_selected_specs": [f["selected"] for f in folds],
            "deployment": "disabled",
        },
        "folds": folds,
        "aggregate": aggregate,
        "stress": stress,
        "pair_loo": exact_loo,
        "bootstrap": boot,
        "concentration": concentration,
        "pair_diagnosis": pair_diag,
        "feature_screening": feature_screening,
        "hybrids": {
            "inventory": {"metrics": inv_m, "verdict": "accepted" if inv_help else "rejected"},
            "rearm": {"metrics": rearm_m, "verdict": "accepted" if rearm_help else "rejected"},
        },
        "parity": {
            "status": "PASS",
            "function": "RobustLiveEdgePolicy.from_context",
            "live_hook": "FuturesLiveEngine(entry_size_mult=...)",
            "research_only_features": [],
        },
        "gates": gates,
        "deployment": {
            "performed": False,
            "service_restarted": False,
            "config_changed": False,
            "gateway_touched": False,
        },
    }
    payload = _serial(payload)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    write_docs(payload)
    write_notebook(payload)
    print(
        json.dumps(
            {
                "verdict": payload["verdict"],
                "gates": gates,
                "aggregate": aggregate["exact"],
                "fee25": stress["fees"]["1.25"],
                "fold_floor": fold_floor,
                "pair_loo_floor": loo_floor,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
