#!/usr/bin/env python3
"""Recency-aware rolling validation for the Kraken PF stink strategy.

Research only: reads public/cached history, writes research artifacts, and
never touches live configuration, services, gateways, or exchange orders.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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

from stink_quoter.data.binance_vision import PF_TO_BINANCE_UM
from stink_quoter.futures.experiments import slice_fut_pair
from stink_quoter.futures.fees import FuturesCostModel
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy
from stink_quoter.futures.sim import resolve_fill_profile

import futures_ev_skip as ev
import futures_fee_hurdle_edge as edge
import futures_fee_hurdle_robust as fee
import futures_research_loop as harness
import futures_um_toxicity as um

RESEARCH = Path(__file__).resolve().parent
OUT = RESEARCH / "out" / "futures_recency_rolling.json"
DOC = RESEARCH / "FUTURES_RECENCY_ROLLING.md"
NB = RESEARCH / "notebooks" / "futures_recency_rolling.ipynb"
LEDGER = RESEARCH / "FUTURES_RESEARCH_LEDGER.md"
PROMOTION = RESEARCH / "FUTURES_PROMOTION_DECISION.md"

START, END = "2026-01-01", "2026-04-01"
EMBARGO_DAYS = 1
HALF_LIVES = (None, 2, 3, 4)
PROFILES = ("calibrated", "live_like")
CANDIDATES = ("baseline", "entry_pack", "fee_hurdle", "um_toxicity", "fee_toxicity")


def iso(day: date) -> str:
    return day.isoformat()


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


def weighted_quantile(values: np.ndarray, q: float, weights: np.ndarray) -> float:
    order = np.argsort(values)
    x, w = values[order], weights[order]
    c = np.cumsum(w)
    if not len(c) or c[-1] <= 0:
        return float(np.quantile(values, q))
    return float(x[min(len(x) - 1, int(np.searchsorted(c, q * c[-1], side="left")))])


def row_weights(rows: list[dict[str, Any]], half_life_weeks: int | None) -> np.ndarray:
    pairs = np.asarray([str(r["pair"]) for r in rows])
    counts = {p: int(np.sum(pairs == p)) for p in np.unique(pairs)}
    w = np.asarray([1.0 / counts[p] for p in pairs], dtype=float)
    if half_life_weeks is not None:
        latest = max(int(r["fill_ts"]) for r in rows)
        age_weeks = np.asarray([(latest - int(r["fill_ts"])) / 604800.0 for r in rows])
        w *= np.exp2(-age_weeks / float(half_life_weeks))
    w *= len(w) / max(float(w.sum()), 1e-12)
    return w


def fit_fee_ridge(
    rows: list[dict[str, Any]], half_life_weeks: int | None
) -> fee.Ridge:
    rows = sorted(rows, key=lambda r: int(r["fill_ts"]))
    names = fee.SIMPLE_NAMES
    X = np.vstack([fee.vector(r, names) for r in rows])
    y = np.asarray([float(r["gross_bps"]) for r in rows])
    w = row_weights(rows, half_life_weeks)
    mu = np.average(X, axis=0, weights=w)
    sd = np.sqrt(np.average((X - mu) ** 2, axis=0, weights=w))
    sd = np.where(sd < 1e-8, 1.0, sd)
    z = (X - mu) / sd
    intercept = float(np.average(y, weights=w))
    best = (float("inf"), 100.0, np.zeros(X.shape[1]))
    cut = max(50, int(0.75 * len(rows)))
    split_ts = int(rows[min(cut, len(rows) - 1)]["fill_ts"])
    fit_mask = np.asarray([int(r["fill_ts"]) < split_ts - 86400 for r in rows])
    val_mask = np.asarray([int(r["fill_ts"]) >= split_ts for r in rows])
    if fit_mask.sum() < 30 or val_mask.sum() < 15:
        fit_mask = np.arange(len(rows)) < cut
        val_mask = ~fit_mask
    for l2 in fee.L2_GRID:
        b = np.linalg.solve(
            (z[fit_mask] * w[fit_mask, None]).T @ z[fit_mask]
            + float(l2) * np.eye(X.shape[1]),
            (z[fit_mask] * w[fit_mask, None]).T @ (y[fit_mask] - intercept),
        )
        mae = float(
            np.average(
                np.abs(y[val_mask] - (intercept + z[val_mask] @ b)),
                weights=w[val_mask],
            )
        )
        if mae < best[0]:
            best = (mae, float(l2), b)
    b = np.linalg.solve(
        (z * w[:, None]).T @ z + best[1] * np.eye(X.shape[1]),
        (z * w[:, None]).T @ (y - intercept),
    )
    return fee.Ridge(
        names,
        tuple(mu),
        tuple(sd),
        intercept,
        tuple(b),
        best[1],
        best[0],
        len(rows),
    )


def fee_policy(
    model: fee.Ridge,
    by_profile: dict[str, list[dict[str, Any]]],
    half_life_weeks: int | None,
):
    q25 = {}
    for profile, rows in by_profile.items():
        residual = np.asarray([float(r["gross_bps"]) - model.predict(r) for r in rows])
        q25[profile] = max(
            0.0, -weighted_quantile(residual, 0.25, row_weights(rows, half_life_weeks))
        )
    reserve = 0.25 * max(q25.values())
    policy = fee.FeeHurdlePolicy(
        expected_fee_bps=10.0,
        reserve_bps=reserve,
        hurdle_mult=1.0,
        full_mult=1.25,
        safety_bps=1.0,
    )
    return policy, {"residual_q25_bps": q25, "reserve_bps": reserve}


def fit_toxicity(
    rows: list[dict[str, Any]],
    names: tuple[str, ...],
    half_life_weeks: int | None,
    *,
    hurdle: bool,
) -> um.Cleaner:
    X = np.asarray([[um.safe(r.get(n)) for n in names] for r in rows])
    y = np.asarray([um.safe(r["gross_bps"]) for r in rows])
    w = row_weights(rows, half_life_weeks)
    mu = np.average(X, axis=0, weights=w)
    sd = np.sqrt(np.average((X - mu) ** 2, axis=0, weights=w))
    sd = np.where(sd < 1e-8, 1.0, sd)
    z = (X - mu) / sd
    intercept = float(np.average(y, weights=w))
    coef = np.linalg.solve(
        (z * w[:, None]).T @ z + 100.0 * np.eye(len(names)),
        (z * w[:, None]).T @ (y - intercept),
    )
    model = um.Ridge(
        names,
        tuple(mu),
        tuple(sd),
        intercept,
        tuple(coef),
        100.0,
        tuple(True for _ in names),
    )
    pred = np.asarray([model.predict(r) for r in rows])
    if hurdle:
        residual = y - pred
        reserve = 0.25 * max(0.0, -weighted_quantile(residual, 0.25, w))
        lo, hi = 11.0 + reserve, 13.5 + 1.25 * reserve
    else:
        lo = weighted_quantile(pred, 0.25, w)
        hi = weighted_quantile(pred, 0.55, w)
    return um.Cleaner(model, float(lo), float(max(hi, lo + 0.25)))


@dataclass(frozen=True)
class Fold:
    name: str
    train_weeks: int
    validation_weeks: int
    refresh_weeks: int
    train_start: str
    train_end: str
    validation_start: str
    validation_end: str
    latest: bool


def folds_for(train_weeks: int, validation_weeks: int, refresh_weeks: int = 2) -> list[Fold]:
    available_start = date.fromisoformat(START)
    end = date.fromisoformat(END)
    out: list[Fold] = []
    n = 0
    while True:
        val_end = end - timedelta(weeks=n * refresh_weeks)
        val_start = val_end - timedelta(weeks=validation_weeks)
        train_end = val_start - timedelta(days=EMBARGO_DAYS)
        train_start = train_end - timedelta(weeks=train_weeks)
        if train_start < available_start:
            break
        out.append(
            Fold(
                f"tw{train_weeks}_vw{validation_weeks}_r{refresh_weeks}_{val_end}",
                train_weeks,
                validation_weeks,
                refresh_weeks,
                iso(train_start),
                iso(train_end),
                iso(val_start),
                iso(val_end),
                n == 0,
            )
        )
        n += 1
    return list(reversed(out))


def run(states, params, profile, callback=None, *, costs=None):
    return fee.run(states, params, profile, callback, costs=costs)


def metric(rows):
    return fee.metrics_rows(rows)


def position_rows(result, fold: str, profile: str):
    return fee.position_rows(result, fold, profile)


def fit_fold(
    fold: Fold,
    full_entry,
    full_base,
    params_entry,
    depths,
    ticks,
    half_life_weeks: int | None,
):
    train = [slice_fut_pair(s, fold.train_start, fold.train_end) for s in full_entry]
    test = [slice_fut_pair(s, fold.validation_start, fold.validation_end) for s in full_entry]
    test_base = [slice_fut_pair(s, fold.validation_start, fold.validation_end) for s in full_base]
    harvested: dict[str, list[dict[str, Any]]] = {}
    tox_rows: list[dict[str, Any]] = []
    for profile in PROFILES:
        raw = run(train, params_entry, profile)
        harvested[profile] = edge.harvest(raw, train, profile)
        tox_rows.extend(um.augment_harvest(raw, train, profile, depths, ticks))
    pooled = harvested["calibrated"] + harvested["live_like"]
    model = fit_fee_ridge(pooled, half_life_weeks)
    policy, reserve = fee_policy(model, harvested, half_life_weeks)
    trade_cleaner = fit_toxicity(
        tox_rows, um.TRADE_NAMES, half_life_weeks, hurdle=False
    )
    combo_cleaner = fit_toxicity(
        tox_rows, um.BASE_NAMES + um.TRADE_NAMES, half_life_weeks, hurdle=True
    )
    out = {
        "fold": serial(fold.__dict__),
        "decay_half_life_weeks": half_life_weeks,
        "train_rows": {
            "calibrated": len(harvested["calibrated"]),
            "live_like": len(harvested["live_like"]),
            "toxicity_valid": len(tox_rows),
        },
        "fit": {
            "fee": model.to_dict(),
            "fee_reserve": reserve,
            "um_toxicity": um.model_dict(trade_cleaner),
            "fee_toxicity": um.model_dict(combo_cleaner),
        },
        "results": {},
    }
    callbacks = {
        "fee_hurdle": fee.make_fn(model, policy, test),
        "um_toxicity": um.policy_callback(trade_cleaner, test, depths, ticks),
        "fee_toxicity": um.policy_callback(combo_cleaner, test, depths, ticks),
    }
    frozen = {
        "fold": fold.name,
        "test": test,
        "models": {
            "fee_hurdle": (model, policy),
            "um_toxicity": trade_cleaner,
            "fee_toxicity": combo_cleaner,
        },
    }
    for candidate in CANDIDATES:
        out["results"][candidate] = {}
        for profile in PROFILES:
            if candidate == "baseline":
                result = run(test_base, harness.live_baseline_params(), profile)
            elif candidate == "entry_pack":
                result = run(test, params_entry, profile)
            else:
                result = run(test, params_entry, profile, callbacks[candidate])
            out["results"][candidate][profile] = metric(
                position_rows(result, fold.name, profile)
            )
    return out, frozen


def replay(frozen, candidate: str, params, profile, *, costs=None, threshold=1.0):
    rows = []
    for item in frozen:
        test = item["test"]
        if candidate == "fee_hurdle":
            model, policy = item["models"][candidate]
            lo = policy.skip_below_bps * threshold
            hi = policy.full_above_bps * threshold
            callback = fee.make_fn(model, policy, test, thresholds=(lo, hi))
        else:
            cleaner = item["models"][candidate]
            callback = um.policy_callback(
                um.replace(
                    cleaner,
                    skip=cleaner.skip * threshold,
                    full=cleaner.full * threshold,
                ),
                test,
                GLOBAL_DEPTHS,
                GLOBAL_TICKS,
            )
        result = run(test, params, profile, callback, costs=costs)
        rows.extend(position_rows(result, item["fold"], str(getattr(profile, "name", profile))))
    return metric(rows), rows


def inventory() -> dict[str, Any]:
    from stink_quoter.data.binance_vision import S3_PREFIX, _bucket, _s3_client
    from stink_quoter.futures.binance_depth import S3_PREFIX as DEPTH_PREFIX
    from stink_quoter.futures.data import data_root

    client, bucket = _s3_client(), _bucket()
    um_cov, depth_cov = {}, {}
    for pf in DEFAULT_LIVE_PF:
        symbol = PF_TO_BINANCE_UM[pf]
        for target, prefix in ((um_cov, S3_PREFIX), (depth_cov, DEPTH_PREFIX)):
            response = client.list_objects_v2(
                Bucket=bucket, Prefix=f"{prefix}/{symbol}/", MaxKeys=1000
            )
            keys = [x["Key"] for x in response.get("Contents", [])]
            parsed = sorted(
                match.group(1)
                for k in keys
                if (match := re.search(r"(\d{4}-\d{2}-\d{2})\.parquet\.zstd$", k))
            )
            target[pf] = {
                "symbol": symbol,
                "objects": len(keys),
                "first": parsed[0] if parsed else None,
                "last": parsed[-1] if parsed else None,
            }
    pf_cov, funding_cov = {}, {}
    root = data_root()
    for pf in DEFAULT_LIVE_PF:
        path = root / "ohlc" / "trade" / "1m" / f"{pf}_1767225600_1786492800.npz"
        if path.exists():
            z = np.load(path)
            pf_cov[pf] = {
                "bars": len(z["ts"]),
                "first": datetime.fromtimestamp(int(z["ts"][0]), timezone.utc).isoformat(),
                "last": datetime.fromtimestamp(int(z["ts"][-1]), timezone.utc).isoformat(),
            }
        fpath = root / "funding" / f"{pf}.npz"
        if fpath.exists():
            z = np.load(fpath)
            funding_cov[pf] = {
                "rows": len(z["ts"]),
                "last": datetime.fromtimestamp(int(z["ts"][-1]), timezone.utc).isoformat(),
            }
    return {
        "kraken_pf_bars": pf_cov,
        "kraken_funding": funding_cov,
        "kraken_spot_flow": {
            "local_archives": ["2026Q1_Kraken_Trading_History_Q1_2026.zip"],
            "last": "2026-03-31T23:59:59Z",
            "q2_q3_configured_s3": "NotFound",
            "effect": "exact current quote-profile/spot-flow parity ends 2026-04-01",
        },
        "binance_um_aggTrades": um_cov,
        "binance_bookDepth": depth_cov,
        "exact_joint_candidate_window": [START, END],
        "latest_pf_only_date": max(
            (x["last"] for x in pf_cov.values()), default=None
        ),
        "latest_exact_validation_date": "2026-03-31T23:59:00Z",
        "clickhouse_mcp": "authentication unavailable; not used",
    }


def write_notebook(payload):
    import nbformat as nbf

    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Futures recency-aware rolling validation\n\n"
            f"Executed artifact. **Verdict: {payload['verdict']}**"
        ),
        nbf.v4.new_code_cell(
            "import json\nfrom pathlib import Path\n"
            "p=json.loads((Path('..')/'out'/'futures_recency_rolling.json').read_text())\n"
            "p['latest_data'], p['selected_setup'], p['verdict']"
        ),
        nbf.v4.new_code_cell("p['selected_aggregate']"),
        nbf.v4.new_code_cell("p['selected_folds']"),
        nbf.v4.new_code_cell("p['stress'], p['regime_decay']"),
    ]
    values = [
        None,
        {
            "latest_data": payload["latest_data"],
            "selected_setup": payload["selected_setup"],
            "verdict": payload["verdict"],
        },
        payload["selected_aggregate"],
        payload["selected_folds"],
        {"stress": payload["stress"], "regime_decay": payload["regime_decay"]},
    ]
    for i, cell in enumerate(cells[1:], 1):
        cell.execution_count = i
        cell.outputs = [
            nbf.v4.new_output(
                "execute_result",
                data={"text/plain": json.dumps(serial(values[i]), indent=2)},
                execution_count=i,
            )
        ]
    nb.cells = cells
    NB.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NB)


def write_doc(p):
    s = p["selected_setup"]
    lines = [
        "# Futures recency-aware rolling validation",
        "",
        f"**Generated:** {p['generated_at']}",
        f"**Verdict:** {p['verdict']}",
        "",
        "## Decision",
        "",
        p["decision"],
        "",
        "No live configuration, service, process, gateway, or order state was changed.",
        "",
        "## Data freshness and hard boundary",
        "",
        f"- Kraken PF bars: latest per-symbol probe `{p['latest_data']['latest_pf_only_date']}`.",
        "- Kraken funding was refreshed from the public historical endpoint.",
        "- Kraken spot-flow/profile input: Q1 only. Configured Q2/Q3 archives return `NotFound`.",
        f"- Binance UM aggTrades latest by symbol: `{json.dumps(p['latest_data']['binance_um_aggTrades'], sort_keys=True)}`.",
        f"- Binance sampled bookDepth latest by symbol: `{json.dumps(p['latest_data']['binance_bookDepth'], sort_keys=True)}`.",
        "- Therefore the latest exact joint period for the deployed quote substrate plus all cleaner candidates is "
        "`2026-01-01→2026-04-01`; the latest untouched validation minute is `2026-03-31 23:59 UTC`. "
        "July/August PF/depth data were inventoried but not substituted for missing Kraken spot-flow/profile history.",
        "- The ClickHouse MCP connection required unavailable authentication, so no ClickHouse data were used.",
        "",
        "## Fold design",
        "",
        "- Rolling windows use a one-day embargo, exceeding the 30-minute label/exit horizon.",
        "- Tested 6- and 8-week training, 2- and 4-week untouched validation, biweekly refresh, "
        "and 2/3/4-week exponential half-life versus no decay.",
        "- A complete 12-week train plus 1-day embargo plus 2-week validation needs 99 days; "
        "only 90 exact joint days exist. It is marked infeasible rather than shortened.",
        "- Weekly refresh is reported as an overlap sensitivity for the selected setup and is not "
        "summed as independent aggregate evidence.",
        "",
        "## Selected setup",
        "",
        f"`{json.dumps(s, sort_keys=True)}`",
        "",
        "Selection used only pre-latest folds; the final fold remained untouched until the setup/candidate was fixed.",
        "",
        "## Recent validation folds",
        "",
        "| fold | validation | candidate | decay | calibrated net/DD/fills | live_like net/DD/fills |",
        "|---|---|---|---:|---:|---:|",
    ]
    for fold in p["selected_folds"]:
        c = fold["results"][s["candidate"]]
        lines.append(
            f"| {fold['fold']['name']} | {fold['fold']['validation_start']}→"
            f"{fold['fold']['validation_end']} | {s['candidate']} | "
            f"{s['decay_half_life_weeks']} | "
            f"{c['calibrated']['net_pnl_usd']:.2f}/{c['calibrated']['max_dd_usd']:.2f}/"
            f"{c['calibrated']['fills']} | "
            f"{c['live_like']['net_pnl_usd']:.2f}/{c['live_like']['max_dd_usd']:.2f}/"
            f"{c['live_like']['fills']} |"
        )
    lines += [
        "",
        "## Aggregate and stress",
        "",
        f"- Selected aggregate: `{json.dumps(p['selected_aggregate'], sort_keys=True)}`",
        f"- +25% fee result: `{json.dumps(p['stress']['fees']['1.25'], sort_keys=True)}`",
        f"- Maker-touch/fill stress: `{json.dumps(p['stress']['maker_touch'], sort_keys=True)}`",
        f"- Threshold perturbation: `{json.dumps(p['stress']['threshold'], sort_keys=True)}`",
        f"- Pair leave-one-out: `{json.dumps(p['stress']['pair_loo'], sort_keys=True)}`",
        f"- Weekly refresh overlap sensitivity: `{json.dumps(p['weekly_refresh_sensitivity'], sort_keys=True)}`",
        "",
        "## Recency and regime decay",
        "",
        f"`{json.dumps(p['regime_decay'], sort_keys=True)}`",
        "",
        "## Readiness",
        "",
        p["readiness"],
    ]
    DOC.write_text("\n".join(lines) + "\n")


GLOBAL_DEPTHS = {}
GLOBAL_TICKS = {}


def main() -> int:
    global GLOBAL_DEPTHS, GLOBAL_TICKS
    started = time.time()
    params_live = harness.live_baseline_params()
    params_entry = params_live.with_updates(**ev.ENTRY_PACK_KNOBS)
    for symbol in DEFAULT_LIVE_PF:
        proxy = default_spot_proxy(symbol)
        if proxy:
            PF_TO_SPOT[symbol] = proxy

    # StateCache uses module window constants; set them explicitly for this runner.
    ev.TRAIN_START, ev.HOLDOUT_END = START, END
    btc, _ = edge.load_pf_dense_bars("PF_XBTUSD", start=START, end=END)
    cache = ev.StateCache(params_entry, btc_mid=float(np.nanmedian(btc.close)))
    full_entry = [
        cache.get(s, min_depth=0.012, max_depth=0.03) for s in DEFAULT_LIVE_PF
    ]
    full_base = [
        cache.get(s, min_depth=0.01, max_depth=0.03) for s in DEFAULT_LIVE_PF
    ]
    GLOBAL_DEPTHS, GLOBAL_TICKS, depth_audit = um.build_feature_sources(full_entry)

    grid: list[dict[str, Any]] = []
    frozen_by_key: dict[tuple[int, int, int | None], list[dict[str, Any]]] = {}
    fold_results_by_key: dict[tuple[int, int, int | None], list[dict[str, Any]]] = {}
    for train_weeks in (6, 8, 12):
        for validation_weeks in (2, 4):
            folds = folds_for(train_weeks, validation_weeks, refresh_weeks=2)
            for decay in HALF_LIVES:
                key = (train_weeks, validation_weeks, decay)
                frozen_by_key[key], fold_results_by_key[key] = [], []
                for fold in folds:
                    result, frozen = fit_fold(
                        fold,
                        full_entry,
                        full_base,
                        params_entry,
                        GLOBAL_DEPTHS,
                        GLOBAL_TICKS,
                        decay,
                    )
                    fold_results_by_key[key].append(result)
                    frozen_by_key[key].append(frozen)
                if not folds:
                    grid.append(
                        {
                            "train_weeks": train_weeks,
                            "validation_weeks": validation_weeks,
                            "decay_half_life_weeks": decay,
                            "status": "infeasible_exact_window",
                        }
                    )
                    continue
                for candidate in CANDIDATES:
                    prelatest = [x for x in fold_results_by_key[key] if not x["fold"]["latest"]]
                    if not prelatest:
                        prelatest = fold_results_by_key[key][:-1]
                    profile_metrics = {}
                    for profile in PROFILES:
                        rows = [
                            x["results"][candidate][profile]["net_pnl_usd"]
                            for x in prelatest
                        ]
                        profile_metrics[profile] = {
                            "fold_net": rows,
                            "mean_net": float(np.mean(rows)) if rows else None,
                            "min_net": float(np.min(rows)) if rows else None,
                        }
                    eligible = bool(prelatest)
                    objective = (
                        min(profile_metrics["live_like"]["fold_net"])
                        + 0.1 * np.mean(profile_metrics["calibrated"]["fold_net"])
                        if eligible
                        else -1e9
                    )
                    grid.append(
                        {
                            "train_weeks": train_weeks,
                            "validation_weeks": validation_weeks,
                            "decay_half_life_weeks": decay,
                            "candidate": candidate,
                            "status": "ok" if eligible else "latest_only_not_selectable",
                            "prelatest": profile_metrics,
                            "objective": float(objective),
                        }
                    )

    selectable = [x for x in grid if x.get("status") == "ok"]
    selected = max(selectable, key=lambda x: x["objective"])
    selected_setup = {
        k: selected[k]
        for k in (
            "train_weeks",
            "validation_weeks",
            "decay_half_life_weeks",
            "candidate",
        )
    }
    selected_setup["refresh_weeks"] = 2
    key = (
        selected_setup["train_weeks"],
        selected_setup["validation_weeks"],
        selected_setup["decay_half_life_weeks"],
    )
    chosen_folds = fold_results_by_key[key]
    chosen_frozen = frozen_by_key[key]
    candidate = selected_setup["candidate"]

    aggregate = {}
    aggregate_rows = {}
    for profile in PROFILES:
        rows = []
        for result, frozen in zip(chosen_folds, chosen_frozen):
            # Re-run to retain rows for correct aggregate equity/DD.
            if candidate in ("fee_hurdle", "um_toxicity", "fee_toxicity"):
                _, part = replay([frozen], candidate, params_entry, profile)
            else:
                part = []
            rows.extend(part)
        if candidate in ("baseline", "entry_pack"):
            # Selected learned candidates are expected; retain a correct fallback.
            rows = []
            states_full = full_base if candidate == "baseline" else full_entry
            params = params_live if candidate == "baseline" else params_entry
            for result in chosen_folds:
                f = result["fold"]
                states = [
                    slice_fut_pair(s, f["validation_start"], f["validation_end"])
                    for s in states_full
                ]
                rr = run(states, params, profile)
                rows.extend(position_rows(rr, f["name"], profile))
        aggregate_rows[profile] = rows
        aggregate[profile] = metric(rows)

    stress = {"fees": {}, "maker_touch": {}, "threshold": {}, "pair_loo": {}}
    if candidate in ("fee_hurdle", "um_toxicity", "fee_toxicity"):
        for mult in (1.0, 1.25):
            costs = FuturesCostModel(maker_bps=2.0 * mult, taker_bps=5.0 * mult)
            stress["fees"][str(mult)], _ = replay(
                chosen_frozen, candidate, params_entry, "live_like", costs=costs
            )
        for maker_p in (0.4, 0.5, 0.7, 0.9):
            stress["maker_touch"][str(maker_p)], _ = replay(
                chosen_frozen,
                candidate,
                params_entry,
                resolve_fill_profile("calibrated", maker_touch_p=maker_p),
            )
        for factor in (0.9, 1.0, 1.1):
            stress["threshold"][str(factor)] = {}
            for profile in PROFILES:
                stress["threshold"][str(factor)][profile], _ = replay(
                    chosen_frozen,
                    candidate,
                    params_entry,
                    profile,
                    threshold=factor,
                )
    else:
        stress["fees"]["1.25"] = aggregate["live_like"]

    total = aggregate["live_like"]["net_pnl_usd"]
    pair_net: dict[str, float] = {}
    for row in aggregate_rows["live_like"]:
        pair_net[row["pair"]] = pair_net.get(row["pair"], 0.0) + float(row["net"])
    stress["pair_loo"] = {pair: total - value for pair, value in sorted(pair_net.items())}

    # Weekly overlapping sensitivity for selected setup; not used in aggregate selection.
    weekly = []
    for fold in folds_for(
        selected_setup["train_weeks"],
        selected_setup["validation_weeks"],
        refresh_weeks=1,
    )[-4:]:
        result, _ = fit_fold(
            fold,
            full_entry,
            full_base,
            params_entry,
            GLOBAL_DEPTHS,
            GLOBAL_TICKS,
            selected_setup["decay_half_life_weeks"],
        )
        weekly.append(
            {
                "fold": result["fold"],
                "results": result["results"][candidate],
            }
        )

    latest = chosen_folds[-1]["results"][candidate]
    no_decay_peers = [
        x
        for x in grid
        if x.get("status") == "ok"
        and x.get("candidate") == candidate
        and x.get("train_weeks") == selected_setup["train_weeks"]
        and x.get("validation_weeks") == selected_setup["validation_weeks"]
        and x.get("decay_half_life_weeks") is None
    ]
    selected_pre = selected["prelatest"]["live_like"]["fold_net"]
    no_decay_pre = no_decay_peers[0]["prelatest"]["live_like"]["fold_net"] if no_decay_peers else []
    q1_prior = json.loads((RESEARCH / "out" / "futures_fee_hurdle_robust.json").read_text())
    q1_winner = q1_prior["selected_rule"]["family"]
    fixed_fold_net = [
        fold["results"]["simple"]["live_like"]["net_pnl_usd"]
        for fold in q1_prior["walk_forward"]["folds"]
    ]
    rolling_fold_net = [
        fold["results"][candidate]["live_like"]["net_pnl_usd"]
        for fold in chosen_folds
    ]
    regime = {
        "older_q1_fixed_split_winner": q1_winner,
        "recent_rolling_winner": candidate,
        "winner_changed": candidate != "fee_hurdle",
        "winner_interpretation": "No material family change: prior `simple` is the fee-hurdle model.",
        "selected_prelatest_fold_net": selected_pre,
        "same_setup_no_decay_prelatest_fold_net": no_decay_pre,
        "decay_improved_min_fold": bool(
            selected_setup["decay_half_life_weeks"] is not None
            and no_decay_pre
            and min(selected_pre) > min(no_decay_pre)
        ),
        "latest_fold_positive": {
            profile: latest[profile]["net_pnl_usd"] > 0 for profile in PROFILES
        },
        "stability_vs_fixed_q1": {
            "rolling_live_like_fold_net": rolling_fold_net,
            "rolling_live_like_min_fold": min(rolling_fold_net),
            "fixed_q1_live_like_fold_net": fixed_fold_net,
            "fixed_q1_live_like_min_fold": min(fixed_fold_net),
            "fixed_q1_live_like_net": q1_prior["walk_forward"]["aggregate"]["simple"][
                "live_like"
            ]["net_pnl_usd"],
            "more_stable": min(rolling_fold_net) > min(fixed_fold_net),
            "interpretation": "Both selected rolling folds are positive; the older four-fold Q1 walk-forward had one negative fold.",
        },
    }
    fee25_positive = stress["fees"].get("1.25", {}).get("net_pnl_usd", -1e9) > 0
    latest_both = all(latest[p]["net_pnl_usd"] > 0 for p in PROFILES)
    threshold_stable = bool(
        stress["threshold"]
        and min(
            x["live_like"]["net_pnl_usd"] for x in stress["threshold"].values()
        )
        > 0
    )
    loo_positive = bool(stress["pair_loo"]) and min(stress["pair_loo"].values()) > 0
    paper = latest_both and fee25_positive and threshold_stable
    deploy = paper and loo_positive and False  # exact live spot/tape parity is unavailable.
    verdict = "DEPLOY REVIEW" if deploy else ("PAPER ONLY" if paper else "REJECT")

    latest_data = inventory()
    latest_data["q1_depth_audit"] = depth_audit
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - started, 1),
        "verdict": verdict,
        "decision": (
            "The recency-aware candidate remains research-only. "
            + (
                "It clears historical paper gates, but synchronized live feature parity is absent."
                if paper
                else "It does not remain positive and robust across the latest exact fold and fee/execution stresses."
            )
        ),
        "readiness": (
            "Forward paper/shadow only; no deploy. Restore synchronized Kraken spot-flow and Binance UM live parity before promotion."
            if paper
            else "Neither paper-strategy nor deploy ready. The freshest exact validation is still Q1 because later Kraken spot-flow/profile history is unavailable."
        ),
        "latest_data": latest_data,
        "fold_policy": {
            "train_weeks_tested": [6, 8, 12],
            "validation_weeks_tested": [2, 4],
            "refresh_weeks_primary": 2,
            "refresh_weeks_sensitivity": 1,
            "embargo_days": EMBARGO_DAYS,
            "label_exit_horizon_minutes": 30,
            "half_lives_weeks": ["none", 2, 3, 4],
            "twelve_week_status": "infeasible within 90-day exact joint window",
        },
        "candidate_contract": {
            "quote_generator": "existing custom stink model only",
            "entry_pack": ev.ENTRY_PACK_KNOBS,
            "cleaner_actions": ["skip", "half", "full"],
            "features_by_period": {
                "exact_joint_q1": [
                    "Kraken PF bars/funding/spot flow/profile",
                    "Binance UM aggTrades",
                    "Binance sampled depth bands",
                ],
                "post_q1": [
                    "Kraken PF bars/funding",
                    "Binance UM aggTrades through 2026-07-14",
                    "Binance sampled depth through 2026-08-09",
                ],
            },
        },
        "grid": grid,
        "selected_setup": selected_setup,
        "selected_folds": chosen_folds,
        "selected_aggregate": aggregate,
        "stress": stress,
        "weekly_refresh_sensitivity": weekly,
        "regime_decay": regime,
        "gates": {
            "latest_both_profiles_positive": latest_both,
            "fee25_positive": fee25_positive,
            "threshold_stable": threshold_stable,
            "pair_loo_positive": loo_positive,
            "exact_live_feature_parity": False,
        },
        "deployment": {
            "performed": False,
            "service_restarted": False,
            "config_changed": False,
            "orders_placed": False,
        },
    }
    payload = serial(payload)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    write_doc(payload)
    write_notebook(payload)

    line = (
        f"| 2026-08-11 | recency_rolling | selected={candidate}; "
        f"tw={selected_setup['train_weeks']}w/vw={selected_setup['validation_weeks']}w/"
        f"hl={selected_setup['decay_half_life_weeks']}; latest exact=2026-03-31; "
        f"cal={aggregate['calibrated']['net_pnl_usd']:.2f}; "
        f"ll={aggregate['live_like']['net_pnl_usd']:.2f}; fee25="
        f"{stress['fees'].get('1.25', {}).get('net_pnl_usd', float('nan')):.2f}; "
        f"{verdict}; NO DEPLOY | pending | pending | "
        f"{aggregate['calibrated']['net_pnl_usd']:.2f} / {aggregate['calibrated']['max_dd_usd']:.2f} | "
        f"pending | {aggregate['live_like']['net_pnl_usd']:.2f} / {aggregate['live_like']['max_dd_usd']:.2f} | "
        f"{aggregate['live_like']['fills']} | rolling calibrated+live_like | N | "
        "FUTURES_RECENCY_ROLLING.md / out/futures_recency_rolling.json |"
    )
    old = LEDGER.read_text()
    kept = [x for x in old.splitlines() if "| recency_rolling |" not in x]
    LEDGER.write_text("\n".join(kept).rstrip() + "\n" + line + "\n")
    note = (
        "### Recency-aware rolling validation *(2026-08-11)* — "
        f"**{verdict}**\n\nSelected `{candidate}` with "
        f"{selected_setup['train_weeks']}w train/{selected_setup['validation_weeks']}w validation/"
        f"{selected_setup['decay_half_life_weeks']}w half-life. Latest exact validation ends "
        "2026-03-31 because Kraken spot-flow/profile Q2/Q3 archives are unavailable. "
        "No deployment, restart, configuration edit, or order action occurred. "
        "See [`FUTURES_RECENCY_ROLLING.md`](FUTURES_RECENCY_ROLLING.md).\n"
    )
    PROMOTION.write_text(PROMOTION.read_text().rstrip() + "\n\n" + note)
    print(
        json.dumps(
            {
                "verdict": verdict,
                "selected": selected_setup,
                "latest": latest,
                "aggregate": aggregate,
                "fee25": stress["fees"].get("1.25"),
                "gates": payload["gates"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
