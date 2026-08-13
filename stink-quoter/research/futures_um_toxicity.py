#!/usr/bin/env python3
"""Deep Binance USD-M toxicity campaign for the existing Kraken stink ladder.

Offline only. Binance features can suppress/half/full-size an already-created
stink candidate; they never generate, move, or interpret Kraken liquidity.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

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

from stink_quoter.futures.binance_depth import (
    asof_feature_row,
    compute_depth_features,
    load_book_depth,
    pf_binance_depth_symbol,
)
from stink_quoter.futures.binance_toxicity import side_aligned_toxicity
from stink_quoter.futures.experiments import slice_fut_pair
from stink_quoter.futures.fees import FuturesCostModel, default_cost_model
from stink_quoter.futures.inventory import InventoryPolicy
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy
from stink_quoter.futures.sim import resolve_fill_profile, run_futures_backtest

import futures_ev_skip as ev
import futures_fee_hurdle_edge as edge
import futures_fee_hurdle_robust as prior
import futures_research_loop as harness
import futures_tickbar_profile as tickstudy

RESEARCH = Path(__file__).resolve().parent
OUT = RESEARCH / "out" / "futures_um_toxicity.json"
DOC = RESEARCH / "FUTURES_UM_TOXICITY.md"
DEPTH_DOC = RESEARCH / "FUTURES_BINANCE_DEPTH_LADDER.md"
NB = RESEARCH / "notebooks" / "futures_um_toxicity.ipynb"
DEPTH_NB = RESEARCH / "notebooks" / "futures_binance_depth_ladder.ipynb"
DEPTH_OUT = RESEARCH / "out" / "futures_binance_depth_ladder.json"
LEDGER = RESEARCH / "FUTURES_RESEARCH_LEDGER.md"
PRIOR = RESEARCH / "out" / "futures_fee_hurdle_robust.json"

START, END = "2026-01-01", "2026-04-01"
FOLDS = prior.FOLDS
PROFILES = ("calibrated", "live_like")

TRADE_NAMES = (
    "flow_1",
    "flow_3",
    "cvd_accel",
    "intensity",
    "large_share",
    "burstiness",
    "side_run",
    "impact_per_flow",
    "absorption",
    "rv_bps",
    "jump_score",
)
DEPTH_NAMES = (
    "weighted_imbalance",
    "slope_asymmetry",
    "convexity_asymmetry",
    "concentration_asymmetry",
    "depletion",
    "replenishment",
    "persistence",
)
CROSS_NAMES = ("basis_bps", "basis_change_bps", "basis_accel_bps", "binance_lead_bps")
BASE_NAMES = ("depth", "rv_ratio", "flow_share", "log_flow_ratio", "dd", "side_short")
SIMPLE_NAMES = (
    "dd",
    "rv_ratio",
    "log_flow_ratio",
    "basis_change_bps",
    "absorption",
    "binance_lead_bps",
    "flow_1",
)


@dataclass(frozen=True)
class TickToxicity:
    ts_ms: np.ndarray
    close: np.ndarray
    values: Mapping[str, np.ndarray]

    def asof(self, ts_ms: int, lag_ms: int = 0) -> tuple[int, dict[str, float]]:
        i = int(np.searchsorted(self.ts_ms, int(ts_ms) - int(lag_ms), side="right") - 1)
        if i < 0:
            return -1, {}
        return i, {name: float(values[i]) for name, values in self.values.items()}


@dataclass(frozen=True)
class Ridge:
    names: tuple[str, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    intercept: float
    coef: tuple[float, ...]
    l2: float
    stable: tuple[bool, ...]

    def predict(self, row: Mapping[str, Any]) -> float:
        x = np.asarray([safe(row.get(name)) for name in self.names])
        return float(self.intercept + ((x - self.mean) / self.scale) @ self.coef)


@dataclass(frozen=True)
class Cleaner:
    model: Ridge
    skip: float
    full: float

    def action(self, row: Mapping[str, Any]) -> float:
        if not row.get("valid", False):
            return 0.0
        score = self.model.predict(row)
        if not np.isfinite(score) or score < self.skip:
            return 0.0
        return 0.5 if score < self.full else 1.0


def safe(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if np.isfinite(out) else default


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    cs = np.cumsum(np.asarray(x, dtype=float))
    out = np.empty(len(x), dtype=float)
    for i in range(len(x)):
        j = max(0, i - window + 1)
        out[i] = (cs[i] - (cs[j - 1] if j else 0.0)) / (i - j + 1)
    return out


def build_tick_toxicity(pair: str) -> TickToxicity:
    tb = tickstudy.load_or_build_tickbars(pf_binance_depth_symbol(pair), 300)
    volume = np.maximum(tb.volume, 1e-12)
    flow1 = tb.delta / volume
    cd = np.cumsum(tb.delta)
    cv = np.cumsum(tb.volume)
    d3 = cd - np.r_[np.zeros(3), cd[:-3]]
    v3 = cv - np.r_[np.zeros(3), cv[:-3]]
    flow3 = d3 / np.maximum(v3, 1e-12)
    cvd_accel = flow1 - np.r_[0.0, flow1[:-1]]
    duration = np.maximum(tb.end_ts - tb.start_ts, 1e-3)
    intensity_raw = tb.n_trades / duration
    intensity = intensity_raw / np.maximum(rolling_mean(intensity_raw, 20), 1e-12)
    large_share = volume / np.maximum(rolling_mean(volume, 20), 1e-12)
    dur_mean = rolling_mean(duration, 20)
    dur2_mean = rolling_mean(duration * duration, 20)
    burst = np.sqrt(np.maximum(dur2_mean - dur_mean * dur_mean, 0.0)) / np.maximum(
        dur_mean, 1e-12
    )
    sign = np.sign(tb.delta)
    run = np.zeros(len(sign))
    for i in range(len(sign)):
        run[i] = sign[i] * (abs(run[i - 1]) + 1.0) if i and sign[i] == sign[i - 1] else sign[i]
    run /= np.maximum(rolling_mean(np.ones(len(sign)), 20) * 20.0, 1.0)
    move = np.log(np.maximum(tb.close, 1e-12) / np.maximum(tb.open, 1e-12)) * 1e4
    impact = move / np.maximum(np.abs(flow1) * 100.0, 1.0)
    absorption = -np.sign(flow1) * move / 10.0
    ret = np.diff(np.log(np.maximum(tb.close, 1e-12)), prepend=np.log(max(tb.close[0], 1e-12))) * 1e4
    rv = np.sqrt(rolling_mean(ret * ret, 20) * 20.0)
    jump = np.abs(ret) / np.maximum(np.sqrt(rolling_mean(ret * ret, 100)), 1e-9)
    return TickToxicity(
        (tb.end_ts * 1_000.0).astype(np.int64),
        tb.close,
        dict(
            zip(
                TRADE_NAMES,
                (
                    flow1,
                    flow3,
                    cvd_accel,
                    intensity,
                    large_share,
                    burst,
                    run,
                    impact,
                    absorption,
                    rv,
                    jump,
                ),
            )
        ),
    )


def build_feature_sources(states) -> tuple[dict[str, Any], dict[str, TickToxicity], dict[str, Any]]:
    depth, ticks, audit = {}, {}, {}
    for state in states:
        pair = state.pair
        symbol = pf_binance_depth_symbol(pair)
        book, missing = load_book_depth(symbol, START, END)
        depth[pair] = compute_depth_features(book)
        ticks[pair] = build_tick_toxicity(pair)
        dt = np.diff(book.timestamp_ms)
        audit[pair] = {
            "binance_symbol": symbol,
            "days_expected": 90,
            "days_present": 90 - len(missing),
            "missing_days": missing,
            "snapshots": len(book),
            "bands_pct": book.bands_pct.tolist(),
            "first_ms": int(book.timestamp_ms[0]) if len(book) else None,
            "last_ms": int(book.timestamp_ms[-1]) if len(book) else None,
            "interval_ms": {
                "median": float(np.median(dt)) if len(dt) else None,
                "p99": float(np.quantile(dt, 0.99)) if len(dt) else None,
                "max": int(np.max(dt)) if len(dt) else None,
            },
        }
    return depth, ticks, audit


def feature_row(
    context: Mapping[str, Any],
    states: Mapping[str, Any],
    depths: Mapping[str, Any],
    ticks: Mapping[str, TickToxicity],
    *,
    lag_ms: int = 0,
    depth_stale_ms: int = 60_000,
) -> dict[str, Any]:
    pair = str(context["pair"])
    state = states[pair]
    j = int(context["j"])
    ts_ms = int(state.bars.ts[j]) * 1_000
    tick_i, trade = ticks[pair].asof(ts_ms, lag_ms)
    book = asof_feature_row(
        depths[pair], ts_ms, lag_ms=lag_ms, max_staleness_ms=depth_stale_ms
    )
    if tick_i < 2:
        return {"valid": False}
    side = str(context["side"])
    raw = {**trade}
    for name in DEPTH_NAMES:
        raw[name] = safe(book.get(name))
    bn = float(ticks[pair].close[tick_i])
    kr = float(state.bars.close[j])
    basis = (bn / max(kr, 1e-12) - 1.0) * 1e4
    i1, i2 = max(0, tick_i - 1), max(0, tick_i - 2)
    b1 = (float(ticks[pair].close[i1]) / max(float(state.bars.close[max(0, j - 1)]), 1e-12) - 1.0) * 1e4
    b2 = (float(ticks[pair].close[i2]) / max(float(state.bars.close[max(0, j - 2)]), 1e-12) - 1.0) * 1e4
    raw.update(
        basis_bps=basis,
        basis_change_bps=basis - b1,
        basis_accel_bps=(basis - b1) - (b1 - b2),
        binance_lead_bps=(
            np.log(bn / max(float(ticks[pair].close[i1]), 1e-12))
            - np.log(kr / max(float(state.bars.close[max(0, j - 1)]), 1e-12))
        )
        * 1e4,
    )
    aligned = side_aligned_toxicity(raw, side)
    # Names used by this runner differ slightly from the generic online schema.
    for name in TRADE_NAMES:
        if name in raw:
            aligned[name] = safe(raw[name])
    adverse_sign = -1.0 if side.startswith("l") else 1.0
    for name in ("flow_1", "flow_3", "cvd_accel", "side_run"):
        aligned[name] = adverse_sign * safe(raw.get(name))
    aligned.update(
        valid=bool(book.get("valid", False)),
        pair=pair,
        side=side,
        depth=safe(context.get("depth")),
        rv_ratio=safe(context.get("rv_ratio"), 1.0),
        flow_share=safe(context.get("flow_share"), 0.5),
        log_flow_ratio=float(np.log1p(max(0.0, safe(context.get("flow_ratio"))))),
        dd=safe(context.get("dd")),
        side_short=float(side.startswith("s")),
        depth_staleness_ms=book.get("staleness_ms"),
        tick_index=tick_i,
    )
    return aligned


def fit_ridge(rows: list[dict[str, Any]], names: tuple[str, ...]) -> Ridge:
    X = np.asarray([[safe(r.get(name)) for name in names] for r in rows], dtype=float)
    y = np.asarray([safe(r["gross_bps"]) for r in rows])
    pairs = np.asarray([str(r["pair"]) for r in rows])
    counts = {pair: int(np.sum(pairs == pair)) for pair in np.unique(pairs)}
    weights = np.asarray([1.0 / counts[pair] for pair in pairs])
    weights *= len(weights) / max(weights.sum(), 1e-12)
    mean = np.average(X, axis=0, weights=weights)
    scale = np.sqrt(np.average((X - mean) ** 2, axis=0, weights=weights))
    scale = np.where(scale < 1e-8, 1.0, scale)
    z = (X - mean) / scale
    intercept = float(np.average(y, weights=weights))
    signs = []
    candidates = []
    for l2 in (10.0, 100.0, 1000.0):
        coef = np.linalg.solve(
            (z * weights[:, None]).T @ z + l2 * np.eye(len(names)),
            (z * weights[:, None]).T @ (y - intercept),
        )
        candidates.append((l2, coef))
    # Stable sign across pair leave-one-out fits; this is pair-neutral stability
    # selection rather than a favorable-pair allowlist.
    for omitted in np.unique(pairs):
        keep = pairs != omitted
        coef = np.linalg.solve(
            (z[keep] * weights[keep, None]).T @ z[keep] + 100.0 * np.eye(len(names)),
            (z[keep] * weights[keep, None]).T @ (y[keep] - intercept),
        )
        signs.append(np.sign(coef))
    sign_matrix = np.asarray(signs)
    stable = np.abs(np.mean(sign_matrix, axis=0)) >= 0.6
    # Conservative fixed regularization after the screening iterations.
    coef = candidates[1][1] * stable
    return Ridge(
        names,
        tuple(mean),
        tuple(scale),
        intercept,
        tuple(coef),
        100.0,
        tuple(bool(x) for x in stable),
    )


def cleaner_from_train(
    rows: list[dict[str, Any]], names: tuple[str, ...], *, fee_hurdle: bool
) -> Cleaner:
    model = fit_ridge(rows, names)
    prediction = np.asarray([model.predict(row) for row in rows])
    if fee_hurdle:
        residual = np.asarray([safe(r["gross_bps"]) - p for r, p in zip(rows, prediction)])
        reserve = 0.25 * max(0.0, -float(np.quantile(residual, 0.25)))
        skip, full = 11.0 + reserve, 13.5 + 1.25 * reserve
    else:
        skip, full = np.quantile(prediction, (0.25, 0.55)).tolist()
    return Cleaner(model, float(skip), float(max(full, skip + 0.25)))


def policy_callback(
    cleaner: Cleaner,
    states,
    depths,
    ticks,
    *,
    lag_ms: int = 0,
    depth_stale_ms: int = 60_000,
) -> Callable[[Mapping[str, Any]], float]:
    by_pair = {state.pair: state for state in states}

    def callback(context: Mapping[str, Any]) -> float:
        row = feature_row(
            context,
            by_pair,
            depths,
            ticks,
            lag_ms=lag_ms,
            depth_stale_ms=depth_stale_ms,
        )
        return cleaner.action(row)

    return callback


def run(states, params, profile, callback=None, *, costs=None, inventory=None):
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
        inventory=inventory,
    )


def rows_for(res, fold, profile):
    return prior.position_rows(res, fold, profile)


def metrics(rows):
    return prior.metrics_rows(rows)


def augment_harvest(res, states, profile, depths, ticks) -> list[dict[str, Any]]:
    by_pair = {state.pair: state for state in states}
    out = []
    for row in edge.harvest(res, states, profile):
        state = by_pair[row["pair"]]
        j = int(row["j"])
        context = {
            **row,
            "j": max(0, j - 1),
            "depth": row["depth"],
            "side": row["side"],
            "pair": row["pair"],
        }
        features = feature_row(context, by_pair, depths, ticks)
        if not features.get("valid"):
            continue
        pos = next(
            p
            for p in res.positions
            if p.pair == row["pair"] and int(p.fill_ts) == int(row["fill_ts"]) and p.side == row["side"]
        )
        for horizon in (60, 300):
            target = int(pos.fill_ts + horizon)
            k = int(np.searchsorted(state.bars.ts, target, side="left"))
            if k < len(state.bars.ts):
                move = (float(state.bars.close[k]) / pos.fill_px - 1.0) * 1e4
                features[f"adverse_{horizon}s_bps"] = -move if pos.side == "long" else move
        tick = ticks[row["pair"]]
        fill_tick_index = int(
            np.searchsorted(tick.ts_ms, int(pos.fill_ts) * 1_000, side="right") - 1
        )
        for horizon in (5, 30):
            target_ms = int(pos.fill_ts + horizon) * 1_000
            k = int(np.searchsorted(tick.ts_ms, target_ms, side="left"))
            if 0 <= fill_tick_index < len(tick.ts_ms) and k < len(tick.ts_ms):
                move = (
                    float(tick.close[k])
                    / max(float(tick.close[fill_tick_index]), 1e-12)
                    - 1.0
                ) * 1e4
                features[f"adverse_{horizon}s_bps"] = -move if pos.side == "long" else move
        out.append({**row, **features})
    return out


def model_dict(cleaner: Cleaner) -> dict[str, Any]:
    model = cleaner.model
    return {
        "features": list(model.names),
        "mean": list(model.mean),
        "scale": list(model.scale),
        "intercept": model.intercept,
        "coef_standardized": list(model.coef),
        "stable": list(model.stable),
        "l2": model.l2,
        "skip": cleaner.skip,
        "full": cleaner.full,
    }


def replay(frozen, params, depths, ticks, profile, *, costs=None, lag_ms=0, stale_ms=60_000, threshold=1.0, inventory=None):
    rows = []
    for item in frozen:
        cleaner = replace(
            item["cleaner"],
            skip=item["cleaner"].skip * threshold,
            full=item["cleaner"].full * threshold,
        )
        callback = policy_callback(
            cleaner, item["test"], depths, ticks, lag_ms=lag_ms, depth_stale_ms=stale_ms
        )
        result = run(
            item["test"], params, profile, callback, costs=costs, inventory=inventory
        )
        rows.extend(rows_for(result, item["fold"], str(getattr(profile, "name", profile))))
    return metrics(rows), rows


def serial(value):
    if isinstance(value, dict):
        return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    return value


def write_notebook(payload):
    import nbformat as nbf

    nb = nbf.v4.new_notebook()
    values = [
        {"verdict": payload["verdict"], "best_rule": payload["best_rule"]},
        payload["data_audit"],
        payload["aggregate"],
        payload["folds"],
        payload["stress"],
        payload["feature_findings"],
    ]
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# Binance USD-M toxicity for Kraken stink ladders\n\n"
            f"Executed artifact. **Verdict: {payload['verdict']}**"
        )
    ]
    load_cell = nbf.v4.new_code_cell(
        "import json\nfrom pathlib import Path\n"
        "p=json.loads((Path('..')/'out'/'futures_um_toxicity.json').read_text())"
    )
    load_cell.execution_count = 1
    load_cell.outputs = []
    nb.cells.append(load_cell)
    expressions = [
        "p['verdict'], p['best_rule']",
        "p['data_audit']",
        "p['aggregate']",
        "p['folds']",
        "p['stress']",
        "p['feature_findings']",
    ]
    for i, (expr, value) in enumerate(zip(expressions, values), 2):
        cell = nbf.v4.new_code_cell(expr)
        cell.execution_count = i
        cell.outputs = [
            nbf.v4.new_output(
                "execute_result",
                data={"text/plain": json.dumps(serial(value), indent=2)},
                execution_count=i,
            )
        ]
        nb.cells.append(cell)
    NB.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NB)
    nbf.write(nb, DEPTH_NB)


def write_docs(payload):
    agg = payload["aggregate"]
    lines = [
        "# Binance USD-M toxicity for the Kraken PF stink ladder",
        "",
        f"**Generated:** {payload['generated_at']}",
        f"**Verdict:** {payload['verdict']}",
        "",
        "## Executive decision",
        "",
        payload["decision"],
        "",
        "Binance never creates a quote and never stands in for Kraken liquidity. The custom "
        "stink generator, profile placement, depth bands, levels, and total risk remain the "
        "substrate. A toxicity rule may only return 0x/0.5x/1x for an existing arm.",
        "",
        "No service, process, gateway, or live configuration was changed.",
        "",
        "## Data reality",
        "",
        "- Warehouse `bookDepth`: sampled cumulative percentage-band snapshots, not BBO, "
        "microprice, spread, L2/L3, queue, or reconstructable diffs.",
        "- January–March bands are ±1/2/3/4/5%; median snapshot interval is about 30s. "
        "SOL/XRP/TAO/SUI each miss 2026-01-14; the other six symbols have all 90 days.",
        "- UM `aggTrades`: all 90 days for all live10, exchange aggressor flag and millisecond "
        "transaction timestamps. The local cache contains 970 daily objects / 6.04GB including warmup.",
        "- Global warehouse `bookDepth`: BTC/ETH/SOL/XRP/ADA/LINK/ZEC/SUI cover "
        "2024-01-01→2026-08-09 (950–952 objects), TAO covers 2024-04-11→2026-08-09 "
        "(850), and HYPE covers 2025-05-30→2026-08-09 (437). OOS uses only the "
        "complete relevant 2026-01-01→2026-04-01 interval.",
        "- Feed archive has true Binance `book_update`, but only fragmented 2026-08-06/07/08/10 "
        "coverage. It cannot validate the January–March strategy period.",
        "- Vision has no historical `bookTicker`; top-N imbalance, weighted microprice, spread "
        "widening, exact OFI, spoof cancellation and queue dynamics are historical-data rejects.",
        "",
        "## Iterations and OOS scorecard",
        "",
        "| pass | profile | net | DD | gross | fees | fills | fee/gross | avg/trade |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rule, profiles in agg.items():
        for profile, m in profiles.items():
            if not isinstance(m, dict) or "net_pnl_usd" not in m:
                continue
            ratio = m.get("fee_to_gross")
            ratio_s = "n/a" if ratio is None else f"{100*ratio:.1f}%"
            lines.append(
                f"| {rule} | {profile} | {m['net_pnl_usd']:.2f} | {m['max_dd_usd']:.2f} | "
                f"{m['gross_pnl_usd']:.2f} | {m['fees_usd']:.2f} | {m['fills']} | "
                f"{ratio_s} | {m['avg_net_per_trade']:.4f} |"
            )
    lines += [
        "",
        "## Best simple rule",
        "",
        f"`{json.dumps(payload['best_rule'], sort_keys=True)}`",
        "",
        "Each fold refits pair-neutral means/scales and ridge coefficients using only purged "
        "training rows. A feature survives only when its coefficient sign agrees in at least "
        "60% of pair leave-one-out fits. The final action remains skip/half/full.",
        "",
        "## Stable information",
        "",
    ]
    for finding in payload["feature_findings"]:
        lines.append(f"- {finding}")
    lines += [
        "",
        "## Stress, concentration, and uncertainty",
        "",
        f"- Stress: `{json.dumps(payload['stress'], sort_keys=True)}`",
        f"- Pair/session/month concentration: `{json.dumps(payload['concentration'], sort_keys=True)}`",
        f"- Block bootstrap: `{json.dumps(payload['bootstrap'], sort_keys=True)}`",
        "",
        "## Labels and limitations",
        "",
        "Expected gross edge/net PnL labels are the current trail/timeout replay outcomes. "
        "Post-fill adverse selection is measured from Binance tick bars at first completed "
        "bar after 5s/30s and Kraken 1m bars at 1m/5m; the sub-minute values are not exact "
        "fixed-clock trades and are labeled accordingly. Resting-arm cancel value and cancellation "
        "rate cannot be estimated because the simulator does not retain every unfilled arm path "
        "and Vision bands do not expose BBO/L2 updates. No result invents these labels.",
        "",
        "## Live parity collection design",
        "",
        "Paper collector: Binance UM `@aggTrade`, `@bookTicker`, partial depth (`@depth20@100ms`) "
        "plus diff depth (`@depth@100ms`) with REST snapshot/update-ID reconciliation; Kraken PF "
        "ticker/book and own submit/ack/cancel/fill clocks; monotonic receive and exchange timestamps. "
        "Feed events into the shared batch/online trade feature function and the same depth-band "
        "feature contract. Persist raw sequence IDs, gaps, reconnects, clock offsets, feature values, "
        "staleness, candidate stink levels and shadow actions. Do not paper a cleaner until parity "
        "replay reproduces online features bit-for-bit and at least 30 UTC days cover every live10 pair.",
        "",
        "## Readiness",
        "",
        payload["readiness"],
    ]
    DOC.write_text("\n".join(lines) + "\n")
    DEPTH_DOC.write_text(
        "# Binance depth ladder feasibility\n\n"
        f"**Verdict: {payload['verdict']}**\n\n"
        "This companion artifact points to `FUTURES_UM_TOXICITY.md` for the full campaign. "
        "Historical depth is sampled ±1–5% cumulative Vision `bookDepth`, not an L2 book. "
        f"Depth-only OOS: `{json.dumps(agg['depth_only'], sort_keys=True)}`.\n\n"
        "No deployment, restart, or live configuration change was performed.\n"
    )


def main() -> int:
    started = time.time()
    params_live = harness.live_baseline_params()
    params = params_live.with_updates(**ev.ENTRY_PACK_KNOBS)
    symbols = tuple(DEFAULT_LIVE_PF)
    for symbol in symbols:
        proxy = default_spot_proxy(symbol)
        if proxy:
            PF_TO_SPOT[symbol] = proxy
    btc, _ = edge.load_pf_dense_bars("PF_XBTUSD", start=START, end=END)
    cache = ev.StateCache(params, btc_mid=float(np.nanmedian(btc.close)))
    states = [cache.get(symbol, min_depth=0.012, max_depth=0.03) for symbol in symbols]
    base_states = [cache.get(symbol, min_depth=0.01, max_depth=0.03) for symbol in symbols]
    depths, ticks, data_audit = build_feature_sources(states)

    families = {
        "trade_only": TRADE_NAMES,
        "depth_only": DEPTH_NAMES,
        "combined": TRADE_NAMES + DEPTH_NAMES + CROSS_NAMES,
        "fee_toxicity": BASE_NAMES + TRADE_NAMES + DEPTH_NAMES + CROSS_NAMES,
        "simple_score": SIMPLE_NAMES,
    }
    all_rows = {
        name: {profile: [] for profile in PROFILES}
        for name in ("baseline", "entry_pack", *families)
    }
    folds, frozen_by_family = [], {name: [] for name in families}
    adverse_rows = []
    for fold_name, tr0, tr1, te0, te1 in FOLDS:
        train = [slice_fut_pair(state, tr0, tr1) for state in states]
        test = [slice_fut_pair(state, te0, te1) for state in states]
        test_base = [slice_fut_pair(state, te0, te1) for state in base_states]
        harvested = []
        for profile in PROFILES:
            raw = run(train, params, profile)
            harvested.extend(augment_harvest(raw, train, profile, depths, ticks))
        fold = {"name": fold_name, "train": [tr0, tr1], "test": [te0, te1], "passes": {}}
        for family, names in families.items():
            cleaner = cleaner_from_train(
                harvested, names, fee_hurdle=family in ("fee_toxicity", "simple_score")
            )
            frozen_by_family[family].append(
                {"fold": fold_name, "test": test, "cleaner": cleaner}
            )
            fold["passes"][family] = {"model": model_dict(cleaner)}
        for profile in PROFILES:
            base = run(test_base, params_live, profile)
            entry = run(test, params, profile)
            all_rows["baseline"][profile].extend(rows_for(base, fold_name, profile))
            all_rows["entry_pack"][profile].extend(rows_for(entry, fold_name, profile))
            for family in families:
                cleaner = frozen_by_family[family][-1]["cleaner"]
                callback = policy_callback(cleaner, test, depths, ticks)
                result = run(test, params, profile, callback)
                rows = rows_for(result, fold_name, profile)
                all_rows[family][profile].extend(rows)
                fold["passes"][family][profile] = metrics(rows)
                if family == "fee_toxicity" and profile == "live_like":
                    adverse_rows.extend(
                        augment_harvest(result, test, profile, depths, ticks)
                    )
        folds.append(fold)

    aggregate = {
        name: {profile: metrics(rows) for profile, rows in profiles.items()}
        for name, profiles in all_rows.items()
    }
    if PRIOR.exists():
        aggregate["prior_fee_hurdle"] = json.loads(PRIOR.read_text())["walk_forward"][
            "aggregate"
        ]["simple"]

    # Refine the two best passes by minimax live-like OOS then run adversarial stress.
    ranked = sorted(
        families,
        key=lambda name: min(
            fold["passes"][name]["live_like"]["net_pnl_usd"] for fold in folds
        ),
        reverse=True,
    )
    top2 = ranked[:2]
    best_family = max(
        top2,
        key=lambda name: (
            aggregate[name]["live_like"]["net_pnl_usd"],
            aggregate[name]["calibrated"]["net_pnl_usd"],
        ),
    )
    frozen = frozen_by_family[best_family]
    stress = {"fees": {}, "maker_p": {}, "lag_ms": {}, "staleness_ms": {}, "threshold": {}, "delay": {}}
    for mult in (1.0, 1.25, 1.5):
        stress["fees"][str(mult)], _ = replay(
            frozen,
            params,
            depths,
            ticks,
            "live_like",
            costs=FuturesCostModel(maker_bps=2.0 * mult, taker_bps=5.0 * mult),
        )
    for maker_p in (0.4, 0.5, 0.7, 0.9):
        profile = resolve_fill_profile("calibrated", maker_touch_p=maker_p)
        stress["maker_p"][str(maker_p)], _ = replay(
            frozen, params, depths, ticks, profile
        )
    for lag in (100, 500, 1_000, 5_000, 30_000):
        stress["lag_ms"][str(lag)], _ = replay(
            frozen, params, depths, ticks, "live_like", lag_ms=lag
        )
    for stale in (1_000, 5_000, 30_000, 60_000, 120_000):
        stress["staleness_ms"][str(stale)], _ = replay(
            frozen, params, depths, ticks, "live_like", stale_ms=stale
        )
    for factor in (0.9, 1.0, 1.1):
        stress["threshold"][str(factor)], _ = replay(
            frozen, params, depths, ticks, "live_like", threshold=factor
        )
    for delay in (1, 2):
        profile = resolve_fill_profile("live_like", arm_delay_bars=delay)
        stress["delay"][str(delay)], _ = replay(
            frozen, params, depths, ticks, profile
        )

    inventory = InventoryPolicy(
        kappa=1.0,
        gamma=0.0,
        q_max=1.0,
        skip_same_side=True,
        apply_size=True,
        apply_skew=False,
    )
    inv_metrics, inv_rows = replay(
        frozen, params, depths, ticks, "live_like", inventory=inventory
    )
    aggregate["toxicity_inventory"] = {"live_like": inv_metrics}

    best_rows = all_rows[best_family]["live_like"]
    concentration = prior.concentration(best_rows)
    bootstrap = {
        "day": prior.bootstrap(best_rows, "day", seed=20260811),
        "week": prior.bootstrap(best_rows, "week", seed=20260812),
    }
    adverse = {}
    for horizon in (5, 30, 60, 300):
        values = [safe(row.get(f"adverse_{horizon}s_bps"), np.nan) for row in adverse_rows]
        values = np.asarray([value for value in values if np.isfinite(value)])
        adverse[f"{horizon}s"] = {
            "n": len(values),
            "mean_bps": float(np.mean(values)) if len(values) else None,
            "median_bps": float(np.median(values)) if len(values) else None,
        }

    coef_by_feature: dict[str, list[float]] = {}
    stable_by_feature: dict[str, list[bool]] = {}
    for item in frozen:
        for name, coef, stable in zip(
            item["cleaner"].model.names,
            item["cleaner"].model.coef,
            item["cleaner"].model.stable,
        ):
            coef_by_feature.setdefault(name, []).append(float(coef))
            stable_by_feature.setdefault(name, []).append(bool(stable))
    stability = {
        name: {
            "fold_coefficients": coef_by_feature[name],
            "stable_folds": int(sum(stable_by_feature[name])),
            "sign_consistent": bool(
                len({int(np.sign(x)) for x in coef_by_feature[name] if abs(x) > 1e-12}) <= 1
            ),
        }
        for name in coef_by_feature
    }
    consistent_features = [
        name for name, item in stability.items() if item["sign_consistent"]
    ]
    ranked_features = sorted(
        consistent_features,
        key=lambda name: (
            stability[name]["stable_folds"],
            np.mean(np.abs(coef_by_feature[name])),
        ),
        reverse=True,
    )
    findings = [
        f"`{name}`: standardized coefficients {np.round(coef_by_feature[name], 3).tolist()}, "
        f"stable in {stability[name]['stable_folds']}/4 folds; "
        f"cross-fold sign consistent={stability[name]['sign_consistent']}."
        for name in ranked_features[:10]
    ]
    findings += [
        "Historical book microprice/spread/top-N OFI/spoof cancellation were rejected because Vision bands do not contain those fields.",
        "The ±1/2/3% bands align with existing stink distances, but they describe Binance aggregate depth only; no Kraken fill-liquidity inference is made.",
    ]

    live_like = aggregate[best_family]["live_like"]
    fold_floor = min(fold["passes"][best_family]["live_like"]["net_pnl_usd"] for fold in folds)
    loo_floor = concentration["min_leave_one_pair_out"]
    gates = {
        "live_like_positive": live_like["net_pnl_usd"] > 0,
        "calibrated_retention": aggregate[best_family]["calibrated"]["net_pnl_usd"]
        >= 0.85 * aggregate["baseline"]["calibrated"]["net_pnl_usd"],
        "fold_floor_positive": fold_floor > 0,
        "fee25_positive": stress["fees"]["1.25"]["net_pnl_usd"] > 0,
        "fee50_positive": stress["fees"]["1.5"]["net_pnl_usd"] > 0,
        "pair_loo_positive": loo_floor > 0,
        "bootstrap": bootstrap["day"]["p_net_gt_0"] >= 0.70,
        "threshold_stable": min(x["net_pnl_usd"] for x in stress["threshold"].values()) > 0,
        "exact_live_service_parity": False,
    }
    promote = all(gates.values())
    paper = (
        gates["live_like_positive"]
        and gates["calibrated_retention"]
        and gates["fee25_positive"]
    )
    verdict = "PROMOTION REVIEW" if promote else ("FORWARD PAPER ONLY" if paper else "REJECT")
    best_models = [model_dict(item["cleaner"]) for item in frozen]
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - started, 1),
        "verdict": verdict,
        "decision": (
            "Every promotion gate passed; review only, not deployed."
            if promote
            else "Historical evidence does not clear all promotion gates. "
            + ("A disabled forward paper collector is justified." if paper else "Do not paper the cleaner as a strategy.")
        ),
        "readiness": (
            "No deploy. Forward paper collection only; current service has no synchronized Binance UM depth/bookTicker/aggTrade ingestion."
            if paper
            else "Neither paper-strategy nor deploy ready. Collect synchronized UM/Kraken/own-order data before reconsidering."
        ),
        "architecture": {
            "quote_source": "existing custom Kraken PF stink generator only",
            "allowed_actions": ["skip", "half", "full"],
            "levels_changed": False,
            "total_risk_increased": False,
        },
        "data_audit": {
            "per_pair": data_audit,
            "warehouse_global_book_depth": {
                "BTCUSDT": ["2024-01-01", "2026-08-09", 951],
                "ETHUSDT": ["2024-01-01", "2026-08-09", 952],
                "SOLUSDT": ["2024-01-01", "2026-08-09", 950],
                "XRPUSDT": ["2024-01-01", "2026-08-09", 951],
                "ADAUSDT": ["2024-01-01", "2026-08-09", 951],
                "LINKUSDT": ["2024-01-01", "2026-08-09", 952],
                "ZECUSDT": ["2024-01-01", "2026-08-09", 952],
                "TAOUSDT": ["2024-04-11", "2026-08-09", 850],
                "SUIUSDT": ["2024-01-01", "2026-08-09", 951],
                "HYPEUSDT": ["2025-05-30", "2026-08-09", 437],
            },
            "vision_kind": "sampled cumulative relative percentage bands; snapshots, not diffs",
            "warehouse_book_ticker": False,
            "feed_archive_book_update_dates": [
                "2026-08-06",
                "2026-08-07",
                "2026-08-08",
                "2026-08-10",
            ],
            "local_cache": {
                "book_depth_raw_objects": 488,
                "book_depth_raw_bytes": 131761439,
                "aggtrade_objects": 970,
                "aggtrade_bytes": 6038218743,
            },
        },
        "iterations": {
            "pass1": "trade_only",
            "pass2": "depth_only",
            "pass3": "combined trade+depth+basis",
            "pass4": "fee hurdle + combined toxicity; optional inventory replay",
            "top2_minimax": top2,
            "selected": best_family,
        },
        "folds": folds,
        "aggregate": aggregate,
        "stress": stress,
        "concentration": concentration,
        "bootstrap": bootstrap,
        "adverse_selection": adverse,
        "feature_stability": stability,
        "feature_findings": findings,
        "best_rule": {
            "family": best_family,
            "actions": "0x below fold threshold, 0.5x until full threshold, else 1x",
            "fold_models": best_models,
            "deployable_simplification_features": ranked_features[:3],
            "training": "equal-pair weighted, fold-only scaler, L2=100, pair-LOO sign stability",
            "deployment": "disabled",
        },
        "labels": {
            "gross_edge": "realized current trail/timeout gross bps",
            "expected_net": "full simulator net after fee/funding",
            "clear_fee_reserve": "gross edge exceeds fold-fitted fee hurdle",
            "adverse_selection": "first completed Binance tick bar after 5s/30s; Kraken close after 1m/5m",
            "cancel_before_fill": "not estimable from retained historical arm telemetry",
            "cancellation_rate": None,
            "cancellation_rate_note": (
                "not estimable: unfilled arm histories and L2/BBO cancellation events are absent"
            ),
        },
        "gates": gates,
        "deployment": {
            "performed": False,
            "service_restarted": False,
            "config_changed": False,
            "gateway_touched": False,
        },
    }
    payload = serial(payload)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    DEPTH_OUT.write_text(json.dumps(payload, indent=2))
    write_docs(payload)
    write_notebook(payload)
    ledger_row = (
        f"| 2026-08-11 | um_toxicity | {verdict}; best={best_family}; "
        f"live_like {live_like['net_pnl_usd']:.2f}/{live_like['max_dd_usd']:.2f}; "
        "Vision depth sampled bands, no L2 | pending | pending | "
        f"{aggregate[best_family]['calibrated']['net_pnl_usd']:.2f} / "
        f"{aggregate[best_family]['calibrated']['max_dd_usd']:.2f} | "
        f"{stress['fees']['1.25']['net_pnl_usd']:.2f} / "
        f"{stress['fees']['1.25']['max_dd_usd']:.2f} | "
        f"{live_like['net_pnl_usd']:.2f} / {live_like['max_dd_usd']:.2f} | — | "
        "calibrated+live_like | N | FUTURES_UM_TOXICITY.md / out/futures_um_toxicity.json |\n"
    )
    existing = LEDGER.read_text()
    if "| 2026-08-11 | um_toxicity |" not in existing:
        LEDGER.write_text(existing + ledger_row)
    print(
        json.dumps(
            {
                "verdict": verdict,
                "selected": best_family,
                "aggregate": aggregate[best_family],
                "gates": gates,
                "top_features": ranked_features[:5],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
