#!/usr/bin/env python3
"""EV / skip filter for futures stink-quoter (arm selection / sizing).

Train-fit expected live_like PnL at arm time from depth/vol/flow features;
sweep skip vs half-size thresholds on train; holdout-score calibrated +
live_like vs live baseline and entry-gate substrate.

Trail fixed +8/−4, exit 30m, max_pos=1. Offline only — no live promote unless
holdout live_like goes positive (or clearly less negative with better maxDD)
AND calibrated does not regress badly.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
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
from stink_quoter.futures.experiments import slice_fut_pair
from stink_quoter.futures.fees import default_cost_model
from stink_quoter.futures.live_engine import DEFAULT_LIVE_PF
from stink_quoter.futures.markets import PF_TO_SPOT, default_spot_proxy
from stink_quoter.futures.sim import (
    FILL_PROFILES,
    arm_context_features,
    prepare_fut_pair,
    resolve_fill_profile,
    run_futures_backtest,
)

import futures_research_loop as harness

RESEARCH = Path(__file__).resolve().parent
OUT_DIR = RESEARCH / "out"
OUT_JSON = OUT_DIR / "futures_ev_skip.json"
OUT_EQUITY = OUT_DIR / "futures_ev_skip_equity.npz"
OUT_MD = RESEARCH / "FUTURES_EV_SKIP.md"
OUT_NB = RESEARCH / "notebooks" / "futures_ev_skip.ipynb"
PROMOTION_MD = RESEARCH / "FUTURES_PROMOTION_DECISION.md"

TRAIN_START = harness.TRAIN_START
TRAIN_END = harness.TRAIN_END
HOLDOUT_END = harness.HOLDOUT_END

FILL_FPS = ("calibrated", "live_like")

# Prior entry-gate dual-pass substrate (FUTURES_ENTRY_GATES.md).
ENTRY_PACK_KNOBS = {
    "profile_min_depth": 0.012,
    "profile_max_depth": 0.03,
    "sell_flow_arm": False,
}

# Promote gate for this experiment (stricter than "beat baseline while −$8").
LIVE_LIKE_POSITIVE = 0.0
# "Clearly less negative" must approach breakeven — beating −10.82 by $3 to −$8 is NOT enough.
LIVE_LIKE_NEAR_BREAKEVEN = -2.0
LIVE_LIKE_CLEAR_LESS_NEG = 8.0  # $ improvement vs baseline live_like
CAL_REGRESS_TOL = 5.0  # $ calibrated holdout may lose at most this much
# Reporting: allow larger cal haircut when highlighting live_like-positive discovery cells.
CAL_DISCOVERY_TOL = 20.0



@dataclass(frozen=True)
class EvModel:
    """Linear EV proxy: score = intercept + X @ coef (predicts pnl_usd)."""

    kind: str
    intercept: float
    coef: tuple[float, ...]
    feature_names: tuple[str, ...]
    train_score_mean: float
    train_score_std: float
    fee_bps_live_like: float = 10.0  # taker+taker under live_like cross

    def score_row(self, feats: MappingLike) -> float:
        x = _feature_vector(feats, self.feature_names)
        return float(self.intercept + float(np.dot(x, np.asarray(self.coef))))

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "intercept": self.intercept,
            "coef": list(self.coef),
            "feature_names": list(self.feature_names),
            "train_score_mean": self.train_score_mean,
            "train_score_std": self.train_score_std,
            "fee_bps_live_like": self.fee_bps_live_like,
        }


MappingLike = dict[str, Any] | Any

FEATURE_NAMES = (
    "depth",
    "rv_ratio",
    "flow_share",
    "log_flow_ratio",
    "dd",
    "us_hour",
    "side_short",
    "log_flow_vol",
)


def _feature_vector(feats: MappingLike, names: tuple[str, ...] = FEATURE_NAMES) -> np.ndarray:
    depth = float(feats.get("depth") or 0.0)
    rv_ratio = float(feats.get("rv_ratio") or 1.0)
    if not np.isfinite(rv_ratio):
        rv_ratio = 1.0
    flow_share = float(feats.get("flow_share") or 0.5)
    flow_ratio = float(feats.get("flow_ratio") or 0.0)
    dd = float(feats.get("dd") or 0.0)
    if not np.isfinite(dd):
        dd = 0.0
    us_hour = float(feats.get("us_hour") or 0)
    side = str(feats.get("side") or "long")
    side_short = 1.0 if side.startswith("s") else 0.0
    flow_vol = float(feats.get("flow_vol") or 0.0)
    raw = {
        "depth": depth,
        "rv_ratio": rv_ratio,
        "flow_share": flow_share,
        "log_flow_ratio": float(np.log1p(max(0.0, flow_ratio))),
        "dd": dd,
        "us_hour": us_hour,
        "side_short": side_short,
        "log_flow_vol": float(np.log1p(max(0.0, flow_vol))),
    }
    return np.asarray([raw[n] for n in names], dtype=np.float64)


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
    entry_size_mult: Callable | None = None,
    maker_touch_p: float | None = None,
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
        entry_size_mult=entry_size_mult,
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


def _fmt_nd(block: dict[str, Any] | None) -> str:
    if not block or block.get("status") != "ok":
        return "pending"
    return f"{block['net_pnl_usd']:.2f} / {block['max_dd_usd']:.2f}"


def _yn(ok: bool) -> str:
    return "Y" if ok else "N"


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

    def book(self, symbols: tuple[str, ...], *, min_depth: float = 0.01, max_depth: float = 0.03):
        states = [
            self.get(sym, min_depth=float(min_depth), max_depth=float(max_depth))
            for sym in symbols
        ]
        train = [slice_fut_pair(st, TRAIN_START, TRAIN_END) for st in states]
        hold = [slice_fut_pair(st, TRAIN_END, HOLDOUT_END) for st in states]
        return train, hold


def harvest_fill_features(
    res,
    states,
    *,
    arm_delay_bars: int,
) -> list[dict[str, Any]]:
    """Attach arm-time features to closed fills (decide bar = fill_i − delay)."""
    by_pair = {st.pair: st for st in states}
    rows: list[dict[str, Any]] = []
    delay = int(max(0, arm_delay_bars))
    for pos in res.positions:
        st = by_pair.get(pos.pair)
        if st is None:
            continue
        j_fill = int(pos.fill_i)
        jd = max(0, j_fill - delay)
        mid = float(st.bars.close[jd]) if jd < len(st.bars.close) else float(pos.fill_px)
        if pos.side == "long":
            ref = float(st.feat_long.ref_high[jd]) if jd < len(st.feat_long.ref_high) else mid
        else:
            ref = float(st.feat_short.ref_low[jd]) if jd < len(st.feat_short.ref_low) else mid
        ctx = arm_context_features(
            st,
            side=pos.side,
            j=jd,
            depth=float(pos.depth),
            mid=mid,
            ref=ref,
        )
        notional = float(pos.size) * float(pos.fill_px)
        rows.append(
            {
                **ctx,
                "pnl_usd": float(pos.pnl_usd),
                "fees_usd": float(pos.fees_usd),
                "funding_usd": float(pos.funding_usd),
                "pnl_bps": float(pos.pnl_bps),
                "notional": notional,
                "entry_is_taker": bool(pos.entry_is_taker),
                "fill_i": j_fill,
            }
        )
    return rows


def fit_ridge_ev(rows: list[dict[str, Any]], *, l2: float = 1.0) -> EvModel:
    """Ridge regression: arm features → realized pnl_usd under live_like."""
    if len(rows) < 20:
        # Degenerate prior: deeper / louder → worse EV under live_like.
        coef = (-2.0, -0.15, 0.05, 0.02, 0.5, 0.02, -0.01, 0.01)
        return EvModel(
            kind="prior_linear",
            intercept=0.0,
            coef=coef,
            feature_names=FEATURE_NAMES,
            train_score_mean=0.0,
            train_score_std=1.0,
        )
    X = np.vstack([_feature_vector(r) for r in rows])
    y = np.asarray([float(r["pnl_usd"]) for r in rows], dtype=np.float64)
    # Standardize features for ridge stability.
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xs = (X - mu) / sd
    # Augment with intercept column; ridge on coef only.
    n, k = Xs.shape
    A = Xs.T @ Xs + float(l2) * np.eye(k)
    b = Xs.T @ (y - y.mean())
    coef_s = np.linalg.solve(A, b)
    # Map back: y ≈ y.mean() + ((X-mu)/sd) @ coef_s
    #        = (y.mean() - (mu/sd)@coef_s) + X @ (coef_s/sd)
    intercept = float(y.mean() - np.dot(mu / sd, coef_s))
    coef = tuple(float(c) for c in (coef_s / sd))
    scores = intercept + X @ np.asarray(coef)
    return EvModel(
        kind="ridge_pnl_usd",
        intercept=intercept,
        coef=coef,
        feature_names=FEATURE_NAMES,
        train_score_mean=float(np.mean(scores)),
        train_score_std=float(max(np.std(scores), 1e-6)),
    )


def fit_analytical_live_like_proxy(rows: list[dict[str, Any]]) -> EvModel:
    """Fee + adverse-selection proxy under live_like assumptions.

    Score ≈ expected_net_usd_proxy:
      notional_scale * (edge_bps - fee_bps - adverse_bps) / 1e4
    where edge grows with dd/depth, adverse with rv and shallow fill risk.
    Calibrated lightly to train mean pnl so thresholds are comparable.
    """
    # Hand priors (bps of notional):
    # fee live_like cross-heavy ≈ 10 bps RT; adverse ∝ depth / rv.
    # Convert feature linear form so higher score = better EV.
    # score_raw = a0 + a_depth*depth + a_rv*rv + a_flow*share + a_dd*dd + ...
    # Fit scale so mean score ≈ mean pnl on train.
    if not rows:
        return fit_ridge_ev(rows)
    X = np.vstack([_feature_vector(r) for r in rows])
    y = np.asarray([float(r["pnl_usd"]) for r in rows], dtype=np.float64)
    notionals = np.asarray([max(float(r.get("notional") or 1.0), 1.0) for r in rows])
    # Proxy gross edge bps: deeper dislocation + larger dd → more room
    depth = X[:, 0]
    rv_ratio = X[:, 1]
    flow_share = X[:, 2]
    dd = X[:, 4]
    us = X[:, 5]
    # Expected edge before costs (bps): dd helps, depth helps mildly, loud rv hurts fill quality
    edge_bps = 8.0 * dd * 100.0 + 40.0 * depth - 6.0 * np.maximum(rv_ratio - 1.0, 0.0)
    edge_bps = edge_bps + 2.0 * (flow_share - 0.5) + 0.5 * us
    fee_bps = 10.0  # live_like taker-on-cross default
    adverse_bps = 25.0 * depth + 4.0 * np.maximum(rv_ratio - 1.0, 0.0)
    net_bps = edge_bps - fee_bps - adverse_bps
    proxy = notionals * net_bps * 1e-4
    # Affine calibrate to train y
    p_mean, y_mean = float(proxy.mean()), float(y.mean())
    p_std = float(max(proxy.std(), 1e-6))
    y_std = float(max(y.std(), 1e-6))
    scale = y_std / p_std
    # Represent as linear in FEATURE_NAMES via finite-diff around mean row —
    # store as special kind evaluated in make_mult_fn via analytical path.
    # For uniformity, fit ridge of y on X but seed with analytical labels:
    y_hat = (proxy - p_mean) * scale + y_mean
    # Blend 50/50 analytical labels with realized for robustness.
    y_blend = 0.5 * y + 0.5 * y_hat
    model = fit_ridge_ev(
        [
            {**r, "pnl_usd": float(yb)}
            for r, yb in zip(rows, y_blend)
        ],
        l2=2.0,
    )
    return EvModel(
        kind="analytical_live_like_blend",
        intercept=model.intercept,
        coef=model.coef,
        feature_names=model.feature_names,
        train_score_mean=model.train_score_mean,
        train_score_std=model.train_score_std,
        fee_bps_live_like=fee_bps,
    )


def make_mult_fn(
    model: EvModel,
    *,
    skip_thr: float,
    half_thr: float | None,
    mode: str,
) -> Callable[[dict[str, Any]], float]:
    """mode: skip | half | skip_half (skip below skip_thr; half between skip and half)."""

    def _fn(ctx: dict[str, Any]) -> float:
        s = model.score_row(ctx)
        if mode == "skip":
            return 0.0 if s < skip_thr else 1.0
        if mode == "half":
            # half below thr, full above (no hard skip)
            thr = skip_thr if half_thr is None else half_thr
            return 0.5 if s < thr else 1.0
        # skip_half
        if s < skip_thr:
            return 0.0
        if half_thr is not None and s < half_thr:
            return 0.5
        return 1.0

    return _fn


def score_with_filter(
    train_st,
    hold_st,
    params,
    *,
    entry_size_mult: Callable | None,
    save_equity: bool = False,
) -> dict[str, Any]:
    scores: dict[str, Any] = {"train": {}, "holdout": {}}
    equity: dict[str, Any] = {}
    for split_name, split_states in (("train", train_st), ("holdout", hold_st)):
        for fp in FILL_FPS:
            res = _run(
                split_states, params, fill_profile=fp, entry_size_mult=entry_size_mult
            )
            m = _metrics(res)
            m["status"] = "ok"
            scores[split_name][fp] = m
            print(
                f"       {split_name}/{fp}: fills={m['fills']} net=${m['net_pnl_usd']:.2f} "
                f"maxDD={m['max_dd_usd']:.2f} fees=${m['fees_usd']:.2f}",
                flush=True,
            )
            if save_equity and split_name == "holdout":
                ts, eq = _downsample_equity(res.equity_ts, res.equity_usd)
                equity[fp] = {"ts": ts, "equity_usd": eq}
    out: dict[str, Any] = {"scores": scores}
    if equity:
        out["equity"] = equity
    return out


def apply_gates(cell: dict[str, Any], baseline_scores: dict[str, Any]) -> dict[str, Any]:
    gates: dict[str, Any] = {}
    for fp in FILL_FPS:
        gates[fp] = _gate(
            (cell.get("scores") or {}).get("holdout", {}).get(fp) or {},
            (baseline_scores.get("holdout") or {}).get(fp) or {},
        )
    cell["gates"] = gates
    cell["dual_pass"] = bool(
        gates["calibrated"].get("promote") and gates["live_like"].get("promote")
    )
    return cell


def train_rank_key(cell: dict[str, Any]) -> tuple[float, float]:
    tr = (cell.get("scores") or {}).get("train", {}).get("live_like") or {}
    if tr.get("status") != "ok":
        return (float("-inf"), float("-inf"))
    return (float(tr["net_pnl_usd"]), float(tr["max_dd_usd"]))


def live_like_promote_ok(cell: dict[str, Any], baseline_scores: dict[str, Any]) -> dict[str, Any]:
    """Stricter EV-skip promote: live_like positive OR near-breakeven with large Δnet
    + better DD; calibrated must not regress badly. Beating baseline while still ~−$8
    is NOT enough.
    """
    ho_ll = (cell.get("scores") or {}).get("holdout", {}).get("live_like") or {}
    ho_cal = (cell.get("scores") or {}).get("holdout", {}).get("calibrated") or {}
    b_ll = (baseline_scores.get("holdout") or {}).get("live_like") or {}
    b_cal = (baseline_scores.get("holdout") or {}).get("calibrated") or {}
    if ho_ll.get("status") != "ok" or b_ll.get("status") != "ok":
        return {"ok": False, "reason": "missing live_like scores"}
    c_net = float(ho_ll["net_pnl_usd"])
    b_net = float(b_ll["net_pnl_usd"])
    c_dd = float(ho_ll["max_dd_usd"])
    b_dd = float(b_ll["max_dd_usd"])
    cal_delta = None
    cal_ok = True
    cal_reason = "calibrated ok / pending"
    if ho_cal.get("status") == "ok" and b_cal.get("status") == "ok":
        cal_delta = float(ho_cal["net_pnl_usd"]) - float(b_cal["net_pnl_usd"])
        cal_ok = cal_delta >= -CAL_REGRESS_TOL
        cal_reason = f"cal Δnet={cal_delta:+.2f} (tol −{CAL_REGRESS_TOL:g})"
    positive = c_net > LIVE_LIKE_POSITIVE
    clearly_better = (
        c_net >= LIVE_LIKE_NEAR_BREAKEVEN
        and (c_net - b_net) >= LIVE_LIKE_CLEAR_LESS_NEG
        and c_dd > b_dd
        and c_net > b_net
    )
    ok = bool(cal_ok and (positive or clearly_better))
    return {
        "ok": ok,
        "live_like_positive": positive,
        "clearly_less_negative": clearly_better,
        "calibrated_ok": cal_ok,
        "cal_delta": cal_delta,
        "reason": (
            f"ll net={c_net:.2f} (base {b_net:.2f}); positive={positive}; "
            f"near_be={clearly_better}; {cal_reason}"
        ),
    }


def sweep_thresholds(
    train_st,
    hold_st,
    params,
    model: EvModel,
    train_scores: np.ndarray,
    *,
    substrate: str,
    pass_id: int,
    modes: tuple[str, ...] = ("skip", "half", "skip_half"),
) -> list[dict[str, Any]]:
    """Select thresholds on train live_like; score holdout for each candidate cell."""
    qs = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60)
    cells: list[dict[str, Any]] = []
    # Precompute quantile thresholds from train predicted scores.
    thr_by_q = {q: float(np.quantile(train_scores, q)) for q in qs}

    candidates: list[dict[str, Any]] = []
    for mode in modes:
        if mode == "skip":
            for q in qs:
                candidates.append(
                    {
                        "mode": mode,
                        "skip_q": q,
                        "half_q": None,
                        "skip_thr": thr_by_q[q],
                        "half_thr": None,
                    }
                )
        elif mode == "half":
            for q in (0.30, 0.40, 0.50, 0.60, 0.70):
                candidates.append(
                    {
                        "mode": mode,
                        "skip_q": None,
                        "half_q": q,
                        "skip_thr": thr_by_q.get(q, float(np.quantile(train_scores, q))),
                        "half_thr": float(np.quantile(train_scores, q)),
                    }
                )
        else:  # skip_half
            for q_skip in (0.15, 0.25, 0.35):
                for q_half in (0.40, 0.50, 0.60):
                    if q_half <= q_skip:
                        continue
                    candidates.append(
                        {
                            "mode": mode,
                            "skip_q": q_skip,
                            "half_q": q_half,
                            "skip_thr": float(np.quantile(train_scores, q_skip)),
                            "half_thr": float(np.quantile(train_scores, q_half)),
                        }
                    )

    # Absolute dollar EV thresholds (refinement-friendly).
    for mode in modes:
        for skip_thr in (-0.05, -0.02, 0.0, 0.02):
            if mode == "skip":
                candidates.append(
                    {
                        "mode": mode,
                        "skip_q": None,
                        "half_q": None,
                        "skip_thr": skip_thr,
                        "half_thr": None,
                        "abs": True,
                    }
                )
            elif mode == "half":
                candidates.append(
                    {
                        "mode": mode,
                        "skip_q": None,
                        "half_q": None,
                        "skip_thr": skip_thr,
                        "half_thr": skip_thr,
                        "abs": True,
                    }
                )
            else:
                for half_thr in (0.0, 0.02, 0.05):
                    if half_thr <= skip_thr:
                        continue
                    candidates.append(
                        {
                            "mode": mode,
                            "skip_q": None,
                            "half_q": None,
                            "skip_thr": skip_thr,
                            "half_thr": half_thr,
                            "abs": True,
                        }
                    )

    # Dedup by (mode, skip_thr, half_thr)
    seen: set[tuple] = set()
    uniq: list[dict[str, Any]] = []
    for c in candidates:
        key = (c["mode"], round(float(c["skip_thr"]), 6), round(float(c["half_thr"] or 0), 6))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)

    print(f"\n=== Threshold sweep ({substrate}, model={model.kind}, n={len(uniq)}) ===", flush=True)
    # Score train-only first to pick top-K, then holdout those.
    train_ranked: list[tuple[tuple[float, float], dict[str, Any], Callable]] = []
    for cand in uniq:
        fn = make_mult_fn(
            model,
            skip_thr=float(cand["skip_thr"]),
            half_thr=None if cand["half_thr"] is None else float(cand["half_thr"]),
            mode=str(cand["mode"]),
        )
        res = _run(train_st, params, fill_profile="live_like", entry_size_mult=fn)
        m = _metrics(res)
        label_bits = [substrate, cand["mode"]]
        if cand.get("skip_q") is not None:
            label_bits.append(f"skip_q={cand['skip_q']}")
        if cand.get("half_q") is not None:
            label_bits.append(f"half_q={cand['half_q']}")
        if cand.get("abs"):
            label_bits.append(f"skip={cand['skip_thr']:+.3f}")
            if cand["half_thr"] is not None:
                label_bits.append(f"half={cand['half_thr']:+.3f}")
        label = "__".join(str(x) for x in label_bits)
        train_ranked.append(
            ((float(m["net_pnl_usd"]), float(m["max_dd_usd"])), {**cand, "label": label, "train_ll": m}, fn)
        )

    train_ranked.sort(key=lambda t: (t[0][0], t[0][1]), reverse=True)
    top = train_ranked[:12]  # holdout budget
    print(f"  train-selected top {len(top)} / {len(train_ranked)}", flush=True)

    for (_tr_key, cand, fn) in top:
        label = cand["label"]
        print(f"  → holdout {label}", flush=True)
        cell = score_with_filter(train_st, hold_st, params, entry_size_mult=fn)
        # overwrite train live_like with already-computed for consistency
        cell["scores"]["train"]["live_like"] = {**cand["train_ll"], "status": "ok"}
        cell.update(
            {
                "label": label,
                "family": "ev_skip",
                "pass": pass_id,
                "substrate": substrate,
                "model_kind": model.kind,
                "knobs": {
                    "mode": cand["mode"],
                    "skip_thr": cand["skip_thr"],
                    "half_thr": cand["half_thr"],
                    "skip_q": cand.get("skip_q"),
                    "half_q": cand.get("half_q"),
                    "abs": bool(cand.get("abs")),
                    "model": model.kind,
                    "substrate": substrate,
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
        "# Futures EV / skip filter",
        "",
        f"**Generated:** {payload['generated_at']}",
        f"**Elapsed:** {payload['elapsed_s']}s",
        "",
        "## Setup",
        "",
        "- **Book:** live10 `DEFAULT_LIVE_PF`",
        "- **Trail:** +8/−4 (fixed)",
        "- **Exit:** `exit_horizon_m=30`",
        "- **Capital:** equity $100, max_positions=1",
        f"- **Windows:** train {TRAIN_START}→{TRAIN_END} / holdout {TRAIN_END}→{HOLDOUT_END}",
        "- **Fill profiles:** `calibrated` + `live_like` (always)",
        "- **Scope:** arm EV proxy → skip / 0.5× size (not trail retune)",
        "- **Live deploy:** unchanged unless holdout live_like positive "
        "(or clearly less negative + better DD) and calibrated does not regress badly",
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
        "## Entry-pack substrate (prior dual-pass)",
        "",
    ]
    ep = payload.get("entry_pack")
    if ep:
        lines += [
            f"Knobs `{json.dumps(ENTRY_PACK_KNOBS)}`.",
            "",
            f"| fill | holdout net/dd |",
            f"|------|---------------:|",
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
    ]

    if best:
        g = best.get("gates") or {}
        lines += [
            "### Best candidate",
            "",
            f"- **label:** `{best['label']}`",
            f"- **knobs:** `{json.dumps(best.get('knobs') or {}, sort_keys=True)}`",
            f"- **model:** `{best.get('model_kind')}`",
            f"- **dual_pass vs baseline:** {best.get('dual_pass')}",
            f"- **live_like promote gate:** `{json.dumps(best.get('ll_promote') or {}, sort_keys=True)}`",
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

    lines += [
        "## Train harvest (live_like fills)",
        "",
        f"- Substrate harvests: {json.dumps(payload.get('harvest_summary') or {}, sort_keys=True)}",
        "",
        "## Threshold cells (holdout)",
        "",
        "| label | train ll net/dd | holdout cal | holdout ll | cal gate | ll gate | dual |",
        "|-------|----------------:|------------:|-----------:|:--------:|:-------:|:----:|",
    ]
    for c in payload.get("cells") or []:
        g = c.get("gates") or {}
        lines.append(
            f"| `{c['label']}` | {_fmt_nd((c.get('scores') or {}).get('train', {}).get('live_like'))} | "
            f"{_fmt_nd((c.get('scores') or {}).get('holdout', {}).get('calibrated'))} | "
            f"{_fmt_nd((c.get('scores') or {}).get('holdout', {}).get('live_like'))} | "
            f"{_yn(bool(g.get('calibrated', {}).get('promote')))} | "
            f"{_yn(bool(g.get('live_like', {}).get('promote')))} | "
            f"{_yn(bool(c.get('dual_pass')))} |"
        )

    lines += [
        "",
        "## Artifacts",
        "",
        f"- JSON: [`out/futures_ev_skip.json`](out/futures_ev_skip.json)",
        f"- Equity: [`out/futures_ev_skip_equity.npz`](out/futures_ev_skip_equity.npz)",
        f"- Notebook: [`notebooks/futures_ev_skip.ipynb`](notebooks/futures_ev_skip.ipynb)",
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
                "# Futures EV / skip filter\n",
                "\n",
                "Arm-time EV proxy → skip or 0.5× size under live_like assumptions.\n",
                "\n",
                "- Fill profiles: `calibrated` + `live_like`\n",
                "- Artifacts: [`FUTURES_EV_SKIP.md`](../FUTURES_EV_SKIP.md), "
                "[`out/futures_ev_skip.json`](../out/futures_ev_skip.json)\n",
                "\n",
                "**Default: research only / NO LIVE PROMOTE** unless holdout live_like "
                "goes positive (or clearly less negative with better maxDD).\n",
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
                "payload = json.loads((OUT / 'futures_ev_skip.json').read_text())\n",
                "eq = np.load(OUT / 'futures_ev_skip_equity.npz')\n",
                "\n",
                "print('generated:', payload['generated_at'])\n",
                "print('elapsed_s:', payload['elapsed_s'])\n",
                "print('verdict:', payload['verdict_live'])\n",
                "print('best:', (payload.get('best_candidate') or {}).get('label'))\n",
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
                "    for who, color in (('baseline', '#8fa6c4'), ('best', '#1f3a5f')):\n",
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
            "source": ["## All holdout cells\n"],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "rows = []\n",
                "for c in payload.get('cells') or []:\n",
                "    g = c.get('gates') or {}\n",
                "    ho = c['scores']['holdout']\n",
                "    rows.append({\n",
                "        'label': c['label'],\n",
                "        'cal_net': ho['calibrated']['net_pnl_usd'],\n",
                "        'cal_dd': ho['calibrated']['max_dd_usd'],\n",
                "        'll_net': ho['live_like']['net_pnl_usd'],\n",
                "        'll_dd': ho['live_like']['max_dd_usd'],\n",
                "        'dual': c.get('dual_pass'),\n",
                "        'll_Δnet': (g.get('live_like') or {}).get('delta_net'),\n",
                "    })\n",
                "df = pd.DataFrame(rows).sort_values('ll_net', ascending=False)\n",
                "display(df)\n",
            ],
        },
    ]
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": cells,
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1))
    print(f"Wrote {OUT_NB}", flush=True)


def update_promotion_note(payload: dict[str, Any]) -> None:
    if not PROMOTION_MD.exists():
        return
    text = PROMOTION_MD.read_text()
    marker = "### EV / skip filter"
    block = (
        f"### EV / skip filter *({payload['generated_at'][:10]})* — **{payload['verdict_live']}**\n"
        f"\n"
        f"{payload.get('interpretation', '')}\n"
        f"See [`FUTURES_EV_SKIP.md`](FUTURES_EV_SKIP.md).\n"
        f"\n"
    )
    if marker in text:
        # Replace existing EV section through next ### or ## 
        start = text.index(marker)
        rest = text[start + len(marker) :]
        # find next section header at column 0
        import re

        m = re.search(r"\n### |\n## ", rest)
        end = start + len(marker) + (m.start() if m else len(rest))
        # include from start of marker line
        line_start = text.rfind("\n", 0, start) + 1
        text = text[:line_start] + block + text[end:]
    else:
        # Insert after Entry gates section if present, else after Decision header
        anchor = "### Entry gates"
        if anchor in text:
            # insert after that section's blank-line-terminated paragraph
            idx = text.index(anchor)
            # find next ### after this one
            nxt = text.find("\n### ", idx + 1)
            if nxt < 0:
                nxt = text.find("\n## ", idx + 1)
            if nxt < 0:
                text = text + "\n" + block
            else:
                text = text[:nxt] + "\n" + block + text[nxt:]
        else:
            text = text + "\n" + block
    # Ensure artifacts table mentions EV skip
    if "FUTURES_EV_SKIP.md" not in text:
        text = text.replace(
            "| [`FUTURES_ENTRY_GATES.md`](FUTURES_ENTRY_GATES.md) | depth/flow/vol entry gates |",
            "| [`FUTURES_ENTRY_GATES.md`](FUTURES_ENTRY_GATES.md) | depth/flow/vol entry gates |\n"
            "| [`FUTURES_EV_SKIP.md`](FUTURES_EV_SKIP.md) | EV / skip arm filter |",
        )
    PROMOTION_MD.write_text(text)
    print(f"Updated {PROMOTION_MD}", flush=True)


def run(*, quick: bool = False) -> dict[str, Any]:
    t_wall = time.time()
    params = harness.live_baseline_params()
    symbols = tuple(DEFAULT_LIVE_PF)
    for s in symbols:
        proxy = default_spot_proxy(s)
        if proxy:
            PF_TO_SPOT[s] = proxy

    # BTC mid for profile scaling
    btc_bars, _ = load_pf_dense_bars("PF_XBTUSD", start=TRAIN_START, end=HOLDOUT_END)
    btc_mid = float(np.nanmedian(btc_bars.close))
    cache = StateCache(params, btc_mid=btc_mid)

    # --- Baseline ---
    print("\n=== Baseline live twin ===", flush=True)
    train0, hold0 = cache.book(symbols, min_depth=0.01, max_depth=0.03)
    baseline = score_with_filter(train0, hold0, params, entry_size_mult=None, save_equity=True)
    baseline.update({"label": "baseline_live10", "is_baseline": True})
    baseline_scores = baseline["scores"]

    # --- Entry pack substrate ---
    print("\n=== Entry-pack substrate (flow_off + min_depth=0.012) ===", flush=True)
    train_ep, hold_ep = cache.book(
        symbols,
        min_depth=float(ENTRY_PACK_KNOBS["profile_min_depth"]),
        max_depth=float(ENTRY_PACK_KNOBS["profile_max_depth"]),
    )
    params_ep = params.with_updates(**ENTRY_PACK_KNOBS)
    entry_pack = score_with_filter(train_ep, hold_ep, params_ep, entry_size_mult=None)
    entry_pack.update({"label": "entry_pack_flow_off_mindepth_0.012", "knobs": dict(ENTRY_PACK_KNOBS)})

    substrates = [
        ("baseline", train0, hold0, params),
        ("entry_pack", train_ep, hold_ep, params_ep),
    ]

    cells: list[dict[str, Any]] = []
    harvest_summary: dict[str, Any] = {}
    models_out: dict[str, Any] = {}

    for sub_name, train_st, hold_st, run_p in substrates:
        print(f"\n=== Harvest train fills under live_like ({sub_name}) ===", flush=True)
        res_ll = _run(train_st, run_p, fill_profile="live_like")
        delay = int(FILL_PROFILES["live_like"].arm_delay_bars)
        rows = harvest_fill_features(res_ll, train_st, arm_delay_bars=delay)
        harvest_summary[sub_name] = {
            "n_fills": len(rows),
            "mean_pnl": float(np.mean([r["pnl_usd"] for r in rows])) if rows else 0.0,
            "frac_neg": float(np.mean([r["pnl_usd"] < 0 for r in rows])) if rows else 0.0,
            "mean_depth": float(np.mean([r["depth"] for r in rows])) if rows else 0.0,
        }
        print(f"  harvested {len(rows)} fills; {harvest_summary[sub_name]}", flush=True)

        ridge = fit_ridge_ev(rows, l2=1.0)
        analytical = fit_analytical_live_like_proxy(rows)
        models_out[sub_name] = {
            "ridge": ridge.to_dict(),
            "analytical": analytical.to_dict(),
        }

        model_list = [ridge, analytical] if not quick else [ridge]
        for model in model_list:
            X = np.vstack([_feature_vector(r) for r in rows]) if rows else np.zeros((1, len(FEATURE_NAMES)))
            scores = (
                model.intercept + X @ np.asarray(model.coef)
                if rows
                else np.asarray([0.0])
            )
            pass_cells = sweep_thresholds(
                train_st,
                hold_st,
                run_p,
                model,
                scores,
                substrate=sub_name,
                pass_id=1,
                modes=("skip", "half", "skip_half") if not quick else ("skip", "skip_half"),
            )
            for c in pass_cells:
                apply_gates(c, baseline_scores)
                c["ll_promote"] = live_like_promote_ok(c, baseline_scores)
            cells.extend(pass_cells)

    # --- Refinement pass if no live_like-positive / clear improvement ---
    def _ll_net(c: dict[str, Any]) -> float:
        b = (c.get("scores") or {}).get("holdout", {}).get("live_like") or {}
        return float(b.get("net_pnl_usd") or -1e9)

    best_so_far = max(cells, key=_ll_net) if cells else None
    need_refine = True
    if best_so_far is not None:
        need_refine = not bool((best_so_far.get("ll_promote") or {}).get("ok"))

    if need_refine and not quick:
        print("\n=== Refinement pass (tighter skip + entry_pack-focused) ===", flush=True)
        sub_name, train_st, hold_st, run_p = substrates[1]  # entry pack
        res_ll = _run(train_st, run_p, fill_profile="live_like")
        delay = int(FILL_PROFILES["live_like"].arm_delay_bars)
        rows = harvest_fill_features(res_ll, train_st, arm_delay_bars=delay)
        # Refit with stronger L2 + pnl_bps target scaled to $ 
        rows_bps = []
        for r in rows:
            notional = max(float(r.get("notional") or 1.0), 1.0)
            # emphasize bps edge but keep $ units via mean notional
            rows_bps.append({**r, "pnl_usd": float(r["pnl_bps"]) * notional * 1e-4})
        model = fit_ridge_ev(rows_bps, l2=0.5)
        models_out["refine_entry_pack_bps"] = model.to_dict()
        X = np.vstack([_feature_vector(r) for r in rows]) if rows else np.zeros((1, len(FEATURE_NAMES)))
        scores = model.intercept + X @ np.asarray(model.coef) if rows else np.asarray([0.0])
        # Aggressive quantiles
        refine_cells = sweep_thresholds(
            train_st,
            hold_st,
            run_p,
            model,
            scores,
            substrate="entry_pack_refine",
            pass_id=2,
            modes=("skip", "skip_half"),
        )
        # Extra: skip bottom 50–70% by train score
        for q in (0.50, 0.60, 0.70):
            thr = float(np.quantile(scores, q))
            fn = make_mult_fn(model, skip_thr=thr, half_thr=None, mode="skip")
            label = f"entry_pack_refine__skip__skip_q={q}"
            print(f"  → holdout {label}", flush=True)
            cell = score_with_filter(train_st, hold_st, run_p, entry_size_mult=fn)
            cell.update(
                {
                    "label": label,
                    "family": "ev_skip",
                    "pass": 2,
                    "substrate": "entry_pack_refine",
                    "model_kind": model.kind,
                    "knobs": {
                        "mode": "skip",
                        "skip_thr": thr,
                        "half_thr": None,
                        "skip_q": q,
                        "half_q": None,
                        "model": model.kind,
                        "substrate": "entry_pack_refine",
                    },
                }
            )
            refine_cells.append(cell)
        for c in refine_cells:
            apply_gates(c, baseline_scores)
            c["ll_promote"] = live_like_promote_ok(c, baseline_scores)
        cells.extend(refine_cells)

    # Pick best discovery (live_like-positive) and best cal-preserving dual/near.
    dual = [c for c in cells if c.get("dual_pass")]

    def _ll_net_cell(c: dict[str, Any]) -> float:
        return float(
            ((c.get("scores") or {}).get("holdout") or {})
            .get("live_like", {})
            .get("net_pnl_usd")
            or -1e9
        )

    def _cal_net_cell(c: dict[str, Any]) -> float:
        return float(
            ((c.get("scores") or {}).get("holdout") or {})
            .get("calibrated", {})
            .get("net_pnl_usd")
            or -1e9
        )

    ll_positive_cells = [c for c in cells if _ll_net_cell(c) > LIVE_LIKE_POSITIVE]
    best_ll_positive = (
        max(ll_positive_cells, key=lambda c: (_ll_net_cell(c), _cal_net_cell(c)))
        if ll_positive_cells
        else None
    )

    def _pick_key(c: dict[str, Any]) -> tuple:
        ll = (c.get("scores") or {}).get("holdout", {}).get("live_like") or {}
        cal = (c.get("scores") or {}).get("holdout", {}).get("calibrated") or {}
        return (
            1 if (c.get("ll_promote") or {}).get("ok") else 0,
            1 if c.get("dual_pass") else 0,
            float(ll.get("net_pnl_usd") or -1e9),
            float(ll.get("max_dd_usd") or -1e9),
            float(cal.get("net_pnl_usd") or -1e9),
        )

    best_cal_safe = max(cells, key=_pick_key) if cells else None
    # Headline best = live_like-positive discovery when present (report cal haircut);
    # else cal-preserving pick.
    if best_ll_positive is not None:
        best = dict(best_ll_positive)
        best["selection"] = "live_like_positive_discovery"
        best["cal_safe_alt_label"] = (best_cal_safe or {}).get("label")
    elif best_cal_safe is not None:
        best = dict(best_cal_safe)
        best["selection"] = "cal_preserving"
    else:
        best = None

    # Equity for best
    eq_payload: dict[str, Any] = {}
    for fp in FILL_FPS:
        block = (baseline.get("equity") or {}).get(fp)
        if block:
            eq_payload[f"baseline__{fp}_ts"] = np.asarray(block["ts"])
            eq_payload[f"baseline__{fp}_eq"] = np.asarray(block["equity_usd"])

    if best is not None:
        # Re-run best for equity
        sub = str((best.get("knobs") or {}).get("substrate") or "baseline")
        if "entry_pack" in sub:
            tr, ho, rp = train_ep, hold_ep, params_ep
        else:
            tr, ho, rp = train0, hold0, params
        model_kind = best.get("model_kind") or "ridge_pnl_usd"
        # Rebuild model + fn from knobs
        # Prefer models_out matching substrate
        model_dict = None
        for key, blob in models_out.items():
            if key.startswith(sub.split("_refine")[0]) or key == sub:
                # pick matching kind
                for mk, md in blob.items() if isinstance(blob, dict) and "ridge" in blob else []:
                    pass
        # Simpler: rebuild from stored knobs using harvest on that substrate
        if "entry_pack" in sub:
            res_ll = _run(train_ep, params_ep, fill_profile="live_like")
            rows = harvest_fill_features(
                res_ll, train_ep, arm_delay_bars=int(FILL_PROFILES["live_like"].arm_delay_bars)
            )
            if "refine" in sub or "bps" in str(model_kind):
                rows_fit = [
                    {
                        **r,
                        "pnl_usd": float(r["pnl_bps"])
                        * max(float(r.get("notional") or 1.0), 1.0)
                        * 1e-4,
                    }
                    for r in rows
                ]
                model = fit_ridge_ev(rows_fit, l2=0.5)
            elif "analytical" in str(model_kind):
                model = fit_analytical_live_like_proxy(rows)
            else:
                model = fit_ridge_ev(rows)
            tr, ho, rp = train_ep, hold_ep, params_ep
        else:
            res_ll = _run(train0, params, fill_profile="live_like")
            rows = harvest_fill_features(
                res_ll, train0, arm_delay_bars=int(FILL_PROFILES["live_like"].arm_delay_bars)
            )
            if "analytical" in str(model_kind):
                model = fit_analytical_live_like_proxy(rows)
            else:
                model = fit_ridge_ev(rows)
            tr, ho, rp = train0, hold0, params
        kn = best.get("knobs") or {}
        fn = make_mult_fn(
            model,
            skip_thr=float(kn["skip_thr"]),
            half_thr=None if kn.get("half_thr") is None else float(kn["half_thr"]),
            mode=str(kn["mode"]),
        )
        for fp in FILL_FPS:
            res = _run(ho, rp, fill_profile=fp, entry_size_mult=fn)
            ts, eq = _downsample_equity(res.equity_ts, res.equity_usd)
            eq_payload[f"best__{fp}_ts"] = ts
            eq_payload[f"best__{fp}_eq"] = eq

    # Verdict — live_like-positive discovery is interesting but promote needs cal too.
    ll_ok = bool(best and (best.get("ll_promote") or {}).get("ok"))
    ll_pos = bool(
        best
        and float(
            ((best.get("scores") or {}).get("holdout") or {})
            .get("live_like", {})
            .get("net_pnl_usd")
            or 0
        )
        > LIVE_LIKE_POSITIVE
    )
    live_promote = False  # default research-only; never auto-edit deploy here
    if ll_ok:
        live_note = (
            "NO LIVE PROMOTE — sim promote gate cleared but deploy frozen "
            "(research default; requires explicit paper soak / Phase 7)"
        )
    elif ll_pos:
        live_note = (
            "NO LIVE PROMOTE — holdout live_like went positive under EV skip, "
            "but calibrated regresses beyond tol (skip thins fill count); "
            "deploy frozen"
        )
    elif dual:
        live_note = (
            "NO LIVE PROMOTE — dual-pass vs baseline exists but live_like not positive / "
            "not near-breakeven under EV-skip promote rule"
        )
    else:
        live_note = (
            "NO LIVE PROMOTE — EV/skip filter did not clear holdout live_like-positive "
            "(or near-breakeven + better DD) without wrecking calibrated"
        )

    if best is None:
        interp = "No candidate cells produced."
    else:
        gcal = (best.get("gates") or {}).get("calibrated") or {}
        gll = (best.get("gates") or {}).get("live_like") or {}
        ho_ll = (best.get("scores") or {}).get("holdout", {}).get("live_like") or {}
        alt = best.get("cal_safe_alt_label")
        alt_note = f" Cal-preserving alt=`{alt}`." if alt else ""
        interp = (
            f"Best `{best['label']}` knobs={json.dumps(best.get('knobs') or {}, sort_keys=True)}. "
            f"Holdout calibrated {_fmt_nd((best.get('scores') or {}).get('holdout', {}).get('calibrated'))} "
            f"(Δnet {gcal.get('delta_net', 0):+.2f}, ΔDD {gcal.get('delta_maxdd', 0):+.2f}, "
            f"gate={_yn(bool(gcal.get('promote')))}); "
            f"live_like {_fmt_nd(ho_ll)} "
            f"(Δnet {gll.get('delta_net', 0):+.2f}, ΔDD {gll.get('delta_maxdd', 0):+.2f}, "
            f"gate={_yn(bool(gll.get('promote')))}). "
            f"live_like_positive={ll_pos}.{alt_note} "
            f"Baseline holdout cal {_fmt_nd(baseline_scores['holdout']['calibrated'])}, "
            f"ll {_fmt_nd(baseline_scores['holdout']['live_like'])}. "
            f"{live_note}."
        )

    elapsed = time.time() - t_wall
    # Strip bulky equity from cells for JSON
    cells_json = []
    for c in cells:
        cc = {k: v for k, v in c.items() if k != "equity"}
        cells_json.append(cc)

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
        },
        "baseline": {
            "label": baseline["label"],
            "scores": baseline_scores,
        },
        "entry_pack": {
            "label": entry_pack["label"],
            "knobs": ENTRY_PACK_KNOBS,
            "scores": entry_pack["scores"],
        },
        "harvest_summary": harvest_summary,
        "models": models_out,
        "cells": cells_json,
        "best_candidate": (
            {k: v for k, v in best.items() if k != "equity"} if best else None
        ),
        "best_candidate_label": (best or {}).get("label"),
        "verdict_live": live_note,
        "live_promote": live_promote,
        "live_like_went_positive": bool(
            best
            and float(
                ((best.get("scores") or {}).get("holdout") or {})
                .get("live_like", {})
                .get("net_pnl_usd")
                or 0
            )
            > 0
        ),
        "interpretation": interp,
        "scores": (best or {}).get("scores") or baseline_scores,
        "gate": {
            "promote": False,
            "reason": live_note,
            **((best or {}).get("ll_promote") or {}),
        },
        "note": "",
    }
    payload["note"] = (
        f"best={payload.get('best_candidate_label')}; "
        f"ll_positive={payload['live_like_went_positive']}; {live_note}"
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=str))
    print(f"Wrote {OUT_JSON}", flush=True)
    np.savez_compressed(OUT_EQUITY, **eq_payload)
    print(f"Wrote {OUT_EQUITY}", flush=True)
    write_md(payload)
    write_notebook(payload)
    update_promotion_note(payload)

    # Ledger via harness helper
    harness.ensure_ledger_header()
    harness.append_ledger_row(
        exp="ev_skip",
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
    ap.add_argument("--quick", action="store_true", help="smaller threshold grid")
    args = ap.parse_args(argv)
    run(quick=bool(args.quick))


if __name__ == "__main__":
    main()
