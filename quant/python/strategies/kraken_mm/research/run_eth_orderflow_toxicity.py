#!/usr/bin/env python3
"""Causal ETH order-flow research, walk-forward models, and tape policy sim.

Research only. Reads native ClickHouse and writes files under ``research/out``;
it does not import the gateway or mutate runtime configuration.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    brier_score_loss,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = ROOT.parent
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.strategy.orderflow_toxicity import (  # noqa: E402
    normalize_levels,
    static_book_features,
)

SYMBOL = "FF_ETHUSD_260925"
BINANCE_SYMBOL = "ETHUSDT"
OUT = Path(__file__).resolve().parent / "out"
FEATURES = [
    "spread_bps",
    "l1_imbalance",
    "l3_imbalance",
    "l5_imbalance",
    "micro_dev_bps",
    "depth_slope_diff",
    "depth_convexity_diff",
    "ofi_l1",
    "depletion_l1",
    "replenishment_l1",
    "churn_l1",
    "trade_imbalance_5s",
    "trade_imbalance_30s",
    "trade_intensity_5s",
    "sweep_velocity",
    "rv_5s_bps",
    "rv_30s_bps",
    "jump_30s_bps",
    "binance_lead_1s_bps",
    "ff_binance_basis_bps",
    "basis_change_5s_bps",
    "book_age_ms",
]
HORIZONS = (1, 5, 30)


def load_dotenv() -> None:
    path = Path.home() / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def client():
    load_dotenv()
    from clickhouse_driver import Client

    return Client(
        host=os.environ["CLICKHOUSE_HOST"],
        port=int(os.environ.get("CLICKHOUSE_PORT", "9000")),
        user=os.environ.get("CLICKHOUSE_USER", "default"),
        password=os.environ.get("CLICKHOUSE_PASSWORD", ""),
        connect_timeout=10,
        send_receive_timeout=300,
    )


def parse_levels(raw: str, reverse: bool) -> list[tuple[float, float]]:
    try:
        return normalize_levels(json.loads(raw), reverse=reverse)
    except (TypeError, ValueError, json.JSONDecodeError):
        return []


def load_tape(c, *, day_limit: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    where_days = ""
    if day_limit > 0:
        max_ms = c.execute(
            "SELECT max(received_at_ms) FROM kraken_eu.book_snapshots WHERE symbol=%(s)s",
            {"s": SYMBOL},
        )[0][0]
        where_days = f" AND received_at_ms >= {int(max_ms - day_limit * 86400_000)}"
    raw_books = c.execute(
        f"""
        SELECT received_at_ms, book_kind, bids_json, asks_json
        FROM kraken_eu.book_snapshots
        WHERE symbol=%(s)s {where_days}
        ORDER BY received_at_ms
        """,
        {"s": SYMBOL},
    )
    trades = c.execute(
        f"""
        SELECT received_at_ms, toFloat64OrZero(price), toFloat64OrZero(quantity), side
        FROM kraken_eu.trades
        WHERE symbol=%(s)s {where_days}
        ORDER BY received_at_ms
        """,
        {"s": SYMBOL},
    )
    if not raw_books:
        raise RuntimeError("no Kraken FF ETH snapshot tape")
    t0, t1 = int(raw_books[0][0]), int(raw_books[-1][0])
    bn = c.execute(
        """
        SELECT intDiv(received_at_ms, 1000) * 1000 AS sec,
               argMax(bids_json, received_at_ms), argMax(asks_json, received_at_ms)
        FROM binance.book_snapshots
        WHERE symbol=%(s)s AND received_at_ms BETWEEN %(t0)s AND %(t1)s
        GROUP BY sec ORDER BY sec
        """,
        {"s": BINANCE_SYMBOL, "t0": t0, "t1": t1},
    )
    # Reconstruct the delta stream before sampling. ``snapshot`` heartbeat rows
    # often carry zero BBO quantities and must not erase the valid depth state.
    bid_state: dict[float, float] = {}
    ask_state: dict[float, float] = {}
    sampled: list[tuple[int, int, str, str]] = []
    current_sec = -1
    last_recv = 0

    def emit(sec: int, recv: int) -> None:
        if not bid_state or not ask_state or sec < 0:
            return
        bids = sorted(bid_state.items(), reverse=True)[:10]
        asks = sorted(ask_state.items())[:10]
        if not bids or not asks or asks[0][0] <= bids[0][0]:
            return
        sampled.append((sec, recv, json.dumps(bids), json.dumps(asks)))

    for recv_ms, kind, bids_raw, asks_raw in raw_books:
        sec = int(recv_ms // 1000 * 1000)
        if current_sec >= 0 and sec != current_sec:
            emit(current_sec, last_recv)
        current_sec, last_recv = sec, int(recv_ms)
        for state, raw in ((bid_state, bids_raw), (ask_state, asks_raw)):
            try:
                levels = json.loads(raw)
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            parsed: list[tuple[float, float]] = []
            for level in levels:
                try:
                    if isinstance(level, dict):
                        px = float(level.get("price", 0.0))
                        qty = float(level.get("quantity", level.get("qty", 0.0)))
                    else:
                        px, qty = float(level[0]), float(level[1])
                except (KeyError, IndexError, TypeError, ValueError):
                    continue
                if px <= 0:
                    continue
                if qty > 0:
                    parsed.append((px, qty))
                elif str(kind) != "snapshot" and not parsed:
                    state.pop(px, None)
            # Normalized Kraken update payloads are complete current sides when
            # non-empty (not price-level deltas). Replace that side atomically.
            if parsed:
                state.clear()
                state.update(parsed)
        # Bound stale far-away levels; normal futures books are much smaller.
        if len(bid_state) > 500:
            bid_state = dict(sorted(bid_state.items(), reverse=True)[:250])
        if len(ask_state) > 500:
            ask_state = dict(sorted(ask_state.items())[:250])
    emit(current_sec, last_recv)
    del raw_books
    book_df = pd.DataFrame(
        sampled, columns=["ts_ms", "recv_ms", "bids_json", "asks_json"]
    )
    trade_df = pd.DataFrame(trades, columns=["ts_ms", "price", "size", "side"])
    bn_df = pd.DataFrame(bn, columns=["ts_ms", "bids_json", "asks_json"])
    return book_df, trade_df, bn_df


def build_features(
    books: pd.DataFrame, trades: pd.DataFrame, bn: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    prev: dict[str, float] | None = None
    for row in books.itertuples(index=False):
        bids = parse_levels(row.bids_json, True)
        asks = parse_levels(row.asks_json, False)
        # The archive mixes zero-quantity BBO heartbeats, one-sided deltas and
        # full two-sided depth payloads. Research only on contemporaneous
        # two-sided rows; carrying a stale opposite side creates false jumps.
        if not bids or not asks:
            continue
        feat = static_book_features(bids, asks)
        if not feat:
            continue
        if feat["spread_bps"] > 100.0:
            continue
        feat["ts_ms"] = int(row.ts_ms)
        feat["recv_ms"] = int(row.recv_ms)
        feat["book_age_ms"] = max(0.0, float(row.ts_ms - row.recv_ms))
        feat["best_bid"] = bids[0][0]
        feat["best_ask"] = asks[0][0]
        if prev is None:
            feat.update(
                ofi_l1=0.0, depletion_l1=0.0, replenishment_l1=0.0, churn_l1=0.0
            )
        else:
            bq, aq = feat["bid_qty_l1"], feat["ask_qty_l1"]
            pbq, paq = prev["bid_qty_l1"], prev["ask_qty_l1"]
            bid_flow = (bq if feat["best_bid"] >= prev["best_bid"] else 0.0) - (
                pbq if feat["best_bid"] <= prev["best_bid"] else 0.0
            )
            ask_flow = (aq if feat["best_ask"] <= prev["best_ask"] else 0.0) - (
                paq if feat["best_ask"] >= prev["best_ask"] else 0.0
            )
            feat["ofi_l1"] = bid_flow - ask_flow
            feat["depletion_l1"] = max(0.0, pbq - bq) + max(0.0, paq - aq)
            feat["replenishment_l1"] = max(0.0, bq - pbq) + max(0.0, aq - paq)
            feat["churn_l1"] = abs(bq - pbq) + abs(aq - paq)
        prev = feat
        rows.append(feat)
    frame = pd.DataFrame(rows).sort_values("ts_ms").drop_duplicates("ts_ms")
    frame["dt"] = pd.to_datetime(frame["ts_ms"], unit="ms", utc=True)
    frame = frame.set_index("dt")

    if not trades.empty:
        t = trades.copy()
        t["dt"] = pd.to_datetime(t["ts_ms"], unit="ms", utc=True)
        t["signed_size"] = np.where(t["side"].str.lower().str.startswith("b"), t["size"], -t["size"])
        sec = t.set_index("dt")[["size", "signed_size"]].resample("1s").agg(
            {"size": ["sum", "count"], "signed_size": "sum"}
        )
        sec.columns = ["trade_volume", "trade_count", "signed_volume"]
        frame = frame.join(sec, how="left")
    for col in ("trade_volume", "trade_count", "signed_volume"):
        frame[col] = frame.get(col, 0.0).fillna(0.0)
    for window in (5, 30):
        volume = frame["trade_volume"].rolling(f"{window}s").sum()
        signed = frame["signed_volume"].rolling(f"{window}s").sum()
        frame[f"trade_imbalance_{window}s"] = (
            signed / volume.replace(0, np.nan)
        ).fillna(0.0)
    frame["trade_intensity_5s"] = frame["trade_count"].rolling("5s").sum() / 5.0
    frame["sweep_velocity"] = frame["trade_count"].rolling("1s").sum()
    ret = np.log(frame["mid"]).diff()
    frame["rv_5s_bps"] = np.sqrt(ret.pow(2).rolling("5s").sum().clip(lower=0)) * 1e4
    frame["rv_30s_bps"] = np.sqrt(ret.pow(2).rolling("30s").sum().clip(lower=0)) * 1e4
    frame["jump_30s_bps"] = ret.abs().rolling("30s").max() * 1e4

    bn_rows = []
    for row in bn.itertuples(index=False):
        bids = parse_levels(row.bids_json, True)
        asks = parse_levels(row.asks_json, False)
        if bids and asks and asks[0][0] > bids[0][0]:
            bn_rows.append((int(row.ts_ms), 0.5 * (bids[0][0] + asks[0][0])))
    bn_mid = pd.DataFrame(bn_rows, columns=["ts_ms", "binance_mid"])
    if not bn_mid.empty:
        bn_mid["dt"] = pd.to_datetime(bn_mid["ts_ms"], unit="ms", utc=True)
        frame = pd.merge_asof(
            frame.reset_index().sort_values("dt"),
            bn_mid[["dt", "binance_mid"]].sort_values("dt"),
            on="dt",
            direction="backward",
            tolerance=pd.Timedelta("2s"),
        ).set_index("dt")
        frame["binance_lead_1s_bps"] = np.log(frame["binance_mid"]).diff() * 1e4
        frame["ff_binance_basis_bps"] = (frame["mid"] / frame["binance_mid"] - 1.0) * 1e4
        frame["basis_change_5s_bps"] = frame["ff_binance_basis_bps"].diff(5)
    else:
        for col in ("binance_lead_1s_bps", "ff_binance_basis_bps", "basis_change_5s_bps"):
            frame[col] = np.nan
    for horizon in HORIZONS:
        future_index = frame.index + pd.Timedelta(seconds=horizon)
        future_mid = frame["mid"].reindex(future_index).to_numpy(dtype=float)
        frame[f"future_return_{horizon}s_bps"] = np.log(
            future_mid / frame["mid"].to_numpy(dtype=float)
        ) * 1e4
    frame["day"] = frame.index.strftime("%Y-%m-%d")
    return frame.replace([np.inf, -np.inf], np.nan)


def fit_models(frame: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    usable = frame.dropna(subset=FEATURES + ["future_return_5s_bps"]).copy()
    days = sorted(usable["day"].unique())
    if len(days) < 4:
        raise RuntimeError(f"need >=4 days for walk-forward, got {days}")
    folds = []
    coef_rows = []
    for index in range(2, len(days)):
        train = usable[usable["day"].isin(days[:index])]
        test = usable[usable["day"] == days[index]]
        toxic_cut = float(train["future_return_5s_bps"].abs().quantile(0.75))
        y_train = (train["future_return_5s_bps"].abs() > toxic_cut).astype(int)
        y_test = (test["future_return_5s_bps"].abs() > toxic_cut).astype(int)
        if len(train) < 500 or len(test) < 100 or y_test.nunique() < 2:
            continue
        x_train, x_test = train[FEATURES], test[FEATURES]
        y_train_r, y_test_r = train["future_return_5s_bps"], test["future_return_5s_bps"]
        logit = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.25, max_iter=1000, class_weight="balanced")
        )
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        logit.fit(x_train, y_train)
        ridge.fit(x_train, y_train_r)
        probability = logit.predict_proba(x_test)[:, 1]
        pred_r = ridge.predict(x_test)
        fold = {
            "test_day": days[index],
            "n_train": len(train),
            "n_test": len(test),
            "auc": roc_auc_score(y_test, probability) if y_test.nunique() > 1 else None,
            "brier": brier_score_loss(y_test, probability),
            "toxic_cut_bps": toxic_cut,
            "r2": r2_score(y_test_r, pred_r),
            "rmse_bps": math.sqrt(mean_squared_error(y_test_r, pred_r)),
        }
        folds.append(fold)
        coef = logit.named_steps["logisticregression"].coef_[0]
        coef_rows.append(dict(zip(FEATURES, coef)))

    holdout_days = days[-2:]
    train = usable[~usable["day"].isin(holdout_days)]
    holdout = usable[usable["day"].isin(holdout_days)]
    toxic_cut = float(train["future_return_5s_bps"].abs().quantile(0.75))
    scaler = StandardScaler().fit(train[FEATURES])
    x_train = scaler.transform(train[FEATURES])
    x_hold = scaler.transform(holdout[FEATURES])
    y_train = (train["future_return_5s_bps"].abs() > toxic_cut).astype(int)
    y_hold = (holdout["future_return_5s_bps"].abs() > toxic_cut).astype(int)
    final = LogisticRegression(C=0.25, max_iter=1000, class_weight="balanced").fit(
        x_train, y_train
    )
    signed_ridge = Ridge(alpha=10.0).fit(x_train, train["future_return_5s_bps"])
    probability = final.predict_proba(x_hold)[:, 1]
    tree_metrics: dict[str, Any] = {"status": "skipped", "reason": "sample too small"}
    if len(train) >= 10_000 and y_train.nunique() > 1 and y_hold.nunique() > 1:
        tree = HistGradientBoostingClassifier(
            max_depth=3, max_iter=120, learning_rate=0.05, l2_regularization=5.0
        ).fit(x_train, y_train)
        tree_p = tree.predict_proba(x_hold)[:, 1]
        imp = permutation_importance(
            tree, x_hold, y_hold, scoring="roc_auc", n_repeats=3, random_state=42
        )
        tree_metrics = {
            "status": "ok",
            "auc": roc_auc_score(y_hold, tree_p),
            "brier": brier_score_loss(y_hold, tree_p),
            "importance": sorted(
                zip(FEATURES, imp.importances_mean), key=lambda x: abs(x[1]), reverse=True
            )[:12],
        }
    frac_pos, mean_pred = calibration_curve(y_hold, probability, n_bins=10, strategy="quantile")
    ranking = sorted(
        zip(FEATURES, final.coef_[0]), key=lambda x: abs(x[1]), reverse=True
    )
    stability = {}
    for name in FEATURES:
        signs = [np.sign(row[name]) for row in coef_rows if name in row]
        stability[name] = float(abs(sum(signs)) / len(signs)) if signs else 0.0
    metrics = {
        "n_rows": len(usable),
        "days": days,
        "holdout_days": holdout_days,
        "walk_forward_folds": folds,
        "walk_forward_mean": {
            key: float(np.nanmean([f[key] for f in folds if f[key] is not None]))
            for key in ("auc", "brier", "r2", "rmse_bps")
        },
        "holdout": {
            "n": len(holdout),
            "toxic_cut_bps": toxic_cut,
            "auc": roc_auc_score(y_hold, probability) if y_hold.nunique() > 1 else None,
            "brier": brier_score_loss(y_hold, probability),
            "calibration": [
                {"mean_probability": float(p), "observed_rate": float(y)}
                for p, y in zip(mean_pred, frac_pos)
            ],
        },
        "tree": tree_metrics,
        "feature_ranking": [
            {"feature": name, "coefficient": float(value), "sign_stability": stability[name]}
            for name, value in ranking
        ],
    }
    runtime = {
        "target": "future_return_5s_bps_ridge",
        "features": FEATURES,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coefficients": signed_ridge.coef_.tolist(),
        "intercept": float(signed_ridge.intercept_),
        "trained_through": max(train["day"]),
        "holdout_days": holdout_days,
    }
    return metrics, runtime


@dataclass
class QuoteState:
    px: float = 0.0
    queue: float = 0.0


def simulate(
    frame: pd.DataFrame,
    trades: pd.DataFrame,
    runtime: dict[str, Any],
    *,
    fee_bps: float = 2.0,
) -> list[dict[str, Any]]:
    from kraken_mm.strategy.orderflow_toxicity import LinearToxicityModel

    model = LinearToxicityModel(
        features=runtime["features"],
        mean=runtime["mean"],
        scale=runtime["scale"],
        coefficients=runtime["coefficients"],
        intercept=runtime["intercept"],
    )
    holdout = frame[frame["day"].isin(runtime["holdout_days"])].copy()
    trades_h = trades[
        (trades["ts_ms"] >= holdout["ts_ms"].min())
        & (trades["ts_ms"] <= holdout["ts_ms"].max() + 60_000)
    ].copy()
    trade_by_sec = {
        int(sec): group for sec, group in trades_h.groupby((trades_h["ts_ms"] // 1000) * 1000)
    }
    out = []
    for policy in ("A_baseline_join_as", "B_existing_toxicity", "C_causal_model", "D_model_inventory"):
        pos = cash = fees = 0.0
        bid_q, ask_q = QuoteState(), QuoteState()
        fills: list[dict[str, Any]] = []
        quotes = active_quotes = 0
        for row in holdout.itertuples(index=False):
            quotes += 1
            features = {name: float(getattr(row, name)) for name in FEATURES}
            score = model.score(features)
            probability = 1.0 / (1.0 + math.exp(-abs(score)))
            withdraw_bid = withdraw_ask = False
            widen = 0.0
            if policy == "B_existing_toxicity":
                heuristic = abs(features["trade_imbalance_5s"]) + features["rv_5s_bps"] / 5.0
                widen = 2.0 if heuristic > 1.0 else 0.0
                withdraw_bid = heuristic > 1.5 and features["trade_imbalance_5s"] < 0
                withdraw_ask = heuristic > 1.5 and features["trade_imbalance_5s"] > 0
            elif policy.startswith(("C_", "D_")):
                widen = max(0.0, probability - 0.60) * 10.0
                withdraw_bid = probability >= 0.75 and score < 0
                withdraw_ask = probability >= 0.75 and score > 0
            clip = 0.004
            if policy == "D_model_inventory" and abs(pos) >= 2 * clip:
                if pos > 0:
                    withdraw_bid = True
                else:
                    withdraw_ask = True
                widen += min(3.0, abs(pos) / clip)
            mid = float(row.mid)
            bid = math.floor((float(row.best_bid) * (1 - widen * 1e-4)) * 10) / 10
            ask = math.ceil((float(row.best_ask) * (1 + widen * 1e-4)) * 10) / 10
            if not withdraw_bid:
                active_quotes += 1
                if bid_q.px != bid:
                    bid_q = QuoteState(bid, max(0.0, float(row.bid_qty_l1)) * 0.5)
            else:
                bid_q = QuoteState()
            if not withdraw_ask:
                active_quotes += 1
                if ask_q.px != ask:
                    ask_q = QuoteState(ask, max(0.0, float(row.ask_qty_l1)) * 0.5)
            else:
                ask_q = QuoteState()
            for trade in trade_by_sec.get(int(row.ts_ms), pd.DataFrame()).itertuples(index=False):
                side = str(trade.side).lower()
                size = float(trade.size)
                if side.startswith("s") and bid_q.px > 0 and float(trade.price) <= bid_q.px:
                    bid_q.queue -= size
                    if bid_q.queue <= 0:
                        fill = min(clip, max(size, 0.0))
                        fee = fill * bid_q.px * fee_bps * 1e-4
                        pos += fill
                        cash -= fill * bid_q.px + fee
                        fees += fee
                        fills.append({"ts_ms": int(row.ts_ms), "side": "buy", "px": bid_q.px})
                        bid_q = QuoteState()
                elif side.startswith("b") and ask_q.px > 0 and float(trade.price) >= ask_q.px:
                    ask_q.queue -= size
                    if ask_q.queue <= 0:
                        fill = min(clip, max(size, 0.0))
                        fee = fill * ask_q.px * fee_bps * 1e-4
                        pos -= fill
                        cash += fill * ask_q.px - fee
                        fees += fee
                        fills.append({"ts_ms": int(row.ts_ms), "side": "sell", "px": ask_q.px})
                        ask_q = QuoteState()
        final_mid = float(holdout["mid"].iloc[-1])
        markouts = {5: [], 60: []}
        mids_ts, mids = holdout["ts_ms"].to_numpy(), holdout["mid"].to_numpy()
        for fill in fills:
            sign = 1.0 if fill["side"] == "buy" else -1.0
            for horizon in markouts:
                index = np.searchsorted(mids_ts, fill["ts_ms"] + horizon * 1000)
                if index < len(mids):
                    markouts[horizon].append(sign * (mids[index] - fill["px"]) / fill["px"] * 1e4)
        out.append(
            {
                "policy": policy,
                "fee_pnl_usd": cash + pos * final_mid,
                "fees_usd": fees,
                "fills": len(fills),
                "coverage": active_quotes / max(1, 2 * quotes),
                "markout_5s_bps": float(np.mean(markouts[5])) if markouts[5] else None,
                "markout_60s_bps": float(np.mean(markouts[60])) if markouts[60] else None,
                "ending_inventory_eth": pos,
                "fill_assumption": "trade-through plus 50% displayed L1 queue ahead; 0.004 ETH clip",
            }
        )
    return out


def plot(metrics: dict, sims: list[dict], path: Path) -> None:
    ranking = metrics["feature_ranking"][:12]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    axes[0, 0].barh(
        [x["feature"] for x in reversed(ranking)],
        [x["coefficient"] for x in reversed(ranking)],
    )
    axes[0, 0].set_title("Regularized logit coefficients (standardized)")
    folds = metrics["walk_forward_folds"]
    axes[0, 1].plot([x["test_day"] for x in folds], [x["auc"] for x in folds], marker="o")
    axes[0, 1].axhline(0.5, color="grey", linestyle="--")
    axes[0, 1].tick_params(axis="x", rotation=35)
    axes[0, 1].set_title("Walk-forward high-move toxicity AUC")
    cal = metrics["holdout"]["calibration"]
    axes[1, 0].plot([x["mean_probability"] for x in cal], [x["observed_rate"] for x in cal], marker="o")
    axes[1, 0].plot([0, 1], [0, 1], color="grey", linestyle="--")
    axes[1, 0].set_title("Holdout calibration")
    axes[1, 1].bar([x["policy"][0] for x in sims], [x["fee_pnl_usd"] for x in sims])
    axes[1, 1].set_title("Conservative same-tape fee PnL (A- D)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_report(payload: dict, path: Path) -> None:
    meta, model, sims = payload["coverage"], payload["models"], payload["simulation"]
    ranking = model["feature_ranking"]
    useful = [x for x in ranking if x["sign_stability"] >= 0.6][:8]
    weak = [x["feature"] for x in ranking if x["sign_stability"] < 0.6]
    best = max(sims, key=lambda x: x["fee_pnl_usd"])
    enough_fills = sum(int(x["fills"]) for x in sims) >= 40
    lines = [
        "# Kraken ETH causal order-flow / toxicity research",
        "",
        f"Run: `{payload['run_utc']}`. Research and shadow only; ETH live and BTC were untouched.",
        "",
        "## Data coverage",
        "",
        f"- Kraken FF L2: `{meta['start']}` -> `{meta['end']}`, {meta['book_seconds']:,} one-second snapshots "
        f"from {meta['raw_book_events']:,} archived events; trades={meta['trades']:,}.",
        f"- Binance ETHUSDT overlap: {meta['binance_seconds']:,} one-second snapshots.",
        "- PF_ETHUSD: no historical L2 in `kraken_eu`; only current public REST book/recent trades. "
        "PF<->FF basis and PF model transfer are therefore not identified on this sample.",
        "- Archived FF depth contains full snapshots, but sparse trades limit fill/markout power. "
        "All timestamps use receive time and features are lagged/as-of only.",
        "",
        "## Walk-forward results",
        "",
        f"- Mean AUC={model['walk_forward_mean']['auc']:.4f}, Brier={model['walk_forward_mean']['brier']:.4f}, "
        f"R2={model['walk_forward_mean']['r2']:.4f}, RMSE={model['walk_forward_mean']['rmse_bps']:.3f} bps.",
        f"- Final two-day holdout AUC={model['holdout']['auc']:.4f}, "
        f"Brier={model['holdout']['brier']:.4f}, n={model['holdout']['n']:,}.",
        f"- Tree model: `{model['tree']['status']}`"
        + (f", AUC={model['tree'].get('auc'):.4f}" if model["tree"]["status"] == "ok" else "")
        + ".",
        "",
        "Stable ranked features: "
        + ", ".join(f"`{x['feature']}` ({x['coefficient']:+.3f})" for x in useful)
        + ".",
        "",
        "Killed/weak (coefficient sign stability <60% across folds): "
        + ", ".join(f"`{x}`" for x in weak)
        + ".",
        "",
        "## Same-tape policy simulation",
        "",
        "| policy | fee PnL USD | fills | coverage | 5s markout bps | 60s markout bps |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in sims:
        lines.append(
            f"| {row['policy']} | {row['fee_pnl_usd']:.4f} | {row['fills']} | "
            f"{row['coverage']:.3f} | {row['markout_5s_bps']} | {row['markout_60s_bps']} |"
        )
    lines += [
        "",
        (
            f"Best on this tape: `{best['policy']}`."
            if enough_fills
            else "No policy winner: only one conservative fill occurred across all arms."
        )
        + " This is not enough for paper application unless it improves adverse markout and "
        "net fee PnL with adequate fills across both holdout days.",
        "",
        "## Runtime recommendation",
        "",
        "- Run `shadow_orderflow.py` with `KRAKEN_MM_ORDERFLOW_SHADOW=1` to collect PF+FF full depth. "
        "The collector has no order-entry imports and refuses live flags.",
        "- Keep `KRAKEN_MM_ORDERFLOW_APPLY_PAPER=0` until PF has multiple days and at least 200 "
        "conservative simulated fills with stable AUC >0.55 and improved 5s/60s markout.",
        "- Do not enable live. The portable JSON model predicts signed 5s return and should initially log "
        "widen/side-withdraw decisions only.",
        "",
        "## Artifacts",
        "",
        "- `research/out/eth_orderflow_toxicity_summary.json`",
        "- `research/out/eth_orderflow_toxicity.png`",
        "- `research/out/eth_orderflow_runtime_model.json`",
        "- `strategy/orderflow_toxicity.py`",
        "- `shadow_orderflow.py`",
    ]
    path.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=0, help="latest N days; 0=all")
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    c = client()
    raw_count = c.execute(
        "SELECT count() FROM kraken_eu.book_snapshots WHERE symbol=%(s)s", {"s": SYMBOL}
    )[0][0]
    books, trades, bn = load_tape(c, day_limit=max(0, args.days))
    frame = build_features(books, trades, bn)
    metrics, runtime = fit_models(frame)
    sims = simulate(frame, trades, runtime)
    coverage = {
        "symbol": SYMBOL,
        "start": datetime.fromtimestamp(frame["ts_ms"].min() / 1000, timezone.utc).isoformat(),
        "end": datetime.fromtimestamp(frame["ts_ms"].max() / 1000, timezone.utc).isoformat(),
        "raw_book_events": int(raw_count),
        "book_seconds": len(books),
        "feature_rows": len(frame),
        "trades": len(trades),
        "binance_seconds": len(bn),
        "pf_historical_l2": False,
    }
    payload = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "coverage": coverage,
        "models": metrics,
        "simulation": sims,
        "runtime_model": runtime,
        "leakage_controls": [
            "features use current/past snapshots and backward as-of Binance joins",
            "future labels created only after feature construction",
            "day-ordered expanding walk-forward folds",
            "final metrics use last two unseen days",
        ],
    }
    summary = OUT / "eth_orderflow_toxicity_summary.json"
    model_path = OUT / "eth_orderflow_runtime_model.json"
    summary.write_text(json.dumps(payload, indent=2, allow_nan=False))
    model_path.write_text(json.dumps({"runtime_model": runtime}, indent=2))
    plot(metrics, sims, OUT / "eth_orderflow_toxicity.png")
    write_report(payload, OUT / "ETH_ORDERFLOW_TOXICITY.md")
    print(json.dumps({"coverage": coverage, "mean": metrics["walk_forward_mean"], "holdout": metrics["holdout"], "simulation": sims}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
