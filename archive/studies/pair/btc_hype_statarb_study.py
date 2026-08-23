"""Fixed, causal BTC/HYPE residual-arbitrage study using frozen Binance VWAP bars.

By default ``main`` asks the frozen loader to revalidate cached objects online.
``--no-acquire`` is an explicit offline, fail-closed mode. Its importable
calculation functions are intentionally pure.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from momentum_portfolio.binance_frozen_data import ASSETS, load_frozen_market_data

BAR_SECONDS = 300
BARS_PER_DAY = 288
LOOKBACK_BARS = 14 * BARS_PER_DAY
MAX_HOLD_BARS = 7 * BARS_PER_DAY
FEE_BPS = 20.0
RETURN_CLIP = 0.01
MONTHS = ("April", "May", "June", "July")
UNIX_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """One fully specified model; these settings are never selected in-sample."""

    name: str
    description: str
    beta_method: str
    direction: str
    lookback_bars: int = LOOKBACK_BARS
    entry_z: float = 2.0
    exit_z: float = 0.5
    stop_z: float = 4.0
    max_hold_bars: int = MAX_HOLD_BARS


MODELS = (
    ModelSpec("ols_mean_reversion", "14-day rolling OLS log-price residual mean reversion",
              "ols_log_price", "mean_reversion"),
    ModelSpec("clipped_return_mean_reversion", "14-day clipped-return hedge residual mean reversion",
              "clipped_return", "mean_reversion"),
    ModelSpec("ols_momentum_control", "14-day rolling OLS log-price residual momentum-direction control",
              "ols_log_price", "momentum"),
)


def _as_prices(values: Sequence[float], name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or not array.size or not np.all(np.isfinite(array)) or np.any(array <= 0):
        raise ValueError(f"{name} must be a non-empty vector of finite positive prices")
    return array


def _as_utc_unix_seconds(timestamps: Sequence[int | datetime]) -> np.ndarray:
    """Normalize one homogeneous timestamp vector to integral UTC Unix seconds."""
    try:
        raw_values = np.asarray(timestamps)
    except (TypeError, ValueError) as error:
        raise ValueError("timestamps must be a one-dimensional homogeneous vector") from error
    if np.issubdtype(raw_values.dtype, np.datetime64):
        raise ValueError("timestamps must be integer Unix seconds or timezone-aware datetimes")
    values = raw_values.astype(object, copy=False)
    if values.ndim != 1 or not values.size:
        raise ValueError("timestamps must be a non-empty one-dimensional vector")
    items = values.tolist()
    if all(isinstance(value, datetime) for value in items):
        seconds: list[int] = []
        for value in items:
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError("datetime timestamps must be timezone-aware")
            utc_value = value.astimezone(timezone.utc)
            if utc_value.microsecond:
                raise ValueError("datetime timestamps must fall on whole Unix seconds")
            delta = utc_value - UNIX_EPOCH
            seconds.append(delta.days * 86_400 + delta.seconds)
        ts = np.asarray(seconds, dtype=np.int64)
    elif all(isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)) for value in items):
        try:
            ts = np.asarray(items, dtype=np.int64)
        except (OverflowError, TypeError, ValueError) as error:
            raise ValueError("integer timestamps must fit in signed Unix seconds") from error
    else:
        raise ValueError("timestamps must be all integer Unix seconds or all timezone-aware datetimes")
    if np.any(ts[1:] <= ts[:-1]):
        raise ValueError("timestamps must be strictly increasing")
    return ts


def _validate_inputs(timestamps: Sequence[int | datetime], btc_close: Sequence[float], hype_close: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts = _as_utc_unix_seconds(timestamps)
    btc, hype = _as_prices(btc_close, "btc_close"), _as_prices(hype_close, "hype_close")
    if ts.size != btc.size or btc.size != hype.size:
        raise ValueError("timestamps, BTC prices, and HYPE prices must be equal-length vectors")
    return ts, btc, hype


def gross_neutral_weights(beta: float, side: int) -> dict[str, float]:
    """Gross-normalized BTC/HYPE weights; side +1 is long residual."""
    if side not in (-1, 1):
        raise ValueError("side must be +1 (long residual) or -1 (short residual)")
    if not np.isfinite(beta):
        raise ValueError("beta must be finite")
    scale = 1.0 / (1.0 + abs(float(beta)))
    return {"BTC": -side * float(beta) * scale, "HYPE": side * scale}


def _ols_beta_and_z(log_btc: np.ndarray, log_hype: np.ndarray, index: int, lookback: int) -> tuple[float, float, float]:
    """Strict-prior OLS estimate and standardized last prior residual for signal i."""
    x, y = log_btc[index - lookback:index], log_hype[index - lookback:index]
    x_mean, y_mean = float(np.mean(x)), float(np.mean(y))
    centered_x = x - x_mean
    denominator = float(np.dot(centered_x, centered_x))
    if denominator <= np.finfo(float).eps:
        return np.nan, np.nan, np.nan
    beta = float(np.dot(centered_x, y - y_mean) / denominator)
    history = y - ((y_mean - beta * x_mean) + beta * x)
    sigma = float(np.std(history, ddof=1))
    if not np.isfinite(sigma) or sigma <= np.finfo(float).eps:
        return beta, np.nan, np.nan
    residual = float(history[-1])
    return beta, residual, residual / sigma


def _clipped_return_beta_and_z(log_btc: np.ndarray, log_hype: np.ndarray, index: int, lookback: int) -> tuple[float, float, float]:
    """Strict-prior fixed-winsorized-return beta and level-residual z-score."""
    btc_returns = np.diff(log_btc[index - lookback - 1:index])
    hype_returns = np.diff(log_hype[index - lookback - 1:index])
    x_return = np.clip(btc_returns, -RETURN_CLIP, RETURN_CLIP)
    y_return = np.clip(hype_returns, -RETURN_CLIP, RETURN_CLIP)
    centered_x = x_return - float(np.mean(x_return))
    denominator = float(np.dot(centered_x, centered_x))
    if denominator <= np.finfo(float).eps:
        return np.nan, np.nan, np.nan
    beta = float(np.dot(centered_x, y_return - float(np.mean(y_return))) / denominator)
    x, y = log_btc[index - lookback:index], log_hype[index - lookback:index]
    alpha = float(np.mean(y - beta * x))
    history = y - (alpha + beta * x)
    sigma = float(np.std(history, ddof=1))
    if not np.isfinite(sigma) or sigma <= np.finfo(float).eps:
        return beta, np.nan, np.nan
    residual = float(history[-1])
    return beta, residual, residual / sigma


def rolling_signals(model: ModelSpec, timestamps: Sequence[int | datetime], btc_close: Sequence[float], hype_close: Sequence[float]) -> list[dict[str, Any]]:
    """Form signals at i solely from bars strictly before i.

    Changing bar i cannot change beta, residual, or z-score at i. The model
    scores the last standardized residual known before that close; an order, if
    any, fills at VWAP of i+1.
    """
    ts, btc, hype = _validate_inputs(timestamps, btc_close, hype_close)
    if model.lookback_bars < 2:
        raise ValueError("lookback_bars must be at least two")
    log_btc, log_hype = np.log(btc), np.log(hype)
    first_ready = model.lookback_bars + (1 if model.beta_method == "clipped_return" else 0)
    result: list[dict[str, Any]] = []
    for index in range(ts.size):
        record: dict[str, Any] = {"signal_index": int(index), "timestamp": int(ts[index]), "ready": False,
                                  "beta": None, "residual": None, "z_score": None}
        if index >= first_ready:
            if model.beta_method == "ols_log_price":
                beta, residual, z_score = _ols_beta_and_z(log_btc, log_hype, index, model.lookback_bars)
            elif model.beta_method == "clipped_return":
                beta, residual, z_score = _clipped_return_beta_and_z(log_btc, log_hype, index, model.lookback_bars)
            else:
                raise ValueError(f"unsupported beta method: {model.beta_method}")
            if np.isfinite(beta) and np.isfinite(residual) and np.isfinite(z_score):
                record.update(beta=float(beta), residual=float(residual), z_score=float(z_score), ready=True)
        result.append(record)
    return result


def _entry_side(model: ModelSpec, z_score: float) -> int | None:
    if abs(z_score) < model.entry_z:
        return None
    if model.direction == "mean_reversion":
        return -1 if z_score > 0 else 1
    if model.direction == "momentum":
        return 1 if z_score > 0 else -1
    raise ValueError(f"unsupported direction: {model.direction}")


def _maximum_drawdown(equity_curve: Sequence[float]) -> float:
    values = np.asarray(equity_curve, dtype=float)
    if not values.size:
        return 0.0
    return float(np.min(values / np.maximum.accumulate(values) - 1.0))


def _empty_result(reason: str) -> dict[str, Any]:
    return {"status": "rejected", "reason": reason, "gross_return": None, "net_return": None,
            "total_cost": None, "turnover": None, "trade_count": 0, "max_drawdown": None, "trades": []}


def run_backtest(model: ModelSpec, timestamps: Sequence[int | datetime], btc_vwap: Sequence[float], hype_vwap: Sequence[float], *, start_index: int, end_index: int, fee_bps: float = FEE_BPS) -> dict[str, Any]:
    """Run one independent fold using next-bar VWAP fills and four-leg costs."""
    ts, btc, hype = _validate_inputs(timestamps, btc_vwap, hype_vwap)
    if not 0 <= start_index < end_index <= ts.size:
        raise ValueError("start_index and end_index must be valid exclusive bounds")
    if fee_bps < 0:
        raise ValueError("fee_bps must be non-negative")
    minimum_start = model.lookback_bars + (1 if model.beta_method == "clipped_return" else 0)
    if start_index < minimum_start:
        return _empty_result(f"insufficient warmup: needs {minimum_start} strictly-prior bars before fold start")
    if end_index - start_index < 2:
        return _empty_result("fold has no signal bar followed by an executable VWAP fill")

    signals, fee_rate = rolling_signals(model, ts, btc, hype), fee_bps / 10_000.0
    net_equity = gross_equity = 1.0
    net_curve, gross_curve = [1.0], [1.0]
    trades: list[dict[str, Any]] = []
    turnover = total_cost = 0.0
    position: dict[str, Any] | None = None

    def close_position(exit_signal_index: int | None, exit_fill_index: int, reason: str) -> None:
        nonlocal position, net_equity, gross_equity, turnover, total_cost
        assert position is not None
        weights = position["weights"]
        gross_return = float(weights["BTC"] * (btc[exit_fill_index] / position["entry_btc_vwap"] - 1.0)
                             + weights["HYPE"] * (hype[exit_fill_index] / position["entry_hype_vwap"] - 1.0))
        entry_cost = exit_cost = fee_rate
        cost, net_return = entry_cost + exit_cost, gross_return - entry_cost - exit_cost
        gross_equity *= 1.0 + gross_return
        net_equity *= 1.0 + net_return
        total_cost += cost
        turnover += 2.0
        trades.append({
            "side": int(position["side"]), "beta": float(position["beta"]), "weights": dict(weights),
            "entry_signal_index": int(position["entry_signal_index"]),
            "entry_signal_timestamp": int(position["entry_signal_timestamp"]),
            "entry_fill_index": int(position["entry_fill_index"]),
            "entry_fill_timestamp": int(position["entry_fill_timestamp"]),
            "entry_btc_vwap": float(position["entry_btc_vwap"]), "entry_hype_vwap": float(position["entry_hype_vwap"]),
            "entry_z_score": float(position["entry_z_score"]),
            "exit_signal_index": None if exit_signal_index is None else int(exit_signal_index),
            "exit_fill_index": int(exit_fill_index), "exit_fill_timestamp": int(ts[exit_fill_index]),
            "exit_btc_vwap": float(btc[exit_fill_index]), "exit_hype_vwap": float(hype[exit_fill_index]),
            "exit_reason": reason, "gross_return": gross_return, "entry_cost": entry_cost,
            "exit_cost": exit_cost, "cost": cost, "net_return": net_return, "turnover": 2.0,
        })
        net_curve.append(net_equity)
        gross_curve.append(gross_equity)
        position = None

    # Last fold bar is reserved for terminal liquidation. Every ordinary fill is
    # exactly one five-minute VWAP after the close-known signal.
    for signal_index in range(start_index, end_index - 1):
        signal = signals[signal_index]
        if position is not None:
            weights = position["weights"]
            marked_gross = (weights["BTC"] * (btc[signal_index] / position["entry_btc_vwap"] - 1.0)
                            + weights["HYPE"] * (hype[signal_index] / position["entry_hype_vwap"] - 1.0))
            net_curve.append(net_equity * (1.0 + marked_gross - fee_rate))
            gross_curve.append(gross_equity * (1.0 + marked_gross))
            held_to_next_fill = signal_index + 1 - position["entry_fill_index"]
            if signal["ready"] and abs(float(signal["z_score"])) >= model.stop_z:
                close_position(signal_index, signal_index + 1, "stop_z")
            elif signal["ready"] and abs(float(signal["z_score"])) <= model.exit_z:
                close_position(signal_index, signal_index + 1, "exit_z")
            elif held_to_next_fill >= model.max_hold_bars:
                close_position(signal_index, signal_index + 1, "max_hold")
        elif signal["ready"]:
            side = _entry_side(model, float(signal["z_score"]))
            if side is not None:
                fill_index = signal_index + 1
                position = {"side": side, "beta": float(signal["beta"]),
                            "weights": gross_neutral_weights(float(signal["beta"]), side),
                            "entry_signal_index": signal_index, "entry_signal_timestamp": int(ts[signal_index]),
                            "entry_fill_index": fill_index, "entry_fill_timestamp": int(ts[fill_index]),
                            "entry_btc_vwap": float(btc[fill_index]), "entry_hype_vwap": float(hype[fill_index]),
                            "entry_z_score": float(signal["z_score"])}
                net_curve.append(net_equity * (1.0 - fee_rate))
                gross_curve.append(gross_equity)
    if position is not None:
        close_position(None, end_index - 1, "terminal_liquidation")

    return {"status": "ok", "reason": None, "gross_return": gross_equity - 1.0,
            "net_return": net_equity - 1.0, "total_cost": total_cost, "turnover": turnover,
            "trade_count": len(trades), "max_drawdown": _maximum_drawdown(net_curve),
            "gross_max_drawdown": _maximum_drawdown(gross_curve), "trades": trades}


def fixed_month_folds(timestamps: Sequence[int | datetime]) -> dict[str, tuple[int, int]]:
    """UTC April--July calendar folds, end-exclusive, with no overlap."""
    ts = _as_utc_unix_seconds(timestamps)
    year = datetime.fromtimestamp(int(ts[0]), tz=timezone.utc).year
    folds: dict[str, tuple[int, int]] = {}
    for number, name in enumerate(MONTHS, start=4):
        start_timestamp = int(datetime(year, number, 1, tzinfo=timezone.utc).timestamp())
        next_timestamp = int(datetime(year, number + 1, 1, tzinfo=timezone.utc).timestamp())
        start, end = int(np.searchsorted(ts, start_timestamp)), int(np.searchsorted(ts, next_timestamp))
        if start == end:
            raise ValueError(f"frozen data has no bars for required {name} fold")
        folds[name] = (start, end)
    return folds


def _fold_metrics(model: ModelSpec, timestamps: np.ndarray, btc: np.ndarray, hype: np.ndarray) -> dict[str, dict[str, Any]]:
    bounds = fixed_month_folds(timestamps)
    april_start, april_end = bounds["April"]
    metrics: dict[str, dict[str, Any]] = {
        "April": {"role": "warmup_only", "start_index": april_start, "end_index": april_end,
                  "bar_count": april_end - april_start, "status": "not_traded",
                  "reason": "April is chronological warmup; no April performance is evaluated."}
    }
    for name in ("May", "June", "July"):
        start, end = bounds[name]
        result = run_backtest(model, timestamps, btc, hype, start_index=start, end_index=end)
        result.update(role="selection_free_diagnostic" if name == "May" else "independent_holdout",
                      start_index=start, end_index=end, bar_count=end - start)
        metrics[name] = result
    return metrics


def evaluate_fixed_folds(timestamps: Sequence[int | datetime], btc_vwap: Sequence[float], hype_vwap: Sequence[float], models: Sequence[ModelSpec] = MODELS) -> dict[str, dict[str, dict[str, Any]]]:
    """Evaluate every supplied fixed model; deliberately returns no selected model."""
    ts, btc, hype = _validate_inputs(timestamps, btc_vwap, hype_vwap)
    return {model.name: _fold_metrics(model, ts, btc, hype) for model in models}


def _serializable_provenance(provenance: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(dict(provenance), default=str))


def build_study(data: Any) -> dict[str, Any]:
    """Build the complete pre-specified BTC/HYPE study from FrozenMarketData."""
    timestamps = np.asarray(data.close_timestamps, dtype=np.int64)
    btc = np.asarray(data.price[:, ASSETS.index("BTC")], dtype=float)
    hype = np.asarray(data.price[:, ASSETS.index("HYPE")], dtype=float)
    all_folds = evaluate_fixed_folds(timestamps, btc, hype)
    models, rankings = [], []
    for model in MODELS:
        folds = all_folds[model.name]
        june, july = folds["June"]["net_return"], folds["July"]["net_return"]
        combined = None if june is None or july is None else (1.0 + june) * (1.0 + july) - 1.0
        models.append({"specification": asdict(model), "folds": folds})
        rankings.append({"model": model.name, "june_july_net_return": combined})
    rankings.sort(key=lambda row: (row["june_july_net_return"] is None, -(row["june_july_net_return"] or 0.0), row["model"]))
    for rank, row in enumerate(rankings, start=1):
        row["rank"] = rank
    return {
        "study": "BTC/HYPE fixed three-model statistical-arbitrage comparison",
        "data": {"venue": "Binance", "source": "Verified Binance Vision aggTrades archives rebuilt as aligned five-minute VWAP bars",
                 "symbols": ["BTCUSDT", "HYPEUSDT"], "assets_used": ["BTC", "HYPE"], "bar_minutes": 5,
                 "provenance": _serializable_provenance(data.provenance),
                 "exploratory_caveat": "April--July data had already been accessed in earlier work; this is exploratory analysis, not an untouched out-of-sample claim.",
                 "funding_limitation": "The aggTrades source supplies no funding observations. Funding is not assumed, estimated, or included in any return."},
        "execution": {"signal": "strictly-prior residual z-score at close; no bar i input is used by signal i",
                      "fill": "next five-minute aligned VWAP", "gross_normalization": "abs(BTC weight) + abs(HYPE weight) = 1",
                      "legs_per_round_trip": 4, "fee_bps_per_leg": FEE_BPS,
                      "round_trip_cost_fraction_of_gross": 2.0 * FEE_BPS / 10_000.0, "terminal_liquidation": True},
        "fold_bounds": {name: {"start_index": pair[0], "end_index": pair[1]} for name, pair in fixed_month_folds(timestamps).items()},
        "models": models,
        "ranked_comparison": {"basis": "June plus July compounded net return only",
                              "selection_statement": "This rank is descriptive only. It makes no selection, promotion, or deployment claim.", "rows": rankings},
    }


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2%}"


def render_markdown(study: Mapping[str, Any]) -> str:
    """Render all fixed models and folds, without claiming a selected model."""
    data = study["data"]
    lines = ["# BTC/HYPE Fixed Statistical-Arbitrage Comparison", "", "## Scope and data status", "",
             f"- **Venue/source:** {data['venue']}; {data['source']}.",
             "- **Instruments:** BTCUSDT and HYPEUSDT only; no portfolio construction or market making is evaluated.",
             f"- **Exploratory-data caveat:** {data['exploratory_caveat']}",
             f"- **Funding limitation:** {data['funding_limitation']}", "", "## Fixed protocol", "",
             "All models use a 14-day lookback, $|z| \\ge 2.0$ entry, $|z| \\le 0.5$ convergence exit, $|z| \\ge 4.0$ stop, and a seven-day maximum hold. "
             "Beta, residual, and z-score at signal bar $i$ are calculated only from bars before $i$. The order fills at the following aligned five-minute VWAP. "
             "A long residual is +HYPE and -beta BTC; a short residual is the inverse. Absolute leg weights sum to one gross dollar. "
             "Two entry and two exit legs at 20 bps each make a 40 bps completed-round-trip cost. Open positions are liquidated at the final fold VWAP.", "",
             "April is chronological warmup only. May is a selection-free diagnostic; June and July are independent, flat-to-flat holdout folds. "
             "A fold is rejected rather than using a partial lookback.", "", "## Model and fold metrics", ""]
    for model in study["models"]:
        spec = model["specification"]
        lines.extend([f"### {spec['name']}", "", f"{spec['description']}. Direction: {spec['direction']}; beta: {spec['beta_method']}.", "",
                      "| Fold | Role | Gross return | Net return | Costs | Gross-notional turnover | Trades | Net MDD | Status |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---|"])
        for name in MONTHS:
            fold = model["folds"][name]
            if fold["status"] == "not_traded":
                lines.append(f"| {name} | {fold['role']} | n/a | n/a | n/a | n/a | n/a | n/a | {fold['status']} |")
            else:
                lines.append(f"| {name} | {fold['role']} | {_percent(fold['gross_return'])} | {_percent(fold['net_return'])} | {_percent(fold['total_cost'])} | {fold['turnover'] if fold['turnover'] is not None else 'n/a'} | {fold['trade_count']} | {_percent(fold['max_drawdown'])} | {fold['status']} |")
        lines.append("")
    lines.extend(["## Descriptive June+July comparison", "", "Ranking uses **only** compounded June+July net return. May is not an input. "
                  "This is descriptive only, **not** a selection, promotion, or deployment decision.", "",
                  "| Rank | Model | June+July net return |", "|---:|---|---:|"])
    for row in study["ranked_comparison"]["rows"]:
        lines.append(f"| {row['rank']} | {row['model']} | {_percent(row['june_july_net_return'])} |")
    return "\n".join(lines) + "\n"


def load_btc_hype_vwap(
    manifest_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    *,
    acquire: bool = True,
) -> Any:
    """Load verified frozen BTC/HYPE data, revalidating online by default."""
    kwargs: dict[str, Any] = {"acquire": acquire, "cache_dir": cache_dir}
    if manifest_path is not None:
        kwargs["manifest_path"] = manifest_path
    return load_frozen_market_data(**kwargs)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=None, help="frozen manifest")
    parser.add_argument("--cache-dir", type=Path, default=None, help="verified external cache directory")
    parser.add_argument(
        "--no-acquire",
        action="store_false",
        dest="acquire",
        help="use only locally cached data; multipart objects fail closed",
    )
    parser.add_argument("--output-dir", type=Path, default=HERE, help="JSON/report destination")
    args = parser.parse_args(argv)
    study = build_study(load_btc_hype_vwap(args.manifest, args.cache_dir, acquire=args.acquire))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "btc_hype_statarb_study.json").write_text(json.dumps(study, indent=2, sort_keys=True) + "\n")
    (args.output_dir / "BTC_HYPE_STATARB_STUDY.md").write_text(render_markdown(study))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
