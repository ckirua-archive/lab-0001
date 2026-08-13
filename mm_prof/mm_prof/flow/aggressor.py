"""Aggressor classification + reliability validation (NumPy/Numba)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from mm_prof.core.arrays import as_utc_us, ensure_float64, ensure_int64
from mm_prof.core.kernels import classify_aggressor_flags

SIDE_BUY = 1
SIDE_SELL = -1


def classify_trades(trades: dict[str, np.ndarray] | Any) -> dict[str, np.ndarray]:
    """Classify aggressor side; trust ``is_buyer_maker`` (buy when False).

    Accepts a column-dict of NumPy arrays (or a Polars DataFrame, converted).
    Returns a column-dict including ``aggressor_side`` (int8: +1 buy / -1 sell)
    and ``classification_source`` (object strings: ``exchange_flag``).

    Production path uses the exchange flag only when validation supports it
    (see ``validate_aggressor`` / AGGRESSOR_VALIDATION.md). Tick/quote rules
    are computed for the validation study, not for production labels.
    """
    cols = _to_columns(trades)
    for name in ("symbol", "trade_id", "ts", "price", "quantity", "is_buyer_maker"):
        if name not in cols:
            raise ValueError(f"missing required column: {name}")

    is_buyer_maker = np.asarray(cols["is_buyer_maker"], dtype=np.bool_)
    side = classify_aggressor_flags(is_buyer_maker)

    out = dict(cols)
    out["aggressor_side"] = side
    out["classification_source"] = np.full(side.shape[0], "exchange_flag", dtype=object)
    return out


def tick_rule_sides(prices: np.ndarray) -> np.ndarray:
    """Lee-Ready tick rule: uptick → buy (+1), downtick → sell (−1), zero-tick inherits.

    First trade is marked 0 (unknown) until a non-zero tick appears.
    """
    prices = np.asarray(prices, dtype=np.float64)
    n = prices.shape[0]
    out = np.zeros(n, dtype=np.int8)
    if n == 0:
        return out
    last = np.int8(0)
    for i in range(1, n):
        if prices[i] > prices[i - 1]:
            last = np.int8(SIDE_BUY)
        elif prices[i] < prices[i - 1]:
            last = np.int8(SIDE_SELL)
        out[i] = last
    return out


def quote_rule_sides(
    prices: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
) -> np.ndarray:
    """Quote rule: trade above mid → buy, below mid → sell, at mid → 0.

    Requires aligned bid/ask arrays. Returns 0 where quotes are missing/invalid.
    """
    prices = np.asarray(prices, dtype=np.float64)
    bid = np.asarray(bid, dtype=np.float64)
    ask = np.asarray(ask, dtype=np.float64)
    n = prices.shape[0]
    out = np.zeros(n, dtype=np.int8)
    for i in range(n):
        b, a = bid[i], ask[i]
        if not (np.isfinite(b) and np.isfinite(a) and a > b):
            continue
        mid = 0.5 * (a + b)
        if prices[i] > mid:
            out[i] = SIDE_BUY
        elif prices[i] < mid:
            out[i] = SIDE_SELL
    return out


def agreement_rate(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Agreement between two side arrays; ignores zeros in either series."""
    a = np.asarray(a, dtype=np.int8)
    b = np.asarray(b, dtype=np.int8)
    m = (a != 0) & (b != 0)
    n = int(m.sum())
    if n == 0:
        return {"n_comparable": 0.0, "agree": float("nan"), "disagree": float("nan")}
    agree = float(np.mean(a[m] == b[m]))
    return {
        "n_comparable": float(n),
        "agree": agree,
        "disagree": 1.0 - agree,
    }


def validate_aggressor(
    classified: dict[str, np.ndarray],
    *,
    bid: np.ndarray | None = None,
    ask: np.ndarray | None = None,
    min_agree_to_trust_flag: float = 0.85,
) -> dict[str, Any]:
    """Compare exchange ``is_buyer_maker`` sides vs tick rule (and quote rule if present).

    Returns a JSON-serializable report. Production continues to use the exchange
    flag iff agreement with the tick rule is ≥ ``min_agree_to_trust_flag`` on
    comparable trades (both sides nonzero).
    """
    order = np.argsort(classified["ts"], kind="mergesort")
    prices = np.asarray(classified["price"], dtype=np.float64)[order]
    flag_side = np.asarray(classified["aggressor_side"], dtype=np.int8)[order]
    tick = tick_rule_sides(prices)

    flag_vs_tick = agreement_rate(flag_side, tick)
    report: dict[str, Any] = {
        "n_trades": int(prices.shape[0]),
        "methods": {
            "exchange_flag": "is_buyer_maker → buy when False (Vision default)",
            "tick_rule": "uptick=buy, downtick=sell, zero-tick inherits prior",
            "quote_rule": "above mid=buy, below mid=sell (requires bid/ask)",
        },
        "flag_vs_tick": flag_vs_tick,
        "min_agree_to_trust_flag": min_agree_to_trust_flag,
        "quote_rule_available": bid is not None and ask is not None,
    }

    if bid is not None and ask is not None:
        quote = quote_rule_sides(prices, np.asarray(bid)[order], np.asarray(ask)[order])
        report["flag_vs_quote"] = agreement_rate(flag_side, quote)
        report["tick_vs_quote"] = agreement_rate(tick, quote)
    else:
        report["flag_vs_quote"] = None
        report["tick_vs_quote"] = None
        report["quote_rule_note"] = (
            "Vision aggTrades have no bid/ask; quote rule skipped. "
            "bookDepth is relative-% bands, not top-of-book quotes."
        )

    agree = flag_vs_tick.get("agree", float("nan"))
    trust = bool(np.isfinite(agree) and agree >= min_agree_to_trust_flag)
    report["trust_exchange_flag_for_production"] = trust
    report["production_classification_source"] = (
        "exchange_flag" if trust else "tick_rule_recommended"
    )
    report["recommendation"] = (
        f"Keep production labels as exchange_flag (agree={agree:.4f} ≥ {min_agree_to_trust_flag})."
        if trust
        else (
            f"Exchange flag agreement with tick rule is {agree:.4f} < {min_agree_to_trust_flag}; "
            "prefer tick_rule for research sensitivity checks; do not blindly trust the flag."
        )
    )
    return report


def write_aggressor_validation_report(
    report: dict[str, Any],
    path: Path,
) -> Path:
    """Persist validation report as JSON + companion markdown summary."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    json_path = path if path.suffix == ".json" else path.with_suffix(".json")
    json_path.write_text(json.dumps(report, indent=2, default=str))
    md_path = json_path.with_suffix(".md")
    lines = [
        "# Aggressor validation report",
        "",
        f"- **n_trades:** {report.get('n_trades')}",
        f"- **flag vs tick agree:** {report.get('flag_vs_tick', {}).get('agree')}",
        f"- **n_comparable (flag vs tick):** {report.get('flag_vs_tick', {}).get('n_comparable')}",
        f"- **quote rule available:** {report.get('quote_rule_available')}",
        f"- **trust exchange flag for production:** {report.get('trust_exchange_flag_for_production')}",
        f"- **production_classification_source:** `{report.get('production_classification_source')}`",
        "",
        "## Recommendation",
        "",
        str(report.get("recommendation", "")),
        "",
        "## Methods",
        "",
    ]
    for k, v in (report.get("methods") or {}).items():
        lines.append(f"- **{k}:** {v}")
    if report.get("quote_rule_note"):
        lines.extend(["", "## Quote rule", "", report["quote_rule_note"], ""])
    md_path.write_text("\n".join(lines) + "\n")
    return json_path


def _to_columns(trades: dict[str, np.ndarray] | Any) -> dict[str, np.ndarray]:
    if isinstance(trades, dict):
        cols = {k: np.asarray(v) for k, v in trades.items()}
    else:
        try:
            columns = trades.columns
            cols = {name: trades[name].to_numpy() for name in columns}
        except Exception as exc:
            raise TypeError("trades must be a column-dict or Polars DataFrame") from exc

    cols["trade_id"] = ensure_int64(cols["trade_id"])
    cols["price"] = ensure_float64(cols["price"])
    cols["quantity"] = ensure_float64(cols["quantity"])
    cols["ts"] = as_utc_us(cols["ts"])
    cols["is_buyer_maker"] = np.asarray(cols["is_buyer_maker"], dtype=np.bool_)
    return cols


__all__ = [
    "SIDE_BUY",
    "SIDE_SELL",
    "agreement_rate",
    "classify_trades",
    "quote_rule_sides",
    "tick_rule_sides",
    "validate_aggressor",
    "write_aggressor_validation_report",
]
