"""Conventional fee-on PnL / markout decomposition for ridge bakeoff arms.

Do **not** use ambiguously signed ``markout_adj_pnl_usd`` as the sole PASS metric.
Wave 3 promotion reads the fields in ``CONVENTIONAL_REPORT_KEYS``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

MARKOUT_HORIZONS_S = (1.0, 5.0, 30.0)

CONVENTIONAL_REPORT_KEYS = (
    "fee_on_equity_usd",
    "max_drawdown_usd",
    "gross_spread_capture_usd",
    "fees_paid_usd",
    "inventory_mtm_usd",
    "cash_usd",
    "signed_markout_1s_usd",
    "signed_markout_5s_usd",
    "signed_markout_30s_usd",
    "signed_markout_1s_bps_mean",
    "signed_markout_5s_bps_mean",
    "signed_markout_30s_bps_mean",
    "n_fills",
    "fill_ratio",
    "inventory_tw_abs",
    "max_abs_net_delta",
    "hard_fuse_rate",
    "n_hard_fuse",
    "n_quote_attempts",
)


def _mid_at(
    books_by_name: dict[str, pd.DataFrame], instrument: str, ts_ms: int
) -> float | None:
    g = books_by_name.get(instrument)
    if g is None or g.empty:
        return None
    ts = g["ts_ms"].to_numpy(dtype=np.int64)
    mids = g["mid"].to_numpy(dtype=float)
    i = int(np.searchsorted(ts, int(ts_ms), side="right") - 1)
    if i < 0:
        return None
    m = float(mids[i])
    return m if math.isfinite(m) and m > 0.0 else None


def signed_fill_markouts_usd(
    fill_df: pd.DataFrame,
    books: pd.DataFrame,
    horizons_s: tuple[float, ...] = MARKOUT_HORIZONS_S,
) -> dict[float, list[float]]:
    """Maker-perspective USD markout: buy profits if mid rises; sell if mid falls."""
    out: dict[float, list[float]] = {h: [] for h in horizons_s}
    if fill_df is None or fill_df.empty or books is None or books.empty:
        return out
    books_by_name = {n: g.sort_values("ts_ms") for n, g in books.groupby("instrument")}
    for r in fill_df.itertuples(index=False):
        mid0 = float(getattr(r, "mid", float("nan")))
        if not (math.isfinite(mid0) and mid0 > 0.0):
            mid0 = float(r.price)
        for h in horizons_s:
            mid_h = _mid_at(books_by_name, str(r.instrument), int(r.ts_ms + h * 1000))
            if mid_h is None:
                continue
            btc = float(r.size_btc)
            if str(r.side).lower() in ("buy", "bid"):
                m = (mid_h - float(r.price)) * btc
            else:
                m = (float(r.price) - mid_h) * btc
            out[h].append(m)
    return out


def signed_fill_markouts_bps(
    fill_df: pd.DataFrame,
    books: pd.DataFrame,
    horizons_s: tuple[float, ...] = MARKOUT_HORIZONS_S,
) -> dict[float, list[float]]:
    """Maker-perspective markout in bps of mid at fill."""
    out: dict[float, list[float]] = {h: [] for h in horizons_s}
    if fill_df is None or fill_df.empty or books is None or books.empty:
        return out
    books_by_name = {n: g.sort_values("ts_ms") for n, g in books.groupby("instrument")}
    bp = 1e-4
    for r in fill_df.itertuples(index=False):
        mid0 = float(getattr(r, "mid", float("nan")))
        if not (math.isfinite(mid0) and mid0 > 0.0):
            mid0 = float(r.price)
        for h in horizons_s:
            mid_h = _mid_at(books_by_name, str(r.instrument), int(r.ts_ms + h * 1000))
            if mid_h is None or mid0 <= 0.0:
                continue
            ret = (mid_h - mid0) / mid0 / bp
            if str(r.side).lower() in ("buy", "bid"):
                out[h].append(ret)
            else:
                out[h].append(-ret)
    return out


def _mean(xs: list[float]) -> float:
    return float(np.mean(xs)) if xs else float("nan")


def decompose_conventional_pnl(
    *,
    path_df: pd.DataFrame,
    fill_df: pd.DataFrame,
    books: pd.DataFrame,
    summary: dict[str, Any],
    final_mids: dict[str, float] | None = None,
    positions: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Attach conventional report fields to a sim arm summary dict.

    Accounting identity (starting cash=0, pos=0)::

        fee_on_equity = cash + inventory_mtm
        gross_spread_capture = fee_on_equity + fees_paid
                            = cash + fees + inventory_mtm
    """
    out = dict(summary)
    fees = float(out.get("fees_paid_usd", 0.0) or 0.0)
    cash = float(out.get("final_cash_usd", out.get("cash_usd", float("nan"))))
    if not math.isfinite(cash) and path_df is not None and len(path_df) and "cash_usd" in path_df.columns:
        cash = float(path_df.sort_values("ts_ms")["cash_usd"].iloc[-1])

    inv_mtm = float(out.get("inventory_mtm_usd", float("nan")))
    if not math.isfinite(inv_mtm):
        if positions is not None and final_mids is not None:
            inv_mtm = float(sum(float(positions.get(n, 0.0)) * float(final_mids.get(n, 0.0)) for n in positions))
        elif path_df is not None and len(path_df) and "equity_usd" in path_df.columns and math.isfinite(cash):
            inv_mtm = float(path_df.sort_values("ts_ms")["equity_usd"].iloc[-1]) - cash
        else:
            inv_mtm = 0.0

    if not math.isfinite(cash):
        eq = float(out.get("final_equity_usd", out.get("final_pnl_usd", 0.0)) or 0.0)
        cash = eq - inv_mtm

    fee_on = cash + inv_mtm
    gross = fee_on + fees

    out["cash_usd"] = cash
    out["inventory_mtm_usd"] = inv_mtm
    out["fees_paid_usd"] = fees
    out["fee_on_equity_usd"] = fee_on
    out["gross_spread_capture_usd"] = gross
    out["final_equity_usd"] = float(out.get("final_equity_usd", fee_on))

    # Drawdown on fee-on equity path
    if path_df is not None and len(path_df) and "equity_usd" in path_df.columns:
        eq = path_df.sort_values("ts_ms")["equity_usd"].to_numpy(dtype=float)
        if len(eq):
            peak = np.maximum.accumulate(eq)
            out["max_drawdown_usd"] = float(np.max(peak - eq))
        else:
            out["max_drawdown_usd"] = 0.0
    else:
        out.setdefault("max_drawdown_usd", 0.0)

    mo_usd = signed_fill_markouts_usd(fill_df, books, MARKOUT_HORIZONS_S)
    mo_bps = signed_fill_markouts_bps(fill_df, books, MARKOUT_HORIZONS_S)
    out["signed_markout_1s_usd"] = _mean(mo_usd.get(1.0, []))
    out["signed_markout_5s_usd"] = _mean(mo_usd.get(5.0, []))
    out["signed_markout_30s_usd"] = _mean(mo_usd.get(30.0, []))
    out["signed_markout_1s_bps_mean"] = _mean(mo_bps.get(1.0, []))
    out["signed_markout_5s_bps_mean"] = _mean(mo_bps.get(5.0, []))
    out["signed_markout_30s_bps_mean"] = _mean(mo_bps.get(30.0, []))
    # Keep legacy keys for older tables, but do not treat as sole metric.
    out["markout_1s_usd"] = out["signed_markout_1s_usd"]
    out["markout_5s_usd"] = out["signed_markout_5s_usd"]
    out["markout_30s_usd"] = out["signed_markout_30s_usd"]

    n_fills = int(out.get("n_fills", len(fill_df) if fill_df is not None else 0) or 0)
    n_quote = int(out.get("n_quote_attempts", 0) or 0)
    out["n_fills"] = n_fills
    out["fill_ratio"] = (n_fills / n_quote) if n_quote else float("nan")

    # Ensure inventory / fuse fields exist
    out.setdefault("inventory_tw_abs", float("nan"))
    out.setdefault("max_abs_net_delta", float("nan"))
    out.setdefault("hard_fuse_rate", float(out.get("hard_fuse_rate", 0.0) or 0.0))
    out.setdefault("n_hard_fuse", int(out.get("n_hard_fuse", 0) or 0))
    out.setdefault("n_quote_attempts", n_quote)

    out["conventional_report"] = {k: out.get(k) for k in CONVENTIONAL_REPORT_KEYS}
    return out
