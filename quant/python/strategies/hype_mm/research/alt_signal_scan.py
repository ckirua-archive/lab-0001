"""HYPE MM alternative-signal scan (research only).

Orthogonal families vs ATR/HMA/EWMA (inventory/width, known EV-null).
Causal 1m features at bar close; forward r at 5/15/60m; train/holdout + purge;
bins/t-stat and OLS + Newey–West HAC. No LIVE / paper. No quote-model promote.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

_STRATEGIES = Path(__file__).resolve().parents[2]
if str(_STRATEGIES) not in sys.path:
    sys.path.insert(0, str(_STRATEGIES))

import numpy as np
import pandas as pd

from hype_mm.research.atr_ev_levels import (
    MAKER_FEE_BPS,
    N_FLOOR,
    TAKER_FEE_BPS,
    TRAIN_FRAC,
    TSTAT_MIN,
    compute_signals,
    fee_on_series,
    forward_returns,
    summarize_returns,
    survives_holdout_rule,
    time_split_mask,
)
from hype_mm.research.atr_ev_regression import (
    _corr_pair,
    _fmt,
    _fmt_beta,
    _fmt_bool,
    _md_table,
    _hit_rate,
    _sign_match,
    design_matrix,
    json_ready,
    ols_hac,
    oos_r2,
)
from hype_mm.research.ch_client import make_client
from hype_mm.research.harvest import INSTRUMENT_KEY

HORIZONS = (5, 15, 60)
BAR_MS = 60_000
DEPTH_K = 5
Z_LOOKBACK = 60
FUND_Z_LOOKBACK = 240
TAU_ABS = (0.0, 0.5, 1.0, 1.5)
BIN_EDGES = (-np.inf, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, np.inf)

FAMILY_FEATURES: dict[str, tuple[str, ...]] = {
    "book": ("tob_imb", "micro_bps", "spread_z", "depth_imb", "book_slope_bps"),
    "flow": ("trade_imb", "signed_vol_z", "cvd_z"),
    "derivs": ("funding", "funding_chg", "premium_bps", "premium_chg", "basis_bps"),
    "control_atr_z": ("z",),
}

SKIPPED_FAMILIES: dict[str, str] = {
    "liquidation": (
        "No HL / HYPE liquidation or ADL table. feed_events are books/trades/"
        "mids/contexts only. Trades have no liq tag. Not copying Kraken "
        "liq_reversal or a wick proxy."
    ),
    "oi_change": (
        "asset_contexts has funding/mark/oracle only. Live metaAndAssetCtxs "
        "has openInterest but there is no historical OI tape on this box."
    ),
    "carry_dvol": "Deribit-specific; HYPE has no DVOL analog on this tape.",
}

CONSUMER_HINT: dict[str, str] = {
    "book": "skew or size lean — not a mid offset under join",
    "flow": "no-quote / one-side pause or size lean (toxicity already uses jump+imb)",
    "derivs": "inventory tilt / size lean — not a join mid offset",
    "control_atr_z": "none (known null; width/inventory only)",
}


def _ms_to_iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat()


def _finite(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v if math.isfinite(v) else float("nan")


def bar_floor_ms(ts_ms: np.ndarray | Sequence[int]) -> np.ndarray:
    t = np.asarray(ts_ms, dtype="int64")
    return (t // BAR_MS) * BAR_MS


def extract_book_features(
    bids: Sequence[dict[str, Any]],
    asks: Sequence[dict[str, Any]],
    *,
    depth_k: int = DEPTH_K,
) -> dict[str, float]:
    """Causal L2 snapshot features. Empty / crossed book → NaNs."""
    nan = float("nan")
    out = {
        "bid": nan,
        "ask": nan,
        "mid": nan,
        "bid_sz": nan,
        "ask_sz": nan,
        "spread_bps": nan,
        "tob_imb": nan,
        "micro_bps": nan,
        "depth_imb": nan,
        "book_slope_bps": nan,
        "n_bid": 0.0,
        "n_ask": 0.0,
    }
    if not bids or not asks:
        return out
    try:
        bid = float(bids[0]["price"])
        ask = float(asks[0]["price"])
        bid_sz = float(bids[0].get("size") or 0.0)
        ask_sz = float(asks[0].get("size") or 0.0)
    except (KeyError, TypeError, ValueError):
        return out
    if bid <= 0 or ask <= bid:
        return out
    mid = 0.5 * (bid + ask)
    spread_bps = (ask - bid) / mid * 1e4
    denom = bid_sz + ask_sz
    tob_imb = (bid_sz - ask_sz) / denom if denom > 0 else nan
    micro = (bid * ask_sz + ask * bid_sz) / denom if denom > 0 else nan
    micro_bps = (micro - mid) / mid * 1e4 if math.isfinite(micro) else nan

    k = max(1, int(depth_k))
    kb = 0.0
    ka = 0.0
    for lv in bids[:k]:
        kb += float(lv.get("size") or 0.0)
    for lv in asks[:k]:
        ka += float(lv.get("size") or 0.0)
    depth_den = kb + ka
    depth_imb = (kb - ka) / depth_den if depth_den > 0 else nan

    def _wd(levels: Sequence[dict[str, Any]], side: int) -> float:
        num = 0.0
        den = 0.0
        for lv in levels:
            try:
                px = float(lv["price"])
                sz = float(lv.get("size") or 0.0)
            except (KeyError, TypeError, ValueError):
                continue
            if sz <= 0 or px <= 0:
                continue
            dist = (px - mid) if side > 0 else (mid - px)
            if dist < 0:
                dist = 0.0
            num += sz * dist
            den += sz
        return num / den if den > 0 else nan

    bid_wd = _wd(bids, -1)
    ask_wd = _wd(asks, 1)
    slope = nan
    if math.isfinite(bid_wd) and math.isfinite(ask_wd) and mid > 0:
        slope = (ask_wd - bid_wd) / mid * 1e4

    out.update(
        {
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "bid_sz": bid_sz,
            "ask_sz": ask_sz,
            "spread_bps": spread_bps,
            "tob_imb": tob_imb,
            "micro_bps": micro_bps,
            "depth_imb": depth_imb,
            "book_slope_bps": slope,
            "n_bid": float(len(bids)),
            "n_ask": float(len(asks)),
        }
    )
    return out


def causal_rolling_z(x: np.ndarray, lookback: int) -> np.ndarray:
    """z at i uses x[i-lookback+1 : i+1] only (includes current, no future)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    out = np.full(n, np.nan, dtype=float)
    lb = max(2, int(lookback))
    min_n = max(8, lb // 3)
    for i in range(lb - 1, n):
        w = x[i - lb + 1 : i + 1]
        m = np.isfinite(w)
        if int(m.sum()) < min_n:
            continue
        mu = float(np.mean(w[m]))
        sd = float(np.std(w[m], ddof=1))
        if sd <= 0.0 or not math.isfinite(sd) or not math.isfinite(x[i]):
            continue
        out[i] = (float(x[i]) - mu) / sd
    return out


def causal_diff(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, np.nan, dtype=float)
    if x.size >= 2:
        out[1:] = x[1:] - x[:-1]
    return out


def last_in_bar_books(snaps: pd.DataFrame) -> pd.DataFrame:
    """Keep the last snapshot per 1m bar. Input needs ts_ms + book feature cols."""
    if snaps.empty:
        return snaps
    out = snaps.sort_values("ts_ms").copy()
    out["bar_ms"] = bar_floor_ms(out["ts_ms"].to_numpy())
    return out.groupby("bar_ms", as_index=False).tail(1).reset_index(drop=True)


def aggregate_trades_1m(trades: pd.DataFrame) -> pd.DataFrame:
    """Signed volume / OHLC from prints whose ts falls in the bar (causal)."""
    if trades.empty:
        return pd.DataFrame(
            columns=[
                "bar_ms",
                "buy_vol",
                "sell_vol",
                "vol",
                "n_trades",
                "px_open",
                "px_high",
                "px_low",
                "px_close",
                "signed_vol",
                "trade_imb",
            ]
        )
    t = trades.sort_values("ts_ms").copy()
    t["bar_ms"] = bar_floor_ms(t["ts_ms"].to_numpy())
    side = t["side"].astype(str).str.lower()
    t["buy_sz"] = np.where(side.eq("buy"), t["size"].astype(float), 0.0)
    t["sell_sz"] = np.where(side.eq("sell"), t["size"].astype(float), 0.0)
    g = t.groupby("bar_ms", sort=True)
    out = g.agg(
        buy_vol=("buy_sz", "sum"),
        sell_vol=("sell_sz", "sum"),
        vol=("size", "sum"),
        n_trades=("size", "size"),
        px_open=("price", "first"),
        px_high=("price", "max"),
        px_low=("price", "min"),
        px_close=("price", "last"),
    ).reset_index()
    out["signed_vol"] = out["buy_vol"] - out["sell_vol"]
    tot = out["buy_vol"] + out["sell_vol"]
    out["trade_imb"] = np.where(tot > 0, out["signed_vol"] / tot, np.nan)
    return out


def last_in_bar_contexts(ctx: pd.DataFrame) -> pd.DataFrame:
    if ctx.empty:
        return ctx
    out = ctx.sort_values("ts_ms").copy()
    out["bar_ms"] = bar_floor_ms(out["ts_ms"].to_numpy())
    return out.groupby("bar_ms", as_index=False).tail(1).reset_index(drop=True)


def parse_l2_snapshot(bids_json: str, asks_json: str, *, depth_k: int = DEPTH_K) -> dict[str, float]:
    try:
        bids = json.loads(bids_json) or []
        asks = json.loads(asks_json) or []
    except (TypeError, json.JSONDecodeError):
        return extract_book_features([], [])
    return extract_book_features(bids, asks, depth_k=depth_k)


def load_ch_books_1m(
    *,
    instrument_key: str = INSTRUMENT_KEY,
    start_ms: int | None = None,
    end_ms: int | None = None,
    depth_k: int = DEPTH_K,
    client: Any | None = None,
) -> pd.DataFrame:
    """Last L2 snapshot per 1m bar (argMax in CH)."""
    client = client or make_client()
    where = ["instrument_key = %(k)s"]
    params: dict[str, Any] = {"k": instrument_key}
    if start_ms is not None:
        where.append("received_at_ms >= %(lo)s")
        params["lo"] = int(start_ms)
    if end_ms is not None:
        where.append("received_at_ms <= %(hi)s")
        params["hi"] = int(end_ms)
    sql = (
        "SELECT intDiv(coalesce(exchange_ts_ms, received_at_ms), 60000) * 60000 AS bar_ms, "
        "argMax(bids_json, coalesce(exchange_ts_ms, received_at_ms)) AS bids_json, "
        "argMax(asks_json, coalesce(exchange_ts_ms, received_at_ms)) AS asks_json, "
        "max(coalesce(exchange_ts_ms, received_at_ms)) AS ts_ms "
        f"FROM hyperliquid.book_snapshots WHERE {' AND '.join(where)} "
        "GROUP BY bar_ms ORDER BY bar_ms"
    )
    rows = client.execute(sql, params)
    recs: list[dict[str, Any]] = []
    for bar_ms, bids_json, asks_json, ts_ms in rows:
        feat = parse_l2_snapshot(bids_json, asks_json, depth_k=depth_k)
        feat["bar_ms"] = int(bar_ms)
        feat["ts_ms"] = int(ts_ms)
        recs.append(feat)
    return pd.DataFrame(recs)


def load_ch_trades_1m(
    *,
    instrument_key: str = INSTRUMENT_KEY,
    start_ms: int | None = None,
    end_ms: int | None = None,
    client: Any | None = None,
) -> pd.DataFrame:
    client = client or make_client()
    where = ["instrument_key = %(k)s"]
    params: dict[str, Any] = {"k": instrument_key}
    if start_ms is not None:
        where.append("received_at_ms >= %(lo)s")
        params["lo"] = int(start_ms)
    if end_ms is not None:
        where.append("received_at_ms <= %(hi)s")
        params["hi"] = int(end_ms)
    sql = (
        "SELECT intDiv(coalesce(exchange_ts_ms, received_at_ms), 60000) * 60000 AS bar_ms, "
        "sumIf(toFloat64(size), lowerUTF8(toString(side)) = 'buy') AS buy_vol, "
        "sumIf(toFloat64(size), lowerUTF8(toString(side)) = 'sell') AS sell_vol, "
        "sum(toFloat64(size)) AS vol, "
        "count() AS n_trades, "
        "argMin(toFloat64(price), coalesce(exchange_ts_ms, received_at_ms)) AS px_open, "
        "max(toFloat64(price)) AS px_high, "
        "min(toFloat64(price)) AS px_low, "
        "argMax(toFloat64(price), coalesce(exchange_ts_ms, received_at_ms)) AS px_close "
        f"FROM hyperliquid.trades WHERE {' AND '.join(where)} "
        "GROUP BY bar_ms ORDER BY bar_ms"
    )
    rows = client.execute(sql, params)
    df = pd.DataFrame(
        rows,
        columns=[
            "bar_ms",
            "buy_vol",
            "sell_vol",
            "vol",
            "n_trades",
            "px_open",
            "px_high",
            "px_low",
            "px_close",
        ],
    )
    if df.empty:
        return df
    for col in ("buy_vol", "sell_vol", "vol", "px_open", "px_high", "px_low", "px_close"):
        df[col] = df[col].astype(float)
    df["n_trades"] = df["n_trades"].astype(int)
    df["signed_vol"] = df["buy_vol"] - df["sell_vol"]
    tot = df["buy_vol"] + df["sell_vol"]
    df["trade_imb"] = np.where(tot > 0, df["signed_vol"] / tot, np.nan)
    return df


def load_ch_contexts_1m(
    *,
    instrument_key: str = INSTRUMENT_KEY,
    start_ms: int | None = None,
    end_ms: int | None = None,
    client: Any | None = None,
) -> pd.DataFrame:
    client = client or make_client()
    where = ["instrument_key = %(k)s"]
    params: dict[str, Any] = {"k": instrument_key}
    if start_ms is not None:
        where.append("received_at_ms >= %(lo)s")
        params["lo"] = int(start_ms)
    if end_ms is not None:
        where.append("received_at_ms <= %(hi)s")
        params["hi"] = int(end_ms)
    sql = (
        "SELECT intDiv(received_at_ms, 60000) * 60000 AS bar_ms, "
        "argMax(toFloat64(funding), received_at_ms) AS funding, "
        "argMax(toFloat64(mark_price), received_at_ms) AS mark_price, "
        "argMax(toFloat64(oracle_price), received_at_ms) AS oracle_price "
        f"FROM hyperliquid.asset_contexts WHERE {' AND '.join(where)} "
        "GROUP BY bar_ms ORDER BY bar_ms"
    )
    rows = client.execute(sql, params)
    df = pd.DataFrame(rows, columns=["bar_ms", "funding", "mark_price", "oracle_price"])
    if df.empty:
        return df
    for col in ("funding", "mark_price", "oracle_price"):
        df[col] = df[col].astype(float)
    return df


def probe_availability(*, instrument_key: str = INSTRUMENT_KEY) -> dict[str, Any]:
    """What families have tape. Does not invent missing feeds."""
    out: dict[str, Any] = {
        "instrument_key": instrument_key,
        "tables": {},
        "families": {},
        "skipped": dict(SKIPPED_FAMILIES),
    }
    try:
        client = make_client()
    except Exception as exc:
        out["error"] = f"clickhouse_driver unavailable: {exc}"
        return out

    tables = {r[0] for r in client.execute("SHOW TABLES FROM hyperliquid")}
    out["hl_tables"] = sorted(tables)
    for table, extra in (
        ("book_snapshots", ""),
        ("trades", ""),
        ("asset_contexts", ""),
        ("mids", ""),
    ):
        if table not in tables:
            out["tables"][table] = {"n": 0, "present": False}
            continue
        row = client.execute(
            f"SELECT count(), min(received_at_ms), max(received_at_ms) "
            f"FROM hyperliquid.{table} WHERE instrument_key = %(k)s {extra}",
            {"k": instrument_key},
        )[0]
        n, lo, hi = int(row[0]), row[1], row[2]
        out["tables"][table] = {
            "n": n,
            "present": n > 0,
            "min_ms": int(lo) if lo is not None else None,
            "max_ms": int(hi) if hi is not None else None,
            "min_iso": _ms_to_iso(int(lo)) if lo else None,
            "max_iso": _ms_to_iso(int(hi)) if hi else None,
        }

    books = out["tables"].get("book_snapshots") or {}
    trades = out["tables"].get("trades") or {}
    ctx = out["tables"].get("asset_contexts") or {}
    out["families"]["book"] = {
        "available": bool(books.get("n", 0) > 100),
        "reason": "HL L2 book_snapshots (20 levels) last-in-1m" if books.get("n") else "no books",
        "n": books.get("n", 0),
    }
    out["families"]["flow"] = {
        "available": bool(trades.get("n", 0) > 100),
        "reason": "hyperliquid.trades buy/sell 1m signed volume" if trades.get("n") else "no trades",
        "n": trades.get("n", 0),
    }
    out["families"]["derivs"] = {
        "available": bool(ctx.get("n", 0) > 100),
        "reason": (
            "asset_contexts funding + mark + oracle (premium/basis). No OI column."
            if ctx.get("n")
            else "no asset_contexts"
        ),
        "n": ctx.get("n", 0),
    }
    out["families"]["control_atr_z"] = {
        "available": bool(books.get("n", 0) > 100 or trades.get("n", 0) > 100),
        "reason": "Wilder ATR / HMA z on the same 1m close (negative control)",
        "n": None,
    }
    out["families"]["liquidation"] = {"available": False, "reason": SKIPPED_FAMILIES["liquidation"]}
    out["families"]["oi_change"] = {"available": False, "reason": SKIPPED_FAMILIES["oi_change"]}
    return out


def assemble_alt_panel(
    books_1m: pd.DataFrame,
    trades_1m: pd.DataFrame,
    ctx_1m: pd.DataFrame,
    *,
    horizons: Sequence[int] = HORIZONS,
    z_lookback: int = Z_LOOKBACK,
    fund_z_lookback: int = FUND_Z_LOOKBACK,
) -> pd.DataFrame:
    """Merge last-in-bar sources; add causal derived columns + forward r."""
    frames = []
    if books_1m is not None and not books_1m.empty:
        b = books_1m.copy()
        if "bar_ms" not in b.columns:
            b["bar_ms"] = bar_floor_ms(b["ts_ms"].to_numpy())
        frames.append(b.set_index("bar_ms"))
    if trades_1m is not None and not trades_1m.empty:
        t = trades_1m.copy().set_index("bar_ms")
        frames.append(t)
    if ctx_1m is not None and not ctx_1m.empty:
        c = ctx_1m.copy().set_index("bar_ms")
        frames.append(c)
    if not frames:
        return pd.DataFrame()

    panel = frames[0]
    for fr in frames[1:]:
        panel = panel.join(fr, how="outer", rsuffix="_tr")
    panel = panel.sort_index()
    panel["bar_ms"] = panel.index.to_numpy()
    panel = panel.reset_index(drop=True)

    mid = panel["mid"].to_numpy(dtype=float) if "mid" in panel.columns else np.full(len(panel), np.nan)
    px_c = panel["px_close"].to_numpy(dtype=float) if "px_close" in panel.columns else np.full(len(panel), np.nan)
    close = np.where(np.isfinite(mid) & (mid > 0), mid, px_c)
    px_h = panel["px_high"].to_numpy(dtype=float) if "px_high" in panel.columns else close
    px_l = panel["px_low"].to_numpy(dtype=float) if "px_low" in panel.columns else close
    high = np.fmax(np.where(np.isfinite(px_h), px_h, close), close)
    low = np.fmin(np.where(np.isfinite(px_l), px_l, close), close)
    # Book mid range as a fallback high/low so ATR is defined without prints.
    if "bid" in panel.columns and "ask" in panel.columns:
        bid = panel["bid"].to_numpy(dtype=float)
        ask = panel["ask"].to_numpy(dtype=float)
        high = np.fmax(high, np.where(np.isfinite(ask), ask, high))
        low = np.fmin(low, np.where(np.isfinite(bid), bid, low))
    panel["close"] = close
    panel["high"] = high
    panel["low"] = low
    panel["ts_ms"] = panel["bar_ms"].astype("int64")

    if "spread_bps" in panel.columns:
        panel["spread_z"] = causal_rolling_z(panel["spread_bps"].to_numpy(dtype=float), z_lookback)
    else:
        panel["spread_z"] = np.nan

    if "signed_vol" in panel.columns:
        sv = panel["signed_vol"].to_numpy(dtype=float)
        sv = np.where(np.isfinite(sv), sv, 0.0)
        panel["cvd"] = np.cumsum(sv)
        panel["signed_vol_z"] = causal_rolling_z(panel["signed_vol"].to_numpy(dtype=float), z_lookback)
        panel["cvd_z"] = causal_rolling_z(panel["cvd"].to_numpy(dtype=float), z_lookback)
    else:
        panel["cvd"] = np.nan
        panel["signed_vol_z"] = np.nan
        panel["cvd_z"] = np.nan

    mark = panel["mark_price"].to_numpy(dtype=float) if "mark_price" in panel.columns else np.full(len(panel), np.nan)
    oracle = (
        panel["oracle_price"].to_numpy(dtype=float) if "oracle_price" in panel.columns else np.full(len(panel), np.nan)
    )
    prem = np.full(len(panel), np.nan)
    ok_p = np.isfinite(mark) & np.isfinite(oracle) & (oracle > 0)
    prem[ok_p] = (mark[ok_p] - oracle[ok_p]) / oracle[ok_p] * 1e4
    panel["premium_bps"] = prem
    basis = np.full(len(panel), np.nan)
    ok_b = np.isfinite(mark) & np.isfinite(close) & (close > 0)
    basis[ok_b] = (mark[ok_b] - close[ok_b]) / close[ok_b] * 1e4
    panel["basis_bps"] = basis

    if "funding" in panel.columns:
        fund = panel["funding"].to_numpy(dtype=float)
        panel["funding_chg"] = causal_diff(fund)
        panel["funding_z"] = causal_rolling_z(fund, fund_z_lookback)
    else:
        panel["funding"] = np.nan
        panel["funding_chg"] = np.nan
        panel["funding_z"] = np.nan
    panel["premium_chg"] = causal_diff(panel["premium_bps"].to_numpy(dtype=float))

    sig = compute_signals(panel["high"], panel["low"], panel["close"])
    panel["z"] = sig["z"].to_numpy()
    panel["atr"] = sig["atr"].to_numpy()
    panel["hma"] = sig["hma"].to_numpy()

    fwd = forward_returns(panel["high"], panel["low"], panel["close"], horizons=horizons)
    panel = pd.concat([panel.reset_index(drop=True), fwd], axis=1)
    return panel


def _signed_pnl(x: np.ndarray, r: np.ndarray, *, side: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    r = np.asarray(r, dtype=float)
    pnl = np.full(x.shape, np.nan, dtype=float)
    m = np.isfinite(x) & np.isfinite(r) & (x != 0.0)
    pnl[m] = float(side) * np.sign(x[m]) * r[m]
    return pnl


def _tau_pnl(x: np.ndarray, r: np.ndarray, *, tau: float, side: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    r = np.asarray(r, dtype=float)
    pnl = np.full(x.shape, np.nan, dtype=float)
    m = np.isfinite(x) & np.isfinite(r) & (np.abs(x) > float(tau))
    pnl[m] = float(side) * np.sign(x[m]) * r[m]
    return pnl


def _fee_pack(gross: np.ndarray) -> dict[str, Any]:
    g = summarize_returns(gross)
    mk = summarize_returns(fee_on_series(gross, MAKER_FEE_BPS))
    tk = summarize_returns(fee_on_series(gross, TAKER_FEE_BPS))
    return {
        "n": int(g["n"]),
        "gross_mean": g["mean"],
        "gross_tstat": g["tstat"],
        "hit_rate": g["hit_rate"],
        "fee_on_maker_mean": mk["mean"],
        "fee_on_maker_tstat": mk["tstat"],
        "fee_on_taker_mean": tk["mean"],
        "fee_on_taker_tstat": tk["tstat"],
    }


def _bin_rows(x: np.ndarray, r: np.ndarray, edges: Sequence[float] = BIN_EDGES) -> list[dict[str, Any]]:
    x = np.asarray(x, dtype=float)
    r = np.asarray(r, dtype=float)
    rows: list[dict[str, Any]] = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = np.isfinite(x) & np.isfinite(r) & (x >= a) & (x < b)
        s = summarize_returns(r[m])
        mk = summarize_returns(fee_on_series(r[m], MAKER_FEE_BPS))
        rows.append(
            {
                "lo": float(a) if math.isfinite(float(a)) else None,
                "hi": float(b) if math.isfinite(float(b)) else None,
                "n": int(s["n"]),
                "r_mean": s["mean"],
                "tstat": s["tstat"],
                "fee_on_maker_mean": mk["mean"],
            }
        )
    return rows


def fit_feature(
    work: pd.DataFrame,
    *,
    feature: str,
    family: str,
    horizon: int,
    train: np.ndarray,
    hold: np.ndarray,
) -> dict[str, Any] | None:
    ycol = f"r_{int(horizon)}"
    if feature not in work.columns or ycol not in work.columns:
        return None
    y_tr, X_tr, names, _ = design_matrix(work, x_cols=(feature,), y_col=ycol, mask=train)
    y_ho, X_ho, _, _ = design_matrix(work, x_cols=(feature,), y_col=ycol, mask=hold)
    tr = ols_hac(y_tr, X_tr, hac_lags=int(horizon), names=names)
    ho = ols_hac(y_ho, X_ho, hac_lags=int(horizon), names=names)
    beta_vec = np.asarray([tr["beta"][nm] for nm in names], dtype=float)
    yhat = X_ho @ beta_vec if X_ho.size else np.array([])
    oos = oos_r2(y_ho, yhat)
    tb = float(tr["beta"].get(feature, float("nan")))
    hb = float(ho["beta"].get(feature, float("nan")))
    tt = float(tr["t_hac"].get(feature, float("nan")))
    ht = float(ho["t_hac"].get(feature, float("nan")))
    matched = _sign_match(tb, hb)
    side = 1.0 if (math.isfinite(tb) and tb >= 0.0) else -1.0

    x = work[feature].to_numpy(dtype=float)
    r = work[ycol].to_numpy(dtype=float)
    pnl = _signed_pnl(x, r, side=side)
    tr_fee = _fee_pack(pnl[train & np.isfinite(pnl)])
    ho_fee = _fee_pack(pnl[hold & np.isfinite(pnl)])
    ev_plus = survives_holdout_rule(
        train_fee_on_mean=float(tr_fee["fee_on_maker_mean"]),
        holdout_fee_on_mean=float(ho_fee["fee_on_maker_mean"]),
        holdout_tstat=abs(ht) if math.isfinite(ht) else float("nan"),
        holdout_n=int(ho_fee["n"]),
    ) and bool(matched) and math.isfinite(ht) and abs(ht) >= TSTAT_MIN

    tau_rows: list[dict[str, Any]] = []
    for tau in TAU_ABS:
        t_pnl = _tau_pnl(x, r, tau=tau, side=side)
        t_tr = _fee_pack(t_pnl[train & np.isfinite(t_pnl)])
        t_ho = _fee_pack(t_pnl[hold & np.isfinite(t_pnl)])
        tau_rows.append(
            {
                "tau": float(tau),
                "train": t_tr,
                "holdout": t_ho,
                "survives": survives_holdout_rule(
                    train_fee_on_mean=float(t_tr["fee_on_maker_mean"]),
                    holdout_fee_on_mean=float(t_ho["fee_on_maker_mean"]),
                    holdout_tstat=abs(ht) if math.isfinite(ht) else float("nan"),
                    holdout_n=int(t_ho["n"]),
                )
                and bool(matched)
                and math.isfinite(ht)
                and abs(ht) >= TSTAT_MIN,
            }
        )

    return {
        "family": family,
        "feature": feature,
        "horizon": int(horizon),
        "side": side,
        "train": {
            "n": int(tr["n"]),
            "beta": tb,
            "t_hac": tt,
            "t_iid": float(tr["t_iid"].get(feature, float("nan"))),
            "r2": float(tr["r2"]),
            "fee": tr_fee,
        },
        "holdout_refit": {
            "n": int(ho["n"]),
            "beta": hb,
            "t_hac": ht,
            "t_iid": float(ho["t_iid"].get(feature, float("nan"))),
            "r2": float(ho["r2"]),
            "fee": ho_fee,
        },
        "oos_r2": float(oos),
        "yhat_hit": _hit_rate(yhat, y_ho),
        "sign_match": matched,
        "ev_plus": bool(ev_plus),
        "corr_train": _corr_pair(x[train], r[train]),
        "corr_holdout": _corr_pair(x[hold], r[hold]),
        "bins_holdout": _bin_rows(x[hold], r[hold]),
        "tau": tau_rows,
    }


def family_verdict(models: Sequence[dict[str, Any]], family: str) -> dict[str, Any]:
    rows = [m for m in models if m.get("family") == family]
    hits = [m for m in rows if m.get("ev_plus")]
    return {
        "family": family,
        "n_specs": len(rows),
        "n_pass": len(hits),
        "verdict": "PASS" if hits else "FAIL",
        "hits": [
            {
                "feature": h["feature"],
                "horizon": h["horizon"],
                "holdout_t_hac": h["holdout_refit"]["t_hac"],
                "holdout_fee_on_maker_mean": h["holdout_refit"]["fee"]["fee_on_maker_mean"],
            }
            for h in hits
        ],
        "consumer": CONSUMER_HINT.get(family, "none") if hits else "none",
    }


def run_scan(
    panel: pd.DataFrame,
    *,
    availability: dict[str, Any] | None = None,
    horizons: Sequence[int] = HORIZONS,
    train_frac: float = TRAIN_FRAC,
    families: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    fams = families or FAMILY_FEATURES
    max_h = max(int(h) for h in horizons)
    work = panel.copy()
    ready = work["close"].notna() & work[f"r_{max_h}"].notna()
    work = work.loc[ready].reset_index(drop=True)
    n = len(work)
    train, hold = time_split_mask(n, train_frac=train_frac, purge_bars=max_h, max_horizon=max_h)

    models: list[dict[str, Any]] = []
    avail_fams = (availability or {}).get("families") or {}
    for family, cols in fams.items():
        meta = avail_fams.get(family) or {"available": True}
        if meta.get("available") is False:
            continue
        for col in cols:
            if col not in work.columns:
                continue
            for h in horizons:
                row = fit_feature(work, feature=col, family=family, horizon=int(h), train=train, hold=hold)
                if row is not None:
                    models.append(row)

    verdicts = [family_verdict(models, fam) for fam in fams]
    survivors = [v for v in verdicts if v["verdict"] == "PASS" and v["family"] != "control_atr_z"]
    z_rows = [m for m in models if m["feature"] == "z"]
    z_null = not any(m.get("ev_plus") for m in z_rows)

    ts = work["ts_ms"].to_numpy() if "ts_ms" in work.columns else np.array([])
    tape = {
        "source": "hyperliquid CH 1m last-in-bar (books+trades+contexts)",
        "coin": "HYPE",
        "n_raw": int(len(panel)),
        "n_ready": n,
        "train_n": int(train.sum()),
        "holdout_n": int(hold.sum()),
        "purge_bars": int(max_h),
        "start_ms": int(ts.min()) if ts.size else None,
        "end_ms": int(ts.max()) if ts.size else None,
        "start_iso": _ms_to_iso(int(ts.min())) if ts.size else None,
        "end_iso": _ms_to_iso(int(ts.max())) if ts.size else None,
        "hours": float((int(ts.max()) - int(ts.min())) / 3_600_000.0) if ts.size else 0.0,
        "close_start": float(work["close"].iloc[0]) if n else None,
        "close_end": float(work["close"].iloc[-1]) if n else None,
        "train_start_iso": _ms_to_iso(int(ts[train][0])) if train.any() else None,
        "train_end_iso": _ms_to_iso(int(ts[train][-1])) if train.any() else None,
        "holdout_start_iso": _ms_to_iso(int(ts[hold][0])) if hold.any() else None,
        "holdout_end_iso": _ms_to_iso(int(ts[hold][-1])) if hold.any() else None,
    }

    headline = (
        "No family cleared EV+ on this tape."
        if not survivors
        else "Survivors: " + ", ".join(v["family"] for v in survivors) + "."
    )
    if z_rows:
        headline += " ATR z control " + ("rejects (pipeline still kills junk)." if z_null else "UNEXPECTED PASS.")

    next_consumer = None
    if survivors:
        next_consumer = "; ".join(f"{v['family']}: {v['consumer']}" for v in survivors)

    return {
        "tape": tape,
        "availability": availability or {},
        "params": {
            "horizons_min": list(horizons),
            "train_frac": float(train_frac),
            "n_floor": N_FLOOR,
            "tstat_min": TSTAT_MIN,
            "maker_fee_bps": MAKER_FEE_BPS,
            "taker_fee_bps": TAKER_FEE_BPS,
            "hac": "Newey–West Bartlett; lags = horizon (1m bars). Overlapping 15m/60m not iid.",
            "returns": "r_h = close[t+h]/close[t] - 1 at bar close (last mid, else last trade).",
            "note": (
                "No maker-fill bar sim for these families (slow_trend_atr is ATR-quote only). "
                "Fee-on is 2× maker/taker on mid-horizon r, same constants as slow_trend_atr."
            ),
        },
        "models": models,
        "family_verdicts": verdicts,
        "survivors": survivors,
        "control_z_null": z_null,
        "headline": headline,
        "next_consumer": next_consumer,
        "skipped": dict(SKIPPED_FAMILIES),
    }


def render_markdown(payload: dict[str, Any]) -> str:
    tape = payload.get("tape") or {}
    avail = (payload.get("availability") or {}).get("families") or {}
    tables = (payload.get("availability") or {}).get("tables") or {}
    models = payload.get("models") or []
    verdicts = payload.get("family_verdicts") or []
    params = payload.get("params") or {}

    lines = [
        "# HYPE MM alternative signal scan (research)",
        "",
        "Orthogonal families vs ATR/HMA/EWMA (inventory/width only). "
        "**Not** a quote-model promote. No LIVE / paper.",
        "",
        payload.get("headline") or "",
        "",
        "## Data availability",
        "",
    ]
    avail_rows = []
    for fam in ("book", "flow", "derivs", "control_atr_z", "liquidation", "oi_change"):
        meta = avail.get(fam) or {}
        flag = "yes" if meta.get("available") else "no"
        avail_rows.append([fam, flag, str(meta.get("n") or ""), (meta.get("reason") or "")[:90]])
    lines += _md_table(["family", "tape", "n", "note"], avail_rows)
    lines += ["", "CH `perp:HYPE` tables:", ""]
    trows = []
    for name, rec in tables.items():
        trows.append(
            [name, rec.get("n"), rec.get("min_iso") or "", rec.get("max_iso") or ""]
        )
    if trows:
        lines += _md_table(["table", "n", "min", "max"], trows)
        lines.append("")

    lines += [
        "## Tape",
        "",
        f"- Source: `{tape.get('source')}`",
        f"- Window: `{tape.get('start_iso')}` → `{tape.get('end_iso')}` "
        f"({tape.get('n_raw')} raw 1m, {tape.get('n_ready')} ready, {tape.get('hours'):.1f} h)"
        if tape.get("hours") is not None
        else f"- Window: `{tape.get('start_iso')}` → `{tape.get('end_iso')}`",
        f"- Close: `{_fmt(tape.get('close_start'), 3)}` → `{_fmt(tape.get('close_end'), 3)}`",
        f"- Split: train `{tape.get('train_start_iso')}` → `{tape.get('train_end_iso')}` "
        f"(n={tape.get('train_n')}); purge {tape.get('purge_bars')} bars; "
        f"holdout `{tape.get('holdout_start_iso')}` → `{tape.get('holdout_end_iso')}` "
        f"(n={tape.get('holdout_n')})",
        "",
        "## Method",
        "",
        "- Features at bar **close** only (last L2 / last context / trades inside the minute).",
        f"- Targets: `r_h = close[t+h]/close[t] - 1` at h ∈ {params.get('horizons_min')}.",
        "- OLS with intercept. Headline SEs are Newey–West HAC (Bartlett, lags = horizon).",
        f"- EV+ only if holdout fee-on maker mean > 0, HAC |t| ≥ {params.get('tstat_min')}, "
        f"n ≥ {params.get('n_floor')}, train/holdout β same sign.",
        f"- Fees: maker {params.get('maker_fee_bps')} bp / taker {params.get('taker_fee_bps')} bp "
        "(round-trip subtracted from mid r). No maker-fill sim for these families.",
        "- ATR `z` is a cheap **negative control** (do not re-run the full ATR EV memo).",
        "",
        "## Family verdicts",
        "",
    ]
    vrows = []
    for v in verdicts:
        hits = v.get("hits") or []
        hit_s = ", ".join(f"{h['feature']}@{h['horizon']}m" for h in hits) or "—"
        vrows.append([v["family"], v["verdict"], v["n_pass"], v.get("consumer") or "none", hit_s])
    lines += _md_table(["family", "verdict", "n_pass", "next consumer", "hits"], vrows)
    lines += ["", f"**Next consumer:** {payload.get('next_consumer') or 'none'}", ""]

    skipped = payload.get("skipped") or {}
    if skipped:
        lines += ["## Skipped (no tape)", ""]
        for k, reason in skipped.items():
            lines.append(f"- **{k}:** {reason}")
        lines.append("")

    lines += [
        "## OLS + HAC (r ~ feature)",
        "",
        "β > 0 leans with the feature; β < 0 fades. t is HAC. Fee-on uses sign(train β)·sign(x)·r.",
        "",
    ]
    orows = []
    for m in models:
        tr, ho = m["train"], m["holdout_refit"]
        orows.append(
            [
                m["family"],
                m["feature"],
                m["horizon"],
                tr["n"],
                _fmt_beta(tr["beta"]),
                _fmt(tr["t_hac"], 2),
                _fmt(tr["r2"], 4),
                ho["n"],
                _fmt_beta(ho["beta"]),
                _fmt(ho["t_hac"], 2),
                _fmt(m["oos_r2"], 4),
                _fmt_bool(m["sign_match"]),
                _fmt_beta(ho["fee"]["fee_on_maker_mean"]),
                _fmt_bool(m["ev_plus"]),
            ]
        )
    lines += _md_table(
        [
            "family",
            "feature",
            "h",
            "train n",
            "train β",
            "t_HAC",
            "R²",
            "HO n",
            "HO β",
            "HO t_HAC",
            "OOS R²",
            "sign",
            "HO fee-on",
            "EV+",
        ],
        orows,
    )
    lines += ["", "iid t is omitted on purpose — overlapping 15m/60m inflates it.", ""]

    lines += ["## |x| > τ signed fee-on (maker, holdout)", "",]
    trows = []
    for m in models:
        for tau in m.get("tau") or []:
            ho = tau["holdout"]
            trows.append(
                [
                    m["family"],
                    m["feature"],
                    m["horizon"],
                    tau["tau"],
                    ho["n"],
                    _fmt_beta(ho["fee_on_maker_mean"]),
                    _fmt(ho["fee_on_maker_tstat"], 2),
                    _fmt_bool(tau["survives"]),
                ]
            )
    lines += _md_table(
        ["family", "feature", "h", "τ", "n", "fee-on", "t", "survives"],
        trows,
    )

    arts = payload.get("artifacts") or {}
    lines += [
        "",
        "## Closest misses (still FAIL)",
        "",
        "OLS HAC can light up while fee-on stays negative — that is not EV+.",
        "",
    ]
    near = []
    for m in models:
        ho, tr = m["holdout_refit"], m["train"]
        ht = ho.get("t_hac")
        fee = (ho.get("fee") or {}).get("fee_on_maker_mean")
        tfee = (tr.get("fee") or {}).get("fee_on_maker_mean")
        if m.get("ev_plus"):
            continue
        if (ht is not None and abs(float(ht)) >= 1.8) or (fee is not None and float(fee) > 0):
            near.append(
                f"- `{m['family']}.{m['feature']}` {m['horizon']}m: "
                f"HO t={float(ht):+.2f}, train fee-on={(float(tfee)*1e4):+.2f} bp, "
                f"HO fee-on={(float(fee)*1e4):+.2f} bp."
            )
    lines += (near or ["- none"]) + [""]

    lines += [
        "",
        "## Caveats",
        "",
        "- CH tape is Aug 6–13 (mid ~53–59). It does **not** overlap the Aug 18+ public-candle ATR memo or the live paper soak.",
        "- Last-in-bar L2 / context is still optimistic vs live queue / latency.",
        "- Funding is slow vs 5–60m; a PASS on raw funding would be treated as carry, not microstructure.",
        "- Linear EV ≠ a join quote. Autopsy lesson: do not put a mid offset under join.",
        "",
        "## Artifacts",
        "",
        f"- JSON: `{arts.get('json', '')}`",
        f"- MD: `{arts.get('md', '')}`",
        f"- PNG: `{arts.get('png_tstat', '')}`, `{arts.get('png_feeon', '')}`",
        "",
        "No LIVE / paper. No commits from this runner.",
        "",
    ]
    return "\n".join(lines)


def plot_scan(payload: dict[str, Any], out_dir: Path) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = payload.get("models") or []
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    if not models:
        return paths

    def _grouped(ax, key: str, ylabel: str, title: str) -> None:
        feats = sorted({(m["family"], m["feature"]) for m in models})
        xs = np.arange(len(feats))
        width = 0.25
        for i, h in enumerate(HORIZONS):
            vals = []
            for fam, feat in feats:
                hit = next(
                    (m for m in models if m["family"] == fam and m["feature"] == feat and m["horizon"] == h),
                    None,
                )
                if not hit:
                    vals.append(float("nan"))
                    continue
                if key == "t_hac":
                    vals.append(float(hit["holdout_refit"]["t_hac"]))
                else:
                    vals.append(float(hit["holdout_refit"]["fee"]["fee_on_maker_mean"]) * 1e4)
            ax.bar(xs + (i - 1) * width, vals, width, label=f"{h}m")
        ax.axhline(0.0, color="k", lw=0.6)
        if key == "t_hac":
            ax.axhline(TSTAT_MIN, color="0.5", ls="--", lw=0.7)
            ax.axhline(-TSTAT_MIN, color="0.5", ls="--", lw=0.7)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{f[0][:3]}.{f[1]}" for f in feats], rotation=55, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)

    fig, ax = plt.subplots(figsize=(12, 5))
    _grouped(ax, "t_hac", "holdout HAC t", "Holdout HAC t (r ~ feature)")
    fig.tight_layout()
    p1 = out_dir / "holdout_t_hac.png"
    fig.savefig(p1, dpi=120)
    plt.close(fig)
    paths["png_tstat"] = str(p1)

    fig, ax = plt.subplots(figsize=(12, 5))
    _grouped(ax, "feeon", "holdout maker fee-on (bp)", "Holdout signed fee-on (maker, bp)")
    fig.tight_layout()
    p2 = out_dir / "holdout_fee_on.png"
    fig.savefig(p2, dpi=120)
    plt.close(fig)
    paths["png_feeon"] = str(p2)
    return paths


def load_or_build_panel(
    *,
    cache_dir: Path,
    instrument_key: str = INSTRUMENT_KEY,
    force: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    panel_path = cache_dir / "panel_1m.parquet"
    avail = probe_availability(instrument_key=instrument_key)
    if panel_path.is_file() and not force:
        panel = pd.read_parquet(panel_path)
        return panel, avail

    client = make_client()
    books = load_ch_books_1m(instrument_key=instrument_key, client=client) if avail["families"]["book"]["available"] else pd.DataFrame()
    trades = (
        load_ch_trades_1m(instrument_key=instrument_key, client=client)
        if avail["families"]["flow"]["available"]
        else pd.DataFrame()
    )
    ctx = (
        load_ch_contexts_1m(instrument_key=instrument_key, client=client)
        if avail["families"]["derivs"]["available"]
        else pd.DataFrame()
    )
    if not books.empty:
        books.to_parquet(cache_dir / "books_1m.parquet", index=False)
    if not trades.empty:
        trades.to_parquet(cache_dir / "trades_1m.parquet", index=False)
    if not ctx.empty:
        ctx.to_parquet(cache_dir / "contexts_1m.parquet", index=False)
    panel = assemble_alt_panel(books, trades, ctx)
    if not panel.empty:
        panel.to_parquet(panel_path, index=False)
    return panel, avail


def main(argv: Sequence[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    default_out = here / "out" / "alt_signal_scan"
    default_md = here / "ALT_SIGNAL_SCAN.md"
    ap = argparse.ArgumentParser(description="HYPE MM alt-signal scan (research)")
    ap.add_argument("--out-dir", default=str(default_out))
    ap.add_argument("--md", default=str(default_md))
    ap.add_argument("--force-reload", action="store_true")
    ap.add_argument("--instrument", default=INSTRUMENT_KEY)
    args = ap.parse_args(list(argv) if argv is not None else None)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    panel, avail = load_or_build_panel(
        cache_dir=out_dir, instrument_key=args.instrument, force=args.force_reload
    )
    if panel.empty:
        raise SystemExit("no 1m panel (CH books/trades/contexts empty)")
    payload = run_scan(panel, availability=avail)
    plots = plot_scan(payload, out_dir)
    json_out = out_dir / "alt_signal_scan.json"
    md_out = Path(args.md)
    payload["artifacts"] = {
        "json": str(json_out),
        "md": str(md_out),
        "panel": str(out_dir / "panel_1m.parquet"),
        **plots,
    }
    json_out.write_text(json.dumps(json_ready(payload), indent=2), encoding="utf-8")
    md_out.write_text(render_markdown(payload), encoding="utf-8")
    summary = {
        "ok": True,
        "headline": payload["headline"],
        "tape": f"{payload['tape'].get('start_iso')} -> {payload['tape'].get('end_iso')} "
        f"n={payload['tape'].get('n_ready')}",
        "families_with_data": [
            k
            for k, v in ((avail.get("families") or {}).items())
            if v.get("available")
        ],
        "survivors": payload.get("survivors"),
        "next_consumer": payload.get("next_consumer"),
        "control_z_null": payload.get("control_z_null"),
        "json": str(json_out),
        "md": str(md_out),
    }
    print(json.dumps(json_ready(summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
