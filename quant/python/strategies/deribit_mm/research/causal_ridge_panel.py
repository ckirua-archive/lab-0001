"""Causal BTC-PERPETUAL feature/label panel for ridge fair-value research.

Leakage-safe helpers only — no LIVE / paper wiring. Emits one decision row per
BTC-PERPETUAL book event (optional stride) with explicit ``feature_ts`` /
``label_ts`` for 1s and 5s mid-return targets.

Frozen CH tape window (plan)::

    2026-08-06 10:32 UTC → 2026-08-11 09:00 UTC
    train / validation / holdout with 6s purge at every boundary.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from deribit_mm.strategy.basis_features import (
    BasisEwma,
    basis_bps,
    book_imbalance,
    microprice,
)
from deribit_mm.strategy.mo_alpha import MoAlphaConfig, MoAlphaTracker
from deribit_mm.strategy.vol_widen import mid_range_bps, mid_rv_bps

BP = 1e-4
INSTRUMENT = "BTC-PERPETUAL"
INSTRUMENT_KEY = "future:BTC-PERPETUAL"
BINANCE_SYMBOL = "BTCUSDT"

# Plan-locked UTC window / splits.
TAPE_START = datetime(2026, 8, 6, 10, 32, 0, tzinfo=timezone.utc)
TAPE_END = datetime(2026, 8, 11, 9, 0, 0, tzinfo=timezone.utc)
TRAIN_END = datetime(2026, 8, 8, 23, 59, 59, tzinfo=timezone.utc)
VAL_START = datetime(2026, 8, 9, 0, 0, 0, tzinfo=timezone.utc)
VAL_END = datetime(2026, 8, 9, 23, 59, 59, tzinfo=timezone.utc)
HOLDOUT_START = datetime(2026, 8, 10, 0, 0, 0, tzinfo=timezone.utc)

PURGE_S = 6.0  # 5s max label + 1s quote latency
BINANCE_MAX_AGE_S = 5.0  # matches DERIBIT_MM_BINANCE_STALE_S default
BASIS_EWMA_HALFLIFE_S = 30.0
BOOK_STRIDE_MS = 200
BINANCE_STRIDE_MS = 200
DEFAULT_DECISION_STRIDE_MS = 1_000
RV_WINDOW_S = 5.0
EWMA_VOL_W = 0.06  # engine-style EWMA weight on annualized var
SECONDS_IN_YEAR = 365.0 * 24.0 * 3600.0
VOL_PRIOR = 0.8

FEATURE_COLUMNS: tuple[str, ...] = (
    "microprice_disp_bps",
    "l1_imbalance",
    "spread_bps",
    "basis_bps",
    "basis_ewma_resid_bps",
    "binance_age_s",
    "binance_stale",
    "mo_alpha",
    "flow_imbalance",
    "ret_1s_bps",
    "ret_3s_bps",
    "ret_10s_bps",
    "trade_intensity_1s",
    "trade_intensity_3s",
    "trade_intensity_10s",
    "rv_bps",
    "range_bps",
    "risk_score",
    "ewma_sigma",
    "missing_binance",
    "missing_sizes",
    "missing_trades",
)

ENV_PATH = Path.home() / ".env"
OUT_DIR = Path(__file__).resolve().parent / "out" / "causal_ridge_panel"


def _utc_ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def _utc_s(dt: datetime) -> float:
    return float(dt.timestamp())


TAPE_START_MS = _utc_ms(TAPE_START)
TAPE_END_MS = _utc_ms(TAPE_END)
TRAIN_END_MS = _utc_ms(TRAIN_END)
VAL_START_MS = _utc_ms(VAL_START)
VAL_END_MS = _utc_ms(VAL_END)
HOLDOUT_START_MS = _utc_ms(HOLDOUT_START)

SPLIT_BOUNDARIES_S: tuple[float, ...] = (
    _utc_s(VAL_START),
    _utc_s(HOLDOUT_START),
)


@dataclass(frozen=True)
class MidSample:
    ts: float
    mid: float


def load_dotenv(path: Path | None = None) -> dict[str, str]:
    out: dict[str, str] = {}
    p = path or ENV_PATH
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _ch_client(database: str = "deribit_btc"):
    from clickhouse_driver import Client

    env = load_dotenv()
    return Client(
        host=env["CLICKHOUSE_HOST"],
        port=int(env.get("CLICKHOUSE_PORT", "9000")),
        user=env["CLICKHOUSE_USER"],
        password=env["CLICKHOUSE_PASSWORD"],
        database=database,
        connect_timeout=5,
        settings={"receive_timeout": 600},
    )


def parse_bbo_sz(
    bids_json: str, asks_json: str
) -> tuple[float, float, float, float] | None:
    try:
        bids = json.loads(bids_json)
        asks = json.loads(asks_json)
    except (TypeError, json.JSONDecodeError):
        return None
    if not bids or not asks:
        return None
    bid = float(bids[0]["price"])
    ask = float(asks[0]["price"])
    bid_sz = float(bids[0].get("size", 0.0) or 0.0)
    ask_sz = float(asks[0].get("size", 0.0) or 0.0)
    if not (bid > 0.0 and ask > 0.0 and ask >= bid):
        return None
    return bid, ask, bid_sz, ask_sz


def asof_join(
    query_ts_ms: np.ndarray | Sequence[int],
    ref_ts_ms: np.ndarray | Sequence[int],
    ref_values: np.ndarray | Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Last observation at or before each query timestamp.

    Returns ``(values, ages_s)``. Missing left side → NaN value and +inf age.
    """
    q = np.asarray(query_ts_ms, dtype=np.int64)
    rts = np.asarray(ref_ts_ms, dtype=np.int64)
    rval = np.asarray(ref_values, dtype=float)
    n = len(q)
    out = np.full(n, np.nan, dtype=float)
    age = np.full(n, np.inf, dtype=float)
    if len(rts) == 0 or len(rts) != len(rval):
        return out, age
    order = np.argsort(rts, kind="mergesort")
    rts = rts[order]
    rval = rval[order]
    idx = np.searchsorted(rts, q, side="right") - 1
    ok = idx >= 0
    out[ok] = rval[idx[ok]]
    age[ok] = (q[ok].astype(float) - rts[idx[ok]].astype(float)) / 1000.0
    return out, age


def reject_stale_binance(
    binance_mid: np.ndarray | Sequence[float | None],
    age_s: np.ndarray | Sequence[float],
    *,
    max_age_s: float = BINANCE_MAX_AGE_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-out stale / missing Binance mids; return ``(clean_mid, stale_flag)``."""
    mid = np.asarray(binance_mid, dtype=float)
    age = np.asarray(age_s, dtype=float)
    stale = (~np.isfinite(mid)) | (mid <= 0.0) | (~np.isfinite(age)) | (age > float(max_age_s))
    clean = mid.copy()
    clean[stale] = np.nan
    return clean, stale.astype(float)


def boundary_purge_mask(
    feature_ts_s: np.ndarray | Sequence[float],
    label_ts_s: np.ndarray | Sequence[float],
    *,
    boundaries_s: Sequence[float] = SPLIT_BOUNDARIES_S,
    purge_s: float = PURGE_S,
) -> np.ndarray:
    """True = keep. Drops rows near split boundaries or whose label crosses one."""
    ft = np.asarray(feature_ts_s, dtype=float)
    lt = np.asarray(label_ts_s, dtype=float)
    keep = np.isfinite(ft) & np.isfinite(lt) & (lt >= ft)
    purge = max(0.0, float(purge_s))
    for b in boundaries_s:
        bb = float(b)
        near = (np.abs(ft - bb) < purge) | (np.abs(lt - bb) < purge)
        crosses = (ft < bb) & (lt > bb)
        keep &= ~(near | crosses)
    return keep


def assign_split(
    feature_ts_s: float,
    *,
    tape_start_s: float | None = None,
    train_end_s: float | None = None,
    val_start_s: float | None = None,
    val_end_s: float | None = None,
    holdout_start_s: float | None = None,
    tape_end_s: float | None = None,
) -> str | None:
    """Map feature timestamp → train/validation/holdout (pre-purge)."""
    t = float(feature_ts_s)
    t0 = _utc_s(TAPE_START) if tape_start_s is None else float(tape_start_s)
    tr_end = _utc_s(TRAIN_END) if train_end_s is None else float(train_end_s)
    v0 = _utc_s(VAL_START) if val_start_s is None else float(val_start_s)
    v1 = _utc_s(VAL_END) if val_end_s is None else float(val_end_s)
    h0 = _utc_s(HOLDOUT_START) if holdout_start_s is None else float(holdout_start_s)
    t1 = _utc_s(TAPE_END) if tape_end_s is None else float(tape_end_s)
    if t0 <= t <= tr_end:
        return "train"
    if v0 <= t <= v1:
        return "validation"
    if h0 <= t <= t1:
        return "holdout"
    return None


def forward_mid_return_bps(
    mid_ts_ms: np.ndarray,
    mid: np.ndarray,
    feature_ts_ms: np.ndarray,
    *,
    horizon_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal forward mid return: mid at/after feature_ts+h vs mid at feature.

    Returns ``(ret_bps, label_obs_ts_ms)``.
    """
    mts = np.asarray(mid_ts_ms, dtype=np.int64)
    mpx = np.asarray(mid, dtype=float)
    fts = np.asarray(feature_ts_ms, dtype=np.int64)
    order = np.argsort(mts, kind="mergesort")
    mts = mts[order]
    mpx = mpx[order]
    h_ms = max(1, int(round(float(horizon_s) * 1000.0)))
    n = len(fts)
    ret = np.full(n, np.nan, dtype=float)
    lab = np.full(n, -1, dtype=np.int64)
    if len(mts) == 0:
        return ret, lab
    i0 = np.searchsorted(mts, fts, side="right") - 1
    i1 = np.searchsorted(mts, fts + h_ms, side="right") - 1
    for i in range(n):
        a = int(i0[i])
        b = int(i1[i])
        if a < 0 or b < 0 or b >= len(mpx) or a >= len(mpx):
            continue
        m0 = float(mpx[a])
        m1 = float(mpx[b])
        if not (m0 > 0.0 and m1 > 0.0 and math.isfinite(m0) and math.isfinite(m1)):
            continue
        if int(mts[b]) < int(fts[i]) + h_ms // 2:
            continue
        ret[i] = (m1 / m0 - 1.0) / BP
        lab[i] = int(mts[b])
    return ret, lab


def assert_no_timestamp_inversion(
    feature_ts: np.ndarray | Sequence[float],
    label_ts: np.ndarray | Sequence[float],
) -> None:
    ft = np.asarray(feature_ts, dtype=float)
    lt = np.asarray(label_ts, dtype=float)
    ok = np.isfinite(ft) & np.isfinite(lt)
    if not np.any(ok):
        return
    if np.any(lt[ok] < ft[ok]):
        raise AssertionError("label_ts precedes feature_ts (timestamp inversion)")


def load_perp_books_trades(
    *,
    t0_ms: int = TAPE_START_MS,
    t1_ms: int = TAPE_END_MS,
    book_stride_ms: int = BOOK_STRIDE_MS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load BTC-PERPETUAL books (with sizes) + trades from ClickHouse."""
    client = _ch_client("deribit_btc")
    t_load = time.time()
    book_rows = client.execute(
        f"""
        SELECT
            intDiv(coalesce(exchange_ts_ms, received_at_ms), {int(book_stride_ms)})
                * {int(book_stride_ms)} AS ts,
            argMax(bids_json, coalesce(exchange_ts_ms, received_at_ms)) AS bids_json,
            argMax(asks_json, coalesce(exchange_ts_ms, received_at_ms)) AS asks_json
        FROM book_snapshots
        WHERE instrument_key = '{INSTRUMENT_KEY}'
          AND received_at_ms >= {int(t0_ms)}
          AND received_at_ms <= {int(t1_ms)}
        GROUP BY ts
        ORDER BY ts
        """
    )
    trade_rows = client.execute(
        f"""
        SELECT coalesce(exchange_ts_ms, received_at_ms) AS ts,
               toFloat64(price) AS price,
               toFloat64(size) AS size,
               side
        FROM trades
        WHERE instrument_key = '{INSTRUMENT_KEY}'
          AND received_at_ms >= {int(t0_ms)}
          AND received_at_ms <= {int(t1_ms)}
        ORDER BY ts
        """
    )
    books: list[dict[str, Any]] = []
    for ts, bj, aj in book_rows:
        parsed = parse_bbo_sz(bj, aj)
        if parsed is None:
            continue
        bid, ask, bid_sz, ask_sz = parsed
        books.append(
            {
                "ts_ms": int(ts),
                "instrument": INSTRUMENT,
                "bid": bid,
                "ask": ask,
                "bid_sz": bid_sz,
                "ask_sz": ask_sz,
                "mid": 0.5 * (bid + ask),
            }
        )
    trades = [
        {
            "ts_ms": int(ts),
            "instrument": INSTRUMENT,
            "price": float(px),
            "size": float(sz),
            "side": str(side),
        }
        for ts, px, sz, side in trade_rows
    ]
    meta = {
        "t0_ms": int(t0_ms),
        "t1_ms": int(t1_ms),
        "n_books": len(books),
        "n_trades": len(trades),
        "load_s": time.time() - t_load,
        "instrument": INSTRUMENT,
        "source": "ClickHouse deribit_btc BTC-PERPETUAL",
    }
    return pd.DataFrame(books), pd.DataFrame(trades), meta


def load_binance_mids(
    t0_ms: int = TAPE_START_MS,
    t1_ms: int = TAPE_END_MS,
    *,
    stride_ms: int = BINANCE_STRIDE_MS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    client = _ch_client("binance")
    t_load = time.time()
    try:
        rows = client.execute(
            f"""
            SELECT
                intDiv(coalesce(exchange_ts_ms, received_at_ms), {int(stride_ms)})
                    * {int(stride_ms)} AS ts,
                avg(
                    (
                        JSONExtractFloat(bids_json, 1, 'price')
                        + JSONExtractFloat(asks_json, 1, 'price')
                    ) / 2
                ) AS mid
            FROM book_snapshots
            WHERE symbol = '{BINANCE_SYMBOL}'
              AND received_at_ms >= {int(t0_ms)}
              AND received_at_ms <= {int(t1_ms)}
            GROUP BY ts
            HAVING mid > 0
            ORDER BY ts
            """
        )
    except Exception as exc:  # noqa: BLE001
        return pd.DataFrame(columns=["ts_ms", "mid"]), {
            "status": "blocked",
            "blocker": f"{type(exc).__name__}: {exc}",
            "load_s": time.time() - t_load,
        }
    if not rows:
        return pd.DataFrame(columns=["ts_ms", "mid"]), {
            "status": "blocked",
            "blocker": f"no {BINANCE_SYMBOL} in [{t0_ms},{t1_ms}]",
            "load_s": time.time() - t_load,
        }
    df = pd.DataFrame({"ts_ms": [int(r[0]) for r in rows], "mid": [float(r[1]) for r in rows]})
    return df, {
        "status": "ok",
        "symbol": BINANCE_SYMBOL,
        "n": len(df),
        "load_s": time.time() - t_load,
        "source": "ClickHouse binance.book_snapshots (BTCUSDT mid)",
    }


def _trail_return_bps(mid_hist: list[MidSample], now_s: float, window_s: float) -> float:
    if not mid_hist:
        return float("nan")
    target = now_s - float(window_s)
    m0 = None
    for s in reversed(mid_hist):
        if s.ts <= target + 1e-12:
            m0 = s.mid
            break
    m1 = mid_hist[-1].mid
    if m0 is None or not (m0 > 0.0 and m1 > 0.0):
        return float("nan")
    return (m1 / m0 - 1.0) / BP


def _count_trades(
    trade_ts_s: np.ndarray,
    trade_side: Sequence[str],
    now_s: float,
    window_s: float,
) -> tuple[float, float, float]:
    """Return (n_buy, n_sell, intensity=count/window)."""
    if len(trade_ts_s) == 0:
        return 0.0, 0.0, 0.0
    lo = now_s - float(window_s)
    i0 = int(np.searchsorted(trade_ts_s, lo, side="left"))
    i1 = int(np.searchsorted(trade_ts_s, now_s, side="right"))
    n_buy = 0.0
    n_sell = 0.0
    for i in range(i0, i1):
        s = str(trade_side[i]).strip().lower()
        if s in ("buy", "b", "bid", "1", "buyer", "aggressor_buy"):
            n_buy += 1.0
        elif s in ("sell", "s", "ask", "offer", "-1", "seller", "aggressor_sell"):
            n_sell += 1.0
    n = n_buy + n_sell
    intensity = n / max(1e-9, float(window_s))
    return n_buy, n_sell, intensity


def build_causal_panel(
    books: pd.DataFrame,
    trades: pd.DataFrame,
    binance: pd.DataFrame | None = None,
    *,
    decision_stride_ms: int = DEFAULT_DECISION_STRIDE_MS,
    binance_max_age_s: float = BINANCE_MAX_AGE_S,
    purge_s: float = PURGE_S,
    apply_splits: bool = True,
) -> pd.DataFrame:
    """Replay sorted events → one BTC-PERPETUAL decision row with features/labels."""
    if books is None or books.empty:
        return pd.DataFrame()
    b = books.sort_values("ts_ms").reset_index(drop=True)
    if "instrument" in b.columns:
        b = b.loc[b["instrument"] == INSTRUMENT].reset_index(drop=True)
    if b.empty:
        return pd.DataFrame()

    if trades is not None and len(trades):
        tr = trades.sort_values("ts_ms").reset_index(drop=True)
    else:
        tr = pd.DataFrame(columns=["ts_ms", "side", "size", "price"])
    if "instrument" in tr.columns and len(tr):
        tr = tr.loc[tr["instrument"] == INSTRUMENT].reset_index(drop=True)

    mid_ts = b["ts_ms"].to_numpy(dtype=np.int64)
    mid_px = b["mid"].to_numpy(dtype=float)

    bn_ts = np.array([], dtype=np.int64)
    bn_mid = np.array([], dtype=float)
    if binance is not None and len(binance):
        bn = binance.sort_values("ts_ms")
        bn_ts = bn["ts_ms"].to_numpy(dtype=np.int64)
        bn_mid = bn["mid"].to_numpy(dtype=float)

    stride = max(1, int(decision_stride_ms))
    buckets = (mid_ts // stride) * stride
    keep_idx: list[int] = []
    last_bucket = None
    for i, buck in enumerate(buckets):
        if last_bucket is None or buck != last_bucket:
            if last_bucket is not None:
                keep_idx.append(i - 1)
            last_bucket = int(buck)
    if len(buckets):
        keep_idx.append(len(buckets) - 1)
    dec_idx = np.asarray(keep_idx, dtype=np.int64)
    feat_ts = mid_ts[dec_idx]

    y1, lab1 = forward_mid_return_bps(mid_ts, mid_px, feat_ts, horizon_s=1.0)
    y5, lab5 = forward_mid_return_bps(mid_ts, mid_px, feat_ts, horizon_s=5.0)

    bn_raw, bn_age = asof_join(feat_ts, bn_ts, bn_mid)
    bn_clean, bn_stale = reject_stale_binance(bn_raw, bn_age, max_age_s=binance_max_age_s)

    trade_ts_ms = tr["ts_ms"].to_numpy(dtype=np.int64) if len(tr) else np.array([], dtype=np.int64)
    trade_ts_s = trade_ts_ms.astype(float) / 1000.0
    trade_sides = list(tr["side"].astype(str)) if len(tr) else []

    mo = MoAlphaTracker(
        MoAlphaConfig(enabled=True, kappa=1.0, eta_pos=1.0, eta_neg=1.0, skew_scale=0.0)
    )
    basis_ewma = BasisEwma(halflife_s=BASIS_EWMA_HALFLIFE_S)
    ewma_var = VOL_PRIOR**2
    last_mid_for_vol: float | None = None
    last_vol_ts_s: float | None = None

    mid_hist: list[MidSample] = []
    ti = 0
    rows: list[dict[str, Any]] = []
    book_i_by_ts = {int(mid_ts[i]): i for i in range(len(mid_ts))}

    for di, f_ms in enumerate(feat_ts):
        f_ms = int(f_ms)
        now_s = f_ms / 1000.0
        bi = int(book_i_by_ts[f_ms])
        bid = float(b.at[bi, "bid"])
        ask = float(b.at[bi, "ask"])
        mid = float(b.at[bi, "mid"])
        bid_sz = float(b.at[bi, "bid_sz"]) if "bid_sz" in b.columns else 0.0
        ask_sz = float(b.at[bi, "ask_sz"]) if "ask_sz" in b.columns else 0.0

        while ti < len(trade_ts_ms) and int(trade_ts_ms[ti]) <= f_ms:
            mo.push_aggressor(float(trade_ts_s[ti]), str(trade_sides[ti]))
            ti += 1

        mid_hist.append(MidSample(ts=now_s, mid=mid))
        cut = now_s - 30.0
        while mid_hist and mid_hist[0].ts < cut - 1e-12:
            mid_hist.pop(0)

        if (
            last_mid_for_vol is not None
            and last_vol_ts_s is not None
            and mid > 0.0
            and last_mid_for_vol > 0.0
        ):
            dt = max(1e-6, now_s - last_vol_ts_s)
            dx = mid / last_mid_for_vol - 1.0
            inst = min((dx * dx) / dt, 1.0) * SECONDS_IN_YEAR
            ewma_var = EWMA_VOL_W * inst + (1.0 - EWMA_VOL_W) * ewma_var
        last_mid_for_vol = mid
        last_vol_ts_s = now_s
        ewma_sigma = math.sqrt(max(0.0, ewma_var))

        mp = microprice(bid, ask, bid_sz, ask_sz)
        missing_sizes = 1.0 if (bid_sz + ask_sz) <= 0.0 else 0.0
        if mp is not None and mid > 0.0:
            micro_disp = (float(mp) / mid - 1.0) / BP
        else:
            micro_disp = 0.0
        imb = book_imbalance(bid_sz, ask_sz)
        l1_imb = float(imb) if imb is not None else 0.0
        spread_bps = ((ask - bid) / mid / BP) if mid > 0.0 else float("nan")

        bn_v = float(bn_clean[di]) if np.isfinite(bn_clean[di]) else None
        missing_bn = 1.0 if bn_v is None else 0.0
        stale_flag = float(bn_stale[di])
        age = float(bn_age[di]) if np.isfinite(bn_age[di]) else float("nan")
        bb = basis_bps(mid, bn_v)
        if bb is not None:
            ewma_b = basis_ewma.update(float(bb), ts_ms=f_ms)
            basis_v = float(bb)
            basis_resid = basis_v - float(ewma_b)
        else:
            basis_v = float("nan")
            basis_resid = float("nan")

        alpha = float(mo.alpha)
        nb1, ns1, inten1 = _count_trades(trade_ts_s, trade_sides, now_s, 1.0)
        _, _, inten3 = _count_trades(trade_ts_s, trade_sides, now_s, 3.0)
        _, _, inten10 = _count_trades(trade_ts_s, trade_sides, now_s, 10.0)
        flow_den = nb1 + ns1
        flow_imb = (nb1 - ns1) / flow_den if flow_den > 0.0 else 0.0
        missing_trades = 1.0 if flow_den <= 0.0 else 0.0

        ret1 = _trail_return_bps(mid_hist, now_s, 1.0)
        ret3 = _trail_return_bps(mid_hist, now_s, 3.0)
        ret10 = _trail_return_bps(mid_hist, now_s, 10.0)

        rv = mid_rv_bps(mid_hist, now=now_s, window_s=RV_WINDOW_S)
        rng = mid_range_bps(mid_hist, now=now_s, window_s=RV_WINDOW_S)
        risk = max(float(rv), float(rng))

        lab1_ms = int(lab1[di]) if int(lab1[di]) > 0 else f_ms + 1000
        lab5_ms = int(lab5[di]) if int(lab5[di]) > 0 else f_ms + 5000
        label_ts_1s_ms = f_ms + 1000
        label_ts_5s_ms = f_ms + 5000

        rows.append(
            {
                "feature_ts_ms": f_ms,
                "feature_ts_s": now_s,
                "mid": mid,
                "label_ts_1s_ms": label_ts_1s_ms,
                "label_ts_5s_ms": label_ts_5s_ms,
                "label_obs_ts_1s_ms": lab1_ms,
                "label_obs_ts_5s_ms": lab5_ms,
                "y_ret_1s_bps": float(y1[di]) if np.isfinite(y1[di]) else float("nan"),
                "y_ret_5s_bps": float(y5[di]) if np.isfinite(y5[di]) else float("nan"),
                "microprice_disp_bps": float(micro_disp),
                "l1_imbalance": float(l1_imb),
                "spread_bps": float(spread_bps),
                "basis_bps": basis_v,
                "basis_ewma_resid_bps": basis_resid,
                "binance_age_s": age,
                "binance_stale": stale_flag,
                "mo_alpha": alpha,
                "flow_imbalance": float(flow_imb),
                "ret_1s_bps": float(ret1),
                "ret_3s_bps": float(ret3),
                "ret_10s_bps": float(ret10),
                "trade_intensity_1s": float(inten1),
                "trade_intensity_3s": float(inten3),
                "trade_intensity_10s": float(inten10),
                "rv_bps": float(rv),
                "range_bps": float(rng),
                "risk_score": float(risk),
                "ewma_sigma": float(ewma_sigma),
                "missing_binance": missing_bn,
                "missing_sizes": missing_sizes,
                "missing_trades": missing_trades,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    assert_no_timestamp_inversion(df["feature_ts_ms"], df["label_ts_1s_ms"])
    assert_no_timestamp_inversion(df["feature_ts_ms"], df["label_ts_5s_ms"])

    keep = boundary_purge_mask(
        df["feature_ts_s"].to_numpy(),
        (df["feature_ts_ms"].to_numpy(dtype=np.int64) + 5000).astype(float) / 1000.0,
        purge_s=purge_s,
    )
    keep &= np.isfinite(df["y_ret_1s_bps"].to_numpy()) & np.isfinite(
        df["y_ret_5s_bps"].to_numpy()
    )
    df = df.loc[keep].reset_index(drop=True)

    if apply_splits and len(df):
        splits = [assign_split(float(t)) for t in df["feature_ts_s"].to_numpy()]
        df["split"] = splits
        df = df.loc[df["split"].notna()].reset_index(drop=True)

    return df


def save_panel(df: pd.DataFrame, out_dir: Path | None = None) -> Path:
    out = Path(out_dir) if out_dir is not None else OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    path = out / "panel.parquet"
    df.to_parquet(path, index=False)
    meta = {
        "n_rows": int(len(df)),
        "feature_columns": list(FEATURE_COLUMNS),
        "tape_start": TAPE_START.isoformat(),
        "tape_end": TAPE_END.isoformat(),
        "purge_s": PURGE_S,
        "binance_max_age_s": BINANCE_MAX_AGE_S,
        "splits": (
            df["split"].value_counts(dropna=False).to_dict() if "split" in df.columns else {}
        ),
        "path": str(path),
    }
    (out / "panel_meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    return path


def load_panel(path: Path | str | None = None) -> pd.DataFrame:
    """Load a previously saved causal panel parquet."""
    p = Path(path) if path is not None else OUT_DIR / "panel.parquet"
    return pd.read_parquet(p)


def build_and_save_from_ch(
    *,
    decision_stride_ms: int = DEFAULT_DECISION_STRIDE_MS,
    out_dir: Path | None = None,
) -> tuple[pd.DataFrame, Path, dict[str, Any]]:
    """End-to-end: CH load → causal panel → parquet under ``research/out/``."""
    books, trades, dmeta = load_perp_books_trades()
    bn, bmeta = load_binance_mids()
    df = build_causal_panel(
        books,
        trades,
        bn if bmeta.get("status") == "ok" else None,
        decision_stride_ms=decision_stride_ms,
    )
    path = save_panel(df, out_dir=out_dir)
    meta = {
        "deribit": dmeta,
        "binance": bmeta,
        "n_panel": int(len(df)),
        "path": str(path),
        "decision_stride_ms": int(decision_stride_ms),
    }
    return df, path, meta


__all__ = [
    "BINANCE_MAX_AGE_S",
    "FEATURE_COLUMNS",
    "HOLDOUT_START",
    "INSTRUMENT",
    "PURGE_S",
    "SPLIT_BOUNDARIES_S",
    "TAPE_END",
    "TAPE_START",
    "TRAIN_END",
    "VAL_END",
    "VAL_START",
    "asof_join",
    "assert_no_timestamp_inversion",
    "assign_split",
    "boundary_purge_mask",
    "build_and_save_from_ch",
    "build_causal_panel",
    "forward_mid_return_bps",
    "load_binance_mids",
    "load_panel",
    "load_perp_books_trades",
    "reject_stale_binance",
    "save_panel",
]
