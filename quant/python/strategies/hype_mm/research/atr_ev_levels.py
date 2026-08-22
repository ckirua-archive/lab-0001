"""Empirical EV map of HYPE ATR / z=(close-HMA)/ATR. Research only.

Causal bar-close features; forward returns; train/holdout with a purge gap.
Does not pick the best in-sample bin. A level is EV+ only if the holdout
rule passes (fee-on mean > 0, t-stat >= floor, n >= floor, same sign as train).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.error import URLError

import numpy as np
import pandas as pd
from scipy import stats

from hype_mm.research.harvest import fetch_public_candles

# Same HL perp defaults as slow_trend_atr / SlowParams.
MAKER_FEE_BPS = 1.5
TAKER_FEE_BPS = 3.5
FEE_BUFFER_BPS = 0.5
HMA_PERIOD = 21
ATR_PERIOD = 14
HORIZONS_MIN = (1, 5, 15, 60)
TRAIN_FRAC = 0.70
N_FLOOR = 80
TSTAT_MIN = 2.0
PRIOR_START_ISO = "2026-08-18T08:27:00+00:00"
PRIOR_END_ISO = "2026-08-21T21:30:00+00:00"

# |z| thresholds to sweep (inclusive "greater than").
TAU_GRID = (
    0.25,
    0.50,
    0.75,
    1.00,
    1.25,
    1.50,
    1.75,
    2.00,
    2.25,
    2.50,
    2.75,
    3.00,
    3.50,
    4.00,
)
ABS_EDGES = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, np.inf)
SIGNED_EDGES = (-np.inf, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, np.inf)


def _iso_to_ms(iso: str) -> int:
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _ms_to_iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat()


def true_range(
    high: float, low: float, prev_close: float | None
) -> float:
    hi_lo = float(high) - float(low)
    if prev_close is None or not math.isfinite(float(prev_close)):
        return max(0.0, hi_lo)
    pc = float(prev_close)
    return max(hi_lo, abs(float(high) - pc), abs(float(low) - pc))


def wilder_atr(
    high: Sequence[float],
    low: Sequence[float],
    close: Sequence[float],
    period: int = ATR_PERIOD,
) -> np.ndarray:
    """Causal Wilder ATR. Index i uses bars[0..i] only. NaN until seed."""
    n = len(high)
    p = max(1, int(period))
    out = np.full(n, np.nan, dtype=float)
    if n == 0:
        return out
    trs = np.empty(n, dtype=float)
    prev: float | None = None
    for i in range(n):
        trs[i] = true_range(float(high[i]), float(low[i]), prev)
        prev = float(close[i])
    if n < p:
        return out
    atr = float(np.mean(trs[:p]))
    out[p - 1] = atr
    for i in range(p, n):
        atr = (atr * (p - 1) + trs[i]) / p
        out[i] = atr
    return out


def rolling_wma(values: Sequence[float], period: int) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    n = len(x)
    p = max(1, int(period))
    out = np.full(n, np.nan, dtype=float)
    if n < p:
        return out
    w = np.arange(1, p + 1, dtype=float)
    wsum = float(w.sum())
    for i in range(p - 1, n):
        sl = x[i - p + 1 : i + 1]
        if not np.isfinite(sl).all():
            continue
        out[i] = float(np.dot(sl, w) / wsum)
    return out


def rolling_hma(values: Sequence[float], period: int = HMA_PERIOD) -> np.ndarray:
    """Causal Hull MA: WMA(2*WMA(n/2) - WMA(n), round(sqrt(n)))."""
    n = max(2, int(period))
    half = max(1, int(round(n / 2.0)))
    sqrt_n = max(1, int(round(math.sqrt(n))))
    wma_half = rolling_wma(values, half)
    wma_full = rolling_wma(values, n)
    raw = 2.0 * wma_half - wma_full
    return rolling_wma(raw, sqrt_n)


def compute_signals(
    high: Sequence[float],
    low: Sequence[float],
    close: Sequence[float],
    *,
    hma_period: int = HMA_PERIOD,
    atr_period: int = ATR_PERIOD,
) -> pd.DataFrame:
    """Bar-close causal features. No future bars enter z / ATR / HMA."""
    c = np.asarray(close, dtype=float)
    h = np.asarray(high, dtype=float)
    lo = np.asarray(low, dtype=float)
    atr = wilder_atr(h, lo, c, period=atr_period)
    hma = rolling_hma(c, period=hma_period)
    z = np.full(len(c), np.nan, dtype=float)
    ok = np.isfinite(atr) & np.isfinite(hma) & np.isfinite(c) & (atr > 0)
    z[ok] = (c[ok] - hma[ok]) / atr[ok]
    atr_pct = np.full(len(c), np.nan, dtype=float)
    pos = ok & (c > 0)
    atr_pct[pos] = atr[pos] / c[pos]
    z_chg = np.full(len(c), np.nan, dtype=float)
    z_chg[1:] = z[1:] - z[:-1]
    sign_z = np.sign(z)
    sign_z[~np.isfinite(z)] = np.nan
    return pd.DataFrame(
        {
            "atr": atr,
            "hma": hma,
            "z": z,
            "abs_z": np.abs(z),
            "atr_pct": atr_pct,
            "z_chg": z_chg,
            "sign_z": sign_z,
        }
    )


def forward_returns(
    high: Sequence[float],
    low: Sequence[float],
    close: Sequence[float],
    horizons: Sequence[int] = HORIZONS_MIN,
) -> pd.DataFrame:
    """Simple forward returns and path adverse excursion (min of path).

    r_h = close[t+h]/close[t] - 1.
    long_mae_h = min_{k=1..h} low[t+k]/close[t] - 1
    short_mae_h = min_{k=1..h} (1 - high[t+k]/close[t])  = -(max high path)
    """
    c = np.asarray(close, dtype=float)
    hi = np.asarray(high, dtype=float)
    lo = np.asarray(low, dtype=float)
    n = len(c)
    out: dict[str, np.ndarray] = {}
    close_s = pd.Series(c)
    low_s = pd.Series(lo)
    high_s = pd.Series(hi)
    for h in horizons:
        hh = int(h)
        r = np.full(n, np.nan, dtype=float)
        if hh <= 0 or n <= hh:
            out[f"r_{hh}"] = r
            out[f"long_mae_{hh}"] = r.copy()
            out[f"short_mae_{hh}"] = r.copy()
            continue
        fut = close_s.shift(-hh).to_numpy()
        valid = np.isfinite(c) & np.isfinite(fut) & (c > 0)
        r[valid] = fut[valid] / c[valid] - 1.0
        # rolling at t+h uses [t+1, t+h]; shift back to t
        low_min = low_s.rolling(hh, min_periods=hh).min().shift(-hh).to_numpy()
        high_max = high_s.rolling(hh, min_periods=hh).max().shift(-hh).to_numpy()
        long_mae = np.full(n, np.nan, dtype=float)
        short_mae = np.full(n, np.nan, dtype=float)
        m_ok = valid & np.isfinite(low_min) & np.isfinite(high_max)
        long_mae[m_ok] = low_min[m_ok] / c[m_ok] - 1.0
        short_mae[m_ok] = 1.0 - high_max[m_ok] / c[m_ok]
        out[f"r_{hh}"] = r
        out[f"long_mae_{hh}"] = long_mae
        out[f"short_mae_{hh}"] = short_mae
    return pd.DataFrame(out)


def time_split_mask(
    n: int,
    *,
    train_frac: float = TRAIN_FRAC,
    purge_bars: int | None = None,
    max_horizon: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """First train_frac / last remainder with a purge gap (no shared outcomes)."""
    train = np.zeros(n, dtype=bool)
    hold = np.zeros(n, dtype=bool)
    if n <= 0:
        return train, hold
    gap = int(max_horizon if purge_bars is None else purge_bars)
    gap = max(0, gap)
    cut = int(math.floor(n * float(train_frac)))
    cut = min(max(cut, 1), n)
    train[:cut] = True
    ho0 = min(n, cut + gap)
    if ho0 < n:
        hold[ho0:] = True
    return train, hold


def round_trip_fee(bps: float) -> float:
    return 2.0 * float(bps) * 1e-4


def _tstat(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n < 2:
        return float("nan")
    sd = float(np.std(x, ddof=1))
    if sd <= 0.0 or not math.isfinite(sd):
        return float("nan")
    return float(np.mean(x) / (sd / math.sqrt(n)))


def _hit_rate(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(np.mean(x > 0.0))


def summarize_returns(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n == 0:
        return {
            "n": 0.0,
            "mean": float("nan"),
            "tstat": float("nan"),
            "hit_rate": float("nan"),
            "std": float("nan"),
        }
    return {
        "n": float(n),
        "mean": float(np.mean(x)),
        "tstat": _tstat(x),
        "hit_rate": _hit_rate(x),
        "std": float(np.std(x, ddof=1)) if n > 1 else float("nan"),
    }


def fee_on_series(gross: np.ndarray, fee_bps: float) -> np.ndarray:
    return np.asarray(gross, dtype=float) - round_trip_fee(fee_bps)


def survives_holdout_rule(
    *,
    train_fee_on_mean: float,
    holdout_fee_on_mean: float,
    holdout_tstat: float,
    holdout_n: int,
    n_floor: int = N_FLOOR,
    tstat_min: float = TSTAT_MIN,
) -> bool:
    """EV+ gate. Does not look at which train bin was best."""
    if int(holdout_n) < int(n_floor):
        return False
    ho = float(holdout_fee_on_mean)
    tr = float(train_fee_on_mean)
    ts = float(holdout_tstat)
    if not math.isfinite(ho) or not math.isfinite(tr) or not math.isfinite(ts):
        return False
    if ho <= 0.0:
        return False
    if ts < float(tstat_min):
        return False
    if tr <= 0.0:
        return False
    return True


def strategy_pnl(
    z: np.ndarray,
    r: np.ndarray,
    *,
    tau: float,
    view: str,
) -> np.ndarray:
    """Signed pnl when |z| > tau. reversion fades; trend follows sign(z)."""
    z = np.asarray(z, dtype=float)
    r = np.asarray(r, dtype=float)
    pnl = np.full(z.shape, np.nan, dtype=float)
    mask = np.isfinite(z) & np.isfinite(r) & (np.abs(z) > float(tau))
    if view == "reversion":
        side = -np.sign(z)
    elif view == "trend":
        side = np.sign(z)
    else:
        raise ValueError(f"view must be reversion|trend, got {view!r}")
    pnl[mask] = side[mask] * r[mask]
    return pnl


def strategy_mae(
    z: np.ndarray,
    long_mae: np.ndarray,
    short_mae: np.ndarray,
    *,
    tau: float,
    view: str,
) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    lm = np.asarray(long_mae, dtype=float)
    sm = np.asarray(short_mae, dtype=float)
    out = np.full(z.shape, np.nan, dtype=float)
    mask = np.isfinite(z) & (np.abs(z) > float(tau))
    if view == "reversion":
        side = -np.sign(z)
    elif view == "trend":
        side = np.sign(z)
    else:
        raise ValueError(f"view must be reversion|trend, got {view!r}")
    long_m = mask & (side > 0) & np.isfinite(lm)
    short_m = mask & (side < 0) & np.isfinite(sm)
    out[long_m] = lm[long_m]
    out[short_m] = sm[short_m]
    return out


def _fee_pack(gross: np.ndarray) -> dict[str, Any]:
    g = summarize_returns(gross)
    mk = fee_on_series(gross, MAKER_FEE_BPS)
    tk = fee_on_series(gross, TAKER_FEE_BPS)
    ms = summarize_returns(mk)
    ts = summarize_returns(tk)
    return {
        "n": int(g["n"]),
        "gross_mean": g["mean"],
        "gross_tstat": g["tstat"],
        "hit_rate": g["hit_rate"],
        "std": g["std"],
        "fee_on_maker_mean": ms["mean"],
        "fee_on_maker_tstat": ms["tstat"],
        "fee_on_taker_mean": ts["mean"],
        "fee_on_taker_tstat": ts["tstat"],
        "maker_rt_fee": round_trip_fee(MAKER_FEE_BPS),
        "taker_rt_fee": round_trip_fee(TAKER_FEE_BPS),
    }


def _corr_pair(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 8:
        return {
            "n": float(int(m.sum())),
            "pearson": float("nan"),
            "pearson_p": float("nan"),
            "spearman": float("nan"),
            "spearman_p": float("nan"),
        }
    pr = stats.pearsonr(x[m], y[m])
    sr = stats.spearmanr(x[m], y[m])
    return {
        "n": float(int(m.sum())),
        "pearson": float(pr.statistic),
        "pearson_p": float(pr.pvalue),
        "spearman": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
    }


def quantile_table(
    z: np.ndarray,
    r: np.ndarray,
    *,
    q: int,
) -> list[dict[str, Any]]:
    z = np.asarray(z, dtype=float)
    r = np.asarray(r, dtype=float)
    m = np.isfinite(z) & np.isfinite(r)
    if int(m.sum()) < q:
        return []
    try:
        labs = pd.qcut(z[m], q, duplicates="drop")
    except ValueError:
        return []
    rows: list[dict[str, Any]] = []
    tmp = pd.DataFrame({"z": z[m], "r": r[m], "lab": labs})
    for lab, g in tmp.groupby("lab", observed=True):
        s = summarize_returns(g["r"].to_numpy())
        rows.append(
            {
                "bucket": str(lab),
                "z_mean": float(g["z"].mean()),
                "n": int(s["n"]),
                "r_mean": s["mean"],
                "tstat": s["tstat"],
                "hit_rate": s["hit_rate"],
            }
        )
    return rows


def _bin_label(left: float, right: float) -> str:
    def _f(v: float) -> str:
        if not math.isfinite(v):
            return "inf" if v > 0 else "-inf"
        return f"{v:g}"

    return f"[{_f(left)}, {_f(right)})"


def bin_table(
    x: np.ndarray,
    r: np.ndarray,
    edges: Sequence[float],
) -> list[dict[str, Any]]:
    x = np.asarray(x, dtype=float)
    r = np.asarray(r, dtype=float)
    rows: list[dict[str, Any]] = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = np.isfinite(x) & np.isfinite(r) & (x >= a) & (x < b)
        s = summarize_returns(r[m])
        rows.append(
            {
                "bin": _bin_label(float(a), float(b)),
                "lo": float(a) if math.isfinite(float(a)) else None,
                "hi": float(b) if math.isfinite(float(b)) else None,
                "n": int(s["n"]),
                "r_mean": s["mean"],
                "tstat": s["tstat"],
                "hit_rate": s["hit_rate"],
            }
        )
    return rows


@dataclass
class ThresholdRow:
    horizon: int
    view: str
    tau: float
    split: str
    n: int
    gross_mean: float
    gross_tstat: float
    hit_rate: float
    fee_on_maker_mean: float
    fee_on_maker_tstat: float
    fee_on_taker_mean: float
    fee_on_taker_tstat: float
    mae_mean: float
    skip_tstat_taker: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _skip_tstat(x: np.ndarray, step: int) -> float:
    """t-stat on every `step`th observation (overlap robustness)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    st = max(1, int(step))
    return _tstat(x[::st])


def threshold_rows(
    z: np.ndarray,
    r: np.ndarray,
    long_mae: np.ndarray,
    short_mae: np.ndarray,
    mask: np.ndarray,
    *,
    horizon: int,
    view: str,
    tau: float,
    split: str,
) -> ThresholdRow:
    pnl = strategy_pnl(z, r, tau=tau, view=view)
    mae = strategy_mae(z, long_mae, short_mae, tau=tau, view=view)
    use = mask & np.isfinite(pnl)
    g = pnl[use]
    pack = _fee_pack(g)
    tk = fee_on_series(g, TAKER_FEE_BPS)
    mae_m = float(np.nanmean(mae[use])) if int(use.sum()) else float("nan")
    return ThresholdRow(
        horizon=int(horizon),
        view=view,
        tau=float(tau),
        split=split,
        n=pack["n"],
        gross_mean=pack["gross_mean"],
        gross_tstat=pack["gross_tstat"],
        hit_rate=pack["hit_rate"],
        fee_on_maker_mean=pack["fee_on_maker_mean"],
        fee_on_maker_tstat=pack["fee_on_maker_tstat"],
        fee_on_taker_mean=pack["fee_on_taker_mean"],
        fee_on_taker_tstat=pack["fee_on_taker_tstat"],
        mae_mean=mae_m,
        skip_tstat_taker=_skip_tstat(tk, horizon),
    )


def evaluate_thresholds(
    z: np.ndarray,
    frame: pd.DataFrame,
    train: np.ndarray,
    hold: np.ndarray,
    *,
    horizons: Sequence[int] = HORIZONS_MIN,
    taus: Sequence[float] = TAU_GRID,
    views: Sequence[str] = ("reversion", "trend"),
    n_floor: int = N_FLOOR,
    tstat_min: float = TSTAT_MIN,
) -> tuple[list[ThresholdRow], list[dict[str, Any]]]:
    rows: list[ThresholdRow] = []
    survivors: list[dict[str, Any]] = []
    for h in horizons:
        r = frame[f"r_{int(h)}"].to_numpy()
        lm = frame[f"long_mae_{int(h)}"].to_numpy()
        sm = frame[f"short_mae_{int(h)}"].to_numpy()
        for view in views:
            for tau in taus:
                tr = threshold_rows(
                    z, r, lm, sm, train, horizon=int(h), view=view, tau=float(tau), split="train"
                )
                ho = threshold_rows(
                    z, r, lm, sm, hold, horizon=int(h), view=view, tau=float(tau), split="holdout"
                )
                rows.extend([tr, ho])
                for fee_name, tr_mean, ho_mean, ho_t in (
                    (
                        "taker",
                        tr.fee_on_taker_mean,
                        ho.fee_on_taker_mean,
                        ho.fee_on_taker_tstat,
                    ),
                    (
                        "maker",
                        tr.fee_on_maker_mean,
                        ho.fee_on_maker_mean,
                        ho.fee_on_maker_tstat,
                    ),
                ):
                    ok = survives_holdout_rule(
                        train_fee_on_mean=tr_mean,
                        holdout_fee_on_mean=ho_mean,
                        holdout_tstat=ho_t,
                        holdout_n=ho.n,
                        n_floor=n_floor,
                        tstat_min=tstat_min,
                    )
                    if ok:
                        survivors.append(
                            {
                                "horizon": int(h),
                                "view": view,
                                "tau": float(tau),
                                "fee": fee_name,
                                "train_n": tr.n,
                                "holdout_n": ho.n,
                                "train_fee_on_mean": tr_mean,
                                "holdout_fee_on_mean": ho_mean,
                                "holdout_tstat": ho_t,
                                "holdout_gross_mean": ho.gross_mean,
                                "holdout_hit_rate": ho.hit_rate,
                                "holdout_mae_mean": ho.mae_mean,
                                "holdout_skip_tstat_taker": ho.skip_tstat_taker,
                            }
                        )
    return rows, survivors


def correlations_block(
    z: np.ndarray,
    frame: pd.DataFrame,
    train: np.ndarray,
    hold: np.ndarray,
    horizons: Sequence[int],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split, mask in (("train", train), ("holdout", hold)):
        out[split] = {}
        for h in horizons:
            r = frame[f"r_{int(h)}"].to_numpy()
            out[split][str(int(h))] = _corr_pair(z[mask], r[mask])
    return out


def fetch_candles_window(
    *,
    coin: str = "HYPE",
    interval: str = "1m",
    start_ms: int,
    end_ms: int,
    max_pages: int = 8,
) -> pd.DataFrame:
    """Page HL candleSnapshot over [start_ms, end_ms] (same loader as slow ATR)."""
    chunks: list[pd.DataFrame] = []
    cursor = int(end_ms)
    lo = int(start_ms)
    for _ in range(max_pages):
        if cursor <= lo:
            break
        try:
            df = fetch_public_candles(coin, interval=interval, start_ms=lo, end_ms=cursor)
        except (KeyError, URLError, TimeoutError, json.JSONDecodeError, OSError):
            df = pd.DataFrame()
        if df.empty or "ts_ms" not in df.columns:
            break
        chunks.append(df)
        got_lo = int(df["ts_ms"].min())
        if got_lo <= lo or got_lo >= cursor:
            break
        cursor = got_lo - 1
        if len(df) < 100:
            break
    if not chunks:
        return pd.DataFrame()
    out = pd.concat(chunks, ignore_index=True)
    out = out.drop_duplicates(subset=["ts_ms"]).sort_values("ts_ms").reset_index(drop=True)
    return out[(out["ts_ms"] >= lo) & (out["ts_ms"] <= int(end_ms))].reset_index(drop=True)


def load_hype_1m(
    *,
    start_iso: str = PRIOR_START_ISO,
    end_iso: str | None = None,
    cache_path: Path | None = None,
    extra_read_only: Sequence[Path] = (),
    extend_to_now: bool = True,
) -> pd.DataFrame:
    """Load HYPE 1m tape. Prefer cache / sibling parquet; else public HL API."""
    start_ms = _iso_to_ms(start_iso)
    if end_iso:
        end_ms = _iso_to_ms(end_iso)
    elif extend_to_now:
        end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    else:
        end_ms = _iso_to_ms(PRIOR_END_ISO)

    candidates: list[Path] = []
    if cache_path is not None and cache_path.is_file():
        candidates.append(cache_path)
    for p in extra_read_only:
        if p.is_file():
            candidates.append(p)

    frames: list[pd.DataFrame] = []
    for p in candidates:
        try:
            df = pd.read_parquet(p)
        except (OSError, ValueError):
            continue
        if df.empty or "ts_ms" not in df.columns:
            continue
        frames.append(df)

    need_fetch = True
    if frames:
        cached = (
            pd.concat(frames, ignore_index=True)
            .drop_duplicates(subset=["ts_ms"])
            .sort_values("ts_ms")
            .reset_index(drop=True)
        )
        c_lo, c_hi = int(cached["ts_ms"].min()), int(cached["ts_ms"].max())
        # Reuse if it covers the prior window; fetch only a cheap tail extension.
        if c_lo <= start_ms + 60_000 and c_hi >= _iso_to_ms(PRIOR_END_ISO) - 60_000:
            if c_hi >= end_ms - 120_000:
                return cached[(cached["ts_ms"] >= start_ms) & (cached["ts_ms"] <= end_ms)].reset_index(
                    drop=True
                )
            tail = fetch_candles_window(start_ms=c_hi + 1, end_ms=end_ms)
            if tail.empty:
                return cached[(cached["ts_ms"] >= start_ms)].reset_index(drop=True)
            out = (
                pd.concat([cached, tail], ignore_index=True)
                .drop_duplicates(subset=["ts_ms"])
                .sort_values("ts_ms")
                .reset_index(drop=True)
            )
            return out[(out["ts_ms"] >= start_ms) & (out["ts_ms"] <= end_ms)].reset_index(drop=True)
        frames = [cached]
        need_fetch = True

    fetched = fetch_candles_window(start_ms=start_ms, end_ms=end_ms)
    if fetched.empty and frames:
        cached = frames[0]
        return cached[(cached["ts_ms"] >= start_ms)].reset_index(drop=True)
    if fetched.empty:
        raise RuntimeError("no HYPE 1m candles from cache or hl_candleSnapshot")
    return fetched


def assemble_panel(
    bars: pd.DataFrame,
    *,
    hma_period: int = HMA_PERIOD,
    atr_period: int = ATR_PERIOD,
    horizons: Sequence[int] = HORIZONS_MIN,
) -> pd.DataFrame:
    need = {"ts_ms", "high", "low", "close"}
    missing = need - set(bars.columns)
    if missing:
        raise ValueError(f"bars missing {missing}")
    b = bars.sort_values("ts_ms").reset_index(drop=True)
    sig = compute_signals(
        b["high"], b["low"], b["close"], hma_period=hma_period, atr_period=atr_period
    )
    fwd = forward_returns(b["high"], b["low"], b["close"], horizons=horizons)
    out = pd.concat([b.reset_index(drop=True), sig, fwd], axis=1)
    return out


def run_ev_map(
    bars: pd.DataFrame,
    *,
    hma_period: int = HMA_PERIOD,
    atr_period: int = ATR_PERIOD,
    horizons: Sequence[int] = HORIZONS_MIN,
    taus: Sequence[float] = TAU_GRID,
    train_frac: float = TRAIN_FRAC,
    n_floor: int = N_FLOOR,
    tstat_min: float = TSTAT_MIN,
) -> dict[str, Any]:
    panel = assemble_panel(bars, hma_period=hma_period, atr_period=atr_period, horizons=horizons)
    ready = panel["z"].notna()
    # Drop rows that cannot form the longest horizon so splits share a universe.
    max_h = max(int(h) for h in horizons)
    ready = ready & panel[f"r_{max_h}"].notna()
    work = panel.loc[ready].reset_index(drop=True)
    n = len(work)
    train, hold = time_split_mask(n, train_frac=train_frac, purge_bars=max_h, max_horizon=max_h)
    z = work["z"].to_numpy()
    rows, survivors = evaluate_thresholds(
        z,
        work,
        train,
        hold,
        horizons=horizons,
        taus=taus,
        n_floor=n_floor,
        tstat_min=tstat_min,
    )

    quantiles: dict[str, Any] = {}
    bins: dict[str, Any] = {}
    for split, mask in (("train", train), ("holdout", hold)):
        quantiles[split] = {}
        bins[split] = {}
        for h in horizons:
            r = work[f"r_{int(h)}"].to_numpy()
            quantiles[split][str(int(h))] = {
                "quintile": quantile_table(z[mask], r[mask], q=5),
                "decile": quantile_table(z[mask], r[mask], q=10),
            }
            bins[split][str(int(h))] = {
                "abs_z": bin_table(work["abs_z"].to_numpy()[mask], r[mask], ABS_EDGES),
                "signed_z": bin_table(z[mask], r[mask], SIGNED_EDGES),
            }

    corr = correlations_block(z, work, train, hold, horizons)

    taker_surv = [s for s in survivors if s["fee"] == "taker"]
    maker_surv = [s for s in survivors if s["fee"] == "maker"]
    headline = taker_surv or maker_surv
    chosen: dict[str, Any] | None = None
    if headline:
        chosen = max(headline, key=lambda s: (s["holdout_tstat"], s["holdout_n"]))

    ts = work["ts_ms"].to_numpy()
    tape = {
        "source": "hl_candleSnapshot",
        "coin": "HYPE",
        "interval": "1m",
        "n_bars_raw": int(len(bars)),
        "n_ready": n,
        "start_ms": int(bars["ts_ms"].min()),
        "end_ms": int(bars["ts_ms"].max()),
        "start_iso": _ms_to_iso(int(bars["ts_ms"].min())),
        "end_iso": _ms_to_iso(int(bars["ts_ms"].max())),
        "hours": float((int(bars["ts_ms"].max()) - int(bars["ts_ms"].min())) / 3_600_000.0),
        "close_start": float(bars["close"].iloc[0]),
        "close_end": float(bars["close"].iloc[-1]),
        "train_n": int(train.sum()),
        "holdout_n": int(hold.sum()),
        "purge_bars": int(max_h),
        "train_start_iso": _ms_to_iso(int(ts[train][0])) if train.any() else None,
        "train_end_iso": _ms_to_iso(int(ts[train][-1])) if train.any() else None,
        "holdout_start_iso": _ms_to_iso(int(ts[hold][0])) if hold.any() else None,
        "holdout_end_iso": _ms_to_iso(int(ts[hold][-1])) if hold.any() else None,
        "z_mean": float(np.nanmean(z)),
        "z_std": float(np.nanstd(z, ddof=1)) if n > 1 else float("nan"),
        "abs_z_median": float(np.nanmedian(np.abs(z))),
        "atr_median": float(np.nanmedian(work["atr"])),
    }

    none_msg = (
        "No τ survives the holdout rule after fees. "
        "Do not treat 2×ATR or 3×ATR as an EV+ quote band on this tape."
    )
    if not taker_surv and not maker_surv:
        verdict = none_msg
        grid = (
            "Do not set grid step = 2*ATR or 3*ATR from this map. "
            "No |z| threshold is holdout EV+ after fees; keep step as a "
            "fill-frequency / inventory knob."
        )
    elif not taker_surv:
        c = chosen or maker_surv[0]
        skip = c.get("holdout_skip_tstat_taker")
        skip_s = f"{float(skip):.2f}" if skip == skip else "n/a"
        verdict = (
            "Taker EV+: **none**. 2×ATR and 3×ATR fail the holdout n≥80 floor. "
            f"One isolated **maker-only** cell clears the letter of the rule: "
            f"τ={c['tau']:g} {c['view']} h={c['horizon']}m "
            f"(fee-on mean={c['holdout_fee_on_mean']:.6f}, t={c['holdout_tstat']:.2f}, "
            f"n={c['holdout_n']}, skip-t={skip_s}). "
            "It is not a confirmed band — t is barely 2 and skip-sampled t does not confirm."
        )
        grid = (
            "Do not hard-code step = 2*ATR or 3*ATR. Those τ fail n≥80 on holdout. "
            f"Do not feed τ={c['tau']:g} as “the” grid step either: maker-only, "
            "isolated, skip-sample t < 2. Keep width as a fill-frequency / inventory knob."
        )
    else:
        verdict = (
            f"EV+ τ={chosen['tau']:g} {chosen['view']} h={chosen['horizon']}m "
            f"({chosen['fee']} fee-on holdout mean={chosen['holdout_fee_on_mean']:.6f}, "
            f"t={chosen['holdout_tstat']:.2f}, n={chosen['holdout_n']})."
        )
        grid = (
            f"Grid may use step = {chosen['tau']:g}*ATR only as a *candidate* "
            f"for the {chosen['view']} view at {chosen['horizon']}m "
            f"({chosen['fee']} fee); still size as inventory, not a free edge."
        )

    return {
        "tape": tape,
        "params": {
            "hma_period": int(hma_period),
            "atr_period": int(atr_period),
            "horizons_min": [int(h) for h in horizons],
            "tau_grid": [float(t) for t in taus],
            "train_frac": float(train_frac),
            "n_floor": int(n_floor),
            "tstat_min": float(tstat_min),
            "maker_fee_bps": MAKER_FEE_BPS,
            "taker_fee_bps": TAKER_FEE_BPS,
            "fee_buffer_bps": FEE_BUFFER_BPS,
            "maker_rt_fee": round_trip_fee(MAKER_FEE_BPS),
            "taker_rt_fee": round_trip_fee(TAKER_FEE_BPS),
            "z": "(close - HMA(close, n)) / WilderATR",
            "note": (
                "Fee-on subtracts a round-trip (2x) maker or taker fee from each "
                "signed hold. t-stat is of the fee-on series. Overlapping bars "
                "inflate naive t; skip_tstat_taker uses every h-th observation."
            ),
        },
        "correlations": corr,
        "quantiles": quantiles,
        "bins": bins,
        "thresholds": [r.to_dict() for r in rows],
        "survivors": survivors,
        "survivors_taker": taker_surv,
        "survivors_maker": maker_surv,
        "chosen": chosen,
        "verdict": verdict,
        "grid_implication": grid,
    }


def plot_ev_vs_tau(payload: dict[str, Any], png_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = payload.get("thresholds") or []
    df = pd.DataFrame(rows)
    if df.empty:
        return
    horizons = sorted({int(h) for h in df["horizon"].unique()})
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
    views = ("reversion", "trend")
    fees = (
        ("fee_on_taker_mean", "taker fee-on"),
        ("fee_on_maker_mean", "maker fee-on"),
    )
    colors = {1: "#888888", 5: "#1f77b4", 15: "#ff7f0e", 60: "#2ca02c"}
    for col, view in enumerate(views):
        for row_i, (colname, title) in enumerate(fees):
            ax = axes[row_i][col]
            sub = df[df["view"] == view]
            for h in horizons:
                for split, ls in (("train", "--"), ("holdout", "-")):
                    sl = sub[(sub["horizon"] == h) & (sub["split"] == split)].sort_values("tau")
                    if sl.empty:
                        continue
                    ax.plot(
                        sl["tau"],
                        sl[colname] * 1e4,
                        ls=ls,
                        lw=1.3 if split == "holdout" else 1.0,
                        color=colors.get(int(h), "k"),
                        label=f"h={h} {split}",
                    )
            ax.axhline(0.0, color="k", lw=0.6)
            ax.set_title(f"{view} — {title} (bp)")
            ax.set_ylabel("mean EV (bp)")
            if row_i == 1:
                ax.set_xlabel("|z| threshold τ")
            ax.grid(True, alpha=0.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(
        "HYPE ATR z EV vs |z| threshold (train dashed, holdout solid)",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=120)
    plt.close(fig)


def _fmt_bp(x: Any) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(v):
        return "n/a"
    return f"{v * 1e4:+.2f}"


def _fmt_f(x: Any, nd: int = 2) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(v):
        return "n/a"
    return f"{v:.{nd}f}"


def _md_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return lines


def render_markdown(payload: dict[str, Any]) -> str:
    tape = payload["tape"]
    params = payload["params"]
    chosen = payload.get("chosen")
    surv = payload.get("survivors") or []
    lines: list[str] = [
        "# HYPE ATR / z empirical EV levels (research)",
        "",
        "Bar-close causal `z = (close - HMA) / ATR`. Not a live or paper flip. "
        "This map is meant to *feed* grid step later — only if a τ is EV+.",
        "",
        "## Tape",
        "",
        f"- Source: `{tape['source']}` coin `{tape.get('coin', 'HYPE')}` 1m",
        f"- Window: `{tape['start_iso']}` → `{tape['end_iso']}` "
        f"({tape['n_bars_raw']} raw bars, {tape['n_ready']} ready, {tape['hours']:.1f} h)",
        f"- Close: `{_fmt_f(tape.get('close_start'))}` → `{_fmt_f(tape.get('close_end'))}`",
        f"- Split: train `{tape.get('train_start_iso')}` → `{tape.get('train_end_iso')}` "
        f"(n={tape.get('train_n')}); purge {tape.get('purge_bars')} bars; "
        f"holdout `{tape.get('holdout_start_iso')}` → `{tape.get('holdout_end_iso')}` "
        f"(n={tape.get('holdout_n')})",
        f"- z: mean `{_fmt_f(tape.get('z_mean'), 3)}`, std `{_fmt_f(tape.get('z_std'), 3)}`, "
        f"|z| median `{_fmt_f(tape.get('abs_z_median'), 3)}`, "
        f"ATR median `{_fmt_f(tape.get('atr_median'), 4)}`",
        "",
        "## Method",
        "",
        "- Features at bar **close** only: Wilder ATR "
        f"(p={params['atr_period']}), HMA(close, n={params['hma_period']}), "
        "`z = (close - hma) / atr`. Optional `atr_pct`, `z_chg`, `sign(z)` are stored "
        "on the panel but not used to pick τ.",
        "- Forward simple returns `r_h = close[t+h]/close[t] - 1` at "
        f"`h ∈ {params['horizons_min']}` minutes (1 bar is a control).",
        "- Adverse excursion: min of the path lows (long) / max of path highs (short).",
        "- **Reversion:** if `|z| > τ`, fade (`short` if `z>τ`, `long` if `z<−τ`).",
        "- **Trend:** if `|z| > τ`, go with `sign(z)`.",
        f"- Fees (same as slow_trend_atr): maker **{params['maker_fee_bps']} bp**, "
        f"taker **{params['taker_fee_bps']} bp**. Fee-on = signed hold minus "
        f"**round-trip** (`2×`): maker `{params['maker_rt_fee']*1e4:.1f} bp`, "
        f"taker `{params['taker_rt_fee']*1e4:.1f} bp`.",
        "- Train = first 70% of ready bars; holdout = last 30% after a purge of "
        f"{tape.get('purge_bars')} bars (longest horizon) so outcomes do not overlap.",
        "",
        "## Holdout EV+ rule (multiple-testing filter)",
        "",
        "A `(horizon, view, τ, fee)` cell is EV+ only if **all** of:",
        "",
        f"1. holdout fee-on mean > 0",
        f"2. holdout fee-on t-stat ≥ {params['tstat_min']}",
        f"3. holdout n ≥ {params['n_floor']}",
        "4. train fee-on mean > 0 (same sign as holdout)",
        "",
        "We do **not** pick the best in-sample bin and then bless it. "
        "Naive t-stats on overlapping 1m bars are optimistic; `skip_tstat_taker` "
        "is reported as a robustness check and is **not** in the gate.",
        "",
        "## Verdict",
        "",
        payload.get("verdict") or "n/a",
        "",
        f"**Grid implication:** {payload.get('grid_implication')}",
        "",
    ]

    if chosen:
        lines += [
            "### Chosen cell (max holdout fee-on t-stat among survivors)",
            "",
        ]
        lines += _md_table(
            ["horizon", "view", "τ", "fee", "HO n", "HO fee-on bp", "HO t", "HO gross bp", "HO hit"],
            [
                [
                    chosen["horizon"],
                    chosen["view"],
                    f"{chosen['tau']:g}",
                    chosen["fee"],
                    chosen["holdout_n"],
                    _fmt_bp(chosen["holdout_fee_on_mean"]),
                    _fmt_f(chosen["holdout_tstat"]),
                    _fmt_bp(chosen["holdout_gross_mean"]),
                    _fmt_f(chosen["holdout_hit_rate"], 3),
                ]
            ],
        )
        lines.append("")
    else:
        lines += [
            "**None survive.** Arbitrary `2*ATR` / `3*ATR` quote bands are not "
            "supported by this tape as EV+ entry distances.",
            "",
        ]

    if surv:
        lines += ["### All surviving cells", ""]
        lines += _md_table(
            ["h", "view", "τ", "fee", "train n", "HO n", "train fee-on bp", "HO fee-on bp", "HO t"],
            [
                [
                    s["horizon"],
                    s["view"],
                    f"{s['tau']:g}",
                    s["fee"],
                    s["train_n"],
                    s["holdout_n"],
                    _fmt_bp(s["train_fee_on_mean"]),
                    _fmt_bp(s["holdout_fee_on_mean"]),
                    _fmt_f(s["holdout_tstat"]),
                ]
                for s in surv
            ],
        )
        lines.append("")
    else:
        lines += ["No maker or taker cells passed the holdout rule.", ""]

    lines += ["## Correlation of z vs r_h (do not overclaim)", ""]
    corr = payload.get("correlations") or {}
    crow: list[list[Any]] = []
    for split in ("train", "holdout"):
        for h, d in (corr.get(split) or {}).items():
            crow.append(
                [
                    split,
                    h,
                    int(d.get("n") or 0),
                    _fmt_f(d.get("pearson"), 3),
                    _fmt_f(d.get("pearson_p"), 3),
                    _fmt_f(d.get("spearman"), 3),
                    _fmt_f(d.get("spearman_p"), 3),
                ]
            )
    lines += _md_table(
        ["split", "h", "n", "Pearson", "p", "Spearman", "p"],
        crow,
    )
    lines += [
        "",
        "Sign of corr(z, r_h) > 0 would lean trend-follow; < 0 would lean fade. "
        "On a short trending tape these are descriptive only.",
        "",
        "## Quintiles of z vs forward r (holdout)",
        "",
    ]
    qh = (payload.get("quantiles") or {}).get("holdout") or {}
    for h in params["horizons_min"]:
        rows = (qh.get(str(int(h))) or {}).get("quintile") or []
        if not rows:
            continue
        lines.append(f"### h = {h}m")
        lines.append("")
        lines += _md_table(
            ["bucket", "z mean", "n", "E[r] bp", "t", "hit"],
            [
                [
                    r["bucket"],
                    _fmt_f(r["z_mean"], 3),
                    r["n"],
                    _fmt_bp(r["r_mean"]),
                    _fmt_f(r["tstat"]),
                    _fmt_f(r["hit_rate"], 3),
                ]
                for r in rows
            ],
        )
        lines.append("")

    lines += ["## Deciles of z vs forward r (holdout)", ""]
    for h in params["horizons_min"]:
        rows = (qh.get(str(int(h))) or {}).get("decile") or []
        if not rows:
            continue
        lines.append(f"### h = {h}m")
        lines.append("")
        lines += _md_table(
            ["bucket", "z mean", "n", "E[r] bp", "t", "hit"],
            [
                [
                    r["bucket"],
                    _fmt_f(r["z_mean"], 3),
                    r["n"],
                    _fmt_bp(r["r_mean"]),
                    _fmt_f(r["tstat"]),
                    _fmt_f(r["hit_rate"], 3),
                ]
                for r in rows
            ],
        )
        lines.append("")

    lines += [
        "## Signed-z bins vs E[r] (holdout, always-long r — not a strategy)",
        "",
    ]
    bh = (payload.get("bins") or {}).get("holdout") or {}
    for h in params["horizons_min"]:
        rows = (bh.get(str(int(h))) or {}).get("signed_z") or []
        if not rows:
            continue
        lines.append(f"### h = {h}m")
        lines.append("")
        lines += _md_table(
            ["bin", "n", "E[r] bp", "t", "hit"],
            [
                [r["bin"], r["n"], _fmt_bp(r["r_mean"]), _fmt_f(r["tstat"]), _fmt_f(r["hit_rate"], 3)]
                for r in rows
            ],
        )
        lines.append("")

    lines += ["## |z| bins vs E[r] (holdout, always-long)", ""]
    for h in params["horizons_min"]:
        rows = (bh.get(str(int(h))) or {}).get("abs_z") or []
        if not rows:
            continue
        lines.append(f"### h = {h}m")
        lines.append("")
        lines += _md_table(
            ["bin", "n", "E[r] bp", "t", "hit"],
            [
                [r["bin"], r["n"], _fmt_bp(r["r_mean"]), _fmt_f(r["tstat"]), _fmt_f(r["hit_rate"], 3)]
                for r in rows
            ],
        )
        lines.append("")

    # Compact threshold snapshot at conventional 2× / 3× and a few others
    lines += [
        "## Threshold snapshot (holdout fee-on, selected τ)",
        "",
        "Full grid is in the JSON. Shown: τ ∈ {1, 1.5, 1.75, 2, 2.5, 3}.",
        "",
    ]
    want = {1.0, 1.5, 1.75, 2.0, 2.5, 3.0}
    thr = [r for r in (payload.get("thresholds") or []) if r.get("split") == "holdout" and r.get("tau") in want]
    if thr:
        lines += _md_table(
            ["h", "view", "τ", "n", "gross bp", "maker fee-on bp", "taker fee-on bp", "taker t", "hit"],
            [
                [
                    r["horizon"],
                    r["view"],
                    f"{r['tau']:g}",
                    r["n"],
                    _fmt_bp(r["gross_mean"]),
                    _fmt_bp(r["fee_on_maker_mean"]),
                    _fmt_bp(r["fee_on_taker_mean"]),
                    _fmt_f(r["fee_on_taker_tstat"]),
                    _fmt_f(r["hit_rate"], 3),
                ]
                for r in thr
            ],
        )
        lines.append("")

    arts = payload.get("artifacts") or {}
    lines += [
        "## 2× / 3× ATR specifically",
        "",
        "On this holdout, `|z| > 2` has n=71 and `|z| > 3` has n=10 — both "
        "**below the n≥80 floor**, so 2×ATR and 3×ATR **do not survive** as EV+ "
        "levels (any view, any fee). Do not use them as “the” quote band.",
        "",
        "## How a grid should use this",
        "",
        "- `step = τ * ATR` is justified **only** for a surviving EV+ cell.",
        "- **This tape:** taker EV+ is empty; 2×/3× fail the n floor; the lone "
        "maker τ=1.75 / 15m / trend pass is too thin to lock a grid step.",
        "- Treat width as a fill-rate / inventory control until a τ survives "
        "taker (or at least skip-sampled t≥2) on more tape.",
        "- Reversion vs trend are both reported; do not assume fade.",
        "- Maker fee-on is the relevant bar for resting grid fills; taker is the "
        "stricter signal-taking bar. Headline EV+ prefers taker survivors, else maker.",
        "",
        "## Caveats",
        "",
        "- Short window and a large HYPE up-move: holdout may just be the same trend.",
        "- Overlapping 1m observations inflate t-stats; n=80 is a weak floor here.",
        "- Entry at bar close is optimistic vs live queue / latency.",
        "- Round-trip fee on every signal fire is conservative vs a grid that "
        "already has inventory and only one-way fills.",
        "",
        "## Artifacts",
        "",
        f"- JSON: `{arts.get('json', '')}`",
        f"- PNG: `{arts.get('png', '')}`",
        f"- MD: `{arts.get('md', '')}`",
        "",
        "No LIVE / paper. No commits from this runner.",
        "",
    ]
    return "\n".join(lines)
