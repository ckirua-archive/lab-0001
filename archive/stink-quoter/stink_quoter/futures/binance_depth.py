"""Binance USD-M aggregate depth-band data and causal ladder features.

Binance Vision ``bookDepth`` is a sampled snapshot of cumulative base/notional
depth inside relative percentage bands.  It is not BBO, L2/L3, a diff stream,
queue position, or evidence of executable Kraken liquidity.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from stink_quoter.data.binance_vision import PF_TO_BINANCE_UM

DEFAULT_CACHE = (
    Path.home() / ".cache" / "stink-quoter" / "binance_vision" / "um" / "bookDepth"
)
S3_PREFIX = "data/futures/um/daily/bookDepth"
DEFAULT_BANDS_PCT: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0)


@dataclass(frozen=True, slots=True)
class BandDepth:
    """Cumulative percentage-band snapshots; columns follow ``bands_pct``."""

    symbol: str
    timestamp_ms: np.ndarray
    bands_pct: np.ndarray
    bid_depth: np.ndarray
    ask_depth: np.ndarray
    bid_notional: np.ndarray
    ask_notional: np.ndarray

    def __len__(self) -> int:
        return int(self.timestamp_ms.size)


@dataclass(frozen=True, slots=True)
class DepthFeatures:
    """Features computed only from current and strictly prior snapshots."""

    symbol: str
    timestamp_ms: np.ndarray
    imbalance: np.ndarray
    weighted_imbalance: np.ndarray
    slope_asymmetry: np.ndarray
    convexity_asymmetry: np.ndarray
    concentration_asymmetry: np.ndarray
    depletion: np.ndarray
    replenishment: np.ndarray
    persistence: np.ndarray

    def __len__(self) -> int:
        return int(self.timestamp_ms.size)


def _s3_client():
    import boto3
    from botocore.config import Config

    try:
        from dotenv import load_dotenv

        load_dotenv(Path.home() / ".env")
    except Exception:
        pass
    return boto3.client(
        "s3",
        endpoint_url=os.environ["S3_URL"],
        aws_access_key_id=os.environ["S3_ACCESS_KEY"].strip(),
        aws_secret_access_key=os.environ["S3_SECRET_KEY"].strip(),
        region_name=os.environ.get("S3_REGION", "fsn1"),
        config=Config(s3={"addressing_style": "path"}, max_pool_connections=32),
    )


def _bucket() -> str:
    return os.environ.get("S3_BINANCE_VISION_BUCKET", "mercat-binance-vision")


def _days(start: str | date, end: str | date) -> list[date]:
    a = start if isinstance(start, date) else date.fromisoformat(str(start)[:10])
    b = end if isinstance(end, date) else date.fromisoformat(str(end)[:10])
    return [a + timedelta(days=i) for i in range(max(0, (b - a).days))]


def local_day_path(
    symbol: str, day: date, *, cache_dir: Path = DEFAULT_CACHE
) -> Path:
    return Path(cache_dir) / symbol / f"{symbol}-bookDepth-{day.isoformat()}.parquet.zstd"


def ensure_range(
    symbol: str,
    start: str | date,
    end: str | date,
    *,
    cache_dir: Path = DEFAULT_CACHE,
    max_workers: int = 12,
) -> tuple[list[Path], list[str]]:
    """Cache available warehouse days and return ``(paths, missing_days)``."""
    import concurrent.futures as futures_lib

    days = _days(start, end)
    client = _s3_client()

    def fetch(day: date) -> tuple[date, bool]:
        dest = local_day_path(symbol, day, cache_dir=cache_dir)
        if dest.exists() and dest.stat().st_size > 1000:
            return day, True
        key = f"{S3_PREFIX}/{symbol}/{dest.name}"
        try:
            client.head_object(Bucket=_bucket(), Key=key)
        except Exception as exc:
            code = str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))
            if code in {"404", "NoSuchKey", "NotFound"}:
                return day, False
            raise
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".partial")
        client.download_file(_bucket(), key, str(tmp))
        tmp.replace(dest)
        return day, True

    present: dict[date, bool] = {}
    with futures_lib.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(fetch, day) for day in days]
        for future in futures_lib.as_completed(futures):
            day, ok = future.result()
            present[day] = ok
    paths = [local_day_path(symbol, d, cache_dir=cache_dir) for d in days if present[d]]
    missing = [d.isoformat() for d in days if not present[d]]
    return paths, missing


def _read_rows(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read warehouse parquet, including its raw ``col_0..3`` representation."""
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    names = table.column_names
    if {"timestamp", "percentage", "depth", "notional"}.issubset(names):
        columns = [np.asarray(table[n]).astype(str) for n in names]
        by_name = dict(zip(names, columns))
        ts_raw, pct_raw = by_name["timestamp"], by_name["percentage"]
        depth_raw, notional_raw = by_name["depth"], by_name["notional"]
    elif len(names) == 4:
        ts_raw, pct_raw, depth_raw, notional_raw = [
            np.asarray(table[n]).astype(str) for n in names
        ]
    else:
        raise ValueError(f"unsupported bookDepth schema in {path}: {names}")
    keep = ts_raw != "timestamp"
    ts = np.asarray(
        [np.datetime64(x.replace(" ", "T")) for x in ts_raw[keep]],
        dtype="datetime64[ms]",
    ).astype(np.int64)
    return (
        ts,
        pct_raw[keep].astype(np.float64),
        depth_raw[keep].astype(np.float64),
        notional_raw[keep].astype(np.float64),
    )


def load_book_depth(
    symbol: str,
    start: str | date,
    end: str | date,
    *,
    cache_dir: Path = DEFAULT_CACHE,
    ensure: bool = True,
) -> tuple[BandDepth, list[str]]:
    """Load and pivot sampled cumulative bands for half-open UTC dates."""
    days = _days(start, end)
    if ensure:
        paths, missing = ensure_range(symbol, start, end, cache_dir=cache_dir)
    else:
        paths = [local_day_path(symbol, d, cache_dir=cache_dir) for d in days]
        missing = [d.isoformat() for d, p in zip(days, paths) if not p.exists()]
        paths = [p for p in paths if p.exists()]
    raw = [_read_rows(path) for path in paths]
    if not raw:
        empty = np.empty((0, 0), dtype=np.float64)
        return (
            BandDepth(
                symbol,
                np.empty(0, dtype=np.int64),
                np.empty(0),
                empty,
                empty,
                empty,
                empty,
            ),
            missing,
        )
    ts, pct, depth, notional = (np.concatenate(x) for x in zip(*raw))
    bands = np.asarray(sorted(set(np.abs(pct[pct != 0.0]))), dtype=np.float64)
    unique_ts, inverse = np.unique(ts, return_inverse=True)
    shape = (len(unique_ts), len(bands))
    arrays = [np.full(shape, np.nan, dtype=np.float64) for _ in range(4)]
    band_idx = np.searchsorted(bands, np.abs(pct))
    bid = pct < 0
    arrays[0][inverse[bid], band_idx[bid]] = depth[bid]
    arrays[1][inverse[~bid], band_idx[~bid]] = depth[~bid]
    arrays[2][inverse[bid], band_idx[bid]] = notional[bid]
    arrays[3][inverse[~bid], band_idx[~bid]] = notional[~bid]
    return BandDepth(symbol, unique_ts, bands, *arrays), missing


def _safe_imbalance(bid: np.ndarray, ask: np.ndarray) -> np.ndarray:
    den = bid + ask
    return np.divide(bid - ask, den, out=np.zeros_like(den), where=den > 0)


def _signed_asymmetry(bid: np.ndarray, ask: np.ndarray) -> np.ndarray:
    den = np.abs(bid) + np.abs(ask)
    return np.divide(bid - ask, den, out=np.zeros_like(den), where=den > 0)


def compute_depth_features(
    book: BandDepth,
    *,
    ladder_bands_pct: Sequence[float] = (1.0, 2.0, 3.0),
    persistence_snapshots: int = 3,
) -> DepthFeatures:
    """Compute features with identical inputs for replay and eventual live feed."""
    n = len(book)
    if n == 0:
        z = np.empty(0, dtype=np.float64)
        zm = np.empty((0, len(tuple(ladder_bands_pct))), dtype=np.float64)
        return DepthFeatures(book.symbol, book.timestamp_ms, zm, z, z, z, z, z, z, z)
    indices = np.asarray(
        [
            int(np.argmin(np.abs(book.bands_pct - float(band))))
            for band in ladder_bands_pct
        ],
        dtype=np.int64,
    )
    bid = np.nan_to_num(book.bid_notional[:, indices], nan=0.0)
    ask = np.nan_to_num(book.ask_notional[:, indices], nan=0.0)
    imbalance = _safe_imbalance(bid, ask)
    weights = 1.0 / np.maximum(np.asarray(ladder_bands_pct, dtype=float), 1e-9)
    weighted = np.sum(imbalance * weights, axis=1) / float(weights.sum())

    bid_inc = np.diff(np.c_[np.zeros(n), bid], axis=1)
    ask_inc = np.diff(np.c_[np.zeros(n), ask], axis=1)
    slope = _safe_imbalance(bid[:, -1] - bid[:, 0], ask[:, -1] - ask[:, 0])
    convex = _signed_asymmetry(
        bid_inc[:, -1] - bid_inc[:, 0], ask_inc[:, -1] - ask_inc[:, 0]
    )
    concentration = _safe_imbalance(
        np.max(bid_inc, axis=1), np.max(ask_inc, axis=1)
    )

    total = bid[:, -1] + ask[:, -1]
    delta = np.diff(total, prepend=total[0])
    prior = np.maximum(np.r_[total[0], total[:-1]], 1e-12)
    depletion = np.maximum(-delta / prior, 0.0)
    replenishment = np.maximum(delta / prior, 0.0)
    window = max(1, int(persistence_snapshots))
    cs = np.cumsum(weighted)
    persistence = np.empty(n, dtype=np.float64)
    for i in range(n):
        j = max(0, i - window + 1)
        persistence[i] = (cs[i] - (cs[j - 1] if j else 0.0)) / (i - j + 1)
    return DepthFeatures(
        book.symbol,
        book.timestamp_ms,
        imbalance,
        weighted,
        slope,
        convex,
        concentration,
        depletion,
        replenishment,
        persistence,
    )


def asof_feature_row(
    features: DepthFeatures,
    decision_ts_ms: int,
    *,
    lag_ms: int = 0,
    max_staleness_ms: int = 60_000,
) -> dict[str, Any]:
    """Latest-prior causal row; stale or absent observations fail closed."""
    cutoff = int(decision_ts_ms) - max(0, int(lag_ms))
    i = int(np.searchsorted(features.timestamp_ms, cutoff, side="right") - 1)
    if i < 0:
        return {"valid": False, "staleness_ms": None}
    stale = int(decision_ts_ms) - int(features.timestamp_ms[i])
    if stale < 0 or stale > int(max_staleness_ms):
        return {"valid": False, "staleness_ms": stale}
    return {
        "valid": True,
        "timestamp_ms": int(features.timestamp_ms[i]),
        "staleness_ms": stale,
        "imbalance": features.imbalance[i].copy(),
        "weighted_imbalance": float(features.weighted_imbalance[i]),
        "slope_asymmetry": float(features.slope_asymmetry[i]),
        "convexity_asymmetry": float(features.convexity_asymmetry[i]),
        "concentration_asymmetry": float(features.concentration_asymmetry[i]),
        "depletion": float(features.depletion[i]),
        "replenishment": float(features.replenishment[i]),
        "persistence": float(features.persistence[i]),
    }


def side_aligned_value(value: float, side: str) -> float:
    """Positive means support for the candidate's mean-reversion side."""
    sign = 1.0 if str(side).lower().startswith("l") else -1.0
    return float(sign * float(value))


def pf_binance_depth_symbol(pair: str) -> str:
    return PF_TO_BINANCE_UM.get(pair, pair.replace("PF_", "").replace("USD", "USDT"))


@dataclass(frozen=True, slots=True)
class DepthLadderPolicy:
    """Small post-generator cleaner; never creates or moves a quote."""

    score_weights: Mapping[str, float]
    center: Mapping[str, float]
    scale: Mapping[str, float]
    skip_below: float
    full_above: float

    def score(self, row: Mapping[str, Any], side: str) -> float:
        if not bool(row.get("valid", False)):
            return float("-inf")
        total = 0.0
        for name, weight in self.score_weights.items():
            value = side_aligned_value(float(row.get(name, 0.0)), side)
            den = max(float(self.scale.get(name, 1.0)), 1e-9)
            total += float(weight) * (value - float(self.center.get(name, 0.0))) / den
        return float(total)

    def multiplier(self, row: Mapping[str, Any], side: str) -> float:
        score = self.score(row, side)
        if not np.isfinite(score) or score < self.skip_below:
            return 0.0
        return 0.5 if score < self.full_above else 1.0

