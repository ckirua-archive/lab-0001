"""Binance Vision USD-M aggTrades loader (S3 parquet cache).

Source of truth for salad/footprint-style tick tape used by futures research.
Files live in ``mercat-binance-vision`` as daily
``data/futures/um/daily/aggTrades/{SYMBOL}/{SYMBOL}-aggTrades-{YYYY-MM-DD}.parquet.zstd``
(Parquet magic ``PAR1``; extension is historical).

Aggressor rule (Binance): ``is_buyer_maker=False`` → buyer-initiated (buy volume);
``True`` → seller-initiated (sell volume).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

DEFAULT_CACHE = Path.home() / ".cache" / "stink-quoter" / "binance_vision" / "um" / "aggTrades"
S3_PREFIX = "data/futures/um/daily/aggTrades"

# Kraken PF_ linear perps → Binance USD-M perpetual symbol used as tape proxy.
PF_TO_BINANCE_UM: dict[str, str] = {
    "PF_XBTUSD": "BTCUSDT",
    "PF_ETHUSD": "ETHUSDT",
    "PF_SOLUSD": "SOLUSDT",
    "PF_XRPUSD": "XRPUSDT",
    "PF_ADAUSD": "ADAUSDT",
    "PF_LINKUSD": "LINKUSDT",
    "PF_ZECUSD": "ZECUSDT",
    "PF_TAOUSD": "TAOUSDT",
    "PF_SUIUSD": "SUIUSDT",
    "PF_HYPEUSD": "HYPEUSDT",
    "PF_DOGEUSD": "DOGEUSDT",
    "PF_AVAXUSD": "AVAXUSDT",
    "PF_NEARUSD": "NEARUSDT",
    "PF_UNIUSD": "UNIUSDT",
    "PF_LTCUSD": "LTCUSDT",
    "PF_DOTUSD": "DOTUSDT",
    "PF_BCHUSD": "BCHUSDT",
    "PF_ATOMUSD": "ATOMUSDT",
    "PF_FILUSD": "FILUSDT",
    "PF_XLMUSD": "XLMUSDT",
    "PF_AAVEUSD": "AAVEUSDT",
    "PF_ARBUSD": "ARBUSDT",
    "PF_OPUSD": "OPUSDT",
    "PF_APTUSD": "APTUSDT",
    "PF_INJUSD": "INJUSDT",
    "PF_BNBUSD": "BNBUSDT",
}


@dataclass(frozen=True, slots=True)
class AggTrades:
    """Contiguous USD-M aggTrade tape (numpy columns)."""

    symbol: str
    agg_trade_id: np.ndarray  # int64
    price: np.ndarray  # float64
    quantity: np.ndarray  # float64 base
    transact_time_ms: np.ndarray  # int64 unix ms
    is_buyer_maker: np.ndarray  # bool_

    def __len__(self) -> int:
        return int(self.price.shape[0])

    @property
    def ts_s(self) -> np.ndarray:
        return self.transact_time_ms.astype(np.float64) * 1e-3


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
    try:
        from dotenv import load_dotenv

        load_dotenv(Path.home() / ".env")
    except Exception:
        pass
    return os.environ.get("S3_BINANCE_VISION_BUCKET", "mercat-binance-vision")


def _parse_day(d: str | date) -> date:
    if isinstance(d, date):
        return d
    return date.fromisoformat(str(d)[:10])


def date_range(start: str | date, end: str | date) -> list[date]:
    """Half-open [start, end) UTC calendar days."""
    a = _parse_day(start)
    b = _parse_day(end)
    if b <= a:
        return []
    return [a + timedelta(days=i) for i in range((b - a).days)]


def local_day_path(symbol: str, day: date, *, cache_dir: Path = DEFAULT_CACHE) -> Path:
    return Path(cache_dir) / symbol / f"{symbol}-aggTrades-{day.isoformat()}.parquet.zstd"


def ensure_day(
    symbol: str,
    day: date,
    *,
    cache_dir: Path = DEFAULT_CACHE,
    s3=None,
) -> Path:
    """Download one daily parquet into the cache if missing."""
    dest = local_day_path(symbol, day, cache_dir=cache_dir)
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    client = s3 or _s3_client()
    key = f"{S3_PREFIX}/{symbol}/{dest.name}"
    tmp = dest.with_suffix(dest.suffix + ".partial")
    client.download_file(_bucket(), key, str(tmp))
    tmp.rename(dest)
    return dest


def ensure_range(
    symbol: str,
    start: str | date,
    end: str | date,
    *,
    cache_dir: Path = DEFAULT_CACHE,
    max_workers: int = 12,
) -> list[Path]:
    """Ensure all daily objects for ``[start, end)`` are cached; return paths."""
    days = date_range(start, end)
    if not days:
        return []
    from concurrent.futures import ThreadPoolExecutor, as_completed

    client = _s3_client()
    paths: list[Path] = []
    missing = [d for d in days if not local_day_path(symbol, d, cache_dir=cache_dir).exists()]
    if missing:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {
                ex.submit(ensure_day, symbol, d, cache_dir=cache_dir, s3=client): d
                for d in missing
            }
            for fut in as_completed(futs):
                fut.result()
    for d in days:
        paths.append(local_day_path(symbol, d, cache_dir=cache_dir))
    return paths


def _read_day_arrays(path: Path) -> tuple[np.ndarray, ...]:
    import pyarrow.parquet as pq

    schema_names = set(pq.read_schema(path).names)
    # Warehouse parquet uses qty/timestamp_ms; raw Vision CSV export uses
    # quantity/transact_time.
    qty_col = "qty" if "qty" in schema_names else "quantity"
    ts_col = "timestamp_ms" if "timestamp_ms" in schema_names else "transact_time"
    id_col = "agg_trade_id"
    cols = [id_col, "price", qty_col, ts_col, "is_buyer_maker"]
    table = pq.read_table(path, columns=cols)
    return (
        table[id_col].to_numpy().astype(np.int64, copy=False),
        table["price"].to_numpy().astype(np.float64, copy=False),
        table[qty_col].to_numpy().astype(np.float64, copy=False),
        table[ts_col].to_numpy().astype(np.int64, copy=False),
        table["is_buyer_maker"].to_numpy().astype(np.bool_, copy=False),
    )


def load_agg_trades(
    symbol: str,
    start: str | date,
    end: str | date,
    *,
    cache_dir: Path = DEFAULT_CACHE,
    ensure: bool = True,
) -> AggTrades:
    """Load contiguous aggTrades for ``[start, end)`` UTC days (numpy)."""
    if ensure:
        paths = ensure_range(symbol, start, end, cache_dir=cache_dir)
    else:
        paths = [
            local_day_path(symbol, d, cache_dir=cache_dir)
            for d in date_range(start, end)
        ]
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"missing {len(missing)} cached days for {symbol}; "
                f"first={missing[0].name}"
            )

    ids: list[np.ndarray] = []
    px: list[np.ndarray] = []
    qty: list[np.ndarray] = []
    ts: list[np.ndarray] = []
    ibm: list[np.ndarray] = []
    for p in paths:
        a, b, c, d, e = _read_day_arrays(p)
        ids.append(a)
        px.append(b)
        qty.append(c)
        ts.append(d)
        ibm.append(e)
    if not ids:
        z = np.empty(0, dtype=np.int64)
        zf = np.empty(0, dtype=np.float64)
        zb = np.empty(0, dtype=np.bool_)
        return AggTrades(symbol, z, zf, zf, z, zb)

    return AggTrades(
        symbol=symbol,
        agg_trade_id=np.concatenate(ids),
        price=np.concatenate(px),
        quantity=np.concatenate(qty),
        transact_time_ms=np.concatenate(ts),
        is_buyer_maker=np.concatenate(ibm),
    )


def coverage_report(
    symbols: Iterable[str],
    start: str | date,
    end: str | date,
    *,
    cache_dir: Path = DEFAULT_CACHE,
) -> dict[str, dict[str, object]]:
    """Local cache presence for each symbol/day (no S3 calls)."""
    days = date_range(start, end)
    out: dict[str, dict[str, object]] = {}
    for sym in symbols:
        present = 0
        missing: list[str] = []
        bytes_ = 0
        for d in days:
            p = local_day_path(sym, d, cache_dir=cache_dir)
            if p.exists() and p.stat().st_size > 1000:
                present += 1
                bytes_ += p.stat().st_size
            else:
                missing.append(d.isoformat())
        out[sym] = {
            "present": present,
            "expected": len(days),
            "missing_n": len(missing),
            "missing_first": missing[:5],
            "bytes": bytes_,
        }
    return out


def pf_binance_symbol(pf_symbol: str) -> str:
    """Map Kraken PF_ → Binance USD-M tape symbol."""
    sym = PF_TO_BINANCE_UM.get(pf_symbol)
    if sym is None:
        # Heuristic: PF_FOOUSD → FOOUSDT
        raw = pf_symbol.replace("PF_", "").replace("USD", "")
        if raw == "XBT":
            raw = "BTC"
        sym = f"{raw}USDT"
    return sym


def iso_utc(ts_s: float) -> str:
    return datetime.fromtimestamp(float(ts_s), tz=timezone.utc).isoformat()
