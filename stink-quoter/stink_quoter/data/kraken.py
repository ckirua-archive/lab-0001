"""Kraken spot historical OHLCVT + trades for research (2026 focus).

What these archives provide
---------------------------
- Spot OHLCVT candles (S3 parquet): open/high/low/close/volume/trades
- Spot trades from local ``2026Q*`` zips (preferred): timestamp, price, volume,
  side (b/s), trade id

Defaults are scoped to **2026 only** (start clamped to 2026-01-01 UTC).
Local ``complete_*`` / ``2025Q*`` zips are ignored unless you pass an
explicit archive path via a custom client workflow.

What Kraken does NOT provide in these dumps
-------------------------------------------
- No historical L2 / order book snapshots
- No perpetual / PF_ futures (spot pairs only)
- Local ``ohlcvt/`` zips are empty here — candles come from S3 and/or
  aggregating local ``2026Q*`` trades when S3 has no 2026 bars yet
"""

from __future__ import annotations

import csv
import io
import os
import re
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Iterator, Literal, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as pafs
import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# Gaps / caveats (also re-exported)
# ---------------------------------------------------------------------------

DATA_GAPS: tuple[str, ...] = (
    "Research defaults are 2026-only (start clamped to 2026-01-01 UTC).",
    "Local trades prefer 2026Q* zips; complete_/2025Q* are not used by default.",
    "S3 OHLCV complete parquet currently ends ~2025-12-31; 2026 candles fall back to aggregating local 2026Q* trades.",
    "No historical L2 / order-book data in these archives.",
    "No PF_ / futures markets — spot pairs only.",
    "Local ohlcvt zips are empty; candles come from S3 and/or trade aggregation.",
    "DOGE spot pair is XDGUSD (alias DOGE → XDGUSD).",
    "S3 trade parquet lacks side; use local 2026Q* zips for side (b/s).",
)

ReturnKind = Literal["numpy", "arrow", "pandas"]
TradeSource = Literal["local", "s3", "auto"]

# 2026-01-01 00:00:00 UTC
YEAR_2026_START = 1767225600
# Known / discovered 2026 quarter labels → [start, end) unix
_QUARTER_2026: dict[str, tuple[int, int]] = {
    "2026Q1": (1767225600, 1775001600),  # 2026-01-01 → 2026-04-01
    "2026Q2": (1775001600, 1782864000),  # 2026-04-01 → 2026-07-01
    "2026Q3": (1782864000, 1790812800),  # 2026-07-01 → 2026-10-01
    "2026Q4": (1790812800, 1798761600),  # 2026-10-01 → 2027-01-01
}
_ZIP_2026_RE = re.compile(r"(2026Q[1-4])", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Ohlcvt:
    """NumPy OHLCVT slice: attribute access like ``bars.close``."""

    pair: str
    interval: int
    ts: np.ndarray  # int64 unix seconds
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    trades: np.ndarray  # int64

    def __len__(self) -> int:
        return int(self.ts.shape[0])

    @property
    def shape(self) -> tuple[int]:
        return (len(self),)


@dataclass(frozen=True, slots=True)
class Trades:
    """NumPy trade slice: ``.ts``, ``.price``, ``.volume``, ``.side`` (b/s)."""

    pair: str
    ts: np.ndarray  # float64 unix seconds
    price: np.ndarray
    volume: np.ndarray
    side: np.ndarray  # str ('b' / 's' from 2026Q1 Type column)
    trade_id: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.ts.shape[0])

    @property
    def shape(self) -> tuple[int]:
        return (len(self),)

# Common research aliases → Kraken spot pair codes
_PAIR_ALIASES: dict[str, str] = {
    "BTC": "XBTUSD",
    "XBT": "XBTUSD",
    "BTCUSD": "XBTUSD",
    "XBTUSD": "XBTUSD",
    "ETH": "ETHUSD",
    "ETHUSD": "ETHUSD",
    "DOGE": "XDGUSD",
    "DOGEUSD": "XDGUSD",
    "XDG": "XDGUSD",
    "XDGUSD": "XDGUSD",
    "SOL": "SOLUSD",
    "SOLUSD": "SOLUSD",
    "HYPE": "HYPEUSD",
    "HYPEUSD": "HYPEUSD",
    "XRP": "XRPUSD",
    "XRPUSD": "XRPUSD",
    "ADA": "ADAUSD",
    "ADAUSD": "ADAUSD",
    "LINK": "LINKUSD",
    "LINKUSD": "LINKUSD",
    # USDC quote markets (live execution when account is USDC-funded)
    "XBTUSDC": "XBTUSDC",
    "ETHUSDC": "ETHUSDC",
    "SOLUSDC": "SOLUSDC",
    "XRPUSDC": "XRPUSDC",
    "ADAUSDC": "ADAUSDC",
    "LINKUSDC": "LINKUSDC",
}


def resolve_pair(pair: str) -> str:
    """Map research aliases (BTC, DOGE, …) to Kraken spot codes (XBTUSD, XDGUSD)."""
    key = pair.strip().upper().replace("-", "").replace("/", "").replace("_", "")
    if key in _PAIR_ALIASES:
        return _PAIR_ALIASES[key]
    return key


def _clamp_2026(
    start: date | datetime | str | int | float | None,
    end: date | datetime | str | int | float | None,
) -> tuple[int, int | None]:
    """Apply 2026-only defaults: start defaults/clamps to 2026-01-01 UTC."""
    start_u = _to_unix(start)
    end_u = _to_unix(end)
    if start_u is None or start_u < YEAR_2026_START:
        start_u = YEAR_2026_START
    if end_u is not None and end_u <= YEAR_2026_START:
        # empty window — keep end as-is so filters return nothing
        pass
    return start_u, end_u


def _to_unix(ts: date | datetime | str | int | float | None) -> int | None:
    """Parse a boundary to unix seconds (UTC). ``None`` stays ``None``."""
    if ts is None:
        return None
    if isinstance(ts, (int, float)):
        return int(ts)
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return int(ts.timestamp())
    if isinstance(ts, date) and not isinstance(ts, datetime):
        dt = datetime(ts.year, ts.month, ts.day, tzinfo=timezone.utc)
        return int(dt.timestamp())
    if isinstance(ts, str):
        s = ts.strip()
        if s.isdigit():
            return int(s)
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            d = date.fromisoformat(s)
            return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    raise TypeError(f"unsupported timestamp type: {type(ts)!r}")


def _filter_ts(table: pa.Table, start: int | None, end: int | None) -> pa.Table:
    col = table["ts"]
    # trades parquet uses float ts; cast compare via float for safety
    if pa.types.is_floating(col.type):
        start_v = float(start) if start is not None else None
        end_v = float(end) if end is not None else None
    else:
        start_v, end_v = start, end
    mask = None
    if start_v is not None:
        mask = pc.greater_equal(col, start_v)
    if end_v is not None:
        m2 = pc.less(col, end_v)
        mask = m2 if mask is None else pc.and_(mask, m2)
    return table if mask is None else table.filter(mask)


def _col_np(table: pa.Table, name: str, dtype=None) -> np.ndarray:
    if name not in table.column_names:
        raise KeyError(name)
    arr = table[name].combine_chunks().to_numpy(zero_copy_only=False)
    if dtype is not None:
        return np.asarray(arr, dtype=dtype)
    return np.asarray(arr)


def ohlcvt_from_trades(trades: Trades, interval: int | str = 1) -> Ohlcvt:
    """Aggregate a :class:`Trades` slice into OHLCVT NumPy bars.

    Useful for 2026 research while S3 candle parquet still ends in 2025.
    """
    iv = int(interval)
    if iv <= 0:
        raise ValueError("interval must be positive minutes")
    n = len(trades)
    if n == 0:
        return Ohlcvt(
            pair=trades.pair,
            interval=iv,
            ts=np.empty(0, dtype=np.int64),
            open=np.empty(0, dtype=np.float64),
            high=np.empty(0, dtype=np.float64),
            low=np.empty(0, dtype=np.float64),
            close=np.empty(0, dtype=np.float64),
            volume=np.empty(0, dtype=np.float64),
            trades=np.empty(0, dtype=np.int64),
        )

    ts = np.asarray(trades.ts, dtype=np.float64)
    price = np.asarray(trades.price, dtype=np.float64)
    volume = np.asarray(trades.volume, dtype=np.float64)
    bucket = (np.floor(ts / (iv * 60.0)).astype(np.int64)) * (iv * 60)

    # Stable group boundaries assuming trades are time-ordered (2026 zips are).
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = bucket[1:] != bucket[:-1]
    starts = np.flatnonzero(change)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n

    nb = len(starts)
    out_ts = bucket[starts]
    out_open = np.empty(nb, dtype=np.float64)
    out_high = np.empty(nb, dtype=np.float64)
    out_low = np.empty(nb, dtype=np.float64)
    out_close = np.empty(nb, dtype=np.float64)
    out_vol = np.empty(nb, dtype=np.float64)
    out_n = np.empty(nb, dtype=np.int64)
    for i, (a, b) in enumerate(zip(starts, ends)):
        p = price[a:b]
        out_open[i] = p[0]
        out_high[i] = p.max()
        out_low[i] = p.min()
        out_close[i] = p[-1]
        out_vol[i] = volume[a:b].sum()
        out_n[i] = b - a
    return Ohlcvt(
        pair=trades.pair,
        interval=iv,
        ts=out_ts,
        open=out_open,
        high=out_high,
        low=out_low,
        close=out_close,
        volume=out_vol,
        trades=out_n,
    )


def _table_to_ohlcvt(table: pa.Table, pair: str, interval: int | str) -> Ohlcvt:
    iv = int(interval) if not isinstance(interval, str) else int(interval)
    n = table.num_rows
    if n == 0:
        return Ohlcvt(
            pair=pair,
            interval=iv,
            ts=np.empty(0, dtype=np.int64),
            open=np.empty(0, dtype=np.float64),
            high=np.empty(0, dtype=np.float64),
            low=np.empty(0, dtype=np.float64),
            close=np.empty(0, dtype=np.float64),
            volume=np.empty(0, dtype=np.float64),
            trades=np.empty(0, dtype=np.int64),
        )
    return Ohlcvt(
        pair=pair,
        interval=iv,
        ts=_col_np(table, "ts", np.int64),
        open=_col_np(table, "open", np.float64),
        high=_col_np(table, "high", np.float64),
        low=_col_np(table, "low", np.float64),
        close=_col_np(table, "close", np.float64),
        volume=_col_np(table, "volume", np.float64),
        trades=_col_np(table, "trades", np.int64),
    )


def _table_to_trades(table: pa.Table, pair: str) -> Trades:
    n = table.num_rows
    if n == 0:
        return Trades(
            pair=pair,
            ts=np.empty(0, dtype=np.float64),
            price=np.empty(0, dtype=np.float64),
            volume=np.empty(0, dtype=np.float64),
            side=np.empty(0, dtype=object),
            trade_id=np.empty(0, dtype=object),
        )
    if "side" in table.column_names:
        side = _col_np(table, "side")
    else:
        # S3 quarterly parquet currently lacks side; keep the field present.
        side = np.full(n, "", dtype=object)
    trade_id = _col_np(table, "trade_id") if "trade_id" in table.column_names else None
    return Trades(
        pair=pair,
        ts=_col_np(table, "ts", np.float64),
        price=_col_np(table, "price", np.float64),
        volume=_col_np(table, "volume", np.float64),
        side=side,
        trade_id=trade_id,
    )


def _as_return(
    table: pa.Table,
    return_: ReturnKind,
    *,
    kind: Literal["ohlcvt", "trades"],
    pair: str,
    interval: int | str | None = None,
):
    if return_ == "arrow":
        return table
    if return_ == "pandas":
        return table.to_pandas()
    if return_ == "numpy":
        if kind == "ohlcvt":
            assert interval is not None
            return _table_to_ohlcvt(table, pair, interval)
        return _table_to_trades(table, pair)
    raise ValueError(f"return_ must be 'numpy', 'arrow', or 'pandas', got {return_!r}")


def _rg_overlaps(rg_meta, col_name: str, start: int | None, end: int | None) -> bool:
    """Return False only when row-group statistics prove no overlap."""
    if start is None and end is None:
        return True
    for i in range(rg_meta.num_columns):
        col = rg_meta.column(i)
        if col.path_in_schema != col_name:
            continue
        stats = col.statistics
        if stats is None or not stats.has_min_max:
            return True
        rg_min, rg_max = stats.min, stats.max
        if end is not None and rg_min >= end:
            return False
        if start is not None and rg_max < start:
            return False
        return True
    return True


@dataclass
class ObjectStorageAuth:
    url: str
    region: str
    access_key: str
    secret_key: str


@dataclass
class KrakenData:
    """Research-friendly Kraken spot historical access.

    Defaults:
    - local zips under ``~/.data/kraken-historical/zips``
    - S3 bucket from ``S3_KRAKEN_BUCKET`` (after loading ``~/.env``)
    """

    local_root: Path = field(
        default_factory=lambda: Path(
            os.environ.get(
                "KRAKEN_HISTORICAL_ROOT",
                str(Path.home() / ".data" / "kraken-historical"),
            )
        ).expanduser()
    )
    bucket: str | None = None
    s3_prefix: str = "historical/data"
    auth: ObjectStorageAuth | None = None
    env_file: Path = field(default_factory=lambda: Path.home() / ".env")
    _fs: pafs.S3FileSystem | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.local_root = Path(self.local_root).expanduser()
        if self.auth is None or self.bucket is None:
            self._load_env()

    def _load_env(self) -> None:
        try:
            from dotenv import load_dotenv

            load_dotenv(self.env_file)
        except ImportError:
            pass
        if self.bucket is None:
            self.bucket = os.environ.get("S3_KRAKEN_BUCKET", "mercat-kraken")
        if self.auth is None:
            url = os.environ.get("S3_URL")
            region = os.environ.get("S3_REGION")
            access_key = os.environ.get("S3_ACCESS_KEY")
            secret_key = os.environ.get("S3_SECRET_KEY")
            if not all([url, region, access_key, secret_key]):
                raise RuntimeError(
                    "S3 credentials missing; set S3_URL/S3_REGION/S3_ACCESS_KEY/"
                    "S3_SECRET_KEY in ~/.env (or pass auth=)."
                )
            self.auth = ObjectStorageAuth(
                url=url, region=region, access_key=access_key, secret_key=secret_key
            )

    @property
    def trades_zip_dir(self) -> Path:
        return self.local_root / "zips" / "trades"

    @property
    def ohlcvt_zip_dir(self) -> Path:
        return self.local_root / "zips" / "ohlcvt"

    def s3(self) -> pafs.S3FileSystem:
        if self._fs is None:
            assert self.auth is not None
            endpoint = self.auth.url.replace("https://", "").replace("http://", "")
            scheme = "https" if self.auth.url.startswith("https") else "http"
            self._fs = pafs.S3FileSystem(
                access_key=self.auth.access_key,
                secret_key=self.auth.secret_key,
                endpoint_override=endpoint,
                region=self.auth.region,
                scheme=scheme,
            )
        return self._fs

    def ohlcvt_s3_path(self, pair: str, interval: int | str) -> str:
        pair = resolve_pair(pair)
        interval = str(int(interval)) if not isinstance(interval, str) else interval
        return f"{self.bucket}/{self.s3_prefix}/ohlcvt/complete/{pair}/{interval}.parquet.zstd"

    def trades_s3_path(self, pair: str, *, quarterly: str | None = None) -> str:
        pair = resolve_pair(pair)
        if quarterly:
            return (
                f"{self.bucket}/{self.s3_prefix}/trades/quarterly/"
                f"{quarterly}/{pair}.parquet.zstd"
            )
        return f"{self.bucket}/{self.s3_prefix}/trades/complete/{pair}.parquet.zstd"

    # ------------------------------------------------------------------
    # OHLCVT
    # ------------------------------------------------------------------

    def load_ohlcvt(
        self,
        pair: str,
        interval: int | str = 1,
        start: date | datetime | str | int | float | None = None,
        end: date | datetime | str | int | float | None = None,
        *,
        return_: ReturnKind = "numpy",
        columns: Sequence[str] | None = None,
        source: Literal["s3", "trades", "auto"] = "auto",
    ):
        """Load spot OHLCVT for 2026 research.

        Default return is :class:`Ohlcvt` (NumPy). ``start`` defaults/clamps to
        2026-01-01. ``source``:

        - ``s3`` — complete OHLCV parquet filtered to the window (currently empty
          for pure-2026 windows; archive ends ~2025-12-31)
        - ``trades`` — aggregate local/S3 2026 trades into bars
        - ``auto`` — try S3, then fall back to trade aggregation if empty
        """
        pair = resolve_pair(pair)
        start_u, end_u = _clamp_2026(start, end)
        iv = int(interval)

        def from_s3():
            path = self.ohlcvt_s3_path(pair, iv)
            fs = self.s3()
            pf = pq.ParquetFile(path, filesystem=fs)
            cols = list(columns) if columns else None
            tables: list[pa.Table] = []
            for i in range(pf.metadata.num_row_groups):
                rg = pf.metadata.row_group(i)
                if not _rg_overlaps(rg, "ts", start_u, end_u):
                    continue
                t = pf.read_row_group(i, columns=cols)
                t = _filter_ts(t, start_u, end_u)
                if t.num_rows:
                    tables.append(t)
            if not tables:
                empty = pf.read_row_group(0, columns=cols).slice(0, 0)
                return _as_return(empty, return_, kind="ohlcvt", pair=pair, interval=iv)
            out = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
            return _as_return(out, return_, kind="ohlcvt", pair=pair, interval=iv)

        def from_trades():
            # Bound trade volume for bar building; None = full window.
            tr = self.load_trades(
                pair, start=start_u, end=end_u, source="auto", limit=None, return_="numpy"
            )
            bars = ohlcvt_from_trades(tr, interval=iv)
            if return_ == "numpy":
                return bars
            # Rebuild arrow/pandas from arrays when requested.
            table = pa.table(
                {
                    "pair": pa.array([bars.pair] * len(bars), type=pa.string()),
                    "interval": pa.array([str(bars.interval)] * len(bars), type=pa.string()),
                    "ts": pa.array(bars.ts),
                    "open": pa.array(bars.open),
                    "high": pa.array(bars.high),
                    "low": pa.array(bars.low),
                    "close": pa.array(bars.close),
                    "volume": pa.array(bars.volume),
                    "trades": pa.array(bars.trades),
                }
            )
            return _as_return(table, return_, kind="ohlcvt", pair=pair, interval=iv)

        if source == "s3":
            return from_s3()
        if source == "trades":
            return from_trades()
        if source != "auto":
            raise ValueError(f"source must be s3|trades|auto, got {source!r}")

        s3_out = from_s3()
        n = len(s3_out) if isinstance(s3_out, Ohlcvt) else (
            s3_out.num_rows if hasattr(s3_out, "num_rows") else len(s3_out)
        )
        if n > 0:
            return s3_out
        return from_trades()

    # ------------------------------------------------------------------
    # Trades — S3 parquet
    # ------------------------------------------------------------------

    def _iter_trades_s3(
        self,
        pair: str,
        start_u: int | None,
        end_u: int | None,
        *,
        quarterly: str | None = None,
        batch_rows: int = 250_000,
    ) -> Iterator[pa.Table]:
        path = self.trades_s3_path(pair, quarterly=quarterly)
        fs = self.s3()
        pf = pq.ParquetFile(path, filesystem=fs)
        for i in range(pf.metadata.num_row_groups):
            rg = pf.metadata.row_group(i)
            if not _rg_overlaps(rg, "ts", start_u, end_u):
                continue
            t = _filter_ts(pf.read_row_group(i), start_u, end_u)
            if not t.num_rows:
                continue
            # optionally slice into smaller batches
            if t.num_rows <= batch_rows:
                yield t
            else:
                for off in range(0, t.num_rows, batch_rows):
                    yield t.slice(off, min(batch_rows, t.num_rows - off))

    # ------------------------------------------------------------------
    # Trades — local zips
    # ------------------------------------------------------------------

    def list_trade_zips(self, *, year_2026_only: bool = True) -> list[Path]:
        d = self.trades_zip_dir
        if not d.is_dir():
            return []
        zips = sorted(d.glob("*.zip"))
        if not year_2026_only:
            return zips
        return [p for p in zips if _ZIP_2026_RE.search(p.name)]

    def _zip_candidates(
        self,
        start_u: int | None,
        end_u: int | None,
    ) -> list[Path]:
        """Pick local ``2026Q*`` trade zips only (never complete_/2025Q*)."""
        zips = self.list_trade_zips(year_2026_only=True)
        if not zips:
            raise FileNotFoundError(
                f"no 2026Q* trade zips under {self.trades_zip_dir} "
                "(expected e.g. 2026Q1_Kraken_Trading_History_Q1_2026.zip)"
            )

        by_q: dict[str, Path] = {}
        for path in zips:
            m = _ZIP_2026_RE.search(path.name)
            if m:
                by_q[m.group(1).upper()] = path

        # Prefer quarters overlapping the window; fall back to all 2026 zips.
        picked: list[Path] = []
        for q, (q0, q1) in _QUARTER_2026.items():
            path = by_q.get(q)
            if path is None:
                continue
            if start_u is not None and start_u >= q1:
                continue
            if end_u is not None and end_u <= q0:
                continue
            picked.append(path)

        if not picked:
            # Window might extend past known quarter map — use whatever 2026 zips exist.
            picked = [by_q[k] for k in sorted(by_q)]
        return picked

    def _s3_quarter_labels(self, start_u: int, end_u: int | None) -> list[str]:
        """2026 quarter folder names overlapping the window."""
        labels: list[str] = []
        for q, (q0, q1) in _QUARTER_2026.items():
            if start_u >= q1:
                continue
            if end_u is not None and end_u <= q0:
                continue
            labels.append(q)
        return labels or ["2026Q1"]

    @staticmethod
    def _find_pair_member(zf: zipfile.ZipFile, pair: str) -> str | None:
        target = f"{pair}.csv"
        for name in zf.namelist():
            if PurePosixPath(name).name == target and not name.endswith("/"):
                return name
        return None

    def _iter_trades_zip_file(
        self,
        zip_path: Path,
        pair: str,
        start_u: int | None,
        end_u: int | None,
        *,
        batch_rows: int = 100_000,
    ) -> Iterator[pa.Table]:
        pair = resolve_pair(pair)
        with zipfile.ZipFile(zip_path) as zf:
            member = self._find_pair_member(zf, pair)
            if member is None:
                return
            with zf.open(member) as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
                first = text.readline()
                if not first:
                    return

                # 2026Q*: Price,Volume,Timestamp,Type,Miscellaneous,Trade ID
                headered = first.lower().startswith("price,")

                ts_buf: list[float] = []
                price_buf: list[float] = []
                vol_buf: list[float] = []
                side_buf: list[str] = []
                id_buf: list[str] = []

                def flush() -> pa.Table | None:
                    if not ts_buf:
                        return None
                    table = pa.table(
                        {
                            "pair": pa.array([pair] * len(ts_buf), type=pa.string()),
                            "ts": pa.array(ts_buf, type=pa.float64()),
                            "price": pa.array(price_buf, type=pa.float64()),
                            "volume": pa.array(vol_buf, type=pa.float64()),
                            "side": pa.array(side_buf, type=pa.string()),
                            "trade_id": pa.array(id_buf, type=pa.string()),
                        }
                    )
                    ts_buf.clear()
                    price_buf.clear()
                    vol_buf.clear()
                    side_buf.clear()
                    id_buf.clear()
                    return table

                def take(ts: float, price: float, vol: float, side: str = "", tid: str = "") -> pa.Table | None:
                    if start_u is not None and ts < start_u:
                        return None
                    if end_u is not None and ts >= end_u:
                        raise _StopZip()
                    ts_buf.append(ts)
                    price_buf.append(price)
                    vol_buf.append(vol)
                    side_buf.append(side)
                    id_buf.append(tid)
                    if len(ts_buf) >= batch_rows:
                        return flush()
                    return None

                try:
                    if headered:
                        for row in csv.reader(text):
                            if not row or len(row) < 3:
                                continue
                            price = float(row[0])
                            vol = float(row[1])
                            ts = float(row[2])
                            side = row[3] if len(row) > 3 else ""
                            # Kraken 2026Q1 rows often have an empty field before trade id:
                            # price,vol,ts,side,misc,,trade_id
                            if len(row) >= 7 and row[6]:
                                tid = row[6]
                            elif len(row) >= 6:
                                tid = row[5]
                            else:
                                tid = ""
                            batch = take(ts, price, vol, side, tid)
                            if batch is not None:
                                yield batch
                    else:
                        for line in _line_iter(first, text):
                            if not line or line.startswith("#"):
                                continue
                            parts = line.split(",")
                            if len(parts) < 3:
                                continue
                            batch = take(float(parts[0]), float(parts[1]), float(parts[2]))
                            if batch is not None:
                                yield batch
                except _StopZip:
                    pass

                leftover = flush()
                if leftover is not None:
                    yield leftover

    def iter_trades(
        self,
        pair: str,
        start: date | datetime | str | int | float | None = None,
        end: date | datetime | str | int | float | None = None,
        *,
        source: TradeSource = "auto",
        batch_rows: int = 100_000,
        limit: int | None = None,
    ) -> Iterator[pa.Table]:
        """Stream trade batches (pyarrow Tables); 2026-only by default."""
        pair = resolve_pair(pair)
        start_u, end_u = _clamp_2026(start, end)
        src = source
        if src == "auto":
            src = "local" if self.list_trade_zips(year_2026_only=True) else "s3"

        remaining = limit
        batches: Iterator[pa.Table]
        if src == "local":
            zips = self._zip_candidates(start_u, end_u)

            def _local() -> Iterator[pa.Table]:
                for zp in zips:
                    yield from self._iter_trades_zip_file(
                        zp, pair, start_u, end_u, batch_rows=batch_rows
                    )

            batches = _local()
        elif src == "s3":
            # Prefer 2026 quarterly parquet (not the multi-year complete dump).
            labels = self._s3_quarter_labels(start_u, end_u)

            def _s3() -> Iterator[pa.Table]:
                for q in labels:
                    yield from self._iter_trades_s3(
                        pair,
                        start_u,
                        end_u,
                        quarterly=q,
                        batch_rows=batch_rows,
                    )

            batches = _s3()
        else:
            raise ValueError(f"source must be local|s3|auto, got {source!r}")

        for batch in batches:
            if remaining is not None:
                if remaining <= 0:
                    return
                if batch.num_rows > remaining:
                    batch = batch.slice(0, remaining)
                remaining -= batch.num_rows
            yield batch

    def load_trades(
        self,
        pair: str,
        start: date | datetime | str | int | float | None = None,
        end: date | datetime | str | int | float | None = None,
        *,
        source: TradeSource = "auto",
        limit: int | None = 100_000,
        return_: ReturnKind = "numpy",
    ):
        """Load a bounded 2026 trade slice.

        Default return is :class:`Trades` (NumPy: ``.ts``, ``.price``,
        ``.volume``, ``.side``). Local ``2026Q*`` zips are preferred so ``side``
        is populated from the Type column.

        ``start`` defaults/clamps to 2026-01-01. ``limit`` defaults to 100_000.
        """
        pair = resolve_pair(pair)
        tables: list[pa.Table] = []
        n = 0
        for batch in self.iter_trades(
            pair, start=start, end=end, source=source, limit=limit
        ):
            tables.append(batch)
            n += batch.num_rows
            if limit is not None and n >= limit:
                break
        if not tables:
            schema = pa.schema(
                [
                    ("pair", pa.string()),
                    ("ts", pa.float64()),
                    ("price", pa.float64()),
                    ("volume", pa.float64()),
                    ("side", pa.string()),
                    ("trade_id", pa.string()),
                ]
            )
            return _as_return(
                pa.Table.from_pylist([], schema=schema),
                return_,
                kind="trades",
                pair=pair,
            )
        out = pa.concat_tables(tables, promote_options="default")
        if limit is not None and out.num_rows > limit:
            out = out.slice(0, limit)
        return _as_return(out, return_, kind="trades", pair=pair)


class _StopZip(Exception):
    """Internal: stop reading a time-ordered zip member past ``end``."""


def _line_iter(first: str, rest: io.TextIOWrapper) -> Iterator[str]:
    yield first.rstrip("\r\n")
    for line in rest:
        yield line.rstrip("\r\n")


# ---------------------------------------------------------------------------
# Module-level convenience (shared default client)
# ---------------------------------------------------------------------------

_default: KrakenData | None = None


def _client() -> KrakenData:
    global _default
    if _default is None:
        _default = KrakenData()
    return _default


def load_ohlcvt(
    pair: str,
    interval: int | str = 1,
    start: date | datetime | str | int | float | None = None,
    end: date | datetime | str | int | float | None = None,
    *,
    return_: ReturnKind = "numpy",
    columns: Sequence[str] | None = None,
    source: Literal["s3", "trades", "auto"] = "auto",
    client: KrakenData | None = None,
):
    """Load 2026 OHLCVT. See :meth:`KrakenData.load_ohlcvt`."""
    return (client or _client()).load_ohlcvt(
        pair,
        interval=interval,
        start=start,
        end=end,
        return_=return_,
        columns=columns,
        source=source,
    )


def load_trades(
    pair: str,
    start: date | datetime | str | int | float | None = None,
    end: date | datetime | str | int | float | None = None,
    *,
    source: TradeSource = "auto",
    limit: int | None = 100_000,
    return_: ReturnKind = "numpy",
    client: KrakenData | None = None,
):
    """Load a bounded trade slice. See :meth:`KrakenData.load_trades`."""
    return (client or _client()).load_trades(
        pair, start=start, end=end, source=source, limit=limit, return_=return_
    )


def iter_trades(
    pair: str,
    start: date | datetime | str | int | float | None = None,
    end: date | datetime | str | int | float | None = None,
    *,
    source: TradeSource = "auto",
    batch_rows: int = 100_000,
    limit: int | None = None,
    client: KrakenData | None = None,
) -> Iterator[pa.Table]:
    """Stream trade batches. See :meth:`KrakenData.iter_trades`."""
    return (client or _client()).iter_trades(
        pair, start=start, end=end, source=source, batch_rows=batch_rows, limit=limit
    )
