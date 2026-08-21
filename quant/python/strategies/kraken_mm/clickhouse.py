"""Best-effort ClickHouse sink for Kraken MM ops + PnL (fills / equity / heartbeats).

Equity from gateway ``futures.flex_margin`` (stink-style ``portfolio_value``).
Daily PnL = equity − UTC day-open equity.

Env (from ``~/.env`` / process)::

    CLICKHOUSE_HOST                 required to enable
    CLICKHOUSE_PORT                 native TCP (default 9000)
    CLICKHOUSE_USER                 default ``default``
    CLICKHOUSE_PASSWORD
    KRAKEN_MM_CLICKHOUSE            ``0``/``false`` disables; otherwise on when host set
    KRAKEN_MM_CLICKHOUSE_DATABASE   default ``kraken_mm`` (never ``kraken_eu`` MD)
    KRAKEN_MM_CLICKHOUSE_SNAPSHOT_S account snapshot cadence seconds (default 30)
    KRAKEN_MM_CLICKHOUSE_HB_S       heartbeat cadence (default 30; ``0`` off)
    KRAKEN_MM_DAILY_PNL             ``0``/``false`` disables UTC daily equity PnL (default on)

Inserts use ``async_insert=1, wait_for_async_insert=0`` and never raise to callers.

Fills are idempotent: every row carries a deterministic ``dedupe_key`` (see
``fill_dedupe_key``) which is the ReplacingMergeTree sort key, and the sink keeps a
watermark on disk (``KRAKEN_MM_FILL_WATERMARK``) so a restart does not re-insert the
window the gateway replays.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

log = logging.getLogger("kraken_mm.clickhouse")

DEFAULT_DATABASE = "kraken_mm"
DEFAULT_FILLS_TABLE = "fills"
DEFAULT_SNAPSHOTS_TABLE = "account_snapshots"
DEFAULT_HEARTBEATS_TABLE = "heartbeats"
DEFAULT_QUOTES_TABLE = "quote_snapshots"
DEFAULT_LEGS_TABLE = "leg_snapshots"
DEFAULT_MARKOUTS_TABLE = "fills_markouts"
DEFAULT_SNAPSHOT_INTERVAL_S = 30.0
VENUE = "kraken"

DDL_DATABASE = "CREATE DATABASE IF NOT EXISTS {db}"

# ClickHouse-side mirror of ``fill_dedupe_key``. New writers send ``dedupe_key``
# explicitly; this DEFAULT only fires for a writer that predates the column, so an
# already-running process cannot land empty keys that would collapse unrelated
# rows. The ``tid:`` branch (every real venue fill) matches the Python helper
# exactly; the synthetic branch may differ in float formatting, which costs a
# missed collapse rather than a wrong one.
_DEDUPE_KEY_DEFAULT = """if(
        trade_id != '' AND toString(src) != 'size_delta' AND NOT startsWith(trade_id, 'flatten:'),
        concat('tid:', trade_id, '|', lower(toString(side))),
        concat('syn:', substring(lower(hex(SHA1(concat(
            toString(src), '|', toString(instrument), '|', lower(toString(side)), '|',
            if(startsWith(trade_id, 'flatten:'), 'flatten', trade_id), '|', {order_id}, '|',
            toString(price), '|', toString(amount), '|', toString(ifNull(amount_btc, 0))
        )))), 1, 24))
    )"""

DDL_FILLS = """
CREATE TABLE IF NOT EXISTS {db}.{table}
(
    `ts` DateTime64(3, 'UTC'),
    `instrument` LowCardinality(String),
    `side` LowCardinality(String) DEFAULT '',
    `price` Float64 DEFAULT 0,
    `amount` Float64 DEFAULT 0,
    `amount_btc` Nullable(Float64),
    `fee` Nullable(Float64),
    `fee_currency` LowCardinality(String) DEFAULT 'USD',
    `liquidity` LowCardinality(String) DEFAULT '',
    `order_id` String DEFAULT '',
    `trade_id` String DEFAULT '',
    `mark_price` Nullable(Float64),
    `index_price` Nullable(Float64),
    `fee_est_btc` Nullable(Float64),
    `src` LowCardinality(String) DEFAULT 'live',
    `dedupe_key` String DEFAULT DEDUPE_DEFAULT_FILLS,
    `inserted_at` DateTime64(3, 'UTC') DEFAULT now64(3)
)
ENGINE = ReplacingMergeTree(inserted_at)
PARTITION BY toYYYYMM(ts)
ORDER BY (instrument, dedupe_key)
""".replace("DEDUPE_DEFAULT_FILLS", _DEDUPE_KEY_DEFAULT.format(order_id="order_id"))

# `ts` must NOT appear in the fills sort key: a replayed fill arrives with a fresh
# wall-clock ts, so any key containing ts is unique per re-insert and the
# ReplacingMergeTree can never collapse it. Keyed on dedupe_key instead.
#
# `src` is deliberately absent too: Kraken reports one fill under both `taker` and
# `takerAfterEdit`, which would otherwise survive as two rows. Sources that must
# stay distinct already differ in the key itself — `src` is hashed into synthetic
# keys, and Deribit's notify rows carry no instrument while size_delta rows do.
FILLS_SORT_KEY = "instrument, dedupe_key"
LEGACY_FILLS_SORT_KEY = "instrument, ts, trade_id, order_id"

FILL_COLUMN_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("dedupe_key", f"String DEFAULT {_DEDUPE_KEY_DEFAULT.format(order_id='order_id')}"),
)

DDL_ACCOUNT_SNAPSHOTS = """
CREATE TABLE IF NOT EXISTS {db}.{table}
(
    `ts` DateTime64(3, 'UTC'),
    `venue` LowCardinality(String) DEFAULT 'kraken',
    `currency` LowCardinality(String) DEFAULT 'USD',
    `equity` Float64 DEFAULT 0,
    `balance` Float64 DEFAULT 0,
    `available` Float64 DEFAULT 0,
    `session_upl` Float64 DEFAULT 0,
    `total_pl` Float64 DEFAULT 0,
    `session_pnl` Nullable(Float64),
    `equity_init` Nullable(Float64),
    `daily_pnl` Nullable(Float64),
    `day_open_equity` Nullable(Float64),
    `day_key` LowCardinality(String) DEFAULT '',
    `pos_upl` Nullable(Float64),
    `pos_rpnl` Nullable(Float64),
    `net_delta` Float64 DEFAULT 0,
    `fees_est` Nullable(Float64),
    `fee_balance` Nullable(Float64),
    `maker_fee_bps` Nullable(Float64),
    `taker_fee_bps` Nullable(Float64),
    `open_positions_count` UInt16 DEFAULT 0,
    `open_orders_count` UInt16 DEFAULT 0,
    `src` LowCardinality(String) DEFAULT 'live',
    `inserted_at` DateTime64(3, 'UTC') DEFAULT now64(3)
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(ts)
ORDER BY (venue, currency, ts)
"""

# Existing live tables may predate daily_pnl columns — ADD IF NOT EXISTS on ensure_schema.
SNAPSHOT_COLUMN_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("daily_pnl", "Nullable(Float64)"),
    ("day_open_equity", "Nullable(Float64)"),
    ("day_key", "LowCardinality(String) DEFAULT ''"),
)

DDL_HEARTBEATS = """
CREATE TABLE IF NOT EXISTS {db}.{table}
(
    `ts` DateTime64(3, 'UTC'),
    `impl` LowCardinality(String) DEFAULT '',
    `component` LowCardinality(String) DEFAULT 'mm',
    `ok` UInt8 DEFAULT 0,
    `connected` UInt8 DEFAULT 0,
    `authed` UInt8 DEFAULT 0,
    `live_orders` UInt8 DEFAULT 0,
    `shm_notify` UInt8 DEFAULT 0,
    `use_prod` UInt8 DEFAULT 0,
    `uptime_s` Nullable(Float64),
    `instruments` UInt32 DEFAULT 0,
    `last_error` String DEFAULT '',
    `src` LowCardinality(String) DEFAULT 'runner',
    `inserted_at` DateTime64(3, 'UTC') DEFAULT now64(3)
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(ts)
ORDER BY (ts, component, impl)
"""

DDL_QUOTE_SNAPSHOTS = """
CREATE TABLE IF NOT EXISTS {db}.{table}
(
    `ts` DateTime64(3, 'UTC'),
    `instrument` LowCardinality(String),
    `mid` Nullable(Float64),
    `bid_px` Nullable(Float64),
    `ask_px` Nullable(Float64),
    `bid_amt` Nullable(Float64),
    `ask_amt` Nullable(Float64),
    `n_bids` UInt8 DEFAULT 0,
    `n_asks` UInt8 DEFAULT 0,
    `reason` LowCardinality(String) DEFAULT '',
    `touch_bid` Nullable(Float64),
    `touch_ask` Nullable(Float64),
    `book_spread_bps` Nullable(Float64),
    `half_bps` Nullable(Float64),
    `bid_dist_bps` Nullable(Float64),
    `ask_dist_bps` Nullable(Float64),
    `bid_mode` LowCardinality(String) DEFAULT '',
    `ask_mode` LowCardinality(String) DEFAULT '',
    `src` LowCardinality(String) DEFAULT 'live',
    `inserted_at` DateTime64(3, 'UTC') DEFAULT now64(3)
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(ts)
ORDER BY (instrument, ts)
"""

DDL_LEG_SNAPSHOTS = """
CREATE TABLE IF NOT EXISTS {db}.{table}
(
    `ts` DateTime64(3, 'UTC'),
    `instrument` LowCardinality(String),
    `underlying` LowCardinality(String) DEFAULT 'XBT',
    `size` Float64 DEFAULT 0,
    `entry_px` Nullable(Float64),
    `mark_px` Nullable(Float64),
    `mid` Nullable(Float64),
    `leg_pnl_usd` Nullable(Float64),
    `src` LowCardinality(String) DEFAULT 'live',
    `inserted_at` DateTime64(3, 'UTC') DEFAULT now64(3)
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(ts)
ORDER BY (instrument, ts)
"""

QUOTE_COLUMN_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("touch_bid", "Nullable(Float64)"),
    ("touch_ask", "Nullable(Float64)"),
    ("book_spread_bps", "Nullable(Float64)"),
    ("half_bps", "Nullable(Float64)"),
    ("bid_dist_bps", "Nullable(Float64)"),
    ("ask_dist_bps", "Nullable(Float64)"),
    ("bid_mode", "LowCardinality(String) DEFAULT ''"),
    ("ask_mode", "LowCardinality(String) DEFAULT ''"),
)

DEFAULT_LEGS_TABLE = "leg_snapshots"
DEFAULT_HB_INTERVAL_S = 30.0
DEFAULT_DAILY_PNL_STATE = Path(__file__).resolve().parent / "logs" / "kraken_mm_daily_pnl.json"


DDL_FILLS_MARKOUTS = """
CREATE TABLE IF NOT EXISTS {db}.{table}
(
    `ts` DateTime64(3, 'UTC'),
    `instrument` LowCardinality(String),
    `side` LowCardinality(String) DEFAULT '',
    `trade_id` String DEFAULT '',
    `price` Float64 DEFAULT 0,
    `amount` Float64 DEFAULT 0,
    `amount_btc` Nullable(Float64),
    `mid_at_fill` Float64,
    `mid_1s` Nullable(Float64),
    `mid_5s` Nullable(Float64),
    `mid_30s` Nullable(Float64),
    `markout_1s_bps` Nullable(Float64),
    `markout_5s_bps` Nullable(Float64),
    `markout_30s_bps` Nullable(Float64),
    `fee_bps` Nullable(Float64),
    `live` UInt8 DEFAULT 0,
    `src` LowCardinality(String) DEFAULT 'paper',
    `dedupe_key` String DEFAULT DEDUPE_DEFAULT_MARKOUTS,
    `inserted_at` DateTime64(3, 'UTC') DEFAULT now64(3)
)
ENGINE = ReplacingMergeTree(inserted_at)
PARTITION BY toYYYYMM(ts)
ORDER BY (instrument, src, dedupe_key)
""".replace("DEDUPE_DEFAULT_MARKOUTS", _DEDUPE_KEY_DEFAULT.format(order_id="''"))

# Markouts keep `src` so a retroactive `backfill:*` pass sits alongside rows the
# live logger wrote, rather than silently replacing them.
MARKOUTS_SORT_KEY = "instrument, src, dedupe_key"
LEGACY_MARKOUTS_SORT_KEY = "instrument, ts, trade_id, side"

MARKOUT_COLUMN_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("dedupe_key", f"String DEFAULT {_DEDUPE_KEY_DEFAULT.format(order_id=chr(39) * 2)}"),
)

FILL_INSERT_COLUMNS = (
    "ts",
    "instrument",
    "side",
    "price",
    "amount",
    "amount_btc",
    "fee",
    "fee_currency",
    "liquidity",
    "order_id",
    "trade_id",
    "mark_price",
    "index_price",
    "fee_est_btc",
    "src",
    "dedupe_key",
)

SNAPSHOT_INSERT_COLUMNS = (
    "ts",
    "venue",
    "currency",
    "equity",
    "balance",
    "available",
    "session_upl",
    "total_pl",
    "session_pnl",
    "equity_init",
    "pos_upl",
    "pos_rpnl",
    "net_delta",
    "fees_est",
    "fee_balance",
    "maker_fee_bps",
    "taker_fee_bps",
    "open_positions_count",
    "open_orders_count",
    "daily_pnl",
    "day_open_equity",
    "day_key",
    "src",
)

HEARTBEAT_INSERT_COLUMNS = (
    "ts",
    "impl",
    "component",
    "ok",
    "connected",
    "authed",
    "live_orders",
    "shm_notify",
    "use_prod",
    "uptime_s",
    "instruments",
    "last_error",
    "src",
)

QUOTE_INSERT_COLUMNS = (
    "ts",
    "instrument",
    "mid",
    "bid_px",
    "ask_px",
    "bid_amt",
    "ask_amt",
    "n_bids",
    "n_asks",
    "reason",
    "touch_bid",
    "touch_ask",
    "book_spread_bps",
    "half_bps",
    "bid_dist_bps",
    "ask_dist_bps",
    "bid_mode",
    "ask_mode",
    "src",
)

LEG_INSERT_COLUMNS = (
    "ts",
    "instrument",
    "underlying",
    "size",
    "entry_px",
    "mark_px",
    "mid",
    "leg_pnl_usd",
    "src",
)


MARKOUT_INSERT_COLUMNS = (
    "ts",
    "instrument",
    "side",
    "trade_id",
    "price",
    "amount",
    "amount_btc",
    "mid_at_fill",
    "mid_1s",
    "mid_5s",
    "mid_30s",
    "markout_1s_bps",
    "markout_5s_bps",
    "markout_30s_bps",
    "fee_bps",
    "live",
    "src",
    "dedupe_key",
)

_ASYNC_SETTINGS = {"async_insert": 1, "wait_for_async_insert": 0}

DEFAULT_FILL_WATERMARK_PATH = (
    Path.home() / ".local" / "state" / "kraken-mm" / "fill_watermark.json"
)
FILL_WATERMARK_MAX_KEYS = 20_000


def _load_dotenv() -> None:
    env_path = Path.home() / ".env"
    if not env_path.is_file():
        return
    try:
        for line in env_path.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'").strip('"'))
    except OSError:
        pass


def clickhouse_enabled() -> bool:
    """True when host is set and ``KRAKEN_MM_CLICKHOUSE`` is not an explicit off."""
    raw = os.environ.get("KRAKEN_MM_CLICKHOUSE", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    host = (os.environ.get("CLICKHOUSE_HOST") or "").strip()
    return bool(host)


def database_name() -> str:
    raw = (os.environ.get("KRAKEN_MM_CLICKHOUSE_DATABASE") or "").strip()
    return raw or DEFAULT_DATABASE


def fills_table_fqn(database: str | None = None) -> str:
    return f"{database or database_name()}.{DEFAULT_FILLS_TABLE}"


def snapshots_table_fqn(database: str | None = None) -> str:
    return f"{database or database_name()}.{DEFAULT_SNAPSHOTS_TABLE}"


def heartbeats_table_fqn(database: str | None = None) -> str:
    return f"{database or database_name()}.{DEFAULT_HEARTBEATS_TABLE}"


def quotes_table_fqn(database: str | None = None) -> str:
    return f"{database or database_name()}.{DEFAULT_QUOTES_TABLE}"


def markouts_table_fqn(database: str | None = None) -> str:
    return f"{database or database_name()}.{DEFAULT_MARKOUTS_TABLE}"


def snapshot_interval_s() -> float:
    raw = (os.environ.get("KRAKEN_MM_CLICKHOUSE_SNAPSHOT_S") or "").strip()
    if not raw:
        return DEFAULT_SNAPSHOT_INTERVAL_S
    try:
        return max(5.0, float(raw))
    except (TypeError, ValueError):
        return DEFAULT_SNAPSHOT_INTERVAL_S


def _ts_to_dt(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    # Deribit often sends ms epoch
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if x > 1e12:  # ms
        x /= 1000.0
    elif x > 1e10:  # us
        x /= 1e6
    try:
        return datetime.fromtimestamp(x, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


def _opt_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_u8(value: Any) -> int:
    if isinstance(value, bool):
        return 1 if value else 0
    try:
        return 1 if int(value) else 0
    except (TypeError, ValueError):
        return 1 if value else 0


def _venue_fill_ts(row: Mapping[str, Any]) -> float | None:
    """Venue fill time from a Kraken Futures fill dict, or ``None``.

    Kraken sends ISO-8601 ``fillTime``; without this the row falls back to
    ``time.time()``, so a replayed fill lands under a different ts and stops
    looking like the row already stored.
    """
    raw_iso = str(row.get("fillTime") or row.get("fill_time") or "").strip()
    if raw_iso:
        try:
            return datetime.fromisoformat(raw_iso.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    for key in ("timestamp", "trade_ts", "time"):
        try:
            value = float(row.get(key) or 0.0)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value / 1000.0 if value > 1e12 else value
    return None


def _q(value: Any) -> str:
    """Stable short representation of a float for hashing."""
    f = _opt_float(value)
    return "" if f is None else f"{f:.10g}"


def fill_dedupe_key(row: Mapping[str, Any]) -> str:
    """Deterministic natural key for one fill, stable across re-emissions.

    Venue fills carry a unique ``trade_id`` and key on it directly. The sink also
    fabricates rows whose ``trade_id`` is a shared label rather than an id
    (``flatten:<reason>:<instrument>`` and the ``size_delta`` notify hint, which is
    reused across instruments); those key on content instead so that repeated
    observations of one event collapse while genuinely different events survive.

    The flatten label also carries the *reason* we flattened, and one trade can be
    reported under two reasons within a few hundred ms (``discrete_soft_pt`` then
    ``max_net_delta``). Reason is a description of intent, not of what filled, so it
    is stripped from the key. The trade-off is that two genuinely separate flattens
    with identical instrument/side/price/amount collapse into one; that is the
    conservative direction here, and such rows are indistinguishable anyway.
    """
    src = str(row.get("src") or "").strip()
    trade_id = str(row.get("trade_id") or row.get("tradeId") or "").strip()
    side = str(row.get("side") or "").strip().lower()
    synthetic = (
        not trade_id
        or src == "size_delta"
        or trade_id.startswith("flatten:")
    )
    if not synthetic:
        return f"tid:{trade_id}|{side}"
    label = "flatten" if trade_id.startswith("flatten:") else trade_id
    payload = "|".join(
        (
            src,
            str(row.get("instrument") or "").strip(),
            side,
            label,
            str(row.get("order_id") or row.get("orderId") or "").strip(),
            _q(row.get("price")),
            _q(row.get("amount")),
            _q(row.get("amount_btc")),
        )
    )
    return "syn:" + hashlib.sha1(payload.encode("utf-8")).hexdigest()[:24]


def enrich_fill_row(row: Mapping[str, Any], *, src: str | None = None) -> dict[str, Any]:
    """Normalize a Deribit trade / synthetic fill dict for ClickHouse."""
    out = dict(row)
    ts = out.get("ts")
    if ts is None:
        ts = _venue_fill_ts(out)
        if ts is None:
            ts = time.time()
        out["ts"] = ts
    if not out.get("instrument"):
        out["instrument"] = str(
            out.get("instrument_name")
            or out.get("instrumentName")
            or out.get("symbol")
            or ""
        )
    if out.get("amount") is None:
        qty = out.get("qty") or out.get("size")
        if qty is not None:
            out["amount"] = qty
    if out.get("amount_btc") is None and out.get("amount") is not None:
        out["amount_btc"] = _opt_float(out.get("amount"))
    if out.get("fee") is None and out.get("fee_paid") is not None:
        out["fee"] = out.get("fee_paid")
    if out.get("trade_id") is None:
        out["trade_id"] = str(out.get("fill_id") or out.get("fillId") or "")
    if out.get("ts") is None and out.get("time") is not None:
        out["ts"] = out.get("time")
    if out.get("liquidity") is None:
        ft = str(out.get("fill_type") or "").lower()
        if ft in ("maker", "taker"):
            out["liquidity"] = "M" if ft == "maker" else "T"
    side = str(out.get("side") or out.get("direction") or "").lower()
    if side in ("buy", "bid", "long"):
        out["side"] = "buy"
    elif side in ("sell", "ask", "short"):
        out["side"] = "sell"
    else:
        out["side"] = side
    if out.get("amount") is None and out.get("amount_usd") is not None:
        out["amount"] = out["amount_usd"]
    if out.get("liquidity") is None and out.get("liquidity_flag") is not None:
        out["liquidity"] = out["liquidity_flag"]
    if src:
        out["src"] = src
    elif not out.get("src"):
        out["src"] = "live"
    return out


def fill_to_tuple(row: Mapping[str, Any]) -> tuple[Any, ...] | None:
    enriched = enrich_fill_row(row)
    dt = _ts_to_dt(enriched.get("ts"))
    if dt is None:
        return None
    instrument = str(enriched.get("instrument") or "").strip()
    trade_id = str(enriched.get("trade_id") or enriched.get("tradeId") or "")
    order_id = str(enriched.get("order_id") or enriched.get("orderId") or "")
    # Allow wake markers that only have trade_id (instrument may be empty).
    if not instrument and not trade_id and not order_id:
        return None
    return (
        dt.replace(tzinfo=None),
        instrument,
        str(enriched.get("side") or ""),
        _f(enriched.get("price")),
        _f(enriched.get("amount")),
        _opt_float(enriched.get("amount_btc") or enriched.get("size_currency")),
        _opt_float(enriched.get("fee") or enriched.get("fee_btc")),
        str(enriched.get("fee_currency") or "USD"),
        str(enriched.get("liquidity") or ""),
        order_id,
        trade_id,
        _opt_float(enriched.get("mark_price")),
        _opt_float(enriched.get("index_price")),
        _opt_float(enriched.get("fee_est_btc")),
        str(enriched.get("src") or "live"),
        fill_dedupe_key(enriched),
    )


class FillWatermark:
    """Disk-backed idempotency guard for the fills insert path.

    The gateway replays its fill window after a restart and the runner's in-process
    seen-set starts empty, so without this every restart re-inserts the same fills.
    Persists the highest venue fill ts observed plus a bounded FIFO of recently
    inserted ``dedupe_key`` values.
    """

    def __init__(self, path: Path | None = None) -> None:
        raw = (os.environ.get("KRAKEN_MM_FILL_WATERMARK") or "").strip()
        self.path = Path(path or (Path(raw).expanduser() if raw else DEFAULT_FILL_WATERMARK_PATH))
        self.last_ts: float = 0.0
        # dict preserves insertion order → cheap bounded FIFO.
        self._keys: dict[str, None] = {}
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        try:
            self.last_ts = float(raw.get("last_ts") or 0.0)
        except (TypeError, ValueError):
            self.last_ts = 0.0
        keys = raw.get("keys")
        if isinstance(keys, list):
            self._keys = {str(k): None for k in keys[-FILL_WATERMARK_MAX_KEYS:]}

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"last_ts": self.last_ts, "keys": list(self._keys)}),
                encoding="utf-8",
            )
            tmp.replace(self.path)
        except OSError:
            log.debug("fill watermark save failed", exc_info=True)

    def seen(self, key: str) -> bool:
        return key in self._keys

    def mark(self, key: str, ts: float | None = None) -> None:
        self._keys.pop(key, None)
        self._keys[key] = None
        while len(self._keys) > FILL_WATERMARK_MAX_KEYS:
            self._keys.pop(next(iter(self._keys)))
        if ts is not None and ts > self.last_ts:
            self.last_ts = float(ts)

    def filter_new(self, tuples: Sequence[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
        """Drop tuples whose dedupe_key was already inserted by a previous run."""
        key_i = FILL_INSERT_COLUMNS.index("dedupe_key")
        out: list[tuple[Any, ...]] = []
        for t in tuples:
            key = str(t[key_i])
            if self.seen(key):
                continue
            ts = t[0]
            self.mark(key, ts.timestamp() if isinstance(ts, datetime) else None)
            out.append(t)
        return out


def account_snapshot_row(
    snap: Any,
    *,
    ts: Any | None = None,
    open_positions_count: int = 0,
    open_orders_count: int = 0,
    currency: str = "USD",
    src: str = "live",
) -> dict[str, Any]:
    """Build one snapshot dict from a ``PnlSnapshot`` (or mapping with same attrs)."""

    def g(name: str, *alts: str) -> Any:
        if isinstance(snap, Mapping):
            for k in (name, *alts):
                if k in snap and snap[k] is not None:
                    return snap[k]
            return None
        for k in (name, *alts):
            if hasattr(snap, k):
                return getattr(snap, k)
        return None

    dt = _ts_to_dt(ts if ts is not None else time.time())
    assert dt is not None
    return {
        "ts": dt.timestamp(),
        "venue": VENUE,
        "currency": currency,
        "equity": _f(g("equity_btc", "equity")),
        "balance": _f(g("balance_btc", "balance")),
        "available": _f(g("available_btc", "available")),
        "session_upl": _f(g("session_upl_btc", "session_upl")),
        "total_pl": _f(g("total_pl_btc", "total_pl")),
        "session_pnl": _opt_float(g("session_pnl_btc", "session_pnl")),
        "equity_init": _opt_float(g("equity_btc_init", "equity_init")),
        "pos_upl": _opt_float(g("pos_upl_btc", "pos_upl")),
        "pos_rpnl": _opt_float(g("pos_rpnl_btc", "pos_rpnl")),
        "net_delta": _f(g("net_delta_btc", "net_delta")),
        "fees_est": _opt_float(g("fees_est_btc", "fees_est")),
        "fee_balance": _opt_float(g("fee_balance_btc", "fee_balance")),
        "maker_fee_bps": _opt_float(g("maker_fee_bps")),
        "taker_fee_bps": _opt_float(g("taker_fee_bps")),
        "open_positions_count": int(open_positions_count),
        "open_orders_count": int(open_orders_count),
        "daily_pnl": _opt_float(g("daily_pnl_btc", "daily_pnl")),
        "day_open_equity": _opt_float(g("day_open_equity_btc", "day_open_equity")),
        "day_key": str(g("day_key") or ""),
        "src": src,
    }


def snapshot_to_tuple(row: Mapping[str, Any]) -> tuple[Any, ...] | None:
    dt = _ts_to_dt(row.get("ts"))
    if dt is None:
        return None
    return (
        dt.replace(tzinfo=None),
        str(row.get("venue") or VENUE),
        str(row.get("currency") or "USD"),
        _f(row.get("equity")),
        _f(row.get("balance")),
        _f(row.get("available")),
        _f(row.get("session_upl")),
        _f(row.get("total_pl")),
        _opt_float(row.get("session_pnl")),
        _opt_float(row.get("equity_init")),
        _opt_float(row.get("pos_upl")),
        _opt_float(row.get("pos_rpnl")),
        _f(row.get("net_delta")),
        _opt_float(row.get("fees_est")),
        _opt_float(row.get("fee_balance")),
        _opt_float(row.get("maker_fee_bps")),
        _opt_float(row.get("taker_fee_bps")),
        int(row.get("open_positions_count") or 0),
        int(row.get("open_orders_count") or 0),
        _opt_float(row.get("daily_pnl")),
        _opt_float(row.get("day_open_equity")),
        str(row.get("day_key") or ""),
        str(row.get("src") or "live"),
    )


def heartbeat_to_tuple(row: Mapping[str, Any]) -> tuple[Any, ...] | None:
    dt = _ts_to_dt(row.get("ts"))
    if dt is None:
        return None
    err = row.get("last_error")
    if err is None:
        err_s = ""
    else:
        err_s = str(err)[:500]
    return (
        dt.replace(tzinfo=None),
        str(row.get("impl") or ""),
        str(row.get("component") or "mm"),
        _as_u8(row.get("ok")),
        _as_u8(row.get("connected")),
        _as_u8(row.get("authed")),
        _as_u8(row.get("live_orders")),
        _as_u8(row.get("shm_notify")),
        _as_u8(row.get("use_prod")),
        _opt_float(row.get("uptime_s")),
        int(row.get("instruments") or 0),
        err_s,
        str(row.get("src") or "runner"),
    )


def quote_to_tuple(row: Mapping[str, Any]) -> tuple[Any, ...] | None:
    dt = _ts_to_dt(row.get("ts"))
    if dt is None:
        return None
    instrument = str(row.get("instrument") or row.get("instrument_name") or row.get("symbol") or "").strip()
    if not instrument:
        return None
    return (
        dt.replace(tzinfo=None),
        instrument,
        _opt_float(row.get("mid")),
        _opt_float(row.get("bid_px") if "bid_px" in row else row.get("bid")),
        _opt_float(row.get("ask_px") if "ask_px" in row else row.get("ask")),
        _opt_float(row.get("bid_amt")),
        _opt_float(row.get("ask_amt")),
        int(row.get("n_bids") or 0),
        int(row.get("n_asks") or 0),
        str(row.get("reason") or ""),
        _opt_float(row.get("touch_bid")),
        _opt_float(row.get("touch_ask")),
        _opt_float(row.get("book_spread_bps")),
        _opt_float(row.get("half_bps")),
        _opt_float(row.get("bid_dist_bps")),
        _opt_float(row.get("ask_dist_bps")),
        str(row.get("bid_mode") or ""),
        str(row.get("ask_mode") or ""),
        str(row.get("src") or "live"),
    )


def leg_to_tuple(row: Mapping[str, Any]) -> tuple[Any, ...] | None:
    dt = _ts_to_dt(row.get("ts"))
    if dt is None:
        return None
    instrument = str(row.get("instrument") or row.get("symbol") or "").strip()
    if not instrument:
        return None
    und = str(row.get("underlying") or "XBT")
    if "XBT" in instrument:
        und = "XBT"
    elif "ETH" in instrument:
        und = "ETH"
    return (
        dt.replace(tzinfo=None),
        instrument,
        und,
        _f(row.get("size")),
        _opt_float(row.get("entry_px") or row.get("entryPrice") or row.get("price")),
        _opt_float(row.get("mark_px") or row.get("mark_price")),
        _opt_float(row.get("mid")),
        _opt_float(row.get("leg_pnl_usd") or row.get("pnl")),
        str(row.get("src") or "live"),
    )


def quote_book_metrics(
    *,
    touch_bid: float | None,
    touch_ask: float | None,
    our_bid: float | None,
    our_ask: float | None,
    tick: float = 0.0,
) -> dict[str, Any]:
    """Distance-to-touch in bps + join/improve/behind mode labels.

    ``*_dist_bps`` > 0 means behind the touch (passive); < 0 means improving.
    """
    mid = None
    if touch_bid and touch_ask and touch_bid > 0 and touch_ask > 0:
        mid = 0.5 * (float(touch_bid) + float(touch_ask))
    book_spread_bps = None
    if mid and mid > 0 and touch_bid and touch_ask:
        book_spread_bps = (float(touch_ask) - float(touch_bid)) / mid * 1e4

    def _side(our: float | None, touch: float | None, side: str) -> tuple[float | None, str]:
        if our is None or our <= 0:
            return None, "empty"
        if touch is None or touch <= 0 or not mid or mid <= 0:
            return None, "unknown"
        # bid: behind if our < touch; ask: behind if our > touch
        if side == "bid":
            dist = (float(touch) - float(our)) / mid * 1e4
        else:
            dist = (float(our) - float(touch)) / mid * 1e4
        eps = max(1e-9, float(tick) * 0.5) if tick and tick > 0 else 1e-9
        if abs(float(our) - float(touch)) <= eps:
            mode = "join"
        elif dist < 0:
            mode = "improve"
        else:
            mode = "behind"
        return dist, mode

    bid_dist, bid_mode = _side(our_bid, touch_bid, "bid")
    ask_dist, ask_mode = _side(our_ask, touch_ask, "ask")
    return {
        "mid": mid,
        "touch_bid": touch_bid,
        "touch_ask": touch_ask,
        "book_spread_bps": book_spread_bps,
        "bid_dist_bps": bid_dist,
        "ask_dist_bps": ask_dist,
        "bid_mode": bid_mode,
        "ask_mode": ask_mode,
    }


def account_snapshot_from_margin(
    margin: Mapping[str, Any],
    *,
    net_delta: float = 0.0,
    equity_init: float | None = None,
    daily_pnl: float | None = None,
    day_open_equity: float | None = None,
    day_key: str = "",
    open_positions_count: int = 0,
    open_orders_count: int = 0,
    maker_fee_bps: float | None = None,
    taker_fee_bps: float | None = None,
    fees_est: float | None = None,
    src: str = "live",
    ts: Any | None = None,
) -> dict[str, Any]:
    """Map ``futures.flex_margin`` → deribit-shaped account_snapshots row (USD)."""
    equity = _f(margin.get("portfolio_value"))
    balance = _f(margin.get("balance_value"))
    available = _f(margin.get("available_margin"))
    upl = _f(
        margin.get("unrealized_pnl")
        if "unrealized_pnl" in margin
        else margin.get("pnl")
    )
    session_pnl = None if equity_init is None else equity - float(equity_init)
    dt = _ts_to_dt(ts if ts is not None else time.time())
    assert dt is not None
    return {
        "ts": dt.timestamp(),
        "venue": VENUE,
        "currency": "USD",
        "equity": equity,
        "balance": balance,
        "available": available,
        "session_upl": upl,
        "total_pl": upl,
        "session_pnl": session_pnl,
        "equity_init": equity_init,
        "pos_upl": upl,
        "pos_rpnl": None,
        "net_delta": float(net_delta),
        "fees_est": fees_est,
        "fee_balance": None,
        "maker_fee_bps": maker_fee_bps,
        "taker_fee_bps": taker_fee_bps,
        "open_positions_count": int(open_positions_count),
        "open_orders_count": int(open_orders_count),
        "daily_pnl": daily_pnl,
        "day_open_equity": day_open_equity,
        "day_key": day_key,
        "src": src,
    }


def utc_day_key(now: float | None = None) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(now if now is not None else time.time()))


def daily_pnl_enabled() -> bool:
    raw = (os.environ.get("KRAKEN_MM_DAILY_PNL") or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def heartbeat_interval_s() -> float:
    raw = (os.environ.get("KRAKEN_MM_CLICKHOUSE_HB_S") or "").strip()
    if not raw:
        return DEFAULT_HB_INTERVAL_S
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return DEFAULT_HB_INTERVAL_S


class DayOpenEquityTracker:
    """UTC day-open portfolio equity for daily_pnl (stink/deribit spirit)."""

    def __init__(self, path: Path | None = None) -> None:
        raw = (os.environ.get("KRAKEN_MM_DAILY_PNL_STATE") or "").strip()
        self.path = Path(path or (Path(raw).expanduser() if raw else DEFAULT_DAILY_PNL_STATE))
        self.day_key = ""
        self.day_open_equity: float | None = None
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            import json as _json
            raw = _json.loads(self.path.read_text())
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        key = str(raw.get("day_key") or "").strip()
        eq = raw.get("day_open_equity")
        if not key or eq is None:
            return
        try:
            self.day_key = key
            self.day_open_equity = float(eq)
        except (TypeError, ValueError):
            self.day_key = ""
            self.day_open_equity = None

    def _save(self) -> None:
        if self.day_open_equity is None or not self.day_key:
            return
        try:
            import json as _json
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                _json.dumps({"day_key": self.day_key, "day_open_equity": self.day_open_equity})
            )
        except OSError:
            log.debug("daily_pnl state save failed", exc_info=True)

    def update(self, equity: float) -> tuple[str, float, float]:
        day = utc_day_key()
        if self.day_key != day or self.day_open_equity is None:
            self.day_key = day
            self.day_open_equity = float(equity)
            self._save()
        daily = float(equity) - float(self.day_open_equity)
        return self.day_key, float(self.day_open_equity), daily


def fills_from_size_delta(
    prev_sizes: Mapping[str, float],
    curr_sizes: Mapping[str, float],
    *,
    fee_est_per_btc: float | None = None,
    trade_id_hint: str = "",
    src: str = "size_delta",
    ts: Any | None = None,
) -> list[dict[str, Any]]:
    """Synthetic fill rows from position size_currency changes (post_only MM path)."""
    snap_ts = time.time() if ts is None else ts
    rows: list[dict[str, Any]] = []
    names = set(prev_sizes) | set(curr_sizes)
    for name in sorted(names):
        d = float(curr_sizes.get(name, 0.0)) - float(prev_sizes.get(name, 0.0))
        if abs(d) < 1e-12:
            continue
        fee_est = None
        if fee_est_per_btc is not None:
            fee_est = abs(d) * float(fee_est_per_btc)
        rows.append(
            {
                "ts": snap_ts,
                "instrument": name,
                "side": "buy" if d > 0 else "sell",
                "price": 0.0,
                "amount": 0.0,
                "amount_btc": abs(d),
                "fee_est_btc": fee_est,
                "liquidity": "M",
                "trade_id": trade_id_hint,
                "src": src,
            }
        )
    return rows


def fills_from_notify_events(
    events: Sequence[Mapping[str, Any]] | None,
    *,
    src: str = "notify",
) -> list[dict[str, Any]]:
    """Minimal fill wake markers from SHM notify hints (trade_id)."""
    out: list[dict[str, Any]] = []
    now = time.time()
    for ev in events or []:
        kind = ev.get("kind", "")
        if isinstance(kind, int):
            kind = {4: "fill"}.get(kind, str(kind))
        else:
            kind = str(kind).lower()
        if kind != "fill":
            continue
        hint = str(ev.get("hint") or "").strip()
        if not hint:
            continue
        ts_ns = ev.get("ts_ns")
        ts = now
        if ts_ns is not None:
            try:
                ts = float(ts_ns) / 1e9
            except (TypeError, ValueError):
                pass
        out.append(
            {
                "ts": ts,
                "instrument": "",
                "trade_id": hint,
                "src": src,
            }
        )
    return out



def markout_to_tuple(row: Mapping[str, Any]) -> tuple[Any, ...] | None:
    ts = _ts_to_dt(row.get("ts") or row.get("timestamp") or time.time())
    if ts is None:
        return None
    mid0 = _opt_float(row.get("mid_at_fill"))
    if mid0 is None or mid0 <= 0.0:
        return None
    instrument = str(row.get("instrument") or row.get("instrument_name") or "")
    side = str(row.get("side") or "").lower()
    if side in ("bid", "long"):
        side = "buy"
    elif side in ("ask", "short"):
        side = "sell"
    return (
        ts,
        instrument,
        side,
        str(row.get("trade_id") or ""),
        _f(row.get("price"), 0.0),
        _f(row.get("amount"), 0.0),
        _opt_float(row.get("amount_btc")),
        float(mid0),
        _opt_float(row.get("mid_1s")),
        _opt_float(row.get("mid_5s")),
        _opt_float(row.get("mid_30s")),
        _opt_float(row.get("markout_1s_bps")),
        _opt_float(row.get("markout_5s_bps")),
        _opt_float(row.get("markout_30s_bps")),
        _opt_float(row.get("fee_bps")),
        _as_u8(row.get("live", 0)),
        str(row.get("src") or "paper"),
        str(row.get("dedupe_key") or "") or fill_dedupe_key(row),
    )


class KrakenMmClickHouse:
    """Thin native-protocol client for MM fills / snapshots / heartbeats."""

    def __init__(
        self,
        *,
        host: str | None = None,
        port: int | None = None,
        user: str | None = None,
        password: str | None = None,
        database: str | None = None,
    ) -> None:
        self.host = (host if host is not None else os.environ.get("CLICKHOUSE_HOST") or "").strip()
        self.port = int(port if port is not None else (os.environ.get("CLICKHOUSE_PORT") or "9000"))
        self.user = (user if user is not None else os.environ.get("CLICKHOUSE_USER") or "default").strip()
        self.password = (
            password if password is not None else os.environ.get("CLICKHOUSE_PASSWORD") or ""
        )
        self.database = (database if database is not None else database_name()).strip()
        self._client: Any = None
        self._schema_ok = False
        self._watermark: FillWatermark | None = None

    @property
    def watermark(self) -> FillWatermark:
        if self._watermark is None:
            self._watermark = FillWatermark()
        return self._watermark

    def enabled(self) -> bool:
        return bool(self.host) and clickhouse_enabled()

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        from clickhouse_driver import Client

        self._client = Client(
            host=self.host,
            port=self.port,
            user=self.user,
            password=self.password,
            database=self.database,
            connect_timeout=5,
            send_receive_timeout=30,
            settings=dict(_ASYNC_SETTINGS),
        )
        return self._client

    def close(self) -> None:
        client = self._client
        self._client = None
        if client is not None:
            try:
                client.disconnect()
            except Exception:
                pass

    def ensure_schema(self) -> None:
        from clickhouse_driver import Client

        bootstrap = Client(
            host=self.host,
            port=self.port,
            user=self.user,
            password=self.password,
            connect_timeout=5,
            send_receive_timeout=30,
        )
        try:
            bootstrap.execute(DDL_DATABASE.format(db=self.database))
            bootstrap.execute(DDL_FILLS.format(db=self.database, table=DEFAULT_FILLS_TABLE))
            for col, typ in FILL_COLUMN_MIGRATIONS:
                bootstrap.execute(
                    f"ALTER TABLE {self.database}.{DEFAULT_FILLS_TABLE} "
                    f"ADD COLUMN IF NOT EXISTS `{col}` {typ}"
                )
            bootstrap.execute(
                DDL_ACCOUNT_SNAPSHOTS.format(
                    db=self.database, table=DEFAULT_SNAPSHOTS_TABLE
                )
            )
            for col, typ in SNAPSHOT_COLUMN_MIGRATIONS:
                bootstrap.execute(
                    f"ALTER TABLE {self.database}.{DEFAULT_SNAPSHOTS_TABLE} "
                    f"ADD COLUMN IF NOT EXISTS `{col}` {typ}"
                )
            bootstrap.execute(
                DDL_HEARTBEATS.format(db=self.database, table=DEFAULT_HEARTBEATS_TABLE)
            )
            bootstrap.execute(
                DDL_QUOTE_SNAPSHOTS.format(db=self.database, table=DEFAULT_QUOTES_TABLE)
            )
            for col, typ in QUOTE_COLUMN_MIGRATIONS:
                bootstrap.execute(
                    f"ALTER TABLE {self.database}.{DEFAULT_QUOTES_TABLE} "
                    f"ADD COLUMN IF NOT EXISTS `{col}` {typ}"
                )
            bootstrap.execute(
                DDL_LEG_SNAPSHOTS.format(db=self.database, table=DEFAULT_LEGS_TABLE)
            )
            bootstrap.execute(
                DDL_FILLS_MARKOUTS.format(db=self.database, table=DEFAULT_MARKOUTS_TABLE)
            )
            for col, typ in MARKOUT_COLUMN_MIGRATIONS:
                bootstrap.execute(
                    f"ALTER TABLE {self.database}.{DEFAULT_MARKOUTS_TABLE} "
                    f"ADD COLUMN IF NOT EXISTS `{col}` {typ}"
                )
            self._warn_legacy_sort_keys(bootstrap)
        finally:
            try:
                bootstrap.disconnect()
            except Exception:
                pass
        self._schema_ok = True
        self.close()

    def _warn_legacy_sort_keys(self, client: Any) -> None:
        """Flag tables still keyed on ``ts`` (dedupe impossible until re-keyed).

        ClickHouse cannot ALTER a sort key in place, so the swap lives in
        ``tools/migrate_fills_dedupe.py`` rather than running implicitly here.
        """
        try:
            rows = client.execute(
                "SELECT name, sorting_key FROM system.tables "
                "WHERE database = %(db)s AND name IN (%(fills)s, %(markouts)s)",
                {
                    "db": self.database,
                    "fills": DEFAULT_FILLS_TABLE,
                    "markouts": DEFAULT_MARKOUTS_TABLE,
                },
            )
        except Exception:
            log.debug("sort key probe failed", exc_info=True)
            return
        for name, sorting_key in rows:
            if "dedupe_key" not in str(sorting_key):
                log.warning(
                    "%s.%s still sorted by (%s) — duplicates cannot collapse; "
                    "run tools/migrate_fills_dedupe.py",
                    self.database,
                    name,
                    sorting_key,
                )

    def _ensure_schema_lazy(self) -> None:
        if not self._schema_ok:
            self.ensure_schema()

    def insert_fills(self, rows: Sequence[Mapping[str, Any]]) -> int:
        if not rows or not self.enabled():
            return 0
        tuples: list[tuple[Any, ...]] = []
        seen_in_batch: set[str] = set()
        key_i = FILL_INSERT_COLUMNS.index("dedupe_key")
        for row in rows:
            t = fill_to_tuple(row)
            if t is None:
                continue
            key = str(t[key_i])
            if key in seen_in_batch:
                continue
            seen_in_batch.add(key)
            tuples.append(t)
        tuples = self.watermark.filter_new(tuples)
        if not tuples:
            return 0
        self._ensure_schema_lazy()
        client = self._get_client()
        cols = ", ".join(FILL_INSERT_COLUMNS)
        q = f"INSERT INTO {self.database}.{DEFAULT_FILLS_TABLE} ({cols}) VALUES"
        client.execute(q, tuples, settings=dict(_ASYNC_SETTINGS))
        self.watermark.save()
        return len(tuples)

    def insert_snapshots(self, rows: Sequence[Mapping[str, Any]]) -> int:
        if not rows or not self.enabled():
            return 0
        tuples: list[tuple[Any, ...]] = []
        for row in rows:
            t = snapshot_to_tuple(row)
            if t is not None:
                tuples.append(t)
        if not tuples:
            return 0
        self._ensure_schema_lazy()
        client = self._get_client()
        cols = ", ".join(SNAPSHOT_INSERT_COLUMNS)
        q = f"INSERT INTO {self.database}.{DEFAULT_SNAPSHOTS_TABLE} ({cols}) VALUES"
        client.execute(q, tuples, settings=dict(_ASYNC_SETTINGS))
        return len(tuples)

    def insert_heartbeats(self, rows: Sequence[Mapping[str, Any]]) -> int:
        if not rows or not self.enabled():
            return 0
        tuples: list[tuple[Any, ...]] = []
        for row in rows:
            t = heartbeat_to_tuple(row)
            if t is not None:
                tuples.append(t)
        if not tuples:
            return 0
        self._ensure_schema_lazy()
        client = self._get_client()
        cols = ", ".join(HEARTBEAT_INSERT_COLUMNS)
        q = f"INSERT INTO {self.database}.{DEFAULT_HEARTBEATS_TABLE} ({cols}) VALUES"
        client.execute(q, tuples, settings=dict(_ASYNC_SETTINGS))
        return len(tuples)

    def insert_quotes(self, rows: Sequence[Mapping[str, Any]]) -> int:
        if not rows or not self.enabled():
            return 0
        tuples: list[tuple[Any, ...]] = []
        for row in rows:
            t = quote_to_tuple(row)
            if t is not None:
                tuples.append(t)
        if not tuples:
            return 0
        self._ensure_schema_lazy()
        client = self._get_client()
        cols = ", ".join(QUOTE_INSERT_COLUMNS)
        q = f"INSERT INTO {self.database}.{DEFAULT_QUOTES_TABLE} ({cols}) VALUES"
        client.execute(q, tuples, settings=dict(_ASYNC_SETTINGS))
        return len(tuples)

    def insert_legs(self, rows: Sequence[Mapping[str, Any]]) -> int:
        if not rows or not self.enabled():
            return 0
        tuples: list[tuple[Any, ...]] = []
        for row in rows:
            t = leg_to_tuple(row)
            if t is not None:
                tuples.append(t)
        if not tuples:
            return 0
        self._ensure_schema_lazy()
        client = self._get_client()
        cols = ", ".join(LEG_INSERT_COLUMNS)
        q = f"INSERT INTO {self.database}.{DEFAULT_LEGS_TABLE} ({cols}) VALUES"
        client.execute(q, tuples, settings=dict(_ASYNC_SETTINGS))
        return len(tuples)


    def insert_markouts(self, rows: Sequence[Mapping[str, Any]]) -> int:
        if not rows or not self.enabled():
            return 0
        tuples: list[tuple[Any, ...]] = []
        for row in rows:
            t = markout_to_tuple(row)
            if t is not None:
                tuples.append(t)
        if not tuples:
            return 0
        self._ensure_schema_lazy()
        client = self._get_client()
        cols = ", ".join(MARKOUT_INSERT_COLUMNS)
        q = f"INSERT INTO {self.database}.{DEFAULT_MARKOUTS_TABLE} ({cols}) VALUES"
        client.execute(q, tuples, settings=dict(_ASYNC_SETTINGS))
        return len(tuples)

    def count_heartbeats(self) -> int:
        self._ensure_schema_lazy()
        client = self._get_client()
        return int(
            client.execute(
                f"SELECT count() FROM {self.database}.{DEFAULT_HEARTBEATS_TABLE}"
            )[0][0]
        )

    def smoke_select_heartbeats(self) -> list[tuple[Any, ...]]:
        self._ensure_schema_lazy()
        client = self._get_client()
        return list(
            client.execute(
                f"""
                SELECT ts, impl, component, ok, connected, authed, src
                FROM {self.database}.{DEFAULT_HEARTBEATS_TABLE}
                ORDER BY ts DESC
                LIMIT 5
                """
            )
        )

    def smoke_select_snapshots(self) -> list[tuple[Any, ...]]:
        self._ensure_schema_lazy()
        client = self._get_client()
        return list(
            client.execute(
                f"""
                SELECT ts, equity, session_upl, session_pnl, daily_pnl, day_open_equity,
                       available, fees_est, net_delta, src
                FROM {self.database}.{DEFAULT_SNAPSHOTS_TABLE}
                ORDER BY ts DESC
                LIMIT 5
                """
            )
        )

    def smoke_select_fills(self) -> list[tuple[Any, ...]]:
        self._ensure_schema_lazy()
        client = self._get_client()
        return list(
            client.execute(
                f"""
                SELECT ts, instrument, side, amount_btc, fee, fee_est_btc, trade_id, src
                FROM {self.database}.{DEFAULT_FILLS_TABLE}
                ORDER BY ts DESC
                LIMIT 8
                """
            )
        )


_emitter: KrakenMmClickHouse | None = None
_emitter_disabled_logged = False
_last_snapshot_mono = 0.0


def get_emitter() -> KrakenMmClickHouse | None:
    """Process-wide emitter, or ``None`` when disabled / misconfigured."""
    global _emitter, _emitter_disabled_logged
    if not clickhouse_enabled():
        if not _emitter_disabled_logged:
            log.info(
                "clickhouse sink off (KRAKEN_MM_CLICKHOUSE disabled or CLICKHOUSE_HOST unset)"
            )
            _emitter_disabled_logged = True
        return None
    if _emitter is None:
        _emitter = KrakenMmClickHouse()
        log.info(
            "clickhouse sink on host=%s port=%s db=%s tables=%s,%s,%s,%s,%s,%s",
            _emitter.host,
            _emitter.port,
            _emitter.database,
            DEFAULT_FILLS_TABLE,
            DEFAULT_SNAPSHOTS_TABLE,
            DEFAULT_HEARTBEATS_TABLE,
            DEFAULT_QUOTES_TABLE,
            DEFAULT_LEGS_TABLE,
            DEFAULT_MARKOUTS_TABLE,
        )
    return _emitter


def emit_fill(row: Mapping[str, Any]) -> None:
    """Best-effort single fill insert. Never raises."""
    try:
        emitter = get_emitter()
        if emitter is None:
            return
        n = emitter.insert_fills([row])
        if n:
            log.debug(
                "clickhouse inserted fill instrument=%s trade_id=%s",
                row.get("instrument") or row.get("instrument_name"),
                row.get("trade_id"),
            )
    except Exception:
        log.exception("clickhouse fill insert failed (ignored)")


def emit_fills(rows: Sequence[Mapping[str, Any]]) -> None:
    try:
        if not rows:
            return
        emitter = get_emitter()
        if emitter is None:
            return
        n = emitter.insert_fills(rows)
        if n:
            log.debug("clickhouse inserted %s fill(s)", n)
    except Exception:
        log.exception("clickhouse fills insert failed (ignored)")


def emit_snapshots(rows: Sequence[Mapping[str, Any]]) -> None:
    try:
        if not rows:
            return
        emitter = get_emitter()
        if emitter is None:
            return
        n = emitter.insert_snapshots(rows)
        if n:
            log.debug("clickhouse inserted %s snapshot row(s)", n)
    except Exception:
        log.exception("clickhouse snapshot insert failed (ignored)")


def emit_heartbeat(row: Mapping[str, Any]) -> None:
    try:
        emitter = get_emitter()
        if emitter is None:
            return
        n = emitter.insert_heartbeats([row])
        if n:
            log.debug(
                "clickhouse inserted heartbeat component=%s",
                row.get("component"),
            )
    except Exception:
        log.exception("clickhouse heartbeat insert failed (ignored)")



def emit_markouts(rows: Sequence[Mapping[str, Any]]) -> None:
    try:
        if not rows:
            return
        emitter = get_emitter()
        if emitter is None:
            return
        n = emitter.insert_markouts(rows)
        if n:
            log.debug("clickhouse inserted %s markout(s)", n)
    except Exception:
        log.exception("clickhouse markout insert failed (ignored)")


def emit_quotes(rows: Sequence[Mapping[str, Any]]) -> None:
    try:
        if not rows:
            return
        emitter = get_emitter()
        if emitter is None:
            return
        n = emitter.insert_quotes(rows)
        if n:
            log.debug("clickhouse inserted %s quote snapshot(s)", n)
    except Exception:
        log.exception("clickhouse quote insert failed (ignored)")


def emit_legs(rows: Sequence[Mapping[str, Any]]) -> None:
    try:
        if not rows:
            return
        emitter = get_emitter()
        if emitter is None:
            return
        n = emitter.insert_legs(rows)
        if n:
            log.debug("clickhouse inserted %s leg snapshot(s)", n)
    except Exception:
        log.exception("clickhouse leg insert failed (ignored)")


def maybe_emit_account_snapshot(
    snap: Any,
    *,
    last_emit_mono: float,
    now_mono: float | None = None,
    interval_s: float | None = None,
    open_positions_count: int = 0,
    open_orders_count: int = 0,
    src: str = "live",
) -> float:
    """Emit one account snapshot when cadence elapsed. Returns updated mono."""
    if not clickhouse_enabled():
        return last_emit_mono
    mono = time.monotonic() if now_mono is None else float(now_mono)
    cadence = snapshot_interval_s() if interval_s is None else max(5.0, float(interval_s))
    if last_emit_mono > 0 and (mono - last_emit_mono) < cadence:
        return last_emit_mono
    try:
        row = account_snapshot_row(
            snap,
            open_positions_count=open_positions_count,
            open_orders_count=open_orders_count,
            src=src,
        )
    except Exception:
        log.exception("account snapshot build failed (ignored)")
        return last_emit_mono
    emit_snapshots([row])
    return mono


def emit_gateway_heartbeat(
    health: Mapping[str, Any] | None,
    *,
    shm_notify: bool = False,
    component: str = "mm",
    src: str = "runner",
) -> None:
    """Map gateway ``health`` RPC (+ local flags) into a heartbeat row."""
    h = dict(health or {})
    emit_heartbeat(
        {
            "ts": time.time(),
            "impl": str(h.get("impl") or "unknown"),
            "component": component,
            "ok": h.get("ok"),
            "connected": h.get("connected"),
            "authed": h.get("authed"),
            "live_orders": h.get("live_orders"),
            "shm_notify": shm_notify,
            "use_prod": h.get("use_prod"),
            "uptime_s": h.get("uptime_s"),
            "instruments": int(h.get("instruments") or 0),
            "last_error": h.get("last_error"),
            "src": src,
        }
    )


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    p = argparse.ArgumentParser(description="Kraken MM ClickHouse schema / smoke")
    p.add_argument("--ensure-schema", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Insert heartbeat + select back")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if not clickhouse_enabled():
        log.error(
            "ClickHouse disabled (need CLICKHOUSE_HOST; KRAKEN_MM_CLICKHOUSE!=0)"
        )
        return 2
    sink = KrakenMmClickHouse()
    if args.ensure_schema or args.smoke:
        sink.ensure_schema()
        log.info(
            "schema ok %s %s %s %s",
            fills_table_fqn(sink.database),
            snapshots_table_fqn(sink.database),
            heartbeats_table_fqn(sink.database),
            quotes_table_fqn(sink.database),
        )
    if args.smoke:
        now = time.time()
        n = sink.insert_heartbeats(
            [
                {
                    "ts": now,
                    "impl": "smoke",
                    "component": "mm",
                    "ok": 1,
                    "connected": 1,
                    "authed": 0,
                    "live_orders": 0,
                    "shm_notify": 0,
                    "use_prod": 0,
                    "uptime_s": 0.0,
                    "instruments": 0,
                    "last_error": "",
                    "src": "smoke",
                }
            ]
        )
        time.sleep(1.5)
        client = sink._get_client()
        try:
            client.execute("SYSTEM FLUSH ASYNC INSERT QUEUE")
        except Exception:
            log.debug("async flush skipped", exc_info=True)
        rows = sink.smoke_select_heartbeats()
        total = sink.count_heartbeats()
        log.info("smoke inserted=%s total=%s recent=%s", n, total, rows)
        if n < 1 or not rows:
            sink.close()
            return 1
    sink.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
