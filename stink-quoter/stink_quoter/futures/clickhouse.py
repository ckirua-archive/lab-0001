"""Best-effort ClickHouse sink for PF_ futures closed trades + account equity.

Env (from ``~/.env`` / process)::

    CLICKHOUSE_HOST          required to enable
    CLICKHOUSE_PORT          native TCP (default 9000)
    CLICKHOUSE_USER          default ``default``
    CLICKHOUSE_PASSWORD
    CLICKHOUSE_DATABASE      default ``stink``
    STINK_CLICKHOUSE         ``0``/``false`` disables; otherwise on when host set
    STINK_CLICKHOUSE_SNAPSHOT_S  account snapshot cadence seconds (default 45)

Inserts use ``async_insert=1, wait_for_async_insert=0`` and never raise to callers.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

log = logging.getLogger("stink_quoter.futures.clickhouse")

DEFAULT_DATABASE = "stink"
DEFAULT_TRADES_TABLE = "futures_trades"
DEFAULT_SNAPSHOTS_TABLE = "account_snapshots"
DEFAULT_HEARTBEATS_TABLE = "gateway_heartbeats"
DEFAULT_TRADES_LOG = Path(__file__).resolve().parents[2] / "logs" / "futures_trades.jsonl"
DEFAULT_SNAPSHOT_INTERVAL_S = 45.0
VENUE_FUTURES_FLEX = "futures_flex"
VENUE_SPOT = "spot"
# Spot assets always kept when non-zero; others only if |amount| >= threshold.
SPOT_QUOTE_ASSETS = ("USDC", "ZUSD", "USD", "USDT")
SPOT_NOTABLE_ASSETS = ("USDC", "ZUSD", "USD", "USDT", "XXBT", "XBT", "XETH", "ETH")
SPOT_MIN_AMOUNT = 1e-8

DDL_DATABASE = "CREATE DATABASE IF NOT EXISTS {db}"

DDL_FUTURES_TRADES = """
CREATE TABLE IF NOT EXISTS {db}.{table}
(
    `ts` DateTime64(3, 'UTC'),
    `pair` LowCardinality(String),
    `side` LowCardinality(String),
    `entry_px` Float64,
    `exit_px` Float64,
    `size` Float64,
    `entry_fee` Nullable(Float64),
    `exit_fee` Nullable(Float64),
    `funding_usd` Float64 DEFAULT 0,
    `gross_pnl` Float64,
    `net_pnl` Float64,
    `entry_fill_type` LowCardinality(String) DEFAULT '',
    `exit_fill_type` LowCardinality(String) DEFAULT '',
    `fee_source` LowCardinality(String) DEFAULT '',
    `entry_order_id` String DEFAULT '',
    `exit_order_id` String DEFAULT '',
    `entry_cli_ord_id` String DEFAULT '',
    `exit_cli_ord_id` String DEFAULT '',
    `entry_ts` Nullable(DateTime64(3, 'UTC')),
    `reason` LowCardinality(String) DEFAULT '',
    `day_key` LowCardinality(String) DEFAULT '',
    `src` LowCardinality(String) DEFAULT 'live',
    `inserted_at` DateTime64(3, 'UTC') DEFAULT now64(3)
)
ENGINE = ReplacingMergeTree(inserted_at)
PARTITION BY toYYYYMM(ts)
ORDER BY (pair, ts, exit_order_id, entry_order_id)
"""

DDL_ACCOUNT_SNAPSHOTS = """
CREATE TABLE IF NOT EXISTS {db}.{table}
(
    `ts` DateTime64(3, 'UTC'),
    `venue` LowCardinality(String),
    `asset` LowCardinality(String) DEFAULT '',
    `portfolio_value` Float64 DEFAULT 0,
    `balance_value` Float64 DEFAULT 0,
    `available_margin` Float64 DEFAULT 0,
    `collateral_value` Float64 DEFAULT 0,
    `unrealized_pnl` Float64 DEFAULT 0,
    `amount` Float64 DEFAULT 0,
    `usd_value` Nullable(Float64),
    `open_positions_count` UInt16 DEFAULT 0,
    `open_orders_count` UInt16 DEFAULT 0,
    `realized_pnl` Nullable(Float64),
    `day_pnl` Nullable(Float64),
    `src` LowCardinality(String) DEFAULT 'live',
    `inserted_at` DateTime64(3, 'UTC') DEFAULT now64(3)
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(ts)
ORDER BY (venue, asset, ts)
"""

DDL_GATEWAY_HEARTBEATS = """
CREATE TABLE IF NOT EXISTS {db}.{table}
(
    `ts` DateTime64(3, 'UTC'),
    `impl` LowCardinality(String) DEFAULT '',
    `deadman_armed` UInt8 DEFAULT 0,
    `fut_ws_healthy` UInt8 DEFAULT 0,
    `spot_ws_healthy` UInt8 DEFAULT 0,
    `fut_last_msg_age_s` Nullable(Float64),
    `spot_last_msg_age_s` Nullable(Float64),
    `http_backend` LowCardinality(String) DEFAULT '',
    `shm_on` UInt8 DEFAULT 0,
    `ws_reconnect_total` UInt64 DEFAULT 0,
    `deadman_renew_fail` UInt64 DEFAULT 0,
    `rpc_handler_error` UInt64 DEFAULT 0,
    `shm_notify_drop` Nullable(UInt64),
    `submit_p99_us` Nullable(Float64),
    `uptime_s` Nullable(Float64),
    `src` LowCardinality(String) DEFAULT 'watchdog',
    `inserted_at` DateTime64(3, 'UTC') DEFAULT now64(3)
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(ts)
ORDER BY (ts, impl)
"""

INSERT_COLUMNS = (
    "ts",
    "pair",
    "side",
    "entry_px",
    "exit_px",
    "size",
    "entry_fee",
    "exit_fee",
    "funding_usd",
    "gross_pnl",
    "net_pnl",
    "entry_fill_type",
    "exit_fill_type",
    "fee_source",
    "entry_order_id",
    "exit_order_id",
    "entry_cli_ord_id",
    "exit_cli_ord_id",
    "entry_ts",
    "reason",
    "day_key",
    "src",
)

SNAPSHOT_INSERT_COLUMNS = (
    "ts",
    "venue",
    "asset",
    "portfolio_value",
    "balance_value",
    "available_margin",
    "collateral_value",
    "unrealized_pnl",
    "amount",
    "usd_value",
    "open_positions_count",
    "open_orders_count",
    "realized_pnl",
    "day_pnl",
    "src",
)

HEARTBEAT_INSERT_COLUMNS = (
    "ts",
    "impl",
    "deadman_armed",
    "fut_ws_healthy",
    "spot_ws_healthy",
    "fut_last_msg_age_s",
    "spot_last_msg_age_s",
    "http_backend",
    "shm_on",
    "ws_reconnect_total",
    "deadman_renew_fail",
    "rpc_handler_error",
    "shm_notify_drop",
    "submit_p99_us",
    "uptime_s",
    "src",
)

_ASYNC_SETTINGS = {"async_insert": 1, "wait_for_async_insert": 0}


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
    """True when host is set and ``STINK_CLICKHOUSE`` is not an explicit off."""
    raw = os.environ.get("STINK_CLICKHOUSE", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    host = (os.environ.get("CLICKHOUSE_HOST") or "").strip()
    return bool(host)


def database_name() -> str:
    return (os.environ.get("CLICKHOUSE_DATABASE") or DEFAULT_DATABASE).strip() or DEFAULT_DATABASE


def trades_table_fqn(database: str | None = None) -> str:
    db = database or database_name()
    return f"{db}.{DEFAULT_TRADES_TABLE}"


def snapshots_table_fqn(database: str | None = None) -> str:
    db = database or database_name()
    return f"{db}.{DEFAULT_SNAPSHOTS_TABLE}"


def heartbeats_table_fqn(database: str | None = None) -> str:
    db = database or database_name()
    return f"{db}.{DEFAULT_HEARTBEATS_TABLE}"


def snapshot_interval_s() -> float:
    raw = (os.environ.get("STINK_CLICKHOUSE_SNAPSHOT_S") or "").strip()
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
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    except (TypeError, ValueError, OverflowError, OSError):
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


def enrich_trade_row(row: dict[str, Any], *, src: str | None = None) -> dict[str, Any]:
    """Normalize a closed-trade dict for jsonl + ClickHouse."""
    out = dict(row)
    entry_ts = out.get("entry_ts")
    exit_ts = out.get("exit_ts")
    if exit_ts is None:
        exit_ts = time.time()
        out["exit_ts"] = exit_ts
    entry_dt = _ts_to_dt(entry_ts)
    exit_dt = _ts_to_dt(exit_ts)
    if entry_dt is not None and not out.get("entry_time"):
        out["entry_time"] = entry_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    if exit_dt is not None and not out.get("exit_time"):
        out["exit_time"] = exit_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    if not out.get("day_key") and exit_dt is not None:
        out["day_key"] = exit_dt.strftime("%Y-%m-%d")
    if out.get("funding_usd") is None:
        out["funding_usd"] = 0.0
    if src:
        out["src"] = src
    elif not out.get("src"):
        if out.get("backfill"):
            out["src"] = "exchange_backfill"
        elif str(out.get("reason") or "").startswith("dry_"):
            out["src"] = "dry"
        else:
            out["src"] = "live"
    return out


def trade_to_tuple(row: dict[str, Any]) -> tuple[Any, ...] | None:
    """Map a trade dict to an INSERT row, or ``None`` if unusable."""
    enriched = enrich_trade_row(row)
    exit_dt = _ts_to_dt(enriched.get("exit_ts") or enriched.get("exit_time"))
    if exit_dt is None:
        return None
    pair = str(enriched.get("pair") or "").strip()
    if not pair:
        return None
    return (
        exit_dt.replace(tzinfo=None),
        pair,
        str(enriched.get("side") or ""),
        _f(enriched.get("entry_px")),
        _f(enriched.get("exit_px")),
        _f(enriched.get("size")),
        _opt_float(enriched.get("entry_fee")),
        _opt_float(enriched.get("exit_fee")),
        _f(enriched.get("funding_usd")),
        _f(enriched.get("gross_pnl")),
        _f(enriched.get("net_pnl")),
        str(enriched.get("entry_fill_type") or ""),
        str(enriched.get("exit_fill_type") or ""),
        str(enriched.get("fee_source") or ""),
        str(enriched.get("entry_order_id") or ""),
        str(enriched.get("exit_order_id") or ""),
        str(enriched.get("entry_cli_ord_id") or ""),
        str(enriched.get("exit_cli_ord_id") or ""),
        (lambda d: d.replace(tzinfo=None) if d else None)(_ts_to_dt(enriched.get("entry_ts"))),
        str(enriched.get("reason") or ""),
        str(enriched.get("day_key") or ""),
        str(enriched.get("src") or "live"),
    )


def _snapshot_ts_dt(ts: Any | None = None) -> datetime:
    dt = _ts_to_dt(ts if ts is not None else time.time())
    if dt is None:
        dt = datetime.now(tz=timezone.utc)
    return dt


def futures_flex_snapshot_rows(
    margin: dict[str, Any],
    *,
    open_positions_count: int = 0,
    open_orders_count: int = 0,
    realized_pnl: float | None = None,
    day_pnl: float | None = None,
    ts: Any | None = None,
    src: str = "live",
) -> list[dict[str, Any]]:
    """Build one account-level ``futures_flex`` snapshot row from ``flex_margin``."""
    portfolio = _f(margin.get("portfolio_value"))
    balance = _f(margin.get("balance_value"))
    available = _f(margin.get("available_margin"))
    collateral = _f(margin.get("collateral_value"))
    # Kraken flex field ``pnl`` is unrealized PnL on open positions.
    unrealized = _f(margin.get("unrealized_pnl") if "unrealized_pnl" in margin else margin.get("pnl"))
    return [
        {
            "ts": _snapshot_ts_dt(ts).timestamp(),
            "venue": VENUE_FUTURES_FLEX,
            "asset": "",
            "portfolio_value": portfolio,
            "balance_value": balance,
            "available_margin": available,
            "collateral_value": collateral,
            "unrealized_pnl": unrealized,
            "amount": 0.0,
            "usd_value": portfolio,
            "open_positions_count": int(open_positions_count),
            "open_orders_count": int(open_orders_count),
            "realized_pnl": realized_pnl,
            "day_pnl": day_pnl,
            "src": src,
        }
    ]


def _spot_usd_proxy(asset: str, amount: float) -> float | None:
    """USD value for 1:1 quote assets; unknown for others."""
    if asset in SPOT_QUOTE_ASSETS:
        return float(amount)
    return None


def spot_balance_snapshot_rows(
    balances: dict[str, Any],
    *,
    open_positions_count: int = 0,
    open_orders_count: int = 0,
    realized_pnl: float | None = None,
    day_pnl: float | None = None,
    ts: Any | None = None,
    src: str = "live",
) -> list[dict[str, Any]]:
    """Build spot snapshot rows: account summary + notable asset legs."""
    snap_ts = _snapshot_ts_dt(ts).timestamp()
    cleaned: dict[str, float] = {}
    for k, v in (balances or {}).items():
        amt = _f(v)
        if abs(amt) < SPOT_MIN_AMOUNT:
            continue
        cleaned[str(k)] = amt

    quote_total = sum(cleaned.get(a, 0.0) for a in SPOT_QUOTE_ASSETS)
    rows: list[dict[str, Any]] = [
        {
            "ts": snap_ts,
            "venue": VENUE_SPOT,
            "asset": "",
            "portfolio_value": quote_total,
            "balance_value": quote_total,
            "available_margin": 0.0,
            "collateral_value": 0.0,
            "unrealized_pnl": 0.0,
            "amount": 0.0,
            "usd_value": quote_total,
            "open_positions_count": int(open_positions_count),
            "open_orders_count": int(open_orders_count),
            "realized_pnl": realized_pnl,
            "day_pnl": day_pnl,
            "src": src,
        }
    ]
    for asset in SPOT_NOTABLE_ASSETS:
        amt = cleaned.get(asset)
        if amt is None:
            continue
        usd = _spot_usd_proxy(asset, amt)
        rows.append(
            {
                "ts": snap_ts,
                "venue": VENUE_SPOT,
                "asset": asset,
                "portfolio_value": quote_total if asset in SPOT_QUOTE_ASSETS else 0.0,
                "balance_value": quote_total if asset in SPOT_QUOTE_ASSETS else 0.0,
                "available_margin": 0.0,
                "collateral_value": 0.0,
                "unrealized_pnl": 0.0,
                "amount": amt,
                "usd_value": usd,
                "open_positions_count": int(open_positions_count),
                "open_orders_count": int(open_orders_count),
                "realized_pnl": realized_pnl,
                "day_pnl": day_pnl,
                "src": src,
            }
        )
    return rows


def snapshot_to_tuple(row: dict[str, Any]) -> tuple[Any, ...] | None:
    """Map a snapshot dict to an INSERT row, or ``None`` if unusable."""
    dt = _ts_to_dt(row.get("ts"))
    if dt is None:
        return None
    venue = str(row.get("venue") or "").strip()
    if not venue:
        return None
    return (
        dt.replace(tzinfo=None),
        venue,
        str(row.get("asset") or ""),
        _f(row.get("portfolio_value")),
        _f(row.get("balance_value")),
        _f(row.get("available_margin")),
        _f(row.get("collateral_value")),
        _f(row.get("unrealized_pnl")),
        _f(row.get("amount")),
        _opt_float(row.get("usd_value")),
        int(row.get("open_positions_count") or 0),
        int(row.get("open_orders_count") or 0),
        _opt_float(row.get("realized_pnl")),
        _opt_float(row.get("day_pnl")),
        str(row.get("src") or "live"),
    )


def _as_u8(value: Any) -> int:
    if isinstance(value, bool):
        return 1 if value else 0
    try:
        return 1 if int(value) else 0
    except (TypeError, ValueError):
        return 1 if value else 0


def _as_u64(value: Any, default: int = 0) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def heartbeat_to_tuple(row: dict[str, Any]) -> tuple[Any, ...] | None:
    """Map a gateway heartbeat dict to an INSERT row, or ``None`` if unusable."""
    dt = _ts_to_dt(row.get("ts"))
    if dt is None:
        return None
    return (
        dt.replace(tzinfo=None),
        str(row.get("impl") or ""),
        _as_u8(row.get("deadman_armed")),
        _as_u8(row.get("fut_ws_healthy")),
        _as_u8(row.get("spot_ws_healthy")),
        _opt_float(row.get("fut_last_msg_age_s")),
        _opt_float(row.get("spot_last_msg_age_s")),
        str(row.get("http_backend") or ""),
        _as_u8(row.get("shm_on")),
        _as_u64(row.get("ws_reconnect_total")),
        _as_u64(row.get("deadman_renew_fail")),
        _as_u64(row.get("rpc_handler_error")),
        (lambda v: None if v is None else _as_u64(v))(row.get("shm_notify_drop")),
        _opt_float(row.get("submit_p99_us")),
        _opt_float(row.get("uptime_s")),
        str(row.get("src") or "watchdog"),
    )


class FuturesClickHouse:
    """Thin native-protocol client for trades + account snapshots."""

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

        # CREATE DATABASE needs a connection without requiring the target DB.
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
            bootstrap.execute(
                DDL_FUTURES_TRADES.format(db=self.database, table=DEFAULT_TRADES_TABLE)
            )
            bootstrap.execute(
                DDL_ACCOUNT_SNAPSHOTS.format(
                    db=self.database, table=DEFAULT_SNAPSHOTS_TABLE
                )
            )
            bootstrap.execute(
                DDL_GATEWAY_HEARTBEATS.format(
                    db=self.database, table=DEFAULT_HEARTBEATS_TABLE
                )
            )
        finally:
            try:
                bootstrap.disconnect()
            except Exception:
                pass
        self._schema_ok = True
        # Drop cached client so next use lands in the target database.
        self.close()

    def _ensure_schema_lazy(self) -> None:
        if not self._schema_ok:
            self.ensure_schema()

    def insert_trades(self, rows: Sequence[dict[str, Any]]) -> int:
        """Insert trade dicts. Returns number of rows sent. Best-effort."""
        if not rows or not self.enabled():
            return 0
        tuples: list[tuple[Any, ...]] = []
        for row in rows:
            t = trade_to_tuple(row)
            if t is not None:
                tuples.append(t)
        if not tuples:
            return 0
        self._ensure_schema_lazy()
        client = self._get_client()
        cols = ", ".join(INSERT_COLUMNS)
        q = f"INSERT INTO {self.database}.{DEFAULT_TRADES_TABLE} ({cols}) VALUES"
        client.execute(q, tuples, settings=dict(_ASYNC_SETTINGS))
        return len(tuples)

    def insert_snapshots(self, rows: Sequence[dict[str, Any]]) -> int:
        """Insert account snapshot dicts. Returns number of rows sent. Best-effort."""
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

    def insert_heartbeats(self, rows: Sequence[dict[str, Any]]) -> int:
        """Insert gateway heartbeat dicts. Returns number of rows sent. Best-effort."""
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

    def existing_exit_order_ids(self, ids: Sequence[str]) -> set[str]:
        clean = [str(i) for i in ids if i]
        if not clean:
            return set()
        self._ensure_schema_lazy()
        client = self._get_client()
        rows = client.execute(
            f"""
            SELECT DISTINCT exit_order_id
            FROM {self.database}.{DEFAULT_TRADES_TABLE}
            WHERE exit_order_id IN %(ids)s
            """,
            {"ids": tuple(clean)},
        )
        return {str(r[0]) for r in rows}

    def count_trades(self) -> int:
        self._ensure_schema_lazy()
        client = self._get_client()
        return int(
            client.execute(f"SELECT count() FROM {self.database}.{DEFAULT_TRADES_TABLE}")[0][0]
        )

    def smoke_select(self) -> list[tuple[Any, ...]]:
        self._ensure_schema_lazy()
        client = self._get_client()
        return list(
            client.execute(
                f"""
                SELECT ts, pair, side, net_pnl, src
                FROM {self.database}.{DEFAULT_TRADES_TABLE}
                ORDER BY ts DESC
                LIMIT 5
                """
            )
        )

    def count_snapshots(self) -> int:
        self._ensure_schema_lazy()
        client = self._get_client()
        return int(
            client.execute(
                f"SELECT count() FROM {self.database}.{DEFAULT_SNAPSHOTS_TABLE}"
            )[0][0]
        )

    def smoke_select_snapshots(self) -> list[tuple[Any, ...]]:
        self._ensure_schema_lazy()
        client = self._get_client()
        return list(
            client.execute(
                f"""
                SELECT ts, venue, asset, portfolio_value, balance_value,
                       available_margin, unrealized_pnl, amount, src
                FROM {self.database}.{DEFAULT_SNAPSHOTS_TABLE}
                ORDER BY ts DESC
                LIMIT 8
                """
            )
        )


_emitter: FuturesClickHouse | None = None
_emitter_disabled_logged = False


def get_emitter() -> FuturesClickHouse | None:
    """Process-wide emitter, or ``None`` when disabled / misconfigured."""
    global _emitter, _emitter_disabled_logged
    if not clickhouse_enabled():
        if not _emitter_disabled_logged:
            log.info(
                "clickhouse sink off (STINK_CLICKHOUSE disabled or CLICKHOUSE_HOST unset)"
            )
            _emitter_disabled_logged = True
        return None
    if _emitter is None:
        _emitter = FuturesClickHouse()
        log.info(
            "clickhouse sink on host=%s port=%s db=%s tables=%s,%s,%s",
            _emitter.host,
            _emitter.port,
            _emitter.database,
            DEFAULT_TRADES_TABLE,
            DEFAULT_SNAPSHOTS_TABLE,
            DEFAULT_HEARTBEATS_TABLE,
        )
    return _emitter


def emit_trade(row: dict[str, Any]) -> None:
    """Best-effort single-row async insert. Never raises."""
    try:
        emitter = get_emitter()
        if emitter is None:
            return
        n = emitter.insert_trades([row])
        if n:
            log.debug("clickhouse inserted %s trade(s) pair=%s", n, row.get("pair"))
    except Exception:
        log.exception("clickhouse insert failed (ignored)")


def emit_snapshots(rows: Sequence[dict[str, Any]]) -> None:
    """Best-effort multi-row async insert for account snapshots. Never raises."""
    try:
        if not rows:
            return
        emitter = get_emitter()
        if emitter is None:
            return
        n = emitter.insert_snapshots(rows)
        if n:
            venues = sorted({str(r.get("venue") or "") for r in rows})
            log.debug("clickhouse inserted %s snapshot row(s) venues=%s", n, venues)
    except Exception:
        log.exception("clickhouse snapshot insert failed (ignored)")


def emit_heartbeat(row: dict[str, Any]) -> None:
    """Best-effort single gateway heartbeat insert. Never raises."""
    try:
        emitter = get_emitter()
        if emitter is None:
            return
        n = emitter.insert_heartbeats([row])
        if n:
            log.debug("clickhouse inserted heartbeat impl=%s", row.get("impl"))
    except Exception:
        log.exception("clickhouse heartbeat insert failed (ignored)")


def maybe_emit_account_snapshots(
    *,
    last_emit_mono: float,
    now_mono: float | None = None,
    interval_s: float | None = None,
    futures_client: Any | None = None,
    spot_private: Any | None = None,
    realized_pnl: float | None = None,
    day_pnl: float | None = None,
    open_positions_count: int | None = None,
    open_orders_count: int | None = None,
    src: str = "live",
) -> float:
    """Emit snapshots when cadence elapsed. Returns updated ``last_emit_mono``.

    Best-effort: gateway/REST failures are logged and never raised. Trading
    callers should ignore the return value on errors (mono still advances only
    on a successful attempt that built rows, so transient failures retry soon).
    """
    if not clickhouse_enabled():
        return last_emit_mono
    mono = time.monotonic() if now_mono is None else float(now_mono)
    cadence = snapshot_interval_s() if interval_s is None else max(5.0, float(interval_s))
    if last_emit_mono > 0 and (mono - last_emit_mono) < cadence:
        return last_emit_mono

    rows: list[dict[str, Any]] = []
    try:
        if futures_client is not None:
            margin = futures_client.flex_margin()
            n_pos = open_positions_count
            n_ord = open_orders_count
            if n_pos is None:
                try:
                    n_pos = len(futures_client.open_positions() or [])
                except Exception:
                    n_pos = 0
            if n_ord is None:
                try:
                    n_ord = len(futures_client.open_orders() or [])
                except Exception:
                    n_ord = 0
            rows.extend(
                futures_flex_snapshot_rows(
                    margin,
                    open_positions_count=int(n_pos or 0),
                    open_orders_count=int(n_ord or 0),
                    realized_pnl=realized_pnl,
                    day_pnl=day_pnl,
                    src=src,
                )
            )
        if spot_private is not None:
            bal = spot_private.balance()
            n_ord_spot = open_orders_count
            if n_ord_spot is None:
                try:
                    oo = spot_private.open_orders()
                    n_ord_spot = len(oo or {})
                except Exception:
                    n_ord_spot = 0
            rows.extend(
                spot_balance_snapshot_rows(
                    bal,
                    open_positions_count=int(open_positions_count or 0),
                    open_orders_count=int(n_ord_spot or 0),
                    realized_pnl=realized_pnl,
                    day_pnl=day_pnl,
                    src=src,
                )
            )
    except Exception:
        log.exception("account snapshot fetch failed (ignored)")
        return last_emit_mono

    if not rows:
        return last_emit_mono
    emit_snapshots(rows)
    return mono


def snapshot_now_from_gateways(*, include_spot: bool = True) -> list[dict[str, Any]]:
    """Fetch live margin/balances and insert one snapshot batch. Returns rows."""
    _load_dotenv()
    if not clickhouse_enabled():
        raise RuntimeError("ClickHouse disabled")
    from stink_quoter.gateway.factory import make_futures_rest, make_spot_private

    rows: list[dict[str, Any]] = []
    fut = make_futures_rest()
    margin = fut.flex_margin()
    try:
        n_pos = len(fut.open_positions() or [])
    except Exception:
        n_pos = 0
    try:
        n_ord = len(fut.open_orders() or [])
    except Exception:
        n_ord = 0
    rows.extend(
        futures_flex_snapshot_rows(
            margin,
            open_positions_count=n_pos,
            open_orders_count=n_ord,
            src="backfill",
        )
    )
    if include_spot:
        try:
            spot = make_spot_private()
            bal = spot.balance()
            try:
                oo = spot.open_orders()
                n_oo = len(oo or {})
            except Exception:
                n_oo = 0
            rows.extend(
                spot_balance_snapshot_rows(
                    bal, open_orders_count=n_oo, src="backfill"
                )
            )
        except Exception:
            log.exception("spot balance snapshot skipped")
    emit_snapshots(rows)
    return rows


def backfill_jsonl(
    path: Path | None = None,
    *,
    emitter: FuturesClickHouse | None = None,
    skip_existing: bool = True,
) -> dict[str, int]:
    """Load ``futures_trades.jsonl`` into ClickHouse. Returns counts."""
    log_path = Path(path or DEFAULT_TRADES_LOG)
    stats = {"read": 0, "inserted": 0, "skipped": 0, "bad": 0}
    if not log_path.is_file():
        return stats
    sink = emitter or FuturesClickHouse()
    if not sink.enabled():
        return stats
    sink.ensure_schema()
    rows: list[dict[str, Any]] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            rows.append(enrich_trade_row(json.loads(s), src="jsonl_backfill"))
        except json.JSONDecodeError:
            stats["bad"] += 1
    stats["read"] = len(rows)
    if not rows:
        return stats
    if skip_existing:
        ids = [str(r.get("exit_order_id") or "") for r in rows]
        existing = sink.existing_exit_order_ids(ids)
        keep: list[dict[str, Any]] = []
        for r in rows:
            oid = str(r.get("exit_order_id") or "")
            if oid and oid in existing:
                stats["skipped"] += 1
            else:
                keep.append(r)
        rows = keep
    if rows:
        stats["inserted"] = sink.insert_trades(rows)
    return stats


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    p = argparse.ArgumentParser(description="Stink futures ClickHouse schema / backfill")
    p.add_argument("--ensure-schema", action="store_true")
    p.add_argument("--backfill", action="store_true", help=f"Load {DEFAULT_TRADES_LOG}")
    p.add_argument("--jsonl", type=Path, default=None)
    p.add_argument("--smoke", action="store_true", help="Insert one smoke trade + select")
    p.add_argument(
        "--snapshot-now",
        action="store_true",
        help="Insert one live futures (+spot) account snapshot from gateway/REST",
    )
    p.add_argument(
        "--futures-only",
        action="store_true",
        help="With --snapshot-now, skip spot balances",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if not clickhouse_enabled():
        log.error("ClickHouse disabled (need CLICKHOUSE_HOST; STINK_CLICKHOUSE!=0)")
        return 2
    sink = FuturesClickHouse()
    if args.ensure_schema or args.backfill or args.smoke or args.snapshot_now:
        sink.ensure_schema()
        log.info(
            "schema ok %s %s %s",
            trades_table_fqn(sink.database),
            snapshots_table_fqn(sink.database),
            heartbeats_table_fqn(sink.database),
        )
    if args.backfill:
        stats = backfill_jsonl(args.jsonl, emitter=sink)
        log.info("backfill %s", stats)
    if args.snapshot_now:
        rows = snapshot_now_from_gateways(include_spot=not args.futures_only)
        time.sleep(1.0)
        try:
            sink._get_client().execute("SYSTEM FLUSH ASYNC INSERT QUEUE")
        except Exception:
            log.debug("async flush skipped", exc_info=True)
        recent = sink.smoke_select_snapshots()
        log.info(
            "snapshot-now rows=%d total=%s recent=%s",
            len(rows),
            sink.count_snapshots(),
            recent,
        )
        for r in rows:
            if r.get("asset"):
                log.info(
                    "  %s asset=%s amount=%.8f usd_value=%s",
                    r.get("venue"),
                    r.get("asset"),
                    _f(r.get("amount")),
                    r.get("usd_value"),
                )
            else:
                log.info(
                    "  %s portfolio=%.4f balance=%.4f avail_margin=%.4f "
                    "unrealized=%.4f pos=%s orders=%s",
                    r.get("venue"),
                    _f(r.get("portfolio_value")),
                    _f(r.get("balance_value")),
                    _f(r.get("available_margin")),
                    _f(r.get("unrealized_pnl")),
                    r.get("open_positions_count"),
                    r.get("open_orders_count"),
                )
    if args.smoke:
        now = time.time()
        smoke = enrich_trade_row(
            {
                "pair": "PF_SMOKE",
                "side": "long",
                "entry_px": 1.0,
                "exit_px": 1.01,
                "size": 1.0,
                "entry_fee": 0.0,
                "exit_fee": 0.0,
                "funding_usd": 0.0,
                "gross_pnl": 0.01,
                "net_pnl": 0.01,
                "entry_fill_type": "smoke",
                "exit_fill_type": "smoke",
                "fee_source": "smoke",
                "entry_order_id": f"smoke-entry-{int(now)}",
                "exit_order_id": f"smoke-exit-{int(now)}",
                "entry_cli_ord_id": "smoke_in",
                "exit_cli_ord_id": "smoke_out",
                "entry_ts": now - 60,
                "exit_ts": now,
                "reason": "smoke",
            },
            src="smoke",
        )
        n = sink.insert_trades([smoke])
        # wait_for_async_insert=0 — brief pause then force sync read via FINAL/count
        time.sleep(1.5)
        # flush async buffer with a sync insert of 0 rows? Better: query with settings
        client = sink._get_client()
        client.execute("SYSTEM FLUSH ASYNC INSERT QUEUE")
        rows = sink.smoke_select()
        total = sink.count_trades()
        log.info("smoke inserted=%s total=%s recent=%s", n, total, rows)
    sink.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
