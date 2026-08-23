"""Native clickhouse_driver helpers for ``deribit_eth`` (no MCP)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

from clickhouse_driver import Client

from . import DATABASE

_ASYNC_SETTINGS = {"async_insert": 1, "wait_for_async_insert": 0}


def load_dotenv(path: Path | None = None) -> None:
    env_path = path or (Path.home() / ".env")
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        key, _, val = s.partition("=")
        key = key.strip()
        val = val.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = val


def ch_client(database: str = DATABASE, *, async_insert: bool = False) -> Client:
    load_dotenv()
    host = os.environ.get("CLICKHOUSE_HOST", "").strip()
    if not host:
        raise RuntimeError("CLICKHOUSE_HOST missing in env / ~/.env")
    settings = dict(_ASYNC_SETTINGS) if async_insert else None
    return Client(
        host=host,
        port=int(os.environ.get("CLICKHOUSE_PORT", "9000")),
        user=os.environ.get("CLICKHOUSE_USER", "default"),
        password=os.environ.get("CLICKHOUSE_PASSWORD", ""),
        database=database,
        connect_timeout=5,
        send_receive_timeout=60,
        settings=settings,
    )


def insert_rows(
    client: Client,
    table: str,
    columns: Sequence[str],
    rows: Sequence[tuple[Any, ...]],
) -> int:
    if not rows:
        return 0
    cols = ", ".join(columns)
    q = f"INSERT INTO {table} ({cols}) VALUES"
    client.execute(q, list(rows), settings=dict(_ASYNC_SETTINGS))
    return len(rows)
