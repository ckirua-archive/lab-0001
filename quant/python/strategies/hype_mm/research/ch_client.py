"""ClickHouse client from ~/.env — never use ClickHouse MCP."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def load_dotenv(path: str | Path | None = None) -> None:
    env_path = Path(path or Path.home() / ".env")
    if not env_path.is_file():
        return
    for line in env_path.read_text().splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") or "=" not in raw:
            continue
        key, val = raw.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip())


def make_client() -> Any:
    load_dotenv()
    from clickhouse_driver import Client

    host = os.environ.get("CLICKHOUSE_HOST", "").strip()
    if not host:
        raise RuntimeError("CLICKHOUSE_HOST missing from env / ~/.env")
    return Client(
        host=host,
        port=int(os.environ.get("CLICKHOUSE_PORT", "9000")),
        user=os.environ.get("CLICKHOUSE_USER", "default"),
        password=os.environ.get("CLICKHOUSE_PASSWORD", ""),
    )
