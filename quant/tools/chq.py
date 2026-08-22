#!/usr/bin/env python3
"""Ad-hoc ClickHouse query helper (credentials from ~/.env).

Usage:  chq.py "SELECT 1"          # pretty table
        chq.py -f query.sql
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def load_dotenv(path: Path | None = None) -> None:
    env_path = path or (Path.home() / ".env")
    if not env_path.is_file():
        return
    for line in env_path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'").strip('"'))


def client(database: str | None = None):
    load_dotenv()
    from clickhouse_driver import Client

    return Client(
        host=os.environ["CLICKHOUSE_HOST"],
        port=int(os.environ.get("CLICKHOUSE_PORT", "9000")),
        user=os.environ.get("CLICKHOUSE_USER", "default"),
        password=os.environ.get("CLICKHOUSE_PASSWORD", ""),
        database=database or "default",
        connect_timeout=10,
        send_receive_timeout=300,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("query", nargs="?")
    p.add_argument("-f", "--file")
    p.add_argument("-d", "--database", default="default")
    args = p.parse_args(argv)
    sql = Path(args.file).read_text() if args.file else args.query
    if not sql:
        p.error("need query or -f")
    c = client(args.database)
    rows, cols = c.execute(sql, with_column_types=True)
    names = [n for n, _ in cols]
    print("\t".join(names))
    for r in rows:
        print("\t".join("" if v is None else str(v) for v in r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
