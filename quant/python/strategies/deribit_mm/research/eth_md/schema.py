"""Create ``deribit_eth`` by cloning ``deribit_btc`` table DDLs."""

from __future__ import annotations

import argparse
import re
import sys

from . import DATABASE
from .ch import ch_client, load_dotenv

CLONE_TABLES: tuple[str, ...] = (
    "trades",
    "book_snapshots",
    "price_indexes",
    "instruments",
    "feed_status",
    "subscription_events",
    "feed_events",
)

SOURCE_DB = "deribit_btc"


def _rewrite_create(ddl: str, src_db: str, dst_db: str) -> str:
    # SHOW CREATE returns CREATE TABLE db.table (...); keep engines/ORDER BY/TTL.
    out = ddl.replace(f"CREATE TABLE {src_db}.", f"CREATE TABLE IF NOT EXISTS {dst_db}.")
    if out == ddl:
        out = re.sub(
            rf"CREATE TABLE\s+`?{re.escape(src_db)}`?\.",
            f"CREATE TABLE IF NOT EXISTS {dst_db}.",
            ddl,
            count=1,
        )
    return out


def ensure_schema(*, source_db: str = SOURCE_DB, dest_db: str = DATABASE) -> list[str]:
    load_dotenv()
    client = ch_client(database="default")
    created: list[str] = []
    client.execute(f"CREATE DATABASE IF NOT EXISTS {dest_db}")
    created.append(f"DATABASE {dest_db}")
    for table in CLONE_TABLES:
        rows = client.execute(f"SHOW CREATE TABLE {source_db}.{table}")
        if not rows:
            raise RuntimeError(f"missing source table {source_db}.{table}")
        ddl = _rewrite_create(str(rows[0][0]), source_db, dest_db)
        client.execute(ddl)
        created.append(f"{dest_db}.{table}")
    client.disconnect()
    return created


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Create deribit_eth schema from deribit_btc")
    ap.add_argument("--source-db", default=SOURCE_DB)
    ap.add_argument("--dest-db", default=DATABASE)
    args = ap.parse_args(argv)
    objs = ensure_schema(source_db=args.source_db, dest_db=args.dest_db)
    for name in objs:
        print(f"ok {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
