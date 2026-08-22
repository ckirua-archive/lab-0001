#!/usr/bin/env python3
"""Re-key `*.fills` / `*.fills_markouts` onto the natural key and dedupe history.

Both tables were already ReplacingMergeTree, but sorted by
``(instrument, ts, trade_id, order_id)``. Every re-emission of a fill carries a
fresh wall-clock ``ts``, so the sort key was unique per row and the engine could
never collapse anything. ClickHouse cannot ALTER a sort key in place, so this
rebuilds each table sorted by ``(instrument, src, dedupe_key)``.

Dedupe keys are computed with the *same* Python helpers the sink uses, so the
repaired history and all future inserts agree by construction. Within a key group
the earliest ``ts`` wins, since the later copies are replays stamped with the time
of the replay rather than the time of the trade.

The original table is kept as ``<table>_predupe`` — nothing is dropped.

    python tools/migrate_fills_dedupe.py              # report only
    python tools/migrate_fills_dedupe.py --apply
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

REPO = Path(__file__).resolve().parents[1]
STRATEGIES = REPO / "python" / "strategies"
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from deribit_mm import clickhouse as dch  # noqa: E402
from kraken_mm import clickhouse as kch  # noqa: E402

log = logging.getLogger("migrate_fills_dedupe")

SUFFIX_NEW = "_dedupe_new"
SUFFIX_OLD = "_predupe"


class TableSpec:
    def __init__(
        self,
        *,
        database: str,
        table: str,
        ddl: str,
        columns: Sequence[str],
        key_fn: Callable[[dict[str, Any]], str],
        group_by_src: bool,
    ) -> None:
        self.database = database
        self.table = table
        self.ddl = ddl
        self.columns = tuple(columns)
        self.key_fn = key_fn
        # Must mirror the table's ORDER BY, or the repaired history and the engine
        # would disagree about which rows are the same row.
        self.group_by_src = group_by_src

    @property
    def fqn(self) -> str:
        return f"{self.database}.{self.table}"


def table_specs() -> list[TableSpec]:
    specs: list[TableSpec] = []
    for mod, db in ((dch, "deribit_mm"), (kch, "kraken_mm")):
        specs.append(
            TableSpec(
                database=db,
                table=mod.DEFAULT_FILLS_TABLE,
                ddl=mod.DDL_FILLS,
                columns=mod.FILL_INSERT_COLUMNS,
                key_fn=mod.fill_dedupe_key,
                group_by_src=False,
            )
        )
        specs.append(
            TableSpec(
                database=db,
                table=mod.DEFAULT_MARKOUTS_TABLE,
                ddl=mod.DDL_FILLS_MARKOUTS,
                columns=mod.MARKOUT_INSERT_COLUMNS,
                key_fn=mod.fill_dedupe_key,
                group_by_src=True,
            )
        )
    return specs


def _client(database: str) -> Any:
    from clickhouse_driver import Client

    dch._load_dotenv()
    import os

    return Client(
        host=os.environ["CLICKHOUSE_HOST"],
        port=int(os.environ.get("CLICKHOUSE_PORT", "9000")),
        user=os.environ.get("CLICKHOUSE_USER", "default"),
        password=os.environ.get("CLICKHOUSE_PASSWORD", ""),
        database=database,
        connect_timeout=10,
        send_receive_timeout=600,
    )


def dedupe_rows(
    rows: list[tuple[Any, ...]],
    names: list[str],
    key_fn: Callable[[dict[str, Any]], str],
    *,
    group_by_src: bool = False,
) -> tuple[list[tuple[Any, ...]], int]:
    """Collapse to one row per sort key; earliest ts wins.

    The later copies are replays stamped with the time of the replay, so the
    earliest observation is the one closest to the actual trade.
    """
    ts_i = names.index("ts")
    best: dict[tuple[str, str, str], tuple[Any, ...]] = {}
    for row in rows:
        d = dict(zip(names, row))
        key = key_fn(d)
        d["dedupe_key"] = key
        src = str(d.get("src") or "") if group_by_src else ""
        group = (str(d.get("instrument") or ""), src, key)
        prev = best.get(group)
        if prev is None or row[ts_i] < prev[ts_i]:
            best[group] = tuple(d.get(n) for n in names)
    out = sorted(best.values(), key=lambda r: r[ts_i])
    return out, len(rows) - len(out)


def migrate(spec: TableSpec, *, apply: bool) -> dict[str, Any]:
    client = _client(spec.database)
    try:
        exists = client.execute(
            "SELECT count() FROM system.tables WHERE database = %(db)s AND name = %(t)s",
            {"db": spec.database, "t": spec.table},
        )[0][0]
        if not exists:
            return {"table": spec.fqn, "status": "missing"}

        read_cols = list(spec.columns)
        if "dedupe_key" in read_cols:
            read_cols.remove("dedupe_key")
        select = ", ".join(f"`{c}`" for c in read_cols)
        raw = client.execute(f"SELECT {select} FROM {spec.fqn}")
        names = list(read_cols)
        # dedupe_key is derived, so append it after reading the source columns.
        names.append("dedupe_key")
        raw = [tuple(list(r) + [""]) for r in raw]

        deduped, removed = dedupe_rows(
            raw, names, spec.key_fn, group_by_src=spec.group_by_src
        )
        result = {
            "table": spec.fqn,
            "status": "planned",
            "rows_before": len(raw),
            "rows_after": len(deduped),
            "rows_removed": removed,
            "ratio": (len(raw) / len(deduped)) if deduped else 0.0,
        }
        if not apply:
            return result

        new_table = f"{spec.table}{SUFFIX_NEW}"
        old_table = f"{spec.table}{SUFFIX_OLD}"
        client.execute(f"DROP TABLE IF EXISTS {spec.database}.{new_table}")
        client.execute(spec.ddl.format(db=spec.database, table=new_table))
        if deduped:
            cols = ", ".join(f"`{c}`" for c in names)
            client.execute(
                f"INSERT INTO {spec.database}.{new_table} ({cols}) VALUES",
                deduped,
            )
        client.execute(f"DROP TABLE IF EXISTS {spec.database}.{old_table}")
        client.execute(
            f"RENAME TABLE {spec.fqn} TO {spec.database}.{old_table}, "
            f"{spec.database}.{new_table} TO {spec.fqn}"
        )
        client.execute(f"OPTIMIZE TABLE {spec.fqn} FINAL")
        result["status"] = "applied"
        result["backup"] = f"{spec.database}.{old_table}"
        return result
    finally:
        try:
            client.disconnect()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apply", action="store_true", help="perform the swap (default: report only)")
    p.add_argument("--table", action="append", help="limit to fqn, repeatable")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    specs = table_specs()
    if args.table:
        wanted = set(args.table)
        specs = [s for s in specs if s.fqn in wanted]

    print(f"{'table':32s} {'before':>8s} {'after':>8s} {'removed':>8s} {'ratio':>7s}  status")
    for spec in specs:
        r = migrate(spec, apply=args.apply)
        if r["status"] == "missing":
            print(f"{r['table']:32s} {'-':>8s} {'-':>8s} {'-':>8s} {'-':>7s}  missing")
            continue
        print(
            f"{r['table']:32s} {r['rows_before']:8d} {r['rows_after']:8d} "
            f"{r['rows_removed']:8d} {r['ratio']:6.2f}x  {r['status']}"
            + (f" (backup {r['backup']})" if r.get("backup") else "")
        )
    if not args.apply:
        print("\nreport only — re-run with --apply to rebuild the tables")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
