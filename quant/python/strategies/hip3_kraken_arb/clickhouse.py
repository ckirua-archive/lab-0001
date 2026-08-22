"""Best-effort ClickHouse probe for HIP-3 / Kraken TradFi tables.

Does not create a fake fills sink. Reports which databases/tables exist.
Same ~/.env contract as kraken_mm / deribit_mm notebooks.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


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


def client() -> Any:
    from clickhouse_driver import Client

    load_dotenv()
    host = (os.environ.get("CLICKHOUSE_HOST") or "").strip()
    if not host:
        raise RuntimeError("CLICKHOUSE_HOST missing")
    return Client(
        host=host,
        port=int(os.environ.get("CLICKHOUSE_PORT") or 9000),
        user=(os.environ.get("CLICKHOUSE_USER") or "default").strip(),
        password=os.environ.get("CLICKHOUSE_PASSWORD") or "",
        connect_timeout=10,
        send_receive_timeout=60,
    )


NEEDLES = ("hip3", "hyperliquid", "rwa", "tradfi", "xyz", "xstock")


def probe() -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False,
        "host": os.environ.get("CLICKHOUSE_HOST"),
        "databases": [],
        "matching_tables": [],
        "reason": "",
    }
    try:
        load_dotenv()
        c = client()
        dbs = [r[0] for r in c.execute("SHOW DATABASES")]
        out["databases"] = dbs
        matches = []
        for db in dbs:
            if db in ("system", "INFORMATION_SCHEMA", "information_schema"):
                continue
            try:
                tables = c.execute(f"SHOW TABLES FROM `{db}`")
            except Exception:
                continue
            for (name,) in tables:
                blob = f"{db}.{name}".lower()
                if any(n in blob for n in NEEDLES):
                    matches.append({"db": db, "table": name})
        out["matching_tables"] = matches
        out["ok"] = True
        if not matches:
            out["reason"] = (
                "no HIP-3 / RWA / TradFi tables; kraken_mm and deribit_mm telemetry "
                "are crypto-only and unused here"
            )
        else:
            out["reason"] = f"{len(matches)} matching table(s)"
        try:
            from hip3_kraken_arb.data.clickhouse_md import hip3_coverage

            out["hip3_coverage"] = hip3_coverage(c, "AAPL")
            cov = out["hip3_coverage"]
            if cov.get("kraken_tradfi_book_rows", 0) == 0:
                out["reason"] += "; kraken_eu has no PF_*XUSD TradFi books"
            if cov.get("hip3_book_rows", 0) > 0:
                out["reason"] += f"; hyperliquid has {cov['hip3_book_rows']} xyz:AAPL books"
        except Exception as exc:  # noqa: BLE001
            out["hip3_coverage_error"] = str(exc)
    except Exception as exc:  # noqa: BLE001
        out["reason"] = f"clickhouse_unavailable: {exc}"
    return out
