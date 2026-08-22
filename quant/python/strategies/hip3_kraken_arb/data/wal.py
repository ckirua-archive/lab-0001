"""Optional RWA WAL + derived BBO feature loader (receive-timestamp aware).

Production collector (``lab/rwa/collector-rs``) writes Zstd WAL under
``/var/rwa/raw`` (override with ``RWA_RAW_DIR``). Derived BBO NDJSON may live
under ``/var/rwa/derived`` (``RWA_DERIVED_DIR``).

This module never invents quotes: missing paths return empty with a reason.
When derived BBO is present, ``Quote.time_us`` prefers **local receive** time
(``received_time_ns``) over exchange time.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from hip3_kraken_arb.data.tardis import Quote
from hip3_kraken_arb.strategy.instruments import (
    hip3_symbol,
    kraken_symbol,
    pair_from_underlying,
)

DEFAULT_RAW = Path(os.environ.get("RWA_RAW_DIR", "/var/rwa/raw"))
DEFAULT_DERIVED = Path(os.environ.get("RWA_DERIVED_DIR", "/var/rwa/derived"))
# Package-local smoke cache (not production durability).
PACKAGE_SMOKE = Path(__file__).resolve().parents[1] / "research" / "cache" / "rwa_smoke"


@dataclass(frozen=True)
class WalStatus:
    raw_root: Path
    derived_root: Path
    raw_exists: bool
    derived_exists: bool
    n_derived_files: int
    n_wal_segments: int
    reason: str
    smoke_cache: Path | None = None
    smoke_has_segments: bool = False


def status(
    raw: Path | None = None,
    derived: Path | None = None,
) -> WalStatus:
    raw = Path(raw) if raw is not None else DEFAULT_RAW
    derived = Path(derived) if derived is not None else DEFAULT_DERIVED
    raw_ok = raw.is_dir()
    der_ok = derived.is_dir()
    n_der = 0
    n_wal = 0
    if der_ok:
        n_der = sum(1 for _ in derived.rglob("*.ndjson")) + sum(
            1 for _ in derived.rglob("*.jsonl")
        )
    if raw_ok:
        n_wal = sum(1 for _ in raw.rglob("*.wal.zst"))
    smoke = PACKAGE_SMOKE if PACKAGE_SMOKE.is_dir() else None
    smoke_n = sum(1 for _ in smoke.rglob("*.wal.zst")) if smoke else 0
    if not raw_ok and not der_ok and smoke_n == 0:
        reason = "no /var/rwa raw or derived tree (and no package smoke cache)"
    elif not raw_ok and smoke_n > 0:
        reason = (
            f"production raw missing; package smoke cache has {smoke_n} .wal.zst "
            f"(research only — not continuous tape)"
        )
    elif not der_ok and n_wal > 0:
        reason = (
            "WAL raw present but no derived BBO NDJSON "
            "(run rwa/analyze_wal.py --ndjson then rwa/build_features.py)"
        )
    elif der_ok and n_der == 0 and n_wal == 0:
        reason = "derived tree empty and no wal segments"
    elif der_ok and n_der == 0:
        reason = "derived tree empty; WAL segments present — build features"
    else:
        reason = "derived BBO features and/or WAL segments available"
    return WalStatus(
        raw,
        derived,
        raw_ok,
        der_ok,
        n_der,
        n_wal,
        reason,
        smoke_cache=smoke,
        smoke_has_segments=smoke_n > 0,
    )


def _ns_to_us(ns: int) -> int:
    return int(ns) // 1000


def _quote_from_bbo_row(row: dict[str, Any], *, prefer_receive: bool = True) -> Quote | None:
    try:
        bid = float(row["bid"])
        ask = float(row["ask"])
        if bid <= 0 or ask <= 0:
            return None
        rx = int(row.get("received_time_ns") or 0)
        ex = int(row.get("exchange_time_ns") or 0)
        if prefer_receive and rx > 0:
            ts = _ns_to_us(rx)
        elif ex > 0:
            ts = _ns_to_us(ex)
        else:
            return None
        return Quote(
            time_us=ts,
            bid=bid,
            ask=ask,
            bid_size=float(row.get("bid_size") or 0.0),
            ask_size=float(row.get("ask_size") or 0.0),
        )
    except (KeyError, TypeError, ValueError):
        return None


def load_derived_bbo(
    path: Path,
    *,
    venue: str | None = None,
    instrument: str | None = None,
    prefer_receive: bool = True,
) -> list[Quote]:
    if not path.is_file():
        return []
    out: list[Quote] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if venue and row.get("venue") != venue:
            continue
        if instrument and row.get("instrument") != instrument:
            continue
        q = _quote_from_bbo_row(row, prefer_receive=prefer_receive)
        if q is not None:
            out.append(q)
    return out


def find_derived_bbo_files(
    derived: Path | None = None,
    *,
    underlying: str | None = None,
) -> list[Path]:
    root = Path(derived) if derived is not None else DEFAULT_DERIVED
    if not root.is_dir():
        return []
    files = sorted(root.rglob("*.ndjson")) + sorted(root.rglob("*.jsonl"))
    if not underlying:
        return files
    u = underlying.strip().upper()
    ksym = kraken_symbol(u)
    hsym = hip3_symbol(u)
    kept: list[Path] = []
    for p in files:
        text = p.read_text(encoding="utf-8", errors="ignore")[:4000]
        if ksym in text or hsym in text or u in p.name.upper():
            kept.append(p)
    return kept


def iter_wal_segments(raw: Path | None = None) -> Iterator[Path]:
    root = Path(raw) if raw is not None else DEFAULT_RAW
    if not root.is_dir():
        return
    yield from sorted(root.rglob("*.wal.zst"))


def load_pair_from_derived(
    underlying: str,
    *,
    derived: Path | None = None,
    prefer_receive: bool = True,
) -> dict[str, Any]:
    """Load paired quotes from derived BBO NDJSON if present.

    Returns dict with pair, kraken_quotes, hip3_quotes, kind='rwa_derived',
    and a reason if empty. Does not invent fills.
    """
    u = underlying.strip().upper()
    pair = pair_from_underlying(u, source="rwa_derived")
    files = find_derived_bbo_files(derived, underlying=u)
    kq: list[Quote] = []
    hq: list[Quote] = []
    for path in files:
        kq.extend(
            load_derived_bbo(
                path,
                venue="kraken_futures",
                instrument=pair.kraken_symbol,
                prefer_receive=prefer_receive,
            )
        )
        hq.extend(
            load_derived_bbo(
                path,
                venue="hyperliquid",
                instrument=pair.hip3_symbol,
                prefer_receive=prefer_receive,
            )
        )
    kq.sort(key=lambda q: q.time_us)
    hq.sort(key=lambda q: q.time_us)
    reason = ""
    if not files:
        reason = "no derived BBO files for underlying"
    elif not kq or not hq:
        reason = f"incomplete pair quotes kraken={len(kq)} hip3={len(hq)}"
    return {
        "pair": pair,
        "kraken_quotes": kq,
        "hip3_quotes": hq,
        "hip3_trades": [],
        "kraken_trades": [],
        "kind": "rwa_derived",
        "prefer_receive": prefer_receive,
        "n_derived_files": len(files),
        "reason": reason,
        "ok": bool(kq and hq),
    }


def resolve_raw_root(*, prefer_production: bool = True) -> Path | None:
    """Pick a usable raw WAL root: production, else package smoke cache."""
    if prefer_production and DEFAULT_RAW.is_dir() and any(DEFAULT_RAW.rglob("*.wal.zst")):
        return DEFAULT_RAW
    if PACKAGE_SMOKE.is_dir() and any(PACKAGE_SMOKE.rglob("*.wal.zst")):
        return PACKAGE_SMOKE
    if DEFAULT_RAW.is_dir():
        return DEFAULT_RAW
    return None
