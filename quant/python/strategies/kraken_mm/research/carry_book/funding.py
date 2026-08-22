"""Kraken PF historical funding — public REST, research only."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from kraken_mm.strategy.carry_book import PF_ETH, PF_XBT

FUNDING_DIR = Path(__file__).resolve().parents[1] / "out" / "cross_sectional_carry_book" / "funding"
API = "https://futures.kraken.com/derivatives/api/v3/historical-funding-rates"
PF_SYMBOLS = (PF_XBT, PF_ETH)


@dataclass(frozen=True)
class FundingEvent:
    ts_ms: int
    symbol: str
    funding_rate: float
    relative_funding_rate: float


def _parse_ts(raw: str) -> int:
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return int(dt.timestamp() * 1000)


def fetch_pf_funding_history(symbol: str, *, refresh: bool = False) -> list[FundingEvent]:
    """Load Kraken historical funding rates for a PF perp (cached JSONL)."""
    sym = str(symbol).strip()
    cache = FUNDING_DIR / f"{sym}_funding.jsonl"
    if cache.is_file() and not refresh:
        out: list[FundingEvent] = []
        for line in cache.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            out.append(
                FundingEvent(
                    ts_ms=int(d["ts_ms"]),
                    symbol=sym,
                    funding_rate=float(d["funding_rate"]),
                    relative_funding_rate=float(d["relative_funding_rate"]),
                )
            )
        return out

    url = f"{API}?{urllib.parse.urlencode({'symbol': sym})}"
    req = urllib.request.Request(url, headers={"User-Agent": "kraken-mm-carry-research/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.load(resp)
    rates = payload.get("rates") or []
    events: list[FundingEvent] = []
    FUNDING_DIR.mkdir(parents=True, exist_ok=True)
    with cache.open("w") as fh:
        for row in rates:
            ev = FundingEvent(
                ts_ms=_parse_ts(str(row["timestamp"])),
                symbol=sym,
                funding_rate=float(row.get("fundingRate") or 0.0),
                relative_funding_rate=float(row.get("relativeFundingRate") or 0.0),
            )
            events.append(ev)
            fh.write(
                json.dumps(
                    {
                        "ts_ms": ev.ts_ms,
                        "funding_rate": ev.funding_rate,
                        "relative_funding_rate": ev.relative_funding_rate,
                    }
                )
                + "\n"
            )
    events.sort(key=lambda e: e.ts_ms)
    return events


def load_funding_for_window(
    symbols: Sequence[str],
    start_ms: int,
    end_ms: int,
    *,
    refresh: bool = False,
) -> dict[str, list[FundingEvent]]:
    out: dict[str, list[FundingEvent]] = {}
    for sym in symbols:
        all_ev = fetch_pf_funding_history(sym, refresh=refresh)
        out[sym] = [e for e in all_ev if start_ms <= e.ts_ms <= end_ms]
    return out


def accrue_pf_funding_usd(
    positions_coin: Mapping[str, float],
    marks: Mapping[str, float],
    events: Sequence[FundingEvent],
    *,
    since_ms: int,
    until_ms: int,
) -> float:
    """Causal accrual: PF position x mark x relativeFundingRate in (since_ms, until_ms]."""
    total = 0.0
    for ev in events:
        if ev.ts_ms <= since_ms or ev.ts_ms > until_ms:
            continue
        pos = float(positions_coin.get(ev.symbol, 0.0))
        mark = float(marks.get(ev.symbol, 0.0))
        if pos == 0.0 or mark <= 0:
            continue
        total -= pos * mark * float(ev.relative_funding_rate)
    return total


def funding_summary(events: Mapping[str, Sequence[FundingEvent]]) -> dict[str, Any]:
    return {
        sym: {
            "n": len(ev),
            "first_ms": ev[0].ts_ms if ev else None,
            "last_ms": ev[-1].ts_ms if ev else None,
        }
        for sym, ev in events.items()
    }
