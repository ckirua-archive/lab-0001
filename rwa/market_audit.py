#!/usr/bin/env python3
"""Audit Kraken Futures versus Hyperliquid HIP-3 tradfi contract candidates."""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

KRAKEN_FUTURES = "https://futures.kraken.com/derivatives/api/v3/instruments"
HYPERLIQUID = "https://api.hyperliquid.xyz/info"
HIP3_DEX = "xyz"


@dataclass(frozen=True)
class Candidate:
    underlying: str
    kraken_symbol: str
    hip3_symbol: str
    kraken_tick_size: float
    kraken_contract_size: float
    kraken_isin: str | None


@dataclass(frozen=True)
class Audit:
    generated_at: str
    kraken_active_instrument_count: int
    hip3_market_count: int
    candidates: list[Candidate]
    conclusion: str
    data_requirement: str


def get_json(url: str, payload: dict[str, Any] | None = None) -> Any:
    body = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"} if body else {},
        method="POST" if body else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"{url} returned HTTP {error.code}") from error


def underlying_from_kraken_base(base: str) -> str | None:
    # Kraken Futures names tokenized stocks as AAPLx, TSLAx, etc. We deliberately do
    # not apply a broad ticker-normalization rule: only this documented suffix maps.
    return base[:-1].upper() if base.endswith("x") else None


def run() -> Audit:
    with ThreadPoolExecutor(max_workers=2) as pool:
        kraken_future = pool.submit(get_json, KRAKEN_FUTURES)
        hip_future = pool.submit(get_json, HYPERLIQUID, {"type": "metaAndAssetCtxs", "dex": HIP3_DEX})
        kraken = kraken_future.result()
        hip_meta, _contexts = hip_future.result()

    hip_symbols = {market["name"].split(":", 1)[1] for market in hip_meta["universe"]}
    active = [item for item in kraken["instruments"] if item["tradeable"] and not item["isExpired"]]
    candidates = []
    for item in active:
        underlying = underlying_from_kraken_base(item["base"])
        if underlying and underlying in hip_symbols:
            candidates.append(Candidate(
                underlying=underlying,
                kraken_symbol=item["symbol"],
                hip3_symbol=f"{HIP3_DEX}:{underlying}",
                kraken_tick_size=item["tickSize"],
                kraken_contract_size=item["contractSize"],
                kraken_isin=item.get("isin"),
            ))
    candidates.sort(key=lambda candidate: candidate.underlying)
    return Audit(
        generated_at=datetime.now(UTC).isoformat(),
        kraken_active_instrument_count=len(active),
        hip3_market_count=len(hip_symbols),
        candidates=candidates,
        conclusion=(
            "Candidates share a stock ticker and USD quote, but remain hedge candidates—not "
            "proven arbitrage pairs—until both product specifications confirm the same "
            "underlying, corporate-action treatment, and price-source methodology."
        ),
        data_requirement=(
            "Use synchronized historical BBO/L2 data plus fees, funding, latency, and fill "
            "assumptions. One-minute OHLC is not executable-arbitrage data."
        ),
    )


if __name__ == "__main__":
    try:
        print(json.dumps(asdict(run()), indent=2, sort_keys=True))
    except Exception as error:
        print(f"audit failed: {error}", file=sys.stderr)
        sys.exit(1)
