"""Public REST audit + snapshot (no auth, no OE).

Kraken Futures instruments/tickers + Hyperliquid HIP-3 metaAndAssetCtxs.
"""

from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from hip3_kraken_arb.strategy.instruments import (
    HIP3_DEX,
    InstrumentPair,
    pair_from_underlying,
    parse_kraken_underlying,
)

KRAKEN_FUTURES = "https://futures.kraken.com/derivatives/api/v3/instruments"
KRAKEN_TICKERS = "https://futures.kraken.com/derivatives/api/v3/tickers"
HYPERLIQUID = "https://api.hyperliquid.xyz/info"
UA = "hip3-kraken-arb/0.1"


def _get_json(url: str, payload: dict[str, Any] | None = None, *, timeout: float = 20.0) -> Any:
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": UA} if body else {"User-Agent": UA},
        method="POST" if body else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


@dataclass(frozen=True)
class LiveSnapshot:
    generated_at: str
    kraken_active: int
    hip3_markets: int
    pairs: list[InstrumentPair]
    quotes: list[dict[str, Any]]
    conclusion: str
    data_gaps: list[str]


def discover_pairs(*, dex: str = HIP3_DEX) -> list[InstrumentPair]:
    with ThreadPoolExecutor(max_workers=2) as pool:
        kf = pool.submit(_get_json, KRAKEN_FUTURES)
        hf = pool.submit(_get_json, HYPERLIQUID, {"type": "metaAndAssetCtxs", "dex": dex})
        kraken = kf.result()
        hip_meta, _ctx = hf.result()
    hip_symbols = {m["name"].split(":", 1)[-1].upper() for m in hip_meta.get("universe") or []}
    out: list[InstrumentPair] = []
    for item in kraken.get("instruments") or []:
        if item.get("tradeable") is False or item.get("isExpired"):
            continue
        und = parse_kraken_underlying(str(item.get("symbol") or ""))
        if not und:
            # documented AAPLx base suffix (rwa/market_audit.py)
            base = str(item.get("base") or "")
            if base.endswith("x") and len(base) > 1:
                und = base[:-1].upper()
        if und and und in hip_symbols:
            out.append(
                InstrumentPair(
                    underlying=und,
                    kraken_symbol=str(item["symbol"]),
                    hip3_symbol=f"{dex}:{und}",
                    kraken_tick_size=float(item.get("tickSize") or 0.01),
                    kraken_contract_size=float(item.get("contractSize") or 1.0),
                    kraken_isin=item.get("isin"),
                    source="live",
                )
            )
    out.sort(key=lambda p: p.underlying)
    return out


def live_quotes(pairs: list[InstrumentPair], *, dex: str = HIP3_DEX) -> list[dict[str, Any]]:
    with ThreadPoolExecutor(max_workers=2) as pool:
        tf = pool.submit(_get_json, KRAKEN_TICKERS)
        hf = pool.submit(_get_json, HYPERLIQUID, {"type": "metaAndAssetCtxs", "dex": dex})
        tickers = tf.result()
        hip_meta, hip_ctx = hf.result()
    k_by = {str(t.get("symbol")): t for t in (tickers.get("tickers") or [])}
    names = [m.get("name", "").split(":", 1)[-1].upper() for m in (hip_meta.get("universe") or [])]
    ctx_by = {n: c for n, c in zip(names, hip_ctx or [])}
    rows: list[dict[str, Any]] = []
    for p in pairs:
        kt = k_by.get(p.kraken_symbol) or {}
        hc = ctx_by.get(p.underlying) or {}
        k_bid = float(kt.get("bid") or 0.0)
        k_ask = float(kt.get("ask") or 0.0)
        k_mid = 0.5 * (k_bid + k_ask) if k_bid > 0 and k_ask > 0 else float(kt.get("markPrice") or 0.0)
        h_mid = float(hc.get("midPx") or hc.get("markPx") or 0.0)
        k_fund = kt.get("fundingRate")
        h_fund = hc.get("funding")
        basis = None
        if k_mid > 0 and h_mid > 0:
            basis = 10_000.0 * (h_mid / k_mid - 1.0)
        fund_spread = None
        try:
            if k_fund is not None and h_fund is not None:
                fund_spread = 10_000.0 * (float(h_fund) - float(k_fund))
        except (TypeError, ValueError):
            fund_spread = None
        rows.append(
            {
                "underlying": p.underlying,
                "kraken_symbol": p.kraken_symbol,
                "hip3_symbol": p.hip3_symbol,
                "kraken_bid": k_bid,
                "kraken_ask": k_ask,
                "kraken_mid": k_mid,
                "hip3_mid": h_mid,
                "basis_bps": basis,
                "kraken_funding": None if k_fund is None else float(k_fund),
                "hip3_funding": None if h_fund is None else float(h_fund),
                "funding_spread_bps": fund_spread,
                "kraken_open_interest": kt.get("openInterest"),
                "hip3_open_interest": hc.get("openInterest"),
            }
        )
    return rows


def snapshot(*, dex: str = HIP3_DEX, fallback: bool = True) -> LiveSnapshot:
    gaps: list[str] = []
    try:
        pairs = discover_pairs(dex=dex)
    except Exception as exc:  # noqa: BLE001
        gaps.append(f"live_discover_failed: {exc}")
        pairs = []
        if fallback:
            from hip3_kraken_arb.strategy.instruments import DEFAULT_STATIC_PAIRS

            pairs = [pair_from_underlying(p.underlying) for p in DEFAULT_STATIC_PAIRS]
            gaps.append("using_static_fallback_pairs")
    quotes: list[dict[str, Any]] = []
    try:
        quotes = live_quotes(pairs, dex=dex)
    except Exception as exc:  # noqa: BLE001
        gaps.append(f"live_quotes_failed: {exc}")
    k_n = len({p.kraken_symbol for p in pairs})
    h_n = len({p.hip3_symbol for p in pairs})
    return LiveSnapshot(
        generated_at=datetime.now(UTC).isoformat(),
        kraken_active=k_n,
        hip3_markets=h_n,
        pairs=pairs,
        quotes=quotes,
        conclusion=(
            "Shared tickers are hedge candidates, not proven arbitrage pairs, "
            "until funding, index, corporate actions, hours, and halts match."
        ),
        data_gaps=gaps,
    )
