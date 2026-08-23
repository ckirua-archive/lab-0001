"""Public Kraken Futures instrument discovery (PF_ linear perps)."""

from __future__ import annotations

import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

INSTRUMENTS_URL = "https://futures.kraken.com/derivatives/api/v3/instruments"
TICKERS_URL = "https://futures.kraken.com/derivatives/api/v3/tickers"

# Spot research majors → PF_ linear multi-collateral (EU / Spain path).
RESEARCH_PF_SYMBOLS: tuple[str, ...] = (
    "PF_XBTUSD",
    "PF_ETHUSD",
    "PF_SOLUSD",
    "PF_XRPUSD",
    "PF_ADAUSD",
    "PF_LINKUSD",
    "PF_HYPEUSD",
)

# Prior live / first-pass research set (6 majors, no HYPE).
PRIOR_RESEARCH_PF: tuple[str, ...] = (
    "PF_XBTUSD",
    "PF_ETHUSD",
    "PF_SOLUSD",
    "PF_XRPUSD",
    "PF_ADAUSD",
    "PF_LINKUSD",
)

# Spot zip pair used for aggressor-flow / profile proxy when PF_ ticks unavailable.
PF_TO_SPOT: dict[str, str] = {
    "PF_XBTUSD": "XBTUSD",
    "PF_ETHUSD": "ETHUSD",
    "PF_SOLUSD": "SOLUSD",
    "PF_XRPUSD": "XRPUSD",
    "PF_ADAUSD": "ADAUSD",
    "PF_LINKUSD": "LINKUSD",
    "PF_HYPEUSD": "HYPEUSD",
    "PF_DOGEUSD": "XDGUSD",  # Kraken spot ticker is XDG, not DOGE
    "PF_SUIUSD": "SUIUSD",
    "PF_AVAXUSD": "AVAXUSD",
    "PF_NEARUSD": "NEARUSD",
    "PF_UNIUSD": "UNIUSD",
    "PF_LTCUSD": "LTCUSD",
    "PF_DOTUSD": "DOTUSD",
    "PF_BCHUSD": "BCHUSD",
    "PF_ATOMUSD": "ATOMUSD",
    "PF_FILUSD": "FILUSD",
    "PF_XLMUSD": "XLMUSD",
    "PF_AAVEUSD": "AAVEUSD",
    "PF_PEPEUSD": "PEPEUSD",
    "PF_WIFUSD": "WIFUSD",
    "PF_ARBUSD": "ARBUSD",
    "PF_OPUSD": "OPUSD",
    "PF_APTUSD": "APTUSD",
    "PF_INJUSD": "INJUSD",
    "PF_TAOUSD": "TAOUSD",
    "PF_ONDOUSD": "ONDOUSD",
    "PF_ENAUSD": "ENAUSD",
    "PF_RENDERUSD": "RENDERUSD",
    "PF_TRXUSD": "TRXUSD",
    "PF_SHIBUSD": "SHIBUSD",
    "PF_ETCUSD": "ETCUSD",
    "PF_ICPUSD": "ICPUSD",
    "PF_SEIUSD": "SEIUSD",
    "PF_TIAUSD": "TIAUSD",
    "PF_BNBUSD": "BNBUSD",
    "PF_CRVUSD": "CRVUSD",
    "PF_FETUSD": "FETUSD",
    "PF_BONKUSD": "BONKUSD",
    "PF_ZECUSD": "ZECUSD",
}

# Non-crypto / unsuitable for stink spot-proxy research.
_SKIP_BASE_PREFIXES: tuple[str, ...] = (
    "XAU",
    "XAG",
    "XAUT",
    "PAXG",
    "SPCXX",
    "WTIOIL",
    "EUR",
    "GBP",
    "CHF",
    "USDT",
    "USDC",
)
# Equity / stock token suffixes on Kraken PF_ (TSLAX, NVDAX, …).
_SKIP_EQUITY_SUFFIX = "X"


@dataclass(frozen=True, slots=True)
class PfInstrument:
    symbol: str
    tradeable: bool
    tick_size: float
    contract_size: float
    funding_rate_coefficient: float
    isin: str | None
    category: str | None
    initial_margin: float | None  # retail tier-0
    maintenance_margin: float | None
    trade_precision: int | None = None

    @property
    def max_leverage_tier0(self) -> float | None:
        if self.initial_margin is None or self.initial_margin <= 0:
            return None
        return 1.0 / float(self.initial_margin)

    @property
    def min_qty(self) -> float:
        prec = 0 if self.trade_precision is None else int(self.trade_precision)
        if prec >= 0:
            return 10.0 ** (-prec) if prec > 0 else 1.0
        # Negative precision → lot size 10^(-prec)
        return 10.0 ** (-prec)


def _get_json(url: str, *, timeout: float = 45.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "stink-quoter-futures-research/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def list_pf_instruments(*, tradeable_only: bool = True) -> list[PfInstrument]:
    """Fetch ``PF_*`` instruments from the public Futures API."""
    data = _get_json(INSTRUMENTS_URL)
    out: list[PfInstrument] = []
    for raw in data.get("instruments", []):
        sym = str(raw.get("symbol", ""))
        if not sym.startswith("PF_"):
            continue
        tradeable = bool(raw.get("tradeable", False))
        if tradeable_only and not tradeable:
            continue
        retail = raw.get("retailMarginLevels") or raw.get("marginLevels") or []
        im = mm = None
        if retail:
            im = float(retail[0].get("initialMargin"))
            mm = float(retail[0].get("maintenanceMargin"))
        prec = raw.get("contractValueTradePrecision")
        out.append(
            PfInstrument(
                symbol=sym,
                tradeable=tradeable,
                tick_size=float(raw.get("tickSize") or 0.0),
                contract_size=float(raw.get("contractSize") or 1.0),
                funding_rate_coefficient=float(raw.get("fundingRateCoefficient") or 0.0),
                isin=raw.get("isin"),
                category=raw.get("category"),
                initial_margin=im,
                maintenance_margin=mm,
                trade_precision=int(prec) if prec is not None else None,
            )
        )
    out.sort(key=lambda x: x.symbol)
    return out


def pf_base(symbol: str) -> str:
    """``PF_SOLUSD`` → ``SOL``."""
    s = symbol.upper()
    if s.startswith("PF_") and s.endswith("USD"):
        return s[3:-3]
    return s


def default_spot_proxy(symbol: str) -> str | None:
    """Map PF_ symbol to spot zip pair name (CSV stem)."""
    if symbol in PF_TO_SPOT:
        return PF_TO_SPOT[symbol]
    base = pf_base(symbol)
    if not base:
        return None
    if base == "DOGE":
        return "XDGUSD"
    if base == "XBT" or base == "BTC":
        return "XBTUSD"
    return f"{base}USD"


def _is_non_crypto_base(base: str) -> bool:
    b = base.upper()
    if any(b == p or b.startswith(p) for p in _SKIP_BASE_PREFIXES):
        return True
    # Stock tokens: TSLAX, NVDAX, GOOGLX, OPENAIX, …
    if len(b) >= 4 and b.endswith(_SKIP_EQUITY_SUFFIX) and b[:-1].isalpha():
        # Keep ordinary tickers ending in X that are crypto (e.g. none common).
        # Heuristic: equity products on Kraken use …X suffix with 3+ letter root.
        if b.endswith("X") and not b.endswith("NX"):  # keep INX? rare
            # Explicit allowlist of crypto that end with X is empty; skip *X stock tokens.
            if b in {"INJ", "CRV", "FET"}:
                return False
            # SPCXX already caught; typical equity: TSLAX, NVDAX, MSTRX, HOODX, …
            if b.endswith("X") and len(b) >= 5:
                return True
    return False


def spot_zip_pairs(
    zip_path: Path | None = None,
) -> set[str]:
    """CSV stems available in the preferred 2026Q1 spot trade zip."""
    if zip_path is None:
        root = Path.home() / ".data" / "kraken-historical" / "zips" / "trades"
        cands = sorted(root.glob("2026Q1*.zip"))
        if not cands:
            return set()
        zip_path = cands[0]
    out: set[str] = set()
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            leaf = name.split("/")[-1]
            if leaf.lower().endswith(".csv"):
                out.add(leaf[:-4])
    return out


def discover_liquid_pf(
    *,
    min_vol24h_usd: float = 500_000.0,
    min_oi_usd: float = 400_000.0,
    max_min_notional_usd: float = 50.0,
    target_notional_usd: tuple[float, float] = (25.0, 50.0),
    spot_pairs: set[str] | None = None,
) -> dict[str, Any]:
    """Rank tradeable EU ``PF_`` perps for ~$25–50 research notionals.

    Returns ``included`` / ``skipped`` rows with reasons. Does not download OHLC.
    """
    del target_notional_usd  # documented intent only; sizing uses max_notional elsewhere
    instruments = {i.symbol: i for i in list_pf_instruments(tradeable_only=False)}
    tickers = {
        t.get("symbol"): t
        for t in _get_json(TICKERS_URL).get("tickers", [])
        if str(t.get("symbol", "")).startswith("PF_")
    }
    if spot_pairs is None:
        spot_pairs = spot_zip_pairs()

    included: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for sym, inst in sorted(instruments.items()):
        base = pf_base(sym)
        proxy = default_spot_proxy(sym)
        tix = tickers.get(sym, {})
        last = float(tix.get("last") or tix.get("markPrice") or 0.0)
        vol_base = float(tix.get("vol24h") or 0.0)
        oi_base = float(tix.get("openInterest") or 0.0)
        vol_usd = vol_base * last if last else 0.0
        oi_usd = oi_base * last if last else 0.0
        min_qty = inst.min_qty
        min_notional = min_qty * last if last else float("inf")

        row: dict[str, Any] = {
            "symbol": sym,
            "base": base,
            "spot_proxy": proxy,
            "tradeable": inst.tradeable,
            "last": last or None,
            "vol24h_usd": vol_usd,
            "oi_usd": oi_usd,
            "min_qty": min_qty,
            "min_notional_usd": min_notional if last else None,
            "max_lev_tier0": inst.max_leverage_tier0,
            "category": inst.category,
            "isin": inst.isin,
        }

        reasons: list[str] = []
        if not inst.tradeable:
            reasons.append("not_tradeable")
        if _is_non_crypto_base(base):
            reasons.append("non_crypto_or_tradfi")
        if proxy is None:
            reasons.append("no_spot_proxy_mapping")
        elif spot_pairs and proxy not in spot_pairs:
            reasons.append("no_spot_zip")
        if vol_usd < min_vol24h_usd:
            reasons.append(f"illiquid_vol24h<{min_vol24h_usd:g}")
        if oi_usd < min_oi_usd:
            reasons.append(f"thin_oi<{min_oi_usd:g}")
        if last and min_notional > max_min_notional_usd:
            reasons.append(f"min_notional>{max_min_notional_usd:g}")

        if reasons:
            row["skip_reasons"] = reasons
            skipped.append(row)
        else:
            # Ensure mapping registered for data loader
            if proxy and sym not in PF_TO_SPOT:
                PF_TO_SPOT[sym] = proxy
            row["skip_reasons"] = []
            included.append(row)

    included.sort(key=lambda r: -float(r.get("vol24h_usd") or 0.0))
    skipped.sort(key=lambda r: -float(r.get("vol24h_usd") or 0.0))
    return {
        "min_vol24h_usd": min_vol24h_usd,
        "min_oi_usd": min_oi_usd,
        "max_min_notional_usd": max_min_notional_usd,
        "n_spot_zip_pairs": len(spot_pairs or []),
        "included": included,
        "skipped": skipped,
        "included_symbols": tuple(r["symbol"] for r in included),
    }


def research_universe_status(
    symbols: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Status rows for the spot-comparable PF_ research set."""
    want = symbols or RESEARCH_PF_SYMBOLS
    by_sym = {i.symbol: i for i in list_pf_instruments(tradeable_only=False)}
    tickers = {
        t.get("symbol"): t
        for t in _get_json(TICKERS_URL).get("tickers", [])
        if str(t.get("symbol", "")).startswith("PF_")
    }
    rows: list[dict[str, Any]] = []
    for sym in want:
        inst = by_sym.get(sym)
        tix = tickers.get(sym, {})
        last = float(tix.get("last") or 0.0) or float(tix.get("markPrice") or 0.0)
        proxy = PF_TO_SPOT.get(sym) or default_spot_proxy(sym)
        min_notional = None
        if inst is not None and last:
            min_notional = inst.min_qty * last
        rows.append(
            {
                "symbol": sym,
                "spot_proxy": proxy,
                "listed": inst is not None,
                "tradeable": bool(inst.tradeable) if inst else False,
                "tick_size": inst.tick_size if inst else None,
                "isin": inst.isin if inst else None,
                "max_lev_tier0": inst.max_leverage_tier0 if inst else None,
                "min_notional_usd": min_notional,
                "last": tix.get("last"),
                "mark": tix.get("markPrice"),
                "vol24h": tix.get("vol24h"),
                "vol24h_usd": (float(tix.get("vol24h") or 0.0) * last) if last else None,
                "open_interest": tix.get("openInterest"),
                "funding_rate": tix.get("fundingRate"),
                "tag": tix.get("tag"),
            }
        )
    return rows
