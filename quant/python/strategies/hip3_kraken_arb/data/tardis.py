"""Cached public Tardis book_ticker / trades loader (research samples).

Same first-of-month public files used by lab/rwa. Exchange timestamps only.
Not receipt-time, not a certified fill tape.
"""

from __future__ import annotations

import csv
import gzip
import io
import urllib.request
from dataclasses import dataclass
from datetime import date
from pathlib import Path

KRAKEN_EXCHANGE = "cryptofacilities"
HIP3_EXCHANGE = "hyperliquid"
SAMPLE_DATES = (date(2026, 4, 1), date(2026, 5, 1), date(2026, 6, 1), date(2026, 7, 1))

DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "research" / "cache" / "tardis"


@dataclass(frozen=True)
class Quote:
    time_us: int
    bid: float
    ask: float
    bid_size: float
    ask_size: float

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)


@dataclass(frozen=True)
class Trade:
    time_us: int
    side: str
    price: float
    amount: float


def dataset_url(exchange: str, channel: str, symbol: str, day: date) -> str:
    return (
        f"https://datasets.tardis.dev/v1/{exchange}/{channel}/"
        f"{day:%Y}/{day:%m}/{day:%d}/{symbol}.csv.gz"
    )


def _cache_path(cache_dir: Path, exchange: str, channel: str, symbol: str, day: date) -> Path:
    safe = symbol.replace(":", "_")
    return cache_dir / exchange / channel / f"{day:%Y-%m-%d}" / f"{safe}.csv.gz"


def fetch_gzip(url: str, dest: Path, *, timeout: float = 90.0) -> bytes:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest.read_bytes()
    req = urllib.request.Request(url, headers={"User-Agent": "hip3-kraken-arb/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = resp.read()
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(payload)
    tmp.replace(dest)
    return payload


def read_rows(
    exchange: str,
    channel: str,
    symbol: str,
    day: date,
    *,
    cache_dir: Path | None = None,
    timeout: float = 90.0,
) -> list[dict[str, str]]:
    cache = cache_dir or DEFAULT_CACHE
    dest = _cache_path(cache, exchange, channel, symbol, day)
    try:
        payload = fetch_gzip(dataset_url(exchange, channel, symbol, day), dest, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 — research loader, caller handles empty
        raise RuntimeError(f"tardis fetch failed {exchange} {channel} {symbol} {day}: {exc}") from exc
    text = gzip.decompress(payload).decode()
    return list(csv.DictReader(io.StringIO(text)))


def read_quotes(
    exchange: str,
    symbol: str,
    day: date,
    *,
    cache_dir: Path | None = None,
) -> list[Quote]:
    rows = read_rows(exchange, "book_ticker", symbol, day, cache_dir=cache_dir)
    out: list[Quote] = []
    for row in rows:
        try:
            bid = float(row["bid_price"])
            ask = float(row["ask_price"])
            bs = float(row["bid_amount"])
            az = float(row["ask_amount"])
            if bid <= 0 or ask <= 0 or bs <= 0 or az <= 0:
                continue
            out.append(
                Quote(
                    time_us=int(row["timestamp"]),
                    bid=bid,
                    ask=ask,
                    bid_size=bs,
                    ask_size=az,
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return out


def read_trades(
    exchange: str,
    symbol: str,
    day: date,
    *,
    cache_dir: Path | None = None,
) -> list[Trade]:
    rows = read_rows(exchange, "trades", symbol, day, cache_dir=cache_dir)
    out: list[Trade] = []
    for row in rows:
        try:
            out.append(
                Trade(
                    time_us=int(row["timestamp"]),
                    side=str(row.get("side") or "").lower(),
                    price=float(row["price"]),
                    amount=float(row["amount"]),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return out


def load_pair_day(
    underlying: str,
    day: date,
    *,
    cache_dir: Path | None = None,
) -> dict[str, object]:
    from hip3_kraken_arb.strategy.instruments import pair_from_underlying

    pair = pair_from_underlying(underlying)
    kq = read_quotes(KRAKEN_EXCHANGE, pair.kraken_symbol, day, cache_dir=cache_dir)
    hq = read_quotes(HIP3_EXCHANGE, pair.hip3_symbol, day, cache_dir=cache_dir)
    try:
        kt = read_trades(KRAKEN_EXCHANGE, pair.kraken_symbol, day, cache_dir=cache_dir)
    except RuntimeError:
        kt = []
    try:
        ht = read_trades(HIP3_EXCHANGE, pair.hip3_symbol, day, cache_dir=cache_dir)
    except RuntimeError:
        ht = []
    return {
        "pair": pair,
        "day": day,
        "kraken_quotes": kq,
        "hip3_quotes": hq,
        "kraken_trades": kt,
        "hip3_trades": ht,
        "source": "tardis_public_first_of_month",
    }
