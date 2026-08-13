#!/usr/bin/env python3
"""Research-only executable cash-and-carry study for Deribit BTC order books.

It reads `deribit_btc` through ClickHouse HTTP, aligns executable top-of-book
quotes into 10-second decision buckets, and simulates one fully hedged
spot/future position per eligible dated contract.  No exchange orders are sent.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import zipfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests

DATABASE = "deribit_btc"
BUCKET_MS = 10_000
ENTRY_ANNUALIZED = 0.12
EXIT_ANNUALIZED = 0.04
MAX_HOLD_HOURS = 24.0
# Conservative all-taker default: each leg crosses twice.  These are deliberately
# inputs, not claims about the current Deribit fee tier.
SPOT_FEE_BPS = 5.0
FUTURE_FEE_BPS = 5.0
SLIPPAGE_BPS_PER_LEG = 1.0

EXPIRY_RE = re.compile(r"(?:BTC|BTC_USDC)-(\d{1,2}[A-Z]{3}\d{2})$")
BINANCE_VISION_DAILY_TRADES = "https://data.binance.vision/data/spot/daily/trades/BTCUSDC/BTCUSDC-trades-{day}.zip"


@dataclass(frozen=True)
class Trade:
    future: str
    quote: str
    entry_ms: int
    exit_ms: int
    expiry_ms: int
    entry_basis_bps: float
    exit_basis_bps: float
    entry_annualized: float
    gross_return_bps: float
    costs_bps: float
    net_return_bps: float
    hold_hours: float
    exit_reason: str


def load_env() -> None:
    """Load missing variables from ~/.env without overwriting process settings."""
    path = Path.home() / ".env"
    if not path.is_file():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def ch(sql: str) -> list[dict[str, Any]]:
    load_env()
    host = os.environ["CLICKHOUSE_HOST"]
    response = requests.post(
        f"http://{host}:8123/",
        params={"query": f"{sql} FORMAT JSON"},
        auth=(os.environ.get("CLICKHOUSE_USER", "default"), os.environ.get("CLICKHOUSE_PASSWORD", "")),
        timeout=180,
    )
    response.raise_for_status()
    return response.json()["data"]

def load_binance_vision_btcusdc_trades(
    days: Iterable[str], *, cache_dir: Path = Path("basis/data/binance_vision")
) -> pd.DataFrame:
    """Download/cache Binance Vision BTCUSDC daily trade archives.

    Binance Vision timestamps are microseconds. The source is a trade tape, not
    a BBO feed, so the derived value below is a fair-price proxy, never an
    executable Binance bid or ask.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    columns = ("trade_id", "price", "quantity", "quote_quantity", "time_us", "is_buyer_maker", "is_best_match")
    for day in days:
        path = cache_dir / f"BTCUSDC-trades-{day}.zip"
        if not path.exists():
            response = requests.get(BINANCE_VISION_DAILY_TRADES.format(day=day), timeout=180)
            if response.status_code == 404:
                continue  # Current UTC daily archive is commonly not published yet.
            response.raise_for_status()
            path.write_bytes(response.content)
        with zipfile.ZipFile(path) as archive:
            with archive.open(archive.namelist()[0]) as source:
                frame = pd.read_csv(source, header=None, names=columns)
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=columns)
    trades = pd.concat(frames, ignore_index=True)
    for column in ("price", "quantity", "quote_quantity", "time_us"):
        trades[column] = pd.to_numeric(trades[column], errors="raise")
    return trades.sort_values("time_us", kind="stable").reset_index(drop=True)


def binance_trade_fair_price(trades: pd.DataFrame, *, window_seconds: int = 5) -> pd.DataFrame:
    """Build backward-looking VWAP and aggressive-flow features at one-second cadence."""
    if trades.empty:
        return pd.DataFrame(columns=("ts_ms", "binance_vwap", "last_trade_price", "binance_flow_imbalance"))
    second = (trades["time_us"] // 1_000_000).astype("int64")
    buyer_maker = trades["is_buyer_maker"].astype(str).str.lower().eq("true")
    # A buyer-maker trade means the aggressive party sold; invert it so positive
    # signed flow denotes buyer-initiated quantity.
    quantity = trades["quantity"].to_numpy()
    bars = (
        trades.assign(second=second, aggressive_buy_quantity=np.where(buyer_maker, 0.0, quantity),
                      aggressive_sell_quantity=np.where(buyer_maker, quantity, 0.0))
        .groupby("second", sort=True)
        .agg(quote_quantity=("quote_quantity", "sum"), quantity=("quantity", "sum"),
             aggressive_buy_quantity=("aggressive_buy_quantity", "sum"),
             aggressive_sell_quantity=("aggressive_sell_quantity", "sum"),
             last_trade_price=("price", "last"))
    )
    index = pd.RangeIndex(int(bars.index.min()), int(bars.index.max()) + 1)
    bars = bars.reindex(index, fill_value=0.0)
    rolling_quote = bars["quote_quantity"].rolling(window_seconds, min_periods=1).sum()
    rolling_quantity = bars["quantity"].rolling(window_seconds, min_periods=1).sum()
    rolling_buy = bars["aggressive_buy_quantity"].rolling(window_seconds, min_periods=1).sum()
    rolling_sell = bars["aggressive_sell_quantity"].rolling(window_seconds, min_periods=1).sum()
    fair = pd.DataFrame({"ts_ms": bars.index.to_numpy(dtype="int64") * 1000,
                         "binance_vwap": rolling_quote / rolling_quantity,
                         "last_trade_price": bars["last_trade_price"].replace(0.0, np.nan).ffill().to_numpy(),
                         "binance_flow_imbalance": (rolling_buy - rolling_sell) / (rolling_buy + rolling_sell)})
    return fair.replace([np.inf, -np.inf], np.nan).dropna(subset=["binance_vwap"])


def attach_binance_fair_price(decision_times_ms: pd.Series, fair_price: pd.DataFrame, *, max_age_ms: int = 2_000) -> pd.DataFrame:
    """As-of join only a recent, already-observed Binance fair-price proxy."""
    decisions = pd.DataFrame({"ts_ms": pd.Series(decision_times_ms).drop_duplicates().sort_values()})
    return pd.merge_asof(decisions, fair_price.sort_values("ts_ms"), on="ts_ms", direction="backward", tolerance=max_age_ms)


def expiry_ms(instrument_key: str) -> int | None:
    """Return UTC 08:00 expiry for a dated Deribit BTC future; exclude perpetuals."""
    match = EXPIRY_RE.search(instrument_key.removeprefix("future:"))
    if not match:
        return None
    return int(datetime.strptime(match.group(1), "%d%b%y").replace(tzinfo=UTC, hour=8).timestamp() * 1000)


def fetch_quotes(bucket_ms: int = BUCKET_MS) -> pd.DataFrame:
    """Get the last executable level per instrument per decision bucket.

    The database may contain multiple same-bucket updates. argMax by receive time
    prevents look-ahead; a decision uses only the final update in its bucket.
    """
    sql = f"""
    WITH {bucket_ms} AS bucket_ms
    SELECT
        intDiv(received_at_ms, bucket_ms) * bucket_ms AS ts_ms,
        instrument_key,
        argMax(JSONExtractString(JSONExtractArrayRaw(bids_json)[1], 'price'), received_at_ms) AS bid,
        argMax(JSONExtractString(JSONExtractArrayRaw(asks_json)[1], 'price'), received_at_ms) AS ask
    FROM {DATABASE}.book_snapshots
    WHERE instrument_key LIKE 'spot:BTC_%' OR instrument_key LIKE 'future:BTC%'
    GROUP BY ts_ms, instrument_key
    HAVING toFloat64OrZero(bid) > 0 AND toFloat64OrZero(ask) > 0
    ORDER BY ts_ms, instrument_key
    """
    frame = pd.DataFrame(ch(sql))
    if frame.empty:
        raise RuntimeError("No executable BTC book quotes returned")
    frame["bid"] = pd.to_numeric(frame["bid"])
    frame["ask"] = pd.to_numeric(frame["ask"])
    return frame


def eligible_pairs(quotes: pd.DataFrame) -> list[tuple[str, str, str, int]]:
    """Map each USDC dated future to BTC_USDC spot. Other quotes are reported,
    but not traded because a BTC/USD, BTC/USDT, or BTC/USDE cash/collateral model
    must be explicit before it can be safely simulated.
    """
    keys = set(quotes.instrument_key)
    pairs: list[tuple[str, str, str, int]] = []
    for future in sorted(key for key in keys if key.startswith("future:BTC_USDC-")):
        expiry = expiry_ms(future)
        if expiry is not None and "spot:BTC_USDC" in keys:
            pairs.append((future, "spot:BTC_USDC", "USDC", expiry))
    return pairs


def simulate_pair(
    quotes: pd.DataFrame,
    future: str,
    spot: str,
    quote: str,
    expiry: int,
    entry_annualized: float = ENTRY_ANNUALIZED,
    exit_annualized: float = EXIT_ANNUALIZED,
    max_hold_hours: float = MAX_HOLD_HOURS,
    spot_fee_bps: float = SPOT_FEE_BPS,
    future_fee_bps: float = FUTURE_FEE_BPS,
    slippage_bps_per_leg: float = SLIPPAGE_BPS_PER_LEG,
) -> list[Trade]:
    """All-taker cash-and-carry simulation with executable bid/ask accounting.

    Entry: buy one BTC spot at ask and short one BTC-equivalent dated future at bid.
    Exit: sell spot at bid and buy back the future at ask. PnL is normalized by
    entry spot notional, so it is comparable across expiries and BTC price levels.
    """
    leg = quotes[quotes.instrument_key.isin((future, spot))]
    wide = leg.pivot(index="ts_ms", columns="instrument_key", values=["bid", "ask"]).dropna()
    if wide.empty:
        return []
    wide.columns = [f"{field}_{key}" for field, key in wide.columns]
    fb, fa = f"bid_{future}", f"ask_{future}"
    sb, sa = f"bid_{spot}", f"ask_{spot}"
    rows = wide.reset_index().sort_values("ts_ms")
    fee_and_slippage = 2 * (spot_fee_bps + future_fee_bps + 2 * slippage_bps_per_leg)
    open_trade: tuple[int, float, float, float, float] | None = None
    result: list[Trade] = []
    for row in rows[["ts_ms", fb, fa, sb, sa]].to_dict("records"):
        ts = int(row["ts_ms"])
        if ts >= expiry:
            break
        days_left = (expiry - ts) / 86_400_000
        if days_left <= 0:
            continue
        f_bid, f_ask, s_bid, s_ask = (float(row[x]) for x in (fb, fa, sb, sa))
        entry_basis = f_bid / s_ask - 1
        exit_basis = f_ask / s_bid - 1
        annualized = entry_basis * 365 / days_left
        if open_trade is None:
            # Require locked gross carry to exceed all crossing costs plus no opaque
            # future funding assumption. Cash carry realizes its basis at expiry.
            if annualized >= entry_annualized and entry_basis * 10_000 > fee_and_slippage:
                open_trade = (ts, f_bid, s_ask, entry_basis, annualized)
            continue
        entry_ts, entry_f_bid, entry_s_ask, entry_basis, entry_ann = open_trade
        hold_hours = (ts - entry_ts) / 3_600_000
        exit_ann = exit_basis * 365 / days_left
        reason = ""
        if exit_ann <= exit_annualized:
            reason = "basis_compressed"
        elif hold_hours >= max_hold_hours:
            reason = "max_hold"
        if reason:
            # short future pnl + long spot pnl, divided by entry cash deployed.
            gross = ((entry_f_bid - f_ask) + (s_bid - entry_s_ask)) / entry_s_ask * 10_000
            result.append(Trade(future, quote, entry_ts, ts, expiry, entry_basis * 10_000,
                                exit_basis * 10_000, entry_ann, gross, fee_and_slippage,
                                gross - fee_and_slippage, hold_hours, reason))
            open_trade = None
    return result


def basis_diagnostics(quotes: pd.DataFrame, pairs: list[tuple[str, str, str, int]]) -> list[dict[str, Any]]:
    """Distribution of the *executable* entry basis before any strategy choice."""
    output: list[dict[str, Any]] = []
    for future, spot, quote, expiry in pairs:
        legs = quotes[quotes.instrument_key.isin((future, spot))]
        wide = legs.pivot(index="ts_ms", columns="instrument_key", values=["bid", "ask"]).dropna()
        if wide.empty:
            continue
        entry_bps = (wide[("bid", future)] / wide[("ask", spot)] - 1) * 10_000
        ts = wide.index.to_numpy(dtype=np.int64)
        annualized = entry_bps.to_numpy() / 10_000 * 365 / ((expiry - ts) / 86_400_000)
        output.append({
            "future": future,
            "quote": quote,
            "observations": int(len(entry_bps)),
            "entry_basis_bps": {name: float(entry_bps.quantile(q)) for name, q in (("p01", .01), ("p50", .5), ("p99", .99), ("max", 1.0))},
            "annualized_entry": {name: float(np.quantile(annualized, q)) for name, q in (("p01", .01), ("p50", .5), ("p99", .99), ("max", 1.0))},
        })
    return output


def summarize(quotes: pd.DataFrame, trades: list[Trade]) -> dict[str, Any]:
    pairs = eligible_pairs(quotes)
    coverage = []
    for key, group in quotes.groupby("instrument_key"):
        coverage.append({"instrument": key, "snapshots": int(len(group)), "first_ms": int(group.ts_ms.min()), "last_ms": int(group.ts_ms.max())})
    trade_rows = [asdict(t) for t in trades]
    net = np.array([t.net_return_bps for t in trades], dtype=float)
    return {
        "method": {"bucket_seconds": BUCKET_MS / 1000, "entry_annualized": ENTRY_ANNUALIZED, "exit_annualized": EXIT_ANNUALIZED, "max_hold_hours": MAX_HOLD_HOURS, "costs": {"spot_fee_bps": SPOT_FEE_BPS, "future_fee_bps": FUTURE_FEE_BPS, "slippage_bps_per_leg": SLIPPAGE_BPS_PER_LEG}},
        "universe": {"instruments_observed": sorted(quotes.instrument_key.unique()), "deployable_pairs": [{"future": f, "spot": s, "quote": q, "expiry_ms": e} for f, s, q, e in pairs], "excluded": "Non-USDC futures and perpetuals are diagnostic only: quote/collateral conversion or funding forecasts are not modeled."},
        "coverage": coverage,
        "basis_diagnostics": basis_diagnostics(quotes, pairs),
        "trades": trade_rows,
        "summary": {"trades": len(trades), "wins": int((net > 0).sum()), "net_return_bps_sum": float(net.sum()) if len(net) else 0.0, "net_return_bps_mean": float(net.mean()) if len(net) else 0.0, "net_return_bps_median": float(np.median(net)) if len(net) else 0.0},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("basis/out/deribit_btc_basis_study.json"))
    args = parser.parse_args()
    quotes = fetch_quotes()
    trades = [trade for pair in eligible_pairs(quotes) for trade in simulate_pair(quotes, *pair)]
    report = summarize(quotes, trades)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
