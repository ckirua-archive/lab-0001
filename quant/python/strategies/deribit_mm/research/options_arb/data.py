"""Data loaders: Deribit public REST + ClickHouse futures/DVOL (read-only).

ClickHouse ``deribit_btc`` currently has **no** option books/trades — only
futures, spot, indexes, and DVOL. Options come from public REST snapshots and
optional historical option trades.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .fees import FeeSchedule

ENV_PATH = Path.home() / ".env"
DERIBIT_REST = "https://www.deribit.com/api/v2/public"
DEFAULT_SNAP_DIR = Path("/home/dev/dev/lab/quant/python/strategies/deribit_mm/research/out/options_arb_snapshots")


def load_env(path: Path = ENV_PATH) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip().strip('"').strip("'")
    return out


def rest_get(method: str, params: dict[str, Any] | None = None, *, timeout: float = 60.0) -> Any:
    qs = urllib.parse.urlencode({k: v for k, v in (params or {}).items() if v is not None})
    url = f"{DERIBIT_REST}/{method}"
    if qs:
        url = f"{url}?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "deribit-options-arb-research/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if "error" in payload and payload["error"]:
        raise RuntimeError(f"Deribit error on {method}: {payload['error']}")
    return payload.get("result")


@dataclass(frozen=True)
class Quote:
    instrument: str
    bid: float | None
    ask: float | None
    mid: float | None
    mark: float | None
    bid_size: float | None = None
    ask_size: float | None = None
    mark_iv: float | None = None
    underlying: float | None = None
    underlying_index: str | None = None
    open_interest: float | None = None
    volume: float | None = None
    ts_ms: int | None = None

    @property
    def crossed(self) -> bool:
        if self.bid is None or self.ask is None:
            return False
        return self.bid > self.ask

    @property
    def two_sided(self) -> bool:
        return (
            self.bid is not None
            and self.ask is not None
            and self.bid > 0
            and self.ask > 0
            and self.bid <= self.ask
        )

    def touch(self, side: str) -> float | None:
        """Price to hit for aggressive (taker) fill: buy→ask, sell→bid."""
        if side == "buy":
            return self.ask
        if side == "sell":
            return self.bid
        raise ValueError(side)

    def maker_touch(self, side: str) -> float | None:
        """Passive join: buy→bid, sell→ask."""
        if side == "buy":
            return self.bid
        if side == "sell":
            return self.ask
        raise ValueError(side)


@dataclass(frozen=True)
class OptionMeta:
    name: str
    expiry_ms: int
    strike: float
    option_type: str  # 'C' or 'P'
    settlement_period: str | None = None


@dataclass
class ChainSnapshot:
    ts_ms: int
    index_price: float
    options: dict[str, Quote] = field(default_factory=dict)
    futures: dict[str, Quote] = field(default_factory=dict)
    meta: dict[str, OptionMeta] = field(default_factory=dict)
    dvol: float | None = None
    source: str = "deribit_rest"
    window_i: int | None = None

    def expiry_groups(self) -> dict[int, list[OptionMeta]]:
        out: dict[int, list[OptionMeta]] = {}
        for m in self.meta.values():
            out.setdefault(m.expiry_ms, []).append(m)
        return out


def _f(x: Any) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if v != v:  # NaN
        return None
    return v


def parse_option_name(name: str) -> OptionMeta | None:
    # BTC-25SEP26-70000-C
    parts = name.split("-")
    if len(parts) < 4:
        return None
    typ = parts[-1]
    if typ not in ("C", "P"):
        return None
    try:
        strike = float(parts[-2])
    except ValueError:
        return None
    # expiry token is parts[1] for BTC-DDMMMYY-...
    return OptionMeta(name=name, expiry_ms=0, strike=strike, option_type=typ)


def fetch_instruments(currency: str = "BTC") -> dict[str, OptionMeta]:
    rows = rest_get("get_instruments", {"currency": currency, "kind": "option", "expired": "false"})
    out: dict[str, OptionMeta] = {}
    for r in rows or []:
        name = r["instrument_name"]
        out[name] = OptionMeta(
            name=name,
            expiry_ms=int(r["expiration_timestamp"]),
            strike=float(r["strike"]),
            option_type="C" if r.get("option_type") == "call" else "P",
            settlement_period=r.get("settlement_period"),
        )
    return out


def _summary_to_quote(row: dict[str, Any], ts_ms: int) -> Quote:
    bid = _f(row.get("bid_price"))
    ask = _f(row.get("ask_price"))
    mid = _f(row.get("mid_price"))
    if mid is None and bid is not None and ask is not None:
        mid = 0.5 * (bid + ask)
    return Quote(
        instrument=str(row["instrument_name"]),
        bid=bid,
        ask=ask,
        mid=mid,
        mark=_f(row.get("mark_price")),
        mark_iv=_f(row.get("mark_iv")),
        underlying=_f(row.get("underlying_price")),
        underlying_index=row.get("underlying_index"),
        open_interest=_f(row.get("open_interest")),
        volume=_f(row.get("volume")),
        ts_ms=ts_ms,
    )


def fetch_live_snapshot(
    *,
    currency: str = "BTC",
    meta: dict[str, OptionMeta] | None = None,
    include_order_book_top: int = 0,
    window_i: int | None = None,
) -> ChainSnapshot:
    ts_ms = int(time.time() * 1000)
    if meta is None:
        meta = fetch_instruments(currency)
    opt_sum = rest_get("get_book_summary_by_currency", {"currency": currency, "kind": "option"})
    fut_sum = rest_get("get_book_summary_by_currency", {"currency": currency, "kind": "future"})
    index = rest_get("get_index_price", {"index_name": f"{currency.lower()}_usd"})
    index_px = float(index["index_price"])
    options = {_summary_to_quote(r, ts_ms).instrument: _summary_to_quote(r, ts_ms) for r in opt_sum or []}
    futures = {_summary_to_quote(r, ts_ms).instrument: _summary_to_quote(r, ts_ms) for r in fut_sum or []}

    # Enrich top-OI options with L1 sizes from order book when requested.
    if include_order_book_top > 0:
        ranked = sorted(
            options.values(),
            key=lambda q: (q.open_interest or 0.0),
            reverse=True,
        )[: include_order_book_top]
        for q in ranked:
            try:
                book = rest_get("get_order_book", {"instrument_name": q.instrument, "depth": 1})
            except (urllib.error.URLError, TimeoutError, RuntimeError):
                continue
            bids = book.get("bids") or []
            asks = book.get("asks") or []
            bid = float(bids[0][0]) if bids else q.bid
            ask = float(asks[0][0]) if asks else q.ask
            bid_sz = float(bids[0][1]) if bids else None
            ask_sz = float(asks[0][1]) if asks else None
            mid = 0.5 * (bid + ask) if bid and ask else q.mid
            options[q.instrument] = Quote(
                instrument=q.instrument,
                bid=bid,
                ask=ask,
                mid=mid,
                mark=_f(book.get("mark_price")) or q.mark,
                bid_size=bid_sz,
                ask_size=ask_sz,
                mark_iv=_f(book.get("mark_iv")) or q.mark_iv,
                underlying=_f(book.get("underlying_price")) or q.underlying,
                underlying_index=q.underlying_index,
                open_interest=_f(book.get("open_interest")) or q.open_interest,
                volume=q.volume,
                ts_ms=int(book.get("timestamp") or ts_ms),
            )

    dvol = None
    try:
        tick = rest_get("ticker", {"instrument_name": f"{currency}-PERPETUAL"})
        # DVOL via volatility index endpoint
        end = ts_ms
        start = end - 2 * 3600_000
        vd = rest_get(
            "get_volatility_index_data",
            {
                "currency": currency,
                "resolution": 60,
                "start_timestamp": start,
                "end_timestamp": end,
            },
        )
        data = (vd or {}).get("data") or []
        if data:
            dvol = float(data[-1][1])
    except Exception:
        dvol = None

    return ChainSnapshot(
        ts_ms=ts_ms,
        index_price=index_px,
        options=options,
        futures=futures,
        meta=meta,
        dvol=dvol,
        source="deribit_rest_live",
        window_i=window_i,
    )


def save_snapshot(snap: ChainSnapshot, path: Path) -> None:
    payload = {
        "ts_ms": snap.ts_ms,
        "window_i": snap.window_i,
        "index_price": snap.index_price,
        "dvol": snap.dvol,
        "source": snap.source,
        "book_summary": [
            {
                "instrument_name": q.instrument,
                "bid_price": q.bid,
                "ask_price": q.ask,
                "mid_price": q.mid,
                "mark_price": q.mark,
                "mark_iv": q.mark_iv,
                "underlying_price": q.underlying,
                "underlying_index": q.underlying_index,
                "open_interest": q.open_interest,
                "volume": q.volume,
                "bid_size": q.bid_size,
                "ask_size": q.ask_size,
            }
            for q in snap.options.values()
        ],
        "futures": [
            {
                "instrument_name": q.instrument,
                "bid_price": q.bid,
                "ask_price": q.ask,
                "mid_price": q.mid,
                "mark_price": q.mark,
                "underlying_price": q.underlying,
                "open_interest": q.open_interest,
                "volume": q.volume,
            }
            for q in snap.futures.values()
        ],
        "meta": {
            k: {
                "name": m.name,
                "expiry_ms": m.expiry_ms,
                "strike": m.strike,
                "option_type": m.option_type,
                "settlement_period": m.settlement_period,
            }
            for k, m in snap.meta.items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def load_snapshot_file(path: Path, meta: dict[str, OptionMeta] | None = None) -> ChainSnapshot:
    raw = json.loads(path.read_text(encoding="utf-8"))
    ts_ms = int(raw.get("ts_ms") or 0)
    if meta is None:
        meta = {}
        for k, m in (raw.get("meta") or {}).items():
            meta[k] = OptionMeta(
                name=m["name"],
                expiry_ms=int(m["expiry_ms"]),
                strike=float(m["strike"]),
                option_type=m["option_type"],
                settlement_period=m.get("settlement_period"),
            )
        if not meta:
            # infer from names + live instruments if needed
            for row in raw.get("book_summary") or []:
                name = row["instrument_name"]
                parsed = parse_option_name(name)
                if parsed:
                    meta[name] = parsed
    options: dict[str, Quote] = {}
    for row in raw.get("book_summary") or []:
        q = _summary_to_quote(row, ts_ms)
        if row.get("bid_size") is not None or row.get("ask_size") is not None:
            q = Quote(
                instrument=q.instrument,
                bid=q.bid,
                ask=q.ask,
                mid=q.mid,
                mark=q.mark,
                bid_size=_f(row.get("bid_size")),
                ask_size=_f(row.get("ask_size")),
                mark_iv=q.mark_iv,
                underlying=q.underlying,
                underlying_index=q.underlying_index,
                open_interest=q.open_interest,
                volume=q.volume,
                ts_ms=ts_ms,
            )
        options[q.instrument] = q
    futures: dict[str, Quote] = {}
    for row in raw.get("futures") or []:
        q = _summary_to_quote(row, ts_ms)
        futures[q.instrument] = q
    index_px = float(raw.get("index_price") or raw.get("index", {}).get("index_price") or 0.0)
    if not index_px:
        # fallback from any underlying
        for q in options.values():
            if q.underlying:
                index_px = q.underlying
                break
    return ChainSnapshot(
        ts_ms=ts_ms,
        index_price=index_px,
        options=options,
        futures=futures,
        meta=meta,
        dvol=_f(raw.get("dvol")) if not isinstance(raw.get("dvol"), dict) else None,
        source=str(raw.get("source") or path.name),
        window_i=raw.get("window_i"),
    )


def load_snapshots_dir(path: Path, meta: dict[str, OptionMeta] | None = None) -> list[ChainSnapshot]:
    files = sorted(path.glob("snap_*.json"))
    if meta is None:
        try:
            meta = fetch_instruments("BTC")
        except Exception:
            meta = {}
    snaps = [load_snapshot_file(f, meta=meta) for f in files]
    # backfill expiry_ms on inferred meta
    for snap in snaps:
        for name, m in list(snap.meta.items()):
            if m.expiry_ms == 0 and name in meta:
                snap.meta[name] = meta[name]
            elif m.expiry_ms == 0 and name in (meta or {}):
                snap.meta[name] = meta[name]
        # also copy full meta
        for k, v in (meta or {}).items():
            snap.meta.setdefault(k, v)
    return snaps


def fetch_option_trades(
    *,
    currency: str = "BTC",
    lookback_ms: int = 3 * 86_400_000,
    page_size: int = 1000,
    max_pages: int = 40,
) -> list[dict[str, Any]]:
    """Paginate recent public option trades (newest first)."""
    end = int(time.time() * 1000)
    start = end - lookback_ms
    out: list[dict[str, Any]] = []
    cursor_end = end
    for _ in range(max_pages):
        result = rest_get(
            "get_last_trades_by_currency_and_time",
            {
                "currency": currency,
                "kind": "option",
                "start_timestamp": start,
                "end_timestamp": cursor_end,
                "count": page_size,
                "sorting": "desc",
            },
        )
        trades = result.get("trades") if isinstance(result, dict) else result
        trades = trades or []
        if not trades:
            break
        out.extend(trades)
        oldest = min(int(t["timestamp"]) for t in trades)
        if oldest <= start or not (result.get("has_more") if isinstance(result, dict) else False):
            if not (isinstance(result, dict) and result.get("has_more")):
                # still continue if we got a full page
                if len(trades) < page_size:
                    break
            cursor_end = oldest - 1
            if cursor_end < start:
                break
        else:
            cursor_end = oldest - 1
        time.sleep(0.05)
    return out


def ch_coverage_report() -> dict[str, Any]:
    """Document ClickHouse options gap + futures coverage."""
    env = load_env()
    report: dict[str, Any] = {
        "database": "deribit_btc",
        "options_books": 0,
        "options_trades": 0,
        "note": "No option:* instrument_key rows in book_snapshots/trades.",
    }
    try:
        from clickhouse_driver import Client

        client = Client(
            host=env["CLICKHOUSE_HOST"],
            port=int(env.get("CLICKHOUSE_PORT", "9000")),
            user=env.get("CLICKHOUSE_USER", "default"),
            password=env.get("CLICKHOUSE_PASSWORD", ""),
            database="deribit_btc",
            connect_timeout=10,
        )
        kinds = client.execute(
            "SELECT splitByChar(':', instrument_key)[1] AS k, count(), uniqExact(instrument_key) "
            "FROM book_snapshots GROUP BY k ORDER BY count() DESC"
        )
        report["book_kinds"] = [{"kind": k, "rows": n, "instruments": u} for k, n, u in kinds]
        fut = client.execute(
            "SELECT instrument_key, count() c, min(received_at_ms), max(received_at_ms) "
            "FROM book_snapshots WHERE startsWith(instrument_key, 'future:') "
            "GROUP BY instrument_key ORDER BY c DESC"
        )
        report["futures"] = [
            {
                "instrument_key": k,
                "rows": n,
                "start": datetime.fromtimestamp(lo / 1000, tz=timezone.utc).isoformat(),
                "end": datetime.fromtimestamp(hi / 1000, tz=timezone.utc).isoformat(),
            }
            for k, n, lo, hi in fut
        ]
        opt_n = client.execute(
            "SELECT count() FROM book_snapshots WHERE startsWith(instrument_key, 'option:')"
        )[0][0]
        report["options_books"] = int(opt_n)
        dvol = client.execute(
            "SELECT count(), min(received_at_ms), max(received_at_ms) FROM volatility_indexes"
        )[0]
        report["dvol_rows"] = int(dvol[0])
        report["dvol_start"] = datetime.fromtimestamp(dvol[1] / 1000, tz=timezone.utc).isoformat()
        report["dvol_end"] = datetime.fromtimestamp(dvol[2] / 1000, tz=timezone.utc).isoformat()
        report["ch_ok"] = True
    except Exception as exc:
        report["ch_ok"] = False
        report["ch_error"] = str(exc)
    return report


def ch_futures_term_mids(
    *,
    sample_every_ms: int = 60_000,
    max_points: int = 5_000,
) -> list[dict[str, Any]]:
    """Downsampled futures mid history from CH for term-structure residual study."""
    env = load_env()
    from clickhouse_driver import Client

    client = Client(
        host=env["CLICKHOUSE_HOST"],
        port=int(env.get("CLICKHOUSE_PORT", "9000")),
        user=env.get("CLICKHOUSE_USER", "default"),
        password=env.get("CLICKHOUSE_PASSWORD", ""),
        database="deribit_btc",
        connect_timeout=10,
        settings={"receive_timeout": 300},
    )
    keys = [
        r[0]
        for r in client.execute(
            "SELECT instrument_key FROM book_snapshots "
            "WHERE startsWith(instrument_key, 'future:BTC-') "
            "GROUP BY instrument_key HAVING count() > 1000 ORDER BY count() DESC"
        )
    ]
    if not keys:
        return []
    in_list = ", ".join(f"'{k}'" for k in keys)
    rows = client.execute(
        f"""
        SELECT instrument_key,
               intDiv(coalesce(exchange_ts_ms, received_at_ms), %(step)s) * %(step)s AS ts,
               argMax(bids_json, coalesce(exchange_ts_ms, received_at_ms)),
               argMax(asks_json, coalesce(exchange_ts_ms, received_at_ms))
        FROM book_snapshots
        WHERE instrument_key IN ({in_list})
        GROUP BY instrument_key, ts
        ORDER BY ts
        LIMIT %(lim)s BY instrument_key
        """,
        {"step": sample_every_ms, "lim": max_points},
    )
    out: list[dict[str, Any]] = []
    for key, ts, bids_raw, asks_raw in rows:
        try:
            bids = json.loads(bids_raw)
            asks = json.loads(asks_raw)
            bid = float(bids[0]["price"])
            ask = float(asks[0]["price"])
            if bid <= 0 or ask <= 0 or bid > ask:
                continue
            out.append(
                {
                    "instrument_key": key,
                    "instrument": key.split(":", 1)[-1],
                    "ts_ms": int(ts),
                    "bid": bid,
                    "ask": ask,
                    "mid": 0.5 * (bid + ask),
                }
            )
        except (TypeError, ValueError, KeyError, json.JSONDecodeError, IndexError):
            continue
    return out


def ch_dvol_and_rv(lookback_hours: int = 72) -> dict[str, Any]:
    """DVOL vs realized vol from CH price index / perp mids."""
    env = load_env()
    from clickhouse_driver import Client
    import math

    client = Client(
        host=env["CLICKHOUSE_HOST"],
        port=int(env.get("CLICKHOUSE_PORT", "9000")),
        user=env.get("CLICKHOUSE_USER", "default"),
        password=env.get("CLICKHOUSE_PASSWORD", ""),
        database="deribit_btc",
        connect_timeout=10,
        settings={"receive_timeout": 300},
    )
    end = client.execute("SELECT max(received_at_ms) FROM volatility_indexes")[0][0]
    start = int(end) - lookback_hours * 3600_000
    dvol_rows = client.execute(
        """
        SELECT intDiv(received_at_ms, 60000)*60000 AS ts, avg(toFloat64(volatility))
        FROM volatility_indexes
        WHERE received_at_ms >= %(s)s AND received_at_ms <= %(e)s AND index_name='btc_usd'
        GROUP BY ts ORDER BY ts
        """,
        {"s": start, "e": end},
    )
    idx_rows = client.execute(
        """
        SELECT intDiv(received_at_ms, 60000)*60000 AS ts, avg(toFloat64(price))
        FROM price_indexes
        WHERE received_at_ms >= %(s)s AND received_at_ms <= %(e)s AND index_name='btc_usd'
        GROUP BY ts ORDER BY ts
        """,
        {"s": start, "e": end},
    )
    # realized vol from 1m log returns, annualized
    prices = [(int(t), float(p)) for t, p in idx_rows if p and p > 0]
    rets = []
    for i in range(1, len(prices)):
        rets.append(math.log(prices[i][1] / prices[i - 1][1]))
    import statistics

    def ann_vol(window: int) -> float | None:
        if len(rets) < window + 1:
            return None
        chunk = rets[-window:]
        if len(chunk) < 2:
            return None
        sd = statistics.pstdev(chunk)
        return sd * math.sqrt(365.25 * 24 * 60) * 100.0  # percent

    latest_dvol = float(dvol_rows[-1][1]) if dvol_rows else None
    return {
        "start_ms": start,
        "end_ms": int(end),
        "n_dvol": len(dvol_rows),
        "n_index": len(idx_rows),
        "dvol_latest_pct": latest_dvol,
        "rv_1h_pct": ann_vol(60),
        "rv_6h_pct": ann_vol(360),
        "rv_24h_pct": ann_vol(1440),
        "rv_72h_pct": ann_vol(min(len(rets) - 1, 72 * 60)),
        "premium_vs_rv24_pp": (
            None
            if latest_dvol is None or ann_vol(1440) is None
            else latest_dvol - float(ann_vol(1440))
        ),
        "series_tail": [
            {"ts_ms": int(t), "dvol": float(v)} for t, v in dvol_rows[-48:]
        ],
        "note": "IV-RV is vol premium / carry — NOT hard arb.",
    }


def default_fees() -> FeeSchedule:
    return FeeSchedule()
