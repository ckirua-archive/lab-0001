"""Data access for DVOL research: public Deribit history + ClickHouse index rows.

Public REST is the only source of tradable-instrument state; ClickHouse holds the
DVOL *index* tape only (no DVOL instrument books/trades exist there).
"""

from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

BASE = "https://www.deribit.com/api/v2/public"
FRONT = "BTCDVOL_USDC-26AUG26"
BACK = "BTCDVOL_USDC-30SEP26"
DVOL_INSTRUMENTS = (FRONT, BACK)

# Fee reality (standard tier, Aug 2026) -- linear USDC future, fee on notional.
MAKER_FEE = 0.00015
TAKER_FEE = 0.00035
TICK = 0.1
CONTRACT_SIZE = 0.1
MIN_TRADE_AMOUNT = 0.1


def _get(path: str, params: dict, retries: int = 4) -> dict:
    qs = urllib.parse.urlencode(params)
    url = f"{BASE}/{path}?{qs}"
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "dvol-research/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode())
        except Exception as exc:
            last = exc
            time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"GET {path} failed: {last}")


def get_instruments_all() -> list[dict]:
    """Every live instrument across all currencies (DVOL sits under USDC)."""
    res = _get("get_instruments", {"currency": "any", "expired": "false"})
    return res.get("result") or []


def find_dvol_instruments() -> list[dict]:
    return [i for i in get_instruments_all() if "DVOL" in i["instrument_name"].upper()]


def dvol_index_ohlc(days: int, resolution: str, currency: str = "BTC") -> list[list]:
    """DVOL index OHLC. Chunked because the endpoint caps at ~1000 bars."""
    now = int(time.time() * 1000)
    start = now - int(days * 86400000)
    step_ms = {"1": 60_000, "60": 3_600_000, "720": 43_200_000, "1D": 86_400_000}[resolution]
    span = step_ms * 900  # stay under the 1000-bar cap
    out: list[list] = []
    cur = start
    while cur < now:
        end = min(cur + span, now)
        try:
            res = _get(
                "get_volatility_index_data",
                {
                    "currency": currency,
                    "start_timestamp": cur,
                    "end_timestamp": end,
                    "resolution": resolution,
                },
            )
            out.extend((res.get("result") or {}).get("data", []))
        except Exception:
            pass
        cur = end
    # de-dup on timestamp, keep ascending
    seen: dict[int, list] = {}
    for row in out:
        seen[int(row[0])] = row
    return [seen[k] for k in sorted(seen)]


def btc_perp_closes(days: int, resolution: str = "60") -> list[tuple[int, float]]:
    """BTC-PERPETUAL closes for causal realized-vol features."""
    now = int(time.time())
    start = now - int(days * 86400)
    step = {"1": 60, "60": 3600, "1D": 86400}[resolution]
    span = step * 900
    out: dict[int, float] = {}
    cur = start
    while cur < now:
        end = min(cur + span, now)
        try:
            res = _get(
                "get_tradingview_chart_data",
                {
                    "instrument_name": "BTC-PERPETUAL",
                    "start_timestamp": cur * 1000,
                    "end_timestamp": end * 1000,
                    "resolution": resolution,
                },
            )
            r = res.get("result") or {}
            for t, c in zip(r.get("ticks", []), r.get("close", [])):
                out[int(t)] = float(c)
        except Exception:
            pass
        cur = end
    return [(k, out[k]) for k in sorted(out)]


def dvol_trades(instrument: str) -> list[dict]:
    """Full lifetime trade tape for a DVOL future."""
    res = _get(
        "get_last_trades_by_instrument",
        {"instrument_name": instrument, "count": 1000, "sorting": "asc"},
    )
    return ((res.get("result") or {}).get("trades")) or []


def order_book(instrument: str, depth: int = 20) -> dict:
    res = _get("get_order_book", {"instrument_name": instrument, "depth": depth})
    return res.get("result") or {}


@dataclass
class BookStats:
    instrument: str
    n: int = 0
    spread_pts: list[float] = field(default_factory=list)
    spread_rel: list[float] = field(default_factory=list)
    bid_amt: list[float] = field(default_factory=list)
    ask_amt: list[float] = field(default_factory=list)
    mid: list[float] = field(default_factory=list)
    index: list[float] = field(default_factory=list)
    mark: list[float] = field(default_factory=list)
    n_bid_levels: list[int] = field(default_factory=list)
    n_ask_levels: list[int] = field(default_factory=list)
    two_sided: int = 0
    errors: int = 0
    distinct_l1: set = field(default_factory=set)


def load_book_samples(path: str | Path) -> dict[str, BookStats]:
    out: dict[str, BookStats] = {}
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        ins = r.get("instrument_name")
        if not ins:
            continue
        st = out.setdefault(ins, BookStats(instrument=ins))
        st.n += 1
        if "error" in r:
            st.errors += 1
            continue
        bb, ba = r.get("best_bid"), r.get("best_ask")
        if bb is None or ba is None:
            continue
        st.two_sided += 1
        mid = 0.5 * (bb + ba)
        st.spread_pts.append(ba - bb)
        st.spread_rel.append((ba - bb) / mid * 100.0 if mid else float("nan"))
        st.bid_amt.append(r.get("best_bid_amt") or 0.0)
        st.ask_amt.append(r.get("best_ask_amt") or 0.0)
        st.mid.append(mid)
        if r.get("index_price") is not None:
            st.index.append(r["index_price"])
        if r.get("mark_price") is not None:
            st.mark.append(r["mark_price"])
        st.n_bid_levels.append(len(r.get("bids") or []))
        st.n_ask_levels.append(len(r.get("asks") or []))
        st.distinct_l1.add((bb, ba))
    return out


def ch_query(sql: str) -> str:
    """ClickHouse over native HTTP using ~/.env credentials."""
    env: dict[str, str] = {}
    envp = Path.home() / ".env"
    if envp.exists():
        for line in envp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    host = env.get("CLICKHOUSE_HOST") or os.environ.get("CLICKHOUSE_HOST", "")
    user = env.get("CLICKHOUSE_USER") or os.environ.get("CLICKHOUSE_USER", "default")
    pw = env.get("CLICKHOUSE_PASSWORD") or os.environ.get("CLICKHOUSE_PASSWORD", "")
    url = f"http://{host}:8123/?" + urllib.parse.urlencode({"user": user, "password": pw})
    req = urllib.request.Request(url, data=sql.encode(), method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read().decode()
