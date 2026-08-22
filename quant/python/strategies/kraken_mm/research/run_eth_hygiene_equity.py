#!/usr/bin/env python3
"""ETH inventory-hygiene + fee-buffer bake-off (research only — LIVE untouched).

Fee ground truth (not invented):
  - Kraken Futures /feeschedules + authenticated /feeschedules/volumes
  - ClickHouse fills realized maker/taker bps (clickhouse_driver + ~/.env)
  - account_snapshots.maker_fee_bps

Exchange maker/taker bake into sim PnL; buffer arms add quote-width only on top.

Arms:
  eth_live_now       early_soft=0, hard=0.75, clip~0.002, fee_buf=1 (LIVE)
  eth_hygiene        early_soft=0.5, hard=0.50, fee_buf=1
  eth_hygiene_fee2   hygiene + fee_buf=2
  eth_hygiene_fee3   hygiene + fee_buf=3 (XBT-like floor) PRIMARY+FEE
  eth_hygiene_lean   hygiene + clip=0.001, fee_buf=1

PASS: best hygiene(+fee) beats eth_live_now on fee-adj equity AND Sharpe.
NO LIVE env apply. NO ClickHouse MCP.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies
  PYTHONPATH=. /home/dev/.venvs/dev/bin/python \
    kraken_mm/research/run_eth_hygiene_equity.py
"""
from __future__ import annotations

import argparse
import base64
import bisect
import hashlib
import hmac
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
RESEARCH = Path(__file__).resolve().parent
STRATEGIES = REPO.parent
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.live_equity import usd_knobs  # noqa: E402
from kraken_mm.research.run_liq_reversal_tick_equity import (  # noqa: E402
    load_or_fetch_trades,
)
from kraken_mm.strategy.as_quote import fee_floor_bps  # noqa: E402
from kraken_mm.strategy.engine import (  # noqa: E402
    EngineConfig,
    MarketMakerEngine,
    QuoteLayer,
)
from kraken_mm.strategy.instruments import catalog_from_symbols  # noqa: E402
from kraken_mm.strategy.wick_quote import wick_max_bps, wick_min_bps  # noqa: E402

BPS = 1e-4
FALLBACK_MAKER_BPS = 2.0
FALLBACK_TAKER_BPS = 5.0
FEE_BUFFER_LIVE = 1.0
SOFT_FRAC = 0.6
MIN_SEP_BPS = 12.0
L0_INV_WIDEN = 8.0
WICK_LOOKBACK = 3
QUOTE_INTERVAL_S = 2.0
MID_FOLLOW_BPS = 1.5
WARMUP_S = 120.0
MARKOUT_S = (1.0, 5.0)
EQUITY_BAR_S = 60.0
EQUITY_CURVE_POINTS = 64
DEFAULT_PAGES = 800
SYMBOL = "PF_ETHUSD"
FF_SYMBOL = "FF_ETHUSD_260925"
TICK = 0.1
SIZE_DECIMALS = 3
UTIL_FRAC = 0.70
SLEEVE_FRAC = 0.45
CLIP_USD_FRAC = 0.05
MAX_CLIP_USD = 12.0
MAX_CLIP_COIN = 0.006
LIVE_HARD_FRAC = 0.75
HYGIENE_HARD_FRAC = 0.50
KRAKEN_HOST = "https://futures.kraken.com"
UA = "kraken-mm-eth-hygiene/1.0"

OUT_DIR = RESEARCH / "out"
JSON_OUT = OUT_DIR / "eth_hygiene_equity_summary.json"
MD_OUT = OUT_DIR / "ETH_HYGIENE_EQUITY.md"
PNG_OUT = OUT_DIR / "eth_hygiene_equity.png"
SERIES_OUT = OUT_DIR / "eth_hygiene_equity_series.json"
FEES_OUT = OUT_DIR / "eth_hygiene_account_fees.json"

ARM_ORDER = (
    "eth_live_now",
    "eth_hygiene",
    "eth_hygiene_fee2",
    "eth_hygiene_fee3",
    "eth_hygiene_lean",
)

@dataclass(frozen=True)
class Bar:
    ts: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class ArmSpec:
    name: str
    early_soft_frac: float
    hard_net_usd_frac: float
    clip_coin: float | None
    fee_buffer_bps: float
    note: str


def _mean(xs: list[float]) -> float | None:
    return statistics.mean(xs) if xs else None


def load_dotenv() -> None:
    path = Path.home() / ".env"
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        key, value = s.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'").strip('"'))


def ch_client() -> Any:
    from clickhouse_driver import Client

    load_dotenv()
    host = (os.environ.get("CLICKHOUSE_HOST") or "").strip()
    if not host:
        raise RuntimeError("CLICKHOUSE_HOST missing in ~/.env")
    return Client(
        host=host,
        port=int(os.environ.get("CLICKHOUSE_PORT") or 9000),
        user=(os.environ.get("CLICKHOUSE_USER") or "default").strip(),
        password=os.environ.get("CLICKHOUSE_PASSWORD") or "",
        database="kraken_mm",
        connect_timeout=10,
        send_receive_timeout=120,
    )


def _http_json(url: str, timeout: float = 45.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode())


def _kraken_creds() -> tuple[str, str, str] | None:
    pairs = (
        ("KRAKEN_RO_KEY", "KRAKEN_RO_SECRET"),
        ("KRAKEN_KEY", "KRAKEN_SECRET"),
        ("KRAKEN_FUTURES_API_KEY", "KRAKEN_FUTURES_API_SECRET"),
    )
    for kn, sn in pairs:
        k = os.environ.get(kn, "").strip()
        s = os.environ.get(sn, "").strip()
        if k and s:
            return k, s, f"{kn}/{sn}"
    return None


def _kraken_sign(secret_b64: str, postdata: str, nonce: str, url_path: str) -> str:
    sign_path = url_path.removeprefix("/derivatives")
    preimage = (postdata + nonce + sign_path).encode("utf-8")
    digest = hashlib.sha256(preimage).digest()
    mac = hmac.new(base64.b64decode(secret_b64), digest, hashlib.sha512)
    return base64.b64encode(mac.digest()).decode("utf-8")


def _kraken_private_get(path: str, key: str, secret: str) -> dict[str, Any]:
    nonce = str(int(time.time() * 1000))
    authent = _kraken_sign(secret, "", nonce, path)
    req = urllib.request.Request(
        KRAKEN_HOST + path,
        headers={
            "APIKey": key,
            "Nonce": nonce,
            "Authent": authent,
            "User-Agent": UA,
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=25.0) as resp:
        return json.loads(resp.read().decode())


def fetch_exchange_fees() -> dict[str, Any]:
    """Real Kraken Futures maker/taker from schedule + account volume."""
    load_dotenv()
    out: dict[str, Any] = {
        "ok": False,
        "maker_bps": FALLBACK_MAKER_BPS,
        "taker_bps": FALLBACK_TAKER_BPS,
        "source": "fallback",
        "gaps": [],
    }
    try:
        schedules_payload = _http_json(f"{KRAKEN_HOST}/derivatives/api/v3/feeschedules")
    except Exception as exc:  # noqa: BLE001
        out["gaps"].append(f"feeschedules_failed: {exc}")
        return out

    schedules = list(schedules_payload.get("feeSchedules") or [])
    chosen = None
    for s in schedules:
        name = str(s.get("name") or "")
        if "incentive rebate mtf linear" in name.lower():
            chosen = s
            break
    if chosen is None:
        for s in schedules:
            if "mtf linear" in str(s.get("name") or "").lower():
                chosen = s
                break
    if chosen is None and schedules:
        chosen = schedules[0]
    if chosen is None:
        out["gaps"].append("no feeSchedules")
        return out

    volumes_payload = None
    creds = _kraken_creds()
    if creds:
        key, secret, src = creds
        try:
            volumes_payload = _kraken_private_get(
                "/derivatives/api/v3/feeschedules/volumes", key, secret
            )
            out["auth_via"] = src
        except Exception as exc:  # noqa: BLE001
            out["gaps"].append(f"volumes_failed ({src}): {exc}")
    else:
        out["gaps"].append("kraken_auth_missing")

    uid = str(chosen.get("uid") or "")
    vol = float(((volumes_payload or {}).get("volumesByFeeSchedule") or {}).get(uid) or 0.0)
    tiers = list(chosen.get("tiers") or [])
    eligible = [t for t in tiers if float(t.get("usdVolume") or 0.0) <= vol]
    tier = eligible[-1] if eligible else (tiers[0] if tiers else None)
    if not tier:
        out["gaps"].append("empty tiers")
        return out

    maker_bps = float(tier["makerFee"]) * 100.0
    taker_bps = float(tier["takerFee"]) * 100.0
    out.update(
        {
            "ok": True,
            "schedule_name": chosen.get("name"),
            "schedule_uid": uid,
            "volume_usd": vol,
            "tier_usd_volume": float(tier.get("usdVolume") or 0.0),
            "maker_bps": maker_bps,
            "taker_bps": taker_bps,
            "makerFee_pct": tier.get("makerFee"),
            "takerFee_pct": tier.get("takerFee"),
            "authenticated_volume": volumes_payload is not None,
            "source": (
                "kraken_feeschedules+volumes"
                if volumes_payload is not None
                else "kraken_feeschedules_tier0_assumed"
            ),
        }
    )
    return out


def fetch_ch_fee_crosscheck(client: Any) -> dict[str, Any]:
    snap = client.execute(
        """
        SELECT maker_fee_bps, taker_fee_bps, count()
        FROM kraken_mm.account_snapshots
        WHERE src = 'live' AND ts >= now() - INTERVAL 2 DAY
        GROUP BY maker_fee_bps, taker_fee_bps
        ORDER BY count() DESC LIMIT 5
        """
    )
    realized = client.execute(
        """
        SELECT liquidity,
               count() AS n,
               avg(fee / nullIf(price * amount, 0) * 10000) AS fee_bps,
               sum(fee), sum(price * amount)
        FROM kraken_mm.fills FINAL
        WHERE instrument IN %(syms)s
        GROUP BY liquidity
        """,
        {"syms": [SYMBOL, FF_SYMBOL]},
    )
    return {
        "account_snapshots": [
            {"maker_fee_bps": r[0], "taker_fee_bps": r[1], "n": int(r[2])} for r in snap
        ],
        "realized_fills": [
            {
                "liquidity": r[0],
                "n": int(r[1]),
                "fee_bps_mean": float(r[2]) if r[2] is not None else None,
                "fee_usd": float(r[3] or 0.0),
                "notional_usd": float(r[4] or 0.0),
            }
            for r in realized
        ],
    }


def resolve_sim_fees(
    exchange: dict[str, Any], crosscheck: dict[str, Any] | None
) -> dict[str, Any]:
    maker = float(exchange.get("maker_bps") or FALLBACK_MAKER_BPS)
    taker = float(exchange.get("taker_bps") or FALLBACK_TAKER_BPS)
    sources = [str(exchange.get("source") or "fallback")]
    # Cross-check realized maker fills if present.
    for row in (crosscheck or {}).get("realized_fills") or []:
        if str(row.get("liquidity") or "").upper() in ("M", "MAKER") and row.get("fee_bps_mean"):
            realized = float(row["fee_bps_mean"])
            if abs(realized - maker) > 0.25:
                sources.append(f"realized_maker_diff={realized}")
            else:
                sources.append(f"realized_maker_ok={realized}")
    for row in (crosscheck or {}).get("account_snapshots") or []:
        if row.get("maker_fee_bps") is not None:
            sources.append(f"ch_snap_maker={row['maker_fee_bps']}")
            break
    return {
        "maker_fee_bps": maker,
        "taker_fee_bps": taker,
        "live_fee_buffer_bps": FEE_BUFFER_LIVE,
        "live_fee_floor_bps": fee_floor_bps(maker, FEE_BUFFER_LIVE),
        "sources": sources,
        "exchange": exchange,
        "crosscheck": crosscheck,
    }

def fetch_ohlc(symbol: str) -> list[Bar]:
    candidates = [symbol]
    if symbol.startswith("PF_"):
        candidates.append("PI_" + symbol[3:])
    for candidate in candidates:
        url = f"https://futures.kraken.com/api/charts/v1/trade/{candidate}/1m"
        try:
            payload = _http_json(url)
            rows = payload.get("candles") if isinstance(payload, dict) else None
            out: list[Bar] = []
            for row in rows or []:
                try:
                    ts = float(row.get("time") or 0)
                    if ts > 10_000_000_000:
                        ts /= 1000.0
                    bar = Bar(ts=ts, high=float(row["high"]), low=float(row["low"]), close=float(row["close"]))
                except (KeyError, TypeError, ValueError):
                    continue
                if bar.high >= bar.low > 0 and bar.close > 0:
                    out.append(bar)
            if out:
                return sorted({b.ts: b for b in out}.values(), key=lambda b: b.ts)
        except (OSError, ValueError, urllib.error.URLError):
            continue
    return []


def bars_from_trades(trades: list[Any], step_s: float = 60.0) -> list[Bar]:
    if not trades:
        return []
    buckets: dict[int, list[float]] = {}
    for tr in trades:
        buckets.setdefault(int(tr.ts // step_s), []).append(float(tr.price))
    out: list[Bar] = []
    for idx in sorted(buckets):
        px = buckets[idx]
        out.append(Bar(ts=float(idx * step_s), high=float(max(px)), low=float(min(px)), close=float(px[-1])))
    return out


def clamp_bps(value: float, minimum: float, maximum: float) -> float:
    lo = max(0.0, float(minimum))
    hi = max(lo, float(maximum))
    return min(hi, max(lo, float(value)))


def wick_levels(history: list[Bar], reference: float) -> tuple[float | None, float | None]:
    if not history or reference <= 0:
        return None, None
    structure_high = max(b.high for b in history)
    structure_low = min(b.low for b in history)
    raw_ask = max(0.0, (structure_high - reference) / reference * 1e4)
    raw_bid = max(0.0, (reference - structure_low) / reference * 1e4)
    bid_bps = clamp_bps(raw_bid, wick_min_bps(), wick_max_bps())
    ask_bps = clamp_bps(raw_ask, wick_min_bps(), wick_max_bps())
    return reference * (1.0 - bid_bps * BPS), reference * (1.0 + ask_bps * BPS)


def _price_at(ts: float, trade_ts: list[float], prices: list[float]) -> float | None:
    i = bisect.bisect_right(trade_ts, ts) - 1
    if i < 0:
        return None
    return prices[i]


def _asof_bars(bars: list[Bar], ts: float, n: int) -> list[Bar]:
    times = [b.ts for b in bars]
    end = bisect.bisect_left(times, ts)
    start = max(0, end - n)
    return bars[start:end]


def _sharpe_from_equity(eq_ts: list[float], eq_vals: list[float], bar_s: float = EQUITY_BAR_S) -> dict[str, Any]:
    if len(eq_ts) < 3:
        return {"sharpe": None, "n_bars": 0, "max_dd": None}
    t0, t1 = eq_ts[0], eq_ts[-1]
    bars_v: list[float] = []
    t = math.ceil(t0 / bar_s) * bar_s
    while t <= t1:
        i = bisect.bisect_right(eq_ts, t) - 1
        if i >= 0:
            bars_v.append(eq_vals[i])
        t += bar_s
    if len(bars_v) < 3:
        return {"sharpe": None, "n_bars": len(bars_v), "max_dd": None}
    rets = [bars_v[i] - bars_v[i - 1] for i in range(1, len(bars_v))]
    mu = statistics.mean(rets)
    sd = statistics.pstdev(rets) if len(rets) > 1 else 0.0
    bars_per_year = (365.25 * 24 * 3600) / bar_s
    sharpe = (mu / sd) * math.sqrt(bars_per_year) if sd > 1e-15 else None
    peak = bars_v[0]
    max_dd = 0.0
    for v in bars_v:
        peak = max(peak, v)
        max_dd = min(max_dd, v - peak)
    return {"sharpe": sharpe, "n_bars": len(bars_v), "ret_mean": mu, "ret_vol": sd, "max_dd": max_dd,
            "equity_min": min(bars_v), "equity_end": bars_v[-1]}


def _downsample(ts: list[float], vals: list[float], n: int = EQUITY_CURVE_POINTS) -> dict[str, list[Any]]:
    if not ts:
        return {"labels": [], "values": [], "ts": []}
    if len(ts) <= n:
        labels = [datetime.fromtimestamp(t, tz=timezone.utc).strftime("%H:%M:%S") for t in ts]
        return {"labels": labels, "values": list(vals), "ts": list(ts)}
    idxs = [round(i * (len(ts) - 1) / (n - 1)) for i in range(n)]
    labels, values, ts_out = [], [], []
    for i in idxs:
        t = ts[i]
        labels.append(datetime.fromtimestamp(t, tz=timezone.utc).strftime("%H:%M:%S"))
        values.append(float(vals[i]))
        ts_out.append(float(t))
    return {"labels": labels, "values": values, "ts": ts_out}


def collect_live_stats(client: Any, fee_info: dict[str, Any]) -> dict[str, Any]:
    maker = float(fee_info["maker_fee_bps"])
    floor = float(fee_info["live_fee_floor_bps"])
    fills = client.execute(
        """
        SELECT instrument, side, price, amount, fee, liquidity, ts
        FROM kraken_mm.fills FINAL
        WHERE instrument IN %(syms)s ORDER BY ts
        """,
        {"syms": [SYMBOL, FF_SYMBOL]},
    )
    quotes = client.execute(
        """
        SELECT ts, instrument, reason, bid_mode, ask_mode, n_bids, n_asks,
               bid_px, ask_px, mid, book_spread_bps, half_bps, bid_dist_bps, ask_dist_bps
        FROM kraken_mm.quote_snapshots
        WHERE instrument IN %(syms)s AND src = 'live' ORDER BY ts
        """,
        {"syms": [SYMBOL, FF_SYMBOL]},
    )
    legs = client.execute(
        """
        SELECT ts, instrument, size FROM kraken_mm.leg_snapshots
        WHERE instrument IN %(syms)s AND src = 'live' ORDER BY ts
        """,
        {"syms": [SYMBOL, FF_SYMBOL]},
    )
    markouts_raw = client.execute(
        """
        SELECT instrument, side, markout_1s_bps, markout_5s_bps
        FROM kraken_mm.fills_markouts FINAL WHERE instrument IN %(syms)s
        """,
        {"syms": [SYMBOL, FF_SYMBOL]},
    )
    acct = client.execute(
        """
        SELECT avg(equity), max(abs(net_delta))
        FROM kraken_mm.account_snapshots
        WHERE src = 'live'
          AND ts >= (SELECT min(ts) FROM kraken_mm.fills FINAL WHERE instrument IN %(syms)s)
        """,
        {"syms": [SYMBOL, FF_SYMBOL]},
    )

    fill_rows = [
        {
            "ts": r[6].isoformat() if hasattr(r[6], "isoformat") else str(r[6]),
            "instrument": r[0], "side": r[1], "price": float(r[2]),
            "amount": float(r[3]), "fee": float(r[4] or 0.0), "liquidity": r[5],
        }
        for r in fills
    ]
    amounts = [f["amount"] for f in fill_rows]
    notionals = [f["price"] * f["amount"] for f in fill_rows]
    fees = [f["fee"] for f in fill_rows]
    fee_bps_realized = [(f / n * 1e4) for f, n in zip(fees, notionals) if n > 0]

    pf_quotes = [r for r in quotes if r[1] == SYMBOL]
    n_q = max(1, len(pf_quotes))
    blank = sum(1 for r in pf_quotes if int(r[5] or 0) == 0 and int(r[6] or 0) == 0)
    hedge = sum(1 for r in pf_quotes if str(r[2]) == "hedge_mode")
    two_sided = sum(1 for r in pf_quotes if int(r[5] or 0) > 0 and int(r[6] or 0) > 0)
    reason_counts: dict[str, int] = {}
    join_n = behind_n = empty_n = mode_total = 0
    half_samples: list[float] = []
    for r in pf_quotes:
        reason_counts[str(r[2])] = reason_counts.get(str(r[2]), 0) + 1
        for mode in (str(r[3] or ""), str(r[4] or "")):
            if mode == "empty":
                empty_n += 1
                mode_total += 1
                continue
            if not mode:
                continue
            mode_total += 1
            if mode == "join":
                join_n += 1
            elif mode == "behind":
                behind_n += 1
        if r[11] is not None and math.isfinite(float(r[11])) and float(r[11]) > 0:
            half_samples.append(float(r[11]))
    half_vs_floor = [h - floor for h in half_samples]

    by_ts: dict[float, dict[str, float]] = {}
    for ts, inst, size in legs:
        tkey = ts.timestamp() if hasattr(ts, "timestamp") else float(ts)
        by_ts.setdefault(tkey, {})[str(inst)] = float(size or 0.0)
    inv_ts, inv_net, inv_pf = [], [], []
    last_pf = last_ff = 0.0
    for tkey in sorted(by_ts):
        row = by_ts[tkey]
        if SYMBOL in row:
            last_pf = row[SYMBOL]
        if FF_SYMBOL in row:
            last_ff = row[FF_SYMBOL]
        inv_ts.append(tkey)
        inv_pf.append(last_pf)
        inv_net.append(last_pf + last_ff)

    mo1, mo5 = [], []
    for _inst, side, m1, m5 in markouts_raw:
        sign = 1.0 if str(side).lower() in ("buy", "b", "bid") else -1.0
        if m1 is not None and abs(float(m1)) < 500:
            mo1.append(float(m1) * sign)
        if m5 is not None and abs(float(m5)) < 500:
            mo5.append(float(m5) * sign)

    maker_n = sum(1 for f in fill_rows if str(f["liquidity"]).upper() in ("M", "MAKER"))
    fee_usd = sum(fees)
    notional = sum(notionals)
    edge_m5_usd = (float(_mean(mo5) or 0.0) * notional / 1e4) if mo5 and notional else None

    return {
        "window": {
            "t0": fill_rows[0]["ts"] if fill_rows else None,
            "t1": fill_rows[-1]["ts"] if fill_rows else None,
            "n_fills": len(fill_rows),
        },
        "equity_avg_usd": float(acct[0][0]) if acct and acct[0][0] is not None else None,
        "account_max_abs_net_delta": float(acct[0][1] or 0.0) if acct else None,
        "fills": {
            "n": len(fill_rows),
            "by_instrument": {sym: sum(1 for f in fill_rows if f["instrument"] == sym) for sym in (SYMBOL, FF_SYMBOL)},
            "clip_mean": _mean(amounts),
            "clip_median": statistics.median(amounts) if amounts else None,
            "notional_usd": notional,
            "fee_usd": fee_usd,
            "fee_bps_realized_mean": _mean(fee_bps_realized),
            "maker_n": maker_n,
            "taker_n": len(fill_rows) - maker_n,
            "rows": fill_rows,
        },
        "fee_drag": {
            "exchange_maker_bps": maker,
            "exchange_taker_bps": float(fee_info["taker_fee_bps"]),
            "live_fee_buffer_bps": FEE_BUFFER_LIVE,
            "fee_floor_bps": floor,
            "fee_usd": fee_usd,
            "fee_bps_on_notional": (fee_usd / notional * 1e4) if notional else None,
            "edge_m5_usd_proxy": edge_m5_usd,
            "note": (
                f"Exchange maker={maker} taker={fee_info['taker_fee_bps']} bps. "
                f"LIVE buffer={FEE_BUFFER_LIVE} → floor={floor}. "
                "Buffer is quote width, not an extra exchange fee."
            ),
        },
        "quotes_pf": {
            "n": len(pf_quotes),
            "pct_blank": blank / n_q,
            "pct_hedge_mode": hedge / n_q,
            "pct_two_sided": two_sided / n_q,
            "pct_soft_or_hedge": hedge / n_q,
            "reason_counts": reason_counts,
            "pct_join": join_n / max(1, mode_total),
            "pct_behind": behind_n / max(1, mode_total),
            "pct_empty_side": empty_n / max(1, mode_total),
            "half_bps_mean": _mean(half_samples),
            "half_bps_median": statistics.median(half_samples) if half_samples else None,
            "fee_floor_bps": floor,
            "half_minus_floor_mean": _mean(half_vs_floor),
            "pct_half_below_fee_floor": (
                sum(1 for d in half_vs_floor if d < -1e-9) / max(1, len(half_vs_floor))
                if half_vs_floor else None
            ),
        },
        "inventory": {
            "max_abs_net": max((abs(x) for x in inv_net), default=0.0),
            "max_abs_pf": max((abs(x) for x in inv_pf), default=0.0),
            "final_net": inv_net[-1] if inv_net else 0.0,
            "n_samples": len(inv_net),
            "path": _downsample(inv_ts, inv_net, n=96),
            "path_pf": _downsample(inv_ts, inv_pf, n=96),
        },
        "markouts": {"m1_mean": _mean(mo1), "m5_mean": _mean(mo5), "m1_n": len(mo1), "m5_n": len(mo5)},
        "note": (
            "LIVE ETH: EARLY_SOFT=0, HARD_NET_USD_FRAC=0.75, FEE_BUFFER=1 on real maker. "
            "hedge_mode after soft inventory; join/behind near fee floor."
        ),
    }

def engine_for(
    arm: ArmSpec, *, clip: float, hard: float, soft: float, max_pos: float, maker_fee_bps: float
) -> MarketMakerEngine:
    cfg = EngineConfig(
        quote_model="join_as",
        max_layers=1,
        maker_fee_bps=float(maker_fee_bps),
        fee_buffer_bps=float(arm.fee_buffer_bps),
        clip_coin=float(clip),
        max_position_coin=float(max_pos),
        max_net_delta_coin=float(hard),
        soft_net_delta_coin=float(soft),
        soft_net_delta_frac=SOFT_FRAC,
        inventory_skew_bps=5.0,
        portfolio_skew_bps=8.0,
        pct_lim_long=2.0,
        pct_lim_short=2.0,
        max_book_spread_bps=5.0,
        book_join_buffer_bps=0.5,
        wide_book_opportunistic_bps=15.0,
        layer_offset_bps=(),
        min_layer_sep_bps=MIN_SEP_BPS,
        l0_inv_widen_bps=L0_INV_WIDEN,
        early_soft_frac=float(arm.early_soft_frac),
        max_same_side_non_ro=2,
        inv_outer_first=False,
        as_gamma=0.1,
        as_kappa=0.17,
        as_kappa_width=True,
    )
    return MarketMakerEngine(cfg)


def run_arm(
    arm: ArmSpec,
    trades: list[Any],
    bars: list[Bar],
    *,
    equity_usd: float,
    mid_ref: float,
    maker_fee_bps: float,
    taker_fee_bps: float,
) -> dict[str, Any]:
    if len(trades) < 200:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_tape"}

    sizing = usd_knobs(
        equity_usd, mid_ref,
        util_frac=UTIL_FRAC, sleeve_frac=SLEEVE_FRAC,
        clip_usd_frac=CLIP_USD_FRAC, max_clip_usd=MAX_CLIP_USD,
        hard_net_usd_frac=float(arm.hard_net_usd_frac),
        max_clip_coin=MAX_CLIP_COIN, size_decimals=SIZE_DECIMALS,
    )
    clip = float(arm.clip_coin) if arm.clip_coin is not None else float(sizing.clip_coin)
    hard = float(sizing.max_net_delta_coin)
    max_pos = float(sizing.max_position_coin)
    soft = hard * SOFT_FRAC
    floor = fee_floor_bps(maker_fee_bps, float(arm.fee_buffer_bps))

    spec = catalog_from_symbols([SYMBOL])[0]
    eng = engine_for(arm, clip=clip, hard=hard, soft=soft, max_pos=max_pos, maker_fee_bps=maker_fee_bps)
    # Charge real exchange maker fee on fills (buffer is quote-width only).
    fee_rate = float(maker_fee_bps) * BPS
    trade_ts = [t.ts for t in trades]
    prices = [t.price for t in trades]
    t0 = trade_ts[0] + WARMUP_S
    t1 = trade_ts[-1] - max(MARKOUT_S) - 1.0
    if t1 <= t0 + 60:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_usable"}

    pos = cash = cash_gross = 0.0
    fills: list[dict[str, Any]] = []
    mo1: list[float] = []
    mo5: list[float] = []
    inv_path_ts: list[float] = []
    inv_path: list[float] = []
    eq_ts: list[float] = []
    eq_vals: list[float] = []
    eq_gross_vals: list[float] = []
    signal_ts: list[float] = []
    signal_band: list[str] = []
    signal_blank: list[int] = []
    two_sided = blank_steps = quote_steps = 0
    band_ok = band_soft = band_hard = hard_events = 0
    fee_paid = 0.0
    half_samples: list[float] = []
    half_below_floor = join_mode = behind_mode = mode_obs = 0

    sticky: list[QuoteLayer] = []
    sticky_mid: float | None = None
    force_requote = True
    decision_ts = math.ceil(t0 / QUOTE_INTERVAL_S) * QUOTE_INTERVAL_S

    while decision_ts < t1:
        hist_end = bisect.bisect_left(trade_ts, decision_ts)
        if hist_end < 1:
            decision_ts += QUOTE_INTERVAL_S
            continue
        mid = prices[hist_end - 1]
        if mid <= 0:
            decision_ts += QUOTE_INTERVAL_S
            continue

        need = force_requote or sticky_mid is None or not sticky
        if sticky_mid is not None and sticky_mid > 0:
            if abs(mid - sticky_mid) / sticky_mid * 1e4 >= MID_FOLLOW_BPS:
                need = True

        half = max(TICK, mid * 2e-4)
        bid, ask = mid - half, mid + half
        book_spread_bps = (ask - bid) / mid * 1e4 if mid > 0 else 0.0
        hist_bars = _asof_bars(bars, decision_ts, WICK_LOOKBACK)
        stink_bid, stink_ask = wick_levels(hist_bars, mid) if hist_bars else (None, None)

        intent = eng.compute_quotes(
            spec, bid=bid, ask=ask, spot=mid, position_size=pos,
            n_instruments=1, portfolio_net_delta=pos, equity_coin=equity_usd / mid,
            stink_bid_px=stink_bid, stink_ask_px=stink_ask,
        )
        if need:
            sticky = list(intent.bids) + list(intent.asks)
            sticky_mid = mid
            force_requote = False
            if intent.no_trade or intent.flatten_required:
                sticky = []

        quote_steps += 1
        band = str(intent.band or "ok")
        if band == "ok":
            band_ok += 1
        elif band == "soft":
            band_soft += 1
        elif band == "hard":
            band_hard += 1
            hard_events += 1

        for ly in sticky:
            if mid <= 0:
                continue
            dist = abs(ly.price - mid) / mid * 1e4
            half_samples.append(dist)
            if dist + 1e-9 < floor:
                half_below_floor += 1
            if dist <= 0.5 * book_spread_bps + 0.75:
                join_mode += 1
            else:
                behind_mode += 1
            mode_obs += 1

        n_bid = sum(1 for ly in sticky if ly.side == "buy")
        n_ask = sum(1 for ly in sticky if ly.side == "sell")
        is_blank = n_bid == 0 and n_ask == 0
        if is_blank:
            blank_steps += 1
        if n_bid > 0 and n_ask > 0:
            two_sided += 1
        signal_ts.append(decision_ts)
        signal_band.append(band)
        signal_blank.append(1 if is_blank else 0)

        interval_end = min(t1, decision_ts + QUOTE_INTERVAL_S)
        i0 = bisect.bisect_left(trade_ts, decision_ts)
        i1 = bisect.bisect_left(trade_ts, interval_end)
        pending = list(sticky)
        filled_keys: set[tuple[str, float, int]] = set()
        filled_any = False

        for tr in trades[i0:i1]:
            rem: list[QuoteLayer] = []
            for ly in pending:
                key = (ly.side, round(ly.price, 8), int(ly.layer))
                if key in filled_keys:
                    continue
                fillable = (
                    (ly.side == "buy" and tr.side == "sell" and tr.price <= ly.price - TICK)
                    or (ly.side == "sell" and tr.side == "buy" and tr.price >= ly.price + TICK)
                )
                if not fillable:
                    rem.append(ly)
                    continue
                notional = ly.size * ly.price
                fee = notional * fee_rate
                fee_paid += fee
                if ly.side == "buy":
                    cash -= notional + fee
                    cash_gross -= notional
                    pos += ly.size
                    signed_mo = +1.0
                else:
                    cash += notional - fee
                    cash_gross += notional
                    pos -= ly.size
                    signed_mo = -1.0
                filled_keys.add(key)
                filled_any = True
                p1 = _price_at(tr.ts + 1.0, trade_ts, prices)
                p5 = _price_at(tr.ts + 5.0, trade_ts, prices)
                if p1 is not None:
                    mo1.append(signed_mo * (p1 - ly.price) / ly.price * 1e4)
                if p5 is not None:
                    mo5.append(signed_mo * (p5 - ly.price) / ly.price * 1e4)
                fills.append({"ts": tr.ts, "side": ly.side, "px": ly.price, "sz": ly.size, "fee": fee, "band": band})
            pending = rem
            sticky = pending
            inv_path_ts.append(tr.ts)
            inv_path.append(pos)
            eq_ts.append(tr.ts)
            eq_vals.append(cash + pos * tr.price)
            eq_gross_vals.append(cash_gross + pos * tr.price)
            if abs(pos) >= hard - 1e-15:
                hard_events += 1
                sticky = []
                force_requote = True
                break

        if filled_any:
            force_requote = True
        inv_path_ts.append(decision_ts)
        inv_path.append(pos)
        eq_ts.append(decision_ts)
        eq_vals.append(cash + pos * mid)
        eq_gross_vals.append(cash_gross + pos * mid)
        decision_ts += QUOTE_INTERVAL_S

    last_mid = prices[-1]
    fee_adj_eq = cash + pos * last_mid
    gross_eq = cash_gross + pos * last_mid
    n_fills = len(fills)
    notional = sum(float(f["px"]) * float(f["sz"]) for f in fills)
    max_abs_net = max((abs(x) for x in inv_path), default=0.0)
    time_two_sided = two_sided / max(1, quote_steps)
    time_blank = blank_steps / max(1, quote_steps)
    time_soft = band_soft / max(1, quote_steps)
    sharpe_stats = _sharpe_from_equity(eq_ts, eq_vals)
    sharpe_gross = _sharpe_from_equity(eq_ts, eq_gross_vals)
    n_sig = len(signal_band)
    idxs = [round(j * (n_sig - 1) / 95) for j in range(96)] if n_sig > 96 else list(range(n_sig))

    return {
        "arm": arm.name, "status": "ok", "note": arm.note,
        "early_soft_frac": arm.early_soft_frac,
        "hard_net_usd_frac": arm.hard_net_usd_frac,
        "fee_buffer_bps": arm.fee_buffer_bps,
        "fee_floor_bps": floor,
        "maker_fee_bps": maker_fee_bps,
        "taker_fee_bps": taker_fee_bps,
        "clip_coin": clip, "soft_band": soft, "hard_band": hard, "max_pos": max_pos,
        "sleeve_usd": sizing.sleeve_usd, "hard_net_usd": sizing.hard_net_usd,
        "n_trades_tape": len(trades), "n_quote_steps": quote_steps, "n_fills": n_fills,
        "fills_per_hour": n_fills / max(1e-9, (trade_ts[-1] - trade_ts[0]) / 3600.0),
        "notional_traded": notional, "max_abs_net": max_abs_net,
        "inv_prog_peak": max_abs_net / soft if soft > 0 else 0.0,
        "final_net": pos, "time_two_sided": time_two_sided, "time_blank": time_blank,
        "time_soft": time_soft, "hard_events": hard_events,
        "fee_paid": fee_paid, "fee_drag_usd": fee_paid,
        "gross_equity": gross_eq, "fee_adj_equity": fee_adj_eq, "equity": fee_adj_eq,
        "fee_vs_gross": fee_adj_eq - gross_eq,
        "fee_bps_on_notional": (fee_paid / notional * 1e4) if notional else None,
        "sharpe": sharpe_stats.get("sharpe"), "sharpe_gross": sharpe_gross.get("sharpe"),
        "max_dd": sharpe_stats.get("max_dd"),
        "markout_1s_mean": _mean(mo1), "markout_5s_mean": _mean(mo5),
        "markout_1s_n": len(mo1), "markout_5s_n": len(mo5),
        "band_counts": {"ok": band_ok, "soft": band_soft, "hard": band_hard},
        "quote_width": {
            "half_bps_mean": _mean(half_samples),
            "pct_half_below_fee_floor": half_below_floor / max(1, len(half_samples)) if half_samples else None,
            "pct_join_like": join_mode / max(1, mode_obs),
            "pct_behind_like": behind_mode / max(1, mode_obs),
            "fee_floor_bps": floor,
        },
        "fee_negative": bool(fee_adj_eq < -1e-12),
        "equity_curve": _downsample(eq_ts, eq_vals),
        "equity_curve_gross": _downsample(eq_ts, eq_gross_vals),
        "inventory_path": _downsample(inv_path_ts, inv_path, n=96),
        "signal": {
            "ts": [signal_ts[i] for i in idxs] if signal_ts else [],
            "band": [signal_band[i] for i in idxs] if signal_band else [],
            "blank": {"ts": [signal_ts[i] for i in idxs] if signal_ts else [],
                      "values": [float(signal_blank[i]) for i in idxs] if signal_blank else []},
            "pct_soft": time_soft, "pct_blank": time_blank, "pct_two_sided": time_two_sided,
        },
        "fills_tape": [
            {"ts": f["ts"], "side": f["side"], "px": f["px"], "sz": f["sz"], "fee": f["fee"], "band": f["band"]}
            for f in fills[:500]
        ],
        "tape_start": datetime.fromtimestamp(trade_ts[0], tz=timezone.utc).isoformat(),
        "tape_end": datetime.fromtimestamp(trade_ts[-1], tz=timezone.utc).isoformat(),
    }

def verdict_for(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    live = rows.get("eth_live_now") or {}
    if live.get("status") != "ok":
        return {"verdict": "FAIL", "live_applied": False, "reason": "eth_live_now blocked", "winner": None}

    candidates = [
        n for n in ("eth_hygiene_fee3", "eth_hygiene_fee2", "eth_hygiene", "eth_hygiene_lean")
        if (rows.get(n) or {}).get("status") == "ok"
    ]
    if not candidates:
        return {"verdict": "FAIL", "live_applied": False, "reason": "no hygiene candidates", "winner": None}

    def beats(cand: dict[str, Any]) -> tuple[bool, bool, float, float]:
        eq_ok = float(cand["fee_adj_equity"]) > float(live["fee_adj_equity"]) + 1e-12
        sh_l, sh_c = live.get("sharpe"), cand.get("sharpe")
        sh_ok = sh_c is not None and sh_l is not None and float(sh_c) > float(sh_l) + 1e-12
        return eq_ok, sh_ok, float(cand["fee_adj_equity"]), float(sh_c or -1e18)

    passers = []
    for name in candidates:
        eq_ok, sh_ok, eq, sh = beats(rows[name])
        if eq_ok and sh_ok:
            passers.append((name, eq, sh))

    live_eq = float(live["fee_adj_equity"])
    tight_fee_note = (
        f"eth_live_now fee_adj={live_eq:+.4f} gross={float(live.get('gross_equity') or 0):+.4f} "
        f"fee_drag={float(live.get('fee_drag_usd') or 0):.4f} "
        f"maker={live.get('maker_fee_bps')} buffer={live.get('fee_buffer_bps')} "
        f"floor={live.get('fee_floor_bps')}bps — "
        + ("FEE-NEGATIVE on this tape (tight buffer)." if live.get("fee_negative")
           else "not fee-negative on fee-adj equity alone.")
    )

    scan = {
        n: {
            "equity": rows[n]["fee_adj_equity"], "sharpe": rows[n].get("sharpe"),
            "fee_buffer": rows[n].get("fee_buffer_bps"), "fee_floor": rows[n].get("fee_floor_bps"),
            "fee_negative": rows[n].get("fee_negative"),
            **dict(zip(("beats_equity", "beats_sharpe"), beats(rows[n])[:2])),
        }
        for n in candidates
    }

    if passers:
        prefer = [p for p in passers if p[0] == "eth_hygiene_fee3"]
        winner = prefer[0] if prefer else max(passers, key=lambda x: (x[1], x[2]))
        name, eq, sh = winner
        return {
            "verdict": "PASS", "live_applied": False, "winner": name,
            "beats_equity": True, "beats_sharpe": True,
            "delta_equity": eq - live_eq,
            "delta_sharpe": float(sh) - float(live.get("sharpe") or 0.0),
            "summary": (
                f"PASS: {name} beats eth_live_now on equity+Sharpe "
                f"(Δeq={eq - live_eq:+.4f}). Research only — do not apply LIVE."
            ),
            "tight_quoting_fee_note": tight_fee_note, "candidate_scan": scan,
        }

    ranked = sorted(
        candidates,
        key=lambda n: (float(rows[n]["fee_adj_equity"]), float(rows[n].get("sharpe") or -1e18)),
        reverse=True,
    )
    best = ranked[0]
    eq_ok, sh_ok, eq, sh = beats(rows[best])
    return {
        "verdict": "FAIL", "live_applied": False, "winner": best,
        "beats_equity": eq_ok, "beats_sharpe": sh_ok,
        "delta_equity": eq - live_eq,
        "delta_sharpe": (float(sh) - float(live.get("sharpe") or 0.0)) if rows[best].get("sharpe") is not None else None,
        "summary": (
            f"FAIL: no hygiene(+fee) arm beats eth_live_now on both equity+Sharpe "
            f"(best={best} eq={eq:+.4f} vs live {live_eq:+.4f})."
        ),
        "tight_quoting_fee_note": tight_fee_note, "candidate_scan": scan,
    }


def write_md(payload: dict[str, Any], path: Path) -> None:
    verd = payload["verdict"]
    live_stats = payload.get("live_stats") or {}
    fees = payload.get("fees") or {}
    q = live_stats.get("quotes_pf") or {}
    inv = live_stats.get("inventory") or {}
    mo = live_stats.get("markouts") or {}
    fills = live_stats.get("fills") or {}
    fd = live_stats.get("fee_drag") or {}
    lines = [
        "# ETH hygiene + fee-buffer equity bake-off",
        "",
        f"**Verdict: {verd.get('verdict')}** — winner=`{verd.get('winner')}` — live_applied=`False`",
        "",
        verd.get("summary") or "",
        "",
        verd.get("tight_quoting_fee_note") or "",
        "",
        "## Fee ground truth (exchange)",
        "",
        f"- Maker/taker: **{fees.get('maker_fee_bps')} / {fees.get('taker_fee_bps')} bps**",
        f"- Source: `{(fees.get('exchange') or {}).get('source')}` "
        f"schedule=`{(fees.get('exchange') or {}).get('schedule_name')}` "
        f"volume_usd=`{(fees.get('exchange') or {}).get('volume_usd')}`",
        f"- LIVE buffer: **{fees.get('live_fee_buffer_bps')}** → floor "
        f"**{fees.get('live_fee_floor_bps')}** bps (= maker + buffer)",
        f"- Cross-check: `{fees.get('sources')}`",
        "",
        "## LIVE ETH stats (ClickHouse)",
        "",
        f"- Window: `{live_stats.get('window')}`",
        f"- Equity avg: `${live_stats.get('equity_avg_usd')}`",
        f"- Fills n=`{fills.get('n')}` clip≈`{fills.get('clip_mean')}` "
        f"notional=`{fills.get('notional_usd')}` maker/taker=`{fills.get('maker_n')}/{fills.get('taker_n')}`",
        f"- Fee drag: `${fd.get('fee_usd')}` ({fd.get('fee_bps_on_notional')} bps on notional)",
        f"- Quotes: blank=`{q.get('pct_blank')}` hedge=`{q.get('pct_hedge_mode')}` "
        f"two-sided=`{q.get('pct_two_sided')}` join=`{q.get('pct_join')}` behind=`{q.get('pct_behind')}`",
        f"- half_bps mean=`{q.get('half_bps_mean')}` half−floor=`{q.get('half_minus_floor_mean')}` "
        f"pct_below_floor=`{q.get('pct_half_below_fee_floor')}`",
        f"- max|net| (PF+FF)=`{inv.get('max_abs_net')}` m1=`{mo.get('m1_mean')}` m5=`{mo.get('m5_mean')}`",
        "",
        "## Sim table (PF_ETHUSD tick; PnL charges real maker fee)",
        "",
        "| Arm | soft | hard_f | buf | floor | clip | fills | notional | max|net| | %2side | m1 | m5 | gross | fee$ | equity | Sharpe |",
        "|-----|-----:|-------:|----:|------:|-----:|------:|---------:|--------:|-------:|---:|---:|------:|-----:|-------:|-------:|",
    ]
    for name in ARM_ORDER:
        row = (payload.get("arms") or {}).get(name) or {}
        if row.get("status") != "ok":
            lines.append(f"| {name} | blocked ||||||||||||||")
            continue
        m1, m5, sh = row.get("markout_1s_mean"), row.get("markout_5s_mean"), row.get("sharpe")
        lines.append(
            "| {arm} | {es:.2f} | {hf:.2f} | {buf:.0f} | {fl:.0f} | {clip:.4g} | {nf} | {notional:.1f} | "
            "{mn:.5g} | {ts:.0%} | {m1} | {m5} | {gross:+.3f} | {fee:.3f} | {eq:+.3f} | {sh} |".format(
                arm=name, es=row["early_soft_frac"], hf=row["hard_net_usd_frac"],
                buf=row["fee_buffer_bps"], fl=row["fee_floor_bps"], clip=row["clip_coin"],
                nf=row["n_fills"], notional=row["notional_traded"], mn=row["max_abs_net"],
                ts=row["time_two_sided"],
                m1=f"{m1:+.2f}" if m1 is not None else "n/a",
                m5=f"{m5:+.2f}" if m5 is not None else "n/a",
                gross=row.get("gross_equity") or 0.0, fee=row.get("fee_drag_usd") or 0.0,
                eq=row["fee_adj_equity"], sh=f"{sh:.2f}" if sh is not None else "n/a",
            )
        )
    lines.extend([
        "",
        "## PASS rule",
        "",
        "Hygiene(+fee) must beat `eth_live_now` on **fee-adj equity AND Sharpe**. "
        "Primary fee candidate: `eth_hygiene_fee3` (buffer 3 on real maker → floor≈5).",
        "",
        "### Documented knobs (do **not** apply yet)",
        "",
        "```",
        "KRAKEN_MM_EARLY_SOFT_FRAC=0.5",
        "KRAKEN_MM_HARD_NET_USD_FRAC=0.50",
        "KRAKEN_MM_FEE_BUFFER_BPS=3   # LIVE ETH is 1; maker stays exchange 2.0",
        "```",
        "",
        "## Artifacts",
        "",
        f"- `{JSON_OUT.relative_to(REPO)}`",
        f"- `{MD_OUT.relative_to(REPO)}`",
        f"- `{PNG_OUT.relative_to(REPO)}`",
        f"- `{SERIES_OUT.relative_to(REPO)}`",
        f"- `{FEES_OUT.relative_to(REPO)}`",
        "- `notebooks/kraken_eth_hygiene_equity.ipynb`",
        "",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_summary(payload: dict[str, Any], path: Path) -> None:
    arms = payload.get("arms") or {}
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))
    colors = {
        "eth_live_now": "#1f77b4", "eth_hygiene": "#2ca02c",
        "eth_hygiene_fee2": "#9467bd", "eth_hygiene_fee3": "#d62728",
        "eth_hygiene_lean": "#ff7f0e",
    }
    ax = axes[0, 0]
    for name, color in colors.items():
        curve = (arms.get(name) or {}).get("equity_curve") or {}
        if curve.get("ts"):
            ax.plot(curve["ts"], curve["values"], label=name, color=color, lw=1.3)
    ax.axhline(0.0, color="k", lw=0.6, alpha=0.4)
    ax.set_title("Fee-adj equity (real maker charged)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    for name, color in colors.items():
        inv = (arms.get(name) or {}).get("inventory_path") or {}
        if inv.get("ts"):
            ax.plot(inv["ts"], inv["values"], label=name, color=color, lw=1.1)
    ax.set_title("Sim inventory")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    names, eqs, fees, gross = [], [], [], []
    for name in ARM_ORDER:
        row = arms.get(name) or {}
        if row.get("status") != "ok":
            continue
        names.append(name.replace("eth_", ""))
        eqs.append(float(row.get("fee_adj_equity") or 0.0))
        fees.append(-float(row.get("fee_drag_usd") or 0.0))
        gross.append(float(row.get("gross_equity") or 0.0))
    x = list(range(len(names)))
    ax.bar([i - 0.2 for i in x], gross, width=0.25, label="gross", color="#7f7f7f")
    ax.bar(x, eqs, width=0.25, label="fee-adj", color="#1f77b4")
    ax.bar([i + 0.2 for i in x], fees, width=0.25, label="-fee drag", color="#d62728")
    ax.axhline(0.0, color="k", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_title("Gross vs fee drag vs fee-adj")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    live_inv = ((payload.get("live_stats") or {}).get("inventory") or {}).get("path") or {}
    if live_inv.get("ts"):
        ax.plot(live_inv["ts"], live_inv["values"], color="#d62728", lw=1.4)
    ax.set_title("LIVE ETH net inventory (PF+FF)")
    ax.grid(True, alpha=0.3)

    fees = payload.get("fees") or {}
    fig.suptitle(
        f"ETH hygiene+fee — {payload.get('verdict', {}).get('verdict')} "
        f"winner={payload.get('verdict', {}).get('winner')} | "
        f"maker={fees.get('maker_fee_bps')}/taker={fees.get('taker_fee_bps')} bps",
        fontsize=11,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--trade-pages", type=int, default=DEFAULT_PAGES)
    ap.add_argument("--refresh-tape", action="store_true")
    ap.add_argument("--skip-live", action="store_true")
    args = ap.parse_args()
    pages = 40 if args.smoke else max(40, int(args.trade_pages))
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("fetching Kraken Futures fee schedule / account tier…")
    exchange = fetch_exchange_fees()
    print(
        f"  exchange maker={exchange.get('maker_bps')} taker={exchange.get('taker_bps')} "
        f"src={exchange.get('source')} vol={exchange.get('volume_usd')} gaps={exchange.get('gaps')}"
    )

    crosscheck = None
    live_stats: dict[str, Any] = {}
    client = None
    if not args.skip_live:
        try:
            client = ch_client()
            crosscheck = fetch_ch_fee_crosscheck(client)
            print(f"  CH crosscheck: {crosscheck}")
        except Exception as exc:  # noqa: BLE001
            print(f"  WARN CH crosscheck: {exc}")

    fee_info = resolve_sim_fees(exchange, crosscheck)
    FEES_OUT.write_text(json.dumps({"exchange": exchange, "sim_fees": fee_info}, indent=2, default=str) + "\n", encoding="utf-8")
    maker = float(fee_info["maker_fee_bps"])
    taker = float(fee_info["taker_fee_bps"])
    print(
        f"  SIM uses maker={maker} taker={taker} live_buffer={FEE_BUFFER_LIVE} "
        f"live_floor={fee_info['live_fee_floor_bps']}"
    )

    if client is not None and not args.skip_live:
        print("collecting LIVE ETH ClickHouse stats…")
        try:
            live_stats = collect_live_stats(client, fee_info)
            q = live_stats.get("quotes_pf") or {}
            fd = live_stats.get("fee_drag") or {}
            print(
                f"  fills={live_stats.get('fills', {}).get('n')} fee$={fd.get('fee_usd')} "
                f"join={q.get('pct_join')} behind={q.get('pct_behind')} "
                f"half-floor={q.get('half_minus_floor_mean')}"
            )
        except Exception as exc:  # noqa: BLE001
            live_stats = {"error": str(exc)}
            print(f"  WARN live stats: {exc}")

    print(f"loading PF_ETHUSD trades pages={pages}…")
    trades, tape_src = load_or_fetch_trades(SYMBOL, max_pages=pages, refresh=bool(args.refresh_tape))
    print(f"trades n={len(trades)} src={tape_src}")
    bars = fetch_ohlc(SYMBOL)
    ohlc_src = "kraken_1m"
    if not bars:
        bars = bars_from_trades(trades)
        ohlc_src = "synthetic_from_trades"
    print(f"ohlc n={len(bars)} src={ohlc_src}")

    mid_ref = float(trades[len(trades) // 2].price) if trades else 2400.0
    equity_usd = float(live_stats.get("equity_avg_usd") or 397.0)
    if equity_usd <= 0:
        equity_usd = 397.0

    arms_spec = [
        ArmSpec("eth_live_now", 0.0, LIVE_HARD_FRAC, None, 1.0,
                "LIVE mirror: soft=0, hard=0.75, fee_buf=1 on real maker"),
        ArmSpec("eth_hygiene", 0.5, HYGIENE_HARD_FRAC, None, 1.0,
                "hygiene only: soft=0.5, hard=0.50, fee_buf=1"),
        ArmSpec("eth_hygiene_fee2", 0.5, HYGIENE_HARD_FRAC, None, 2.0,
                "hygiene + fee_buf=2 (floor=maker+2)"),
        ArmSpec("eth_hygiene_fee3", 0.5, HYGIENE_HARD_FRAC, None, 3.0,
                "hygiene + fee_buf=3 (floor=maker+3≈5) PRIMARY+FEE"),
        ArmSpec("eth_hygiene_lean", 0.5, HYGIENE_HARD_FRAC, 0.001, 1.0,
                "hygiene + lean clip 0.001"),
    ]

    arm_rows: dict[str, dict[str, Any]] = {}
    for arm in arms_spec:
        print(f"running {arm.name}…")
        row = run_arm(
            arm, trades, bars, equity_usd=equity_usd, mid_ref=mid_ref,
            maker_fee_bps=maker, taker_fee_bps=taker,
        )
        arm_rows[arm.name] = row
        if row.get("status") == "ok":
            print(
                f"  fills={row['n_fills']} eq={row['fee_adj_equity']:+.4f} "
                f"gross={row['gross_equity']:+.4f} fee={row['fee_drag_usd']:.4f} "
                f"sharpe={row.get('sharpe')} floor={row['fee_floor_bps']} "
                f"max|net|={row['max_abs_net']:.5g}"
            )
        else:
            print(f"  blocked: {row.get('blocker')}")

    verd = verdict_for(arm_rows)
    print(f"verdict={verd['verdict']}: {verd.get('summary')}")

    payload = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "elapsed_s": time.time() - t_start,
        "symbol": SYMBOL,
        "live_applied": False,
        "fees": fee_info,
        "sizing": {
            "equity_usd": equity_usd, "mid_ref": mid_ref,
            "util_frac": UTIL_FRAC, "sleeve_frac": SLEEVE_FRAC,
            "maker_fee_bps": maker, "taker_fee_bps": taker,
            "live_fee_buffer_bps": FEE_BUFFER_LIVE,
        },
        "tape": {
            "symbol": SYMBOL, "n_trades": len(trades), "source": tape_src,
            "ohlc_source": ohlc_src, "pages": pages,
            "start": arm_rows.get("eth_live_now", {}).get("tape_start"),
            "end": arm_rows.get("eth_live_now", {}).get("tape_end"),
        },
        "live_stats": live_stats,
        "arms": arm_rows,
        "verdict": verd,
        "recommended_env_if_pass": {
            "KRAKEN_MM_EARLY_SOFT_FRAC": "0.5",
            "KRAKEN_MM_HARD_NET_USD_FRAC": "0.50",
            "KRAKEN_MM_FEE_BUFFER_BPS": "3",
            "KRAKEN_MM_MAKER_FEE_BPS": str(maker),
        },
        "sensitivity_notes": {
            "fee_buffer": "1 (LIVE) vs 2 vs 3 on top of real exchange maker",
            "clip_lean": "eth_hygiene_lean uses 0.001 vs ~0.002",
        },
    }

    summary = json.loads(json.dumps(payload, default=str))
    if isinstance(summary.get("live_stats"), dict):
        fills_block = summary["live_stats"].get("fills")
        if isinstance(fills_block, dict):
            fills_block.pop("rows", None)
    for arm in summary.get("arms", {}).values():
        arm.pop("fills_tape", None)

    JSON_OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    SERIES_OUT.write_text(
        json.dumps(
            {
                "fees": fee_info,
                "live_inventory": (live_stats.get("inventory") or {}),
                "live_fills": (live_stats.get("fills") or {}).get("rows") or [],
                "live_fee_drag": live_stats.get("fee_drag"),
                "live_quotes": live_stats.get("quotes_pf"),
                "arms": {
                    k: {
                        "equity_curve": v.get("equity_curve"),
                        "equity_curve_gross": v.get("equity_curve_gross"),
                        "inventory_path": v.get("inventory_path"),
                        "signal": v.get("signal"),
                        "fills_tape": v.get("fills_tape"),
                        "band_counts": v.get("band_counts"),
                        "quote_width": v.get("quote_width"),
                        "fee_drag_usd": v.get("fee_drag_usd"),
                        "gross_equity": v.get("gross_equity"),
                        "fee_adj_equity": v.get("fee_adj_equity"),
                    }
                    for k, v in arm_rows.items()
                },
            },
            indent=2, default=str,
        ) + "\n",
        encoding="utf-8",
    )
    write_md(payload, MD_OUT)
    plot_summary(payload, PNG_OUT)
    print(f"wrote {JSON_OUT}")
    print(f"wrote {MD_OUT}")
    print(f"wrote {PNG_OUT}")
    print(f"wrote {SERIES_OUT}")
    print(f"wrote {FEES_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
