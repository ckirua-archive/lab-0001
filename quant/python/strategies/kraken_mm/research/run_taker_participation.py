#!/usr/bin/env python3
"""Research-only taker exit/participation replay for Kraken BTC MM.

Reads public candles and ClickHouse market-data/telemetry. It never imports the
live runner or calls an authenticated Kraken endpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SYMBOLS = ("PF_XBTUSD", "FF_XBTUSD_260925", "FF_XBTUSD_261225")
DATED = SYMBOLS[1:]
MAKER_FEE_BPS = 2.0
TAKER_FEE_BPS = 5.0
EXIT_HORIZON_MIN = 5
PARTICIPATION_HORIZON_MIN = 30
EPS = 1e-12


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


def client() -> Any:
    from clickhouse_driver import Client

    load_dotenv()
    return Client(
        host=os.environ["CLICKHOUSE_HOST"],
        port=int(os.environ.get("CLICKHOUSE_PORT", "9000")),
        user=os.environ.get("CLICKHOUSE_USER", "default"),
        password=os.environ.get("CLICKHOUSE_PASSWORD", ""),
        connect_timeout=10,
        send_receive_timeout=120,
    )


def percentile(xs: list[float], p: float) -> float | None:
    vals = sorted(x for x in xs if math.isfinite(x))
    if not vals:
        return None
    pos = (len(vals) - 1) * p
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    return vals[lo] * (hi - pos) + vals[hi] * (pos - lo)


def stats(xs: list[float]) -> dict[str, Any]:
    vals = [x for x in xs if math.isfinite(x)]
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "mean": statistics.fmean(vals),
        "median": statistics.median(vals),
        "p10": percentile(vals, 0.10),
        "p90": percentile(vals, 0.90),
        "positive_pct": 100.0 * sum(x > 0 for x in vals) / len(vals),
    }


def fetch_candles(symbol: str, start_s: int, end_s: int) -> list[dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    cursor = start_s
    while cursor <= end_s:
        qs = urllib.parse.urlencode({"from": cursor, "to": end_s, "count": 7000})
        url = f"https://futures.kraken.com/api/charts/v1/trade/{symbol}/1m?{qs}"
        req = urllib.request.Request(url, headers={"User-Agent": "kraken-mm-taker-research/1.0"})
        with urllib.request.urlopen(req, timeout=45) as response:
            payload = json.load(response)
        rows = payload.get("candles") or []
        if not rows:
            break
        for row in rows:
            ts = int(float(row["time"]) / (1000 if float(row["time"]) > 1e12 else 1))
            out[ts] = {
                "ts": float(ts),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row.get("volume") or 0.0),
            }
        nxt = max(out) + 60
        if nxt <= cursor or not payload.get("more_candles"):
            break
        cursor = nxt
    return [out[k] for k in sorted(out) if start_s <= k <= end_s]


def dated_bbo(ch: Any, symbol: str, start_ms: int, end_ms: int) -> dict[int, dict[str, float]]:
    query = """
    SELECT
        toUInt64(toStartOfMinute(fromUnixTimestamp64Milli(received_at_ms))) AS minute,
        argMax(JSONExtractFloat(bids_json, 1, 1), received_at_ms) AS bid,
        argMax(JSONExtractFloat(asks_json, 1, 1), received_at_ms) AS ask
    FROM kraken_eu.book_snapshots
    WHERE symbol = %(symbol)s
      AND book_kind = 'snapshot'
      AND received_at_ms BETWEEN %(start)s AND %(end)s
    GROUP BY minute
    ORDER BY minute
    """
    rows = ch.execute(query, {"symbol": symbol, "start": start_ms, "end": end_ms})
    out: dict[int, dict[str, float]] = {}
    for minute, bid, ask in rows:
        bid, ask = float(bid), float(ask)
        if bid <= 0 or ask <= bid:
            continue
        ts = int(minute)
        mid = 0.5 * (bid + ask)
        out[ts] = {
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "spread_bps": (ask - bid) / mid * 1e4,
        }
    return out


def telemetry(ch: Any) -> dict[str, Any]:
    fee_rows = ch.execute(
        """
        SELECT maker_fee_bps, taker_fee_bps, count()
        FROM kraken_mm.account_snapshots
        GROUP BY maker_fee_bps, taker_fee_bps
        """
    )
    hard_rows = ch.execute(
        """
        SELECT ts, net_delta
        FROM kraken_mm.account_snapshots
        WHERE abs(net_delta) >= 0.001
        ORDER BY ts
        """
    )
    hard_episodes = 0
    last_ts: datetime | None = None
    for ts, _ in hard_rows:
        if last_ts is None or (ts - last_ts).total_seconds() > 90:
            hard_episodes += 1
        last_ts = ts
    fills = ch.execute(
        """
        SELECT instrument, count(), countIf(liquidity IN ('M','maker')),
               min(ts), max(ts)
        FROM kraken_mm.fills
        WHERE instrument IN %(symbols)s
        GROUP BY instrument ORDER BY instrument
        """,
        {"symbols": list(SYMBOLS)},
    )
    flatten_markers = ch.execute(
        """
        SELECT count(), min(ts), max(ts)
        FROM kraken_mm.fills
        WHERE src = 'flatten' AND trade_id = 'flatten:max_net_delta'
        """
    )[0]
    spreads = ch.execute(
        """
        SELECT instrument, countIf(book_spread_bps > 0),
               quantileExact(0.5)(book_spread_bps),
               quantileExact(0.9)(book_spread_bps),
               quantileExact(0.99)(book_spread_bps)
        FROM kraken_mm.quote_snapshots
        WHERE instrument IN %(symbols)s AND book_spread_bps > 0
        GROUP BY instrument ORDER BY instrument
        """,
        {"symbols": list(SYMBOLS)},
    )
    return {
        "account_fee_fields": [
            {"maker_fee_bps": x[0], "taker_fee_bps": x[1], "rows": x[2]} for x in fee_rows
        ],
        "actual_hard_delta_rows": len(hard_rows),
        "actual_hard_delta_episodes_90s": hard_episodes,
        "flatten_markers": {
            "count": flatten_markers[0],
            "first": flatten_markers[1].isoformat() if flatten_markers[0] else None,
            "last": flatten_markers[2].isoformat() if flatten_markers[0] else None,
        },
        "fills": [
            {
                "instrument": x[0],
                "rows": x[1],
                "maker_rows": x[2],
                "first": x[3].isoformat(),
                "last": x[4].isoformat(),
            }
            for x in fills
        ],
        "live_quote_spreads_bps": {
            x[0]: {"n": x[1], "median": x[2], "p90": x[3], "p99": x[4]} for x in spreads
        },
    }


def candle_map(rows: list[dict[str, float]]) -> dict[int, dict[str, float]]:
    return {int(x["ts"]): x for x in rows}


def rolling_median(values: list[float]) -> float:
    return statistics.median(values)


def make_series(
    candles: dict[str, list[dict[str, float]]],
    bbos: dict[str, dict[int, dict[str, float]]],
    pf_spread_bps: float,
) -> dict[int, dict[str, Any]]:
    maps = {symbol: candle_map(rows) for symbol, rows in candles.items()}
    common = sorted(set(maps[SYMBOLS[0]]) & set(maps[SYMBOLS[1]]) & set(maps[SYMBOLS[2]]))
    out: dict[int, dict[str, Any]] = {}
    for ts in common:
        if any(ts not in bbos[symbol] for symbol in DATED):
            continue
        pf = maps[SYMBOLS[0]][ts]
        pf_mid = pf["close"]
        pf_half = pf_mid * pf_spread_bps / 2e4
        out[ts] = {
            "candles": {symbol: maps[symbol][ts] for symbol in SYMBOLS},
            "bbo": {
                SYMBOLS[0]: {
                    "bid": pf_mid - pf_half,
                    "ask": pf_mid + pf_half,
                    "mid": pf_mid,
                    "spread_bps": pf_spread_bps,
                },
                **{symbol: bbos[symbol][ts] for symbol in DATED},
            },
        }
    return out


def maker_exit_outcome(
    series: dict[int, dict[str, Any]], times: list[int], i: int, symbol: str, side: str
) -> dict[str, Any] | None:
    now = series[times[i]]
    bbo = now["bbo"][symbol]
    mid0 = bbo["mid"]
    limit_px = bbo["ask"] if side == "long" else bbo["bid"]
    through = limit_px * (1.00005 if side == "long" else 0.99995)
    for j in range(i + 1, min(len(times), i + EXIT_HORIZON_MIN + 1)):
        candle = series[times[j]]["candles"][symbol]
        filled = candle["high"] > through if side == "long" else candle["low"] < through
        if filled:
            gross = (
                (limit_px - mid0) / mid0 * 1e4
                if side == "long"
                else (mid0 - limit_px) / mid0 * 1e4
            )
            return {"utility_bps": gross - MAKER_FEE_BPS, "filled": True, "wait_min": j - i}
    j = min(len(times) - 1, i + EXIT_HORIZON_MIN)
    if j <= i:
        return None
    terminal = series[times[j]]["bbo"][symbol]
    px = terminal["bid"] if side == "long" else terminal["ask"]
    gross = (px - mid0) / mid0 * 1e4 if side == "long" else (mid0 - px) / mid0 * 1e4
    return {
        "utility_bps": gross - TAKER_FEE_BPS - 1.0,
        "filled": False,
        "wait_min": j - i,
    }


def taker_exit_utility(bbo: dict[str, float], side: str) -> float:
    mid = bbo["mid"]
    px = bbo["bid"] if side == "long" else bbo["ask"]
    gross = (px - mid) / mid * 1e4 if side == "long" else (mid - px) / mid * 1e4
    return gross - TAKER_FEE_BPS - 1.0


def exit_study(series: dict[int, dict[str, Any]], symbol: str) -> dict[str, Any]:
    times = sorted(series)
    threshold = {SYMBOLS[0]: 8.0, SYMBOLS[1]: 12.0, SYMBOLS[2]: 12.0}[symbol]
    cooldown_until = 0
    history: list[tuple[int, bool]] = []
    events: list[dict[str, Any]] = []
    for i in range(5, len(times) - EXIT_HORIZON_MIN):
        ts = times[i]
        if ts < cooldown_until:
            continue
        now = series[ts]
        mid = now["bbo"][symbol]["mid"]
        old = series[times[i - 5]]["bbo"][symbol]["mid"]
        mom5 = (mid / old - 1.0) * 1e4
        if abs(mom5) < threshold:
            continue
        side = "long" if mom5 < 0 else "short"
        maker = maker_exit_outcome(series, times, i, symbol, side)
        if maker is None:
            continue
        taker = taker_exit_utility(now["bbo"][symbol], side)
        eligible_history = [filled for past_ts, filled in history if past_ts <= ts - 300]
        default_fill = {SYMBOLS[0]: 0.70, SYMBOLS[1]: 0.30, SYMBOLS[2]: 0.15}[symbol]
        pfill = (
            statistics.fmean(eligible_history[-100:])
            if len(eligible_history) >= 20
            else default_fill
        )
        past_returns: list[float] = []
        for k in range(max(1, i - 60), i):
            a = series[times[k - 1]]["bbo"][symbol]["mid"]
            b = series[times[k]]["bbo"][symbol]["mid"]
            past_returns.append(abs((b / a - 1.0) * 1e4))
        vol1 = percentile(past_returns, 0.90) or 0.0
        expected_wait_cost = abs(mom5) * 0.5 + vol1 * math.sqrt(EXIT_HORIZON_MIN) * (1 - pfill)
        crossing_cost = -taker
        c_take = expected_wait_cost > crossing_cost
        history.append((ts, bool(maker["filled"])))
        events.append(
            {
                "ts": ts,
                "day": datetime.fromtimestamp(ts, timezone.utc).date().isoformat(),
                "side": side,
                "momentum_5m_bps": mom5,
                "spread_bps": now["bbo"][symbol]["spread_bps"],
                "maker_utility_bps": maker["utility_bps"],
                "maker_filled": maker["filled"],
                "maker_wait_min": maker["wait_min"],
                "taker_utility_bps": taker,
                "c_take": c_take,
                "c_utility_bps": taker if c_take else maker["utility_bps"],
                "estimated_fill_probability": pfill,
                "expected_wait_cost_bps": expected_wait_cost,
                "crossing_cost_bps": crossing_cost,
            }
        )
        cooldown_until = ts + 30 * 60
    by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        by_day[event["day"]].append(event)
    return {
        "instrument": symbol,
        "event_definition": f"|past 5m momentum| >= {threshold:.0f} bps; 30m cooldown",
        "events": len(events),
        "days": len(by_day),
        "maker_fill_pct_5m": (
            100.0 * sum(e["maker_filled"] for e in events) / len(events) if events else None
        ),
        "policy_A_maker_then_terminal_liquidation_utility_bps": stats(
            [e["maker_utility_bps"] for e in events]
        ),
        "policy_B_immediate_emergency_taker_utility_bps": stats(
            [e["taker_utility_bps"] for e in events]
        ),
        "policy_C_expected_wait_gate_utility_bps": stats([e["c_utility_bps"] for e in events]),
        "policy_C_take_count": sum(e["c_take"] for e in events),
        "B_minus_A_bps": stats(
            [e["taker_utility_bps"] - e["maker_utility_bps"] for e in events]
        ),
        "C_minus_A_bps": stats([e["c_utility_bps"] - e["maker_utility_bps"] for e in events]),
        "daily_B_minus_A_mean_bps": {
            day: statistics.fmean(
                e["taker_utility_bps"] - e["maker_utility_bps"] for e in rows
            )
            for day, rows in by_day.items()
        },
        "events_detail": events,
    }


def participation_study(
    series: dict[int, dict[str, Any]], symbol: str, pf_spread_bps: float
) -> dict[str, Any]:
    times = sorted(series)
    residuals: list[float] = []
    events: list[dict[str, Any]] = []
    cooldown_until = 0
    for i, ts in enumerate(times):
        pf_mid = series[ts]["bbo"][SYMBOLS[0]]["mid"]
        future_mid = series[ts]["bbo"][symbol]["mid"]
        basis = (future_mid / pf_mid - 1.0) * 1e4
        residuals.append(basis)
        if i < 360 or i + PARTICIPATION_HORIZON_MIN >= len(times) or ts < cooldown_until:
            continue
        fair = rolling_median(residuals[max(0, i - 360) : i])
        dislocation = basis - fair
        dated_spread = series[ts]["bbo"][symbol]["spread_bps"]
        prior_abs_pf_returns: list[float] = []
        for k in range(max(1, i - 120), i):
            p0 = series[times[k - 1]]["bbo"][SYMBOLS[0]]["mid"]
            p1 = series[times[k]]["bbo"][SYMBOLS[0]]["mid"]
            prior_abs_pf_returns.append(abs((p1 / p0 - 1.0) * 1e4))
        latency = (percentile(prior_abs_pf_returns, 0.90) or 0.0) / math.sqrt(60)
        dated_slippage = min(5.0, max(1.0, dated_spread * 0.05))
        entry_cost = (
            dated_spread / 2
            + pf_spread_bps / 2
            + 2 * TAKER_FEE_BPS
            + 0.5
            + dated_slippage
            + latency
        )
        roundtrip_cost = 2 * entry_cost
        buffer = 8.0 if symbol == SYMBOLS[1] else 6.0
        if abs(dislocation) <= roundtrip_cost + buffer:
            continue
        exit_ts = times[i + PARTICIPATION_HORIZON_MIN]
        pf_exit = series[exit_ts]["bbo"][SYMBOLS[0]]["mid"]
        future_exit = series[exit_ts]["bbo"][symbol]["mid"]
        exit_basis = (future_exit / pf_exit - 1.0) * 1e4
        sign = 1.0 if dislocation > 0 else -1.0
        gross = sign * (basis - exit_basis)
        net = gross - roundtrip_cost
        events.append(
            {
                "ts": ts,
                "day": datetime.fromtimestamp(ts, timezone.utc).date().isoformat(),
                "basis_bps": basis,
                "lagged_fair_basis_bps": fair,
                "dislocation_bps": dislocation,
                "dated_spread_bps": dated_spread,
                "entry_cost_bps": entry_cost,
                "roundtrip_cost_bps": roundtrip_cost,
                "latency_buffer_bps": latency,
                "gross_convergence_30m_bps": gross,
                "net_30m_bps": net,
            }
        )
        cooldown_until = ts + PARTICIPATION_HORIZON_MIN * 60
    by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        by_day[event["day"]].append(event)
    return {
        "instrument": symbol,
        "fair_value": "lagged 6h rolling median of future/perp basis",
        "threshold": "abs(dislocation) > conservative two-leg taker round-trip cost + buffer",
        "buffer_bps": 8.0 if symbol == SYMBOLS[1] else 6.0,
        "events": len(events),
        "days": len(by_day),
        "net_30m_bps": stats([e["net_30m_bps"] for e in events]),
        "gross_convergence_30m_bps": stats([e["gross_convergence_30m_bps"] for e in events]),
        "entry_cost_bps": stats([e["entry_cost_bps"] for e in events]),
        "roundtrip_cost_bps": stats([e["roundtrip_cost_bps"] for e in events]),
        "dated_spread_bps_at_signal": stats([e["dated_spread_bps"] for e in events]),
        "daily_net_mean_bps": {
            day: statistics.fmean(e["net_30m_bps"] for e in rows) for day, rows in by_day.items()
        },
        "events_detail": events,
    }


def plot_summary(summary: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    names = list(summary["exit_studies"])
    a = [
        summary["exit_studies"][s]["B_minus_A_bps"].get("mean", 0.0)
        for s in names
    ]
    c = [
        summary["exit_studies"][s]["C_minus_A_bps"].get("mean", 0.0)
        for s in names
    ]
    x = range(len(names))
    axes[0].bar([v - 0.18 for v in x], a, width=0.36, label="B−A")
    axes[0].bar([v + 0.18 for v in x], c, width=0.36, label="C−A")
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_xticks(list(x), [s.replace("FF_XBTUSD_", "") for s in names])
    axes[0].set_ylabel("Mean utility improvement (bps)")
    axes[0].set_title("Emergency exit replay")
    axes[0].legend()

    pnames = list(summary["participation_studies"])
    vals = [
        summary["participation_studies"][s]["net_30m_bps"].get("mean", 0.0)
        for s in pnames
    ]
    axes[1].bar([s.replace("FF_XBTUSD_", "") for s in pnames], vals)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Mean after-fee net (bps)")
    axes[1].set_title("Two-leg taker basis participation")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def slim(summary: dict[str, Any]) -> dict[str, Any]:
    clean = json.loads(json.dumps(summary))
    for study in clean["exit_studies"].values():
        study.pop("events_detail", None)
    for study in clean["participation_studies"].values():
        study.pop("events_detail", None)
    return clean


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "out")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ch = client()
    coverage = ch.execute(
        """
        SELECT min(received_at_ms), max(received_at_ms)
        FROM kraken_eu.book_snapshots
        WHERE symbol IN %(symbols)s AND book_kind = 'snapshot'
        """,
        {"symbols": list(DATED)},
    )[0]
    start_ms, end_ms = int(coverage[0]), int(coverage[1])
    start_s = int(math.ceil(start_ms / 60000) * 60)
    end_s = int(math.floor(end_ms / 60000) * 60)
    bbos = {symbol: dated_bbo(ch, symbol, start_ms, end_ms) for symbol in DATED}
    telem = telemetry(ch)
    pf_live = telem["live_quote_spreads_bps"].get(SYMBOLS[0], {})
    pf_spread_bps = max(1.0, float(pf_live.get("p90") or 2.0))
    candles = {symbol: fetch_candles(symbol, start_s, end_s) for symbol in SYMBOLS}
    series = make_series(candles, bbos, pf_spread_bps)
    if len(series) < 1000:
        raise RuntimeError(f"insufficient aligned observations: {len(series)}")

    times = sorted(series)
    summary: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": "Kraken BTC taker exit and basis participation, research-only",
        "live_unchanged": True,
        "data": {
            "start": datetime.fromtimestamp(times[0], timezone.utc).isoformat(),
            "end": datetime.fromtimestamp(times[-1], timezone.utc).isoformat(),
            "aligned_minutes": len(times),
            "calendar_days": len(
                {datetime.fromtimestamp(ts, timezone.utc).date().isoformat() for ts in times}
            ),
            "book_source": "kraken_eu.book_snapshots, one-minute argMax of second snapshots",
            "candle_source": "Kraken public Charts API, 1m trade candles",
            "no_lookahead": True,
        },
        "fees_and_costs": {
            "maker_fee_bps": MAKER_FEE_BPS,
            "taker_fee_bps": TAKER_FEE_BPS,
            "source": "Kraken published Tier-1 futures schedule effective July 2026",
            "exit_extra_slippage_bps": 1.0,
            "pf_spread_assumption_bps": pf_spread_bps,
            "pf_spread_assumption_source": "p90 of LIVE quote snapshots; floor 1bp",
            "dated_slippage": "max(1bp, 5% of full spread), capped 5bp",
            "hedge_latency": "trailing p90 absolute PF 1m return / sqrt(60), no lookahead",
        },
        "telemetry": telem,
        "book_spreads_bps": {
            symbol: stats([row["spread_bps"] for row in bbos[symbol].values()])
            for symbol in DATED
        },
        "exit_studies": {symbol: exit_study(series, symbol) for symbol in SYMBOLS},
        "participation_studies": {
            symbol: participation_study(series, symbol, pf_spread_bps) for symbol in DATED
        },
    }
    full_path = args.out_dir / "kraken_taker_participation_events.json"
    summary_path = args.out_dir / "kraken_taker_participation_summary.json"
    plot_path = args.out_dir / "kraken_taker_participation.png"
    full_path.write_text(json.dumps(summary, indent=2, default=str))
    summary_path.write_text(json.dumps(slim(summary), indent=2, default=str))
    try:
        plot_summary(summary, plot_path)
    except Exception as exc:
        summary["plot_error"] = str(exc)
        summary_path.write_text(json.dumps(slim(summary), indent=2, default=str))
    print(json.dumps(slim(summary), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
