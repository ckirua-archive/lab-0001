#!/usr/bin/env python3
"""Causal L2 sweep/absorption event study and conservative outer-quote sim.

Data is read from native ClickHouse with ~/.env. Deribit inverse-future ``size``
is USD contract notional; it must not be multiplied by price.

Reproduce:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  /home/dev/.venvs/dev/bin/python research/run_stink_absorption_sim.py
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path("/home/dev/dev/lab/quant/python/strategies/deribit_mm")
ENV_PATH = Path.home() / ".env"
SYMBOL = "future:BTC-PERPETUAL"
TICK = 0.5
BP = 1e-4
MAKER_FEE_BPS = 1.5
TAKER_FEE_BPS = 3.5
ORDER_USD = 10.0
POST_ONLY_LATENCY_MS = 150
CONFIRM_MS = 2_000
MAX_DWELL_MS = 60_000
OUT_HORIZONS_MS = (1_000, 5_000, 15_000, 60_000)
SUMMARY_PATH = REPO / "research/stink_absorption_summary.json"
EVENTS_PATH = REPO / "research/stink_absorption_events.csv"
PLOT_PATH = REPO / "research/stink_absorption_event_study.png"
EQUITY_PATH = REPO / "research/stink_absorption_equity.png"


@dataclass(frozen=True)
class Book:
    ts: int
    bids: tuple[tuple[float, float], ...]
    asks: tuple[tuple[float, float], ...]

    @property
    def mid(self) -> float:
        return 0.5 * (self.bids[0][0] + self.asks[0][0])

    @property
    def spread_bps(self) -> float:
        return (self.asks[0][0] - self.bids[0][0]) / self.mid / BP

    @property
    def imbalance(self) -> float:
        bid = sum(x[1] for x in self.bids[:5])
        ask = sum(x[1] for x in self.asks[:5])
        return (bid - ask) / max(1.0, bid + ask)


@dataclass(frozen=True)
class Trade:
    ts: int
    price: float
    size_usd: float
    side: str


@dataclass
class SweepEvent:
    event_id: int
    sweep_ts: int
    confirm_ts: int
    side: str
    direction: int
    pre_mid: float
    confirm_mid: float
    boundary: float
    replenished: float
    depth_boundary: float
    gap_anchor: float
    wick_anchor: float
    sweep_usd: float
    consumed_usd: float
    levels: int
    sweep_depth_bps: float
    velocity_usd_s: float
    persistence: float
    replenish_ratio: float
    continuation_bps: float
    imbalance: float
    ofi: float
    spread_bps: float
    rv_60s_bps: float
    sign_concentration: float
    stress: bool
    split: str = ""
    r_1s: float = math.nan
    r_5s: float = math.nan
    r_15s: float = math.nan
    r_60s: float = math.nan
    mfe_60s: float = math.nan
    mae_60s: float = math.nan

    @property
    def quality(self) -> float:
        return (
            0.35 * min(1.0, self.persistence)
            + 0.25 * min(1.0, self.replenish_ratio)
            + 0.20 * min(1.0, self.sign_concentration)
            + 0.20 * min(1.0, self.levels / 4.0)
        )


@dataclass(frozen=True)
class Rule:
    min_usd: float
    min_levels: int
    min_persistence: float
    min_sign: float
    max_cont_rv: float
    min_bps: float
    max_bps: float
    anchor: str
    cancel_rv: float
    max_dwell_s: int
    tp_bps: float


def load_env() -> dict[str, str]:
    out: dict[str, str] = {}
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip().strip('"').strip("'")
    return out


def parse_levels(raw: str) -> tuple[tuple[float, float], ...]:
    try:
        values = json.loads(raw)
        return tuple((float(x["price"]), float(x["size"])) for x in values if float(x["size"]) > 0)
    except (TypeError, ValueError, KeyError, json.JSONDecodeError):
        return ()


def load_data(start_ms: int | None = None, end_ms: int | None = None) -> tuple[list[Book], list[Trade], dict]:
    from clickhouse_driver import Client

    env = load_env()
    client = Client(
        host=env["CLICKHOUSE_HOST"],
        port=int(env.get("CLICKHOUSE_PORT", "9000")),
        user=env["CLICKHOUSE_USER"],
        password=env["CLICKHOUSE_PASSWORD"],
        database="deribit_btc",
        connect_timeout=10,
        settings={"receive_timeout": 900, "max_block_size": 100_000},
    )
    lo, hi, n = client.execute(
        "SELECT min(received_at_ms), max(received_at_ms), count() "
        "FROM book_snapshots WHERE instrument_key=%(symbol)s",
        {"symbol": SYMBOL},
    )[0]
    start = max(int(lo), int(start_ms)) if start_ms else int(lo)
    end = min(int(hi), int(end_ms)) if end_ms else int(hi)
    t0 = time.time()
    rows = client.execute(
        """
        SELECT intDiv(coalesce(exchange_ts_ms, received_at_ms), 250) * 250 AS ts,
               argMax(bids_json, coalesce(exchange_ts_ms, received_at_ms)),
               argMax(asks_json, coalesce(exchange_ts_ms, received_at_ms))
        FROM book_snapshots
        WHERE instrument_key=%(symbol)s
          AND received_at_ms >= %(start)s AND received_at_ms <= %(end)s
        GROUP BY ts ORDER BY ts
        """,
        {"symbol": SYMBOL, "start": start, "end": end},
    )
    books: list[Book] = []
    for ts, bids_raw, asks_raw in rows:
        bids, asks = parse_levels(bids_raw), parse_levels(asks_raw)
        if bids and asks and bids[0][0] < asks[0][0]:
            books.append(Book(int(ts), bids, asks))
    trows = client.execute(
        """
        SELECT coalesce(exchange_ts_ms, received_at_ms), toFloat64(price),
               toFloat64(size), side
        FROM trades
        WHERE instrument_key=%(symbol)s
          AND received_at_ms >= %(start)s AND received_at_ms <= %(end)s
        ORDER BY coalesce(exchange_ts_ms, received_at_ms)
        """,
        {"symbol": SYMBOL, "start": start, "end": end},
    )
    trades = [
        Trade(int(ts), float(px), float(sz), str(side).lower())
        for ts, px, sz, side in trows
        if float(px) > 0 and float(sz) > 0 and str(side).lower() in ("buy", "sell")
    ]
    return books, trades, {
        "source": "native clickhouse-driver deribit_btc, 10-level books @250ms + tick trades",
        "symbol": SYMBOL,
        "available_start_ms": int(lo),
        "available_end_ms": int(hi),
        "start_ms": start,
        "end_ms": end,
        "raw_book_rows": int(n),
        "books": len(books),
        "trades": len(trades),
        "load_s": round(time.time() - t0, 2),
    }


def at_or_before(ts_values: list[int], ts: int) -> int:
    return bisect.bisect_right(ts_values, ts) - 1


def at_or_after(ts_values: list[int], ts: int) -> int:
    return bisect.bisect_left(ts_values, ts)


def signed_reversion(direction: int, reference: float, future: float) -> float:
    # Aggressive buy direction=+1: a future fall is a positive reversion.
    return -direction * (future - reference) / reference / BP


def cluster_trades(trades: list[Trade]) -> list[list[Trade]]:
    clusters: list[list[Trade]] = []
    cur: list[Trade] = []
    for trade in trades:
        if cur and (trade.side != cur[-1].side or trade.ts - cur[-1].ts > 750):
            clusters.append(cur)
            cur = []
        cur.append(trade)
    if cur:
        clusters.append(cur)
    return clusters


def _level_size(levels: tuple[tuple[float, float], ...], px: float, tolerance: float = TICK) -> float:
    return sum(sz for price, sz in levels if abs(price - px) <= tolerance + 1e-9)


def extract_events(books: list[Book], trades: list[Trade]) -> list[SweepEvent]:
    book_ts = [x.ts for x in books]
    mids = np.asarray([x.mid for x in books])
    events: list[SweepEvent] = []
    last_event_ts = -10**30
    for cluster in cluster_trades(trades):
        if cluster[-1].ts - cluster[0].ts > 1_500 or cluster[-1].ts - last_event_ts < 2_000:
            continue
        sweep_usd = sum(t.size_usd for t in cluster)
        if sweep_usd < 250.0:
            continue
        pre_idx = at_or_before(book_ts, cluster[0].ts - 1)
        confirm_idx = at_or_after(book_ts, cluster[-1].ts + CONFIRM_MS)
        if pre_idx < 0 or confirm_idx >= len(books):
            continue
        pre, confirm = books[pre_idx], books[confirm_idx]
        direction = 1 if cluster[0].side == "buy" else -1
        levels = pre.asks if direction > 0 else pre.bids
        boundary = max(t.price for t in cluster) if direction > 0 else min(t.price for t in cluster)
        crossed = [(px, sz) for px, sz in levels if (px <= boundary if direction > 0 else px >= boundary)]
        if not crossed:
            continue
        depth_bps = abs(boundary - pre.mid) / pre.mid / BP
        if depth_bps < 0.05:
            continue
        consumed_usd = sum(sz for _, sz in crossed)
        # Require some relation to displayed depth, but allow hidden/refreshing liquidity.
        if sweep_usd < max(250.0, 0.10 * consumed_usd):
            continue
        post_start = at_or_after(book_ts, cluster[-1].ts)
        posts = books[post_start : confirm_idx + 1]
        if len(posts) < 2:
            continue
        visible = []
        replen_sizes = []
        for book in posts:
            side_levels = book.asks if direction > 0 else book.bids
            best = side_levels[0][0]
            visible.append(best <= boundary + TICK if direction > 0 else best >= boundary - TICK)
            replen_sizes.append(_level_size(side_levels, boundary))
        persistence = float(np.mean(visible))
        crossed_edge = crossed[-1][1] if crossed else 1.0
        replenish_ratio = float(np.mean(replen_sizes)) / max(1.0, crossed_edge)
        if direction > 0:
            continuation = max(0.0, (max(x.mid for x in posts) - boundary) / pre.mid / BP)
            replenish_levels = [x for x in confirm.asks if x[0] >= boundary - TICK]
            replenished = replenish_levels[0][0] if replenish_levels else boundary
        else:
            continuation = max(0.0, (boundary - min(x.mid for x in posts)) / pre.mid / BP)
            replenish_levels = [x for x in confirm.bids if x[0] <= boundary + TICK]
            replenished = replenish_levels[0][0] if replenish_levels else boundary
        # Causal recent trade concentration.
        left = bisect.bisect_left([x.ts for x in trades], cluster[-1].ts - 5_000)
        recent = trades[left : bisect.bisect_right([x.ts for x in trades], cluster[-1].ts)]
        recent_total = sum(x.size_usd for x in recent)
        sign = sum(x.size_usd for x in recent if x.side == cluster[0].side) / max(1.0, recent_total)
        rv_idx = max(0, at_or_after(book_ts, cluster[-1].ts - 60_000))
        recent_mids = mids[rv_idx : pre_idx + 1]
        rv = float(np.std(np.diff(np.log(recent_mids))) * math.sqrt(max(1, len(recent_mids))) / BP) if len(recent_mids) > 2 else 0.0
        old = books[max(0, pre_idx - 4)]
        old_bid, old_ask = sum(x[1] for x in old.bids[:5]), sum(x[1] for x in old.asks[:5])
        new_bid, new_ask = sum(x[1] for x in pre.bids[:5]), sum(x[1] for x in pre.asks[:5])
        ofi = ((new_bid - old_bid) - (new_ask - old_ask)) / max(1.0, old_bid + old_ask)
        cum, depth_boundary = 0.0, crossed[-1][0]
        target = 0.8 * max(1.0, consumed_usd)
        for px, sz in crossed:
            cum += sz
            if cum >= target:
                depth_boundary = px
                break
        gaps = [(abs(levels[i + 1][0] - levels[i][0]), levels[i + 1][0]) for i in range(len(levels) - 1)]
        gap_anchor = max(gaps, default=(0.0, boundary))[1]
        wick_slice = mids[max(0, pre_idx - 240) : pre_idx + 1]
        wick_anchor = float(np.max(wick_slice) if direction > 0 else np.min(wick_slice))
        event = SweepEvent(
            event_id=len(events),
            sweep_ts=cluster[-1].ts,
            confirm_ts=confirm.ts,
            side=cluster[0].side,
            direction=direction,
            pre_mid=pre.mid,
            confirm_mid=confirm.mid,
            boundary=boundary,
            replenished=replenished,
            depth_boundary=depth_boundary,
            gap_anchor=gap_anchor,
            wick_anchor=wick_anchor,
            sweep_usd=sweep_usd,
            consumed_usd=consumed_usd,
            levels=len(crossed),
            sweep_depth_bps=depth_bps,
            velocity_usd_s=sweep_usd / max(0.001, (cluster[-1].ts - cluster[0].ts) / 1000.0),
            persistence=persistence,
            replenish_ratio=replenish_ratio,
            continuation_bps=continuation,
            imbalance=pre.imbalance,
            ofi=ofi,
            spread_bps=pre.spread_bps,
            rv_60s_bps=rv,
            sign_concentration=sign,
            stress=False,
        )
        for horizon in OUT_HORIZONS_MS:
            idx = at_or_after(book_ts, confirm.ts + horizon)
            if idx < len(books):
                setattr(event, f"r_{horizon // 1000}s", signed_reversion(direction, confirm.mid, books[idx].mid))
        stop = min(len(books), at_or_after(book_ts, confirm.ts + 60_000) + 1)
        path = [signed_reversion(direction, confirm.mid, x.mid) for x in books[confirm_idx:stop]]
        if path:
            event.mfe_60s, event.mae_60s = max(path), min(path)
        events.append(event)
        last_event_ts = cluster[-1].ts
    if events:
        rv_cut = float(np.quantile([x.rv_60s_bps for x in events], 0.75))
        for event in events:
            event.stress = event.rv_60s_bps >= rv_cut
    return events


def assign_splits(events: list[SweepEvent]) -> dict[str, tuple[int, int]]:
    if not events:
        return {}
    lo, hi = events[0].confirm_ts, events[-1].confirm_ts
    train_end = lo + int(0.60 * (hi - lo))
    validation_end = lo + int(0.80 * (hi - lo))
    for event in events:
        event.split = "train" if event.confirm_ts <= train_end else ("validation" if event.confirm_ts <= validation_end else "holdout")
    return {"train": (lo, train_end), "validation": (train_end + 1, validation_end), "holdout": (validation_end + 1, hi)}


def gate(event: SweepEvent, rule: Rule) -> bool:
    rv = max(1.0, event.rv_60s_bps)
    return (
        event.sweep_usd >= rule.min_usd
        and event.levels >= rule.min_levels
        and event.persistence >= rule.min_persistence
        and event.sign_concentration >= rule.min_sign
        and event.continuation_bps <= rule.max_cont_rv * rv
    )


def anchor_price(event: SweepEvent, rule: Rule) -> float:
    raw = float(getattr(event, rule.anchor))
    distance = abs(raw - event.confirm_mid) / event.confirm_mid / BP
    distance = min(rule.max_bps, max(rule.min_bps, distance))
    px = event.confirm_mid + event.direction * distance * BP * event.confirm_mid
    # Place on the absorbing side: bid after sell sweep, ask after buy sweep.
    return math.ceil(px / TICK) * TICK if event.direction > 0 else math.floor(px / TICK) * TICK


def queue_ahead(book: Book, event: SweepEvent, price: float) -> float:
    levels = book.asks if event.direction > 0 else book.bids
    exact = _level_size(levels, price, tolerance=0.01)
    typical = float(np.median([x[1] for x in levels[:5]]))
    # Unknown queue position is not free: at least one representative displayed queue.
    return max(exact, typical)


def simulate_event(
    event: SweepEvent,
    rule: Rule,
    books: list[Book],
    trades: list[Trade],
    book_ts: list[int],
    trade_ts: list[int],
) -> dict[str, Any]:
    if not gate(event, rule):
        return {"eligible": False, "filled": False}
    px = anchor_price(event, rule)
    bidx = at_or_after(book_ts, event.confirm_ts)
    if bidx >= len(books):
        return {"eligible": True, "filled": False}
    active = event.confirm_ts + POST_ONLY_LATENCY_MS
    expire = event.confirm_ts + rule.max_dwell_s * 1_000
    q = queue_ahead(books[bidx], event, px)
    tidx = at_or_after(trade_ts, active)
    fill_ts: int | None = None
    cancel_reason = "dwell"
    scan_b = bidx
    while scan_b < len(books) and books[scan_b].ts <= expire:
        book = books[scan_b]
        adverse = event.direction * (book.mid - event.confirm_mid) / event.confirm_mid / BP
        # Cancel an unfilled quote on informed continuation; never cross to flatten.
        if adverse > rule.cancel_rv * max(1.0, event.rv_60s_bps):
            expire = book.ts
            cancel_reason = "continuation"
            break
        scan_b += 1
    while tidx < len(trades) and trades[tidx].ts <= expire:
        trade = trades[tidx]
        hits = trade.side == event.side and (trade.price >= px if event.direction > 0 else trade.price <= px)
        if hits:
            q -= trade.size_usd
            if q <= -ORDER_USD:
                fill_ts = trade.ts
                break
        tidx += 1
    if fill_ts is None:
        return {"eligible": True, "filled": False, "price": px, "cancel_reason": cancel_reason}
    # Maker TP requires an actual opposing aggressor to trade through after entry.
    exit_px = px - event.direction * rule.tp_bps * BP * px
    exit_deadline = fill_ts + rule.max_dwell_s * 1_000
    q_exit = queue_ahead(books[min(len(books) - 1, at_or_after(book_ts, fill_ts))], event, exit_px)
    exit_fill: int | None = None
    j = bisect.bisect_right(trade_ts, fill_ts)
    while j < len(trades) and trades[j].ts <= exit_deadline:
        trade = trades[j]
        opposing = trade.side != event.side
        through = trade.price <= exit_px if event.direction > 0 else trade.price >= exit_px
        if opposing and through:
            q_exit -= trade.size_usd
            if q_exit <= -ORDER_USD:
                exit_fill = trade.ts
                break
        j += 1
    if exit_fill is not None:
        gross_bps = rule.tp_bps
        fees = 2 * MAKER_FEE_BPS
        exit_kind = "maker_tp"
        exit_ts = exit_fill
    else:
        exit_ts = min(exit_deadline, book_ts[-1])
        exit_book = books[min(len(books) - 1, at_or_after(book_ts, exit_ts))]
        gross_bps = signed_reversion(event.direction, px, exit_book.mid)
        fees = MAKER_FEE_BPS + TAKER_FEE_BPS
        exit_kind = "dwell_mark_taker"
    net_bps = gross_bps - fees
    return {
        "eligible": True,
        "filled": True,
        "price": px,
        "fill_ts": fill_ts,
        "exit_ts": exit_ts,
        "exit_kind": exit_kind,
        "gross_bps": gross_bps,
        "net_bps": net_bps,
        "pnl_usd": ORDER_USD * net_bps * BP,
        "markout_5s": event.r_5s,
        "markout_15s": event.r_15s,
        "cancel_reason": cancel_reason,
    }


def evaluate(
    name: str,
    selected: list[SweepEvent],
    rule: Rule | None,
    books: list[Book],
    trades: list[Trade],
) -> dict[str, Any]:
    if rule is None:
        return {
            "name": name, "events": len(selected), "eligible": 0, "fills": 0,
            "fill_rate": 0.0, "fee_adjusted_equity_usd": 0.0, "max_drawdown_usd": 0.0,
            "mean_net_bps": math.nan, "mean_markout_5s": math.nan,
            "mean_markout_15s": math.nan, "max_abs_inventory_btc": 0.0,
            "max_net_delta_btc": 0.0, "ending_net_delta_btc": 0.0,
            "net_bps_bootstrap_95ci": None,
            "normal_pnl_usd": 0.0, "stress_pnl_usd": 0.0,
        }
    book_ts, trade_ts = [x.ts for x in books], [x.ts for x in trades]
    sims = [simulate_event(x, rule, books, trades, book_ts, trade_ts) for x in selected]
    fills = [(event, sim) for event, sim in zip(selected, sims) if sim.get("filled")]
    eligible = sum(bool(x.get("eligible")) for x in sims)
    pnls = np.asarray([x[1]["pnl_usd"] for x in fills], dtype=float)
    curve = np.cumsum(pnls) if len(pnls) else np.asarray([0.0])
    peak = np.maximum.accumulate(np.r_[0.0, curve])
    dd = np.r_[0.0, curve] - peak
    return {
        "name": name,
        "events": len(selected),
        "eligible": eligible,
        "event_coverage": eligible / len(selected) if selected else 0.0,
        "fills": len(fills),
        "fill_rate": len(fills) / eligible if eligible else 0.0,
        "fee_adjusted_equity_usd": float(pnls.sum()),
        "max_drawdown_usd": float(dd.min()),
        "mean_net_bps": float(np.mean([x[1]["net_bps"] for x in fills])) if fills else math.nan,
        "mean_markout_5s": float(np.mean([x[1]["markout_5s"] for x in fills])) if fills else math.nan,
        "mean_markout_15s": float(np.mean([x[1]["markout_15s"] for x in fills])) if fills else math.nan,
        "max_abs_inventory_btc": ORDER_USD / min((x.confirm_mid for x, _ in fills), default=math.inf),
        "max_net_delta_btc": ORDER_USD / min((x.confirm_mid for x, _ in fills), default=math.inf),
        "ending_net_delta_btc": 0.0,
        "net_bps_bootstrap_95ci": bootstrap_ci([x[1]["net_bps"] for x in fills]),
        "normal_pnl_usd": float(sum(x[1]["pnl_usd"] for x in fills if not x[0].stress)),
        "stress_pnl_usd": float(sum(x[1]["pnl_usd"] for x in fills if x[0].stress)),
        "maker_tp_exits": sum(x[1]["exit_kind"] == "maker_tp" for x in fills),
        "continuation_cancels": sum(x.get("cancel_reason") == "continuation" and not x.get("filled") for x in sims),
        "equity_curve": [float(x) for x in curve],
    }


def candidate_rules(train: list[SweepEvent]) -> list[Rule]:
    if not train:
        return []
    usd = [float(np.quantile([x.sweep_usd for x in train], q)) for q in (0.25, 0.5, 0.75)]
    depths = [x.sweep_depth_bps for x in train]
    min_bps = max(1.0, float(np.quantile(depths, 0.10)))
    max_bps = min(40.0, max(min_bps + 2.0, float(np.quantile(depths, 0.90))))
    rules = []
    for threshold in usd:
        for levels in (1, 2, 3):
            for persistence in (0.25, 0.5, 0.75):
                for anchor in ("boundary", "replenished", "depth_boundary", "gap_anchor", "wick_anchor"):
                    rules.append(Rule(threshold, levels, persistence, 0.55, 1.0, min_bps, max_bps, anchor, 1.25, 60, 4.0))
    return rules


def tune(train: list[SweepEvent], validation: list[SweepEvent], books: list[Book], trades: list[Trade]) -> tuple[Rule, list[dict]]:
    scored = []
    for rule in candidate_rules(train):
        tr = evaluate("train", train, rule, books, trades)
        va = evaluate("validation", validation, rule, books, trades)
        # Reject sparse or clearly negative training variants. Validation selects only among survivors.
        stable = tr["eligible"] >= 12 and tr["fills"] >= 3 and tr["mean_net_bps"] > -2.0
        score = va["fee_adjusted_equity_usd"] + 0.25 * tr["fee_adjusted_equity_usd"]
        if va["fills"] < 2:
            score -= 1.0
        scored.append({"rule": rule, "train": tr, "validation": va, "stable": stable, "score": score})
    survivors = [x for x in scored if x["stable"]]
    pool = survivors or scored
    best = max(pool, key=lambda x: x["score"])
    compact = [
        {
            "rule": asdict(x["rule"]),
            "score": x["score"],
            "stable": x["stable"],
            "train_fills": x["train"]["fills"],
            "train_pnl": x["train"]["fee_adjusted_equity_usd"],
            "validation_fills": x["validation"]["fills"],
            "validation_pnl": x["validation"]["fee_adjusted_equity_usd"],
        }
        for x in sorted(scored, key=lambda x: x["score"], reverse=True)[:20]
    ]
    return best["rule"], compact


def bootstrap_ci(values: list[float], seed: int = 7) -> list[float] | None:
    if len(values) < 8:
        return None
    rng = np.random.default_rng(seed)
    arr = np.asarray(values)
    means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(2_000)]
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def event_study(events: list[SweepEvent]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, rows in (("all", events), ("absorption", [x for x in events if x.persistence >= 0.5]), ("stress", [x for x in events if x.stress]), ("normal", [x for x in events if not x.stress])):
        item: dict[str, Any] = {"n": len(rows)}
        for horizon in (1, 5, 15, 60):
            vals = [getattr(x, f"r_{horizon}s") for x in rows if math.isfinite(getattr(x, f"r_{horizon}s"))]
            item[f"mean_r_{horizon}s_bps"] = float(np.mean(vals)) if vals else math.nan
            item[f"rebound_p_{horizon}s"] = float(np.mean(np.asarray(vals) > 0)) if vals else math.nan
            item[f"ci_r_{horizon}s_bps"] = bootstrap_ci(vals)
        item["mean_mfe_60s_bps"] = float(np.mean([x.mfe_60s for x in rows])) if rows else math.nan
        item["mean_mae_60s_bps"] = float(np.mean([x.mae_60s for x in rows])) if rows else math.nan
        item["mean_depth_bps"] = float(np.mean([x.sweep_depth_bps for x in rows])) if rows else math.nan
        item["mean_levels"] = float(np.mean([x.levels for x in rows])) if rows else math.nan
        out[label] = item
    return out


def fixed_existing_rule(events: list[SweepEvent]) -> Rule:
    usd = float(np.quantile([x.sweep_usd for x in events], 0.5)) if events else 50_000.0
    return Rule(usd, 1, 0.5, 0.55, 1.0, 25.0, 120.0, "wick_anchor", 1.25, 60, 4.0)


def simple_rule(events: list[SweepEvent]) -> Rule:
    usd = float(np.quantile([x.sweep_usd for x in events], 0.5)) if events else 1_000.0
    depths = [x.sweep_depth_bps for x in events] or [2.0, 20.0]
    return Rule(usd, 1, 0.0, 0.5, 10.0, max(1.0, float(np.quantile(depths, 0.1))), min(40.0, float(np.quantile(depths, 0.9))), "boundary", 10.0, 60, 4.0)


def iso(ts: int) -> str:
    return datetime.fromtimestamp(ts / 1000, timezone.utc).isoformat()


def write_events(events: list[SweepEvent]) -> None:
    import csv
    rows = [asdict(x) | {"quality": x.quality} for x in events]
    if not rows:
        return
    with EVENTS_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(summary: dict, arms: list[dict]) -> None:
    study = summary["event_study"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    horizons = [1, 5, 15, 60]
    for label in ("all", "absorption", "stress", "normal"):
        axes[0].plot(horizons, [study[label][f"mean_r_{x}s_bps"] for x in horizons], marker="o", label=f"{label} n={study[label]['n']}")
    axes[0].axhline(0, color="black", lw=0.7)
    axes[0].set(xlabel="seconds after causal confirmation", ylabel="signed reversion bps", title="Sweep event study")
    axes[0].legend(fontsize=8)
    names = [x["name"] for x in arms]
    axes[1].bar(names, [x["fee_adjusted_equity_usd"] for x in arms])
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].set(ylabel="holdout USD", title="Conservative queue-fill holdout")
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    for arm in arms:
        curve = arm.get("equity_curve", [])
        if curve:
            ax.plot(curve, label=arm["name"])
    ax.axhline(0, color="black", lw=0.7)
    ax.set(title="Holdout outer-layer equity by sequential fill", xlabel="fill", ylabel="USD")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(EQUITY_PATH, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-ms", type=int)
    parser.add_argument("--end-ms", type=int)
    parser.add_argument("--quick-hours", type=float, default=0.0)
    args = parser.parse_args()
    if args.quick_hours and not args.start_ms:
        env = load_env()
        from clickhouse_driver import Client
        client = Client(host=env["CLICKHOUSE_HOST"], port=int(env.get("CLICKHOUSE_PORT", "9000")), user=env["CLICKHOUSE_USER"], password=env["CLICKHOUSE_PASSWORD"], database="deribit_btc")
        end = int(client.execute("SELECT max(received_at_ms) FROM book_snapshots WHERE instrument_key=%(s)s", {"s": SYMBOL})[0][0])
        args.start_ms, args.end_ms = end - int(args.quick_hours * 3_600_000), end
    started = time.time()
    print("Loading native ClickHouse L2 + trades...")
    books, trades, meta = load_data(args.start_ms, args.end_ms)
    print(f"books={len(books):,} trades={len(trades):,} {iso(meta['start_ms'])} -> {iso(meta['end_ms'])}")
    events = extract_events(books, trades)
    windows = assign_splits(events)
    by_split = {name: [x for x in events if x.split == name] for name in ("train", "validation", "holdout")}
    print("events", {k: len(v) for k, v in by_split.items()})
    tuned, search = tune(by_split["train"], by_split["validation"], books, trades)
    arms = [
        evaluate("no_outer", by_split["holdout"], None, books, trades),
        evaluate("existing_25_120_composite", by_split["holdout"], fixed_existing_rule(by_split["train"]), books, trades),
        evaluate("simple_sweep_boundary", by_split["holdout"], simple_rule(by_split["train"]), books, trades),
        evaluate("tuned_sweep_absorption", by_split["holdout"], tuned, books, trades),
    ]
    tuned_arm = arms[-1]
    # PASS requires meaningful positive holdout, nontrivial count, and no worse stress result.
    if tuned_arm["fills"] >= 20 and tuned_arm["fee_adjusted_equity_usd"] > 0 and tuned_arm["mean_net_bps"] > 0 and tuned_arm["stress_pnl_usd"] >= 0:
        verdict = "PASS"
    elif tuned_arm["fills"] >= 10 and tuned_arm["fee_adjusted_equity_usd"] > 0 and tuned_arm["mean_net_bps"] > 0:
        verdict = "CONDITIONAL"
    else:
        verdict = "FAIL"
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data": meta | {"start_iso": iso(meta["start_ms"]), "end_iso": iso(meta["end_ms"])},
        "windows": {k: {"start_ms": v[0], "end_ms": v[1], "start_iso": iso(v[0]), "end_iso": iso(v[1]), "events": len(by_split[k]), "stress_events": sum(x.stress for x in by_split[k])} for k, v in windows.items()},
        "event_definition": {
            "sweep": "same-sign <=1.5s cluster, >=$250, reaches displayed L2 and >=10% displayed consumed USD",
            "confirmation": "2s after sweep; persistence/replenishment and all gates use only data then available",
            "outcomes": "signed reversion from confirmation at 1/5/15/60s; positive means rebound",
            "fill_model": f"{POST_ONLY_LATENCY_MS}ms latency; displayed queue or median L2 ahead; trades must consume queue + ${ORDER_USD:g}; touch is not fill",
            "fees": {"maker_bps": MAKER_FEE_BPS, "taker_bps": TAKER_FEE_BPS},
        },
        "event_counts": {"total": len(events), **{k: len(v) for k, v in by_split.items()}},
        "event_study": event_study(events),
        "learned_rule": asdict(tuned),
        "search_top": search,
        "parameter_stability": {
            "candidates_tested": len(candidate_rules(by_split["train"])),
            "stable_candidates": sum(bool(x["stable"]) for x in search),
            "top_20_positive_validation": sum(x["validation_pnl"] > 0 for x in search),
            "interpretation": "No stable positive train/validation parameter region" if not any(x["stable"] and x["validation_pnl"] > 0 for x in search) else "Some stable positive candidates",
        },
        "arms_holdout": [{k: v for k, v in x.items() if k != "equity_curve"} for x in arms],
        "verdict": verdict,
        "paper_unit_action": "keep_disabled" if verdict != "PASS" else "eligible_to_enable",
        "runtime_s": round(time.time() - started, 2),
    }
    write_events(events)
    plot(summary, arms)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, allow_nan=True), encoding="utf-8")
    print("rule", asdict(tuned))
    for arm in arms:
        print(arm["name"], "fills", arm["fills"], "pnl", round(arm["fee_adjusted_equity_usd"], 6), "net_bps", arm["mean_net_bps"])
    print("VERDICT", verdict)
    print("wrote", SUMMARY_PATH, EVENTS_PATH, PLOT_PATH)


if __name__ == "__main__":
    main()
