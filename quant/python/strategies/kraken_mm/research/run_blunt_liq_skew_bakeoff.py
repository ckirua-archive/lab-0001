#!/usr/bin/env python3
"""Tick bakeoff: blunt_live vs blunt_liq_skew (liq_reversal lean, not edge_gate).

Arms
----
  blunt_live     — fee floor on join_as L0 + antifarm post-fill suppress
  blunt_liq_skew — same blunt gates; on armed liq_reversal fade/cascade:
                   LIVE ``apply_liq_reversal`` blanks toxic/swept side;
                   cascade residual size lean; fade reservation skew lean.
                   Does **not** join-flood or replace antifarm with edge_gate.

Tape: prefer cached PF history (``research/out/tick_cache``) — longer than the
~2h MODEL_QUOTING bakeoffs. Signal: Kraken liquidation prints + tick-window
wick-proxy when UM forceOrder archive is empty (same as liq tick equity).

NO LIVE changes. NO ClickHouse MCP.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies
  PYTHONPATH=. /home/dev/.venvs/dev/bin/python \\
    kraken_mm/research/run_blunt_liq_skew_bakeoff.py
  PYTHONPATH=. ... run_blunt_liq_skew_bakeoff.py --smoke
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO = Path(__file__).resolve().parents[1]
RESEARCH = Path(__file__).resolve().parent
STRATEGIES = REPO.parent
OUT_DIR = RESEARCH / "out"
JSON_OUT = OUT_DIR / "blunt_liq_skew_bakeoff_summary.json"
MD_OUT = OUT_DIR / "BLUNT_LIQ_SKEW_BAKEOFF.md"

if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.live_equity import scale_knobs  # noqa: E402
from kraken_mm.research.run_liq_reversal_equity import tracker_cfg  # noqa: E402
from kraken_mm.research.run_liq_reversal_tick_equity import (  # noqa: E402
    TradePrint,
    load_or_fetch_trades,
    tick_wick_proxy_prints,
    trades_to_liq_prints,
)
from kraken_mm.strategy import AntifarmConfig, LastFill, apply_antifarm  # noqa: E402
from kraken_mm.strategy.engine import (  # noqa: E402
    EngineConfig,
    MarketMakerEngine,
    QuoteLayer,
)
from kraken_mm.strategy.instruments import catalog_from_symbols  # noqa: E402
from kraken_mm.strategy.liq_reversal import (  # noqa: E402
    LiqDecision,
    LiqPrint,
    LiqReversalTracker,
    apply_liq_reversal,
    default_sparse_presets,
)
from kraken_mm.strategy.wick_quote import wick_max_bps, wick_min_bps  # noqa: E402

BPS = 1e-4
MAKER_FEE_BPS = 2.0
FEE_BUFFER_BPS = 3.0
SOFT_FRAC = 0.6
MIN_SEP_BPS = 12.0
L0_INV_WIDEN = 8.0
WICK_LOOKBACK = 3
EQUITY_USD = 297.0
QUOTE_INTERVAL_S = 2.0
MID_FOLLOW_BPS = 1.5
WARMUP_S = 120.0
MARKOUT_S = (1.0, 5.0)
EQUITY_BAR_S = 60.0
SAME_PX_REVERSE_S = 60.0
EARLY_SOFT = 0.5
DEFAULT_TRADE_PAGES = 800
SPARSE_FILTER = "q90_episode"
LIQ_RESERVATION_BPS = 4.0
CASCADE_SIZE_MULT = 0.5
TOXIC_ADD_SIZE_MULT = 0.5

SYMBOL_META = {
    "PF_XBTUSD": {
        "underlying": "XBT",
        "tick": 1.0,
        "ohlc_candidates": ("PF_XBTUSD", "PI_XBTUSD"),
    },
    "PF_ETHUSD": {
        "underlying": "ETH",
        "tick": 0.1,
        "ohlc_candidates": ("PF_ETHUSD", "PI_ETHUSD"),
    },
}


@dataclass(frozen=True)
class Trade:
    ts: float
    price: float
    size: float
    side: str
    kind: str = "fill"


@dataclass(frozen=True)
class Bar:
    ts: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class ArmSpec:
    name: str
    mode: str
    note: str
    use_fee_floor: bool = True
    use_antifarm: bool = True
    use_liq_skew: bool = False


def _mean(xs: list[float]) -> float | None:
    return statistics.mean(xs) if xs else None


def _http_json(url: str, timeout: float = 45.0) -> Any:
    req = urllib.request.Request(
        url, headers={"User-Agent": "kraken-mm-blunt-liq-skew-bakeoff/1.0"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode())


def trades_from_cache_or_fetch(
    symbol: str, *, max_pages: int, refresh: bool
) -> tuple[list[Trade], str, list[TradePrint]]:
    prints, src = load_or_fetch_trades(symbol, max_pages=max_pages, refresh=refresh)
    trades = [
        Trade(ts=p.ts, price=p.price, size=p.size, side=p.side, kind=p.kind)
        for p in prints
    ]
    return trades, src, prints


def fetch_ohlc(symbol: str) -> list[Bar]:
    meta = SYMBOL_META[symbol]
    errors: list[str] = []
    for candidate in meta["ohlc_candidates"]:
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
                    bar = Bar(
                        ts=ts,
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                if bar.high >= bar.low > 0 and bar.close > 0:
                    out.append(bar)
            if out:
                return sorted({b.ts: b for b in out}.values(), key=lambda b: b.ts)
        except (OSError, ValueError, urllib.error.URLError) as exc:
            errors.append(f"{candidate}:{exc}")
    raise RuntimeError(f"no OHLC for {symbol}; errors={errors}")


def bars_from_trades(trades: Sequence[Trade], *, step_s: float = 60.0) -> list[Bar]:
    if not trades:
        return []
    buckets: dict[int, list[Trade]] = {}
    for tr in trades:
        buckets.setdefault(int(tr.ts // step_s), []).append(tr)
    out: list[Bar] = []
    for idx in sorted(buckets):
        rows = buckets[idx]
        prices = [r.price for r in rows]
        out.append(
            Bar(
                ts=float(idx * step_s),
                high=float(max(prices)),
                low=float(min(prices)),
                close=float(rows[-1].price),
            )
        )
    return out


def clamp_bps(value: float, minimum: float, maximum: float) -> float:
    lo = max(0.0, float(minimum))
    hi = max(lo, float(maximum))
    return min(hi, max(lo, float(value)))


def wick_levels(
    history: list[Bar], reference: float
) -> tuple[float | None, float | None]:
    if not history or reference <= 0:
        return None, None
    structure_high = max(b.high for b in history)
    structure_low = min(b.low for b in history)
    raw_ask = max(0.0, (structure_high - reference) / reference * 1e4)
    raw_bid = max(0.0, (reference - structure_low) / reference * 1e4)
    bid_bps = clamp_bps(raw_bid, wick_min_bps(), wick_max_bps())
    ask_bps = clamp_bps(raw_ask, wick_min_bps(), wick_max_bps())
    return reference * (1.0 - bid_bps * BPS), reference * (1.0 + ask_bps * BPS)


def engine_for(
    *, clip: float, hard: float, soft: float, max_pos: float, use_fee_floor: bool
) -> MarketMakerEngine:
    maker = MAKER_FEE_BPS if use_fee_floor else 0.0
    buf = FEE_BUFFER_BPS if use_fee_floor else 0.0
    cfg = EngineConfig(
        quote_model="join_as",
        max_layers=2,
        maker_fee_bps=maker,
        fee_buffer_bps=buf,
        clip_coin=clip,
        max_position_coin=max_pos,
        max_net_delta_coin=hard,
        soft_net_delta_coin=soft,
        soft_net_delta_frac=SOFT_FRAC,
        inventory_skew_bps=5.0,
        portfolio_skew_bps=8.0,
        pct_lim_long=2.0,
        pct_lim_short=2.0,
        max_book_spread_bps=55.0,
        book_join_buffer_bps=1.5,
        wide_book_opportunistic_bps=55.0,
        layer_offset_bps=(),
        min_layer_sep_bps=MIN_SEP_BPS,
        l0_inv_widen_bps=L0_INV_WIDEN,
        early_soft_frac=EARLY_SOFT,
        max_same_side_non_ro=2,
        inv_outer_first=False,
        as_kappa=0.17,
        as_kappa_width=True,
    )
    return MarketMakerEngine(cfg)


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


def _sharpe_from_equity(
    eq_ts: list[float], eq_vals: list[float], bar_s: float = EQUITY_BAR_S
) -> dict[str, Any]:
    if len(eq_ts) < 3:
        return {"sharpe": None, "n_bars": 0, "ret_mean": None, "ret_vol": None}
    t0 = eq_ts[0]
    t1 = eq_ts[-1]
    bars_v: list[float] = []
    t = math.ceil(t0 / bar_s) * bar_s
    while t <= t1:
        i = bisect.bisect_right(eq_ts, t) - 1
        if i >= 0:
            bars_v.append(eq_vals[i])
        t += bar_s
    if len(bars_v) < 3:
        return {
            "sharpe": None,
            "n_bars": len(bars_v),
            "ret_mean": None,
            "ret_vol": None,
        }
    rets = [bars_v[i] - bars_v[i - 1] for i in range(1, len(bars_v))]
    mu = statistics.mean(rets)
    sd = statistics.pstdev(rets) if len(rets) > 1 else 0.0
    bars_per_year = (365.25 * 24 * 3600) / bar_s
    sharpe = (mu / sd) * math.sqrt(bars_per_year) if sd > 1e-15 else None
    return {
        "sharpe": sharpe,
        "n_bars": len(bars_v),
        "ret_mean": mu,
        "ret_vol": sd,
        "final_equity": bars_v[-1],
        "bar_s": bar_s,
    }


def _same_px_reverse_rate(
    fills: list[dict[str, Any]], window_s: float, tick: float
) -> float | None:
    if len(fills) < 2:
        return None
    n_rev = 0
    n_eligible = 0
    for i, f in enumerate(fills):
        px = round(float(f["px"]) / tick) * tick
        side = f["side"]
        opp = "sell" if side == "buy" else "buy"
        ts = float(f["ts"])
        found = False
        for g in fills[i + 1 :]:
            if float(g["ts"]) - ts > window_s:
                break
            if g["side"] == opp and round(float(g["px"]) / tick) * tick == px:
                found = True
                break
        n_eligible += 1
        if found:
            n_rev += 1
    return n_rev / n_eligible if n_eligible else None


def build_liq_prints(
    symbol: str,
    trade_prints: Sequence[TradePrint],
    *,
    underlying: str,
) -> tuple[list[LiqPrint], dict[str, Any]]:
    kraken = trades_to_liq_prints(trade_prints, symbol=symbol)
    proxy = tick_wick_proxy_prints(
        trade_prints, symbol=symbol, underlying=underlying
    )
    prints = list(kraken) + list(proxy)
    prints.sort(key=lambda p: (p.ts, p.event_id))
    meta: dict[str, Any] = {
        "n_kraken_liquidation": len(kraken),
        "n_tick_wick_proxy": len(proxy),
        "n_um_force_order": 0,
        "n_liq_prints": len(prints),
        "sparse_filter": SPARSE_FILTER,
        "wick_proxy_warning": (
            "UM forceOrder archive empty; signal uses Kraken liquidation "
            "prints + tick-window wick-proxy (research thresholds)."
        ),
    }
    return prints, meta


def make_tracker(underlying: str) -> LiqReversalTracker:
    sparse = default_sparse_presets()[SPARSE_FILTER]
    cfg = tracker_cfg(underlying, sparse=sparse)
    cfg = replace(cfg, exhaustion_lag_s=8.0)
    return LiqReversalTracker(cfg)


def _scale_layers(layers: list[QuoteLayer], mult: float) -> list[QuoteLayer]:
    if mult >= 0.999:
        return layers
    out: list[QuoteLayer] = []
    for ly in layers:
        if ly.reduce_only:
            out.append(ly)
        else:
            out.append(
                QuoteLayer(ly.side, ly.price, ly.size * mult, ly.layer, ly.reduce_only)
            )
    return out


def apply_liq_skew_lean(
    intent: Any,
    decision: LiqDecision,
    *,
    mid: float,
) -> tuple[Any, str | None, dict[str, int]]:
    """LIVE blank toxic side + modest size/reservation lean (not edge_gate)."""
    counts: Counter[str] = Counter()
    if (
        not decision.enabled
        or not decision.armed
        or decision.regime in ("idle", "two_way")
    ):
        return intent, None, dict(counts)

    intent, note = apply_liq_reversal(intent, decision)
    if note:
        counts["liq_blank"] += 1
        for part in note.split(","):
            counts[f"blank_{part}"] += 1

    fade = str(decision.fade_side or "")
    regime = str(decision.regime or "")

    if fade in ("buy", "sell") and mid > 0:
        lean = -LIQ_RESERVATION_BPS if fade == "buy" else LIQ_RESERVATION_BPS
        prev = float(getattr(intent, "skew_bps", 0.0) or 0.0)
        intent.skew_bps = prev + lean
        counts["reservation_lean"] += 1
        shifted: list[QuoteLayer] = []
        for ly in list(intent.bids) + list(intent.asks):
            px = float(ly.price) * (1.0 - lean * BPS)
            if ly.side == "buy":
                px = min(px, float(ly.price))
            else:
                px = max(px, float(ly.price))
            shifted.append(
                QuoteLayer(ly.side, px, ly.size, ly.layer, ly.reduce_only)
            )
        intent.bids = [ly for ly in shifted if ly.side == "buy"]
        intent.asks = [ly for ly in shifted if ly.side == "sell"]

    if regime == "cascade":
        intent.bids = _scale_layers(intent.bids, CASCADE_SIZE_MULT)
        intent.asks = _scale_layers(intent.asks, CASCADE_SIZE_MULT)
        counts["cascade_size_lean"] += 1
    elif fade == "buy" and intent.asks:
        intent.asks = _scale_layers(intent.asks, TOXIC_ADD_SIZE_MULT)
        counts["toxic_add_size_lean"] += 1
    elif fade == "sell" and intent.bids:
        intent.bids = _scale_layers(intent.bids, TOXIC_ADD_SIZE_MULT)
        counts["toxic_add_size_lean"] += 1

    tag = f"liq_{regime}_skew"
    intent.reason = f"{intent.reason}+{tag}" if intent.reason else tag
    return intent, note, dict(counts)


def run_arm(
    arm: ArmSpec,
    trades: list[Trade],
    bars: list[Bar],
    *,
    symbol: str,
    hard: float,
    soft: float,
    max_pos: float,
    clip: float,
    tick: float,
    underlying: str,
    liq_prints: list[LiqPrint] | None,
) -> dict[str, Any]:
    if len(trades) < 200:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_tape"}

    spec = catalog_from_symbols([symbol])[0]
    eng = engine_for(
        clip=clip,
        hard=hard,
        soft=soft,
        max_pos=max_pos,
        use_fee_floor=arm.use_fee_floor,
    )
    fee_rate = MAKER_FEE_BPS * BPS
    trade_ts = [t.ts for t in trades]
    prices = [t.price for t in trades]
    t0 = trade_ts[0] + WARMUP_S
    t1 = trade_ts[-1] - max(MARKOUT_S) - 1.0
    if t1 <= t0 + 60:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_usable"}

    antifarm_cfg = AntifarmConfig(
        enabled=arm.use_antifarm,
        cooldown_s=60.0,
        min_edge_bps=4.0,
        maker_fee_bps=MAKER_FEE_BPS,
        fee_buffer_bps=2.0,
        ban_ticks=2,
        memory_ttl_s=900.0,
    )

    tracker: LiqReversalTracker | None = None
    if arm.use_liq_skew:
        tracker = make_tracker(underlying)
        tracker.push_many(
            p for p in (liq_prints or []) if p.underlying == underlying
        )

    pos = 0.0
    cash = 0.0
    fills: list[dict[str, Any]] = []
    mo1: list[float] = []
    mo5: list[float] = []
    inv_path: list[float] = []
    eq_ts: list[float] = []
    eq_vals: list[float] = []
    two_sided = 0
    quote_steps = 0
    hard_events = 0
    fee_paid = 0.0
    antifarm_blocks = 0
    liq_armed_steps = 0
    liq_counts: Counter[str] = Counter()
    regime_counts: Counter[str] = Counter()

    sticky: list[QuoteLayer] = []
    sticky_mid: float | None = None
    force_requote = True
    decision_ts = math.ceil(t0 / QUOTE_INTERVAL_S) * QUOTE_INTERVAL_S
    last_fill: LastFill | None = None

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
            drift = abs(mid - sticky_mid) / sticky_mid * 1e4
            if drift >= MID_FOLLOW_BPS:
                need = True

        half = max(tick, mid * 2e-4)
        bid, ask = mid - half, mid + half
        hist_bars = _asof_bars(bars, decision_ts, WICK_LOOKBACK)
        stink_bid, stink_ask = (
            wick_levels(hist_bars, mid) if hist_bars else (None, None)
        )
        equity_coin = EQUITY_USD / mid

        intent = eng.compute_quotes(
            spec,
            bid=bid,
            ask=ask,
            spot=mid,
            position_size=pos,
            n_instruments=1,
            portfolio_net_delta=pos,
            equity_coin=equity_coin,
            stink_bid_px=stink_bid,
            stink_ask_px=stink_ask,
        )

        if arm.use_antifarm and last_fill is not None:
            intent, af_msg = apply_antifarm(
                intent,
                last_fill,
                now_mono=decision_ts,
                tick=tick,
                cfg=antifarm_cfg,
            )
            if af_msg:
                antifarm_blocks += 1

        if tracker is not None:
            d = tracker.evaluate(underlying, now=decision_ts, mid=mid)
            regime_counts[str(d.regime)] += 1
            if d.armed:
                liq_armed_steps += 1
            intent, _note, lean_counts = apply_liq_skew_lean(intent, d, mid=mid)
            for k, v in lean_counts.items():
                liq_counts[k] += int(v)
            i_lo = bisect.bisect_left(trade_ts, decision_ts - QUOTE_INTERVAL_S)
            i_hi = hist_end
            if i_hi > i_lo:
                window_px = prices[i_lo:i_hi]
                tracker.observe_range(
                    underlying, decision_ts, max(window_px), min(window_px)
                )

        layers = list(intent.bids) + list(intent.asks)

        if need:
            sticky = [] if (intent.no_trade or intent.flatten_required) else layers
            sticky_mid = mid
            force_requote = False
        if not sticky and not (intent.no_trade or intent.flatten_required):
            sticky = layers
            sticky_mid = mid

        quote_steps += 1
        if intent.band == "hard":
            hard_events += 1
        n_bid = sum(1 for ly in sticky if ly.side == "buy")
        n_ask = sum(1 for ly in sticky if ly.side == "sell")
        if n_bid > 0 and n_ask > 0:
            two_sided += 1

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
                    ly.side == "buy"
                    and tr.side == "sell"
                    and tr.price <= ly.price - tick
                ) or (
                    ly.side == "sell"
                    and tr.side == "buy"
                    and tr.price >= ly.price + tick
                )
                if not fillable:
                    rem.append(ly)
                    continue
                notional = ly.size * ly.price
                fee = notional * fee_rate
                fee_paid += fee
                if ly.side == "buy":
                    cash -= notional + fee
                    pos += ly.size
                    signed_mo = +1.0
                else:
                    cash += notional - fee
                    pos -= ly.size
                    signed_mo = -1.0
                filled_keys.add(key)
                filled_any = True
                p1 = _price_at(tr.ts + 1.0, trade_ts, prices)
                p5 = _price_at(tr.ts + 5.0, trade_ts, prices)
                m1v = m5v = None
                if p1 is not None:
                    m1v = signed_mo * (p1 - ly.price) / ly.price * 1e4
                    mo1.append(m1v)
                if p5 is not None:
                    m5v = signed_mo * (p5 - ly.price) / ly.price * 1e4
                    mo5.append(m5v)
                fills.append(
                    {
                        "ts": tr.ts,
                        "side": ly.side,
                        "px": ly.price,
                        "sz": ly.size,
                        "layer": ly.layer,
                        "m1": m1v,
                        "m5": m5v,
                    }
                )
                last_fill = LastFill(
                    symbol=symbol,
                    side=ly.side,
                    price=ly.price,
                    mono=tr.ts,
                    ts=tr.ts,
                )
            pending = rem
            sticky = pending
            inv_path.append(pos)
            mark = cash + pos * tr.price
            eq_ts.append(tr.ts)
            eq_vals.append(mark)
            if abs(pos) >= hard - 1e-15:
                hard_events += 1
                sticky = []
                force_requote = True
                break

        if filled_any:
            force_requote = True
        inv_path.append(pos)
        mark = cash + pos * mid
        eq_ts.append(decision_ts)
        eq_vals.append(mark)
        decision_ts += QUOTE_INTERVAL_S

    last_mid = prices[bisect.bisect_right(trade_ts, t1) - 1]
    fee_adj_eq = cash + pos * last_mid
    n_fills = len(fills)
    px_counter = Counter(round(f["px"] / tick) * tick for f in fills)
    unique_fill_px = len(px_counter)
    top_cluster = max(px_counter.values()) if px_counter else 0
    same_price_frac = (top_cluster / n_fills) if n_fills else 0.0
    notional = sum(float(f["px"]) * float(f["sz"]) for f in fills)
    max_abs_net = max((abs(x) for x in inv_path), default=0.0)
    time_two_sided = two_sided / max(1, quote_steps)
    sharpe_stats = _sharpe_from_equity(eq_ts, eq_vals)
    same_px_rev = _same_px_reverse_rate(fills, SAME_PX_REVERSE_S, tick)

    return {
        "arm": arm.name,
        "mode": arm.mode,
        "status": "ok",
        "note": arm.note,
        "symbol": symbol,
        "use_fee_floor": arm.use_fee_floor,
        "use_antifarm": arm.use_antifarm,
        "use_liq_skew": arm.use_liq_skew,
        "clip_coin": clip,
        "n_trades_tape": len(trades),
        "n_quote_steps": quote_steps,
        "n_fills": n_fills,
        "unique_fill_prices": unique_fill_px,
        "same_price_top_frac": same_price_frac,
        "same_price_top_n": top_cluster,
        "same_px_reverse_rate_60s": same_px_rev,
        "notional_traded": notional,
        "max_abs_net": max_abs_net,
        "final_net": pos,
        "time_two_sided": time_two_sided,
        "hard_events": hard_events,
        "fee_paid": fee_paid,
        "fee_adj_equity": fee_adj_eq,
        "final_equity": fee_adj_eq,
        "sharpe": sharpe_stats.get("sharpe"),
        "equity_bar_s": sharpe_stats.get("bar_s"),
        "equity_n_bars": sharpe_stats.get("n_bars"),
        "equity_ret_mean": sharpe_stats.get("ret_mean"),
        "equity_ret_vol": sharpe_stats.get("ret_vol"),
        "markout_1s_mean": _mean(mo1),
        "markout_5s_mean": _mean(mo5),
        "markout_1s_n": len(mo1),
        "markout_5s_n": len(mo5),
        "antifarm_blocks": antifarm_blocks,
        "liq_armed_steps": liq_armed_steps,
        "liq_armed_frac": liq_armed_steps / max(1, quote_steps),
        "liq_counts": dict(liq_counts),
        "regime_counts": dict(regime_counts),
        "tape_start": datetime.fromtimestamp(t0, tz=timezone.utc).isoformat(),
        "tape_end": datetime.fromtimestamp(t1, tz=timezone.utc).isoformat(),
    }


def verdict_symbol(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    blunt = rows.get("blunt_live") or {}
    skew = rows.get("blunt_liq_skew") or {}
    if blunt.get("status") != "ok" or skew.get("status") != "ok":
        return {
            "verdict": "BLOCKED",
            "one_liner": "blocked arm(s); no equity/Sharpe comparison",
            "pass": False,
        }
    b_eq = float(blunt["final_equity"])
    s_eq = float(skew["final_equity"])
    b_sh = blunt.get("sharpe")
    s_sh = skew.get("sharpe")
    eq_better = s_eq > b_eq + 1e-9
    sh_better = (
        s_sh is not None
        and b_sh is not None
        and float(s_sh) > float(b_sh) + 1e-9
    )
    if eq_better and sh_better:
        v = "PASS"
        line = (
            f"blunt_liq_skew beats blunt on equity ({b_eq:+.4f}->{s_eq:+.4f}) "
            f"and Sharpe ({float(b_sh):+.2f}->{float(s_sh):+.2f})"
        )
        passed = True
    elif eq_better or sh_better:
        v = "FAIL"
        line = (
            "blunt_liq_skew mixed vs blunt (need both equity AND Sharpe): "
            f"eq {b_eq:+.4f}->{s_eq:+.4f}, Sharpe {b_sh}->{s_sh}"
        )
        passed = False
    else:
        v = "FAIL"
        line = (
            "blunt_liq_skew NOT better on this tape: "
            f"eq {b_eq:+.4f}->{s_eq:+.4f}, Sharpe {b_sh}->{s_sh}"
        )
        passed = False
    return {
        "verdict": v,
        "one_liner": line,
        "pass": passed,
        "equity_delta": s_eq - b_eq,
        "sharpe_delta": (
            (float(s_sh) - float(b_sh))
            if s_sh is not None and b_sh is not None
            else None
        ),
    }


def _fmt_row(name: str, row: dict[str, Any]) -> str:
    if row.get("status") != "ok":
        return f"| {name} | blocked ||||||||"
    m1 = row.get("markout_1s_mean")
    m5 = row.get("markout_5s_mean")
    sh = row.get("sharpe")
    return (
        "| {arm} | {nf} | {notional:.2f} | {mn:.6g} | {m1} | {m5} | "
        "{eq:+.4f} | {sh} |".format(
            arm=name,
            nf=row["n_fills"],
            notional=row["notional_traded"],
            mn=row["max_abs_net"],
            m1=f"{m1:+.2f}" if m1 is not None else "n/a",
            m5=f"{m5:+.2f}" if m5 is not None else "n/a",
            eq=float(row["final_equity"]),
            sh=f"{float(sh):+.2f}" if sh is not None else "n/a",
        )
    )


def write_md(payload: dict[str, Any], path: Path) -> None:
    overall = payload["overall"]
    lines = [
        "# Blunt vs blunt + liq_reversal skew (tick bakeoff)",
        "",
        f"**Verdict: {overall.get('verdict')}**",
        "",
        overall.get("one_liner") or "",
        "",
        "## Arms",
        "",
        "- `blunt_live`: fee floor + antifarm post-fill suppress",
        "- `blunt_liq_skew`: same blunt gates + LIVE `apply_liq_reversal` toxic blank "
        "+ cascade/fade size lean + fade reservation skew "
        "(**not** edge_gate / join-flood)",
        "",
        f"- Sparse filter: `{SPARSE_FILTER}` (research recommended; LIVE also uses q90)",
        f"- Reservation lean: `{LIQ_RESERVATION_BPS}` bps; cascade size×`{CASCADE_SIZE_MULT}`",
        "",
        "## Pass rule",
        "",
        "PASS only if `blunt_liq_skew` beats `blunt_live` on **equity AND Sharpe** "
        "for the primary symbol (PF_XBTUSD). ETH reported separately.",
        "",
    ]
    for sym, block in payload["symbols"].items():
        tape = block["tape"]
        verd = block["verdict"]
        lines.extend(
            [
                f"## {sym}",
                "",
                f"**{verd.get('verdict')}** — {verd.get('one_liner')}",
                "",
                f"- Tape: n=`{tape['n_trades']}` {tape['start']} → {tape['end']} "
                f"({tape.get('span_hours')}h) src=`{tape.get('source')}`",
                f"- Liq: {tape.get('liq_meta')}",
                "",
                "| Arm | n_fills | notional | max|net| | m1 | m5 | final eq | Sharpe |",
                "|-----|--------:|---------:|--------:|---:|---:|---------:|-------:|",
            ]
        )
        for name in ("blunt_live", "blunt_liq_skew"):
            lines.append(_fmt_row(name, block["arms"].get(name) or {}))
        lines.append("")

    lines.extend(
        [
            "## Notes",
            "",
            "- Fill model: conservative trade-through (+1 tick), fee-on.",
            "- Fee floor + antifarm kept on both arms.",
            "- UM `!forceOrder@arr` archive empty → Kraken liq + tick wick-proxy signal.",
            "- LIVE unchanged.",
            "",
            f"- JSON: `{JSON_OUT.relative_to(REPO)}`",
            "",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_symbol(
    symbol: str,
    *,
    pages: int,
    refresh: bool,
    hard: float,
    soft: float,
    max_pos: float,
    clip: float,
) -> dict[str, Any]:
    meta = SYMBOL_META[symbol]
    underlying = meta["underlying"]
    tick = float(meta["tick"])
    print(f"\n=== {symbol} pages={pages} tick={tick} ===")
    trades, src, trade_prints = trades_from_cache_or_fetch(
        symbol, max_pages=pages, refresh=refresh
    )
    print(f"trades n={len(trades)} src={src}")
    try:
        bars = fetch_ohlc(symbol)
        ohlc_src = "kraken_1m"
    except RuntimeError as exc:
        print(f"  OHLC fetch failed ({exc}); synthesizing from trades")
        bars = bars_from_trades(trades)
        ohlc_src = "synth_1m_from_trades"
    print(f"ohlc n={len(bars)} src={ohlc_src}")

    liq_prints, liq_meta = build_liq_prints(
        symbol, trade_prints, underlying=underlying
    )
    print(
        f"liq prints n={len(liq_prints)} kraken={liq_meta['n_kraken_liquidation']} "
        f"proxy={liq_meta['n_tick_wick_proxy']}"
    )

    trade_ts = [t.ts for t in trades]
    span_h = (trade_ts[-1] - trade_ts[0]) / 3600.0 if len(trade_ts) >= 2 else 0.0

    arms = [
        ArmSpec(
            name="blunt_live",
            mode="blunt_live",
            note="fee floor + antifarm",
            use_fee_floor=True,
            use_antifarm=True,
            use_liq_skew=False,
        ),
        ArmSpec(
            name="blunt_liq_skew",
            mode="blunt_liq_skew",
            note="blunt + liq blank/lean (not edge_gate)",
            use_fee_floor=True,
            use_antifarm=True,
            use_liq_skew=True,
        ),
    ]
    results: dict[str, dict[str, Any]] = {}
    for arm in arms:
        print(f"running {arm.name}…")
        t_run = time.time()
        row = run_arm(
            arm,
            trades,
            bars,
            symbol=symbol,
            hard=hard,
            soft=soft,
            max_pos=max_pos,
            clip=clip,
            tick=tick,
            underlying=underlying,
            liq_prints=liq_prints,
        )
        results[arm.name] = row
        print(
            f"  fills={row.get('n_fills')} eq={row.get('final_equity')} "
            f"sharpe={row.get('sharpe')} m5={row.get('markout_5s_mean')} "
            f"liq_armed={row.get('liq_armed_steps')} "
            f"elapsed={time.time() - t_run:.1f}s"
        )

    verd = verdict_symbol(results)
    return {
        "symbol": symbol,
        "underlying": underlying,
        "tick": tick,
        "tape": {
            "symbol": symbol,
            "n_trades": len(trades),
            "start": datetime.fromtimestamp(trade_ts[0], tz=timezone.utc).isoformat(),
            "end": datetime.fromtimestamp(trade_ts[-1], tz=timezone.utc).isoformat(),
            "span_hours": round(span_h, 3),
            "source": src,
            "pages": pages,
            "ohlc_source": ohlc_src,
            "liq_meta": liq_meta,
        },
        "arms": results,
        "verdict": verd,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--trade-pages", type=int, default=DEFAULT_TRADE_PAGES)
    ap.add_argument(
        "--symbols",
        default="PF_XBTUSD,PF_ETHUSD",
        help="Comma-separated PF symbols",
    )
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument(
        "--skip-eth",
        action="store_true",
        help="Only run PF_XBTUSD (primary PASS gate)",
    )
    args = ap.parse_args()
    pages = 40 if args.smoke else max(100, int(args.trade_pages))
    symbols = [s.strip() for s in str(args.symbols).split(",") if s.strip()]
    if args.skip_eth:
        symbols = [s for s in symbols if s != "PF_ETHUSD"]
    if args.smoke:
        symbols = symbols[:1]

    sizing = scale_knobs(EQUITY_USD, clip_follows=True)
    clip = float(sizing.clip_coin)
    hard = float(sizing.max_net_delta_coin)
    max_pos = float(sizing.max_position_coin)
    soft = hard * SOFT_FRAC
    print(
        f"sizing equity={EQUITY_USD} clip={clip} hard={hard} soft={soft} pos={max_pos}"
    )

    by_symbol: dict[str, Any] = {}
    for symbol in symbols:
        if symbol not in SYMBOL_META:
            print(f"skip unknown symbol {symbol}")
            continue
        by_symbol[symbol] = run_symbol(
            symbol,
            pages=pages,
            refresh=bool(args.refresh_cache),
            hard=hard,
            soft=soft,
            max_pos=max_pos,
            clip=clip,
        )

    primary = by_symbol.get("PF_XBTUSD") or next(iter(by_symbol.values()), None)
    if primary is None:
        print("no symbols ran")
        return 2
    primary_verd = primary["verdict"]
    eth = by_symbol.get("PF_ETHUSD")
    overall_line = primary_verd.get("one_liner") or ""
    if eth is not None:
        overall_line += (
            f" | ETH: {eth['verdict'].get('verdict')} "
            f"({eth['verdict'].get('one_liner')})"
        )

    overall = {
        "verdict": primary_verd.get("verdict"),
        "one_liner": overall_line,
        "pass": bool(primary_verd.get("pass")),
        "primary_symbol": primary["symbol"],
        "eth_pass": (
            bool((eth or {}).get("verdict", {}).get("pass")) if eth else None
        ),
    }

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sizing": {
            "equity_usd": EQUITY_USD,
            "clip": clip,
            "hard": hard,
            "soft": soft,
            "max_pos": max_pos,
        },
        "design": {
            "fee_floor": True,
            "antifarm": True,
            "edge_gate": False,
            "liq_overlay": "apply_liq_reversal + reservation/size lean",
            "sparse_filter": SPARSE_FILTER,
            "liq_reservation_bps": LIQ_RESERVATION_BPS,
            "cascade_size_mult": CASCADE_SIZE_MULT,
            "toxic_add_size_mult": TOXIC_ADD_SIZE_MULT,
        },
        "symbols": by_symbol,
        "overall": overall,
        "live_applied": False,
        "clickhouse_mcp": False,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    write_md(payload, MD_OUT)
    print(json.dumps({"overall": overall}, indent=2, default=str))
    print(f"wrote {JSON_OUT}")
    print(f"wrote {MD_OUT}")
    return 0 if overall.get("pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
