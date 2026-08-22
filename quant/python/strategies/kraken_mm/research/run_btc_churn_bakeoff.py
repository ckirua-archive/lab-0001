#!/usr/bin/env python3
"""BTC inventory-churn / PF+FF topology bakeoff (research only — LIVE untouched).

Compares current BTC (micro clip, no churn pack, PF+2 FF join_as) against
porting ETH's inventory_churn drop-in and a sparse grid of variants on cached
PF_XBTUSD tick tapes. Multi-instrument paper sim: PF + N dated FFs share the
PF trade tape (FF L0 may stagger via pf_first / ff_join_extra_bps).

Metrics: fee-adj equity, fills, max |inv|, same-L0 / co-hit proxy, max DD,
Sharpe-ish. Fat-clip control should lose under more-orders-less-size.

No ClickHouse MCP. No LIVE / LIVE_EQUITY / APPLY_LIVE / unit restarts.
ETH sleeve untouched.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies
  PYTHONPATH=. /home/dev/.venvs/dev/bin/python \\
    kraken_mm/research/run_btc_churn_bakeoff.py
  PYTHONPATH=. ... run_btc_churn_bakeoff.py --smoke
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
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
RESEARCH = Path(__file__).resolve().parent
STRATEGIES = REPO.parent
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.live_equity import usd_knobs  # noqa: E402
from kraken_mm.research.run_liq_reversal_tick_equity import (  # noqa: E402
    load_or_fetch_trades,
)
from kraken_mm.strategy.engine import (  # noqa: E402
    EngineConfig,
    MarketMakerEngine,
    QuoteLayer,
)
from kraken_mm.strategy.instruments import catalog_from_symbols  # noqa: E402
from kraken_mm.strategy.inventory_churn import (  # noqa: E402
    FlipCooldownState,
    active_flip_block_side,
    apply_flip_block,
    update_flip_cooldown,
)
from kraken_mm.strategy.wick_quote import wick_max_bps, wick_min_bps  # noqa: E402

BPS = 1e-4
MAKER_FEE_BPS = 2.0
FEE_BUFFER_BPS = 3.0
MIN_SEP_BPS = 12.0
L0_INV_WIDEN_LIVE = 8.0
WICK_LOOKBACK = 3
QUOTE_INTERVAL_S = 2.0
MID_FOLLOW_BPS = 1.5
WARMUP_S = 120.0
MARKOUT_S = (1.0, 5.0)
EQUITY_BAR_S = 60.0
EQUITY_CURVE_POINTS = 48
DEFAULT_PAGES = 800
DEFAULT_EQUITY_USD = 400.0
DEFAULT_MID_REF = 77000.0
SLEEVE_FRAC = 0.55
UTIL_FRAC = 0.70
HARD_NET_USD_FRAC = 0.50
CLIP_USD_FRAC = 0.05
MAX_CLIP_USD = 12.0
MAX_CLIP_COIN = 0.0002
MICRO_CLIP = 0.0001
FAT_CLIP = 0.0002
PF_SYMBOL = "PF_XBTUSD"
FF_SYMBOLS = ("FF_XBTUSD_261225", "FF_XBTUSD_260925")
TICK = 1.0

OUT_DIR = RESEARCH / "out"
JSON_OUT = OUT_DIR / "btc_churn_bakeoff_summary.json"


@dataclass(frozen=True)
class Bar:
    ts: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class ChurnArm:
    name: str
    clip_coin: float
    max_layers: int
    n_ff: int
    flip_cooldown_s: float
    inv_skew_loaded_mult: float
    pf_first: bool
    ff_join_extra_bps: float
    ff_skip_add: bool
    l0_inv_widen_bps: float
    note: str


def build_btc_churn_arms(
    *,
    micro_clip: float = MICRO_CLIP,
    fat_clip: float = FAT_CLIP,
    l0_widen: float = L0_INV_WIDEN_LIVE,
) -> list[ChurnArm]:
    """Sparse grid covering baseline, ETH-port, variants, fat control."""
    eth = dict(
        clip_coin=micro_clip,
        max_layers=2,
        n_ff=2,
        flip_cooldown_s=45.0,
        inv_skew_loaded_mult=1.75,
        pf_first=True,
        ff_join_extra_bps=8.0,
        ff_skip_add=True,
        l0_inv_widen_bps=l0_widen,
    )
    return [
        ChurnArm(
            name="baseline_btc",
            clip_coin=micro_clip,
            max_layers=2,
            n_ff=2,
            flip_cooldown_s=0.0,
            inv_skew_loaded_mult=1.0,
            pf_first=False,
            ff_join_extra_bps=0.0,
            ff_skip_add=False,
            l0_inv_widen_bps=l0_widen,
            note="LIVE-like: micro clip, L0 widen only, no churn pack, PF+2FF",
        ),
        ChurnArm(
            name="eth_churn_port",
            note="Port ETH zz-inventory-churn + keep BTC L0_INV_WIDEN=8",
            **eth,
        ),
        ChurnArm(
            name="flip_30",
            note="ETH pack with FLIP_COOLDOWN=30",
            **{**eth, "flip_cooldown_s": 30.0},
        ),
        ChurnArm(
            name="flip_90",
            note="ETH pack with FLIP_COOLDOWN=90",
            **{**eth, "flip_cooldown_s": 90.0},
        ),
        ChurnArm(
            name="join_0",
            note="ETH pack with FF_JOIN_EXTRA=0 (pf_first+skip still on)",
            **{**eth, "ff_join_extra_bps": 0.0},
        ),
        ChurnArm(
            name="join_15",
            note="ETH pack with FF_JOIN_EXTRA=15",
            **{**eth, "ff_join_extra_bps": 15.0},
        ),
        ChurnArm(
            name="skip_off",
            note="ETH pack with FF_SKIP_ADD=0",
            **{**eth, "ff_skip_add": False},
        ),
        ChurnArm(
            name="layers_1",
            note="ETH pack with MAX_LAYERS=1",
            **{**eth, "max_layers": 1},
        ),
        ChurnArm(
            name="one_ff",
            note="ETH pack dropping one FF (PF + nearer expiry only)",
            **{**eth, "n_ff": 1},
        ),
        ChurnArm(
            name="skew_1p0",
            note="ETH pack with INV_SKEW_LOADED_MULT=1.0",
            **{**eth, "inv_skew_loaded_mult": 1.0},
        ),
        ChurnArm(
            name="skew_2p5",
            note="ETH pack with INV_SKEW_LOADED_MULT=2.5",
            **{**eth, "inv_skew_loaded_mult": 2.5},
        ),
        ChurnArm(
            name="fat_clip",
            clip_coin=fat_clip,
            max_layers=2,
            n_ff=2,
            flip_cooldown_s=0.0,
            inv_skew_loaded_mult=1.0,
            pf_first=False,
            ff_join_extra_bps=0.0,
            ff_skip_add=False,
            l0_inv_widen_bps=l0_widen,
            note="CONTROL: fat clip 0.0002, no churn — should lose vs micro",
        ),
    ]


def same_l0_cluster(
    l0_prices: list[float], *, tick: float = TICK
) -> tuple[bool, int]:
    """Return (has_cluster, max_instruments_at_same_L0).

    Two L0 quotes are co-located when |p_i - p_j| < tick (same join pile).
    """
    if len(l0_prices) < 2:
        return False, len(l0_prices)
    xs = sorted(float(p) for p in l0_prices)
    best = 1
    i = 0
    while i < len(xs):
        j = i + 1
        while j < len(xs) and abs(xs[j] - xs[i]) < float(tick):
            j += 1
        best = max(best, j - i)
        i += 1
    return best >= 2, best


def l0_prices_by_side(
    sticky_by_sym: dict[str, list[QuoteLayer]],
) -> dict[str, list[float]]:
    """Collect non-RO L0 prices per side across instruments."""
    out: dict[str, list[float]] = {"buy": [], "sell": []}
    for layers in sticky_by_sym.values():
        for ly in layers:
            if int(ly.layer) != 0 or ly.reduce_only:
                continue
            side = "buy" if ly.side == "buy" else "sell"
            out[side].append(float(ly.price))
    return out


def _mean(xs: list[float]) -> float | None:
    return statistics.mean(xs) if xs else None


def _http_json(url: str, timeout: float = 45.0) -> Any:
    req = urllib.request.Request(
        url, headers={"User-Agent": "kraken-mm-btc-churn-bakeoff/1.0"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode())


def fetch_ohlc(symbol: str) -> list[Bar]:
    candidates = [symbol]
    if symbol.startswith("PF_"):
        candidates.append("PI_" + symbol[3:])
    for candidate in candidates:
        url = (
            "https://futures.kraken.com/api/charts/v1/trade/"
            f"{candidate}/1m"
        )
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
        out.append(
            Bar(
                ts=float(idx * step_s),
                high=float(max(px)),
                low=float(min(px)),
                close=float(px[-1]),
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
    arm: ChurnArm, *, hard: float, soft: float, max_pos: float
) -> MarketMakerEngine:
    cfg = EngineConfig(
        quote_model="join_as",
        max_layers=int(arm.max_layers),
        maker_fee_bps=MAKER_FEE_BPS,
        fee_buffer_bps=FEE_BUFFER_BPS,
        clip_coin=float(arm.clip_coin),
        max_position_coin=float(max_pos),
        max_net_delta_coin=float(hard),
        soft_net_delta_coin=float(soft),
        soft_net_delta_frac=0.6,
        inventory_skew_bps=5.0,
        portfolio_skew_bps=8.0,
        inv_skew_loaded_mult=float(arm.inv_skew_loaded_mult),
        pf_first=bool(arm.pf_first),
        ff_join_extra_bps=float(arm.ff_join_extra_bps),
        ff_skip_add=bool(arm.ff_skip_add),
        pct_lim_long=2.0,
        pct_lim_short=2.0,
        max_book_spread_bps=55.0,
        book_join_buffer_bps=1.5,
        wide_book_opportunistic_bps=55.0,
        layer_offset_bps=(),
        min_layer_sep_bps=MIN_SEP_BPS,
        l0_inv_widen_bps=float(arm.l0_inv_widen_bps),
        early_soft_frac=0.5,
        max_same_side_non_ro=max(2, int(arm.max_layers)),
        inv_outer_first=False,
        as_gamma=0.1,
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
    return {
        "sharpe": sharpe,
        "n_bars": len(bars_v),
        "ret_mean": mu,
        "ret_vol": sd,
        "max_dd": max_dd,
        "equity_min": min(bars_v),
        "equity_end": bars_v[-1],
    }


def _downsample_curve(
    eq_ts: list[float], eq_vals: list[float], n: int = EQUITY_CURVE_POINTS
) -> dict[str, list[Any]]:
    if not eq_ts:
        return {"labels": [], "values": [], "ts": []}
    if len(eq_ts) <= n:
        labels = [
            datetime.fromtimestamp(t, tz=timezone.utc).strftime("%H:%M") for t in eq_ts
        ]
        return {"labels": labels, "values": list(eq_vals), "ts": list(eq_ts)}
    idxs = [round(i * (len(eq_ts) - 1) / (n - 1)) for i in range(n)]
    labels: list[str] = []
    values: list[float] = []
    ts_out: list[float] = []
    for i in idxs:
        t = eq_ts[i]
        labels.append(datetime.fromtimestamp(t, tz=timezone.utc).strftime("%H:%M"))
        values.append(float(eq_vals[i]))
        ts_out.append(float(t))
    return {"labels": labels, "values": values, "ts": ts_out}


def symbols_for_arm(arm: ChurnArm) -> list[str]:
    n_ff = max(0, min(int(arm.n_ff), len(FF_SYMBOLS)))
    ffs = list(FF_SYMBOLS[-n_ff:]) if n_ff else []
    return [PF_SYMBOL] + ffs


def run_arm(
    arm: ChurnArm,
    trades: list[Any],
    bars: list[Bar],
    *,
    hard: float,
    soft: float,
    max_pos: float,
    equity_usd: float,
) -> dict[str, Any]:
    if len(trades) < 200:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_tape"}

    symbols = symbols_for_arm(arm)
    specs = {s.symbol: s for s in catalog_from_symbols(symbols)}
    eng = engine_for(arm, hard=hard, soft=soft, max_pos=max_pos)
    fee_rate = MAKER_FEE_BPS * BPS
    trade_ts = [t.ts for t in trades]
    prices = [t.price for t in trades]
    t0 = trade_ts[0] + WARMUP_S
    t1 = trade_ts[-1] - max(MARKOUT_S) - 1.0
    if t1 <= t0 + 60:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_usable"}

    pos: dict[str, float] = {s: 0.0 for s in symbols}
    cash = 0.0
    fills: list[dict[str, Any]] = []
    mo1: list[float] = []
    mo5: list[float] = []
    inv_path: list[float] = []
    eq_ts: list[float] = []
    eq_vals: list[float] = []
    quote_steps = 0
    same_l0_steps = 0
    max_same_l0 = 0
    co_hit_events = 0
    flip_blocks = 0
    hard_events = 0
    fee_paid = 0.0
    flat_steps = 0
    two_sided = 0

    sticky: dict[str, list[QuoteLayer]] = {s: [] for s in symbols}
    sticky_mid: dict[str, float | None] = {s: None for s in symbols}
    force_requote = True
    flip_state = FlipCooldownState()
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

        net = float(sum(pos.values()))
        flip_state = update_flip_cooldown(
            flip_state,
            net=net,
            now=decision_ts,
            cooldown_s=float(arm.flip_cooldown_s),
        )
        flip_side = active_flip_block_side(flip_state, now=decision_ts)

        half = max(TICK, mid * 2e-4)
        bid, ask = mid - half, mid + half
        hist_bars = _asof_bars(bars, decision_ts, WICK_LOOKBACK)
        stink_bid, stink_ask = wick_levels(hist_bars, mid) if hist_bars else (None, None)
        equity_coin = equity_usd / mid
        n_inst = len(symbols)

        any_need = force_requote
        for sym in symbols:
            sm = sticky_mid[sym]
            if sm is None or not sticky[sym]:
                any_need = True
            elif abs(mid - sm) / sm * 1e4 >= MID_FOLLOW_BPS:
                any_need = True

        if any_need:
            for sym in symbols:
                intent = eng.compute_quotes(
                    specs[sym],
                    bid=bid,
                    ask=ask,
                    spot=mid,
                    position_size=pos[sym],
                    n_instruments=n_inst,
                    portfolio_net_delta=net,
                    equity_coin=equity_coin,
                    stink_bid_px=stink_bid,
                    stink_ask_px=stink_ask,
                )
                if flip_side:
                    intent = apply_flip_block(intent, flip_side)
                    if intent.reason == "flip_cooldown":
                        flip_blocks += 1
                sticky[sym] = list(intent.bids) + list(intent.asks)
                sticky_mid[sym] = mid
                if intent.no_trade or intent.flatten_required:
                    sticky[sym] = []
            force_requote = False

        quote_steps += 1
        if abs(net) < 0.5 * float(arm.clip_coin):
            flat_steps += 1

        by_side = l0_prices_by_side(sticky)
        for side_px in by_side.values():
            clustered, cluster_n = same_l0_cluster(side_px, tick=TICK)
            if clustered:
                same_l0_steps += 1
                max_same_l0 = max(max_same_l0, cluster_n)
                break

        n_bid = sum(
            1 for layers in sticky.values() for ly in layers if ly.side == "buy"
        )
        n_ask = sum(
            1 for layers in sticky.values() for ly in layers if ly.side == "sell"
        )
        if n_bid > 0 and n_ask > 0:
            two_sided += 1

        interval_end = min(t1, decision_ts + QUOTE_INTERVAL_S)
        i0 = bisect.bisect_left(trade_ts, decision_ts)
        i1 = bisect.bisect_left(trade_ts, interval_end)
        pending = {s: list(sticky[s]) for s in symbols}
        filled_keys: dict[str, set[tuple[str, float, int]]] = {
            s: set() for s in symbols
        }
        filled_any = False
        interval_fill_l0: dict[str, list[float]] = {"buy": [], "sell": []}

        for tr in trades[i0:i1]:
            for sym in symbols:
                rem: list[QuoteLayer] = []
                for ly in pending[sym]:
                    key = (ly.side, round(ly.price, 8), int(ly.layer))
                    if key in filled_keys[sym]:
                        continue
                    fillable = (
                        ly.side == "buy"
                        and tr.side == "sell"
                        and tr.price <= ly.price - TICK
                    ) or (
                        ly.side == "sell"
                        and tr.side == "buy"
                        and tr.price >= ly.price + TICK
                    )
                    if not fillable:
                        rem.append(ly)
                        continue
                    notional = ly.size * ly.price
                    fee = notional * fee_rate
                    fee_paid += fee
                    if ly.side == "buy":
                        cash -= notional + fee
                        pos[sym] += ly.size
                        signed_mo = +1.0
                    else:
                        cash += notional - fee
                        pos[sym] -= ly.size
                        signed_mo = -1.0
                    filled_keys[sym].add(key)
                    filled_any = True
                    if int(ly.layer) == 0 and not ly.reduce_only:
                        sk = "buy" if ly.side == "buy" else "sell"
                        interval_fill_l0[sk].append(float(ly.price))
                    p1 = _price_at(tr.ts + 1.0, trade_ts, prices)
                    p5 = _price_at(tr.ts + 5.0, trade_ts, prices)
                    if p1 is not None:
                        mo1.append(signed_mo * (p1 - ly.price) / ly.price * 1e4)
                    if p5 is not None:
                        mo5.append(signed_mo * (p5 - ly.price) / ly.price * 1e4)
                    fills.append(
                        {
                            "ts": tr.ts,
                            "symbol": sym,
                            "side": ly.side,
                            "px": ly.price,
                            "sz": ly.size,
                            "layer": ly.layer,
                        }
                    )
                pending[sym] = rem
                sticky[sym] = rem

            net = float(sum(pos.values()))
            inv_path.append(net)
            mark = cash + sum(pos[s] * tr.price for s in symbols)
            eq_ts.append(tr.ts)
            eq_vals.append(mark)
            if abs(net) >= hard - 1e-15:
                hard_events += 1
                for s in symbols:
                    sticky[s] = []
                force_requote = True
                break

        for side_px in interval_fill_l0.values():
            clustered, _ = same_l0_cluster(side_px, tick=TICK)
            if clustered:
                co_hit_events += 1
                break

        if filled_any:
            force_requote = True
        net = float(sum(pos.values()))
        inv_path.append(net)
        mark = cash + sum(pos[s] * mid for s in symbols)
        eq_ts.append(decision_ts)
        eq_vals.append(mark)
        decision_ts += QUOTE_INTERVAL_S

    last_mid = prices[-1]
    net = float(sum(pos.values()))
    fee_adj_eq = cash + sum(pos[s] * last_mid for s in symbols)
    n_fills = len(fills)
    px_counter = Counter(round(f["px"] / TICK) * TICK for f in fills)
    unique_fill_px = len(px_counter)
    top_cluster = max(px_counter.values()) if px_counter else 0
    same_price_frac = (top_cluster / n_fills) if n_fills else 0.0
    notional = sum(float(f["px"]) * float(f["sz"]) for f in fills)
    max_abs_net = max((abs(x) for x in inv_path), default=0.0)
    same_l0_frac = same_l0_steps / max(1, quote_steps)
    sharpe_stats = _sharpe_from_equity(eq_ts, eq_vals)
    curve = _downsample_curve(eq_ts, eq_vals)
    fills_by_sym = Counter(f["symbol"] for f in fills)

    return {
        "arm": arm.name,
        "status": "ok",
        "note": arm.note,
        "knobs": asdict(arm),
        "symbols": symbols,
        "n_instruments": len(symbols),
        "clip_coin": arm.clip_coin,
        "hard_band": hard,
        "soft_band": soft,
        "n_trades_tape": len(trades),
        "n_quote_steps": quote_steps,
        "n_fills": n_fills,
        "fills_by_symbol": dict(fills_by_sym),
        "fills_per_hour": n_fills
        / max(1e-9, (trade_ts[-1] - trade_ts[0]) / 3600.0),
        "unique_fill_prices": unique_fill_px,
        "same_price_top_frac": same_price_frac,
        "notional_traded": notional,
        "max_abs_net": max_abs_net,
        "final_net": net,
        "time_two_sided": two_sided / max(1, quote_steps),
        "time_flat": flat_steps / max(1, quote_steps),
        "hard_events": hard_events,
        "flip_block_applies": flip_blocks,
        "same_l0_steps": same_l0_steps,
        "same_l0_frac": same_l0_frac,
        "max_same_l0_stack": max_same_l0,
        "co_hit_events": co_hit_events,
        "fee_paid": fee_paid,
        "fee_adj_equity": fee_adj_eq,
        "final_equity": fee_adj_eq,
        "sharpe": sharpe_stats.get("sharpe"),
        "max_dd": sharpe_stats.get("max_dd"),
        "equity_min": sharpe_stats.get("equity_min"),
        "markout_1s_mean": _mean(mo1),
        "markout_5s_mean": _mean(mo5),
        "equity_curve": curve,
        "tape_start": datetime.fromtimestamp(trade_ts[0], tz=timezone.utc).isoformat(),
        "tape_end": datetime.fromtimestamp(trade_ts[-1], tz=timezone.utc).isoformat(),
    }


def score_arm(r: dict[str, Any]) -> tuple[float, float, float, float, float]:
    """Prefer fee-adj equity, fewer co-hits, fewer same-L0, more fills, smaller |inv|.

    Co-hit (simultaneous multi-instrument L0 fills) is the live margin-waste
    proxy; same-L0 can stay high when two FFs twin at the same stagger.
    """
    eq = float(r.get("fee_adj_equity") or -1e18)
    cohit = -float(r.get("co_hit_events") or 0.0)
    same = -float(r.get("same_l0_frac") or 0.0)
    fills = float(r.get("n_fills") or 0.0)
    inv = -float(r.get("max_abs_net") or 0.0)
    return (eq, cohit, same, fills, inv)


def rank_arms(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ok = [r for r in rows if r.get("status") == "ok"]
    return sorted(ok, key=score_arm, reverse=True)


def pick_winner(ranked: list[dict[str, Any]]) -> dict[str, Any]:
    if not ranked:
        return {"winner": None, "verdict": "BLOCKED", "reason": "no ok arms"}
    baseline = next((r for r in ranked if r["arm"] == "baseline_btc"), None)
    fat = next((r for r in ranked if r["arm"] == "fat_clip"), None)
    candidates = [r for r in ranked if r["arm"] != "fat_clip"]
    winner = candidates[0] if candidates else ranked[0]
    base_eq = float(baseline["fee_adj_equity"]) if baseline else None
    win_eq = float(winner["fee_adj_equity"])
    base_same = float(baseline["same_l0_frac"]) if baseline else None
    win_same = float(winner["same_l0_frac"])
    base_co = int(baseline.get("co_hit_events") or 0) if baseline else None
    win_co = int(winner.get("co_hit_events") or 0)
    beats_base = base_eq is None or win_eq >= base_eq - 1e-12
    fewer_cohits = base_co is None or win_co <= base_co
    unstacks = base_same is None or win_same <= base_same + 1e-12 or fewer_cohits
    fat_loses = True
    if fat is not None and candidates:
        fat_loses = float(fat["fee_adj_equity"]) <= win_eq + 1e-9
    if (
        beats_base
        and fewer_cohits
        and winner["arm"] != "baseline_btc"
        and fat_loses
    ):
        verdict = "PASS_CHURN"
        reason = (
            f"{winner['arm']} beats baseline on fee-adj equity "
            f"({win_eq:+.4f}"
            + (f" vs {base_eq:+.4f}" if base_eq is not None else "")
            + f") and co-hits {win_co}"
            + (f" vs {base_co}" if base_co is not None else "")
            + f"; same-L0 {win_same:.3f}"
            + (f" vs {base_same:.3f}" if base_same is not None else "")
        )
    elif winner["arm"] == "baseline_btc":
        verdict = "BASELINE_HOLDS"
        reason = "No churn variant clearly beats baseline on fee-adj equity + co-hits"
    else:
        verdict = "MIXED"
        reason = (
            f"{winner['arm']} tops score but check vs baseline "
            f"(eqΔ={win_eq - (base_eq or win_eq):+.4f}, "
            f"cohitΔ={win_co - (base_co or win_co):+d}, "
            f"sameL0Δ={win_same - (base_same or win_same):+.3f})"
        )
    knobs = winner.get("knobs") or {}
    return {
        "winner": winner["arm"],
        "verdict": verdict,
        "reason": reason,
        "fat_control_loses": fat_loses,
        "winner_knobs": knobs,
        "top3": [r["arm"] for r in candidates[:3]],
        "vs_baseline": {
            "equity_delta": (win_eq - base_eq) if base_eq is not None else None,
            "same_l0_delta": (win_same - base_same) if base_same is not None else None,
            "co_hit_delta": (win_co - base_co) if base_co is not None else None,
            "fills_delta": (
                int(winner["n_fills"]) - int(baseline["n_fills"])
                if baseline
                else None
            ),
        },
    }


def run_bakeoff(*, pages: int, refresh: bool, equity_usd: float) -> dict[str, Any]:
    print(f"\n=== BTC churn bakeoff pages={pages} equity_usd={equity_usd} ===")
    trades, src = load_or_fetch_trades(PF_SYMBOL, max_pages=pages, refresh=refresh)
    print(f"trades n={len(trades)} src={src}")
    bars = fetch_ohlc(PF_SYMBOL)
    ohlc_src = "kraken_1m"
    if not bars:
        bars = bars_from_trades(trades)
        ohlc_src = "synthetic_from_trades"
    print(f"ohlc n={len(bars)} src={ohlc_src}")

    mid0 = float(trades[len(trades) // 2].price) if trades else DEFAULT_MID_REF
    sizing = usd_knobs(
        equity_usd,
        mid=mid0,
        util_frac=UTIL_FRAC,
        sleeve_frac=SLEEVE_FRAC,
        clip_usd_frac=CLIP_USD_FRAC,
        max_clip_usd=MAX_CLIP_USD,
        hard_net_usd_frac=HARD_NET_USD_FRAC,
        max_clip_coin=MAX_CLIP_COIN,
        size_decimals=4,
    )
    hard = float(sizing.max_net_delta_coin)
    soft = hard * 0.6
    max_pos = max(hard, float(sizing.max_position_coin), MICRO_CLIP * 10)
    print(
        f"sizing mid≈{mid0:.1f} sleeve=${sizing.sleeve_usd:.1f} "
        f"clip={MICRO_CLIP} hard={hard:.6g} soft={soft:.6g}"
    )

    arms = build_btc_churn_arms()
    rows: list[dict[str, Any]] = []
    for arm in arms:
        t0 = time.time()
        print(f"  arm {arm.name} ...", flush=True)
        row = run_arm(
            arm,
            trades,
            bars,
            hard=hard,
            soft=soft,
            max_pos=max_pos,
            equity_usd=equity_usd,
        )
        row["runtime_s"] = round(time.time() - t0, 3)
        rows.append(row)
        if row.get("status") == "ok":
            print(
                f"    eq={row['fee_adj_equity']:+.4f} fills={row['n_fills']} "
                f"sameL0={row['same_l0_frac']:.3f} cohit={row['co_hit_events']} "
                f"max|inv|={row['max_abs_net']:.6g} dd={row['max_dd']}"
            )
        else:
            print(f"    blocked={row.get('blocker')}")

    ranked = rank_arms(rows)
    decision = pick_winner(ranked)
    payload = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "symbol": PF_SYMBOL,
        "ff_symbols": list(FF_SYMBOLS),
        "pages": pages,
        "tape_src": src,
        "ohlc_src": ohlc_src,
        "equity_usd": equity_usd,
        "sizing": {
            "mid_ref": mid0,
            "sleeve_usd": sizing.sleeve_usd,
            "hard": hard,
            "soft": soft,
            "max_pos": max_pos,
            "micro_clip": MICRO_CLIP,
            "fat_clip": FAT_CLIP,
            "sleeve_frac": SLEEVE_FRAC,
        },
        "arms": rows,
        "ranked": [r["arm"] for r in ranked],
        "decision": decision,
        "live_drop_in_recommendation": {
            "apply": decision.get("verdict") in ("PASS_CHURN", "MIXED"),
            "knobs": decision.get("winner_knobs"),
            "note": (
                "Disk-only drop-in for kraken-mm (BTC); do not restart until asked. "
                "ETH zz-inventory-churn.conf untouched."
            ),
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    print(f"\nWrote {JSON_OUT}")
    print(
        f"WINNER={decision.get('winner')} verdict={decision.get('verdict')} "
        f"reason={decision.get('reason')}"
    )
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pages", type=int, default=DEFAULT_PAGES)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="pages=40 quick pass")
    ap.add_argument("--equity-usd", type=float, default=DEFAULT_EQUITY_USD)
    args = ap.parse_args()
    pages = 40 if args.smoke else int(args.pages)
    run_bakeoff(pages=pages, refresh=bool(args.refresh), equity_usd=float(args.equity_usd))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
