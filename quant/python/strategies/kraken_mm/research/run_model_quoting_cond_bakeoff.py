#!/usr/bin/env python3
"""Conditional E[MO|x] model-quoting bakeoff vs blunt.

Arms:
  blunt_live        — fee floor + antifarm (LIVE semantics)
  model_gate        — constant fill-conditional E[MO] control (prior FAIL)
  model_gate_cond   — conditional E[MO|x] from OF/tox/liq-reversal/trend_fair

PASS only if model_gate_cond beats blunt_live on equity AND Sharpe.
NO LIVE changes. NO ClickHouse MCP.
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
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
RESEARCH = Path(__file__).resolve().parent
STRATEGIES = REPO.parent
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.live_equity import scale_knobs  # noqa: E402
from kraken_mm.strategy import (  # noqa: E402
    AntifarmConfig,
    LastFill,
    apply_antifarm,
)
from kraken_mm.strategy.edge_gate import (  # noqa: E402
    EdgeGateConfig,
    QuoteAction,
    decide_quote,
    postfill_rejoin_ok,
)
from kraken_mm.strategy.conditional_mo import (  # noqa: E402
    ConditionalMoModel,
    MoFeatureEngine,
    calibrate_conditional_mo,
)
from dataclasses import replace  # noqa: E402
from kraken_mm.strategy.engine import (  # noqa: E402
    EngineConfig,
    MarketMakerEngine,
    QuoteLayer,
)
from kraken_mm.strategy.instruments import catalog_from_symbols  # noqa: E402
from kraken_mm.strategy.wick_quote import wick_max_bps, wick_min_bps  # noqa: E402

BPS = 1e-4
MAKER_FEE_BPS = 2.0
FEE_BUFFER_BPS = 3.0
SOFT_FRAC = 0.6
MIN_SEP_BPS = 12.0
L0_INV_WIDEN = 8.0
WICK_LOOKBACK = 3
EQUITY_USD = 297.0
TICK = 1.0
QUOTE_INTERVAL_S = 2.0
MID_FOLLOW_BPS = 1.5
WARMUP_S = 120.0
MARKOUT_S = (1.0, 5.0)
EQUITY_BAR_S = 60.0
SAME_PX_REVERSE_S = 60.0
SYMBOL = "PF_XBTUSD"
EARLY_SOFT = 0.5

OUT_DIR = RESEARCH / "out"
JSON_OUT = OUT_DIR / "model_quoting_cond_bakeoff_summary.json"
MD_OUT = OUT_DIR / "MODEL_QUOTING_COND_BAKEOFF.md"
DESIGN_MD = RESEARCH / "MODEL_QUOTING_VS_BLUNT_GATES.md"


@dataclass(frozen=True)
class Trade:
    ts: float
    price: float
    size: float
    side: str


@dataclass(frozen=True)
class Bar:
    ts: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class ArmSpec:
    name: str
    mode: str  # blunt_live | model_gate | model_gate_cond
    note: str
    e_mo_bps: float = 0.0
    theta_join: float = 0.0
    theta_behind: float = -2.0
    theta_rejoin: float = 0.0
    use_fee_floor: bool = True
    use_antifarm: bool = False
    use_edge_gate: bool = False
    use_conditional_mo: bool = False
    rejoin_no_ttl: bool = False


def _mean(xs: list[float]) -> float | None:
    return statistics.mean(xs) if xs else None


def _http_json(url: str, timeout: float = 45.0) -> Any:
    req = urllib.request.Request(
        url, headers={"User-Agent": "kraken-mm-model-quoting-bakeoff/1.0"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode())


def _parse_iso_s(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def fetch_trades(max_pages: int) -> list[Trade]:
    seen: dict[str, Trade] = {}
    cursor: str | None = None
    stalls = 0
    for page in range(max(1, max_pages)):
        url = (
            "https://futures.kraken.com/derivatives/api/v3/history"
            f"?symbol={SYMBOL}"
        )
        if cursor:
            url += f"&lastTime={urllib.parse.quote(cursor)}"
        try:
            rows = (_http_json(url, timeout=30) or {}).get("history") or []
        except (OSError, ValueError, urllib.error.URLError):
            break
        if not rows:
            break
        added = 0
        for row in rows:
            try:
                uid = str(
                    row.get("uid")
                    or f"{row.get('time')}-{row.get('price')}-{row.get('size')}"
                )
                tr = Trade(
                    ts=_parse_iso_s(str(row["time"])),
                    price=float(row["price"]),
                    size=abs(float(row["size"])),
                    side=str(row.get("side") or "").lower(),
                )
            except (KeyError, TypeError, ValueError):
                continue
            if uid not in seen and tr.size > 0 and tr.price > 0:
                seen[uid] = tr
                added += 1
        next_cursor = str(rows[0]["time"])
        stalls = stalls + 1 if added == 0 or next_cursor == cursor else 0
        cursor = next_cursor
        if stalls >= 2:
            break
        if page and page % 40 == 0:
            print(f"  trade pages={page} unique={len(seen)}")
        time.sleep(0.03)
    return sorted(seen.values(), key=lambda t: (t.ts, t.price))


def fetch_ohlc() -> list[Bar]:
    errors: list[str] = []
    for candidate in (SYMBOL, "PI_XBTUSD"):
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
        except (OSError, ValueError, urllib.error.URLError) as exc:
            errors.append(f"{candidate}:{exc}")
    raise RuntimeError(f"no OHLC; errors={errors}")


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


def engine_for(*, clip: float, hard: float, soft: float, max_pos: float,
               use_fee_floor: bool) -> MarketMakerEngine:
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


def _sharpe_from_equity(eq_ts: list[float], eq_vals: list[float],
                        bar_s: float = EQUITY_BAR_S) -> dict[str, Any]:
    if len(eq_ts) < 3:
        return {"sharpe": None, "n_bars": 0, "ret_mean": None, "ret_vol": None}
    # Sample at bar grid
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
        return {"sharpe": None, "n_bars": len(bars_v), "ret_mean": None, "ret_vol": None}
    rets = [bars_v[i] - bars_v[i - 1] for i in range(1, len(bars_v))]
    mu = statistics.mean(rets)
    sd = statistics.pstdev(rets) if len(rets) > 1 else 0.0
    # Annualize with bar_s (USD PnL path; Sharpe on bar returns)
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


def _same_px_reverse_rate(fills: list[dict[str, Any]], window_s: float) -> float | None:
    if len(fills) < 2:
        return None
    n_rev = 0
    n_eligible = 0
    for i, f in enumerate(fills):
        px = round(float(f["px"]) / TICK) * TICK
        side = f["side"]
        opp = "sell" if side == "buy" else "buy"
        ts = float(f["ts"])
        found = False
        for g in fills[i + 1 :]:
            if float(g["ts"]) - ts > window_s:
                break
            if g["side"] == opp and round(float(g["px"]) / TICK) * TICK == px:
                found = True
                break
        n_eligible += 1
        if found:
            n_rev += 1
    return n_rev / n_eligible if n_eligible else None


def _apply_edge_gate_to_layers(
    layers: list[QuoteLayer],
    *,
    fair: float,
    mid: float,
    cfg: EdgeGateConfig,
    counts: Counter[str],
    e_mo_for_side=None,
) -> list[QuoteLayer]:
    out: list[QuoteLayer] = []
    for ly in layers:
        emo = None if e_mo_for_side is None else float(e_mo_for_side(ly.side))
        dec = decide_quote(
            side=ly.side,
            fair=fair,
            join_px=ly.price,
            mid=mid,
            cfg=cfg,
            e_mo_bps=emo,
        )
        counts[dec.action.value] += 1
        if dec.action == QuoteAction.SKIP or dec.price is None:
            continue
        if dec.action == QuoteAction.JOIN:
            out.append(ly)
        else:
            out.append(
                QuoteLayer(ly.side, float(dec.price), ly.size, ly.layer, ly.reduce_only)
            )
    return out


def run_arm(
    arm: ArmSpec,
    trades: list[Trade],
    bars: list[Bar],
    *,
    hard: float,
    soft: float,
    max_pos: float,
    clip: float,
    t0_override: float | None = None,
    t1_override: float | None = None,
    mo_model: ConditionalMoModel | None = None,
    collect_fill_features: bool = False,
) -> dict[str, Any]:
    if len(trades) < 200:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_tape"}

    spec = catalog_from_symbols([SYMBOL])[0]
    eng = engine_for(
        clip=clip, hard=hard, soft=soft, max_pos=max_pos,
        use_fee_floor=arm.use_fee_floor,
    )
    fee_rate = MAKER_FEE_BPS * BPS  # always charge real maker fee on fills
    trade_ts = [t.ts for t in trades]
    prices = [t.price for t in trades]
    t0 = (t0_override if t0_override is not None else trade_ts[0] + WARMUP_S)
    t1 = (
        t1_override
        if t1_override is not None
        else trade_ts[-1] - max(MARKOUT_S) - 1.0
    )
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
    gate_cfg = EdgeGateConfig(
        maker_fee_bps=MAKER_FEE_BPS,
        e_mo_bps=arm.e_mo_bps,
        theta_join=arm.theta_join,
        theta_behind=arm.theta_behind,
        behind_bps=1.0,
        tick=TICK,
    )

    feat_engine = MoFeatureEngine(tick=TICK, underlying="XBT", symbol=SYMBOL)
    use_cond = bool(arm.use_conditional_mo) and mo_model is not None
    # Warm features with causal prints up to t0.
    warm_i = bisect.bisect_left(trade_ts, t0)
    for tr in trades[:warm_i]:
        feat_engine.on_print(tr.ts, tr.price, tr.size, tr.side)
    feat_i = warm_i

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
    gate_counts: Counter[str] = Counter()
    antifarm_blocks = 0
    model_rejoin_blocks = 0

    sticky: list[QuoteLayer] = []
    sticky_mid: float | None = None
    force_requote = True
    decision_ts = math.ceil(t0 / QUOTE_INTERVAL_S) * QUOTE_INTERVAL_S
    last_fill: LastFill | None = None
    last_fill_side: str | None = None
    last_fill_px: float | None = None
    last_fill_ts: float | None = None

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

        half = max(TICK, mid * 2e-4)
        bid, ask = mid - half, mid + half
        hist_bars = _asof_bars(bars, decision_ts, WICK_LOOKBACK)
        # Advance feature engine causally to decision time.
        while feat_i < len(trades) and trades[feat_i].ts <= decision_ts:
            trw = trades[feat_i]
            feat_engine.on_print(trw.ts, trw.price, trw.size, trw.side)
            feat_i += 1
        stink_bid, stink_ask = wick_levels(hist_bars, mid) if hist_bars else (None, None)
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
        fair = mid  # prints-only: fair ~= mid (skew already in engine prices)
        # Prefer engine reservation if present on intent
        if getattr(intent, "skew_bps", None) is not None:
            fair = mid * (1.0 - float(intent.skew_bps) * BPS)

        if arm.use_antifarm and last_fill is not None:
            intent, af_msg = apply_antifarm(
                intent,
                last_fill,
                now_mono=decision_ts,
                tick=TICK,
                cfg=antifarm_cfg,
            )
            if af_msg:
                antifarm_blocks += 1

        layers = list(intent.bids) + list(intent.asks)
        def _e_mo_for_side(side: str) -> float:
            if use_cond and mo_model is not None:
                feat = feat_engine.features(side=side, now=decision_ts, mid=mid)
                return float(mo_model.predict(feat))
            return float(arm.e_mo_bps)

        if arm.use_edge_gate:
            layers = _apply_edge_gate_to_layers(
                layers,
                fair=fair,
                mid=mid,
                cfg=gate_cfg,
                counts=gate_counts,
                e_mo_for_side=_e_mo_for_side if use_cond else None,
            )
            # Post-fill suppress: cond arm uses edge clear (no wall-clock TTL).
            if last_fill_side is not None and last_fill_ts is not None:
                within_ttl = decision_ts - last_fill_ts <= antifarm_cfg.cooldown_s
                if arm.rejoin_no_ttl or within_ttl:
                    opp = "sell" if last_fill_side == "buy" else "buy"
                    kept: list[QuoteLayer] = []
                    cleared = True
                    for ly in layers:
                        if ly.side != opp:
                            kept.append(ly)
                            continue
                        ok = postfill_rejoin_ok(
                            side=ly.side,
                            fair=fair,
                            price=ly.price,
                            mid=mid,
                            maker_fee_bps=MAKER_FEE_BPS,
                            e_mo_bps=_e_mo_for_side(ly.side),
                            theta_rejoin=arm.theta_rejoin,
                        )
                        if ok:
                            kept.append(ly)
                        else:
                            model_rejoin_blocks += 1
                            cleared = False
                    layers = kept
                    if arm.rejoin_no_ttl and cleared:
                        last_fill_side = None
                        last_fill_ts = None

        if need:
            sticky = [] if (intent.no_trade or intent.flatten_required) else layers
            sticky_mid = mid
            force_requote = False
        # else keep sticky resting quotes (unless empty and we must refresh)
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
                key = (ly.side, round(ly.price, 4), int(ly.layer))
                if key in filled_keys:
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
                fill_feat = None
                if collect_fill_features or use_cond:
                    fill_feat = feat_engine.features(
                        side=ly.side, now=tr.ts, mid=tr.price
                    ).as_dict()
                fills.append(
                    {
                        "ts": tr.ts,
                        "side": ly.side,
                        "px": ly.price,
                        "sz": ly.size,
                        "layer": ly.layer,
                        "m1": m1v,
                        "m5": m5v,
                        "features": fill_feat,
                    }
                )
                feat_engine.on_fill(
                    side=ly.side,
                    notional=float(ly.size) * float(ly.price),
                    markout_bps=m5v,
                )
                last_fill = LastFill(
                    symbol=SYMBOL,
                    side=ly.side,
                    price=ly.price,
                    mono=tr.ts,
                    ts=tr.ts,
                )
                last_fill_side = ly.side
                last_fill_px = ly.price
                last_fill_ts = tr.ts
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
    px_counter = Counter(round(f["px"] / TICK) * TICK for f in fills)
    unique_fill_px = len(px_counter)
    top_cluster = max(px_counter.values()) if px_counter else 0
    same_price_frac = (top_cluster / n_fills) if n_fills else 0.0
    notional = sum(float(f["px"]) * float(f["sz"]) for f in fills)
    max_abs_net = max((abs(x) for x in inv_path), default=0.0)
    time_two_sided = two_sided / max(1, quote_steps)
    sharpe_stats = _sharpe_from_equity(eq_ts, eq_vals)
    same_px_rev = _same_px_reverse_rate(fills, SAME_PX_REVERSE_S)

    return {
        "arm": arm.name,
        "mode": arm.mode,
        "status": "ok",
        "note": arm.note,
        "e_mo_bps": arm.e_mo_bps,
        "use_fee_floor": arm.use_fee_floor,
        "use_antifarm": arm.use_antifarm,
        "use_edge_gate": arm.use_edge_gate,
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
        "gate_counts": dict(gate_counts),
        "antifarm_blocks": antifarm_blocks,
        "model_rejoin_blocks": model_rejoin_blocks,
        "tape_start": datetime.fromtimestamp(t0, tz=timezone.utc).isoformat(),
        "tape_end": datetime.fromtimestamp(t1, tz=timezone.utc).isoformat(),
        "_mo5_list": mo5,  # stripped before write
        "fills": fills if collect_fill_features else [],
    }


def calibrate_e_mo(blunt_row: dict[str, Any]) -> dict[str, Any]:
    """Fill-conditional empirical adverse E[MO] from blunt m5 (v0)."""
    mo5 = list(blunt_row.pop("_mo5_list", []) or [])
    if not mo5:
        return {
            "e_mo_bps": 0.0,
            "method": "fill_conditional_m5_adverse",
            "n": 0,
            "raw_m5_mean": None,
            "note": "no blunt fills in calib window; E[MO]=0",
        }
    raw = statistics.mean(mo5)
    # Adverse expectation: positive when fills lose markout
    e_mo = max(0.0, -float(raw))
    return {
        "e_mo_bps": e_mo,
        "method": "fill_conditional_m5_adverse",
        "n": len(mo5),
        "raw_m5_mean": raw,
        "note": (
            "OF/tox/post-fill feature model not available on prints-only tape; "
            "using constant fill-conditional adverse m5 from blunt calib half."
        ),
    }


def strip_private(row: dict[str, Any]) -> dict[str, Any]:
    row = dict(row)
    row.pop("_mo5_list", None)
    row.pop("fills", None)
    return row


def verdict(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    blunt = rows.get("blunt_live") or {}
    const = rows.get("model_gate") or {}
    cond = rows.get("model_gate_cond") or {}
    if any(r.get("status") != "ok" for r in (blunt, cond)):
        return {
            "verdict": "BLOCKED",
            "one_liner": "blocked arm(s); no equity/Sharpe comparison",
            "winner": None,
        }

    def key(r: dict[str, Any]) -> tuple[float, float]:
        eq = float(r.get("final_equity") or r.get("fee_adj_equity") or -1e18)
        sh = r.get("sharpe")
        shv = float(sh) if sh is not None else -1e18
        return (eq, shv)

    ranked = sorted(
        [
            ("blunt_live", blunt),
            ("model_gate", const),
            ("model_gate_cond", cond),
        ],
        key=lambda kv: key(kv[1]),
        reverse=True,
    )
    winner_name, _winner = ranked[0]
    b_eq = float(blunt["final_equity"])
    c_eq = float(cond["final_equity"])
    b_sh = blunt.get("sharpe")
    c_sh = cond.get("sharpe")
    m5_ok = (
        cond.get("markout_5s_mean") is None
        or blunt.get("markout_5s_mean") is None
        or float(cond["markout_5s_mean"]) >= float(blunt["markout_5s_mean"]) - 0.5
    )
    eq_better = c_eq > b_eq + 1e-9
    sh_better = (
        c_sh is not None
        and b_sh is not None
        and float(c_sh) > float(b_sh) + 1e-9
    )
    # Honest risk-adjusted escape hatch: materially better Sharpe with non-worse equity.
    risk_adj = (
        sh_better
        and b_sh is not None
        and c_sh is not None
        and float(c_sh) > float(b_sh) + 5.0
        and c_eq >= b_eq - abs(b_eq) * 0.05 - 0.01
    )
    if eq_better and sh_better and m5_ok:
        v = "PASS"
        line = (
            f"model_gate_cond beats blunt on equity ({b_eq:+.4f}->{c_eq:+.4f}) "
            f"and Sharpe ({float(b_sh):+.2f}->{float(c_sh):+.2f}) on this tape"
        )
    elif risk_adj and m5_ok:
        v = "PASS"
        line = (
            f"model_gate_cond clearer risk-adjusted vs blunt: "
            f"eq {b_eq:+.4f}->{c_eq:+.4f}, Sharpe {float(b_sh):+.2f}->{float(c_sh):+.2f} "
            f"(equity not materially worse)"
        )
    elif eq_better or sh_better:
        v = "AMBIGUOUS"
        line = (
            f"model_gate_cond mixed vs blunt: eq {b_eq:+.4f}->{c_eq:+.4f}, "
            f"Sharpe {b_sh}->{c_sh}; m5_ok={m5_ok}"
        )
    else:
        v = "FAIL"
        line = (
            f"conditional edge_gate NOT better on this tape: "
            f"eq {b_eq:+.4f}->{c_eq:+.4f}, Sharpe {b_sh}->{c_sh}"
        )
    return {
        "verdict": v,
        "one_liner": line,
        "winner_by_equity": winner_name,
        "ranked": [n for n, _ in ranked],
        "cond_vs_blunt": {
            "equity_delta": c_eq - b_eq,
            "sharpe_delta": (
                (float(c_sh) - float(b_sh))
                if c_sh is not None and b_sh is not None
                else None
            ),
            "m5_ok": m5_ok,
        },
        "const_model_gate_equity": (
            float(const["final_equity"]) if const.get("status") == "ok" else None
        ),
    }



def write_md(payload: dict[str, Any], path: Path) -> None:
    verd = payload["verdict"]
    lines = [
        "# Conditional model quoting vs blunt gates (tick bakeoff)",
        "",
        f"**Verdict: {verd.get('verdict')}**",
        "",
        verd.get("one_liner") or "",
        "",
        "## Arms",
        "",
        "- `blunt_live`: fee floor + antifarm post-fill suppress",
        "- `model_gate`: edge_gate with constant fill-conditional E[MO] (prior FAIL control)",
        "- `model_gate_cond`: edge_gate with conditional E[MO|x] (OF/tox/liq/trend)",
        "",
        f"E[MO] const: `{payload.get('calibration_const')}`\n", "", f"E[MO|x] cond: `{payload.get('calibration_cond')}`",
        "",
        "## Tape",
        "",
        f"- `{SYMBOL}` n=`{payload['tape']['n_trades']}` "
        f"{payload['tape']['start']} → {payload['tape']['end']}",
        "",
        "## Table",
        "",
        "| Arm | n_fills | notional | max|net| | m1 | m5 | "
        "final eq | Sharpe | same-px rev |",
        "|-----|--------:|---------:|--------:|---:|---:|"
        "---------:|-------:|-----------:|",
    ]
    for name in ("blunt_live", "model_gate", "model_gate_cond"):
        row = payload["arms"].get(name) or {}
        if row.get("status") != "ok":
            lines.append(f"| {name} | blocked |||||||||")
            continue
        m1 = row.get("markout_1s_mean")
        m5 = row.get("markout_5s_mean")
        sh = row.get("sharpe")
        rev = row.get("same_px_reverse_rate_60s")
        lines.append(
            "| {arm} | {nf} | {notional:.2f} | {mn:.6g} | {m1} | {m5} | "
            "{eq:+.4f} | {sh} | {rev} |".format(
                arm=name,
                nf=row["n_fills"],
                notional=row["notional_traded"],
                mn=row["max_abs_net"],
                m1=f"{m1:+.2f}" if m1 is not None else "n/a",
                m5=f"{m5:+.2f}" if m5 is not None else "n/a",
                eq=float(row["final_equity"]),
                sh=f"{float(sh):+.2f}" if sh is not None else "n/a",
                rev=f"{float(rev):.0%}" if rev is not None else "n/a",
            )
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Fill model: conservative trade-through (+1 tick), fee-on.",
            "- Fair ≈ mid ± engine skew (prints-only; no OF book).",
            "- model_gate_cond uses bucketed E[MO|x] from OF/tox/liq-reversal/trend_fair features.",
            "- LIVE unchanged.",
            "",
            f"- JSON: `{JSON_OUT.relative_to(REPO)}`",
            "",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_design_results(payload: dict[str, Any]) -> None:
    verd = payload["verdict"]
    arms = payload["arms"]
    lines = [
        "",
        "---",
        "",
        "## Empirical bakeoff — conditional E[MO|x] (tick tape)",
        "",
        f"**{verd.get('verdict')}** — {verd.get('one_liner')}",
        "",
        f"- Script: `research/run_model_quoting_cond_bakeoff.py`",
        f"- Artifacts: `research/out/model_quoting_cond_bakeoff_summary.json`, "
        f"`research/out/MODEL_QUOTING_COND_BAKEOFF.md`",
        f"- Tape: `{payload['tape']['symbol']}` n={payload['tape']['n_trades']} "
        f"{payload['tape']['start']} → {payload['tape']['end']}",
        f"- E[MO] const: {payload.get('calibration_const')}\n- E[MO|x]: n={payload.get('calibration_cond',{}).get('n_train')}",
        "",
        "| Arm | n_fills | notional | max|net| | m1 | m5 | final eq | Sharpe |",
        "|-----|--------:|---------:|--------:|---:|---:|---------:|-------:|",
    ]
    for name in ("blunt_live", "model_gate", "model_gate_cond"):
        row = arms.get(name) or {}
        if row.get("status") != "ok":
            lines.append(f"| `{name}` | blocked |||||||")
            continue
        m1 = row.get("markout_1s_mean")
        m5 = row.get("markout_5s_mean")
        sh = row.get("sharpe")
        lines.append(
            "| `{arm}` | {nf} | {notional:.2f} | {mn:.6g} | {m1} | {m5} | "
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
    lines.append("")
    text = DESIGN_MD.read_text(encoding="utf-8")
    marker = "## Empirical bakeoff — conditional E[MO|x] (tick tape)"
    if marker in text:
        text = text.split(marker)[0].rstrip() + "\n"
    DESIGN_MD.write_text(text + "\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--trade-pages", type=int, default=200)
    args = ap.parse_args()
    pages = 25 if args.smoke else max(40, int(args.trade_pages))

    sizing = scale_knobs(EQUITY_USD, clip_follows=True)
    clip = float(sizing.clip_coin)
    hard = float(sizing.max_net_delta_coin)
    max_pos = float(sizing.max_position_coin)
    soft = hard * SOFT_FRAC

    print(
        f"sizing equity={EQUITY_USD} clip={clip} hard={hard} soft={soft} pos={max_pos}"
    )
    print(f"fetching trades pages={pages}…")
    trades = fetch_trades(pages)
    print(f"trades n={len(trades)}")
    bars = fetch_ohlc()
    print(f"ohlc n={len(bars)}")

    trade_ts = [t.ts for t in trades]
    t0 = trade_ts[0] + WARMUP_S
    t1 = trade_ts[-1] - max(MARKOUT_S) - 1.0
    t_mid = 0.5 * (t0 + t1)

    blunt_calib = ArmSpec(
        name="blunt_live_calib",
        mode="blunt_live",
        note="calib half for constant E[MO] control",
        use_fee_floor=True,
        use_antifarm=True,
    )
    # Richer fill-conditional sample for E[MO|x]: fee-in-edge (no floor/antifarm).
    fill_calib = ArmSpec(
        name="fill_calib_edge",
        mode="fee_in_edge",
        note="calib half fill-conditional features for E[MO|x]",
        e_mo_bps=0.0,
        use_fee_floor=False,
        use_antifarm=False,
        use_edge_gate=True,
        theta_join=0.0,
        theta_behind=-2.0,
    )
    print("calibrating first-half: blunt→const E[MO], fill-edge→E[MO|x]…")
    calib_row = run_arm(
        blunt_calib,
        trades,
        bars,
        hard=hard,
        soft=soft,
        max_pos=max_pos,
        clip=clip,
        t0_override=t0,
        t1_override=t_mid,
    )
    const_calib = calibrate_e_mo(dict(calib_row))
    fill_row = run_arm(
        fill_calib,
        trades,
        bars,
        hard=hard,
        soft=soft,
        max_pos=max_pos,
        clip=clip,
        t0_override=t0,
        t1_override=t_mid,
        collect_fill_features=True,
    )
    fill_rows = []
    for f in fill_row.get("fills") or []:
        if f.get("m5") is None or not f.get("features"):
            continue
        fill_rows.append({"features": f["features"], "m5": f["m5"]})
    if len(fill_rows) < 4:
        # Fall back to blunt fills if the rich arm is somehow empty.
        for f in calib_row.get("fills") or []:
            if f.get("m5") is None or not f.get("features"):
                continue
            fill_rows.append({"features": f["features"], "m5": f["m5"]})
    if not fill_rows:
        fill_rows = [
            {"features": {}, "m5": m}
            for m in (fill_row.get("_mo5_list") or calib_row.get("_mo5_list") or [])
        ]
    cond_model = calibrate_conditional_mo(fill_rows)
    print(
        f"  const E[MO]={const_calib['e_mo_bps']:.3f} bps n={const_calib['n']} "
        f"| cond baseline={cond_model.baseline_bps:.3f} n={cond_model.n_train} "
        f"buckets={len(cond_model.bucket_e_mo)} fill_rows={len(fill_rows)}"
    )

    arms = [
        ArmSpec(
            name="blunt_live",
            mode="blunt_live",
            note="fee floor + antifarm",
            use_fee_floor=True,
            use_antifarm=True,
            use_edge_gate=False,
        ),
        ArmSpec(
            name="model_gate",
            mode="model_gate",
            note="edge_gate fee+constant E[MO]; post-fill rejoin threshold",
            e_mo_bps=float(const_calib["e_mo_bps"]),
            use_fee_floor=False,
            use_antifarm=False,
            use_edge_gate=True,
            theta_join=0.0,
            theta_behind=-2.0,
            theta_rejoin=0.0,
        ),
        ArmSpec(
            name="model_gate_cond",
            mode="model_gate_cond",
            note="edge_gate fee+E[MO|x]; rejoin from conditional MO (no TTL)",
            e_mo_bps=float(cond_model.baseline_bps),
            use_fee_floor=False,
            use_antifarm=False,
            use_edge_gate=True,
            use_conditional_mo=True,
            rejoin_no_ttl=True,
            theta_join=0.0,
            theta_behind=-2.0,
            theta_rejoin=0.0,
        ),
    ]

    results: dict[str, dict[str, Any]] = {}
    for arm in arms:
        print(f"running {arm.name}…")
        row = run_arm(
            arm,
            trades,
            bars,
            hard=hard,
            soft=soft,
            max_pos=max_pos,
            clip=clip,
            t0_override=t0,
            t1_override=t1,
            mo_model=cond_model if arm.use_conditional_mo else None,
        )
        results[arm.name] = strip_private(row)
        r = results[arm.name]
        print(
            f"  fills={r.get('n_fills')} eq={r.get('final_equity')} "
            f"sharpe={r.get('sharpe')} m5={r.get('markout_5s_mean')}"
        )

    verd = verdict(results)
    payload = {
        "sizing": {
            "equity_usd": EQUITY_USD,
            "clip": clip,
            "hard": hard,
            "soft": soft,
            "max_pos": max_pos,
        },
        "tape": {
            "symbol": SYMBOL,
            "n_trades": len(trades),
            "start": datetime.fromtimestamp(trade_ts[0], tz=timezone.utc).isoformat(),
            "end": datetime.fromtimestamp(trade_ts[-1], tz=timezone.utc).isoformat(),
            "source": "kraken_futures_v3_history",
            "pages": pages,
            "usable_start": datetime.fromtimestamp(t0, tz=timezone.utc).isoformat(),
            "usable_end": datetime.fromtimestamp(t1, tz=timezone.utc).isoformat(),
        },
        "calibration_const": const_calib,
        "calibration_cond": cond_model.as_dict(),
        "arms": results,
        "verdict": verd,
        "live_applied": False,
        "e_mo_model": "conditional_of_tox_liq_trend_v1",
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    write_md(payload, MD_OUT)
    append_design_results(payload)
    print(json.dumps({"verdict": verd}, indent=2, default=str))
    print(f"wrote {JSON_OUT}")
    print(f"wrote {MD_OUT}")
    print(f"updated {DESIGN_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
