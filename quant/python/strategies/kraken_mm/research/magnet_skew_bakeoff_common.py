"""Shared magnet skew bakeoff simulation (research only)."""
from __future__ import annotations
import bisect, math, statistics
from dataclasses import dataclass
from typing import Any
from kraken_mm.research.magnet_vwap import VwapTracker
from kraken_mm.research.magnet_skew import (
    MagnetSkewSignal, apply_magnet_inventory_skew, apply_magnet_lean,
    apply_magnet_quote_skew, apply_magnet_size_skew, compute_magnet_skew_signal,
    detect_magnet_levels, detect_magnet_mtf, forward_magnet_reached,
    inventory_on_magnet_side, magnet_hit, mtf_to_skew_signal,
)
from kraken_mm.research.run_magnet_vwap_bakeoff import (
    Bar, _asof_bars, _flow_arm_adapter, _price_at, apply_flow_trail,
    engine_for, markout_stats, wick_levels,
)
from kraken_mm.strategy.atr_volume_profile import TradePrint
from kraken_mm.strategy.engine import QuoteLayer
from kraken_mm.strategy.instruments import catalog_from_symbols

BPS = 1e-4
MAKER_FEE_BPS = 2.0
QUOTE_INTERVAL_S = 2.0
MID_FOLLOW_BPS = 1.5
WARMUP_S = 120.0
MARKOUT_HORIZONS = (5.0, 30.0)
WICK_LOOKBACK = 3
EQUITY_USD = 297.0

@dataclass(frozen=True)
class SkewArm:
    name: str
    mode: str = "baseline"
    ride_trail: bool = False
    magnet_lean: bool = False
    quote_skew: bool = False
    inv_skew: bool = False
    size_skew: bool = False
    vwap_gate: bool = False
    mtf: bool = False
    mtf_inv_only: bool = False
    mtf_poc: bool = False
    trail_bps: float = 4.5
    trail_ttl_s: float = 12.0
    adverse_rejoin_bps: float = 8.0
    magnet_lean_bps: float = 3.5
    max_skew_bps: float = 6.0
    clip_mult: float = 0.5
    early_soft_frac: float = 0.65
    l0_inv_widen_bps: float = 8.0
    inventory_skew_bps: float = 5.0
    note: str = ""

def build_single_tf_arms():
    lean = 0.5
    return [
        SkewArm(name="ride_flow_trail", mode="baseline", ride_trail=True, clip_mult=lean),
        SkewArm(name="magnet_lean", mode="lean", magnet_lean=True, clip_mult=lean),
        SkewArm(name="magnet_skew_quote", mode="quote", quote_skew=True, clip_mult=lean),
        SkewArm(name="magnet_skew_inventory", mode="inventory", inv_skew=True, clip_mult=lean),
        SkewArm(name="magnet_skew_both", mode="both", quote_skew=True, inv_skew=True, size_skew=True, clip_mult=lean),
        SkewArm(name="magnet_skew_vwap_gate", mode="vwap_gate", quote_skew=True, inv_skew=True, vwap_gate=True, clip_mult=lean),
    ]

def build_mtf_arms():
    lean = 0.5
    return [
        SkewArm(name="magnet_lean", mode="lean", magnet_lean=True, clip_mult=lean),
        SkewArm(name="magnet_skew_both", mode="both", quote_skew=True, inv_skew=True, size_skew=True, clip_mult=lean),
        SkewArm(name="mtf_blend_skew", mode="mtf_blend", mtf=True, quote_skew=True, clip_mult=lean),
        SkewArm(name="mtf_inv_direction", mode="mtf_inv", mtf=True, mtf_inv_only=True, inv_skew=True, clip_mult=lean),
        SkewArm(name="mtf_poc_momentum", mode="mtf_poc", mtf=True, mtf_poc=True, quote_skew=True, clip_mult=lean),
        SkewArm(name="mtf_combo", mode="mtf_combo", mtf=True, quote_skew=True, inv_skew=True, size_skew=True, mtf_poc=True, clip_mult=lean),
    ]

def _magnet_vwap_arm(arm: SkewArm):
    from kraken_mm.research.run_magnet_vwap_bakeoff import MagnetVwapArm
    return MagnetVwapArm(name=arm.name, ride_trail=arm.ride_trail, magnet_lean=arm.magnet_lean,
        trail_bps=arm.trail_bps, trail_ttl_s=arm.trail_ttl_s, adverse_rejoin_bps=arm.adverse_rejoin_bps,
        magnet_lean_bps=arm.magnet_lean_bps, clip_mult=arm.clip_mult, early_soft_frac=arm.early_soft_frac,
        l0_inv_widen_bps=arm.l0_inv_widen_bps, inventory_skew_bps=arm.inventory_skew_bps)

def _apply_skew_layers(layers, *, arm, mag, mtf, vwap_st, pos, mid, tick, hard, last_fill_side):
    signal = MagnetSkewSignal()
    if arm.mtf and mtf is not None:
        signal = mtf_to_skew_signal(mtf, vwap=vwap_st, vwap_gate=arm.vwap_gate)
        if arm.mtf_poc:
            signal = MagnetSkewSignal(skew_bps=signal.skew_bps + max(-2.0, min(2.0, mtf.poc_shift_bps * 0.4)),
                inv_target_frac=signal.inv_target_frac, strength=signal.strength, trusted=signal.trusted, poc_shift_bps=mtf.poc_shift_bps)
        if arm.mtf_inv_only:
            signal = MagnetSkewSignal(inv_target_frac=mtf.long_tf_direction, trusted=mtf.trusted, poc_shift_bps=mtf.poc_shift_bps)
    elif mag is not None:
        signal = compute_magnet_skew_signal(mag, mid=mid, vwap=vwap_st, max_skew_bps=arm.max_skew_bps, vwap_gate=arm.vwap_gate)
    if arm.magnet_lean and mag is not None:
        layers = apply_magnet_lean(layers, mag=mag, mid=mid, tick=tick, lean_bps=arm.magnet_lean_bps,
            ride_with_flow=arm.ride_trail, last_fill_side=last_fill_side, block_toxic=not arm.ride_trail)
    if arm.quote_skew and signal.trusted:
        layers = apply_magnet_quote_skew(layers, signal=signal, mid=mid, tick=tick, max_skew_bps=arm.max_skew_bps)
    if arm.inv_skew and signal.trusted:
        layers = apply_magnet_inventory_skew(layers, signal=signal, pos=pos, mid=mid, tick=tick, hard_pos=hard, max_skew_bps=arm.max_skew_bps)
    if arm.size_skew and signal.trusted:
        layers = apply_magnet_size_skew(layers, signal=signal)
    return layers, signal

def run_skew_arm(arm, trades, bars, *, symbol, tick, hard, soft, max_pos, base_clip):
    if len(trades) < 200:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_tape"}
    trade_ts = [t.ts for t in trades]; prices = [t.price for t in trades]
    t0 = trade_ts[0] + WARMUP_S; t1 = trade_ts[-1] - max(MARKOUT_HORIZONS) - 1.0
    if t1 <= t0 + 60:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_usable"}
    spec = catalog_from_symbols([symbol])[0]; fee_rate = MAKER_FEE_BPS * BPS
    clip = max(1e-12, base_clip * arm.clip_mult)
    trade_prints = [TradePrint(ts=t.ts, price=t.price, size=t.size, side=t.side) for t in trades]
    flow_adapter = _flow_arm_adapter(_magnet_vwap_arm(arm)); vwap_tracker = VwapTracker()
    pos = cash = 0.0; fills = []; mo5 = []; mo30 = []; magnet_hits = 0
    fwd_hit_5m = fwd_hit_30m = fwd_n = 0; inv_aligned_n = inv_aligned_d = 0; skew_samples = []
    eq_ts = []; eq_vals = []; sticky = []; sticky_mid = None; force_requote = True
    decision_ts = math.ceil(t0 / QUOTE_INTERVAL_S) * QUOTE_INTERVAL_S
    last_fill_px = last_fill_side = last_fill_ts = None; last_mag = None
    while decision_ts < t1:
        hist_end = bisect.bisect_left(trade_ts, decision_ts)
        if hist_end < 1:
            decision_ts += QUOTE_INTERVAL_S; continue
        mid = prices[hist_end - 1]
        if mid <= 0:
            decision_ts += QUOTE_INTERVAL_S; continue
        i_slice = bisect.bisect_left(trade_ts, decision_ts)
        recent_trades = trade_prints[max(0, i_slice - 8000): i_slice]
        mag = detect_magnet_levels(recent_trades, mid=mid, asof_ts=decision_ts, tick=tick)
        mtf = detect_magnet_mtf(recent_trades, mid=mid, asof_ts=decision_ts, tick=tick) if arm.mtf else None
        last_mag = mag; vwap_st = vwap_tracker.on_mid(decision_ts, mid)
        eng = engine_for(flow_adapter, hard=hard, soft=soft, max_pos=max_pos, clip=clip)
        need = force_requote or sticky_mid is None or not sticky
        if sticky_mid and sticky_mid > 0 and abs(mid - sticky_mid) / sticky_mid * 1e4 >= MID_FOLLOW_BPS:
            need = True
        if arm.ride_trail and last_fill_ts and decision_ts - last_fill_ts < arm.trail_ttl_s:
            need = True
        half = max(tick, mid * 2e-4); bid, ask = mid - half, mid + half
        hist_bars = _asof_bars(bars, decision_ts, WICK_LOOKBACK)
        stink_bid, stink_ask = wick_levels(hist_bars, mid) if hist_bars else (None, None)
        intent = eng.compute_quotes(spec, bid=bid, ask=ask, spot=mid, position_size=pos, n_instruments=1,
            portfolio_net_delta=pos, equity_coin=EQUITY_USD / mid, stink_bid_px=stink_bid, stink_ask_px=stink_ask)
        if need:
            layers = list(intent.bids) + list(intent.asks)
            if arm.ride_trail:
                layers = apply_flow_trail(layers, arm=flow_adapter, last_fill_px=last_fill_px, last_fill_side=last_fill_side,
                    last_fill_ts=last_fill_ts, mid=mid, tick=tick, now=decision_ts)
            layers, sig = _apply_skew_layers(layers, arm=arm, mag=mag, mtf=mtf, vwap_st=vwap_st, pos=pos, mid=mid, tick=tick, hard=hard, last_fill_side=last_fill_side)
            if sig.trusted: skew_samples.append(abs(sig.skew_bps))
            sticky = [] if intent.no_trade or intent.flatten_required else layers
            sticky_mid = mid; force_requote = False
        interval_end = min(t1, decision_ts + QUOTE_INTERVAL_S)
        i0 = bisect.bisect_left(trade_ts, decision_ts); i1 = bisect.bisect_left(trade_ts, interval_end)
        pending = list(sticky); filled_keys = set()
        for tr in trades[i0:i1]:
            rem = []
            for ly in pending:
                key = (ly.side, round(ly.price, 8), int(ly.layer))
                if key in filled_keys: continue
                fillable = (ly.side == "buy" and tr.side == "sell" and tr.price <= ly.price - tick) or (
                    ly.side == "sell" and tr.side == "buy" and tr.price >= ly.price + tick)
                if not fillable:
                    rem.append(ly); continue
                notional = ly.size * ly.price; fee = notional * fee_rate
                signed_mo = 1.0 if ly.side == "buy" else -1.0
                if ly.side == "buy": cash -= notional + fee; pos += ly.size
                else: cash += notional - fee; pos -= ly.size
                filled_keys.add(key); last_fill_px, last_fill_side, last_fill_ts = ly.price, ly.side, tr.ts
                if last_mag and magnet_hit(ly.price, ly.side, last_mag, mid=mid): magnet_hits += 1
                if last_mag and last_mag.trusted:
                    fwd_n += 1
                    if forward_magnet_reached(ly.price, ly.side, prices, trade_ts, tr.ts, last_mag, mid=mid, horizon_s=5.0): fwd_hit_5m += 1
                    if forward_magnet_reached(ly.price, ly.side, prices, trade_ts, tr.ts, last_mag, mid=mid, horizon_s=30.0): fwd_hit_30m += 1
                    aligned = inventory_on_magnet_side(pos, last_mag, mid=mid)
                    if aligned is not None:
                        inv_aligned_d += 1
                        if aligned: inv_aligned_n += 1
                p5 = _price_at(tr.ts + 5.0, trade_ts, prices); p30 = _price_at(tr.ts + 30.0, trade_ts, prices)
                if p5: mo5.append(signed_mo * (p5 - ly.price) / ly.price * 1e4)
                if p30: mo30.append(signed_mo * (p30 - ly.price) / ly.price * 1e4)
                fills.append({"ts": tr.ts, "side": ly.side, "px": ly.price, "sz": ly.size})
            pending = rem; sticky = pending; eq_ts.append(tr.ts); eq_vals.append(cash + pos * tr.price)
            if abs(pos) >= hard - 1e-15: sticky = []; force_requote = True; break
        if filled_keys: force_requote = True
        eq_ts.append(decision_ts); eq_vals.append(cash + pos * mid); decision_ts += QUOTE_INTERVAL_S
    fee_adj_eq = cash + pos * prices[-1]; hours = max(1e-9, (trade_ts[-1] - trade_ts[0]) / 3600.0); n_fills = len(fills)
    return {"arm": arm.name, "status": "ok", "note": arm.note, "symbol": symbol, "n_fills": n_fills,
        "fills_per_hour": n_fills / hours, "fee_adj_equity": fee_adj_eq, "markout_5s": markout_stats(mo5),
        "markout_30s": markout_stats(mo30), "magnet_hit_rate": 100.0 * magnet_hits / n_fills if n_fills else 0.0,
        "forward_hit_5m_pct": 100.0 * fwd_hit_5m / fwd_n if fwd_n else 0.0,
        "forward_hit_30m_pct": 100.0 * fwd_hit_30m / fwd_n if fwd_n else 0.0,
        "inv_magnet_aligned_pct": 100.0 * inv_aligned_n / inv_aligned_d if inv_aligned_d else 0.0,
        "skew_bps_mean": float(statistics.mean(skew_samples)) if skew_samples else 0.0,
        "skew_bps_p90": float(sorted(skew_samples)[int(0.9 * len(skew_samples))]) if skew_samples else 0.0,
        "equity_curve": {"ts": eq_ts[::max(1, len(eq_ts)//80)], "values": eq_vals[::max(1, len(eq_vals)//80)]},
        "tape_hours": hours}

def score_arm(r):
    m5 = float((r.get("markout_5s") or {}).get("mean") or -1e9)
    win = float((r.get("markout_5s") or {}).get("win_rate") or 0.0)
    eq = float(r.get("fee_adj_equity") or -1e18)
    fwd = float(r.get("forward_hit_5m_pct") or 0.0)
    return (m5, win, eq, fwd)

def pick_verdict(ranked, *, baseline_arm="magnet_lean", compare_arm=None):
    if not ranked:
        return {"verdict": "BLOCKED", "winner": None, "promote": [], "kill": [], "reason": "no ok arms"}
    baseline = next((r for r in ranked if r["arm"] == baseline_arm), ranked[-1])
    winner = ranked[0]; promote, kill = [], []
    b_m5 = float((baseline.get("markout_5s") or {}).get("mean") or -999)
    b_win = float((baseline.get("markout_5s") or {}).get("win_rate") or 0)
    b_eq = float(baseline.get("fee_adj_equity") or -1e18)
    for r in ranked:
        if r["arm"] == baseline_arm: continue
        m5 = float((r.get("markout_5s") or {}).get("mean") or -999)
        win = float((r.get("markout_5s") or {}).get("win_rate") or 0)
        eq = float(r.get("fee_adj_equity") or -1e18)
        if m5 > b_m5 + 0.08 and (win >= b_win - 0.02 or eq >= b_eq - 0.2): promote.append(r["arm"])
        elif m5 < b_m5 - 0.25 and win < b_win - 0.03: kill.append(r["arm"])
    beats_lean = winner["arm"] != baseline_arm and score_arm(winner) > score_arm(baseline)
    verdict = "PROMOTE_SKEW" if promote else ("BEATS_LEAN" if beats_lean else "LEAN_HOLDS")
    paper = promote[0] if promote else (winner["arm"] if beats_lean else baseline_arm)
    return {"winner": winner["arm"], "baseline": baseline_arm, "baseline_m5": b_m5, "baseline_win": b_win,
        "beats_magnet_lean": beats_lean, "verdict": verdict, "promote": promote, "kill": kill,
        "reason": f"Best: {winner['arm']} vs {baseline_arm} m5={b_m5:.2f}", "paper_trial": paper,
        "live_apply": False, "compare_arm": compare_arm}
