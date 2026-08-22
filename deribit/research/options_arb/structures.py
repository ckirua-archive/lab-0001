"""Option arb structure scanners (signal-only).

Deribit BTC options are coin-margined, premium in BTC, USD strikes.
With r≈0 put-call parity:
    C - P = 1 - K / F
hence implied forward:
    F_syn = K / (1 - (C - P))
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

from .data import ChainSnapshot, OptionMeta, Quote
from .fees import FeeSchedule, legs_fee_btc

BP = 1e-4


@dataclass
class Signal:
    structure: str
    direction: str
    expiry_ms: int
    strikes: tuple[float, ...]
    instruments: tuple[str, ...]
    hedge: str
    edge_mid_btc: float
    edge_touch_taker_btc: float
    edge_touch_maker_btc: float
    edge_mid_bps: float
    edge_touch_taker_bps: float
    edge_touch_maker_bps: float
    fee_taker_btc: float
    fee_maker_btc: float
    edge_after_taker_btc: float
    edge_after_maker_btc: float
    edge_after_taker_bps: float
    edge_after_maker_bps: float
    size_cap_btc: float
    capacity_usd: float
    stale: bool
    crossed: bool
    liquid: bool
    details: dict[str, Any] = field(default_factory=dict)
    ts_ms: int = 0
    window_i: int | None = None
    split: str = ""

    def to_row(self) -> dict[str, Any]:
        d = asdict(self)
        d["strikes"] = list(self.strikes)
        d["instruments"] = list(self.instruments)
        return d


def _pair_key(expiry_ms: int, strike: float) -> tuple[int, float]:
    return (expiry_ms, strike)


def build_pairs(snap: ChainSnapshot) -> dict[tuple[int, float], dict[str, Quote]]:
    """Map (expiry, strike) -> {'C': Quote, 'P': Quote}."""
    out: dict[tuple[int, float], dict[str, Quote]] = {}
    for name, q in snap.options.items():
        m = snap.meta.get(name)
        if m is None or m.expiry_ms <= 0:
            continue
        bucket = out.setdefault(_pair_key(m.expiry_ms, m.strike), {})
        bucket[m.option_type] = q
    return out


def resolve_future(snap: ChainSnapshot, expiry_ms: int) -> tuple[str, Quote] | None:
    """Match dated future to option expiry when name/ts align; else None."""
    # Prefer exact expiry match via instrument name date is hard; use underlying on options
    # and futures list: try to find future whose mid closest to option underlying for that expiry.
    # Deribit option underlying_index often like "SYN.BTC-25SEP26" or "BTC-25SEP26".
    candidates = []
    for name, q in snap.futures.items():
        if name == "BTC-PERPETUAL":
            continue
        if q.mid is None and q.mark is None:
            continue
        candidates.append((name, q))
    # Try match by shared date token from any option with this expiry
    date_token = None
    for m in snap.meta.values():
        if m.expiry_ms == expiry_ms:
            parts = m.name.split("-")
            if len(parts) >= 2:
                date_token = parts[1]
            break
    if date_token:
        for name, q in candidates:
            if date_token in name:
                return name, q
    return None


def perp_quote(snap: ChainSnapshot) -> tuple[str, Quote] | None:
    q = snap.futures.get("BTC-PERPETUAL")
    if q is None:
        return None
    return "BTC-PERPETUAL", q


def forward_ref(
    snap: ChainSnapshot, expiry_ms: int, *, prefer: str = "future"
) -> tuple[str, float, Quote | None]:
    """Return (label, forward_usd, quote_or_none)."""
    fut = resolve_future(snap, expiry_ms)
    if prefer == "future" and fut is not None:
        name, q = fut
        px = q.mid or q.mark
        if px and px > 0:
            return name, float(px), q
    # underlying from any pair option
    for name, q in snap.options.items():
        m = snap.meta.get(name)
        if m and m.expiry_ms == expiry_ms and q.underlying and q.underlying > 0:
            return f"underlying:{m.name}", float(q.underlying), None
    if prefer != "perp":
        fut = resolve_future(snap, expiry_ms)
        if fut:
            name, q = fut
            px = q.mid or q.mark
            if px and px > 0:
                return name, float(px), q
    perp = perp_quote(snap)
    if perp:
        name, q = perp
        px = q.mid or q.mark or snap.index_price
        return name, float(px), q
    return "index", float(snap.index_price), None


def syn_forward_from_cp(c: float, p: float, strike: float) -> float | None:
    diff = c - p
    denom = 1.0 - diff
    if abs(denom) < 1e-12:
        return None
    f = strike / denom
    if f <= 0 or not math.isfinite(f):
        return None
    return f


def cp_diff_parity_btc(f_usd: float, strike: float) -> float:
    """Model C-P in BTC premium units under r=0 inverse parity."""
    if f_usd <= 0:
        return float("nan")
    return 1.0 - strike / f_usd


def _sizes(q: Quote) -> tuple[float, float]:
    bid_sz = q.bid_size if q.bid_size is not None else 0.1  # summary default capacity proxy
    ask_sz = q.ask_size if q.ask_size is not None else 0.1
    return float(bid_sz), float(ask_sz)


def _liq_ok(q: Quote, min_oi: float, max_spread_btc: float) -> bool:
    if not q.two_sided:
        return False
    if q.crossed:
        return False
    assert q.bid is not None and q.ask is not None
    if (q.ask - q.bid) > max_spread_btc:
        return False
    if (q.open_interest or 0.0) < min_oi:
        return False
    return True


def _stale(q: Quote, snap: ChainSnapshot, max_lag_ms: int) -> bool:
    if q.ts_ms is None:
        return False
    return abs(int(snap.ts_ms) - int(q.ts_ms)) > max_lag_ms


def scan_pcp_conversion(
    snap: ChainSnapshot,
    fees: FeeSchedule,
    *,
    hedge_mode: str = "future",  # future | perp
    min_oi: float = 1.0,
    max_spread_btc: float = 0.05,
    max_lag_ms: int = 5_000,
    min_edge_bps: float = 0.0,
) -> list[Signal]:
    """PCP / conversion-reversal vs dated future or perp."""
    pairs = build_pairs(snap)
    signals: list[Signal] = []
    for (exp, strike), legs in pairs.items():
        if "C" not in legs or "P" not in legs:
            continue
        cq, pq = legs["C"], legs["P"]
        if cq.crossed or pq.crossed:
            continue
        liquid = _liq_ok(cq, min_oi, max_spread_btc) and _liq_ok(pq, min_oi, max_spread_btc)
        # reject pathological premium quotes
        for qq in (cq, pq):
            if qq.mid is not None and (qq.mid < 0 or qq.mid > 2.5):
                liquid = False
            if qq.bid is not None and qq.ask is not None and (qq.ask - qq.bid) > max_spread_btc:
                liquid = False
        stale = _stale(cq, snap, max_lag_ms) or _stale(pq, snap, max_lag_ms)

        label, f_ref, f_quote = forward_ref(
            snap, exp, prefer=("future" if hedge_mode == "future" else "perp")
        )
        if hedge_mode == "perp":
            perp = perp_quote(snap)
            if perp:
                label, f_quote = perp[0], perp[1]
                f_ref = float(f_quote.mid or f_quote.mark or snap.index_price)

        model_diff = cp_diff_parity_btc(f_ref, strike)
        moneyness = strike / f_ref if f_ref > 0 else float("nan")
        # Wings dominate false positives from wide quotes; ATM band is the tradable PCP core.
        atm_band = 0.85 <= moneyness <= 1.15

        def edge_at(c_px: float | None, p_px: float | None) -> float | None:
            if c_px is None or p_px is None:
                return None
            # market C-P vs model; positive => calls rich / puts cheap relative to F
            return (c_px - p_px) - model_diff

        mid_e = edge_at(cq.mid, pq.mid)
        # Conversion: short synth (sell C, buy P) + long F when calls rich (mid_e > 0)
        # Reversal: long synth (buy C, sell P) + short F when puts rich (mid_e < 0)
        # Touch taker economics for each direction:
        # conversion taker: sell C at bid, buy P at ask
        conv_touch = edge_at(cq.bid, pq.ask)
        # reversal taker: buy C at ask, sell P at bid → edge = model - (C-P) = -edge_at(ask,bid)
        rev_touch_raw = edge_at(cq.ask, pq.bid)
        rev_touch = None if rev_touch_raw is None else -rev_touch_raw

        # Maker: conversion sell C at ask, buy P at bid
        conv_maker = edge_at(cq.ask, pq.bid)
        rev_maker_raw = edge_at(cq.bid, pq.ask)
        rev_maker = None if rev_maker_raw is None else -rev_maker_raw

        for direction, e_mid, e_taker, e_maker, c_side, p_side in (
            ("conversion", mid_e, conv_touch, conv_maker, "sell", "buy"),
            (
                "reversal",
                None if mid_e is None else -mid_e,
                rev_touch,
                rev_maker,
                "buy",
                "sell",
            ),
        ):
            if e_mid is None or e_taker is None or e_maker is None:
                continue
            # size cap from displayed (or proxy) sizes on the touching sides
            c_bid_sz, c_ask_sz = _sizes(cq)
            p_bid_sz, p_ask_sz = _sizes(pq)
            if c_side == "sell":
                c_sz = c_bid_sz  # hit bid
                c_px = cq.bid or 0.0
            else:
                c_sz = c_ask_sz
                c_px = cq.ask or 0.0
            if p_side == "buy":
                p_sz = p_ask_sz
                p_px = pq.ask or 0.0
            else:
                p_sz = p_bid_sz
                p_px = pq.bid or 0.0
            size = max(0.0, min(c_sz, p_sz, 1.0))
            # fees: 2 option legs + 1 future hedge (taker conservative)
            fee_t = legs_fee_btc(
                fees,
                [
                    ("option", size, c_px, True),
                    ("option", size, p_px, True),
                    ("future", size, 0.0, True),
                ],
            )
            fee_m = legs_fee_btc(
                fees,
                [
                    ("option", size, c_px, False),
                    ("option", size, p_px, False),
                    ("future", size, 0.0, False),
                ],
            )
            # edges above are per 1 BTC contract in BTC premium space
            after_t = e_taker * size - fee_t
            after_m = e_maker * size - fee_m
            mid_bps = (e_mid / max(f_ref, 1.0)) / BP * f_ref  # ≈ e_mid * 1e4 (BTC edge ~ fraction of coin)
            # Better: edge in USD ≈ e_btc * index; bps of forward notional:
            edge_bps = lambda e: (e * snap.index_price) / f_ref / BP if f_ref > 0 else float("nan")

            sig = Signal(
                structure=f"pcp_{hedge_mode}",
                direction=direction,
                expiry_ms=exp,
                strikes=(strike,),
                instruments=(cq.instrument, pq.instrument, label),
                hedge=label,
                edge_mid_btc=float(e_mid),
                edge_touch_taker_btc=float(e_taker),
                edge_touch_maker_btc=float(e_maker),
                edge_mid_bps=float(edge_bps(e_mid)),
                edge_touch_taker_bps=float(edge_bps(e_taker)),
                edge_touch_maker_bps=float(edge_bps(e_maker)),
                fee_taker_btc=float(fee_t),
                fee_maker_btc=float(fee_m),
                edge_after_taker_btc=float(after_t),
                edge_after_maker_btc=float(after_m),
                edge_after_taker_bps=float(edge_bps(after_t / size) if size > 0 else float("nan")),
                edge_after_maker_bps=float(edge_bps(after_m / size) if size > 0 else float("nan")),
                size_cap_btc=float(size),
                capacity_usd=float(size * snap.index_price),
                stale=stale,
                crossed=False,
                liquid=liquid,
                details={
                    "f_ref": f_ref,
                    "model_cp": model_diff,
                    "market_cp_mid": None if cq.mid is None or pq.mid is None else cq.mid - pq.mid,
                    "min_edge_bps": min_edge_bps,
                    "moneyness": moneyness,
                    "atm_band": atm_band,
                },
                ts_ms=snap.ts_ms,
                window_i=snap.window_i,
            )
            if abs(sig.edge_mid_bps) >= min_edge_bps or abs(sig.edge_after_taker_bps) >= 0:
                signals.append(sig)
    return signals


def scan_synthetic_vs_f(
    snap: ChainSnapshot,
    fees: FeeSchedule,
    **kwargs: Any,
) -> list[Signal]:
    """Cross-strike synthetic futures vs actual F (liquidity-filtered)."""
    # Reuse PCP edges but structure tag synthetic_vs_f; report F_syn - F
    base = scan_pcp_conversion(snap, fees, **kwargs)
    out: list[Signal] = []
    pairs = build_pairs(snap)
    for sig in base:
        strike = sig.strikes[0]
        legs = pairs.get((sig.expiry_ms, strike))
        if not legs:
            continue
        cq, pq = legs["C"], legs["P"]
        if cq.mid is None or pq.mid is None:
            continue
        f_syn = syn_forward_from_cp(cq.mid, pq.mid, strike)
        f_ref = sig.details.get("f_ref")
        if f_syn is None or not f_ref:
            continue
        mis_bps = (f_syn - float(f_ref)) / float(f_ref) / BP
        s = Signal(**{**sig.to_row(), "structure": "synthetic_vs_f", "details": {**sig.details, "f_syn": f_syn, "mispricing_bps": mis_bps}})
        # rebuild proper fields from to_row mess — easier copy
        sig2 = Signal(
            structure="synthetic_vs_f",
            direction="syn_rich" if f_syn > float(f_ref) else "syn_cheap",
            expiry_ms=sig.expiry_ms,
            strikes=sig.strikes,
            instruments=sig.instruments,
            hedge=sig.hedge,
            edge_mid_btc=sig.edge_mid_btc,
            edge_touch_taker_btc=sig.edge_touch_taker_btc,
            edge_touch_maker_btc=sig.edge_touch_maker_btc,
            edge_mid_bps=float(mis_bps),
            edge_touch_taker_bps=sig.edge_touch_taker_bps,
            edge_touch_maker_bps=sig.edge_touch_maker_bps,
            fee_taker_btc=sig.fee_taker_btc,
            fee_maker_btc=sig.fee_maker_btc,
            edge_after_taker_btc=sig.edge_after_taker_btc,
            edge_after_maker_btc=sig.edge_after_maker_btc,
            edge_after_taker_bps=sig.edge_after_taker_bps,
            edge_after_maker_bps=sig.edge_after_maker_bps,
            size_cap_btc=sig.size_cap_btc,
            capacity_usd=sig.capacity_usd,
            stale=sig.stale,
            crossed=sig.crossed,
            liquid=sig.liquid,
            details={**sig.details, "f_syn": f_syn, "mispricing_bps": mis_bps},
            ts_ms=sig.ts_ms,
            window_i=sig.window_i,
        )
        out.append(sig2)
    return out


def scan_box(
    snap: ChainSnapshot,
    fees: FeeSchedule,
    *,
    min_oi: float = 1.0,
    max_spread_btc: float = 0.05,
    max_strike_pairs_per_expiry: int = 80,
) -> list[Signal]:
    """Box residual between two strikes same expiry.

    Model: (C1-P1)-(C2-P2) = (K2-K1)/F
    """
    pairs = build_pairs(snap)
    by_exp: dict[int, list[tuple[float, Quote, Quote]]] = {}
    for (exp, strike), legs in pairs.items():
        if "C" not in legs or "P" not in legs:
            continue
        cq, pq = legs["C"], legs["P"]
        if not (_liq_ok(cq, min_oi, max_spread_btc) and _liq_ok(pq, min_oi, max_spread_btc)):
            continue
        by_exp.setdefault(exp, []).append((strike, cq, pq))

    signals: list[Signal] = []
    for exp, rows in by_exp.items():
        rows = sorted(rows, key=lambda x: x[0])
        label, f_ref, _ = forward_ref(snap, exp)
        n = len(rows)
        # adjacent + a few wider spacings
        combos: list[tuple[int, int]] = []
        for i in range(n - 1):
            combos.append((i, i + 1))
            if i + 2 < n:
                combos.append((i, i + 2))
            if i + 3 < n:
                combos.append((i, i + 3))
        combos = combos[:max_strike_pairs_per_expiry]
        for i, j in combos:
            k1, c1, p1 = rows[i]
            k2, c2, p2 = rows[j]
            if k2 <= k1:
                continue
            model = (k2 - k1) / f_ref

            def diff(ca, pa, cb, pb):
                if None in (ca, pa, cb, pb):
                    return None
                return (ca - pa) - (cb - pb)

            mid = diff(c1.mid, p1.mid, c2.mid, p2.mid)
            # long box K1/K2: buy C1, sell P1, sell C2, buy P2 when market diff < model
            # taker touch for long box:
            long_touch = diff(c1.ask, p1.bid, c2.bid, p2.ask)
            short_touch = None if long_touch is None else (
                None if diff(c1.bid, p1.ask, c2.ask, p2.bid) is None
                else -diff(c1.bid, p1.ask, c2.ask, p2.bid)  # type: ignore
            )
            # simplify short_touch
            st_raw = diff(c1.bid, p1.ask, c2.ask, p2.bid)
            short_touch = None if st_raw is None else -st_raw

            for direction, e_mid, e_taker in (
                ("long_box", None if mid is None else model - mid, None if long_touch is None else model - long_touch),
                ("short_box", None if mid is None else mid - model, None if short_touch is None else short_touch - model if False else (
                    None if st_raw is None else st_raw - model
                )),
            ):
                if e_mid is None or e_taker is None:
                    continue
                size = 0.1
                prem = [c1.ask or 0, p1.bid or 0, c2.bid or 0, p2.ask or 0]
                fee_t = sum(fees.option_fee_btc(size, px, taker=True) for px in prem)
                fee_m = sum(fees.option_fee_btc(size, px, taker=False) for px in prem)
                after_t = e_taker * size - fee_t
                after_m = e_mid * size - fee_m  # mid as optimistic maker proxy
                bps = lambda e: (e * snap.index_price) / f_ref / BP
                signals.append(
                    Signal(
                        structure="box",
                        direction=direction,
                        expiry_ms=exp,
                        strikes=(k1, k2),
                        instruments=(c1.instrument, p1.instrument, c2.instrument, p2.instrument),
                        hedge=label,
                        edge_mid_btc=float(e_mid),
                        edge_touch_taker_btc=float(e_taker),
                        edge_touch_maker_btc=float(e_mid),
                        edge_mid_bps=float(bps(e_mid)),
                        edge_touch_taker_bps=float(bps(e_taker)),
                        edge_touch_maker_bps=float(bps(e_mid)),
                        fee_taker_btc=float(fee_t),
                        fee_maker_btc=float(fee_m),
                        edge_after_taker_btc=float(after_t),
                        edge_after_maker_btc=float(after_m),
                        edge_after_taker_bps=float(bps(after_t / size)),
                        edge_after_maker_bps=float(bps(after_m / size)),
                        size_cap_btc=size,
                        capacity_usd=size * snap.index_price,
                        stale=False,
                        crossed=False,
                        liquid=True,
                        details={"f_ref": f_ref, "model_box": model, "market_box_mid": mid},
                        ts_ms=snap.ts_ms,
                        window_i=snap.window_i,
                    )
                )
    return signals


def scan_jelly_roll_calendar(
    snap: ChainSnapshot,
    fees: FeeSchedule,
    *,
    min_oi: float = 1.0,
    max_spread_btc: float = 0.05,
) -> list[Signal]:
    """Calendar / jelly-roll: same strike across two expiries, synth vs synth."""
    pairs = build_pairs(snap)
    # index by strike -> list of (exp, c, p)
    by_strike: dict[float, list[tuple[int, Quote, Quote]]] = {}
    for (exp, strike), legs in pairs.items():
        if "C" not in legs or "P" not in legs:
            continue
        cq, pq = legs["C"], legs["P"]
        if not (_liq_ok(cq, min_oi, max_spread_btc) and _liq_ok(pq, min_oi, max_spread_btc)):
            continue
        by_strike.setdefault(strike, []).append((exp, cq, pq))

    signals: list[Signal] = []
    for strike, rows in by_strike.items():
        rows = sorted(rows, key=lambda x: x[0])
        for i in range(len(rows) - 1):
            exp1, c1, p1 = rows[i]
            exp2, c2, p2 = rows[i + 1]
            _, f1, _ = forward_ref(snap, exp1)
            _, f2, _ = forward_ref(snap, exp2)
            # jelly roll: roll synthetic from near to far
            # value ≈ (C1-P1) - (C2-P2) vs model (1-K/F1)-(1-K/F2)= K/F2 - K/F1
            model = (strike / f2) - (strike / f1)

            def d(ca, pa, cb, pb):
                if None in (ca, pa, cb, pb):
                    return None
                return (ca - pa) - (cb - pb)

            mid = d(c1.mid, p1.mid, c2.mid, p2.mid)
            touch = d(c1.bid, p1.ask, c2.ask, p2.bid)  # sell near synth, buy far synth
            if mid is None or touch is None:
                continue
            e_mid = mid - model
            e_touch = touch - model
            size = 0.1
            fee_t = sum(
                fees.option_fee_btc(size, px, taker=True)
                for px in [c1.bid or 0, p1.ask or 0, c2.ask or 0, p2.bid or 0]
            )
            fee_m = sum(
                fees.option_fee_btc(size, px, taker=False)
                for px in [c1.ask or 0, p1.bid or 0, c2.bid or 0, p2.ask or 0]
            )
            after_t = e_touch * size - fee_t
            after_m = e_mid * size - fee_m
            f_mid = 0.5 * (f1 + f2)
            bps = lambda e: (e * snap.index_price) / f_mid / BP
            signals.append(
                Signal(
                    structure="jelly_roll_calendar",
                    direction="sell_near_buy_far" if e_mid > 0 else "buy_near_sell_far",
                    expiry_ms=exp1,
                    strikes=(strike,),
                    instruments=(c1.instrument, p1.instrument, c2.instrument, p2.instrument),
                    hedge=f"{exp1}->{exp2}",
                    edge_mid_btc=float(e_mid),
                    edge_touch_taker_btc=float(e_touch),
                    edge_touch_maker_btc=float(e_mid),
                    edge_mid_bps=float(bps(e_mid)),
                    edge_touch_taker_bps=float(bps(e_touch)),
                    edge_touch_maker_bps=float(bps(e_mid)),
                    fee_taker_btc=float(fee_t),
                    fee_maker_btc=float(fee_m),
                    edge_after_taker_btc=float(after_t),
                    edge_after_maker_btc=float(after_m),
                    edge_after_taker_bps=float(bps(after_t / size)),
                    edge_after_maker_bps=float(bps(after_m / size)),
                    size_cap_btc=size,
                    capacity_usd=size * snap.index_price,
                    stale=False,
                    crossed=False,
                    liquid=True,
                    details={"f1": f1, "f2": f2, "model": model, "exp2": exp2},
                    ts_ms=snap.ts_ms,
                    window_i=snap.window_i,
                )
            )
    return signals


def scan_butterfly_eagle(
    snap: ChainSnapshot,
    fees: FeeSchedule,
    *,
    min_oi: float = 0.5,
    max_spread_btc: float = 0.08,
    wing: int = 1,
) -> list[Signal]:
    """Call butterfly / eagle gross edge after fees (sparse OK)."""
    pairs = build_pairs(snap)
    by_exp: dict[int, list[tuple[float, Quote]]] = {}
    for (exp, strike), legs in pairs.items():
        if "C" not in legs:
            continue
        cq = legs["C"]
        if not _liq_ok(cq, min_oi, max_spread_btc):
            continue
        by_exp.setdefault(exp, []).append((strike, cq))

    signals: list[Signal] = []
    for exp, rows in by_exp.items():
        rows = sorted(rows, key=lambda x: x[0])
        _, f_ref, _ = forward_ref(snap, exp)
        for i in range(len(rows)):
            j = i + wing
            k = i + 2 * wing
            if k >= len(rows):
                break
            k1, q1 = rows[i]
            k2, q2 = rows[j]
            k3, q3 = rows[k]
            # require equal spacing approximately
            if abs((k2 - k1) - (k3 - k2)) > 1e-6:
                continue
            # long fly: buy1 + buy3 - 2*mid
            def fly(a, b, c):
                if None in (a, b, c):
                    return None
                return a + c - 2 * b

            mid = fly(q1.mid, q2.mid, q3.mid)
            # taker long: buy wings at ask, sell body at bid
            long_t = fly(q1.ask, q2.bid, q3.ask)
            short_t = fly(q1.bid, q2.ask, q3.bid)
            if mid is None or long_t is None or short_t is None:
                continue
            # For debit fly, edge vs 0 is -cost (always debit); we look for
            # negative cost anomalies (locked arb if fly cost < 0) or rich credits.
            for direction, debit, is_long in (
                ("long_call_fly", long_t, True),
                ("short_call_fly", short_t, False),
            ):
                # arb-like if long fly can be bought for negative debit, or short
                # can be sold for positive credit beyond fees
                edge = (-debit) if is_long else debit
                size = 0.1
                px = [q1.ask or 0, q2.bid or 0, q3.ask or 0] if is_long else [q1.bid or 0, q2.ask or 0, q3.bid or 0]
                # body has 2x
                fee_t = (
                    fees.option_fee_btc(size, px[0], taker=True)
                    + fees.option_fee_btc(2 * size, px[1], taker=True)
                    + fees.option_fee_btc(size, px[2], taker=True)
                )
                fee_m = (
                    fees.option_fee_btc(size, px[0], taker=False)
                    + fees.option_fee_btc(2 * size, px[1], taker=False)
                    + fees.option_fee_btc(size, px[2], taker=False)
                )
                after_t = edge * size - fee_t
                after_m = ( (-mid if is_long else mid) ) * size - fee_m
                bps = lambda e: (e * snap.index_price) / f_ref / BP
                # eagle: skip body, use wing*2 spacing already covered as wing=2 pass
                structure = "eagle" if wing >= 2 else "butterfly"
                signals.append(
                    Signal(
                        structure=structure,
                        direction=direction,
                        expiry_ms=exp,
                        strikes=(k1, k2, k3),
                        instruments=(q1.instrument, q2.instrument, q3.instrument),
                        hedge="",
                        edge_mid_btc=float(-mid if is_long else mid),
                        edge_touch_taker_btc=float(edge),
                        edge_touch_maker_btc=float(-mid if is_long else mid),
                        edge_mid_bps=float(bps(-mid if is_long else mid)),
                        edge_touch_taker_bps=float(bps(edge)),
                        edge_touch_maker_bps=float(bps(-mid if is_long else mid)),
                        fee_taker_btc=float(fee_t),
                        fee_maker_btc=float(fee_m),
                        edge_after_taker_btc=float(after_t),
                        edge_after_maker_btc=float(after_m),
                        edge_after_taker_bps=float(bps(after_t / size)),
                        edge_after_maker_bps=float(bps(after_m / size)),
                        size_cap_btc=size,
                        capacity_usd=size * snap.index_price,
                        stale=False,
                        crossed=False,
                        liquid=True,
                        details={"wing": wing, "debit_touch": debit, "mid_debit": mid},
                        ts_ms=snap.ts_ms,
                        window_i=snap.window_i,
                    )
                )
    return signals


def scan_implied_forward_term(
    snap: ChainSnapshot,
    fees: FeeSchedule,
    *,
    min_oi: float = 5.0,
    max_spread_btc: float = 0.03,
) -> list[Signal]:
    """ATM-ish implied forward vs listed futures term gaps."""
    pairs = build_pairs(snap)
    by_exp: dict[int, list[tuple[float, float, Quote, Quote]]] = {}
    for (exp, strike), legs in pairs.items():
        if "C" not in legs or "P" not in legs:
            continue
        cq, pq = legs["C"], legs["P"]
        if not (_liq_ok(cq, min_oi, max_spread_btc) and _liq_ok(pq, min_oi, max_spread_btc)):
            continue
        if cq.mid is None or pq.mid is None:
            continue
        f_syn = syn_forward_from_cp(cq.mid, pq.mid, strike)
        if f_syn is None:
            continue
        by_exp.setdefault(exp, []).append((strike, f_syn, cq, pq))

    signals: list[Signal] = []
    for exp, rows in by_exp.items():
        label, f_list, fq = forward_ref(snap, exp, prefer="future")
        # ATM: strike closest to f_list
        strike, f_syn, cq, pq = min(rows, key=lambda r: abs(r[0] - f_list))
        mis_bps = (f_syn - f_list) / f_list / BP
        size = 0.1
        fee_t = legs_fee_btc(
            fees,
            [
                ("option", size, cq.mid or 0, True),
                ("option", size, pq.mid or 0, True),
                ("future", size, 0.0, True),
            ],
        )
        # edge in BTC ≈ (F_syn - F)/index roughly via parity differential
        e_btc = (f_syn - f_list) / snap.index_price
        after_t = e_btc * size - fee_t
        signals.append(
            Signal(
                structure="implied_forward_term",
                direction="syn_rich" if mis_bps > 0 else "syn_cheap",
                expiry_ms=exp,
                strikes=(strike,),
                instruments=(cq.instrument, pq.instrument, label),
                hedge=label,
                edge_mid_btc=float(e_btc),
                edge_touch_taker_btc=float(e_btc),
                edge_touch_maker_btc=float(e_btc),
                edge_mid_bps=float(mis_bps),
                edge_touch_taker_bps=float(mis_bps),
                edge_touch_maker_bps=float(mis_bps),
                fee_taker_btc=float(fee_t),
                fee_maker_btc=float(fee_t * fees.opt_maker_bps / max(fees.opt_taker_bps, 1e-9)),
                edge_after_taker_btc=float(after_t),
                edge_after_maker_btc=float(e_btc * size - fee_t * 0.5),
                edge_after_taker_bps=float(mis_bps - (fee_t / size) * snap.index_price / f_list / BP),
                edge_after_maker_bps=float(mis_bps),
                size_cap_btc=size,
                capacity_usd=size * snap.index_price,
                stale=False,
                crossed=False,
                liquid=True,
                details={"f_syn_atm": f_syn, "f_listed": f_list, "n_strikes": len(rows)},
                ts_ms=snap.ts_ms,
                window_i=snap.window_i,
            )
        )
    return signals


def summarize_signals(
    signals: Iterable[Signal],
    *,
    structure: str | None = None,
    require_liquid: bool = True,
) -> dict[str, Any]:
    rows = [
        s
        for s in signals
        if (structure is None or s.structure == structure)
        and (s.liquid or not require_liquid)
        and not s.crossed
        and not s.stale
    ]
    if not rows:
        return {
            "n": 0,
            "n_survive_taker": 0,
            "n_survive_maker": 0,
            "survival_taker": 0.0,
            "survival_maker": 0.0,
            "median_edge_after_taker_bps": None,
            "mean_edge_after_taker_bps": None,
            "median_edge_after_maker_bps": None,
            "mean_edge_after_maker_bps": None,
            "median_capacity_usd": None,
            "hit_rate_pos_taker": None,
        }

    def med(xs: list[float]) -> float:
        xs = sorted(xs)
        n = len(xs)
        return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])

    after_t = [s.edge_after_taker_bps for s in rows if math.isfinite(s.edge_after_taker_bps)]
    after_m = [s.edge_after_maker_bps for s in rows if math.isfinite(s.edge_after_maker_bps)]
    surv_t = [s for s in rows if s.edge_after_taker_btc > 0]
    surv_m = [s for s in rows if s.edge_after_maker_btc > 0]
    caps = [s.capacity_usd for s in rows]
    return {
        "n": len(rows),
        "n_survive_taker": len(surv_t),
        "n_survive_maker": len(surv_m),
        "survival_taker": len(surv_t) / len(rows),
        "survival_maker": len(surv_m) / len(rows),
        "median_edge_after_taker_bps": med(after_t) if after_t else None,
        "mean_edge_after_taker_bps": sum(after_t) / len(after_t) if after_t else None,
        "median_edge_after_maker_bps": med(after_m) if after_m else None,
        "mean_edge_after_maker_bps": sum(after_m) / len(after_m) if after_m else None,
        "median_capacity_usd": med(caps),
        "hit_rate_pos_taker": len(surv_t) / len(rows),
        "p90_edge_after_taker_bps": sorted(after_t)[int(0.9 * (len(after_t) - 1))] if after_t else None,
        "p10_edge_after_taker_bps": sorted(after_t)[int(0.1 * (len(after_t) - 1))] if after_t else None,
    }


def time_to_fade(
    signals_by_window: list[list[Signal]],
    *,
    key_fn=None,
    horizons: tuple[int, ...] = (1, 2, 3, 5),
) -> dict[str, Any]:
    """Proxy fade: among positive taker edges, fraction still positive after h windows."""
    if key_fn is None:
        key_fn = lambda s: (s.structure, s.direction, s.expiry_ms, s.strikes, s.hedge)
    if len(signals_by_window) < 2:
        return {"n_windows": len(signals_by_window), "fade": {}}
    indexed = []
    for win in signals_by_window:
        indexed.append({key_fn(s): s for s in win if s.edge_after_taker_btc > 0 and s.liquid})
    fade: dict[str, Any] = {}
    base = indexed[0]
    for h in horizons:
        if h >= len(indexed):
            continue
        still = 0
        gone = 0
        edges = []
        for k, s0 in base.items():
            s1 = indexed[h].get(k)
            if s1 is None:
                gone += 1
                continue
            if s1.edge_after_taker_btc > 0:
                still += 1
            else:
                gone += 1
            edges.append(s1.edge_after_taker_bps - s0.edge_after_taker_bps)
        n = still + gone
        fade[f"h{h}"] = {
            "n": n,
            "still_pos": still,
            "fade_rate": gone / n if n else None,
            "mean_delta_bps": sum(edges) / len(edges) if edges else None,
        }
    return {"n_windows": len(signals_by_window), "fade": fade}
