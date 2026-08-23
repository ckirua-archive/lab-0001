"""Conservative bar-level discrete market-making simulator.

This is intentionally not a queue simulator.  Quotes are decided from completed
bars, become eligible later, and fill only on strict trade-through.  A
deterministic pseudo-random queue haircut models unknown priority.  The module
supports several non-AS policy families; ``as_baseline`` is only an ablation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numba import njit

from stink_quoter.strategy.sim import DenseBars


FAMILY_CODES = {
    "as_baseline": 0,
    "microprice": 1,
    "value_profile": 2,
    "queue_ladder": 3,
    "inventory_bands": 4,
    "regime_switch": 5,
    "deterministic": 6,
}
SIZE_CODES = {"exponential": 0, "geometric": 1, "logistic": 2, "bands": 3}


@dataclass(frozen=True, slots=True)
class MMConfig:
    family: str = "deterministic"
    sizing: str = "bands"
    levels: int = 2
    quote_bps: float = 8.0
    level_step_bps: float = 5.0
    vol_mult: float = 0.7
    toxicity_cut: float = 0.55
    trend_cut_bps: float = 8.0
    gamma: float = 0.7
    kappa: float = 1.0
    soft_band: float = 0.35
    hard_band: float = 1.0
    clip_usd: float = 4.0
    pair_cap_usd: float = 10.0
    refresh_bars: int = 2
    max_age_bars: int = 20
    flatten_toxicity: float = 0.82
    maker_touch_p: float = 0.55
    maker_bps: float = 2.0
    taker_bps: float = 5.0
    flatten_slippage_bps: float = 2.0
    arm_delay_bars: int = 1
    strict_trade_through: bool = True
    seed: int = 17

    def __post_init__(self) -> None:
        if self.family not in FAMILY_CODES:
            raise ValueError(f"unknown family: {self.family}")
        if self.sizing not in SIZE_CODES:
            raise ValueError(f"unknown sizing: {self.sizing}")
        if not 1 <= int(self.levels) <= 3:
            raise ValueError("levels must be 1..3")
        if not 0.0 < self.soft_band < self.hard_band:
            raise ValueError("need 0 < soft_band < hard_band")
        if self.clip_usd <= 0 or self.pair_cap_usd <= 0:
            raise ValueError("risk limits must be positive")

    def with_updates(self, **kwargs: Any) -> "MMConfig":
        return replace(self, **kwargs)


@dataclass(frozen=True, slots=True)
class MMFeatures:
    fair: np.ndarray
    bid_anchor: np.ndarray
    ask_anchor: np.ndarray
    volatility_bps: np.ndarray
    momentum_bps: np.ndarray
    imbalance: np.ndarray
    toxicity: np.ndarray
    basis_bps: np.ndarray


@dataclass(slots=True)
class MMResult:
    pair: str
    config: MMConfig
    net_pnl_usd: float
    gross_pnl_usd: float
    fees_usd: float
    maker_fees_usd: float
    taker_fees_usd: float
    turnover_usd: float
    maker_turnover_usd: float
    taker_turnover_usd: float
    fills: int
    maker_fills: int
    forced_flattens: int
    post_only_rejects: int
    quote_updates: int
    max_dd_usd: float
    avg_abs_inventory_usd: float
    inventory_dwell_frac: float
    time_at_soft_cap_frac: float
    max_abs_inventory_usd: float
    adverse_1m_bps: float
    adverse_5m_bps: float
    maker_fill_quality_bps: float
    equity_ts: np.ndarray
    equity_usd: np.ndarray
    fill_ts: np.ndarray
    fill_side: np.ndarray
    fill_px: np.ndarray
    fill_notional: np.ndarray

    def summary(self) -> dict[str, Any]:
        return {
            k: getattr(self, k)
            for k in (
                "net_pnl_usd",
                "gross_pnl_usd",
                "fees_usd",
                "maker_fees_usd",
                "taker_fees_usd",
                "turnover_usd",
                "maker_turnover_usd",
                "taker_turnover_usd",
                "fills",
                "maker_fills",
                "forced_flattens",
                "post_only_rejects",
                "quote_updates",
                "max_dd_usd",
                "avg_abs_inventory_usd",
                "inventory_dwell_frac",
                "time_at_soft_cap_frac",
                "max_abs_inventory_usd",
                "adverse_1m_bps",
                "adverse_5m_bps",
                "maker_fill_quality_bps",
            )
        }


@njit(cache=True)
def _hash01(i: int, level: int, side: int, seed: int) -> float:
    x = np.uint64(i + 1) * np.uint64(0x9E3779B185EBCA87)
    x ^= np.uint64(level + 7) * np.uint64(0xC2B2AE3D27D4EB4F)
    x ^= np.uint64(side + 13) * np.uint64(0x165667B19E3779F9)
    x ^= np.uint64(seed + 101)
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    return float(x & np.uint64((1 << 53) - 1)) / float(1 << 53)


@njit(cache=True)
def _size_multiplier(code: int, side: int, qn: float, kappa: float, soft: float) -> float:
    # side +1 bid, -1 ask; same-side inventory should damp.
    x = side * qn
    if code == 0:
        return min(1.0, max(0.05, np.exp(-kappa * x)))
    if code == 1:
        if x <= 0:
            return 1.0
        return max(0.125, 0.5 ** int(1.0 + 3.0 * x))
    if code == 2:
        return max(0.05, min(1.0, 2.0 / (1.0 + np.exp(4.0 * kappa * x))))
    if x <= soft:
        return 1.0
    if x < 0.8:
        return 0.5
    return 0.0


@njit(cache=True)
def _kernel(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    fair: np.ndarray,
    bid_anchor: np.ndarray,
    ask_anchor: np.ndarray,
    vol: np.ndarray,
    mom: np.ndarray,
    imb: np.ndarray,
    tox: np.ndarray,
    family: int,
    sizing: int,
    levels: int,
    quote_bps: float,
    step_bps: float,
    vol_mult: float,
    toxicity_cut: float,
    trend_cut: float,
    gamma: float,
    kappa: float,
    soft_band: float,
    hard_band: float,
    clip_usd: float,
    pair_cap: float,
    refresh: int,
    max_age: int,
    flatten_tox: float,
    maker_p: float,
    maker_fee: float,
    taker_fee: float,
    flatten_slip: float,
    delay: int,
    strict_through: bool,
    seed: int,
) -> tuple:
    n = close.shape[0]
    eq = np.zeros(n)
    inv_hist = np.zeros(n)
    # Fixed upper bound: one fill per bar plus forced flatten.
    f_ts = np.empty(n + 2, dtype=np.int64)
    f_side = np.empty(n + 2, dtype=np.int8)
    f_px = np.empty(n + 2)
    f_ntl = np.empty(n + 2)
    nf = 0
    q = 0.0
    cash = 0.0
    fees = 0.0
    maker_fees = 0.0
    taker_fees = 0.0
    maker_turn = 0.0
    taker_turn = 0.0
    age = 0
    forced = 0
    rejects = 0
    updates = 0
    bid_q = np.full(3, np.nan)
    ask_q = np.full(3, np.nan)
    bid_n = np.zeros(3)
    ask_n = np.zeros(3)
    active_at = n + 1

    for i in range(n):
        px = close[i]
        inv = q * px
        qn = inv / pair_cap if pair_cap > 0 else 0.0
        if abs(inv) > 1e-10:
            age += 1
        else:
            age = 0

        urgent = abs(qn) >= hard_band - 1e-9 or age >= max_age or tox[i] >= flatten_tox
        if urgent and abs(q) > 1e-14:
            side = -1 if q > 0 else 1
            fp = px * (1.0 - side * flatten_slip * 1e-4)
            ntl = abs(q) * fp
            cash -= side * abs(q) * fp
            fee = ntl * taker_fee * 1e-4
            fees += fee
            taker_fees += fee
            taker_turn += ntl
            f_ts[nf] = i
            f_side[nf] = side
            f_px[nf] = fp
            f_ntl[nf] = ntl
            nf += 1
            q = 0.0
            age = 0
            forced += 1
            bid_q[:] = np.nan
            ask_q[:] = np.nan

        # Existing quote is eligible only after placement delay.
        if i >= active_at:
            chosen_side = 0
            chosen_level = -1
            # Strict penetration; if both sides crossed, choose adverse side from close move.
            best_bid = -1
            best_ask = -1
            for l in range(levels):
                if np.isfinite(bid_q[l]):
                    hit = low[i] < bid_q[l] if strict_through else low[i] <= bid_q[l]
                    if hit and _hash01(i, l, 1, seed) < maker_p * np.exp(-1.3 * tox[i]):
                        best_bid = l
                        break
                if np.isfinite(ask_q[l]):
                    hit = high[i] > ask_q[l] if strict_through else high[i] >= ask_q[l]
                    if hit and _hash01(i, l, -1, seed) < maker_p * np.exp(-1.3 * tox[i]):
                        best_ask = l
                        break
            if best_bid >= 0 and best_ask >= 0:
                chosen_side = 1 if close[i] <= open_[i] else -1
                chosen_level = best_bid if chosen_side == 1 else best_ask
            elif best_bid >= 0:
                chosen_side = 1
                chosen_level = best_bid
            elif best_ask >= 0:
                chosen_side = -1
                chosen_level = best_ask

            if chosen_side != 0:
                qp = bid_q[chosen_level] if chosen_side == 1 else ask_q[chosen_level]
                ntl = bid_n[chosen_level] if chosen_side == 1 else ask_n[chosen_level]
                room = pair_cap - chosen_side * q * qp
                if room > 0.25:
                    ntl = min(ntl, room)
                    qty = ntl / qp
                    cash -= chosen_side * qty * qp
                    q += chosen_side * qty
                    fee = ntl * maker_fee * 1e-4
                    fees += fee
                    maker_fees += fee
                    maker_turn += ntl
                    f_ts[nf] = i
                    f_side[nf] = chosen_side
                    f_px[nf] = qp
                    f_ntl[nf] = ntl
                    nf += 1
                # A fill invalidates the whole ladder until next refresh.
                bid_q[:] = np.nan
                ask_q[:] = np.nan

        # Refresh from completed current bar for future eligibility.
        if i % max(1, refresh) == 0 and i + delay < n:
            updates += 1
            inv = q * px
            qn = inv / pair_cap
            width = quote_bps + vol_mult * max(0.0, vol[i])
            f = fair[i] if np.isfinite(fair[i]) and fair[i] > 0 else px
            # Vanilla AS ablation: continuous reservation shift.
            if family == 0:
                f *= 1.0 - gamma * qn * max(2.0, vol[i]) * 1e-4
            bid0 = f * (1.0 - width * 1e-4)
            ask0 = f * (1.0 + width * 1e-4)
            if family == 2:
                if np.isfinite(bid_anchor[i]) and bid_anchor[i] < px:
                    bid0 = min(px * (1.0 - 1e-6), bid_anchor[i])
                if np.isfinite(ask_anchor[i]) and ask_anchor[i] > px:
                    ask0 = max(px * (1.0 + 1e-6), ask_anchor[i])

            allow_bid = True
            allow_ask = True
            toxic = tox[i] >= toxicity_cut
            trend = abs(mom[i]) >= trend_cut
            if family in (1, 3) and toxic:
                allow_bid = imb[i] < 0.0
                allow_ask = imb[i] > 0.0
            if family == 5:
                if toxic or trend:
                    # One-sided reversion: quote only against the move.
                    allow_bid = mom[i] < 0.0
                    allow_ask = mom[i] > 0.0
            if family == 6 and toxic:
                allow_bid = imb[i] < -0.15
                allow_ask = imb[i] > 0.15
            # Hysteresis: beyond soft band expose only inventory-reducing side.
            if qn >= soft_band:
                allow_bid = False
                ask0 *= 1.0 - min(0.6, gamma * (qn - soft_band)) * width * 1e-4
            elif qn <= -soft_band:
                allow_ask = False
                bid0 *= 1.0 + min(0.6, gamma * (-qn - soft_band)) * width * 1e-4

            for l in range(3):
                bid_q[l] = np.nan
                ask_q[l] = np.nan
                bid_n[l] = 0.0
                ask_n[l] = 0.0
            for l in range(levels):
                decay = 0.5 ** l if sizing == 1 or family == 3 else 1.0 / (l + 1.0)
                bmult = _size_multiplier(sizing, 1, qn, kappa, soft_band)
                amult = _size_multiplier(sizing, -1, qn, kappa, soft_band)
                bp = bid0 * (1.0 - l * step_bps * 1e-4)
                ap = ask0 * (1.0 + l * step_bps * 1e-4)
                # Open-gap post-only reject proxy.
                if allow_bid and bp < px:
                    bid_q[l] = bp
                    bid_n[l] = clip_usd * decay * bmult
                elif allow_bid:
                    rejects += 1
                if allow_ask and ap > px:
                    ask_q[l] = ap
                    ask_n[l] = clip_usd * decay * amult
                elif allow_ask:
                    rejects += 1
            active_at = i + max(1, delay)

        inv_hist[i] = abs(q * px)
        eq[i] = cash - fees + q * px

    if abs(q) > 1e-14:
        i = n - 1
        side = -1 if q > 0 else 1
        fp = close[i] * (1.0 - side * flatten_slip * 1e-4)
        ntl = abs(q) * fp
        cash -= side * abs(q) * fp
        fee = ntl * taker_fee * 1e-4
        fees += fee
        taker_fees += fee
        taker_turn += ntl
        f_ts[nf] = i
        f_side[nf] = side
        f_px[nf] = fp
        f_ntl[nf] = ntl
        nf += 1
        q = 0.0
        forced += 1
        eq[i] = cash - fees
        inv_hist[i] = 0.0

    return (
        eq, inv_hist, cash, fees, maker_fees, taker_fees, maker_turn, taker_turn,
        nf, forced, rejects, updates, f_ts[:nf], f_side[:nf], f_px[:nf], f_ntl[:nf],
    )


def run_discrete_mm(
    bars: DenseBars,
    features: MMFeatures,
    config: MMConfig,
) -> MMResult:
    """Run one pair with a hard pair cap; ten $10 caps preserve the $100 budget."""
    n = len(bars)
    arrays = (
        features.fair, features.bid_anchor, features.ask_anchor,
        features.volatility_bps, features.momentum_bps, features.imbalance,
        features.toxicity, features.basis_bps,
    )
    if any(len(x) != n for x in arrays):
        raise ValueError("feature arrays must align to bars")
    out = _kernel(
        np.asarray(bars.open), np.asarray(bars.high), np.asarray(bars.low),
        np.asarray(bars.close), *(np.asarray(x, dtype=np.float64) for x in arrays[:-1]),
        FAMILY_CODES[config.family], SIZE_CODES[config.sizing], int(config.levels),
        float(config.quote_bps), float(config.level_step_bps), float(config.vol_mult),
        float(config.toxicity_cut), float(config.trend_cut_bps), float(config.gamma),
        float(config.kappa), float(config.soft_band), float(config.hard_band),
        float(config.clip_usd), float(config.pair_cap_usd), int(config.refresh_bars),
        int(config.max_age_bars), float(config.flatten_toxicity),
        float(config.maker_touch_p), float(config.maker_bps), float(config.taker_bps),
        float(config.flatten_slippage_bps), int(config.arm_delay_bars),
        bool(config.strict_trade_through), int(config.seed),
    )
    (eq, inv, gross, fees, mf, tf, mt, tt, nf, forced, rejects, updates,
     fi, fs, fp, fn) = out
    peak = np.maximum.accumulate(eq) if n else eq
    dd = float(np.min(eq - peak)) if n else 0.0
    adverse1: list[float] = []
    adverse5: list[float] = []
    quality: list[float] = []
    for j in range(int(nf)):
        i = int(fi[j])
        side = int(fs[j])
        if i + 1 < n:
            adverse1.append(side * (float(bars.close[i + 1]) / float(fp[j]) - 1.0) * 1e4)
        if i + 5 < n:
            adverse5.append(side * (float(bars.close[i + 5]) / float(fp[j]) - 1.0) * 1e4)
        quality.append(side * (float(bars.close[i]) / float(fp[j]) - 1.0) * 1e4)
    maker_fills = int(nf) - int(forced)
    return MMResult(
        pair=bars.pair, config=config, net_pnl_usd=float(gross - fees),
        gross_pnl_usd=float(gross), fees_usd=float(fees), maker_fees_usd=float(mf),
        taker_fees_usd=float(tf), turnover_usd=float(mt + tt),
        maker_turnover_usd=float(mt), taker_turnover_usd=float(tt), fills=int(nf),
        maker_fills=maker_fills, forced_flattens=int(forced),
        post_only_rejects=int(rejects), quote_updates=int(updates), max_dd_usd=dd,
        avg_abs_inventory_usd=float(np.mean(inv)) if n else 0.0,
        inventory_dwell_frac=float(np.mean(inv > 1e-8)) if n else 0.0,
        time_at_soft_cap_frac=float(np.mean(inv >= config.soft_band * config.pair_cap_usd)) if n else 0.0,
        max_abs_inventory_usd=float(np.max(inv)) if n else 0.0,
        adverse_1m_bps=float(np.mean(adverse1)) if adverse1 else 0.0,
        adverse_5m_bps=float(np.mean(adverse5)) if adverse5 else 0.0,
        maker_fill_quality_bps=float(np.mean(quality)) if quality else 0.0,
        equity_ts=np.asarray(bars.ts, dtype=np.int64), equity_usd=np.asarray(eq),
        fill_ts=np.asarray(bars.ts, dtype=np.int64)[fi.astype(np.int64)] if nf else np.empty(0, dtype=np.int64),
        fill_side=np.asarray(fs), fill_px=np.asarray(fp), fill_notional=np.asarray(fn),
    )


__all__ = ["MMConfig", "MMFeatures", "MMResult", "run_discrete_mm"]
