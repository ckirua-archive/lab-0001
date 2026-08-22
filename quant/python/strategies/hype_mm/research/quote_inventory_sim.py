"""Quote + inventory MM replay on HYPE public tape.

Discipline:
- Trade-through fills only (aggressor must cross our resting quote)
- Fee-on equity (maker fee deducted on each fill)
- Fill-conditional markouts at +1s / +5s / +30s from subsequent trades
- Soft/hard inventory bands; reservation skew; optional funding tilt (inventory only)
- Multi-model arms: AS reservation, Guéant intensity, toxicity widen, OFI skew, EMA fair
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any, Sequence

import numpy as np
import pandas as pd

from hype_mm.as_quote import fee_floor_bps, join_half_spread_bps
from hype_mm.gueant import gueant_half_and_inv_skew_bps

BP = 1e-4
MARKOUT_S = (1.0, 5.0, 30.0)


def intensity_half_spread_bps(*, kappa: float, gamma: float) -> float:
    k = float(kappa)
    g = float(gamma)
    if not math.isfinite(k) or k <= 0.0:
        return 0.0
    if not math.isfinite(g) or g <= 0.0:
        return 1.0 / k
    out = (1.0 / g) * math.log1p(g / k)
    return out if math.isfinite(out) else 0.0


@dataclass(frozen=True)
class SimParams:
    name: str = "baseline"
    maker_fee_bps: float = 1.5
    fee_buffer_bps: float = 0.5
    join_buffer_bps: float = 0.5
    half_mode: str = "join_as"  # join_as | flat | join_as_kappa
    flat_half_bps: float = 2.0
    kappa: float = 0.0
    gamma: float = 0.1
    inventory_skew_bps: float = 8.0
    soft_frac: float = 0.6
    hard_frac: float = 1.0
    clip_coin: float = 1.0
    max_position_coin: float = 20.0
    equity_usd: float = 500.0
    funding_tilt_bps: float = 0.0  # max |skew| from funding (inventory only)
    use_as_reservation: bool = False
    as_horizon_s: float = 3600.0
    as_sigma: float = 0.8  # HYPE typically higher vol than BTC
    as_reservation_weight: float = 0.15
    use_gueant: bool = False
    gueant_A: float = 1.0
    toxicity_widen: bool = False
    tox_window_s: float = 3.0
    tox_jump_bps: float = 3.0
    tox_widen_bps: float = 2.5
    tox_imbalance: float = 0.55
    ofi_skew_bps: float = 0.0  # max |skew| from book imbalance
    fair_ema_halflife_s: float = 0.0  # >0 → EMA mid as fair reservation proxy
    fair_max_basis_bps: float = 15.0
    max_book_spread_bps: float = 25.0


@dataclass
class SimResult:
    name: str
    n_fills: int
    fee_on_equity_usd: float
    realized_spread_pnl_usd: float
    fees_usd: float
    max_abs_pos: float
    max_drawdown_usd: float
    fill_mo_1s_bps: float | None
    fill_mo_5s_bps: float | None
    fill_mo_30s_bps: float | None
    n_markouts: int
    hours: float
    fills_per_hour: float
    mean_half_bps: float
    soft_halts: int
    hard_halts: int
    params: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _half_bps(p: SimParams, book_spread_bps: float, *, gueant_half: float | None = None) -> float:
    floor = fee_floor_bps(p.maker_fee_bps, p.fee_buffer_bps)
    if p.half_mode == "flat":
        return max(floor, float(p.flat_half_bps))
    half = join_half_spread_bps(
        fee_floor=floor,
        book_spread_bps=book_spread_bps,
        join_buffer_bps=p.join_buffer_bps,
    )
    if p.half_mode == "join_as_kappa" and p.kappa > 0:
        half = max(half, intensity_half_spread_bps(kappa=p.kappa, gamma=p.gamma))
    if gueant_half is not None and math.isfinite(gueant_half):
        half = max(half, float(gueant_half))
    return half


def _inventory_skew(
    position: float,
    *,
    p: SimParams,
    funding: float | None,
    ofi_imb: float = 0.0,
    gueant_inv_skew: float | None = None,
) -> float:
    soft = max(1e-12, p.soft_frac * p.max_position_coin)
    hard = max(soft, p.hard_frac * p.max_position_coin)
    # capacity-normalized linear skew vs soft band
    q = max(-1.0, min(1.0, position / soft))
    skew = -q * float(p.inventory_skew_bps)
    if gueant_inv_skew is not None and math.isfinite(gueant_inv_skew):
        # Blend Guéant Prop.3 inventory shift with linear skew.
        skew = 0.5 * skew + 0.5 * float(gueant_inv_skew)
    if p.use_as_reservation and p.as_sigma > 0 and p.as_horizon_s > 0:
        t_years = p.as_horizon_s / (365.0 * 24.0 * 3600.0)
        # AS: r = mid*(1 - q*γ*σ²*T); convert to bps skew (positive → fair down)
        as_skew = q * p.gamma * (p.as_sigma ** 2) * t_years / BP
        as_skew = max(-25.0, min(25.0, as_skew))
        w = max(0.0, min(1.0, float(p.as_reservation_weight)))
        skew = (1.0 - w) * skew + w * (-as_skew)
    if p.ofi_skew_bps > 0 and math.isfinite(ofi_imb):
        # Cont-style: positive imbalance (bid-heavy) → expect up → raise center (neg skew).
        imb = max(-1.0, min(1.0, float(ofi_imb)))
        skew += -imb * float(p.ofi_skew_bps)
    if p.funding_tilt_bps > 0 and funding is not None and math.isfinite(funding):
        # Positive funding: longs pay shorts → prefer short inventory (positive skew
        # pushes fair down → lower bid, lower ask → invite sells / deter buys).
        tilt = math.tanh(float(funding) / 1e-4) * float(p.funding_tilt_bps)
        skew += tilt
    # hard band: extreme widen (caller may also halt quoting)
    if abs(position) >= hard:
        skew = -math.copysign(abs(skew) + 50.0, position)
    return float(skew)


def _toxicity_widen_from_window(
    *,
    ret_bps: float,
    n_buy: int,
    n_sell: int,
    p: SimParams,
) -> float:
    if not p.toxicity_widen:
        return 0.0
    n = n_buy + n_sell
    if n < 3:
        return 0.0
    imb = (n_buy - n_sell) / n
    toxic = abs(ret_bps) >= p.tox_jump_bps or (
        abs(imb) >= p.tox_imbalance and abs(ret_bps) >= 0.5 * p.tox_jump_bps
    )
    return float(p.tox_widen_bps) if toxic else 0.0


def _signed_markout_bps(side: str, fill_px: float, later_px: float) -> float:
    if fill_px <= 0 or later_px <= 0:
        return float("nan")
    raw = (later_px - fill_px) / fill_px / BP
    return raw if side == "buy" else -raw


def _future_price(trade_ts: np.ndarray, trade_px: np.ndarray, t0_ms: int, horizon_s: float) -> float | None:
    target = t0_ms + int(horizon_s * 1000)
    j = np.searchsorted(trade_ts, target, side="left")
    if j >= len(trade_ts):
        return None
    return float(trade_px[j])


def run_sim(
    books: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    params: SimParams,
    funding: pd.DataFrame | None = None,
) -> SimResult:
    if books.empty or trades.empty:
        return SimResult(
            name=params.name,
            n_fills=0,
            fee_on_equity_usd=0.0,
            realized_spread_pnl_usd=0.0,
            fees_usd=0.0,
            max_abs_pos=0.0,
            max_drawdown_usd=0.0,
            fill_mo_1s_bps=None,
            fill_mo_5s_bps=None,
            fill_mo_30s_bps=None,
            n_markouts=0,
            hours=0.0,
            fills_per_hour=0.0,
            mean_half_bps=float("nan"),
            soft_halts=0,
            hard_halts=0,
            params=asdict(params),
        )

    b = books.sort_values("ts_ms").reset_index(drop=True)
    t = trades.sort_values("ts_ms").reset_index(drop=True)
    trade_ts = t["ts_ms"].to_numpy(dtype=np.int64)
    trade_px = t["price"].to_numpy(dtype=float)
    trade_sz = t["size"].to_numpy(dtype=float)
    trade_side = t["side"].astype(str).str.lower().to_numpy()

    book_ts = b["ts_ms"].to_numpy(dtype=np.int64)
    book_bid = b["bid"].to_numpy(dtype=float)
    book_ask = b["ask"].to_numpy(dtype=float)
    book_mid = b["mid"].to_numpy(dtype=float)
    book_spr = b["book_spread_bps"].to_numpy(dtype=float)
    if "bid_sz" in b.columns and "ask_sz" in b.columns:
        book_bsz = b["bid_sz"].to_numpy(dtype=float)
        book_asz = b["ask_sz"].to_numpy(dtype=float)
    else:
        book_bsz = np.ones(len(b), dtype=float)
        book_asz = np.ones(len(b), dtype=float)

    fund_ts = None
    fund_val = None
    if funding is not None and not funding.empty:
        f = funding.sort_values("ts_ms")
        fund_ts = f["ts_ms"].to_numpy(dtype=np.int64)
        fund_val = f["funding"].to_numpy(dtype=float)

    # Align each trade to latest book
    bi = np.searchsorted(book_ts, trade_ts, side="right") - 1
    soft = params.soft_frac * params.max_position_coin
    hard = params.hard_frac * params.max_position_coin
    fee_bps = params.maker_fee_bps
    max_spr = params.max_book_spread_bps
    clip0 = float(params.clip_coin)

    pos = 0.0
    cash = 0.0  # fee-on cash from fills (signed: buy pays, sell receives)
    fees = 0.0
    peak_eq = 0.0
    max_dd = 0.0
    max_abs_pos = 0.0
    soft_halts = 0
    hard_halts = 0
    halves: list[float] = []
    fill_rows: list[dict[str, Any]] = []
    mo: dict[float, list[float]] = {h: [] for h in MARKOUT_S}
    # Precompute funding index per trade
    if fund_ts is not None:
        fund_i = np.searchsorted(fund_ts, trade_ts, side="right") - 1
    else:
        fund_i = None

    last_mid = float(book_mid[0])
    t0 = int(trade_ts[0])
    t1 = int(trade_ts[-1])
    n_t = len(trade_ts)
    ema_mid = float(book_mid[max(0, int(bi[0]))]) if n_t else last_mid
    last_ema_ts = t0
    soft_cap = max(1e-12, params.soft_frac * params.max_position_coin)
    tox_j0 = 0
    tox_n_buy = 0
    tox_n_sell = 0

    for i in range(n_t):
        idx = int(bi[i])
        if idx < 0:
            continue
        bid = book_bid[idx]
        ask = book_ask[idx]
        mid = book_mid[idx]
        spread = book_spr[idx]
        if spread > max_spr:
            last_mid = mid
            continue

        funding_now = None
        if fund_i is not None:
            fi = int(fund_i[i])
            if fi >= 0:
                funding_now = float(fund_val[fi])

        equity = cash + pos * mid
        if equity > peak_eq:
            peak_eq = equity
        dd = peak_eq - equity
        if dd > max_dd:
            max_dd = dd
        ap = abs(pos)
        if ap > max_abs_pos:
            max_abs_pos = ap
        last_mid = mid

        if ap >= hard - 1e-12:
            hard_halts += 1
            allow_buy = pos < 0
            allow_sell = pos > 0
        elif ap >= soft - 1e-12:
            soft_halts += 1
            allow_buy = True
            allow_sell = True
        else:
            allow_buy = True
            allow_sell = True

        bsz = float(book_bsz[idx])
        asz = float(book_asz[idx])
        denom = bsz + asz
        ofi_imb = (bsz - asz) / denom if denom > 0 else 0.0

        gueant_half = None
        gueant_inv = None
        if params.use_gueant and params.kappa > 0:
            qn = max(-1.0, min(1.0, pos / soft_cap))
            gueant_half, gueant_inv = gueant_half_and_inv_skew_bps(
                q_norm=qn,
                kappa=params.kappa,
                gamma=params.gamma,
                sigma=params.as_sigma,
                A=params.gueant_A,
            )

        half = _half_bps(params, spread, gueant_half=gueant_half)
        if params.toxicity_widen:
            t_now = int(trade_ts[i])
            lo = t_now - int(params.tox_window_s * 1000)
            while tox_j0 <= i and int(trade_ts[tox_j0]) < lo:
                s0 = trade_side[tox_j0]
                if s0 == "buy":
                    tox_n_buy -= 1
                elif s0 == "sell":
                    tox_n_sell -= 1
                tox_j0 += 1
            # include current print
            s_cur = trade_side[i]
            if s_cur == "buy":
                tox_n_buy += 1
            elif s_cur == "sell":
                tox_n_sell += 1
            px0 = float(trade_px[tox_j0]) if tox_j0 <= i else float(trade_px[i])
            px1 = float(trade_px[i])
            ret_bps = (px1 - px0) / px0 / BP if px0 > 0 else 0.0
            half += _toxicity_widen_from_window(
                ret_bps=ret_bps, n_buy=tox_n_buy, n_sell=tox_n_sell, p=params
            )
        halves.append(half)
        skew = _inventory_skew(
            pos,
            p=params,
            funding=funding_now,
            ofi_imb=ofi_imb,
            gueant_inv_skew=gueant_inv,
        )

        # Optional EMA fair reservation (proxy for cross-venue fair_cross in offline sim).
        reserve = mid
        ts_ms_i = int(trade_ts[i])
        if params.fair_ema_halflife_s > 0:
            dt = max(0.0, (ts_ms_i - last_ema_ts) / 1000.0)
            # EMA alpha from half-life: a = 1 - exp(-ln2 * dt / hl)
            hl = float(params.fair_ema_halflife_s)
            a = 1.0 - math.exp(-0.693147 * dt / hl) if dt > 0 else 1.0
            a = max(0.0, min(1.0, a))
            ema_mid = (1.0 - a) * ema_mid + a * mid
            last_ema_ts = ts_ms_i
            raw_bps = (ema_mid - mid) / mid / BP
            cap = max(0.0, float(params.fair_max_basis_bps))
            clipped = max(-cap, min(cap, raw_bps))
            reserve = mid * (1.0 + clipped * BP)

        center = reserve * (1.0 + skew * BP)
        q_bid = bid if bid < center * (1.0 - half * BP) else center * (1.0 - half * BP)
        q_ask = ask if ask > center * (1.0 + half * BP) else center * (1.0 + half * BP)

        side = trade_side[i]
        px = trade_px[i]
        avail = trade_sz[i]
        clip = clip0 * 0.5 if ap >= soft else clip0

        fill_side = None
        fill_px = None
        fill_sz = None
        if side == "sell" and allow_buy and px <= q_bid:
            room = hard - pos
            if room > 0:
                fill_sz = clip if clip < room else room
                if fill_sz > avail:
                    fill_sz = avail
                if fill_sz > 0:
                    fill_side, fill_px = "buy", q_bid
        elif side == "buy" and allow_sell and px >= q_ask:
            room = hard + pos
            if room > 0:
                fill_sz = clip if clip < room else room
                if fill_sz > avail:
                    fill_sz = avail
                if fill_sz > 0:
                    fill_side, fill_px = "sell", q_ask

        if fill_side is None or fill_px is None or fill_sz is None:
            continue

        notional = fill_px * fill_sz
        fee = notional * fee_bps * BP
        fees += fee
        if fill_side == "buy":
            cash -= notional + fee
            pos += fill_sz
        else:
            cash += notional - fee
            pos -= fill_sz

        ts_ms = int(trade_ts[i])
        fill_rows.append(
            {
                "ts_ms": ts_ms,
                "side": fill_side,
                "px": fill_px,
                "sz": fill_sz,
                "mid": mid,
                "half_bps": half,
                "pos": pos,
            }
        )
        for h in MARKOUT_S:
            later = _future_price(trade_ts, trade_px, ts_ms, h)
            if later is None:
                continue
            m = _signed_markout_bps(fill_side, fill_px, later)
            if math.isfinite(m):
                mo[h].append(m)

    # Final mark
    final_mid = float(book_mid[-1])
    fee_on_equity = cash + pos * final_mid
    # Spread capture proxy: fee_on_equity without fees add-back for reporting
    realized_spread = fee_on_equity + fees
    hours = max(1e-9, (t1 - t0) / 3_600_000.0)
    n_fills = len(fill_rows)

    def _mean(xs: list[float]) -> float | None:
        return float(np.mean(xs)) if xs else None

    return SimResult(
        name=params.name,
        n_fills=n_fills,
        fee_on_equity_usd=float(fee_on_equity),
        realized_spread_pnl_usd=float(realized_spread),
        fees_usd=float(fees),
        max_abs_pos=float(max_abs_pos),
        max_drawdown_usd=float(max_dd),
        fill_mo_1s_bps=_mean(mo[1.0]),
        fill_mo_5s_bps=_mean(mo[5.0]),
        fill_mo_30s_bps=_mean(mo[30.0]),
        n_markouts=len(mo[5.0]),
        hours=float(hours),
        fills_per_hour=float(n_fills / hours),
        mean_half_bps=float(np.mean(halves)) if halves else float("nan"),
        soft_halts=int(soft_halts),
        hard_halts=int(hard_halts),
        params=asdict(params),
    )


def window_slice(
    books: pd.DataFrame,
    trades: pd.DataFrame,
    funding: pd.DataFrame | None,
    lo: float,
    hi: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, dict[str, Any]]:
    t0 = int(min(books["ts_ms"].min(), trades["ts_ms"].min()))
    t1 = int(max(books["ts_ms"].max(), trades["ts_ms"].max()))
    a = t0 + int((t1 - t0) * lo)
    b = t0 + int((t1 - t0) * hi)
    bw = books[(books["ts_ms"] >= a) & (books["ts_ms"] < b)].copy()
    tw = trades[(trades["ts_ms"] >= a) & (trades["ts_ms"] < b)].copy()
    fw = None
    if funding is not None and not funding.empty:
        fw = funding[(funding["ts_ms"] >= a) & (funding["ts_ms"] < b)].copy()
    meta = {"start_ms": a, "end_ms": b, "books": len(bw), "trades": len(tw)}
    return bw, tw, fw, meta


def score_result(r: SimResult) -> float:
    """Higher is better. Prefer fee-on equity, penalize toxic markouts + drawdown."""
    mo5 = r.fill_mo_5s_bps if r.fill_mo_5s_bps is not None else -50.0
    # scale markout penalty: -1 bps markout ≈ -$0.5 on this equity notionally
    return (
        float(r.fee_on_equity_usd)
        + 0.15 * float(mo5)
        - 0.25 * float(r.max_drawdown_usd)
        + 0.01 * min(r.fills_per_hour, 200.0)
    )


DEFAULT_ARMS: list[SimParams] = [
    SimParams(name="baseline_join", half_mode="join_as", fee_buffer_bps=0.5, join_buffer_bps=0.5),
    SimParams(name="wider_fee_buf", half_mode="join_as", fee_buffer_bps=1.0, join_buffer_bps=0.5),
    SimParams(name="tighter_join", half_mode="join_as", fee_buffer_bps=0.5, join_buffer_bps=0.25),
    SimParams(name="flat_2bps", half_mode="flat", flat_half_bps=2.0, fee_buffer_bps=0.5),
    SimParams(name="flat_3bps", half_mode="flat", flat_half_bps=3.0, fee_buffer_bps=0.5),
    SimParams(
        name="soft06_skew8",
        half_mode="join_as",
        soft_frac=0.6,
        inventory_skew_bps=8.0,
        clip_coin=1.0,
    ),
    SimParams(
        name="soft04_skew12",
        half_mode="join_as",
        soft_frac=0.4,
        inventory_skew_bps=12.0,
        clip_coin=0.5,
    ),
    SimParams(
        name="as_reservation",
        half_mode="join_as",
        use_as_reservation=True,
        inventory_skew_bps=8.0,
        as_sigma=0.8,
    ),
    SimParams(
        name="funding_tilt",
        half_mode="join_as",
        funding_tilt_bps=4.0,
        inventory_skew_bps=8.0,
    ),
    SimParams(
        name="lean_clip",
        half_mode="join_as",
        clip_coin=0.5,
        soft_frac=0.5,
        inventory_skew_bps=10.0,
        fee_buffer_bps=1.0,
    ),
]


def multi_model_arms(kappa: float) -> list[SimParams]:
    """Focused 5–6 paper-grounded arms for single-coin HYPE inventory MM.

    Sources: Guéant inventory risk (AR), AS reservation, deribit toxicity,
    Cont OFI imbalance, fair EMA as offline proxy for fair_cross.
    """
    k = float(kappa) if math.isfinite(kappa) and kappa > 0 else 0.32
    return [
        SimParams(
            name="baseline_join",
            half_mode="join_as",
            fee_buffer_bps=0.5,
            join_buffer_bps=0.5,
        ),
        SimParams(
            name="kappa_soft_lean",
            half_mode="join_as_kappa",
            kappa=k,
            gamma=0.1,
            fee_buffer_bps=1.0,
            soft_frac=0.5,
            inventory_skew_bps=10.0,
            clip_coin=0.5,
            funding_tilt_bps=2.0,
        ),
        SimParams(
            name="as_reservation",
            half_mode="join_as_kappa",
            kappa=k,
            gamma=0.1,
            fee_buffer_bps=1.0,
            soft_frac=0.5,
            inventory_skew_bps=10.0,
            clip_coin=0.5,
            use_as_reservation=True,
            as_reservation_weight=0.35,
            as_sigma=0.8,
            funding_tilt_bps=2.0,
        ),
        SimParams(
            name="gueant_approx",
            half_mode="join_as_kappa",
            kappa=k,
            gamma=0.1,
            fee_buffer_bps=1.0,
            soft_frac=0.5,
            inventory_skew_bps=8.0,
            clip_coin=0.5,
            use_gueant=True,
            gueant_A=1.0,
            as_sigma=0.8,
            funding_tilt_bps=2.0,
        ),
        SimParams(
            name="toxicity_widen",
            half_mode="join_as_kappa",
            kappa=k,
            gamma=0.1,
            fee_buffer_bps=1.0,
            soft_frac=0.5,
            inventory_skew_bps=10.0,
            clip_coin=0.5,
            toxicity_widen=True,
            tox_window_s=3.0,
            tox_jump_bps=3.0,
            tox_widen_bps=2.5,
            funding_tilt_bps=2.0,
        ),
        SimParams(
            name="ofi_skew",
            half_mode="join_as_kappa",
            kappa=k,
            gamma=0.1,
            fee_buffer_bps=1.0,
            soft_frac=0.5,
            inventory_skew_bps=8.0,
            clip_coin=0.5,
            ofi_skew_bps=4.0,
            funding_tilt_bps=2.0,
        ),
        SimParams(
            name="fair_ema_reserve",
            half_mode="join_as_kappa",
            kappa=k,
            gamma=0.1,
            fee_buffer_bps=1.0,
            soft_frac=0.5,
            inventory_skew_bps=10.0,
            clip_coin=0.5,
            fair_ema_halflife_s=5.0,
            fair_max_basis_bps=15.0,
            funding_tilt_bps=2.0,
        ),
    ]



def sober_stack_arms(kappa: float) -> list[SimParams]:
    """Live-proven-shaped stack only (no Guéant/OFI/AS-reservation theater)."""
    k = float(kappa) if math.isfinite(kappa) and kappa > 0 else 0.32
    return [
        SimParams(
            name="sober_fair_tox_inv",
            half_mode="join_as_kappa",
            kappa=k,
            gamma=0.1,
            fee_buffer_bps=1.0,
            soft_frac=0.5,
            hard_frac=1.0,
            inventory_skew_bps=10.0,
            clip_coin=0.5,
            funding_tilt_bps=2.0,
            toxicity_widen=True,
            tox_window_s=3.0,
            tox_jump_bps=3.0,
            tox_widen_bps=2.5,
            fair_ema_halflife_s=5.0,
            fair_max_basis_bps=15.0,
        ),
        SimParams(
            name="control_kappa_soft",
            half_mode="join_as_kappa",
            kappa=k,
            gamma=0.1,
            fee_buffer_bps=1.0,
            soft_frac=0.5,
            inventory_skew_bps=10.0,
            clip_coin=0.5,
            funding_tilt_bps=2.0,
        ),
    ]


def bakeoff(
    books: pd.DataFrame,
    trades: pd.DataFrame,
    funding: pd.DataFrame | None,
    *,
    kappa: float,
    arms: Sequence[SimParams] | None = None,
    preset: str = "legacy",
) -> dict[str, Any]:
    """Chronological train 50% / val 25% / holdout 25%; select on train+val, report holdout.

    preset: "legacy" | "multi" (demoted) | "sober" (fair_tox+inventory).
    """
    if arms is not None:
        base_arms = list(arms)
    elif preset == "multi":
        base_arms = multi_model_arms(kappa)
    elif preset == "sober":
        base_arms = sober_stack_arms(kappa)
    else:
        base_arms = list(DEFAULT_ARMS)
        # Inject kappa-width arms with fitted κ (never blind BTC copy — caller supplies fit)
        if math.isfinite(kappa) and kappa > 0:
            base_arms.append(
                SimParams(
                    name="join_as_kappa",
                    half_mode="join_as_kappa",
                    kappa=float(kappa),
                    gamma=0.1,
                    fee_buffer_bps=0.5,
                    join_buffer_bps=0.5,
                )
            )
            base_arms.append(
                SimParams(
                    name="kappa_soft_lean",
                    half_mode="join_as_kappa",
                    kappa=float(kappa),
                    gamma=0.1,
                    fee_buffer_bps=1.0,
                    soft_frac=0.5,
                    inventory_skew_bps=10.0,
                    clip_coin=0.5,
                    funding_tilt_bps=2.0,
                )
            )

    train_b, train_t, train_f, train_m = window_slice(books, trades, funding, 0.0, 0.5)
    val_b, val_t, val_f, val_m = window_slice(books, trades, funding, 0.5, 0.75)
    hold_b, hold_t, hold_f, hold_m = window_slice(books, trades, funding, 0.75, 1.0)

    rows = []
    for arm in base_arms:
        tr = run_sim(train_b, train_t, params=arm, funding=train_f)
        va = run_sim(val_b, val_t, params=arm, funding=val_f)
        stab = 0.5 * (score_result(tr) + score_result(va))
        rows.append(
            {
                "name": arm.name,
                "train": tr.to_dict(),
                "val": va.to_dict(),
                "stability_score": stab,
                "params": asdict(arm),
            }
        )
    rows.sort(key=lambda r: r["stability_score"], reverse=True)
    winner = rows[0]
    win_params = next(a for a in base_arms if a.name == winner["name"])
    hold = run_sim(hold_b, hold_t, params=win_params, funding=hold_f)
    baseline = next(a for a in base_arms if a.name == "baseline_join")
    hold_base = run_sim(hold_b, hold_t, params=baseline, funding=hold_f)

    # Promotion gates (paper-first, conservative)
    gates = {
        "holdout_equity_ge_baseline": hold.fee_on_equity_usd >= hold_base.fee_on_equity_usd - 1e-9,
        "holdout_mo5_not_toxic": (
            hold.fill_mo_5s_bps is not None and hold.fill_mo_5s_bps > -5.0
        ),
        "holdout_has_fills": hold.n_fills >= 5,
        "holdout_equity_nonneg_or_better": (
            hold.fee_on_equity_usd >= 0.0
            or hold.fee_on_equity_usd >= hold_base.fee_on_equity_usd
        ),
    }
    promote = all(gates.values()) and winner["name"] != "baseline_join"

    holdout_all = []
    for arm in base_arms:
        hr = run_sim(hold_b, hold_t, params=arm, funding=hold_f)
        d = hr.to_dict()
        d["score"] = score_result(hr)
        holdout_all.append(d)
    holdout_all.sort(key=lambda r: float(r.get("score") or -1e18), reverse=True)

    return {
        "windows": {"train": train_m, "val": val_m, "holdout": hold_m},
        "kappa_used": kappa,
        "preset": preset if arms is None else "custom",
        "leaderboard": rows,
        "winner": winner["name"],
        "holdout_winner": hold.to_dict(),
        "holdout_baseline": hold_base.to_dict(),
        "holdout_all": holdout_all,
        "gates": gates,
        "promote_paper": promote,
        "recommended": asdict(win_params) if promote else asdict(baseline),
        "recommend_reason": (
            "holdout cleared equity/markout/fill gates vs baseline"
            if promote
            else "no clear winner — keep baseline_join paper knobs"
        ),
    }
