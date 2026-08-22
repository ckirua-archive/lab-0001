"""Bar-based HMA/EWMA mid + Wilder ATR quote bands for HYPE research.

Slower than the live join_as / sober HFT loop. Formulas are HYPE-local
(not a Deribit trend_fair port). Causal: quotes on bar i use indicators
from completed bars ``0..i-1``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd

from hype_mm.as_quote import fee_floor_bps

BP = 1e-4
HMA_PERIOD = 21
EWMA_HALFLIFE_BARS = 45
ATR_PERIOD = 14
BLEND_HMA_W = 0.5
K_GRID = (0.25, 0.5, 1.0, 1.5)
DEFAULT_K = 0.5
# Inventory shift: center = fair - λ * q_norm * ATR, q_norm = clip(pos/soft, ±1).
# λ=0.5 → half-ATR flatten nudge at the soft band.
DEFAULT_LAMBDA = 0.5
TAKER_FEE_BPS = 3.5  # HL perp base taker; used only for the quote fee-floor


MidMode = Literal["ewma", "hma", "blend", "mid_join"]


@dataclass(frozen=True)
class SlowParams:
    name: str
    mid_mode: MidMode = "blend"
    k_atr: float = DEFAULT_K
    inv_lambda: float = 0.0
    hma_period: int = HMA_PERIOD
    ewma_halflife: float = EWMA_HALFLIFE_BARS
    atr_period: int = ATR_PERIOD
    blend_hma_w: float = BLEND_HMA_W
    maker_fee_bps: float = 1.5
    taker_fee_bps: float = TAKER_FEE_BPS
    fee_buffer_bps: float = 0.5
    clip_coin: float = 0.5
    max_position_coin: float = 20.0
    soft_frac: float = 0.5
    hard_frac: float = 1.0


@dataclass
class SlowResult:
    name: str
    n_fills: int
    n_bars: int
    hours: float
    fee_on_equity_usd: float
    fees_usd: float
    inventory_mtm_usd: float
    leftover_pos: float
    max_abs_pos: float
    max_drawdown_usd: float
    mean_half_usd: float
    mean_atr: float
    fills_per_hour: float
    params: dict[str, Any]
    equity: list[float] = field(default_factory=list)
    ts_ms: list[int] = field(default_factory=list)
    position: list[float] = field(default_factory=list)
    time_at_hard_frac: float = 0.0
    n_bars_at_hard: int = 0

    def to_dict(self, *, include_path: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not include_path:
            d.pop("equity", None)
            d.pop("ts_ms", None)
            d.pop("position", None)
        return d


def bar_mids(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    return 0.5 * (high + low)


def ewma_halflife(values: np.ndarray, halflife: float) -> np.ndarray:
    """Causal EWMA: α = 1 − exp(−ln 2 / hl). Seeds at the first finite value."""
    x = np.asarray(values, dtype=float)
    out = np.full(x.shape, np.nan, dtype=float)
    hl = max(1e-9, float(halflife))
    alpha = 1.0 - math.exp(-math.log(2.0) / hl)
    prev: float | None = None
    for i, v in enumerate(x):
        if not math.isfinite(v):
            out[i] = prev if prev is not None else np.nan
            continue
        if prev is None:
            prev = float(v)
        else:
            prev = (1.0 - alpha) * prev + alpha * float(v)
        out[i] = prev
    return out


def wma_last(values: Sequence[float], period: int) -> float | None:
    n = int(period)
    if n < 1 or len(values) < n:
        return None
    window = values[-n:]
    denom = n * (n + 1) / 2.0
    total = 0.0
    for i, v in enumerate(window, start=1):
        fv = float(v)
        if not math.isfinite(fv):
            return None
        total += float(i) * fv
    return total / denom


def rolling_wma(values: np.ndarray, period: int) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    n = int(period)
    out = np.full(x.shape, np.nan, dtype=float)
    if n < 1:
        return out
    w = np.arange(1, n + 1, dtype=float)
    denom = w.sum()
    for i in range(n - 1, len(x)):
        chunk = x[i - n + 1 : i + 1]
        if not np.isfinite(chunk).all():
            continue
        out[i] = float(np.dot(chunk, w) / denom)
    return out


def rolling_hma(values: np.ndarray, period: int) -> np.ndarray:
    """Hull MA: WMA(2·WMA(n/2) − WMA(n), √n) on a causal buffer."""
    x = np.asarray(values, dtype=float)
    n = max(2, int(period))
    half = max(1, int(round(n / 2.0)))
    sqrt_n = max(1, int(round(math.sqrt(n))))
    raw = 2.0 * rolling_wma(x, half) - rolling_wma(x, n)
    return rolling_wma(raw, sqrt_n)


def hull_moving_average(values: Sequence[float], period: int) -> float | None:
    """Single-point HMA on a causal sample buffer (needs ``period`` points)."""
    arr = rolling_hma(np.asarray(values, dtype=float), period)
    if arr.size == 0:
        return None
    v = float(arr[-1])
    return v if math.isfinite(v) else None


def true_range(high: float, low: float, prev_close: float | None) -> float:
    hi_lo = float(high) - float(low)
    if prev_close is None or not math.isfinite(prev_close):
        return max(0.0, hi_lo)
    return max(hi_lo, abs(float(high) - prev_close), abs(float(low) - prev_close))


def wilder_atr(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    *,
    period: int = ATR_PERIOD,
) -> np.ndarray:
    """Causal Wilder ATR in price units. Index i uses bars ``0..i`` only."""
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    p = max(1, int(period))
    if n == 0:
        return out
    trs: list[float] = []
    atr: float | None = None
    prev_c: float | None = None
    for i in range(n):
        tr = true_range(float(high[i]), float(low[i]), prev_c)
        trs.append(tr)
        prev_c = float(close[i])
        if i + 1 < p:
            continue
        if atr is None:
            atr = sum(trs[i + 1 - p : i + 1]) / float(p)
        else:
            atr = (atr * (p - 1) + tr) / float(p)
        out[i] = atr
    return out


def fee_floor_half_price(
    mid: float,
    *,
    maker_fee_bps: float,
    taker_fee_bps: float,
    fee_buffer_bps: float,
) -> float:
    """Minimum half-spread so the full band covers maker+taker+buffer.

    Also respects the live HYPE ``fee_floor_bps = maker + buffer`` half-spread
    (join_as convention) so quotes are never tighter than the paper unit.
    """
    m = max(0.0, float(mid))
    if m <= 0.0:
        return 0.0
    rt_bps = max(0.0, float(maker_fee_bps)) + max(0.0, float(taker_fee_bps)) + max(
        0.0, float(fee_buffer_bps)
    )
    half_rt = m * (rt_bps * BP) / 2.0
    half_join = m * fee_floor_bps(maker_fee_bps, fee_buffer_bps) * BP
    return max(half_rt, half_join)


def resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample 1m HL candles to a coarser bar (e.g. ``5min``)."""
    if df.empty:
        return df.copy()
    t = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    x = df.set_index(t)
    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    if "n_trades" in x.columns:
        agg["n_trades"] = "sum"
    out = x.resample(rule, label="left", closed="left").agg(agg).dropna(subset=["open", "close"])
    ts_idx = pd.to_datetime(out.index, utc=True)
    out = out.reset_index(drop=True)
    # pandas 2/3 may store datetimes as ms; astype datetime64[ms] is unit-safe.
    out["ts_ms"] = ts_idx.tz_convert("UTC").tz_localize(None).astype("datetime64[ms]").astype("int64")
    if "coin" in df.columns:
        out["coin"] = df["coin"].iloc[0]
    return out.sort_values("ts_ms").reset_index(drop=True)


def _fair_series(mids: np.ndarray, p: SlowParams) -> np.ndarray:
    ewma = ewma_halflife(mids, p.ewma_halflife)
    hma = rolling_hma(mids, p.hma_period)
    if p.mid_mode == "ewma":
        return ewma
    if p.mid_mode == "hma":
        return hma
    if p.mid_mode == "mid_join":
        return mids.copy()
    w = min(1.0, max(0.0, float(p.blend_hma_w)))
    blend = np.full_like(mids, np.nan, dtype=float)
    for i in range(len(mids)):
        h, e = hma[i], ewma[i]
        h_ok, e_ok = math.isfinite(float(h)), math.isfinite(float(e))
        if h_ok and e_ok:
            blend[i] = w * float(h) + (1.0 - w) * float(e)
        elif h_ok:
            blend[i] = float(h)
        elif e_ok:
            blend[i] = float(e)
    return blend


def run_bar_sim(bars: pd.DataFrame, *, params: SlowParams) -> SlowResult:
    """Post both sides at fair±band; fill when bar high/low crosses the quote."""
    if bars.empty:
        return SlowResult(
            name=params.name,
            n_fills=0,
            n_bars=0,
            hours=0.0,
            fee_on_equity_usd=0.0,
            fees_usd=0.0,
            inventory_mtm_usd=0.0,
            leftover_pos=0.0,
            max_abs_pos=0.0,
            max_drawdown_usd=0.0,
            mean_half_usd=float("nan"),
            mean_atr=float("nan"),
            fills_per_hour=0.0,
            params=asdict(params),
        )

    b = bars.sort_values("ts_ms").reset_index(drop=True)
    high = b["high"].to_numpy(dtype=float)
    low = b["low"].to_numpy(dtype=float)
    close = b["close"].to_numpy(dtype=float)
    ts = b["ts_ms"].to_numpy(dtype=np.int64)
    mids = bar_mids(high, low)
    fair_s = _fair_series(mids, params)
    atr_s = wilder_atr(high, low, close, period=params.atr_period)

    warmup = max(int(params.hma_period), int(params.atr_period), int(math.ceil(params.ewma_halflife)))
    soft = params.soft_frac * params.max_position_coin
    hard = params.hard_frac * params.max_position_coin
    fee_bps = params.maker_fee_bps
    clip0 = float(params.clip_coin)

    pos = 0.0
    cash = 0.0
    fees = 0.0
    peak_eq = 0.0
    max_dd = 0.0
    max_abs_pos = 0.0
    n_fills = 0
    n_bars_at_hard = 0
    halves: list[float] = []
    atrs: list[float] = []
    equity: list[float] = []
    eq_ts: list[int] = []
    pos_path: list[float] = []

    n = len(b)
    start = min(n, max(1, warmup))
    for i in range(start, n):
        # Causal: indicators from the previous completed bar.
        fair = float(fair_s[i - 1])
        atr = float(atr_s[i - 1])
        mid_prev = float(mids[i - 1])
        if not (math.isfinite(fair) and fair > 0 and math.isfinite(atr) and atr >= 0):
            eq = cash + pos * float(close[i])
            equity.append(eq)
            eq_ts.append(int(ts[i]))
            pos_path.append(pos)
            if abs(pos) >= hard - 1e-12:
                n_bars_at_hard += 1
            continue

        floor = fee_floor_half_price(
            mid_prev,
            maker_fee_bps=params.maker_fee_bps,
            taker_fee_bps=params.taker_fee_bps,
            fee_buffer_bps=params.fee_buffer_bps,
        )
        if params.mid_mode == "mid_join":
            half = floor
        else:
            half = max(float(params.k_atr) * atr, floor)
        halves.append(half)
        atrs.append(atr)

        q_norm = max(-1.0, min(1.0, pos / max(1e-12, soft)))
        center = fair - float(params.inv_lambda) * q_norm * atr
        q_bid = center - half
        q_ask = center + half
        if not (q_bid > 0 and q_ask > q_bid):
            eq = cash + pos * float(close[i])
            equity.append(eq)
            eq_ts.append(int(ts[i]))
            pos_path.append(pos)
            if abs(pos) >= hard - 1e-12:
                n_bars_at_hard += 1
            continue

        ap = abs(pos)
        if ap >= hard - 1e-12:
            allow_buy = pos < 0
            allow_sell = pos > 0
        else:
            allow_buy = True
            allow_sell = True
        clip = clip0 * 0.5 if ap >= soft else clip0

        want_buy = allow_buy and float(low[i]) <= q_bid
        want_sell = allow_sell and float(high[i]) >= q_ask

        def _fill(side: str, px: float) -> None:
            nonlocal pos, cash, fees, n_fills
            if side == "buy":
                room = hard - pos
            else:
                room = hard + pos
            if room <= 0:
                return
            sz = clip if clip < room else room
            if sz <= 0:
                return
            notional = px * sz
            fee = notional * fee_bps * BP
            fees += fee
            if side == "buy":
                cash -= notional + fee
                pos += sz
            else:
                cash += notional - fee
                pos -= sz
            n_fills += 1

        # Both sides may print in one bar. Flatten-first to avoid inventing a
        # path that adds risk into a hard-band breach.
        if want_buy and want_sell:
            if pos > 0:
                _fill("sell", q_ask)
                _fill("buy", q_bid)
            else:
                _fill("buy", q_bid)
                _fill("sell", q_ask)
        elif want_buy:
            _fill("buy", q_bid)
        elif want_sell:
            _fill("sell", q_ask)

        eq = cash + pos * float(close[i])
        if eq > peak_eq:
            peak_eq = eq
        dd = peak_eq - eq
        if dd > max_dd:
            max_dd = dd
        if abs(pos) > max_abs_pos:
            max_abs_pos = abs(pos)
        if abs(pos) >= hard - 1e-12:
            n_bars_at_hard += 1
        equity.append(eq)
        eq_ts.append(int(ts[i]))
        pos_path.append(pos)

    final_close = float(close[-1])
    inv_mtm = pos * final_close
    fee_on = cash + inv_mtm
    hours = 0.0
    if n >= 2:
        hours = max(1e-9, (int(ts[-1]) - int(ts[start])) / 3_600_000.0)

    return SlowResult(
        name=params.name,
        n_fills=int(n_fills),
        n_bars=int(max(0, n - start)),
        hours=float(hours),
        fee_on_equity_usd=float(fee_on),
        fees_usd=float(fees),
        inventory_mtm_usd=float(inv_mtm),
        leftover_pos=float(pos),
        max_abs_pos=float(max_abs_pos),
        max_drawdown_usd=float(max_dd),
        mean_half_usd=float(np.mean(halves)) if halves else float("nan"),
        mean_atr=float(np.mean(atrs)) if atrs else float("nan"),
        fills_per_hour=float(n_fills / hours) if hours > 0 else 0.0,
        params=asdict(params),
        equity=equity,
        ts_ms=eq_ts,
        position=pos_path,
        time_at_hard_frac=float(n_bars_at_hard / max(1, n - start)),
        n_bars_at_hard=int(n_bars_at_hard),
    )


def named_arms(*, k: float = DEFAULT_K, inv_lambda: float = DEFAULT_LAMBDA) -> list[SlowParams]:
    """Bakeoff arms. ``hft_baseline`` is a same-tape mid-join / fee-floor control."""
    return [
        SlowParams(name="hft_baseline", mid_mode="mid_join", k_atr=0.0, inv_lambda=0.0),
        SlowParams(name="ewma_mid_atr", mid_mode="ewma", k_atr=k, inv_lambda=0.0),
        SlowParams(name="hma_mid_atr", mid_mode="hma", k_atr=k, inv_lambda=0.0),
        SlowParams(name="blend_mid_atr", mid_mode="blend", k_atr=k, inv_lambda=0.0),
        SlowParams(
            name="blend_mid_atr_invskew",
            mid_mode="blend",
            k_atr=k,
            inv_lambda=inv_lambda,
        ),
    ]


def k_sweep_params() -> list[SlowParams]:
    rows: list[SlowParams] = [
        SlowParams(name="hft_baseline", mid_mode="mid_join", k_atr=0.0, inv_lambda=0.0),
    ]
    for mode, label in (("ewma", "ewma_mid_atr"), ("hma", "hma_mid_atr"), ("blend", "blend_mid_atr")):
        for k in K_GRID:
            rows.append(SlowParams(name=f"{label}_k{k:g}", mid_mode=mode, k_atr=k, inv_lambda=0.0))
    for k in K_GRID:
        rows.append(
            SlowParams(
                name=f"blend_mid_atr_invskew_k{k:g}",
                mid_mode="blend",
                k_atr=k,
                inv_lambda=DEFAULT_LAMBDA,
            )
        )
    return rows


def promote_vs_baseline(arm: SlowResult, baseline: SlowResult) -> dict[str, Any]:
    """Beat fee-on equity and stay within 1.5× baseline |Δ| and DD."""
    eq_ok = arm.fee_on_equity_usd > baseline.fee_on_equity_usd + 1e-9
    pos_cap = 1.5 * max(1e-12, baseline.max_abs_pos)
    dd_cap = 1.5 * max(1e-12, baseline.max_drawdown_usd)
    pos_ok = arm.max_abs_pos <= pos_cap + 1e-12
    dd_ok = arm.max_drawdown_usd <= dd_cap + 1e-12
    return {
        "equity_beats": eq_ok,
        "pos_ok": pos_ok,
        "dd_ok": dd_ok,
        "pass": bool(eq_ok and pos_ok and dd_ok),
        "pos_cap": pos_cap,
        "dd_cap": dd_cap,
    }


def pick_best(rows: Sequence[SlowResult], baseline: SlowResult) -> dict[str, Any]:
    scored = []
    for r in rows:
        if r.name == baseline.name:
            continue
        gate = promote_vs_baseline(r, baseline)
        scored.append((r, gate))
    passing = [x for x in scored if x[1]["pass"]]
    pool = passing if passing else scored
    pool.sort(key=lambda x: x[0].fee_on_equity_usd, reverse=True)
    if not pool:
        return {"name": None, "pass": False, "reason": "no arms"}
    best, gate = pool[0]
    reason = (
        "fee-on beats same-tape mid-join and |Δ|/DD ≤ 1.5× baseline"
        if gate["pass"]
        else "best fee-on among slow arms; inventory or equity gate failed"
    )
    return {
        "name": best.name,
        "pass": gate["pass"],
        "reason": reason,
        "gates": gate,
        "result": best.to_dict(),
    }
