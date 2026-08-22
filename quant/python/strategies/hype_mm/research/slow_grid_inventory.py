"""HMA-centered multi-level grid + inventory model (HYPE research).

Bar-based maker sim, same tape / fill / fee conventions as ``slow_trend_atr``.
Not a live/paper flip. Isolated from Deribit trend_fair.

Grid: N levels each side at ``fair ± i * step``, ``i = 1..N``.
``step = max(s * ATR, fee_floor)`` so L1 is never inside maker cost.

Inventory (when enabled):
- Hard band ``Qmax`` (default 20 coin — same HYPE research cap).
- Soft band: fade / blank the *add* side as |q| grows.
- Reduce-only / close-first on the flatten side when |q| > soft.
- No-chase: after an add fill at level i, skip closer same-side add levels
  until inventory is flattened (stops L1 restack into a trend).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd

from hype_mm.research.slow_trend_atr import (
    ATR_PERIOD,
    BLEND_HMA_W,
    BP,
    EWMA_HALFLIFE_BARS,
    HMA_PERIOD,
    TAKER_FEE_BPS,
    MidMode,
    SlowParams,
    SlowResult,
    _fair_series,
    bar_mids,
    fee_floor_half_price,
    run_bar_sim,
    wilder_atr,
)

DEFAULT_N = 3
DEFAULT_STEP_S = 1.0
STEP_SWEEP = (0.5, 1.0, 1.5)
QMAX_COIN = 20.0  # HYPE research / paper inventory cap
SOFT_FRAC = 0.5

SizeMode = Literal["equal", "invdist"]


@dataclass(frozen=True)
class GridParams:
    name: str
    mid_mode: MidMode = "hma"
    n_levels: int = DEFAULT_N
    step_atr: float = DEFAULT_STEP_S
    size_mode: SizeMode = "equal"
    inventory_model: bool = True
    no_chase: bool = True
    # True → dispatch to the prior single-band ``run_bar_sim`` (join_1 / hma_k15).
    legacy_single: bool = False
    k_atr: float = 0.0
    hma_period: int = HMA_PERIOD
    ewma_halflife: float = EWMA_HALFLIFE_BARS
    atr_period: int = ATR_PERIOD
    blend_hma_w: float = BLEND_HMA_W
    maker_fee_bps: float = 1.5
    taker_fee_bps: float = TAKER_FEE_BPS
    fee_buffer_bps: float = 0.5
    clip_coin: float = 0.5
    max_position_coin: float = QMAX_COIN
    soft_frac: float = SOFT_FRAC
    hard_frac: float = 1.0


@dataclass
class GridResult:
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
    mean_step_usd: float
    mean_atr: float
    fills_per_hour: float
    time_at_hard_frac: float
    n_bars_at_hard: int
    params: dict[str, Any]
    equity: list[float] = field(default_factory=list)
    ts_ms: list[int] = field(default_factory=list)
    position: list[float] = field(default_factory=list)

    def to_dict(self, *, include_path: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not include_path:
            d.pop("equity", None)
            d.pop("ts_ms", None)
            d.pop("position", None)
        return d


def grid_step(atr: float, step_atr: float, fee_floor: float) -> float:
    """Level spacing: ``max(s * ATR, fee_floor)`` so L1 clears maker cost."""
    return max(float(step_atr) * float(atr), float(fee_floor), 0.0)


def grid_prices(fair: float, step: float, n_levels: int) -> tuple[list[float], list[float]]:
    """Bids / asks at ``fair ± i * step`` for ``i = 1..N``. L1 is closest."""
    n = max(0, int(n_levels))
    s = float(step)
    f = float(fair)
    bids = [f - i * s for i in range(1, n + 1)]
    asks = [f + i * s for i in range(1, n + 1)]
    return bids, asks


def level_sizes(n_levels: int, clip: float, mode: SizeMode) -> list[float]:
    """Per-level clips. ``invdist``: deeper levels larger, same total as equal."""
    n = max(0, int(n_levels))
    c = float(clip)
    if n == 0:
        return []
    if mode == "equal":
        return [c] * n
    # size ∝ level index (distance from fair); total = N * clip.
    w = np.arange(1, n + 1, dtype=float)
    return list(c * n * (w / w.sum()))


def add_side_mult(pos: float, soft: float, hard: float) -> float:
    """Clip multiplier on levels that increase |q|. 0 at/above the soft band."""
    ap = abs(float(pos))
    h = max(0.0, float(hard))
    s = max(1e-12, float(soft))
    if ap >= h - 1e-12 or ap >= s - 1e-12:
        return 0.0
    return max(0.0, 1.0 - ap / s)


def is_add_side(side: str, pos: float) -> bool:
    """True if this fill would increase |q| (or start a book from flat)."""
    if abs(float(pos)) < 1e-12:
        return True
    if pos > 0.0:
        return side == "buy"
    return side == "sell"


def _to_slow_params(p: GridParams) -> SlowParams:
    return SlowParams(
        name=p.name,
        mid_mode=p.mid_mode,
        k_atr=p.k_atr,
        inv_lambda=0.0,
        hma_period=p.hma_period,
        ewma_halflife=p.ewma_halflife,
        atr_period=p.atr_period,
        blend_hma_w=p.blend_hma_w,
        maker_fee_bps=p.maker_fee_bps,
        taker_fee_bps=p.taker_fee_bps,
        fee_buffer_bps=p.fee_buffer_bps,
        clip_coin=p.clip_coin,
        max_position_coin=p.max_position_coin,
        soft_frac=p.soft_frac,
        hard_frac=p.hard_frac,
    )


def grid_result_from_slow(r: SlowResult) -> GridResult:
    return GridResult(
        name=r.name,
        n_fills=r.n_fills,
        n_bars=r.n_bars,
        hours=r.hours,
        fee_on_equity_usd=r.fee_on_equity_usd,
        fees_usd=r.fees_usd,
        inventory_mtm_usd=r.inventory_mtm_usd,
        leftover_pos=r.leftover_pos,
        max_abs_pos=r.max_abs_pos,
        max_drawdown_usd=r.max_drawdown_usd,
        mean_step_usd=r.mean_half_usd,
        mean_atr=r.mean_atr,
        fills_per_hour=r.fills_per_hour,
        time_at_hard_frac=r.time_at_hard_frac,
        n_bars_at_hard=r.n_bars_at_hard,
        params=dict(r.params),
        equity=list(r.equity),
        ts_ms=list(r.ts_ms),
        position=list(r.position),
    )


def _fill_size(
    *,
    side: str,
    pos: float,
    base_sz: float,
    soft: float,
    hard: float,
    inventory_model: bool,
) -> float:
    """Size after hard-room, optional fade, and reduce-only / close-first."""
    if side == "buy":
        room = hard - pos
    else:
        room = hard + pos
    sz = min(max(0.0, float(base_sz)), max(0.0, room))
    if sz <= 0.0:
        return 0.0
    if not inventory_model:
        return sz
    if abs(pos) > soft - 1e-12:
        if is_add_side(side, pos):
            return 0.0
        return min(sz, abs(pos))  # close-first: do not reverse through 0
    if is_add_side(side, pos):
        sz *= add_side_mult(pos, soft, hard)
    return sz if sz > 1e-12 else 0.0


def run_grid_sim(bars: pd.DataFrame, *, params: GridParams) -> GridResult:
    """Rest N-level grid; a wide bar can fill several levels."""
    if params.legacy_single:
        return grid_result_from_slow(run_bar_sim(bars, params=_to_slow_params(params)))

    if bars.empty:
        return GridResult(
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
            mean_step_usd=float("nan"),
            mean_atr=float("nan"),
            fills_per_hour=0.0,
            time_at_hard_frac=0.0,
            n_bars_at_hard=0,
            params=asdict(params),
        )

    b = bars.sort_values("ts_ms").reset_index(drop=True)
    high = b["high"].to_numpy(dtype=float)
    low = b["low"].to_numpy(dtype=float)
    close = b["close"].to_numpy(dtype=float)
    ts = b["ts_ms"].to_numpy(dtype=np.int64)
    mids = bar_mids(high, low)
    slow_p = _to_slow_params(params)
    fair_s = _fair_series(mids, slow_p)
    atr_s = wilder_atr(high, low, close, period=params.atr_period)

    warmup = max(int(params.hma_period), int(params.atr_period), int(math.ceil(params.ewma_halflife)))
    soft = params.soft_frac * params.max_position_coin
    hard = params.hard_frac * params.max_position_coin
    fee_bps = params.maker_fee_bps
    n_lv = max(1, int(params.n_levels))
    sizes0 = level_sizes(n_lv, params.clip_coin, params.size_mode)
    inv = bool(params.inventory_model)
    chase = bool(params.no_chase) and inv

    pos = 0.0
    cash = 0.0
    fees = 0.0
    peak_eq = 0.0
    max_dd = 0.0
    max_abs_pos = 0.0
    n_fills = 0
    n_bars_at_hard = 0
    add_skip_thru = 0  # skip add levels i <= this until flatten
    add_sign = 0  # sign of the book that last added
    steps: list[float] = []
    atrs: list[float] = []
    equity: list[float] = []
    eq_ts: list[int] = []
    pos_path: list[float] = []

    n = len(b)
    start = min(n, max(1, warmup))

    def _apply_fill(side: str, px: float, sz: float) -> None:
        nonlocal pos, cash, fees, n_fills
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

    def _process_side(
        side: str,
        prices: Sequence[float],
        bar_px: float,
        *,
        touched: str,
    ) -> None:
        nonlocal add_skip_thru, add_sign
        for i, px in enumerate(prices, start=1):
            if touched == "low" and float(bar_px) > px:
                continue
            if touched == "high" and float(bar_px) < px:
                continue
            if not (math.isfinite(px) and px > 0.0):
                continue
            adding = is_add_side(side, pos)
            if chase and adding and i <= add_skip_thru and add_sign * pos >= 0:
                # Still on the same add book — do not restack closer levels.
                continue
            sz = _fill_size(
                side=side,
                pos=pos,
                base_sz=sizes0[i - 1],
                soft=soft,
                hard=hard,
                inventory_model=inv,
            )
            if sz <= 0.0:
                continue
            pos_before = pos
            was_add = is_add_side(side, pos_before)
            _apply_fill(side, px, sz)
            if chase:
                if was_add:
                    add_skip_thru = max(add_skip_thru, i)
                    add_sign = 1 if side == "buy" else -1
                    if pos_before > 0.0:
                        add_sign = 1
                    elif pos_before < 0.0:
                        add_sign = -1
                if abs(pos) < 1e-12 or (pos_before != 0.0 and pos * pos_before <= 0.0):
                    add_skip_thru = 0
                    add_sign = 0
            # Close-first: after flattening to flat, do not flip the book
            # on remaining deeper levels of this side.
            if inv and not was_add and abs(pos) < 1e-12:
                break

    for i in range(start, n):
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
        step = grid_step(atr, params.step_atr, floor)
        steps.append(step)
        atrs.append(atr)
        bids, asks = grid_prices(fair, step, n_lv)
        if not bids or bids[-1] <= 0.0 or asks[0] <= bids[0]:
            eq = cash + pos * float(close[i])
            equity.append(eq)
            eq_ts.append(int(ts[i]))
            pos_path.append(pos)
            if abs(pos) >= hard - 1e-12:
                n_bars_at_hard += 1
            continue

        # Flatten-first so a two-sided bar cannot invent a dump into Qmax.
        if pos > 0.0:
            _process_side("sell", asks, float(high[i]), touched="high")
            _process_side("buy", bids, float(low[i]), touched="low")
        else:
            _process_side("buy", bids, float(low[i]), touched="low")
            _process_side("sell", asks, float(high[i]), touched="high")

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
    n_trade = max(0, n - start)
    if n >= 2:
        hours = max(1e-9, (int(ts[-1]) - int(ts[start])) / 3_600_000.0)

    return GridResult(
        name=params.name,
        n_fills=int(n_fills),
        n_bars=int(n_trade),
        hours=float(hours),
        fee_on_equity_usd=float(fee_on),
        fees_usd=float(fees),
        inventory_mtm_usd=float(inv_mtm),
        leftover_pos=float(pos),
        max_abs_pos=float(max_abs_pos),
        max_drawdown_usd=float(max_dd),
        mean_step_usd=float(np.mean(steps)) if steps else float("nan"),
        mean_atr=float(np.mean(atrs)) if atrs else float("nan"),
        fills_per_hour=float(n_fills / hours) if hours > 0 else 0.0,
        time_at_hard_frac=float(n_bars_at_hard / max(1, n_trade)),
        n_bars_at_hard=int(n_bars_at_hard),
        params=asdict(params),
        equity=equity,
        ts_ms=eq_ts,
        position=pos_path,
    )


def named_grid_arms() -> list[GridParams]:
    """Locked bakeoff set. Baselines reuse the prior single-band loop."""
    return [
        GridParams(name="join_1", mid_mode="mid_join", legacy_single=True, k_atr=0.0),
        GridParams(name="hma_k15", mid_mode="hma", legacy_single=True, k_atr=1.5),
        GridParams(
            name="grid_n3_s1",
            mid_mode="hma",
            n_levels=3,
            step_atr=1.0,
            size_mode="equal",
            inventory_model=True,
            no_chase=True,
        ),
        GridParams(
            name="grid_n3_s05",
            mid_mode="hma",
            n_levels=3,
            step_atr=0.5,
            size_mode="equal",
            inventory_model=True,
            no_chase=True,
        ),
        GridParams(
            name="grid_n3_s15",
            mid_mode="hma",
            n_levels=3,
            step_atr=1.5,
            size_mode="equal",
            inventory_model=True,
            no_chase=True,
        ),
        GridParams(
            name="grid_n5_s1",
            mid_mode="hma",
            n_levels=5,
            step_atr=1.0,
            size_mode="equal",
            inventory_model=True,
            no_chase=True,
        ),
        GridParams(
            name="grid_n3_s1_noinv",
            mid_mode="hma",
            n_levels=3,
            step_atr=1.0,
            size_mode="equal",
            inventory_model=False,
            no_chase=False,
        ),
        GridParams(
            name="grid_n3_s1_invdist",
            mid_mode="hma",
            n_levels=3,
            step_atr=1.0,
            size_mode="invdist",
            inventory_model=True,
            no_chase=True,
        ),
    ]


def robustness_arms() -> list[GridParams]:
    """Cheap extra: same grid on blend fair (not a promote arm)."""
    return [
        GridParams(
            name="grid_n3_s1_blend",
            mid_mode="blend",
            n_levels=3,
            step_atr=1.0,
            size_mode="equal",
            inventory_model=True,
            no_chase=True,
        ),
    ]


def promote_grid_arm(
    arm: GridResult,
    join: GridResult,
    hma: GridResult,
    *,
    pin_frac: float = 0.25,
) -> dict[str, Any]:
    """PASS vs join_1 *and* hma_k15 on fee-on; DD ≤ 1.5× join; not hard-pinned."""
    eq_join = arm.fee_on_equity_usd > join.fee_on_equity_usd + 1e-9
    eq_hma = arm.fee_on_equity_usd > hma.fee_on_equity_usd + 1e-9
    dd_cap = 1.5 * max(1e-12, join.max_drawdown_usd)
    dd_ok = arm.max_drawdown_usd <= dd_cap + 1e-12
    qmax = float((arm.params or {}).get("max_position_coin") or QMAX_COIN)
    leftover_on_rail = abs(arm.leftover_pos) >= qmax - 1e-6
    # Ending a rally tape on Qmax is the prior dump, even if time-at-rail is short.
    hard_pinned = leftover_on_rail or arm.time_at_hard_frac >= pin_frac
    passed = bool(eq_join and eq_hma and dd_ok and not hard_pinned)
    return {
        "equity_beats_join": eq_join,
        "equity_beats_hma": eq_hma,
        "dd_ok": dd_ok,
        "dd_cap": dd_cap,
        "hard_pinned": hard_pinned,
        "leftover_on_rail": leftover_on_rail,
        "pass": passed,
    }


def pick_best_grid(
    rows: Sequence[GridResult],
    join: GridResult,
    hma: GridResult,
) -> dict[str, Any]:
    skip = {join.name, hma.name}
    scored = [(r, promote_grid_arm(r, join, hma)) for r in rows if r.name not in skip]
    passing = [x for x in scored if x[1]["pass"]]
    pool = passing if passing else scored
    pool.sort(key=lambda x: x[0].fee_on_equity_usd, reverse=True)
    if not pool:
        return {"name": None, "pass": False, "reason": "no arms"}
    best, gate = pool[0]
    if gate["pass"]:
        reason = "fee-on beats join_1 and hma_k15; DD ≤ 1.5× join; not hard-pinned"
    elif gate["hard_pinned"]:
        reason = "best fee-on among grids but leftover sat on Qmax through the rally"
    elif not (gate["equity_beats_join"] and gate["equity_beats_hma"]):
        reason = "best fee-on among grids; did not beat both single-level baselines"
    else:
        reason = "best fee-on among grids; DD or pin gate failed"
    return {
        "name": best.name,
        "pass": gate["pass"],
        "reason": reason,
        "gates": gate,
        "result": best.to_dict(),
    }
