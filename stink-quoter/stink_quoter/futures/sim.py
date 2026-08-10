"""Futures stink-quote backtester: long / short / both (max 1 net).

Fill model (default: optimistic — same as spot research)
--------------------------------------------------------
- Long: bar low ≤ buy limit → fill at limit
- Short: bar high ≥ sell limit → fill at limit
No L2 / queue. Same-bar arm+fill; maker entry fee.

``fill_profile="live_like"`` tightens the gap to live (see ``FillProfile``):
arm delay, post-only reject at place, taker fee when traded through.

``fill_profile="calibrated"`` is mid-harshness: post-only + probabilistic
maker-on-touch / taker-on-cross (not blunt taker on every 1m wick through).

Costs: maker entry + taker exit (default) + hourly funding on open inventory.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Sequence

import numpy as np

from stink_quoter.strategy.exit_logic import ExitBook, evaluate_exit_with_fill, init_exit_book
from stink_quoter.strategy.multipair import scaled_profile_bin_size, scaled_volume_v
from stink_quoter.strategy.sizing import compute_size, open_book_risk_usd, position_risk_usd
from stink_quoter.strategy.sim import (
    DenseBars,
    _compute_features,
    _minutes_to_bars,
    _roll_sum,
    fill_touches,
    rung_armed,
)
from stink_quoter.strategy.stink import StinkParams
from stink_quoter.strategy.bars import build_tick_bars, build_volume_bars
from stink_quoter.strategy.profile import compute_profile_limits
from stink_quoter.data import load_trades

from .data import FundingSeries, overlay_spot_flow
from .exit_short import evaluate_short_exit, init_short_exit_book
from .fees import FuturesCostModel, accrue_funding_over_hold, default_cost_model, liquidation_price
from .markets import PF_TO_SPOT
from .profile_short import compute_short_profile_limits, rolling_min_low

SideMode = Literal["long_only", "short_only", "both"]
FillProfileName = Literal["optimistic", "live_like", "calibrated"]

# Priors when live fill N < MIN_FILLS_FOR_FIT (see research/calibrate_futures_fills.py).
CALIBRATED_MAKER_TOUCH_P_PRIOR = 0.7
CALIBRATED_TAKER_CROSS_P_PRIOR = 1.0
MIN_FILLS_FOR_FIT = 30


@dataclass(frozen=True, slots=True)
class FillProfile:
    """Entry fill realism knobs for ``run_futures_backtest``.

    Default ``optimistic`` matches historical research notebooks.
    ``live_like`` proxies poll/place lag + post-only + blunt taker-on-cross.
    ``calibrated`` uses probabilistic maker-on-touch / taker-on-cross instead
    of charging taker on every OHLC trade-through.
    """

    name: str = "optimistic"
    arm_delay_bars: int = 0
    post_only_reject: bool = False
    taker_cross_fill: bool = False
    # Probabilistic path (used when taker_cross_fill is False):
    #   P(fill as maker | touch) = maker_touch_p
    #   else if traded through: P(fill as taker) = taker_cross_p
    #   else: no fill
    maker_touch_p: float = 1.0
    taker_cross_p: float = 1.0


OPTIMISTIC_FILL = FillProfile(name="optimistic")
LIVE_LIKE_FILL = FillProfile(
    name="live_like",
    arm_delay_bars=1,
    post_only_reject=True,
    taker_cross_fill=True,
)
CALIBRATED_FILL = FillProfile(
    name="calibrated",
    arm_delay_bars=0,
    post_only_reject=True,
    taker_cross_fill=False,
    maker_touch_p=CALIBRATED_MAKER_TOUCH_P_PRIOR,
    taker_cross_p=CALIBRATED_TAKER_CROSS_P_PRIOR,
)
FILL_PROFILES: dict[str, FillProfile] = {
    "optimistic": OPTIMISTIC_FILL,
    "live_like": LIVE_LIKE_FILL,
    "calibrated": CALIBRATED_FILL,
}


def resolve_fill_profile(
    profile: str | FillProfile | None = None,
    *,
    arm_delay_bars: int | None = None,
    post_only_reject: bool | None = None,
    taker_cross_fill: bool | None = None,
    maker_touch_p: float | None = None,
    taker_cross_p: float | None = None,
) -> FillProfile:
    """Resolve a named fill profile with optional knob overrides.

    Notebook / CLI helper::

        run_futures_backtest(states, params, fill_profile=\"live_like\")
        # or
        fp = resolve_fill_profile(\"calibrated\", maker_touch_p=0.5)
        run_futures_backtest(states, params, fill_profile=fp)
    """
    if profile is None or profile == "":
        base = OPTIMISTIC_FILL
    elif isinstance(profile, FillProfile):
        base = profile
    else:
        key = str(profile).lower().strip()
        if key not in FILL_PROFILES:
            known = ", ".join(sorted(FILL_PROFILES))
            raise ValueError(f"unknown fill_profile={profile!r}; expected one of: {known}")
        base = FILL_PROFILES[key]
    updates: dict[str, Any] = {}
    if arm_delay_bars is not None:
        updates["arm_delay_bars"] = int(max(0, arm_delay_bars))
    if post_only_reject is not None:
        updates["post_only_reject"] = bool(post_only_reject)
    if taker_cross_fill is not None:
        updates["taker_cross_fill"] = bool(taker_cross_fill)
    if maker_touch_p is not None:
        updates["maker_touch_p"] = float(np.clip(float(maker_touch_p), 0.0, 1.0))
    if taker_cross_p is not None:
        updates["taker_cross_p"] = float(np.clip(float(taker_cross_p), 0.0, 1.0))
    return replace(base, **updates) if updates else base


def fill_profile_kwargs(profile: str | FillProfile | None = "live_like") -> dict[str, Any]:
    """Kwargs to splat into ``run_futures_backtest`` for a named profile."""
    return {"fill_profile": resolve_fill_profile(profile)}


def limit_crosses_mid(side: str, limit: float, mid: float) -> bool:
    """True if a post-only limit would be marketable through ``mid``."""
    if not (np.isfinite(limit) and np.isfinite(mid) and mid > 0):
        return True
    if side == "long":
        return float(limit) >= float(mid)
    return float(limit) <= float(mid)


def traded_through_limit(side: str, bars: DenseBars, i: int, limit: float) -> bool:
    """True if bar ``i`` trades *through* the resting limit (not just touches)."""
    if side == "long":
        return float(bars.low[i]) < float(limit)
    return float(bars.high[i]) > float(limit)


def decide_touch_entry_fill(
    fp: FillProfile,
    *,
    touched: bool,
    crossed: bool,
    rng: np.random.Generator | None = None,
) -> tuple[bool, bool]:
    """Decide whether a touch becomes an entry and whether it is taker.

    Returns ``(filled, entry_is_taker)``.

    - ``taker_cross_fill=True`` (live_like): always fill on touch; taker if crossed.
    - else (optimistic / calibrated): fill as maker with ``maker_touch_p``;
      if that misses and the bar traded through, fill as taker with ``taker_cross_p``;
      else no fill.
    """
    if not touched:
        return False, False
    if fp.taker_cross_fill:
        return True, bool(crossed)

    p_maker = float(np.clip(fp.maker_touch_p, 0.0, 1.0))
    if p_maker >= 1.0 - 1e-15:
        return True, False
    if p_maker > 0.0:
        if rng is None:
            raise ValueError(
                "rng required for probabilistic maker_touch_p "
                f"(maker_touch_p={p_maker})"
            )
        if float(rng.random()) < p_maker:
            return True, False

    if not crossed:
        return False, False
    p_taker = float(np.clip(fp.taker_cross_p, 0.0, 1.0))
    if p_taker <= 0.0:
        return False, False
    if p_taker >= 1.0 - 1e-15:
        return True, True
    if rng is None:
        raise ValueError(
            "rng required for probabilistic taker_cross_p "
            f"(taker_cross_p={p_taker})"
        )
    if float(rng.random()) < p_taker:
        return True, True
    return False, False


def fill_profile_needs_rng(fp: FillProfile) -> bool:
    """True when entry decisions draw random numbers under ``fp``."""
    if fp.taker_cross_fill:
        return False
    p_m = float(np.clip(fp.maker_touch_p, 0.0, 1.0))
    p_t = float(np.clip(fp.taker_cross_p, 0.0, 1.0))
    return (0.0 < p_m < 1.0 - 1e-15) or (0.0 < p_t < 1.0 - 1e-15)


@dataclass(slots=True)
class FutPosition:
    pair: str
    side: str  # "long" | "short"
    fill_i: int
    fill_ts: int
    fill_px: float
    size: float
    depth: float
    exit_ts: int
    exit_i: int = -1
    exit_px: float = float("nan")
    exit_reason: str = ""
    pnl_usd: float = 0.0
    pnl_bps: float = 0.0
    funding_usd: float = 0.0
    fees_usd: float = 0.0
    exit_book: ExitBook | None = None
    orig_size: float = 0.0
    entry_id: int = 0
    liq_px: float = float("nan")
    hit_liq: bool = False
    entry_is_taker: bool = False


@dataclass(slots=True)
class _RestingArm:
    """Unfilled multipair entry quote occupying the single slot (churn model)."""

    pair: str
    side: str
    limit: float
    depth: float
    mid: float
    ref: float
    arm_i: int  # shared-timeline index when armed / last cross-symbol rearm
    arm_bar_j: int  # pair-local bar at arm


@dataclass(slots=True)
class FutPairState:
    pair: str
    bars: DenseBars
    feat_long: Any
    feat_short: Any
    long_limits: np.ndarray | None
    short_limits: np.ndarray | None
    ts_index: dict[int, int]
    funding: FundingSeries
    ref_low: np.ndarray


@dataclass(slots=True)
class FuturesResult:
    mode: str
    params: StinkParams
    costs: FuturesCostModel
    pairs: list[str]
    fills: int
    wins: int
    losses: int
    win_rate: float
    net_pnl_usd: float
    trade_pnl_usd: float  # before funding
    funding_usd: float
    fees_usd: float
    avg_pnl_bps: float
    sharpe_like: float
    max_dd_usd: float
    avg_hold_m: float
    avg_notional: float
    long_fills: int
    short_fills: int
    liq_hits: int
    per_pair: dict[str, dict[str, float | int]]
    positions: list[FutPosition] = field(default_factory=list)
    equity_usd: np.ndarray = field(default_factory=lambda: np.empty(0))
    equity_ts: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    notes: str = ""
    leverage: float = 1.0

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "pairs": list(self.pairs),
            "fills": self.fills,
            "long_fills": self.long_fills,
            "short_fills": self.short_fills,
            "win_rate": self.win_rate,
            "net_pnl_usd": self.net_pnl_usd,
            "trade_pnl_usd": self.trade_pnl_usd,
            "funding_usd": self.funding_usd,
            "fees_usd": self.fees_usd,
            "avg_pnl_bps": self.avg_pnl_bps,
            "sharpe_like": self.sharpe_like,
            "max_dd_usd": self.max_dd_usd,
            "avg_hold_m": self.avg_hold_m,
            "avg_notional": self.avg_notional,
            "liq_hits": self.liq_hits,
            "leverage": self.leverage,
            "per_pair": self.per_pair,
            "notes": self.notes,
        }


@dataclass(slots=True)
class _ShortFeat:
    ref_low: np.ndarray
    rv: np.ndarray
    rv_thr: float
    buy_share5: np.ndarray
    buy_ratio: np.ndarray
    hours: np.ndarray
    flow_vol5: np.ndarray  # sell+buy aggressor vol over ~5m


def _compute_short_features(bars: DenseBars, p: StinkParams) -> _ShortFeat:
    n = len(bars)
    bm = max(1, int(bars.bar_minutes))
    lookback = _minutes_to_bars(p.lookback_w, bm)
    from stink_quoter.strategy.sim import _rv60

    rv_w = _minutes_to_bars(p.rv_window, bm)
    sell_w = _minutes_to_bars(5, bm)
    base_w = _minutes_to_bars(60, bm)
    ref = rolling_min_low(bars.low, lookback)
    rv = _rv60(bars.close, rv_w)
    finite = rv[np.isfinite(rv)]
    rv_thr = float(np.quantile(finite, p.rv_quantile)) if finite.size else np.inf
    buy5 = _roll_sum(bars.buy_vol, sell_w)
    tot5 = _roll_sum(bars.sell_vol + bars.buy_vol, sell_w)
    buy_share5 = np.divide(buy5, tot5, out=np.zeros(n), where=(tot5 > 0) & np.isfinite(tot5))
    base60 = _roll_sum(bars.buy_vol, base_w) / float(base_w) * float(sell_w)
    buy_ratio = np.divide(buy5, base60, out=np.zeros(n), where=(base60 > 0) & np.isfinite(base60))
    hours = ((bars.ts % 86400) // 3600).astype(np.int64)
    return _ShortFeat(
        ref_low=ref,
        rv=rv,
        rv_thr=rv_thr,
        buy_share5=buy_share5,
        buy_ratio=buy_ratio,
        hours=hours,
        flow_vol5=np.nan_to_num(tot5, nan=0.0),
    )


def buy_flow_ok(i: int, feat: _ShortFeat, p: StinkParams) -> bool:
    from stink_quoter.strategy.sim import flow_alive_ok

    if not flow_alive_ok(i, feat, p):
        return False
    if not p.sell_flow_arm:  # reuse flag as "flow arm"
        return True
    return bool(
        feat.buy_share5[i] >= p.sell_share_5m_min or feat.buy_ratio[i] >= p.sell_vol_ratio_min
    )


def rally_ok(i: int, close: float, feat: _ShortFeat, p: StinkParams) -> bool:
    if p.min_dd_to_arm <= 0:
        return True
    ref = feat.ref_low[i]
    if not np.isfinite(ref) or ref <= 0:
        return False
    return bool((close - ref) / ref >= p.min_dd_to_arm)


def short_armed(i: int, feat: _ShortFeat, p: StinkParams, *, close: float) -> bool:
    from stink_quoter.strategy.sim import flow_alive_ok

    if p.vol_gate:
        v = feat.rv[i]
        if not (np.isfinite(v) and v >= feat.rv_thr):
            return False
    if not rally_ok(i, close, feat, p):
        return False
    if not flow_alive_ok(i, feat, p):
        return False
    if p.sell_flow_arm and not buy_flow_ok(i, feat, p):
        return False
    return True


def fill_short_touches(bars: DenseBars, i: int, limit: float, *, fill_mode: str = "bar_low") -> bool:
    mode = fill_mode.lower().strip()
    if not (np.isfinite(limit) and float(bars.high[i]) >= float(limit)):
        return False
    if mode == "bar_low":  # name kept; means "optimistic touch"
        return True
    if mode == "close_le_limit":
        return float(bars.close[i]) >= float(limit)
    # buy aggression for shorts
    return float(bars.buy_vol[i]) > float(bars.sell_vol[i])


def prepare_fut_pair(
    symbol: str,
    bars: DenseBars,
    funding: FundingSeries,
    params: StinkParams,
    *,
    spot_pair: str | None = None,
    start: str | int = "2026-01-01",
    end: str | int = "2026-04-01",
    btc_mid: float | None = None,
) -> FutPairState:
    """Build long/short profile limits; info bars from spot trades when available."""
    p = params
    feat_long = _compute_features(bars, p)
    feat_short = _compute_short_features(bars, p)
    ref_low = feat_short.ref_low

    long_limits = short_limits = None
    spot = spot_pair or PF_TO_SPOT.get(symbol)
    mid = float(np.nanmedian(bars.close)) if len(bars) else 1.0
    bmid = float(btc_mid) if btc_mid is not None else mid
    if p.placement_mode.lower().strip() not in ("fixed_depth", "fixed"):
        info = None
        if spot:
            tr = load_trades(spot, start=start, end=end, source="local", limit=None)
            # Ensure flow already on bars; rebuild if empty
            if float(bars.sell_vol.sum() + bars.buy_vol.sum()) <= 0 and len(tr):
                bars = overlay_spot_flow(bars, tr)
                feat_long = _compute_features(bars, p)
                feat_short = _compute_short_features(bars, p)
                ref_low = feat_short.ref_low
            kind = p.info_bar_kind.lower().strip()
            if kind == "volume":
                v = scaled_volume_v(pair_mid=mid, btc_mid=bmid, base_v=float(p.volume_v))
                info = build_volume_bars(tr, v)
            else:
                info = build_tick_bars(tr, int(p.tick_n))
        if info is not None and len(info):
            bin_sz = scaled_profile_bin_size(
                pair_mid=mid, btc_mid=bmid, base_bin=float(p.profile_bin_size)
            )
            long_limits = compute_profile_limits(
                info,
                bars.ts,
                bars.close,
                feat_long.ref_high,
                mode=p.placement_mode,
                lookback_bars=int(p.profile_lookback_bars),
                bin_size=bin_sz,
                bin_mode=p.profile_bin_mode,
                min_depth=float(p.profile_min_depth),
                max_depth=float(p.profile_max_depth),
            )
            short_limits = compute_short_profile_limits(
                info,
                bars.ts,
                bars.close,
                ref_low,
                mode=p.placement_mode,
                lookback_bars=int(p.profile_lookback_bars),
                bin_size=bin_sz,
                bin_mode=p.profile_bin_mode,
                min_depth=float(p.profile_min_depth),
                max_depth=float(p.profile_max_depth),
            )

    ts_index = {int(t): i for i, t in enumerate(bars.ts.tolist())}
    return FutPairState(
        pair=symbol,
        bars=bars,
        feat_long=feat_long,
        feat_short=feat_short,
        long_limits=long_limits,
        short_limits=short_limits,
        ts_index=ts_index,
        funding=funding,
        ref_low=ref_low,
    )


def run_futures_backtest(
    pair_states: Sequence[FutPairState],
    params: StinkParams,
    *,
    mode: SideMode = "long_only",
    costs: FuturesCostModel | None = None,
    max_positions_global: int = 1,
    fill_mode: str = "bar_low",
    leverage: float = 1.0,
    maintenance_margin: float = 0.005,
    rng: np.random.Generator | None = None,
    touch_fill_prob: float = 1.0,
    adverse_entry_bps: float = 0.0,
    fill_profile: str | FillProfile | None = None,
    arm_delay_bars: int | None = None,
    post_only_reject: bool | None = None,
    taker_cross_fill: bool | None = None,
    maker_touch_p: float | None = None,
    taker_cross_p: float | None = None,
    min_rest_bars: int = 0,
    depth_improve_bps: float = 0.0,
    rearm_only_on_bar_close: bool = False,
    model_resting_arms: bool | None = None,
) -> FuturesResult:
    """Shared-timeline multipair futures stink sim.

    ``fill_profile`` defaults to optimistic (same-bar arm+fill, maker entry).
    Pass ``fill_profile=\"live_like\"`` / ``\"calibrated\"`` or override knobs.

    Churn knobs (multipair slot steal / cancel-replace):
    - ``min_rest_bars``: bars a resting unfilled arm must sit before another
      symbol/side can steal the slot.
    - ``depth_improve_bps``: required depth improvement (bps of dislocation
      fraction) to steal after ``min_rest_bars``.
    - ``rearm_only_on_bar_close``: reserved for live parity; bar sim already
      decides once per bar (no-op here).
    - ``model_resting_arms``: when None, auto-enabled if min_rest or
      depth_improve > 0. When False, legacy fill-first path (baseline).
    """
    p = params
    p.validate()
    costs = costs or default_cost_model()
    fp = resolve_fill_profile(
        fill_profile,
        arm_delay_bars=arm_delay_bars,
        post_only_reject=post_only_reject,
        taker_cross_fill=taker_cross_fill,
        maker_touch_p=maker_touch_p,
        taker_cross_p=taker_cross_p,
    )
    delay = int(max(0, fp.arm_delay_bars))
    min_rest = int(max(0, min_rest_bars))
    depth_improve = float(max(0.0, depth_improve_bps))
    depth_improve_frac = depth_improve / 1e4
    # Bar sim is already once-per-bar; flag kept for live-engine parity later.
    _ = bool(rearm_only_on_bar_close)
    if model_resting_arms is None:
        use_resting = min_rest > 0 or depth_improve > 0.0
    else:
        use_resting = bool(model_resting_arms)
    states = list(pair_states)
    mode_l = mode.lower().strip()
    if mode_l not in ("long_only", "short_only", "both"):
        raise ValueError(mode)
    if not states:
        return FuturesResult(
            mode=mode_l,
            params=p,
            costs=costs,
            pairs=[],
            fills=0,
            wins=0,
            losses=0,
            win_rate=0.0,
            net_pnl_usd=0.0,
            trade_pnl_usd=0.0,
            funding_usd=0.0,
            fees_usd=0.0,
            avg_pnl_bps=0.0,
            sharpe_like=0.0,
            max_dd_usd=0.0,
            avg_hold_m=0.0,
            avg_notional=0.0,
            long_fills=0,
            short_fills=0,
            liq_hits=0,
            per_pair={},
            notes="no pairs",
            leverage=leverage,
        )

    ts_set: set[int] = set()
    for st in states:
        ts_set.update(int(t) for t in st.bars.ts.tolist())
    shared_ts = np.asarray(sorted(ts_set), dtype=np.int64)
    n = len(shared_ts)
    bm = max(1, int(states[0].bars.bar_minutes))
    warmup_bars = _minutes_to_bars(p.warmup_m, bm)
    exit_secs = int(p.exit_horizon_m) * 60
    use_profile = p.placement_mode.lower().strip() not in ("fixed_depth", "fixed")
    depths = np.asarray(p.depths, dtype=np.float64)
    size_frac = np.asarray(p.size_fractions, dtype=np.float64)
    maker_entry_fee = costs.entry_fee_frac()
    taker_entry_fee = float(costs.taker_bps) * 1e-4
    exit_fee = costs.exit_fee_frac()
    fill_p = float(np.clip(touch_fill_prob, 0.0, 1.0))
    adv_bps = float(max(0.0, adverse_entry_bps))
    if rng is None and (
        fill_p < 1.0 - 1e-15 or adv_bps > 0.0 or fill_profile_needs_rng(fp)
    ):
        rng = np.random.default_rng(0)

    open_pos: list[FutPosition] = []
    closed: list[FutPosition] = []
    equity = np.zeros(n, dtype=np.float64)
    realized = 0.0
    next_entry_id = 1
    resting: _RestingArm | None = None
    n_rearms = 0
    n_arm_cancels = 0

    def _touched(ok: bool) -> bool:
        if not ok:
            return False
        if fill_p >= 1.0 - 1e-15 or rng is None:
            return True
        return bool(rng.random() < fill_p)

    def _entry_px(side: str, limit: float) -> float:
        if adv_bps <= 0.0:
            return float(limit)
        # Adverse: long pays up, short sells down vs resting limit
        if side == "long":
            return float(limit) * (1.0 + adv_bps / 1e4)
        return float(limit) * (1.0 - adv_bps / 1e4)

    def _realize(
        pos: FutPosition,
        *,
        j: int,
        exit_ts: int,
        px: float,
        size: float,
        reason: str,
        hit_liq: bool = False,
    ) -> FutPosition:
        notional_in = pos.fill_px * size
        notional_out = px * size
        e_fee = taker_entry_fee if pos.entry_is_taker else maker_entry_fee
        fees = e_fee * notional_in + exit_fee * notional_out
        if pos.side == "long":
            gross = (px - pos.fill_px) * size
        else:
            gross = (pos.fill_px - px) * size
        # Funding over full original hold for this slice (approx proportional)
        st = next(s for s in states if s.pair == pos.pair)
        fund = accrue_funding_over_hold(
            side=pos.side,
            size=size,
            fill_ts=pos.fill_ts,
            exit_ts=exit_ts,
            funding_ts=st.funding.ts,
            relative_rates=st.funding.relative_rate,
            default_mark=float(pos.fill_px),
        )
        # Scale entry fee portion already conceptually on full entry; for slices
        # we charge entry_fee * slice notional (approx).
        pnl = gross - fees + fund
        return FutPosition(
            pair=pos.pair,
            side=pos.side,
            fill_i=pos.fill_i,
            fill_ts=pos.fill_ts,
            fill_px=pos.fill_px,
            size=float(size),
            depth=pos.depth,
            exit_ts=int(exit_ts),
            exit_i=j,
            exit_px=float(px),
            exit_reason=reason,
            pnl_usd=float(pnl),
            pnl_bps=float(pnl / max(notional_in, 1e-12) * 1e4),
            funding_usd=float(fund),
            fees_usd=float(fees),
            orig_size=pos.orig_size or pos.size,
            entry_id=pos.entry_id,
            liq_px=pos.liq_px,
            hit_liq=hit_liq,
            entry_is_taker=pos.entry_is_taker,
        )

    for i, ts in enumerate(shared_ts):
        tsi = int(ts)

        # --- exits + liquidation stress ---
        still: list[FutPosition] = []
        for pos in open_pos:
            st = next(s for s in states if s.pair == pos.pair)
            j = st.ts_index.get(tsi)
            if j is None:
                still.append(pos)
                continue
            hi = float(st.bars.high[j])
            lo = float(st.bars.low[j])
            cl = float(st.bars.close[j])
            # Liq check (stress at configured leverage)
            if np.isfinite(pos.liq_px):
                if pos.side == "long" and lo <= pos.liq_px:
                    lot = _realize(
                        pos, j=j, exit_ts=tsi, px=float(pos.liq_px), size=float(pos.size),
                        reason="liq", hit_liq=True,
                    )
                    realized += lot.pnl_usd
                    closed.append(lot)
                    continue
                if pos.side == "short" and hi >= pos.liq_px:
                    lot = _realize(
                        pos, j=j, exit_ts=tsi, px=float(pos.liq_px), size=float(pos.size),
                        reason="liq", hit_liq=True,
                    )
                    realized += lot.pnl_usd
                    closed.append(lot)
                    continue

            book = pos.exit_book
            assert book is not None
            if pos.side == "long":
                slices = evaluate_exit_with_fill(
                    p, book, fill_px=pos.fill_px, high=hi, low=lo, close=cl,
                    timed_out=(tsi >= pos.exit_ts),
                )
            else:
                slices = evaluate_short_exit(
                    p, book, fill_px=pos.fill_px, high=hi, low=lo, close=cl,
                    timed_out=(tsi >= pos.exit_ts),
                )
            pos.exit_book = book
            remaining = float(pos.size)
            for slc in slices:
                qty = remaining * float(slc.size_frac)
                if qty <= 0:
                    continue
                lot = _realize(pos, j=j, exit_ts=tsi, px=float(slc.px), size=qty, reason=slc.reason)
                realized += lot.pnl_usd
                closed.append(lot)
                remaining -= qty
            pos.size = remaining
            if remaining > 1e-16:
                still.append(pos)
        open_pos = still

        # --- entries ---
        # Decide/arm at bar jd = j - arm_delay_bars; fill check on bar j.
        # Optimistic (delay=0): same-bar arm+fill. live_like: place lag + post-only.
        # Churn path: rest unfilled arms and require min_rest / depth_improve to steal.
        # Arm candidate: (depth, side, st, j_fill, limit, mid_decide, ref)
        ArmCand = tuple[float, str, FutPairState, int, float, float, float]

        def _collect_arm_cands() -> list[ArmCand]:
            out: list[ArmCand] = []
            for st in states:
                j = st.ts_index.get(tsi)
                if j is None or j < warmup_bars:
                    continue
                jd = j - delay
                if jd < warmup_bars:
                    continue
                mid_d = float(st.bars.close[jd])
                if mode_l in ("long_only", "both"):
                    ref = st.feat_long.ref_high[jd]
                    if np.isfinite(ref) and ref > 0:
                        ok = rung_armed(jd, 0, 1, st.feat_long, p, close=mid_d)
                        if ok:
                            if use_profile and st.long_limits is not None:
                                limit = float(st.long_limits[jd])
                            else:
                                limit = float(ref * (1.0 - float(depths[0])))
                            if np.isfinite(limit) and not (
                                fp.post_only_reject
                                and limit_crosses_mid("long", limit, mid_d)
                            ):
                                depth = float((ref - limit) / ref)
                                out.append(
                                    (depth, "long", st, j, limit, mid_d, float(ref))
                                )
                if mode_l in ("short_only", "both"):
                    ref_l = st.feat_short.ref_low[jd]
                    if np.isfinite(ref_l) and ref_l > 0:
                        if short_armed(jd, st.feat_short, p, close=mid_d):
                            if use_profile and st.short_limits is not None:
                                limit = float(st.short_limits[jd])
                            else:
                                limit = float(ref_l * (1.0 + float(depths[0])))
                            if np.isfinite(limit) and not (
                                fp.post_only_reject
                                and limit_crosses_mid("short", limit, mid_d)
                            ):
                                depth = float((limit - ref_l) / ref_l)
                                out.append(
                                    (
                                        depth,
                                        "short",
                                        st,
                                        j,
                                        limit,
                                        mid_d,
                                        float(ref_l),
                                    )
                                )
            out.sort(key=lambda c: (-c[0], 0 if c[1] == "long" else 1, c[2].pair))
            return out

        def _try_fill_quote(
            side: str, st: FutPairState, j: int, limit: float
        ) -> tuple[bool, bool]:
            if side == "long":
                touched = _touched(
                    fill_touches(st.bars, j, limit, fill_mode=fill_mode)
                )
            else:
                touched = _touched(
                    fill_short_touches(st.bars, j, limit, fill_mode=fill_mode)
                )
            crossed = traded_through_limit(side, st.bars, j, limit)
            return decide_touch_entry_fill(
                fp, touched=touched, crossed=crossed, rng=rng
            )

        def _open_from(
            *,
            depth: float,
            side: str,
            st: FutPairState,
            j: int,
            limit: float,
            mid: float,
            ref: float,
            entry_is_taker: bool,
        ) -> bool:
            nonlocal next_entry_id
            if len(open_pos) >= max_positions_global:
                return False
            fill_px = _entry_px(side, float(limit))
            rv_i = (
                float(st.feat_long.rv[j])
                if np.isfinite(st.feat_long.rv[j])
                else float("nan")
            )
            open_risk = open_book_risk_usd(
                [(pos.size, pos.fill_px) for pos in open_pos], p
            )
            dec = compute_size(
                p,
                limit_px=fill_px,
                mid_px=mid,
                depth=depth,
                size_fraction=float(size_frac[0]),
                hour=int(st.feat_long.hours[j]),
                rv=rv_i,
                rv_thr=float(st.feat_long.rv_thr),
                n_open=len(open_pos),
                open_risk_usd=open_risk,
            )
            if dec.size <= 0:
                return False
            if side == "long":
                book = init_exit_book(p, fill_px=fill_px, ref_high=float(ref))
            else:
                book = init_short_exit_book(p, fill_px=fill_px, ref_low=float(ref))
            liq = liquidation_price(
                side=side,
                entry_px=fill_px,
                leverage=float(leverage),
                maintenance_margin=maintenance_margin,
            )
            # Optional longer timeout when entry was maker (research / Phase 5).
            if (
                (not entry_is_taker)
                and p.exit_horizon_maker_m is not None
                and int(p.exit_horizon_maker_m) > 0
            ):
                pos_exit_secs = int(p.exit_horizon_maker_m) * 60
            else:
                pos_exit_secs = exit_secs
            open_pos.append(
                FutPosition(
                    pair=st.pair,
                    side=side,
                    fill_i=j,
                    fill_ts=tsi,
                    fill_px=fill_px,
                    size=dec.size,
                    depth=depth,
                    exit_ts=tsi + pos_exit_secs,
                    exit_book=book,
                    orig_size=dec.size,
                    entry_id=next_entry_id,
                    liq_px=liq,
                    entry_is_taker=entry_is_taker,
                )
            )
            next_entry_id += 1
            return True

        if len(open_pos) >= max_positions_global:
            resting = None  # inventory occupies the slot
        elif use_resting:
            # 1) Try fill resting quote first.
            if resting is not None:
                st_r = next((s for s in states if s.pair == resting.pair), None)
                j_r = st_r.ts_index.get(tsi) if st_r is not None else None
                if st_r is not None and j_r is not None:
                    filled, as_taker = _try_fill_quote(
                        resting.side, st_r, j_r, resting.limit
                    )
                    if filled:
                        _open_from(
                            depth=resting.depth,
                            side=resting.side,
                            st=st_r,
                            j=j_r,
                            limit=resting.limit,
                            mid=resting.mid,
                            ref=resting.ref,
                            entry_is_taker=as_taker,
                        )
                        resting = None

            # 2) Amend / steal / cancel while slot free and still flat.
            if resting is not None and len(open_pos) < max_positions_global:
                cands = _collect_arm_cands()
                age = i - int(resting.arm_i)
                same = next(
                    (
                        c
                        for c in cands
                        if c[2].pair == resting.pair and c[1] == resting.side
                    ),
                    None,
                )
                best = cands[0] if cands else None
                # Steal when a different symbol/side ranks ahead after min_rest.
                # depth_improve_bps=0 allows equal-depth flip (shared fixed depth);
                # >0 requires that many bps of extra dislocation.
                can_steal = (
                    best is not None
                    and (best[2].pair != resting.pair or best[1] != resting.side)
                    and age >= min_rest
                    and float(best[0]) + 1e-15
                    >= float(resting.depth) + depth_improve_frac
                )
                if can_steal:
                    assert best is not None
                    n_rearms += 1
                    d, side, st_c, j_c, lim, mid_c, ref_c = best
                    resting = _RestingArm(
                        pair=st_c.pair,
                        side=side,
                        limit=lim,
                        depth=d,
                        mid=mid_c,
                        ref=ref_c,
                        arm_i=i,
                        arm_bar_j=j_c,
                    )
                elif same is not None:
                    # Same pair/side: amend limit (not a cross-symbol rearm).
                    d, side, st_c, j_c, lim, mid_c, ref_c = same
                    resting = _RestingArm(
                        pair=st_c.pair,
                        side=side,
                        limit=lim,
                        depth=d,
                        mid=mid_c,
                        ref=ref_c,
                        arm_i=resting.arm_i,
                        arm_bar_j=j_c,
                    )
                elif age >= min_rest:
                    # Resting gates failed and min_rest elapsed → cancel.
                    resting = None
                    n_arm_cancels += 1
                # else: hold through min_rest (blocks immediate flip-flop)

                if resting is not None:
                    st_r = next(s for s in states if s.pair == resting.pair)
                    j_r = st_r.ts_index.get(tsi)
                    if j_r is not None:
                        filled, as_taker = _try_fill_quote(
                            resting.side, st_r, j_r, resting.limit
                        )
                        if filled:
                            _open_from(
                                depth=resting.depth,
                                side=resting.side,
                                st=st_r,
                                j=j_r,
                                limit=resting.limit,
                                mid=resting.mid,
                                ref=resting.ref,
                                entry_is_taker=as_taker,
                            )
                            resting = None

            if resting is None and len(open_pos) < max_positions_global:
                cands = _collect_arm_cands()
                if cands:
                    d, side, st_c, j_c, lim, mid_c, ref_c = cands[0]
                    resting = _RestingArm(
                        pair=st_c.pair,
                        side=side,
                        limit=lim,
                        depth=d,
                        mid=mid_c,
                        ref=ref_c,
                        arm_i=i,
                        arm_bar_j=j_c,
                    )
                    filled, as_taker = _try_fill_quote(side, st_c, j_c, lim)
                    if filled:
                        _open_from(
                            depth=d,
                            side=side,
                            st=st_c,
                            j=j_c,
                            limit=lim,
                            mid=mid_c,
                            ref=ref_c,
                            entry_is_taker=as_taker,
                        )
                        resting = None
        else:
            # Legacy: fill-first among touch candidates (no resting slot).
            candidates: list[
                tuple[float, str, FutPairState, int, float, float, float, bool]
            ] = []
            for depth, side, st, j, limit, mid_d, ref in _collect_arm_cands():
                filled, as_taker = _try_fill_quote(side, st, j, limit)
                if filled:
                    candidates.append(
                        (depth, side, st, j, limit, mid_d, ref, as_taker)
                    )
            candidates.sort(
                key=lambda c: (-c[0], 0 if c[1] == "long" else 1, c[2].pair)
            )
            for depth, side, st, j, limit, mid, ref, entry_is_taker in candidates:
                if len(open_pos) >= max_positions_global:
                    break
                _open_from(
                    depth=depth,
                    side=side,
                    st=st,
                    j=j,
                    limit=limit,
                    mid=mid,
                    ref=ref,
                    entry_is_taker=entry_is_taker,
                )

        # MTM (trade PnL only; funding realized at exit)
        mtm = realized
        for pos in open_pos:
            st = next(s for s in states if s.pair == pos.pair)
            j = st.ts_index.get(tsi)
            px = float(st.bars.close[j]) if j is not None else pos.fill_px
            if pos.side == "long":
                mtm += (px - pos.fill_px) * pos.size
            else:
                mtm += (pos.fill_px - px) * pos.size
        equity[i] = mtm

    # EOD force close
    if open_pos:
        for pos in open_pos:
            st = next(s for s in states if s.pair == pos.pair)
            j = len(st.bars) - 1
            lot = _realize(
                pos,
                j=j,
                exit_ts=int(st.bars.ts[j]),
                px=float(st.bars.close[j]),
                size=float(pos.size),
                reason="eod",
            )
            realized += lot.pnl_usd
            closed.append(lot)
        open_pos = []
        if n:
            equity[-1] = realized

    # Aggregate slices by entry_id
    groups: dict[int, list[FutPosition]] = defaultdict(list)
    for c in closed:
        groups[int(c.entry_id) if c.entry_id else id(c)].append(c)
    trade_closed: list[FutPosition] = []
    for eid in sorted(groups):
        lots = groups[eid]
        usd = float(sum(c.pnl_usd for c in lots))
        fund = float(sum(c.funding_usd for c in lots))
        fees = float(sum(c.fees_usd for c in lots))
        sz = float(sum(c.size for c in lots))
        fill_px = float(lots[0].fill_px)
        notional_in = fill_px * sz
        last = max(lots, key=lambda c: (c.exit_ts, c.exit_i))
        trade_closed.append(
            FutPosition(
                pair=lots[0].pair,
                side=lots[0].side,
                fill_i=lots[0].fill_i,
                fill_ts=lots[0].fill_ts,
                fill_px=fill_px,
                size=sz,
                depth=lots[0].depth,
                exit_ts=last.exit_ts,
                exit_i=last.exit_i,
                exit_px=last.exit_px,
                exit_reason="+".join(dict.fromkeys(c.exit_reason for c in lots)),
                pnl_usd=usd,
                pnl_bps=float(usd / max(notional_in, 1e-12) * 1e4),
                funding_usd=fund,
                fees_usd=fees,
                orig_size=sz,
                entry_id=eid,
                liq_px=lots[0].liq_px,
                hit_liq=any(c.hit_liq for c in lots),
                entry_is_taker=any(c.entry_is_taker for c in lots),
            )
        )
    closed = trade_closed

    pnl_usd = np.asarray([c.pnl_usd for c in closed], dtype=np.float64)
    pnl_bps = np.asarray([c.pnl_bps for c in closed], dtype=np.float64)
    holds = np.asarray([(c.exit_ts - c.fill_ts) / 60.0 for c in closed], dtype=np.float64)
    notionals = np.asarray([c.size * c.fill_px for c in closed], dtype=np.float64)
    fills = int(pnl_usd.shape[0])
    wins = int(np.sum(pnl_usd > 0)) if fills else 0
    losses = int(np.sum(pnl_usd <= 0)) if fills else 0
    win_rate = wins / fills if fills else 0.0
    avg_bps = float(np.mean(pnl_bps)) if fills else 0.0
    std_bps = float(np.std(pnl_bps, ddof=1)) if fills > 1 else 0.0
    sharpe = (avg_bps / std_bps * np.sqrt(fills)) if std_bps > 1e-12 else 0.0
    peak = np.maximum.accumulate(equity) if n else equity
    max_dd = float((equity - peak).min()) if n else 0.0
    funding_total = float(sum(c.funding_usd for c in closed))
    fees_total = float(sum(c.fees_usd for c in closed))
    # trade pnl ≈ net - funding (fees already in net)
    trade_pnl = float(pnl_usd.sum() - funding_total) if fills else 0.0

    per_pair: dict[str, dict[str, float | int]] = {}
    for pair in [s.pair for s in states]:
        mask = [c for c in closed if c.pair == pair]
        pu = np.asarray([c.pnl_usd for c in mask], dtype=np.float64)
        pb = np.asarray([c.pnl_bps for c in mask], dtype=np.float64)
        f = int(pu.shape[0])
        per_pair[pair] = {
            "fills": f,
            "win_rate": float(np.sum(pu > 0) / f) if f else 0.0,
            "net_pnl_usd": float(pu.sum()) if f else 0.0,
            "avg_pnl_bps": float(np.mean(pb)) if f else 0.0,
            "funding_usd": float(sum(c.funding_usd for c in mask)),
            "long_fills": sum(1 for c in mask if c.side == "long"),
            "short_fills": sum(1 for c in mask if c.side == "short"),
        }

    return FuturesResult(
        mode=mode_l,
        params=p,
        costs=costs,
        pairs=[s.pair for s in states],
        fills=fills,
        wins=wins,
        losses=losses,
        win_rate=float(win_rate),
        net_pnl_usd=float(pnl_usd.sum()) if fills else 0.0,
        trade_pnl_usd=trade_pnl,
        funding_usd=funding_total,
        fees_usd=fees_total,
        avg_pnl_bps=avg_bps,
        sharpe_like=float(sharpe),
        max_dd_usd=max_dd,
        avg_hold_m=float(np.mean(holds)) if fills else 0.0,
        avg_notional=float(np.mean(notionals)) if fills else 0.0,
        long_fills=sum(1 for c in closed if c.side == "long"),
        short_fills=sum(1 for c in closed if c.side == "short"),
        liq_hits=int(sum(1 for c in closed if c.hit_liq)),
        per_pair=per_pair,
        positions=closed,
        equity_usd=equity,
        equity_ts=shared_ts,
        leverage=float(leverage),
        notes=(
            f"mode={mode_l}, lev={leverage}x, maker={costs.maker_bps}/taker={costs.taker_bps} bps, "
            f"max_pos={max_positions_global}; spot-flow/profile proxy; "
            f"fill_profile={fp.name}(arm_delay={fp.arm_delay_bars},"
            f"post_only_reject={fp.post_only_reject},"
            f"taker_cross_fill={fp.taker_cross_fill},"
            f"maker_touch_p={fp.maker_touch_p:g},"
            f"taker_cross_p={fp.taker_cross_p:g}); "
            f"churn(resting={use_resting},min_rest_bars={min_rest},"
            f"depth_improve_bps={depth_improve:g},rearms={n_rearms},"
            f"arm_cancels={n_arm_cancels})"
        ),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI helper: list / resolve fill profiles for notebooks and stress scripts.

    Examples::

        python -m stink_quoter.futures.sim
        python -m stink_quoter.futures.sim --profile live_like
    """
    import argparse
    import json
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(
        description="Futures sim fill-profile helper (research). "
        "Pass fill_profile= into run_futures_backtest."
    )
    ap.add_argument(
        "--profile",
        default=None,
        help="Named profile to resolve (optimistic|live_like|calibrated). Default: list all.",
    )
    ap.add_argument("--arm-delay-bars", type=int, default=None)
    ap.add_argument("--post-only-reject", type=lambda s: str(s).lower() in ("1", "true", "yes"), default=None)
    ap.add_argument("--taker-cross-fill", type=lambda s: str(s).lower() in ("1", "true", "yes"), default=None)
    ap.add_argument("--maker-touch-p", type=float, default=None)
    ap.add_argument("--taker-cross-p", type=float, default=None)
    args = ap.parse_args(argv)
    if (
        args.profile is None
        and args.arm_delay_bars is None
        and args.post_only_reject is None
        and args.taker_cross_fill is None
        and args.maker_touch_p is None
        and args.taker_cross_p is None
    ):
        out = {
            name: {
                "arm_delay_bars": fp.arm_delay_bars,
                "post_only_reject": fp.post_only_reject,
                "taker_cross_fill": fp.taker_cross_fill,
                "maker_touch_p": fp.maker_touch_p,
                "taker_cross_p": fp.taker_cross_p,
            }
            for name, fp in FILL_PROFILES.items()
        }
        print(json.dumps(out, indent=2))
        print(
            "\nInvoke: run_futures_backtest(states, params, fill_profile=\"calibrated\")",
            flush=True,
        )
        return 0
    fp = resolve_fill_profile(
        args.profile or "optimistic",
        arm_delay_bars=args.arm_delay_bars,
        post_only_reject=args.post_only_reject,
        taker_cross_fill=args.taker_cross_fill,
        maker_touch_p=args.maker_touch_p,
        taker_cross_p=args.taker_cross_p,
    )
    print(
        json.dumps(
            {
                "name": fp.name,
                "arm_delay_bars": fp.arm_delay_bars,
                "post_only_reject": fp.post_only_reject,
                "taker_cross_fill": fp.taker_cross_fill,
                "maker_touch_p": fp.maker_touch_p,
                "taker_cross_p": fp.taker_cross_p,
                "invoke": f'run_futures_backtest(states, params, fill_profile="{fp.name}")',
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
