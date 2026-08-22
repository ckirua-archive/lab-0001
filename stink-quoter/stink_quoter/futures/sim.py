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
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np

# Optional arm-time size gate: ctx → multiplier (0=skip, 0.5=half, 1=full).
EntrySizeMultFn = Callable[[Mapping[str, Any]], float]
# Optional scale-in confirm: ctx → True to allow add-on.
ScaleInConfirmFn = Callable[[Mapping[str, Any]], bool]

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
from .exit_profit import ExitProfitPolicy
from .exit_short import evaluate_short_exit, init_short_exit_book
from .fees import FuturesCostModel, accrue_funding_over_hold, default_cost_model, liquidation_price
from .inventory import InventoryPolicy
from .markets import PF_TO_SPOT
from .profile_short import compute_short_profile_limits, rolling_min_low
from .stop_loss import TrailPolicy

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


def _bps_move(a: float, b: float) -> float:
    """``(a - b) / |b|`` in bps (matches research autopsy ``_bps``)."""
    if not (np.isfinite(a) and np.isfinite(b)):
        return 0.0
    den = abs(float(b))
    if den <= 1e-12:
        return 0.0
    return float((float(a) - float(b)) / den * 1e4)


def mid_walk_into_quote_bps(side: str, mid_at_arm: float, toward_px: float) -> float:
    """Positive = mid moved *toward* the resting limit (adverse selection).

    Long bid: mid/low falls. Short offer: mid/high rises.
    Distinct from ``arm_cancel_adverse_bps`` (thesis-away / recovery).
    """
    side_l = "long" if str(side).lower().startswith("l") else "short"
    if side_l == "long":
        return _bps_move(float(mid_at_arm), float(toward_px))
    return _bps_move(float(toward_px), float(mid_at_arm))


def thesis_away_bps(side: str, mid_at_arm: float, away_px: float) -> float:
    """Positive = mid moved *away* from dump/rally thesis (recovery).

    Long dump: mid rises. Short rally: mid falls.
    """
    side_l = "long" if str(side).lower().startswith("l") else "short"
    if side_l == "long":
        return _bps_move(float(away_px), float(mid_at_arm))
    return _bps_move(float(mid_at_arm), float(away_px))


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
class ScaleInPolicy:
    """Pyramid-on-confirm: open at ``start_frac`` × full size, add to ``max_frac``.

    Full size = ``compute_size(...) * entry_size_mult``. Hard notional risk
    stays capped by ``max_frac`` (default 1.0 = single-slot full risk).
    Confirm modes: ``not_underwater``, ``flow``, ``flow_and_not_uw``,
    ``always``, or a custom ``confirm_fn``.
    """

    start_frac: float = 0.4
    add_frac: float = 0.6
    max_frac: float = 1.0
    confirm: str = "not_underwater"
    min_bars: int = 1
    underwater_bps: float = 4.0
    require_touch: bool = True  # add only if limit touches this bar
    confirm_fn: ScaleInConfirmFn | None = None

    def __post_init__(self) -> None:
        if not (0.0 < float(self.start_frac) <= 1.0):
            raise ValueError("start_frac must be in (0, 1]")
        if not (0.0 < float(self.add_frac) <= 1.0):
            raise ValueError("add_frac must be in (0, 1]")
        if not (0.0 < float(self.max_frac) <= 1.5):
            raise ValueError("max_frac must be in (0, 1.5]")
        if float(self.start_frac) > float(self.max_frac) + 1e-12:
            raise ValueError("start_frac cannot exceed max_frac")


@dataclass(frozen=True, slots=True)
class ExitExecutionPolicy:
    """Research-only execution policy applied after an exit signal.

    Passive orders become eligible on the *next* bar. This deliberately avoids
    using the signal bar's unknown OHLC ordering. Repricing faster than the bar
    interval is rounded up to one bar by the simulator.
    """

    mode: str = "immediate"  # immediate | passive
    maker_timeout_s: float = 0.0
    reprice_s: float = 60.0
    adverse_bps: float = 0.0
    maker_fill_prob: float = 0.7
    near_touch_bps: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in ("immediate", "passive"):
            raise ValueError("exit execution mode must be immediate or passive")
        if self.maker_timeout_s < 0 or self.reprice_s <= 0:
            raise ValueError("exit timeout must be >=0 and reprice_s must be >0")
        if not 0.0 <= self.maker_fill_prob <= 1.0:
            raise ValueError("maker_fill_prob must be in [0, 1]")
        if self.near_touch_bps < 0:
            raise ValueError("near_touch_bps must be >=0")


@dataclass(slots=True)
class _PendingExit:
    trigger_ts: int
    trigger_px: float
    limit_px: float
    reason: str
    last_reprice_ts: int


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
    # Scale-in bookkeeping (research pyramid).
    target_size: float = 0.0
    scaled_in: bool = False
    scale_adds: int = 0
    pending_exit: _PendingExit | None = None
    entry_fee_usd: float = 0.0
    exit_fee_usd: float = 0.0
    exit_is_maker: bool = False
    exit_delay_s: float = 0.0
    exit_fallback: bool = False
    # Trail activate/trail bps frozen at fill (vol-scaled); None → params.
    exit_trail_activate_bps: float | None = None
    exit_trail_bps: float | None = None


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
    mid_at_arm: float = float("nan")  # mid at original arm (adverse-cancel anchor)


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
    # Research overlays (VA mid-exit / inventory skew). Optional; default None.
    exit_tp_long: np.ndarray | None = None
    exit_tp_short: np.ndarray | None = None
    lean_long_limits: np.ndarray | None = None
    lean_short_limits: np.ndarray | None = None
    inv_skew: bool = False


def arm_context_features(
    st: FutPairState,
    *,
    side: str,
    j: int,
    depth: float,
    mid: float,
    ref: float,
) -> dict[str, Any]:
    """Features available at arm/decide time for EV / skip filters."""
    side_l = str(side).lower().strip()
    if side_l.startswith("s"):
        feat = st.feat_short
        flow_share = float(feat.buy_share5[j]) if j < len(feat.buy_share5) else 0.0
        flow_ratio = float(feat.buy_ratio[j]) if j < len(feat.buy_ratio) else 0.0
        dd = float((mid - ref) / ref) if ref > 0 else float("nan")
    else:
        feat = st.feat_long
        flow_share = float(feat.sell_share5[j]) if j < len(feat.sell_share5) else 0.0
        flow_ratio = float(feat.sell_ratio[j]) if j < len(feat.sell_ratio) else 0.0
        dd = float((ref - mid) / ref) if ref > 0 else float("nan")
    rv = float(feat.rv[j]) if np.isfinite(feat.rv[j]) else float("nan")
    rv_thr = float(feat.rv_thr)
    rv_ratio = float(rv / rv_thr) if (np.isfinite(rv) and rv_thr > 0) else float("nan")
    hour = int(feat.hours[j]) if j < len(feat.hours) else 0
    flow_vol = float(feat.flow_vol5[j]) if j < len(feat.flow_vol5) else 0.0
    return {
        "pair": st.pair,
        "side": side_l,
        "depth": float(depth),
        "mid": float(mid),
        "ref": float(ref),
        "rv": rv,
        "rv_thr": rv_thr,
        "rv_ratio": rv_ratio,
        "hour": hour,
        "us_hour": int(14 <= hour < 21),
        "flow_share": flow_share,
        "flow_ratio": flow_ratio,
        "flow_vol": flow_vol,
        "dd": dd,
        "j": int(j),
    }


def completed_arm_context_features(
    st: FutPairState,
    *,
    side: str,
    j: int,
    depth: float,
) -> dict[str, Any]:
    """Cleaner context from the last completed bar, shared with live.

    Quote depth still comes from the existing stink generator at decision time;
    this helper only controls the observations used to clean that candidate.
    """
    k = max(0, int(j) - 1)
    short = str(side).lower().startswith("s")
    ref = float(st.feat_short.ref_low[k] if short else st.feat_long.ref_high[k])
    mid = float(st.bars.close[k])
    return arm_context_features(
        st,
        side=side,
        j=k,
        depth=float(depth),
        mid=mid,
        ref=ref,
    )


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
    arm_cancel_adverse_bps: float = 0.0,
    arm_cancel_on_gate_fail: bool = False,
    arm_cancel_mid_walk_bps: float = 0.0,
    rearm_cooldown_s_after_trail: float = 0.0,
    min_rearm_gap_s: float = 0.0,
    params_by_pair: Mapping[str, StinkParams] | None = None,
    entry_size_mult: EntrySizeMultFn | None = None,
    entry_context_completed: bool = False,
    scale_in: ScaleInPolicy | None = None,
    inventory: InventoryPolicy | None = None,
    exit_execution: ExitExecutionPolicy | None = None,
    trail_policy: TrailPolicy | None = None,
    exit_profit_policy: ExitProfitPolicy | None = None,
) -> FuturesResult:
    """Shared-timeline multipair futures stink sim.

    ``fill_profile`` defaults to optimistic (same-bar arm+fill, maker entry).
    Pass ``fill_profile=\"live_like\"`` / ``\"calibrated\"`` or override knobs.

    ``trail_policy`` (optional): freeze activate/trail bps per fill from
    ``rv_ratio`` at entry (live parity). When None, exits use params trail.

    ``exit_profit_policy`` replaces the gross-only hurdle with expected net bps
    using the simulated maker/taker entry type and expected exit fee. Timeout
    may defer only through ``timeout_max_defer_s``; SL always bypasses.

    Churn knobs (multipair slot steal / cancel-replace):
    - ``min_rest_bars``: bars a resting unfilled arm must sit before another
      symbol/side can steal the slot.
    - ``depth_improve_bps``: required depth improvement (bps of dislocation
      fraction) to steal after ``min_rest_bars``.
    - ``rearm_only_on_bar_close``: reserved for live parity; bar sim already
      decides once per bar (no-op here).
    - ``model_resting_arms``: when None, auto-enabled if min_rest or
      depth_improve > 0 or arm-cancel knobs are on. When False, legacy
      fill-first path (baseline).
    - ``arm_cancel_adverse_bps``: cancel resting arm when mid moves against
      the dump/rally thesis by this many bps vs mid_at_arm (long: mid up;
      short: mid down). Thesis-away / recovery cancel.
    - ``arm_cancel_mid_walk_bps``: cancel resting arm when mid walks *into*
      the quote by this many bps (long: bar low vs mid_at_arm; short: bar
      high). Adverse-selection / deep-camp cancel — distinct from thesis-away.
    - ``arm_cancel_on_gate_fail``: cancel as soon as arm gates fail (do not
      wait for ``min_rest_bars``).
    - ``rearm_cooldown_s_after_trail``: after a trail exit on a pair, block
      new arms on that pair for this many seconds (wall-clock via bar ts).
    - ``min_rearm_gap_s``: don't-chase — after *any* exit on a pair, block
      re-arm on that pair until this many seconds have elapsed. Overlaps
      trail cooldown when the exit was trail; OR semantics if both set.

    ``params_by_pair`` (optional): per-symbol overlays for arm gates / exit
    horizon while keeping shared trail + sizing from ``params``. Depth bands
    still come from each state's prepared profile limits.

    ``entry_size_mult`` (optional): research arm EV / skip filter. Called with
    ``arm_context_features(...)`` at decide-bar; return 0 to skip the arm,
    0.5 for half notional, 1.0 for full. Shared ``max_positions`` unchanged.

    ``scale_in`` (optional): open at ``start_frac`` of (post-EV) full size;
    add once on confirm up to ``max_frac``. Hard total risk cap — not spray.

    ``inventory`` (optional): AS-style exponential size + reservation skew with
    hard ``|q| ≤ q_max`` in clip-notional units. Prefer with ``max_pos>1``;
    with ``max_pos=1`` + ``scale_in``, ``q`` sizes the pyramid add.
    """
    p = params
    p.validate()
    pair_p = dict(params_by_pair or {})
    for _pp in pair_p.values():
        _pp.validate()
    size_mult_fn = entry_size_mult
    scale_pol = scale_in
    inv_pol = inventory
    exit_pol = exit_execution or ExitExecutionPolicy()
    if scale_pol is not None:
        # Validate via dataclass post_init already; keep local alias.
        _ = float(scale_pol.start_frac)
    inv_clip = (
        float(inv_pol.resolve_clip_usd(p.max_notional)) if inv_pol is not None else 40.0
    )

    def _p_for(pair: str) -> StinkParams:
        return pair_p.get(pair, p)

    def _size_mult_for(
        st: FutPairState,
        *,
        side: str,
        decide_j: int,
        depth: float,
        mid: float,
        ref: float,
    ) -> float:
        if size_mult_fn is None:
            return 1.0
        if entry_context_completed:
            ctx = completed_arm_context_features(
                st,
                side=side,
                j=int(decide_j),
                depth=float(depth),
            )
        else:
            ctx = arm_context_features(
                st,
                side=side,
                j=int(decide_j),
                depth=float(depth),
                mid=float(mid),
                ref=float(ref),
            )
        try:
            m = float(size_mult_fn(ctx))
        except Exception:
            return 1.0
        if not np.isfinite(m) or m < 0.0:
            return 0.0
        return float(m)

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
    arm_adv_bps = float(max(0.0, arm_cancel_adverse_bps))
    arm_walk_bps = float(max(0.0, arm_cancel_mid_walk_bps))
    arm_gate_cancel = bool(arm_cancel_on_gate_fail)
    trail_cooldown_s = float(max(0.0, rearm_cooldown_s_after_trail))
    min_rearm_gap = float(max(0.0, min_rearm_gap_s))
    # Bar sim is already once-per-bar; flag kept for live-engine parity later.
    _ = bool(rearm_only_on_bar_close)
    if model_resting_arms is None:
        use_resting = (
            min_rest > 0
            or depth_improve > 0.0
            or arm_adv_bps > 0.0
            or arm_walk_bps > 0.0
            or arm_gate_cancel
        )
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
    use_profile = p.placement_mode.lower().strip() not in ("fixed_depth", "fixed")
    depths = np.asarray(p.depths, dtype=np.float64)
    size_frac = np.asarray(p.size_fractions, dtype=np.float64)
    maker_entry_fee = costs.entry_fee_frac()
    taker_entry_fee = float(costs.taker_bps) * 1e-4
    exit_fee = costs.exit_fee_frac()
    maker_exit_fee = float(costs.maker_bps) * 1e-4
    fill_p = float(np.clip(touch_fill_prob, 0.0, 1.0))
    adv_bps = float(max(0.0, adverse_entry_bps))
    if rng is None and (
        fill_p < 1.0 - 1e-15
        or adv_bps > 0.0
        or fill_profile_needs_rng(fp)
        or (
            exit_pol.mode == "passive"
            and 0.0 < float(exit_pol.maker_fill_prob) < 1.0
        )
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
    n_rearm_blocks = 0
    # Per-pair exit clocks (bar unix ts) for cooldown / don't-chase.
    last_exit_ts: dict[str, int] = {}
    last_trail_exit_ts: dict[str, int] = {}

    def _pair_rearm_blocked(pair: str, now_ts: int) -> bool:
        nonlocal n_rearm_blocks
        if min_rearm_gap > 0.0:
            t0 = last_exit_ts.get(pair)
            if t0 is not None and (int(now_ts) - int(t0)) < min_rearm_gap:
                n_rearm_blocks += 1
                return True
        if trail_cooldown_s > 0.0:
            t0 = last_trail_exit_ts.get(pair)
            if t0 is not None and (int(now_ts) - int(t0)) < trail_cooldown_s:
                n_rearm_blocks += 1
                return True
        return False

    def _note_pair_exit(pair: str, exit_ts: int, reason: str) -> None:
        last_exit_ts[pair] = int(exit_ts)
        if "trail" in str(reason).lower():
            last_trail_exit_ts[pair] = int(exit_ts)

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
        exit_is_taker: bool = True,
        exit_delay_s: float = 0.0,
        exit_fallback: bool = False,
    ) -> FutPosition:
        notional_in = pos.fill_px * size
        notional_out = px * size
        e_fee = taker_entry_fee if pos.entry_is_taker else maker_entry_fee
        entry_fee_usd = e_fee * notional_in
        exit_fee_usd = (exit_fee if exit_is_taker else maker_exit_fee) * notional_out
        fees = entry_fee_usd + exit_fee_usd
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
            entry_fee_usd=float(entry_fee_usd),
            exit_fee_usd=float(exit_fee_usd),
            exit_is_maker=not bool(exit_is_taker),
            exit_delay_s=float(exit_delay_s),
            exit_fallback=bool(exit_fallback),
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
            if pos.pending_exit is not None:
                pe = pos.pending_exit
                age_s = max(0, tsi - int(pe.trigger_ts))
                touched = (
                    hi > float(pe.limit_px)
                    if pos.side == "long"
                    else lo < float(pe.limit_px)
                )
                maker_fill = False
                if touched:
                    p_fill = float(exit_pol.maker_fill_prob)
                    maker_fill = p_fill >= 1.0 or (
                        p_fill > 0.0
                        and rng is not None
                        and float(rng.random()) < p_fill
                    )
                if maker_fill:
                    lot = _realize(
                        pos,
                        j=j,
                        exit_ts=tsi,
                        px=float(pe.limit_px),
                        size=float(pos.size),
                        reason=f"{pe.reason}_maker",
                        exit_is_taker=False,
                        exit_delay_s=float(age_s),
                    )
                    realized += lot.pnl_usd
                    closed.append(lot)
                    _note_pair_exit(pos.pair, tsi, pe.reason)
                    continue
                if pos.side == "long":
                    adverse = (float(pe.trigger_px) - cl) / max(float(pe.trigger_px), 1e-12) * 1e4
                else:
                    adverse = (cl - float(pe.trigger_px)) / max(float(pe.trigger_px), 1e-12) * 1e4
                timed_fallback = age_s >= float(exit_pol.maker_timeout_s)
                urgent_fallback = (
                    float(exit_pol.adverse_bps) > 0.0
                    and adverse >= float(exit_pol.adverse_bps)
                )
                if timed_fallback or urgent_fallback:
                    lot = _realize(
                        pos,
                        j=j,
                        exit_ts=tsi,
                        px=cl,
                        size=float(pos.size),
                        reason=f"{pe.reason}_fallback",
                        exit_is_taker=True,
                        exit_delay_s=float(age_s),
                        exit_fallback=True,
                    )
                    realized += lot.pnl_usd
                    closed.append(lot)
                    _note_pair_exit(pos.pair, tsi, pe.reason)
                    continue
                if tsi - int(pe.last_reprice_ts) >= float(exit_pol.reprice_s):
                    off = float(exit_pol.near_touch_bps) * 1e-4
                    if pos.side == "long":
                        pe.limit_px = max(float(pe.trigger_px), cl * (1.0 + off))
                    else:
                        pe.limit_px = min(float(pe.trigger_px), cl * (1.0 - off))
                    pe.last_reprice_ts = tsi
                still.append(pos)
                continue
            # Liq check (stress at configured leverage)
            if np.isfinite(pos.liq_px):
                if pos.side == "long" and lo <= pos.liq_px:
                    lot = _realize(
                        pos, j=j, exit_ts=tsi, px=float(pos.liq_px), size=float(pos.size),
                        reason="liq", hit_liq=True,
                    )
                    realized += lot.pnl_usd
                    closed.append(lot)
                    _note_pair_exit(pos.pair, tsi, "liq")
                    continue
                if pos.side == "short" and hi >= pos.liq_px:
                    lot = _realize(
                        pos, j=j, exit_ts=tsi, px=float(pos.liq_px), size=float(pos.size),
                        reason="liq", hit_liq=True,
                    )
                    realized += lot.pnl_usd
                    closed.append(lot)
                    _note_pair_exit(pos.pair, tsi, "liq")
                    continue

            book = pos.exit_book
            assert book is not None
            pp_exit = _p_for(pos.pair)
            pp_eval = (
                pp_exit.with_updates(exit_min_gross_bps=0.0)
                if exit_profit_policy is not None and exit_profit_policy.enabled
                else pp_exit
            )
            early_flat = False
            _em = str(pp_exit.exit_mode).lower().strip()
            if _em in ("trail", "trail_from_tp") and not book.trail_armed:
                ef_m = pp_exit.exit_early_flatten_m
                if ef_m is not None and int(ef_m) > 0:
                    if tsi >= int(pos.fill_ts) + int(ef_m) * 60:
                        early_flat = True
                uw = pp_exit.exit_underwater_flatten_bps
                if (
                    not early_flat
                    and uw is not None
                    and float(uw) > 0
                    and np.isfinite(cl)
                    and float(pos.fill_px) > 0
                ):
                    if pos.side == "long":
                        mtm_bps = (cl - float(pos.fill_px)) / float(pos.fill_px) * 1e4
                    else:
                        mtm_bps = (float(pos.fill_px) - cl) / float(pos.fill_px) * 1e4
                    if mtm_bps <= -float(uw):
                        early_flat = True
            if pos.side == "long":
                slices = evaluate_exit_with_fill(
                    pp_eval,
                    book,
                    fill_px=pos.fill_px,
                    high=hi,
                    low=lo,
                    close=cl,
                    timed_out=(tsi >= pos.exit_ts),
                    early_flatten=early_flat,
                    exit_trail_activate_bps=pos.exit_trail_activate_bps,
                    exit_trail_bps=pos.exit_trail_bps,
                )
            else:
                slices = evaluate_short_exit(
                    pp_eval,
                    book,
                    fill_px=pos.fill_px,
                    high=hi,
                    low=lo,
                    close=cl,
                    timed_out=(tsi >= pos.exit_ts),
                    early_flatten=early_flat,
                    exit_trail_activate_bps=pos.exit_trail_activate_bps,
                    exit_trail_bps=pos.exit_trail_bps,
                )
            pos.exit_book = book
            if slices and exit_profit_policy is not None and exit_profit_policy.enabled:
                entry_bps = (
                    float(costs.taker_bps)
                    if pos.entry_is_taker
                    else float(costs.maker_bps)
                )
                hard_timeout_ts = (
                    int(pos.exit_ts) + int(exit_profit_policy.timeout_max_defer_s)
                )
                gated = []
                for slc in slices:
                    if slc.reason == "sl":
                        gated.append(slc)
                        continue
                    force_timeout = (
                        slc.reason == "timeout" and tsi >= hard_timeout_ts
                    )
                    dec = exit_profit_policy.evaluate(
                        side=pos.side,
                        entry_px=pos.fill_px,
                        exit_px=cl,
                        entry_fee_bps=entry_bps,
                    )
                    if bool(dec["allowed"]) or force_timeout:
                        gated.append(slc)
                slices = gated
            remaining = float(pos.size)
            exit_reasons: list[str] = []
            for slc in slices:
                qty = remaining * float(slc.size_frac)
                if qty <= 0:
                    continue
                if exit_pol.mode == "passive" and remaining - qty <= 1e-16:
                    off = float(exit_pol.near_touch_bps) * 1e-4
                    if pos.side == "long":
                        limit_px = max(float(slc.px), cl * (1.0 + off))
                    else:
                        limit_px = min(float(slc.px), cl * (1.0 - off))
                    pos.pending_exit = _PendingExit(
                        trigger_ts=tsi,
                        trigger_px=float(slc.px),
                        limit_px=float(limit_px),
                        reason=str(slc.reason),
                        last_reprice_ts=tsi,
                    )
                    exit_reasons.append(str(slc.reason))
                    break
                lot = _realize(
                    pos,
                    j=j,
                    exit_ts=tsi,
                    px=float(slc.px),
                    size=qty,
                    reason=slc.reason,
                    exit_is_taker=True,
                )
                realized += lot.pnl_usd
                closed.append(lot)
                exit_reasons.append(str(slc.reason))
                remaining -= qty
            if pos.pending_exit is None:
            pos.size = remaining
            if remaining > 1e-16:
                still.append(pos)
            elif exit_reasons:
                _note_pair_exit(pos.pair, tsi, "+".join(exit_reasons))
        open_pos = still

        # --- entries ---
        # Decide/arm at bar jd = j - arm_delay_bars; fill check on bar j.
        # Optimistic (delay=0): same-bar arm+fill. live_like: place lag + post-only.
        # Churn path: rest unfilled arms and require min_rest / depth_improve to steal.
        # Arm candidate: (depth, side, st, j_fill, limit, mid_decide, ref)
        ArmCand = tuple[float, str, FutPairState, int, float, float, float]

        def _open_net() -> int:
            n = 0
            for pos in open_pos:
                n += 1 if pos.side == "long" else -1
            return int(n)

        def _inv_q() -> float:
            if inv_pol is None or not open_pos:
                return 0.0
            q = 0.0
            for pos in open_pos:
                ntl = float(pos.size) * float(pos.fill_px)
                if ntl <= 0.0:
                    continue
                if pos.side == "long":
                    q += ntl / inv_clip
                else:
                    q -= ntl / inv_clip
            return float(q)

        def _collect_arm_cands() -> list[ArmCand]:
            out: list[ArmCand] = []
            net = _open_net()
            q = _inv_q()
            dmin = float(p.profile_min_depth)
            dmax = float(p.profile_max_depth)
            for st in states:
                if _pair_rearm_blocked(st.pair, tsi):
                    continue
                j = st.ts_index.get(tsi)
                if j is None or j < warmup_bars:
                    continue
                jd = j - delay
                if jd < warmup_bars:
                    continue
                mid_d = float(st.bars.close[jd])
                pp = _p_for(st.pair)
                skew = bool(getattr(st, "inv_skew", False))
                allow_long = (not skew) or net <= 0
                allow_short = (not skew) or net >= 0
                if inv_pol is not None:
                    allow_long = allow_long and inv_pol.allow_side(side="long", q=q)
                    allow_short = allow_short and inv_pol.allow_side(side="short", q=q)
                    if inv_pol.room_clips(side="long", q=q) <= 1e-12:
                        allow_long = False
                    if inv_pol.room_clips(side="short", q=q) <= 1e-12:
                        allow_short = False
                if mode_l in ("long_only", "both") and allow_long:
                    ref = st.feat_long.ref_high[jd]
                    if np.isfinite(ref) and ref > 0:
                        ok = rung_armed(jd, 0, 1, st.feat_long, pp, close=mid_d)
                        if ok:
                            if use_profile and st.long_limits is not None:
                                if (
                                    skew
                                    and net < 0
                                    and st.lean_long_limits is not None
                                    and np.isfinite(st.lean_long_limits[jd])
                                ):
                                    limit = float(st.lean_long_limits[jd])
                                else:
                                    limit = float(st.long_limits[jd])
                            else:
                                limit = float(ref * (1.0 - float(depths[0])))
                            depth = float((ref - limit) / ref) if ref > 0 else float("nan")
                            if inv_pol is not None and np.isfinite(limit) and np.isfinite(depth):
                                limit, depth = inv_pol.skew_limit(
                                    side="long",
                                    q=q,
                                    limit=limit,
                                    ref=float(ref),
                                    mid=mid_d,
                                    depth=depth,
                                    min_depth=dmin,
                                    max_depth=dmax,
                                )
                            if np.isfinite(limit) and not (
                                fp.post_only_reject
                                and limit_crosses_mid("long", limit, mid_d)
                            ):
                                if not np.isfinite(depth):
                                depth = float((ref - limit) / ref)
                                sm = _size_mult_for(
                                    st,
                                    side="long",
                                    decide_j=jd,
                                    depth=depth,
                                    mid=mid_d,
                                    ref=float(ref),
                                )
                                if sm > 0.0:
                                    out.append(
                                        (depth, "long", st, j, limit, mid_d, float(ref))
                                    )
                if mode_l in ("short_only", "both") and allow_short:
                    ref_l = st.feat_short.ref_low[jd]
                    if np.isfinite(ref_l) and ref_l > 0:
                        if short_armed(jd, st.feat_short, pp, close=mid_d):
                            if use_profile and st.short_limits is not None:
                                if (
                                    skew
                                    and net > 0
                                    and st.lean_short_limits is not None
                                    and np.isfinite(st.lean_short_limits[jd])
                                ):
                                    limit = float(st.lean_short_limits[jd])
                                else:
                                    limit = float(st.short_limits[jd])
                            else:
                                limit = float(ref_l * (1.0 + float(depths[0])))
                            depth = (
                                float((limit - ref_l) / ref_l) if ref_l > 0 else float("nan")
                            )
                            if inv_pol is not None and np.isfinite(limit) and np.isfinite(depth):
                                limit, depth = inv_pol.skew_limit(
                                    side="short",
                                    q=q,
                                    limit=limit,
                                    ref=float(ref_l),
                                    mid=mid_d,
                                    depth=depth,
                                    min_depth=dmin,
                                    max_depth=dmax,
                                )
                            if np.isfinite(limit) and not (
                                fp.post_only_reject
                                and limit_crosses_mid("short", limit, mid_d)
                            ):
                                if not np.isfinite(depth):
                                depth = float((limit - ref_l) / ref_l)
                                sm = _size_mult_for(
                                    st,
                                    side="short",
                                    decide_j=jd,
                                    depth=depth,
                                    mid=mid_d,
                                    ref=float(ref_l),
                                )
                                if sm > 0.0:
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
            # EV / skip filter: size_mult from decide bar (j - arm_delay).
            decide_j = int(j) - delay
            if decide_j < 0:
                decide_j = int(j)
            sm = _size_mult_for(
                st,
                side=side,
                decide_j=decide_j,
                depth=depth,
                mid=mid,
                ref=ref,
            )
            if sm <= 0.0:
                return False
            full_sized = float(dec.size) * float(sm)
            if full_sized <= 0.0:
                return False
            # AS inventory: exponential size vs current q; clamp to remaining room.
            if inv_pol is not None:
                q_now = _inv_q()
                im = inv_pol.size_mult(side=side, q=q_now)
                if im <= 0.0:
                    return False
                full_sized *= float(im)
                room = inv_pol.room_clips(side=side, q=q_now)
                if room <= 1e-12:
                    return False
                # Cap notional so |q| stays ≤ q_max after this fill.
                max_ntl = float(room) * inv_clip
                max_sz = max_ntl / max(fill_px, 1e-12)
                if full_sized > max_sz:
                    full_sized = float(max_sz)
                if full_sized <= 0.0:
                    return False
            start_f = 1.0
            max_f = 1.0
            if scale_pol is not None:
                start_f = float(scale_pol.start_frac)
                max_f = float(scale_pol.max_frac)
            sized = float(full_sized) * float(start_f)
            if sized <= 0.0:
                return False
            target = float(full_sized) * float(max_f)
            tp_override: float | None = None
            em = str(p.exit_mode).lower().strip()
            if em in ("fixed_tp", "trail_from_tp"):
                arr = st.exit_tp_long if side == "long" else st.exit_tp_short
                if arr is not None and 0 <= int(j) < len(arr) and np.isfinite(arr[j]):
                    tp_override = float(arr[j])
                if side == "long":
                book = init_exit_book(
                    p, fill_px=fill_px, ref_high=float(ref), tp_px=tp_override
                )
                else:
                book = init_short_exit_book(
                    p, fill_px=fill_px, ref_low=float(ref), tp_px=tp_override
                )
                liq = liquidation_price(
                    side=side,
                entry_px=fill_px,
                    leverage=float(leverage),
                    maintenance_margin=maintenance_margin,
                )
            # Optional longer timeout when entry was maker (research / Phase 5).
            # Per-pair exit_horizon overlays apply here; trail stays on shared ``p``.
            pp = _p_for(st.pair)
            if (
                (not entry_is_taker)
                and pp.exit_horizon_maker_m is not None
                and int(pp.exit_horizon_maker_m) > 0
            ):
                pos_exit_secs = int(pp.exit_horizon_maker_m) * 60
            else:
                pos_exit_secs = int(pp.exit_horizon_m) * 60
            already_full = sized + 1e-15 >= target
            trail_act: float | None = None
            trail_bps: float | None = None
            if trail_policy is not None:
                rv_thr = float(st.feat_long.rv_thr)
                if np.isfinite(rv_i) and rv_thr > 0:
                    rv_ratio = float(rv_i / rv_thr)
                else:
                    rv_ratio = 1.0
                trail_act, trail_bps = trail_policy.resolve_at_fill(rv_ratio=rv_ratio)
                open_pos.append(
                    FutPosition(
                        pair=st.pair,
                        side=side,
                        fill_i=j,
                        fill_ts=tsi,
                    fill_px=fill_px,
                    size=sized,
                        depth=depth,
                    exit_ts=tsi + pos_exit_secs,
                        exit_book=book,
                    orig_size=sized,
                        entry_id=next_entry_id,
                        liq_px=liq,
                    entry_is_taker=entry_is_taker,
                    target_size=target,
                    scaled_in=bool(already_full or scale_pol is None),
                    scale_adds=0,
                    exit_trail_activate_bps=trail_act,
                    exit_trail_bps=trail_bps,
                    )
                )
                next_entry_id += 1
            return True

        def _flow_confirm(st: FutPairState, side: str, j: int, pp: StinkParams) -> bool:
            """Force-check flow share/ratio regardless of sell_flow_arm flag."""
            from stink_quoter.strategy.sim import flow_alive_ok

            if side == "long":
                feat = st.feat_long
                if not flow_alive_ok(j, feat, pp):
                    return False
                return bool(
                    feat.sell_share5[j] >= pp.sell_share_5m_min
                    or feat.sell_ratio[j] >= pp.sell_vol_ratio_min
                )
            feat = st.feat_short
            if not flow_alive_ok(j, feat, pp):
                return False
            return bool(
                feat.buy_share5[j] >= pp.sell_share_5m_min
                or feat.buy_ratio[j] >= pp.sell_vol_ratio_min
            )

        def _scale_in_confirm(pos: FutPosition, st: FutPairState, j: int, mid: float) -> bool:
            assert scale_pol is not None
            pp = _p_for(pos.pair)
            if pos.side == "long":
                mtm_bps = (mid - float(pos.fill_px)) / float(pos.fill_px) * 1e4
                ref = float(st.feat_long.ref_high[j]) if j < len(st.feat_long.ref_high) else mid
            else:
                mtm_bps = (float(pos.fill_px) - mid) / float(pos.fill_px) * 1e4
                ref = float(st.feat_short.ref_low[j]) if j < len(st.feat_short.ref_low) else mid
            depth = float(pos.depth)
            ctx = arm_context_features(
                st, side=pos.side, j=j, depth=depth, mid=mid, ref=ref
            )
            ctx["mtm_bps"] = float(mtm_bps)
            ctx["bars_held"] = int(j) - int(pos.fill_i)
            if scale_pol.confirm_fn is not None:
                try:
                    return bool(scale_pol.confirm_fn(ctx))
                except Exception:
                    return False
            mode = str(scale_pol.confirm).lower().strip()
            not_uw = bool(mtm_bps >= -float(scale_pol.underwater_bps))
            flow_ok = _flow_confirm(st, pos.side, j, pp)
            if mode in ("always", "on"):
                return True
            if mode in ("not_underwater", "not_uw", "flat_or_better"):
                return not_uw
            if mode == "flow":
                return flow_ok
            if mode in ("flow_and_not_uw", "flow_not_uw"):
                return bool(flow_ok and not_uw)
            if mode in ("flow_or_not_uw", "flow_or_flat"):
                return bool(flow_ok or not_uw)
            return not_uw

        def _try_scale_in() -> None:
            """One add-on per open position when scale_in policy confirms."""
            if scale_pol is None or not open_pos:
                return
            for pos in open_pos:
                if pos.scaled_in:
                    continue
                target = float(pos.target_size)
                if target <= 0.0 or pos.size + 1e-15 >= target:
                    pos.scaled_in = True
                    continue
                st = next((s for s in states if s.pair == pos.pair), None)
                if st is None:
                    continue
                j = st.ts_index.get(tsi)
                if j is None:
                    continue
                if int(j) - int(pos.fill_i) < int(scale_pol.min_bars):
                    continue
                mid = float(st.bars.close[j])
                if not _scale_in_confirm(pos, st, j, mid):
                    continue
                # Rebuild limit at original depth vs current ref.
                if pos.side == "long":
                    ref = float(st.feat_long.ref_high[j])
                    if not (np.isfinite(ref) and ref > 0):
                        continue
                    limit = float(ref * (1.0 - float(pos.depth)))
                else:
                    ref = float(st.feat_short.ref_low[j])
                    if not (np.isfinite(ref) and ref > 0):
                        continue
                    limit = float(ref * (1.0 + float(pos.depth)))
                if not np.isfinite(limit):
                    continue
                add_cap = target - float(pos.size)
                # add_frac is relative to full unit (target / max_frac).
                full_unit = target / max(float(scale_pol.max_frac), 1e-12)
                add_sz = float(min(add_cap, float(scale_pol.add_frac) * full_unit))
                if inv_pol is not None and add_sz > 0.0:
                    # Virtual q from current partial clip; shrink same-side add.
                    q_now = _inv_q()
                    im = inv_pol.size_mult(side=pos.side, q=q_now)
                    if im <= 0.0:
                        pos.scaled_in = True
                        continue
                    add_sz *= float(im)
                    room = inv_pol.room_clips(side=pos.side, q=q_now)
                    if room <= 1e-12:
                        pos.scaled_in = True
                        continue
                    max_ntl = float(room) * inv_clip
                    # Approximate add px ≈ limit for room clamp.
                    max_sz = max_ntl / max(float(limit), 1e-12)
                    if add_sz > max_sz:
                        add_sz = float(max_sz)
                if add_sz <= 0.0:
                    pos.scaled_in = True
                    continue
                filled = True
                as_taker = False
                if scale_pol.require_touch:
                    filled, as_taker = _try_fill_quote(pos.side, st, j, limit)
                if not filled:
                    continue
                add_px = _entry_px(pos.side, float(limit))
                # Average entry; keep trail book / exit clock from first fill.
                old_sz = float(pos.size)
                new_sz = old_sz + add_sz
                pos.fill_px = (pos.fill_px * old_sz + add_px * add_sz) / new_sz
                pos.size = new_sz
                pos.orig_size = new_sz
                pos.entry_is_taker = bool(pos.entry_is_taker or as_taker)
                pos.liq_px = liquidation_price(
                    side=pos.side,
                    entry_px=float(pos.fill_px),
                    leverage=float(leverage),
                    maintenance_margin=maintenance_margin,
                )
                pos.scale_adds += 1
                pos.scaled_in = True

        if len(open_pos) >= max_positions_global:
            resting = None  # inventory occupies the slot
            _try_scale_in()
        elif use_resting:
            # 1) Try fill resting quote first (after mid-walk / thesis-away cancel).
            if resting is not None:
                st_r = next((s for s in states if s.pair == resting.pair), None)
                j_r = st_r.ts_index.get(tsi) if st_r is not None else None
                if st_r is not None and j_r is not None:
                    # Mid-walk into quote only after ≥1 bar of rest (avoids same-bar
                    # OHLC range false-cancels on the arm/fill bar).
                    arm_age = i - int(resting.arm_i)
                    if arm_walk_bps > 0.0 and arm_age > 0:
                        mid0 = float(
                            resting.mid_at_arm
                            if np.isfinite(resting.mid_at_arm)
                            else resting.mid
                        )
                        if mid0 > 0:
                            if resting.side == "long":
                                toward = float(st_r.bars.low[j_r])
                            else:
                                toward = float(st_r.bars.high[j_r])
                            if mid_walk_into_quote_bps(
                                resting.side, mid0, toward
                            ) >= arm_walk_bps:
                                resting = None
                                n_arm_cancels += 1
                    if resting is not None:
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
                # Adverse book flip vs mid_at_arm (thesis recovery / away).
                if arm_adv_bps > 0.0:
                    st_adv = next((s for s in states if s.pair == resting.pair), None)
                    j_adv = st_adv.ts_index.get(tsi) if st_adv is not None else None
                    if st_adv is not None and j_adv is not None:
                        mid_now = float(st_adv.bars.close[j_adv])
                        mid0 = float(
                            resting.mid_at_arm
                            if np.isfinite(resting.mid_at_arm)
                            else resting.mid
                        )
                        if mid0 > 0 and np.isfinite(mid_now):
                            if (
                                thesis_away_bps(resting.side, mid0, mid_now)
                                >= arm_adv_bps
                            ):
                                resting = None
                                n_arm_cancels += 1

                if resting is not None:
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
                            mid_at_arm=mid_c,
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
                            mid_at_arm=(
                                resting.mid_at_arm
                                if np.isfinite(resting.mid_at_arm)
                                else resting.mid
                            ),
                        )
                    elif arm_gate_cancel or age >= min_rest:
                        # Resting gates failed → cancel (immediate if gate_cancel).
                        resting = None
                        n_arm_cancels += 1
                    # else: hold through min_rest (blocks immediate flip-flop)

                if resting is not None:
                    st_r = next(s for s in states if s.pair == resting.pair)
                    j_r = st_r.ts_index.get(tsi)
                    if j_r is not None:
                        # Re-check mid-walk on amended quote before fill (≥1 bar rest).
                        cancel_walk = False
                        arm_age = i - int(resting.arm_i)
                        if arm_walk_bps > 0.0 and arm_age > 0:
                            mid0 = float(
                                resting.mid_at_arm
                                if np.isfinite(resting.mid_at_arm)
                                else resting.mid
                            )
                            if mid0 > 0:
                                toward = (
                                    float(st_r.bars.low[j_r])
                                    if resting.side == "long"
                                    else float(st_r.bars.high[j_r])
                                )
                                cancel_walk = (
                                    mid_walk_into_quote_bps(
                                        resting.side, mid0, toward
                                    )
                                    >= arm_walk_bps
                                )
                        if cancel_walk:
                            resting = None
                            n_arm_cancels += 1
                        else:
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
                        mid_at_arm=mid_c,
                    )
                    # Place bar: allow immediate touch fill; mid-walk waits ≥1 bar.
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
                entry_fee_usd=float(sum(c.entry_fee_usd for c in lots)),
                exit_fee_usd=float(sum(c.exit_fee_usd for c in lots)),
                exit_is_maker=all(c.exit_is_maker for c in lots),
                exit_delay_s=float(max(c.exit_delay_s for c in lots)),
                exit_fallback=any(c.exit_fallback for c in lots),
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
            f"depth_improve_bps={depth_improve:g},"
            f"arm_cancel_adverse_bps={arm_adv_bps:g},"
            f"arm_cancel_mid_walk_bps={arm_walk_bps:g},"
            f"arm_cancel_on_gate_fail={arm_gate_cancel},"
            f"rearm_cooldown_s_after_trail={trail_cooldown_s:g},"
            f"min_rearm_gap_s={min_rearm_gap:g},"
            f"rearms={n_rearms},arm_cancels={n_arm_cancels},"
            f"rearm_blocks={n_rearm_blocks})"
            f"; exit_execution={exit_pol.mode}(timeout_s={exit_pol.maker_timeout_s:g},"
            f"reprice_s={exit_pol.reprice_s:g},adverse_bps={exit_pol.adverse_bps:g},"
            f"maker_fill_p={exit_pol.maker_fill_prob:g},near_touch_bps={exit_pol.near_touch_bps:g})"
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
