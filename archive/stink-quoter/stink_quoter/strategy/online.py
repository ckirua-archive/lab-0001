"""Lightweight online adapters for stink depth / gate knobs.

Not heavy ML — EWMA of closed-trade markout (bps) by depth bucket and UTC hour,
plus an ε-greedy / softmax pick among depth arms. Designed for walk-forward
comparison against a fixed tuned prior.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .sizing import compute_size, open_book_risk_usd, position_risk_usd
from .sim import (
    BacktestResult,
    DenseBars,
    Position,
    _Features,
    _compute_features,
    _minutes_to_bars,
    dd_ok,
    run_backtest,
    score_result,
    sell_flow_ok,
    vol_ok,
)
from .stink import StinkParams, tuned_params


# Stay near the tuned 2% prior — shallow arms (<1.5%) were −EV in timing work.
DEPTH_ARMS_DEFAULT: tuple[float, ...] = (0.018, 0.02, 0.022, 0.025)


@dataclass(slots=True)
class OnlineState:
    """Rolling EWMA markout by (depth_arm, hour_bucket)."""

    depths: tuple[float, ...] = DEPTH_ARMS_DEFAULT
    ewma_alpha: float = 0.20
    # Optimistic prior on the tuned 2% arm so cold-start doesn't wander shallow.
    prior_bps: float = 5.0
    prior_depth: float = 0.02
    # Soft exploration: ε random arm, else best mean (with prior pseudo-counts).
    epsilon: float = 0.08
    min_updates_before_explore: int = 6
    # Optional soft gate adaptation from recent overall EWMA.
    adapt_gates: bool = False
    base_rv_quantile: float = 0.50
    base_min_dd: float = 0.008
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(7))

    # key -> (ewma_bps, n)
    stats: dict[tuple[float, int], tuple[float, int]] = field(default_factory=dict)
    global_ewma: float = 0.0
    global_n: int = 0
    chosen_depth: float = 0.02

    def hour_bucket(self, hour: int) -> int:
        # Coarse session buckets: Asia / EU / US / off
        if 0 <= hour < 8:
            return 0
        if 8 <= hour < 14:
            return 1
        if 14 <= hour < 21:
            return 2
        return 3

    def update(self, depth: float, hour: int, pnl_bps: float) -> None:
        arm = self._nearest_arm(depth)
        key = (arm, self.hour_bucket(hour))
        prev, n = self.stats.get(key, (self._arm_prior(arm), 0))
        a = self.ewma_alpha
        ewma = (1.0 - a) * prev + a * float(pnl_bps) if n > 0 else float(pnl_bps)
        self.stats[key] = (ewma, n + 1)
        if self.global_n == 0:
            self.global_ewma = float(pnl_bps)
        else:
            self.global_ewma = (1.0 - a) * self.global_ewma + a * float(pnl_bps)
        self.global_n += 1

    def _arm_prior(self, depth: float) -> float:
        # Stronger prior on the tuned depth; neighbors slightly lower.
        if abs(depth - self.prior_depth) < 1e-9:
            return self.prior_bps
        return self.prior_bps * 0.4

    def _nearest_arm(self, depth: float) -> float:
        arr = np.asarray(self.depths, dtype=np.float64)
        return float(arr[int(np.argmin(np.abs(arr - depth)))])

    def mean(self, depth: float, hour: int) -> float:
        arm = self._nearest_arm(depth)
        key = (arm, self.hour_bucket(hour))
        if key in self.stats:
            return self.stats[key][0]
        # Fall back to depth-only average, then arm prior.
        vals = [v[0] for (d, _), v in self.stats.items() if d == arm]
        if vals:
            return float(np.mean(vals))
        return self._arm_prior(arm)

    def pick_depth(self, hour: int) -> float:
        if self.global_n < self.min_updates_before_explore:
            self.chosen_depth = self.prior_depth
            return self.chosen_depth
        if self.rng.random() < self.epsilon:
            self.chosen_depth = float(self.rng.choice(self.depths))
            return self.chosen_depth
        means = [self.mean(d, hour) for d in self.depths]
        self.chosen_depth = float(self.depths[int(np.argmax(means))])
        return self.chosen_depth

    def adapted_params(self, base: StinkParams, hour: int) -> StinkParams:
        depth = self.pick_depth(hour)
        kwargs: dict = {
            "depths": (depth,),
            "size_fractions": (1.0,),
            "max_positions": 1,
        }
        if self.adapt_gates and self.global_n >= 8:
            # Soften gates when recent markouts are healthy; tighten when weak.
            if self.global_ewma > 5.0:
                kwargs["rv_quantile"] = max(0.40, self.base_rv_quantile - 0.08)
                kwargs["min_dd_to_arm"] = max(0.003, self.base_min_dd - 0.003)
            elif self.global_ewma < -5.0:
                kwargs["rv_quantile"] = min(0.75, self.base_rv_quantile + 0.10)
                kwargs["min_dd_to_arm"] = min(0.015, self.base_min_dd + 0.004)
        return base.with_updates(**kwargs)


@dataclass(slots=True)
class OnlineBacktestResult:
    fixed: BacktestResult
    online: BacktestResult
    state: OnlineState
    train_end_i: int
    depth_path: np.ndarray


def run_online_backtest(
    bars: DenseBars,
    *,
    base: StinkParams | None = None,
    state: OnlineState | None = None,
    train_end_ts: int | None = None,
    update_during_test: bool = True,
) -> OnlineBacktestResult:
    """Walk-forward online depth adapter vs fixed ``base`` params.

    If ``train_end_ts`` is set, online stats warm up on bars with ``ts < train_end_ts``
    (still trading / updating), and the reported online metrics are computed on the
    full path (same as fixed) for apples-to-apples equity — see ``slice_metrics``.
    """
    p0 = base or tuned_params()
    p0.validate()
    st = state or OnlineState(
        base_rv_quantile=p0.rv_quantile,
        base_min_dd=p0.min_dd_to_arm,
    )
    fixed = run_backtest(bars, p0)

    # Online path: re-implement fill loop with per-bar adapted params.
    online = _run_online_loop(
        bars,
        p0,
        st,
        train_end_ts=train_end_ts,
        update_during_test=update_during_test,
    )
    return OnlineBacktestResult(
        fixed=fixed,
        online=online.result,
        state=st,
        train_end_i=online.train_end_i,
        depth_path=online.depth_path,
    )


@dataclass(slots=True)
class _OnlineLoopOut:
    result: BacktestResult
    train_end_i: int
    depth_path: np.ndarray


def _run_online_loop(
    bars: DenseBars,
    base: StinkParams,
    st: OnlineState,
    *,
    train_end_ts: int | None,
    update_during_test: bool,
) -> _OnlineLoopOut:
    n = len(bars)
    if n == 0:
        empty = run_backtest(bars, base)
        return _OnlineLoopOut(empty, 0, np.empty(0, dtype=np.float64))

    bm = max(1, int(bars.bar_minutes))
    # Features for gates use base windows; depth/gates adapt per bar via params.
    feat = _compute_features(bars, base)
    warmup_bars = _minutes_to_bars(base.warmup_m, bm)
    fee = base.fee_bps * 1e-4

    train_end_i = n
    if train_end_ts is not None:
        train_end_i = int(np.searchsorted(bars.ts, int(train_end_ts), side="left"))

    open_pos: list[Position] = []
    closed: list[Position] = []
    equity = np.zeros(n, dtype=np.float64)
    realized = 0.0
    in_mkt = 0
    depth_path = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        hour = int(feat.hours[i])
        p = st.adapted_params(base, hour)
        exit_bars = _minutes_to_bars(p.exit_horizon_m, bm)
        depth_path[i] = float(p.depths[0])

        still_open: list[Position] = []
        for pos in open_pos:
            exit_now = False
            reason = ""
            px = bars.close[i]
            if p.stop_loss is not None and bars.low[i] <= pos.fill_px * (1.0 - p.stop_loss):
                exit_now = True
                reason = "sl"
                px = pos.fill_px * (1.0 - p.stop_loss)
            elif p.take_profit is not None and bars.high[i] >= pos.fill_px * (1.0 + p.take_profit):
                exit_now = True
                reason = "tp"
                px = pos.fill_px * (1.0 + p.take_profit)
            elif i >= pos.exit_i:
                exit_now = True
                reason = "timeout"
                px = bars.close[i]

            if exit_now:
                notional_in = pos.fill_px * pos.size
                notional_out = px * pos.size
                pnl = (px - pos.fill_px) * pos.size - fee * (notional_in + notional_out)
                pos.exit_i = i
                pos.exit_px = float(px)
                pos.exit_reason = reason
                pos.pnl_usd = float(pnl)
                pos.pnl_bps = float(pnl / max(notional_in, 1e-12) * 1e4)
                realized += pos.pnl_usd
                closed.append(pos)
                in_train = i < train_end_i
                if in_train or update_during_test:
                    fill_hour = int(((bars.ts[pos.fill_i] % 86400) // 3600))
                    st.update(pos.depth, fill_hour, pos.pnl_bps)
            else:
                still_open.append(pos)
        open_pos = still_open

        if i >= warmup_bars and len(open_pos) < p.max_positions:
            ref = feat.ref_high[i]
            if np.isfinite(ref) and ref > 0:
                finite = feat.rv[np.isfinite(feat.rv)]
                rv_thr = (
                    float(np.quantile(finite, p.rv_quantile)) if finite.size else np.inf
                )
                f2 = _Features(
                    ref_high=feat.ref_high,
                    rv=feat.rv,
                    rv_thr=rv_thr,
                    sell_share5=feat.sell_share5,
                    sell_ratio=feat.sell_ratio,
                    hours=feat.hours,
                    flow_vol5=feat.flow_vol5,
                )
                close = float(bars.close[i])
                if (
                    vol_ok(i, f2, p)
                    and dd_ok(i, close, f2, p)
                    and ((not p.sell_flow_arm) or sell_flow_ok(i, f2, p))
                ):
                    depth = float(p.depths[0])
                    limit = ref * (1.0 - depth)
                    if bars.low[i] <= limit:
                        open_risk = open_book_risk_usd(
                            [(pos.size, pos.fill_px) for pos in open_pos], p
                        )
                        rv_i = float(f2.rv[i]) if np.isfinite(f2.rv[i]) else float("nan")
                        dec = compute_size(
                            p,
                            limit_px=float(limit),
                            mid_px=close,
                            depth=depth,
                            size_fraction=float(p.size_fractions[0]),
                            hour=hour,
                            rv=rv_i,
                            rv_thr=float(f2.rv_thr),
                            n_open=len(open_pos),
                            open_risk_usd=open_risk,
                        )
                        if dec.size > 0:
                            open_pos.append(
                                Position(
                                    fill_i=i,
                                    fill_px=float(limit),
                                    size=dec.size,
                                    depth=depth,
                                    exit_i=min(i + exit_bars, n - 1),
                                )
                            )

        mtm = realized
        for pos in open_pos:
            mtm += (bars.close[i] - pos.fill_px) * pos.size
        equity[i] = mtm
        if open_pos:
            in_mkt += 1

    if open_pos:
        i = n - 1
        for pos in open_pos:
            px = float(bars.close[i])
            notional_in = pos.fill_px * pos.size
            notional_out = px * pos.size
            pnl = (px - pos.fill_px) * pos.size - fee * (notional_in + notional_out)
            pos.exit_i = i
            pos.exit_px = px
            pos.exit_reason = "eod"
            pos.pnl_usd = float(pnl)
            pos.pnl_bps = float(pnl / max(notional_in, 1e-12) * 1e4)
            realized += pos.pnl_usd
            closed.append(pos)
            st.update(pos.depth, int(((bars.ts[pos.fill_i] % 86400) // 3600)), pos.pnl_bps)
        open_pos = []
        equity[-1] = realized

    pnl_usd = np.asarray([c.pnl_usd for c in closed], dtype=np.float64)
    pnl_bps = np.asarray([c.pnl_bps for c in closed], dtype=np.float64)
    depths_f = np.asarray([c.depth for c in closed], dtype=np.float64)
    holds = np.asarray([max(0, c.exit_i - c.fill_i) for c in closed], dtype=np.float64)
    fills = len(closed)
    wins = int(np.sum(pnl_usd > 0)) if fills else 0
    losses = int(np.sum(pnl_usd <= 0)) if fills else 0
    win_rate = wins / fills if fills else 0.0
    avg_bps = float(np.mean(pnl_bps)) if fills else 0.0
    std_bps = float(np.std(pnl_bps, ddof=1)) if fills > 1 else 0.0
    sharpe = (avg_bps / std_bps * np.sqrt(fills)) if std_bps > 1e-12 else 0.0
    peak = np.maximum.accumulate(equity) if n else equity
    dd = equity - peak
    max_dd = float(dd.min()) if n else 0.0

    sizes = np.asarray([c.size for c in closed], dtype=np.float64)
    notionals = np.asarray([c.size * c.fill_px for c in closed], dtype=np.float64)
    risks = np.asarray(
        [position_risk_usd(c.size, c.fill_px, base) for c in closed], dtype=np.float64
    )
    res = BacktestResult(
        params=base,
        pair=bars.pair,
        n_bars=n,
        fills=fills,
        wins=wins,
        losses=losses,
        win_rate=float(win_rate),
        net_pnl_usd=float(pnl_usd.sum()) if fills else 0.0,
        net_pnl_bps=float(pnl_bps.sum()) if fills else 0.0,
        avg_pnl_bps=avg_bps,
        sharpe_like=float(sharpe),
        max_dd_usd=max_dd,
        avg_hold_m=float(np.mean(holds) * bm) if fills else 0.0,
        time_in_market=float(in_mkt / n) if n else 0.0,
        fill_depths=depths_f,
        trade_pnl_bps=pnl_bps,
        trade_pnl_usd=pnl_usd,
        equity_usd=equity,
        equity_ts=bars.ts,
        positions=closed,
        avg_risk_usd=float(np.mean(risks)) if fills else 0.0,
        avg_size=float(np.mean(sizes)) if fills else 0.0,
        avg_notional=float(np.mean(notionals)) if fills else 0.0,
    )
    res.score = score_result(res)
    return _OnlineLoopOut(res, train_end_i, depth_path)


def slice_result(res: BacktestResult, bars: DenseBars, start_i: int) -> dict[str, float | int]:
    """Metrics for positions with fill_i >= start_i (OOS window)."""
    pos = [p for p in res.positions if p.fill_i >= start_i]
    if not pos:
        return {
            "fills": 0,
            "win_rate": 0.0,
            "net_pnl_usd": 0.0,
            "avg_pnl_bps": 0.0,
            "sharpe_like": 0.0,
            "max_dd_usd": 0.0,
        }
    pnl_usd = np.asarray([p.pnl_usd for p in pos], dtype=np.float64)
    pnl_bps = np.asarray([p.pnl_bps for p in pos], dtype=np.float64)
    fills = len(pos)
    wins = int(np.sum(pnl_usd > 0))
    avg_bps = float(np.mean(pnl_bps))
    std_bps = float(np.std(pnl_bps, ddof=1)) if fills > 1 else 0.0
    sharpe = (avg_bps / std_bps * np.sqrt(fills)) if std_bps > 1e-12 else 0.0
    # Equity slice from start_i
    eq = res.equity_usd[start_i:] - res.equity_usd[start_i]
    peak = np.maximum.accumulate(eq)
    max_dd = float((eq - peak).min()) if len(eq) else 0.0
    return {
        "fills": fills,
        "win_rate": wins / fills,
        "net_pnl_usd": float(pnl_usd.sum()),
        "avg_pnl_bps": avg_bps,
        "sharpe_like": float(sharpe),
        "max_dd_usd": max_dd,
    }


def walk_forward_online(
    bars: DenseBars,
    *,
    train_end: str | int = "2026-02-01",
    base: StinkParams | None = None,
    seed: int = 7,
) -> tuple[OnlineBacktestResult, dict[str, dict[str, float | int]]]:
    """Jan (or until train_end) warm-up vs Feb/Mar OOS comparison."""
    from stink_quoter.data.kraken import _to_unix

    te = _to_unix(train_end)
    assert te is not None
    st = OnlineState(rng=np.random.default_rng(seed))
    out = run_online_backtest(bars, base=base or tuned_params(), state=st, train_end_ts=te)
    oos = {
        "fixed_oos": slice_result(out.fixed, bars, out.train_end_i),
        "online_oos": slice_result(out.online, bars, out.train_end_i),
        "fixed_full": {
            "fills": out.fixed.fills,
            "win_rate": out.fixed.win_rate,
            "net_pnl_usd": out.fixed.net_pnl_usd,
            "avg_pnl_bps": out.fixed.avg_pnl_bps,
            "sharpe_like": out.fixed.sharpe_like,
            "max_dd_usd": out.fixed.max_dd_usd,
        },
        "online_full": {
            "fills": out.online.fills,
            "win_rate": out.online.win_rate,
            "net_pnl_usd": out.online.net_pnl_usd,
            "avg_pnl_bps": out.online.avg_pnl_bps,
            "sharpe_like": out.online.sharpe_like,
            "max_dd_usd": out.online.max_dd_usd,
        },
    }
    return out, oos
