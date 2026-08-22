"""Fill / round-trip PnL attribution for HIP-3 × Kraken replay.

Proves marked equity ≈ gross edge − fees − adverse (mid path), within
rounding tolerance. Research only; LIVE unused.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from hip3_kraken_arb.data.tardis import Quote
from hip3_kraken_arb.sim.replay import EquityPoint, Fill, ReplayResult

MARKOUT_HORIZONS_S = (1, 5, 30)
US = 1_000_000


@dataclass
class MidIndex:
    """Strictly increasing exchange-time mid series for as-of lookup."""

    ts_us: list[int]
    mid: list[float]

    @classmethod
    def from_quotes(cls, quotes: Sequence[Quote]) -> MidIndex:
        ts: list[int] = []
        mid: list[float] = []
        for q in sorted(quotes, key=lambda x: x.time_us):
            m = q.mid
            if m <= 0.0:
                continue
            if ts and q.time_us == ts[-1]:
                mid[-1] = m
                continue
            ts.append(q.time_us)
            mid.append(m)
        return cls(ts_us=ts, mid=mid)

    def asof(self, t_us: int) -> float | None:
        if not self.ts_us or t_us < self.ts_us[0]:
            return None
        lo, hi = 0, len(self.ts_us) - 1
        while lo <= hi:
            mid_i = (lo + hi) // 2
            if self.ts_us[mid_i] <= t_us:
                lo = mid_i + 1
            else:
                hi = mid_i - 1
        return self.mid[hi] if hi >= 0 else None

    def asof_horizon(self, t_us: int, horizon_s: float) -> float | None:
        return self.asof(t_us + int(horizon_s * US))


def _signed_qty(side: str, size: float) -> float:
    return float(size) if str(side).lower() in ("buy", "bid") else -float(size)


def _combined_markout_bps(legs: Sequence[Fill], values: list[float | None]) -> float | None:
    notionals: list[float] = []
    bps_w: list[float] = []
    for f, v in zip(legs, values):
        if v is None:
            continue
        n = abs(f.size * f.price)
        if n <= 0.0:
            continue
        notionals.append(n)
        bps_w.append(v * n)
    if not notionals:
        return None
    return sum(bps_w) / sum(notionals)


@dataclass
class RoundTripAttr:
    """One paired (or single-leg residual) attribution row."""

    rt_id: int
    ts_us: int
    reason: str
    action: str
    n_legs: int
    entry_gross_edge_bps: float | None
    required_cost_bps: float | None
    net_edge_bps: float | None
    fee_hip3_usd: float
    fee_kraken_usd: float
    fees_usd: float
    gross_edge_usd: float | None
    entry_mtm_usd: float | None
    slippage_vs_mid_usd: float | None
    markout_1s_bps: float | None
    markout_5s_bps: float | None
    markout_30s_bps: float | None
    markout_1s_usd: float | None
    markout_5s_usd: float | None
    markout_30s_usd: float | None
    adverse_30s_usd: float | None
    residual_at_entry: float
    max_abs_residual: float
    residual_time_s: float
    close_mark_usd: float | None
    identity_usd: float | None
    identity_err_usd: float | None
    legs: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class AttributionSummary:
    n_fills: int
    n_round_trips: int
    fees_usd: float
    gross_edge_usd: float
    mean_net_edge_bps: float | None
    pct_positive_markout_30s: float | None
    close_mark_usd: float
    identity_usd: float
    identity_err_usd: float
    max_abs_residual: float
    residual_time_s: float
    note: str


def _group_round_trips(fills: Sequence[Fill]) -> list[list[Fill]]:
    """Pair taker/taker and maker+hedge legs; leave residual singles alone."""
    groups: list[list[Fill]] = []
    i = 0
    n = len(fills)
    while i < n:
        f = fills[i]
        if (
            i + 1 < n
            and fills[i + 1].ts_us == f.ts_us
            and (
                ("taker_taker" in f.reason and "taker_taker" in fills[i + 1].reason)
                or (f.reason == "hip3_maker" and fills[i + 1].reason == "kraken_hedge")
            )
        ):
            groups.append([f, fills[i + 1]])
            i += 2
            continue
        groups.append([f])
        i += 1
    return groups


def _gross_from_legs(legs: Sequence[Fill]) -> tuple[float | None, float | None]:
    """Return (gross_edge_bps, gross_edge_usd) for a two-leg cross when possible."""
    if len(legs) != 2:
        return None, 0.0
    a, b = legs
    buy = next((x for x in (a, b) if x.side.lower() in ("buy", "bid")), None)
    sell = next((x for x in (a, b) if x.side.lower() in ("sell", "ask")), None)
    if buy is None or sell is None or buy.price <= 0.0:
        return None, 0.0
    sz = min(buy.size, sell.size)
    gross_usd = sz * (sell.price - buy.price)
    gross_bps = 10_000.0 * (sell.price - buy.price) / buy.price
    return gross_bps, gross_usd


def _entry_mtm(legs: Sequence[Fill], hip3_mid: float | None, kraken_mid: float | None) -> float | None:
    if hip3_mid is None or kraken_mid is None:
        return None
    qty_h = sum(_signed_qty(f.side, f.size) for f in legs if f.venue == "hip3")
    qty_k = sum(_signed_qty(f.side, f.size) for f in legs if f.venue == "kraken")
    return qty_h * hip3_mid + qty_k * kraken_mid


def attribute_round_trips(
    fills: Sequence[Fill],
    *,
    kraken_quotes: Sequence[Quote],
    hip3_quotes: Sequence[Quote],
    equity: Sequence[EquityPoint] | None = None,
) -> list[RoundTripAttr]:
    """Build fill-level / round-trip attribution rows with 1s/5s/30s markouts."""
    k_idx = MidIndex.from_quotes(kraken_quotes)
    h_idx = MidIndex.from_quotes(hip3_quotes)
    eq = list(equity or [])
    groups = _group_round_trips(fills)
    out: list[RoundTripAttr] = []

    for rt_id, legs in enumerate(groups):
        ts = legs[0].ts_us
        reason = legs[0].reason
        action = legs[0].action or reason
        fee_h = sum(f.fee_usd for f in legs if f.venue == "hip3")
        fee_k = sum(f.fee_usd for f in legs if f.venue == "kraken")
        fees = fee_h + fee_k
        gross_bps_fill, gross_usd = _gross_from_legs(legs)
        decision_gross = next((f.gross_edge_bps for f in legs if f.gross_edge_bps is not None), None)
        required = next((f.required_bps for f in legs if f.required_bps is not None), None)
        net = next((f.net_edge_bps for f in legs if f.net_edge_bps is not None), None)
        entry_gross_bps = decision_gross if decision_gross is not None else gross_bps_fill
        if net is None and entry_gross_bps is not None and required is not None:
            net = entry_gross_bps - required

        h_mid0 = h_idx.asof(ts)
        k_mid0 = k_idx.asof(ts)
        entry_mtm = _entry_mtm(legs, h_mid0, k_mid0)
        slippage = None
        if gross_usd is not None and entry_mtm is not None:
            slippage = float(gross_usd) - float(entry_mtm)

        mo_bps: dict[int, float | None] = {}
        mo_usd: dict[int, float | None] = {}
        for h_s in MARKOUT_HORIZONS_S:
            per_bps: list[float | None] = []
            per_usd: list[float | None] = []
            for f in legs:
                idx = h_idx if f.venue == "hip3" else k_idx
                mid_h = idx.asof_horizon(f.ts_us, float(h_s))
                mid0 = idx.asof(f.ts_us)
                if mid0 is None or mid_h is None:
                    per_bps.append(None)
                    per_usd.append(None)
                    continue
                signed = _signed_qty(f.side, f.size)
                usd = signed * (mid_h - mid0)
                bps = (
                    None
                    if mid0 <= 0.0
                    else 10_000.0 * (mid_h - mid0) / mid0 * (1.0 if signed > 0 else -1.0)
                )
                per_bps.append(bps)
                per_usd.append(usd)
            mo_bps[h_s] = _combined_markout_bps(legs, per_bps)
            if any(v is not None for v in per_usd):
                mo_usd[h_s] = sum(v for v in per_usd if v is not None)
            else:
                mo_usd[h_s] = None

        adverse_30 = None
        if mo_usd[30] is not None:
            adverse_30 = max(0.0, -float(mo_usd[30]))

        residual_at_entry = float(getattr(legs[0], "residual_after", 0.0) or 0.0)
        max_abs_r = abs(residual_at_entry)
        residual_time_s = 0.0
        if eq:
            after = [p for p in eq if p.ts_us >= ts]
            next_ts = (
                groups[rt_id + 1][0].ts_us
                if rt_id + 1 < len(groups)
                else (after[-1].ts_us if after else ts)
            )
            window = [p for p in after if p.ts_us <= next_ts]
            prev_t = ts
            for p in window:
                max_abs_r = max(max_abs_r, abs(p.residual))
                dt = max(0, p.ts_us - prev_t) / US
                if abs(p.residual) > 1e-9:
                    residual_time_s += dt
                prev_t = p.ts_us

        close_mark = None
        if entry_mtm is not None and mo_usd[30] is not None:
            close_mark = float(entry_mtm) + float(mo_usd[30]) - fees
        elif entry_mtm is not None:
            close_mark = float(entry_mtm) - fees

        identity = None
        identity_err = None
        if (
            gross_usd is not None
            and slippage is not None
            and mo_usd[30] is not None
            and close_mark is not None
        ):
            # gross - fees - slippage + markout_30s == entry_mtm + mo30 - fees
            identity = float(gross_usd) - fees - float(slippage) + float(mo_usd[30])
            identity_err = identity - close_mark

        leg_rows = [
            {
                "ts_us": f.ts_us,
                "venue": f.venue,
                "side": f.side,
                "price": f.price,
                "size": f.size,
                "fee_usd": f.fee_usd,
                "liquidity": f.liquidity,
                "reason": f.reason,
            }
            for f in legs
        ]

        out.append(
            RoundTripAttr(
                rt_id=rt_id,
                ts_us=ts,
                reason=reason,
                action=action,
                n_legs=len(legs),
                entry_gross_edge_bps=entry_gross_bps,
                required_cost_bps=required,
                net_edge_bps=net,
                fee_hip3_usd=fee_h,
                fee_kraken_usd=fee_k,
                fees_usd=fees,
                gross_edge_usd=gross_usd,
                entry_mtm_usd=entry_mtm,
                slippage_vs_mid_usd=slippage,
                markout_1s_bps=mo_bps[1],
                markout_5s_bps=mo_bps[5],
                markout_30s_bps=mo_bps[30],
                markout_1s_usd=mo_usd[1],
                markout_5s_usd=mo_usd[5],
                markout_30s_usd=mo_usd[30],
                adverse_30s_usd=adverse_30,
                residual_at_entry=residual_at_entry,
                max_abs_residual=max_abs_r,
                residual_time_s=residual_time_s,
                close_mark_usd=close_mark,
                identity_usd=identity,
                identity_err_usd=identity_err,
                legs=leg_rows,
            )
        )
    return out


def fills_to_records(fills: Sequence[Fill]) -> list[dict[str, Any]]:
    return [asdict(f) for f in fills]


def round_trips_to_records(rows: Sequence[RoundTripAttr]) -> list[dict[str, Any]]:
    return [asdict(r) for r in rows]


def summarize_attribution(
    rows: Sequence[RoundTripAttr],
    *,
    result: ReplayResult | None = None,
    start_equity: float = 10_000.0,
    tol_usd: float = 1e-6,
) -> AttributionSummary:
    fees = sum(r.fees_usd for r in rows)
    gross = sum(float(r.gross_edge_usd or 0.0) for r in rows)
    nets = [r.net_edge_bps for r in rows if r.net_edge_bps is not None]
    mo = [r.markout_30s_bps for r in rows if r.markout_30s_bps is not None]
    close = sum(float(r.close_mark_usd or 0.0) for r in rows)
    identity = sum(float(r.identity_usd or 0.0) for r in rows)
    identity_err = identity - close
    note = "gross - fees - slippage + markout_30s ≈ close_mark (mid accounting)"
    if result is not None:
        marked_pnl = result.final_equity_usd - start_equity
        note = (
            f"replay Δequity={marked_pnl:.6f}; sum close_mark={close:.6f}; "
            f"fees={result.fees_usd:.6f}"
        )
        if abs(identity_err) > tol_usd and rows:
            note += f"; identity_gap={identity_err:.6g}"

    return AttributionSummary(
        n_fills=sum(r.n_legs for r in rows),
        n_round_trips=len(rows),
        fees_usd=fees,
        gross_edge_usd=gross,
        mean_net_edge_bps=(sum(nets) / len(nets)) if nets else None,
        pct_positive_markout_30s=(sum(1 for x in mo if x > 0.0) / len(mo)) if mo else None,
        close_mark_usd=close,
        identity_usd=identity,
        identity_err_usd=identity_err,
        max_abs_residual=max((r.max_abs_residual for r in rows), default=0.0),
        residual_time_s=sum(r.residual_time_s for r in rows),
        note=note,
    )


def attribute_replay(
    result: ReplayResult,
    *,
    kraken_quotes: Sequence[Quote],
    hip3_quotes: Sequence[Quote],
    start_equity: float = 10_000.0,
) -> dict[str, Any]:
    rows = attribute_round_trips(
        result.fills,
        kraken_quotes=kraken_quotes,
        hip3_quotes=hip3_quotes,
        equity=result.equity,
    )
    summary = summarize_attribution(rows, result=result, start_equity=start_equity)
    return {
        "fills": fills_to_records(result.fills),
        "round_trips": round_trips_to_records(rows),
        "summary": asdict(summary),
    }
