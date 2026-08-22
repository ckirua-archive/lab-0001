"""Session / inventory PnL snapshots for the Deribit MM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from deribit_mm.strategy.fees import FeeSchedule


def _f(row: Mapping[str, Any] | None, *keys: str, default: float | None = None) -> float | None:
    if not row:
        return default
    for k in keys:
        if k in row and row[k] is not None:
            try:
                return float(row[k])
            except (TypeError, ValueError):
                continue
    return default


@dataclass(frozen=True)
class PnlSnapshot:
    equity_btc: float | None
    balance_btc: float | None
    available_btc: float | None
    session_upl_btc: float | None
    total_pl_btc: float | None
    delta_total: float | None
    # Futures inventory mark-to-market from positions()
    pos_upl_btc: float | None
    pos_rpnl_btc: float | None
    pos_total_pl_btc: float | None
    net_delta_btc: float
    equity_btc_init: float | None
    session_pnl_btc: float | None  # equity - equity_init (fee-inclusive)
    day_key: str | None  # UTC YYYY-MM-DD for daily_pnl baseline
    day_open_equity_btc: float | None
    daily_pnl_btc: float | None  # equity - day_open_equity (fee-inclusive)
    fees_est_btc: float | None  # estimated fee drag (maker on |Δsize|)
    fee_balance_btc: float | None
    maker_fee_bps: float | None
    taker_fee_bps: float | None

    def log_line(self) -> str:
        def fmt(v: float | None, nd: int = 8) -> str:
            return f"{v:.{nd}f}" if v is not None else "n/a"

        return (
            "pnl "
            f"equity={fmt(self.equity_btc)} "
            f"session_upl={fmt(self.session_upl_btc)} "
            f"total_pl={fmt(self.total_pl_btc)} "
            f"session_pnl={fmt(self.session_pnl_btc)} "
            f"daily_pnl={fmt(self.daily_pnl_btc)} "
            f"fees_est={fmt(self.fees_est_btc)} "
            f"maker_bps={fmt(self.maker_fee_bps, 2)} "
            f"taker_bps={fmt(self.taker_fee_bps, 2)} "
            f"pos_upl={fmt(self.pos_upl_btc)} "
            f"pos_rpnl={fmt(self.pos_rpnl_btc)} "
            f"delta={fmt(self.net_delta_btc, 6)} "
            f"acct_delta={fmt(self.delta_total, 6)}"
        )


def positions_pnl(
    positions: Sequence[Mapping[str, Any]] | None,
) -> tuple[float, float, float, float]:
    """Return (net_delta, floating_upl, realized, total_pl) from position rows."""
    net = 0.0
    upl = 0.0
    rpnl = 0.0
    total = 0.0
    for p in positions or []:
        if not isinstance(p, Mapping):
            continue
        sc = _f(p, "size_currency")
        if sc is None:
            size = _f(p, "size") or 0.0
            # size on BTC futures is USD; skip delta if no size_currency
            sc = 0.0 if abs(size) > 1.0 else size
        net += float(sc or 0.0)
        fu = _f(p, "floating_profit_loss", "unrealized_profit_loss") or 0.0
        rz = _f(p, "realized_profit_loss") or 0.0
        tp = _f(p, "total_profit_loss")
        if tp is None:
            tp = fu + rz
        upl += fu
        rpnl += rz
        total += float(tp)
    return net, upl, rpnl, total


def position_sizes_btc(
    positions: Sequence[Mapping[str, Any]] | None,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for p in positions or []:
        if not isinstance(p, Mapping):
            continue
        name = str(p.get("instrument_name") or "")
        if not name:
            continue
        sc = _f(p, "size_currency")
        if sc is None:
            continue
        out[name] = float(sc)
    return out


def estimate_fee_delta_btc(
    prev_sizes: Mapping[str, float],
    curr_sizes: Mapping[str, float],
    fees: FeeSchedule,
    *,
    taker: bool = False,
) -> float:
    """Estimate fees on absolute size_currency changes (maker by default)."""
    names = set(prev_sizes) | set(curr_sizes)
    total = 0.0
    for n in names:
        d = abs(float(curr_sizes.get(n, 0.0)) - float(prev_sizes.get(n, 0.0)))
        if d > 0:
            total += fees.fee_btc_on_size(d, taker=taker)
    return total


def snapshot_from_account(
    account: Mapping[str, Any] | None,
    positions: Sequence[Mapping[str, Any]] | None,
    *,
    equity_btc_init: float | None = None,
    fees_est_btc: float | None = None,
    fees: FeeSchedule | None = None,
    day_key: str | None = None,
    day_open_equity_btc: float | None = None,
    daily_pnl_btc: float | None = None,
) -> PnlSnapshot:
    net, upl, rpnl, total_pos = positions_pnl(positions)
    eq = _f(account, "equity")
    session_pnl = None
    if eq is not None and equity_btc_init is not None:
        session_pnl = eq - float(equity_btc_init)
    if daily_pnl_btc is None and eq is not None and day_open_equity_btc is not None:
        daily_pnl_btc = eq - float(day_open_equity_btc)
    sched = fees or FeeSchedule()
    return PnlSnapshot(
        equity_btc=eq,
        balance_btc=_f(account, "balance"),
        available_btc=_f(account, "available_funds", "available_withdrawal_funds"),
        session_upl_btc=_f(account, "session_upl"),
        total_pl_btc=_f(account, "total_pl"),
        delta_total=_f(account, "delta_total"),
        pos_upl_btc=upl,
        pos_rpnl_btc=rpnl,
        pos_total_pl_btc=total_pos,
        net_delta_btc=net,
        equity_btc_init=equity_btc_init,
        session_pnl_btc=session_pnl,
        day_key=day_key,
        day_open_equity_btc=day_open_equity_btc,
        daily_pnl_btc=daily_pnl_btc,
        fees_est_btc=fees_est_btc,
        fee_balance_btc=_f(account, "fee_balance"),
        maker_fee_bps=sched.maker_fee_bps,
        taker_fee_bps=sched.taker_fee_bps,
    )
