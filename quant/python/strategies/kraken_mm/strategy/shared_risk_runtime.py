"""Live OE wiring for SharedRiskAggregator (account-level BTC+ETH).

Both kraken-mm and kraken-mm-eth share one flock-backed budget epoch so
order-entry decisions serialize on a single gateway snapshot. Independent
local snapshots alone cannot close the simultaneous-fill race; this module
is the minimal dual-process coordinator from SHARED_BTC_ETH_RISK.md.

Residual gap: fills that land between snapshot and venue ack are still
racy -- the flock only serializes OE decisions, not exchange matching.
"""

from __future__ import annotations

import fcntl
import json
import logging
import math
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from kraken_mm.strategy.instruments import parse_underlying
from kraken_mm.strategy.portfolio import position_size_coin
from kraken_mm.strategy.shared_risk import (
    OrderExposure,
    RiskDecision,
    SharedRiskAggregator,
    SharedRiskConfig,
    estimate_soft_reservation_usd,
)

log = logging.getLogger("kraken_mm.shared_risk")

DEFAULT_STATE_PATH = "~/.local/state/kraken-mm/shared_risk_state.json"
DEFAULT_EPOCH_PATH = "~/.local/state/kraken-mm/shared_risk_epoch.json"
DEFAULT_LOCK_PATH = "~/.local/state/kraken-mm/shared_risk.lock"

_BTC_SOFT_NET = 0.0006
_BTC_CLIP = 0.0001
_BTC_LAYERS = 2
_BTC_LEGS = 3
_ETH_SOFT_NET = 0.005
_ETH_CLIP = 0.002
_ETH_LAYERS = 1
_ETH_LEGS = 2
_UTIL_FRAC = 0.70
_CORR_HAIRCUT = 1.5


def shared_risk_enabled() -> bool:
    raw = os.environ.get("KRAKEN_MM_SHARED_RISK", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _expand(path: str) -> Path:
    return Path(os.path.expanduser(path)).resolve()


def caps_from_soft_tier(
    equity_usd: float,
    *,
    btc_mid: float,
    eth_mid: float,
    base: SharedRiskConfig | None = None,
) -> SharedRiskConfig:
    """Size USD caps from soft-tier reservation + ETH room (doc formula)."""
    cfg = base or SharedRiskConfig.from_env()
    eq = max(0.0, float(equity_usd))
    util = eq * _UTIL_FRAC
    btc_mid = max(0.0, float(btc_mid))
    eth_mid = max(0.0, float(eth_mid))
    btc_soft = (
        estimate_soft_reservation_usd(
            "XBT", _BTC_SOFT_NET, _BTC_CLIP, _BTC_LAYERS, _BTC_LEGS, btc_mid
        )
        if btc_mid > 0.0
        else 0.0
    )
    eth_soft = (
        estimate_soft_reservation_usd(
            "ETH", _ETH_SOFT_NET, _ETH_CLIP, _ETH_LAYERS, _ETH_LEGS, eth_mid
        )
        if eth_mid > 0.0
        else 0.0
    )
    eth_room = max(0.0, util - btc_soft * _CORR_HAIRCUT)
    xbt_cap = max(btc_soft * _CORR_HAIRCUT, util * 0.45, 40.0)
    eth_cap = max(eth_room, eth_soft, 20.0) if eth_room > 0.0 else max(eth_soft, 15.0)
    gross = max(util, xbt_cap + min(eth_cap, eth_room if eth_room > 0.0 else eth_cap))
    corr = max(btc_soft * 1.25, util * 0.40, 60.0)

    und = dict(cfg.underlying_caps_usd)
    gross_out = float(cfg.gross_cap_usd)
    corr_out = float(cfg.correlated_delta_cap_usd)
    if not os.environ.get("KRAKEN_MM_SHARED_GROSS_USD", "").strip():
        gross_out = gross
    if not os.environ.get("KRAKEN_MM_SHARED_CORRELATED_DELTA_USD", "").strip():
        corr_out = corr
    if not os.environ.get("KRAKEN_MM_SHARED_XBT_USD", "").strip():
        und["XBT"] = xbt_cap
    if not os.environ.get("KRAKEN_MM_SHARED_ETH_USD", "").strip():
        und["ETH"] = eth_cap

    return replace(
        cfg,
        enabled=True,
        gross_cap_usd=gross_out,
        correlated_delta_cap_usd=corr_out,
        underlying_caps_usd=und,
        min_available_margin_usd=max(
            float(cfg.min_available_margin_usd),
            _env_float("KRAKEN_MM_SHARED_MIN_AVAILABLE_USD", 20.0),
        ),
        min_available_margin_frac=_env_float(
            "KRAKEN_MM_SHARED_MIN_AVAILABLE_FRAC", 0.15
        ),
        min_liquidation_headroom_usd=_env_float(
            "KRAKEN_MM_SHARED_MIN_LIQ_HEADROOM_USD", 15.0
        ),
    )


def _order_size(order: Mapping[str, Any]) -> float:
    for key in ("unfilledSize", "remaining_size", "qty", "size", "quantity"):
        raw = order.get(key)
        if raw is None or raw == "":
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val) and val > 0.0:
            return val
    return 0.0


def _order_side(order: Mapping[str, Any]) -> str:
    raw = str(order.get("side") or order.get("direction") or "").lower()
    if raw in {"buy", "bid", "long", "b"}:
        return "buy"
    if raw in {"sell", "ask", "short", "s"}:
        return "sell"
    return raw


def _order_reduce_only(order: Mapping[str, Any]) -> bool:
    raw = order.get("reduceOnly", order.get("reduce_only"))
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return False
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _order_id(order: Mapping[str, Any]) -> str:
    return str(order.get("order_id") or order.get("orderId") or "")


def positions_to_map(
    positions: Sequence[Mapping[str, Any]] | Mapping[str, float],
) -> dict[str, float]:
    if isinstance(positions, Mapping):
        return {str(k): float(v) for k, v in positions.items()}
    out: dict[str, float] = {}
    for row in positions:
        symbol = str(row.get("symbol") or row.get("instrument") or "")
        if symbol:
            out[symbol] = position_size_coin(row)
    return out


def orders_to_exposure(
    open_orders: Sequence[Mapping[str, Any]],
    *,
    exclude_order_id: str | None = None,
) -> list[OrderExposure]:
    out: list[OrderExposure] = []
    skip = str(exclude_order_id or "")
    for row in open_orders:
        if skip and _order_id(row) == skip:
            continue
        symbol = str(row.get("symbol") or row.get("instrument") or "")
        size = _order_size(row)
        side = _order_side(row)
        if not symbol or size <= 0.0 or side not in {"buy", "sell"}:
            continue
        out.append(
            OrderExposure(
                symbol=symbol,
                side=side,
                size=size,
                reduce_only=_order_reduce_only(row),
            )
        )
    return out


def marks_from_tickers_positions(
    tickers: Mapping[str, Any],
    positions: Sequence[Mapping[str, Any]],
    *,
    last_mids: Mapping[str, float] | None = None,
) -> dict[str, float]:
    marks: dict[str, float] = {}
    if last_mids:
        for sym, mid in last_mids.items():
            if float(mid) > 0.0:
                marks[str(sym)] = float(mid)
                und = parse_underlying(str(sym))
                if und and und not in marks:
                    marks[und] = float(mid)
    for sym, row in tickers.items():
        if not isinstance(row, dict):
            continue
        mid = float(row.get("mid") or 0.0)
        if mid <= 0.0:
            bid = float(row.get("bid") or 0.0)
            ask = float(row.get("ask") or 0.0)
            if bid > 0.0 and ask > 0.0:
                mid = 0.5 * (bid + ask)
        if mid > 0.0:
            marks[str(sym)] = mid
            und = parse_underlying(str(sym))
            if und and und not in marks:
                marks[und] = mid
    for row in positions:
        symbol = str(row.get("symbol") or "")
        if not symbol:
            continue
        px = float(row.get("mark_price") or row.get("price") or 0.0)
        if px > 0.0:
            marks.setdefault(symbol, px)
            und = parse_underlying(symbol)
            if und and und not in marks:
                marks[und] = px
    for und in ("XBT", "ETH"):
        if und not in marks:
            for key, val in marks.items():
                if parse_underlying(str(key)) == und and float(val) > 0.0:
                    marks[und] = float(val)
                    break
    return marks


@dataclass
class SharedRiskSnapshot:
    positions: dict[str, float]
    open_orders: list[OrderExposure]
    marks: dict[str, float]
    equity_usd: float
    available_margin_usd: float
    account_ts: float
    market_ts: dict[str, float]
    connected: bool
    epoch: int
    decision: RiskDecision | None = None


class SharedRiskGate:
    """Flock-serialized account risk gate shared by BTC + ETH runners."""

    def __init__(self, *, unit: str = "kraken-mm") -> None:
        self.unit = unit
        self.state_path = _expand(
            os.environ.get("KRAKEN_MM_SHARED_RISK_STATE", DEFAULT_STATE_PATH)
        )
        self.epoch_path = _expand(
            os.environ.get("KRAKEN_MM_SHARED_RISK_EPOCH", DEFAULT_EPOCH_PATH)
        )
        self.lock_path = _expand(
            os.environ.get("KRAKEN_MM_SHARED_RISK_LOCK", DEFAULT_LOCK_PATH)
        )
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.aggregator = SharedRiskAggregator(SharedRiskConfig.from_env())
        if self.state_path.is_file():
            try:
                self.aggregator.load_state(self.state_path)
            except Exception:
                log.warning(
                    "shared_risk state load failed path=%s",
                    self.state_path,
                    exc_info=True,
                )
        self._last: SharedRiskSnapshot | None = None
        self._last_log_mono = 0.0
        self._last_mode: str | None = None
        log.info(
            "shared_risk OE gate ON unit=%s state=%s epoch=%s lock=%s "
            "(flock budget-epoch; residual fill race between snap and ack)",
            self.unit,
            self.state_path,
            self.epoch_path,
            self.lock_path,
        )

    def _lock(self):
        fh = open(self.lock_path, "a+", encoding="utf-8")
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        return fh

    def _read_epoch(self) -> int:
        if not self.epoch_path.is_file():
            return 0
        try:
            raw = json.loads(self.epoch_path.read_text(encoding="utf-8"))
            return max(0, int(raw.get("epoch", 0)))
        except Exception:
            return 0

    def _write_epoch(self, epoch: int, decision: RiskDecision, equity: float) -> None:
        payload = {
            "epoch": int(epoch),
            "ts": time.time(),
            "unit": self.unit,
            "mode": decision.mode,
            "reasons": list(decision.reasons),
            "equity_usd": float(equity),
            "gross_usd": float(decision.metrics.gross_usd),
            "correlated_delta_usd": float(decision.metrics.correlated_delta_usd),
            "delta_usd": dict(decision.metrics.delta_usd),
        }
        tmp = self.epoch_path.with_suffix(self.epoch_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        tmp.replace(self.epoch_path)

    @staticmethod
    def _margin_fields(margin: Mapping[str, Any] | None) -> tuple[float, float]:
        if not isinstance(margin, Mapping):
            return 0.0, 0.0
        try:
            equity = float(margin.get("portfolio_value") or 0.0)
        except (TypeError, ValueError):
            equity = 0.0
        try:
            available = float(margin.get("available_margin") or 0.0)
        except (TypeError, ValueError):
            available = 0.0
        return equity, available

    def refresh(
        self,
        *,
        positions: Sequence[Mapping[str, Any]],
        open_orders: Sequence[Mapping[str, Any]],
        tickers: Mapping[str, Any],
        margin: Mapping[str, Any] | None,
        connected: bool,
        last_mids: Mapping[str, float] | None = None,
        bump_epoch: bool = False,
    ) -> SharedRiskSnapshot:
        now = time.time()
        pos_map = positions_to_map(positions)
        marks = marks_from_tickers_positions(
            tickers, positions, last_mids=last_mids
        )
        equity, available = self._margin_fields(margin)
        exposures = orders_to_exposure(open_orders)
        market_ts = {
            und: now for und in ("XBT", "ETH") if float(marks.get(und, 0.0)) > 0.0
        }

        with self._lock() as _fh:
            self.aggregator.config = caps_from_soft_tier(
                equity,
                btc_mid=float(marks.get("XBT") or 0.0),
                eth_mid=float(marks.get("ETH") or 0.0),
                base=SharedRiskConfig.from_env(),
            )
            epoch = self._read_epoch()
            if bump_epoch:
                epoch += 1
            decision = self.aggregator.evaluate(
                positions=pos_map,
                marks=marks,
                equity_usd=equity,
                available_margin_usd=available if available > 0.0 else None,
                open_orders=exposures,
                now=now,
                market_ts=market_ts or None,
                account_ts=now,
                connected=connected,
            )
            self._write_epoch(epoch, decision, equity)
            try:
                self.aggregator.save_state(self.state_path)
            except Exception:
                log.debug("shared_risk state save failed", exc_info=True)

        snap = SharedRiskSnapshot(
            positions=pos_map,
            open_orders=exposures,
            marks=marks,
            equity_usd=equity,
            available_margin_usd=available,
            account_ts=now,
            market_ts=market_ts,
            connected=connected,
            epoch=epoch,
            decision=decision,
        )
        self._last = snap
        self._maybe_log(snap)
        return snap

    def _maybe_log(self, snap: SharedRiskSnapshot) -> None:
        decision = snap.decision
        if decision is None:
            return
        now_m = time.monotonic()
        mode_changed = decision.mode != self._last_mode
        if not mode_changed and (now_m - self._last_log_mono) < 15.0:
            return
        self._last_log_mono = now_m
        self._last_mode = decision.mode
        m = decision.metrics
        cfg = self.aggregator.config
        log.info(
            "shared_risk active=1 unit=%s epoch=%d mode=%s reasons=%s "
            "equity=%.2f avail=%.2f gross=%.2f corr_delta=%.2f "
            "delta_xbt=%.2f delta_eth=%.2f caps_gross=%.1f caps_corr=%.1f "
            "caps_xbt=%.1f caps_eth=%.1f withdraw=%s cancel_all=%s",
            self.unit,
            snap.epoch,
            decision.mode,
            ",".join(decision.reasons) if decision.reasons else "-",
            snap.equity_usd,
            snap.available_margin_usd,
            m.gross_usd,
            m.correlated_delta_usd,
            float(m.delta_usd.get("XBT", 0.0)),
            float(m.delta_usd.get("ETH", 0.0)),
            float(cfg.gross_cap_usd),
            float(cfg.correlated_delta_cap_usd),
            float(cfg.underlying_caps_usd.get("XBT", 0.0)),
            float(cfg.underlying_caps_usd.get("ETH", 0.0)),
            dict(decision.withdraw_add_sides),
            int(decision.cancel_all),
        )

    def permits(
        self,
        *,
        symbol: str,
        side: str,
        size: float,
        reduce_only: bool,
        positions: Sequence[Mapping[str, Any]] | Mapping[str, float],
        open_orders: Sequence[Mapping[str, Any]],
        tickers: Mapping[str, Any],
        margin: Mapping[str, Any] | None,
        connected: bool,
        last_mids: Mapping[str, float] | None = None,
        replace_order_id: str | None = None,
    ) -> tuple[bool, str, RiskDecision | None]:
        """Serialize OE decision under flock; bump epoch on permit."""
        now = time.time()
        if isinstance(positions, Mapping):
            pos_map = positions_to_map(positions)
            pos_seq: Sequence[Mapping[str, Any]] = ()
        else:
            pos_seq = positions
            pos_map = positions_to_map(positions)

        marks = marks_from_tickers_positions(
            tickers, pos_seq, last_mids=last_mids
        )
        equity, available = self._margin_fields(margin)
        order = OrderExposure(
            symbol=str(symbol),
            side=str(side),
            size=float(size),
            reduce_only=bool(reduce_only),
        )

        with self._lock() as _fh:
            self.aggregator.config = caps_from_soft_tier(
                equity,
                btc_mid=float(marks.get("XBT") or 0.0),
                eth_mid=float(marks.get("ETH") or 0.0),
                base=SharedRiskConfig.from_env(),
            )
            resting = orders_to_exposure(
                open_orders, exclude_order_id=replace_order_id
            )
            market_ts = {
                und: now
                for und in ("XBT", "ETH")
                if float(marks.get(und, 0.0)) > 0.0
            }
            baseline = self.aggregator.evaluate(
                positions=pos_map,
                marks=marks,
                equity_usd=equity,
                available_margin_usd=available if available > 0.0 else None,
                open_orders=resting,
                now=now,
                market_ts=market_ts or None,
                account_ts=now,
                connected=connected,
            )
            candidate = self.aggregator.evaluate(
                positions=pos_map,
                marks=marks,
                equity_usd=equity,
                available_margin_usd=available if available > 0.0 else None,
                open_orders=[*resting, order],
                now=now,
                market_ts=market_ts or None,
                account_ts=now,
                connected=connected,
            )
            ok = self.aggregator.permits_order(
                baseline, candidate, order, pos_map
            )
            epoch = self._read_epoch()
            if ok:
                epoch += 1
                self._write_epoch(epoch, candidate, equity)
                try:
                    self.aggregator.save_state(self.state_path)
                except Exception:
                    log.debug("shared_risk state save failed", exc_info=True)
            reason = (
                "ok"
                if ok
                else (
                    f"shared_risk:{baseline.mode}:"
                    f"{','.join(baseline.reasons) or candidate.mode}"
                )
            )
            if not ok:
                log.warning(
                    "shared_risk deny unit=%s epoch=%d %s %s size=%.6g ro=%s "
                    "baseline=%s candidate=%s reasons=%s",
                    self.unit,
                    epoch,
                    side,
                    symbol,
                    size,
                    int(reduce_only),
                    baseline.mode,
                    candidate.mode,
                    ",".join(baseline.reasons) or "-",
                )
            self._last = SharedRiskSnapshot(
                positions=pos_map,
                open_orders=resting,
                marks=marks,
                equity_usd=equity,
                available_margin_usd=available,
                account_ts=now,
                market_ts=market_ts,
                connected=connected,
                epoch=epoch,
                decision=baseline,
            )
            return ok, reason, baseline

    @property
    def last(self) -> SharedRiskSnapshot | None:
        return self._last


__all__ = [
    "SharedRiskGate",
    "SharedRiskSnapshot",
    "caps_from_soft_tier",
    "orders_to_exposure",
    "positions_to_map",
    "shared_risk_enabled",
]
