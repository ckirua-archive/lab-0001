"""Account-level BTC+ETH portfolio risk (research/dry; default OFF).

The live runners currently enforce coin-delta bands independently by
underlying.  Pure evaluator used by ``shared_risk_runtime.SharedRiskGate`` on the live
OE path when ``KRAKEN_MM_SHARED_RISK=1``. Callers can also shadow-evaluate.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any, Iterable, Literal, Mapping, Sequence

from kraken_mm.strategy.instruments import parse_underlying
from kraken_mm.strategy.portfolio import position_size_coin

RiskMode = Literal["normal", "soft", "close_only", "emergency_cancel"]


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return default if not raw else raw in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def allocate_util_sleeves(
    equity_usd: float,
    *,
    util_frac: float = 0.70,
    sleeve_frac: float = 1.0,
) -> dict[str, float]:
    """Split account equity into util budget + this runner's USD sleeve.

    Matches ``SHARED_BTC_ETH_RISK.md`` capacity spirit: only a fraction of
    portfolio equity is tradable util; each concurrent runner takes a sleeve
    so BTC and ETH do not each assume full ``E``. Order-entry enforcement of
    :class:`SharedRiskAggregator` stays behind ``KRAKEN_MM_SHARED_RISK``.
    """
    eq = max(0.0, float(equity_usd))
    util = eq * max(0.0, min(1.0, float(util_frac)))
    sleeve = util * max(0.0, min(1.0, float(sleeve_frac)))
    return {"equity_usd": eq, "util_usd": util, "sleeve_usd": sleeve}


def estimate_soft_reservation_usd(
    underlying: str,
    soft_net: float,
    clip: float,
    layers: int,
    n_legs: int,
    mid: float,
) -> float:
    """Soft-tier expected USD exposure for capacity sizing.

    Account USD caps should be set from this soft-band expectation
    (``soft_net × mid + n_legs × layers × clip × mid``), not from the
    PCT_LIM per-leg ceiling. ``underlying`` is part of the public API for
    callers/docs; the formula is mark-linear and underlying-agnostic.
    """
    _ = underlying
    soft = max(0.0, float(soft_net))
    size = max(0.0, float(clip))
    n_layers = max(0, int(layers))
    legs = max(0, int(n_legs))
    px = max(0.0, float(mid))
    return soft * px + float(legs) * float(n_layers) * size * px


@dataclass(frozen=True)
class SharedRiskConfig:
    """USD account limits. Defaults are conservative and enforcement is off.

    Size ``gross_cap_usd`` / underlying caps from soft-tier expected exposure
    via :func:`estimate_soft_reservation_usd`, not PCT_LIM ceiling gross.
    Live OE enforcement is on when ``KRAKEN_MM_SHARED_RISK=1`` (see shared_risk_runtime).
    """

    enabled: bool = False
    gross_cap_usd: float = 250.0
    correlated_delta_cap_usd: float = 100.0
    underlying_caps_usd: Mapping[str, float] = field(
        default_factory=lambda: {"XBT": 150.0, "ETH": 100.0}
    )
    concentration_cap: float = 0.75
    initial_margin_rate: float = 0.20
    maintenance_margin_rate: float = 0.10
    basis_reserve_rate: float = 0.05
    soft_limit_frac: float = 0.75
    hard_limit_frac: float = 1.0
    min_available_margin_usd: float = 25.0
    min_available_margin_frac: float = 0.25
    min_liquidation_headroom_usd: float = 20.0
    max_drawdown_frac: float = 0.10
    stale_after_s: float = 5.0
    recovery_good_samples: int = 3
    btc_shock: float = 0.30
    eth_shock: float = 0.40
    beta_floor: float = 1.25
    beta_cap: float = 2.5
    correlation_floor: float = 0.75
    rolling_window: int = 120

    @classmethod
    def from_env(cls) -> "SharedRiskConfig":
        """Only ``KRAKEN_MM_SHARED_RISK=1`` can enable future enforcement."""
        return cls(
            enabled=_env_bool("KRAKEN_MM_SHARED_RISK", False),
            gross_cap_usd=max(0.0, _env_float("KRAKEN_MM_SHARED_GROSS_USD", 250.0)),
            correlated_delta_cap_usd=max(
                0.0, _env_float("KRAKEN_MM_SHARED_CORRELATED_DELTA_USD", 100.0)
            ),
            underlying_caps_usd={
                "XBT": max(0.0, _env_float("KRAKEN_MM_SHARED_XBT_USD", 150.0)),
                "ETH": max(0.0, _env_float("KRAKEN_MM_SHARED_ETH_USD", 100.0)),
            },
        )


@dataclass(frozen=True)
class OrderExposure:
    symbol: str
    side: str
    size: float
    reduce_only: bool = False

    @property
    def signed_size(self) -> float:
        return abs(float(self.size)) * (1.0 if self.side.lower() in {"buy", "bid"} else -1.0)


@dataclass(frozen=True)
class RiskMetrics:
    equity_usd: float
    available_margin_usd: float
    gross_usd: float
    net_usd: float
    delta_usd: Mapping[str, float]
    correlated_delta_usd: float
    rolling_correlation: float
    stress_beta: float
    estimated_initial_margin_usd: float
    estimated_maintenance_margin_usd: float
    stress_loss_usd: float
    liquidation_headroom_usd: float
    concentration: float
    drawdown_frac: float


@dataclass(frozen=True)
class RiskDecision:
    mode: RiskMode
    metrics: RiskMetrics
    reasons: tuple[str, ...]
    withdraw_add_sides: Mapping[str, str]
    cancel_all: bool
    allow_speculative_taker: bool = False

    @property
    def allow_new_exposure(self) -> bool:
        return self.mode == "normal"


class SharedRiskAggregator:
    """Deterministic shared-account evaluator with rolling BTC/ETH beta."""

    def __init__(self, config: SharedRiskConfig | None = None) -> None:
        self.config = config or SharedRiskConfig.from_env()
        self._last_marks: dict[str, float] = {}
        self._returns: list[tuple[float, float]] = []
        self.peak_equity_usd = 0.0
        self._recovery_good = 0
        self._latched = False

    def update_marks(self, marks: Mapping[str, float]) -> None:
        current = {str(k): float(v) for k, v in marks.items() if float(v) > 0.0}
        if "XBT" in current and "ETH" in current and self._last_marks:
            old_btc = self._last_marks.get("XBT", 0.0)
            old_eth = self._last_marks.get("ETH", 0.0)
            if old_btc > 0.0 and old_eth > 0.0:
                pair = (
                    math.log(current["XBT"] / old_btc),
                    math.log(current["ETH"] / old_eth),
                )
                if all(math.isfinite(x) for x in pair):
                    self._returns.append(pair)
                    self._returns = self._returns[-max(2, self.config.rolling_window) :]
        self._last_marks.update(current)

    def correlation_beta(self) -> tuple[float, float]:
        if len(self._returns) < 3:
            return self.config.correlation_floor, self.config.beta_floor
        xs = [x for x, _ in self._returns]
        ys = [y for _, y in self._returns]
        mx, my = fmean(xs), fmean(ys)
        vx = sum((x - mx) ** 2 for x in xs)
        vy = sum((y - my) ** 2 for y in ys)
        cov = sum((x - mx) * (y - my) for x, y in self._returns)
        corr = cov / math.sqrt(vx * vy) if vx > 0.0 and vy > 0.0 else 0.0
        corr = max(-1.0, min(1.0, corr))
        # corr->1 stress beta is the volatility ratio, never less than the
        # configured floor; this avoids granting offset credit in calm samples.
        vol_ratio = math.sqrt(vy / vx) if vx > 0.0 else self.config.beta_cap
        sample_beta = abs(cov / vx) if vx > 0.0 else self.config.beta_cap
        beta = max(self.config.beta_floor, sample_beta, vol_ratio)
        return corr, min(self.config.beta_cap, beta)

    @staticmethod
    def _positions(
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

    @staticmethod
    def _apply_orders(
        positions: Mapping[str, float], orders: Iterable[OrderExposure]
    ) -> dict[str, float]:
        out = dict(positions)
        for order in orders:
            signed = order.signed_size
            old = float(out.get(order.symbol, 0.0))
            if order.reduce_only:
                if old == 0.0 or old * signed >= 0.0:
                    continue
                signed = math.copysign(min(abs(old), abs(signed)), signed)
            out[order.symbol] = old + signed
        return out

    def evaluate(
        self,
        *,
        positions: Sequence[Mapping[str, Any]] | Mapping[str, float],
        marks: Mapping[str, float],
        equity_usd: float,
        available_margin_usd: float | None = None,
        open_orders: Iterable[OrderExposure] = (),
        now: float = 0.0,
        market_ts: Mapping[str, float] | None = None,
        account_ts: float | None = None,
        connected: bool = True,
        basis_blowout_frac: float = 0.0,
    ) -> RiskDecision:
        cfg = self.config
        self.update_marks(marks)
        pos = self._apply_orders(self._positions(positions), open_orders)
        delta = {"XBT": 0.0, "ETH": 0.0}
        instrument_gross = 0.0
        missing: set[str] = set()
        for symbol, qty in pos.items():
            und = parse_underlying(symbol)
            if und is None:
                continue
            mark = float(marks.get(symbol, marks.get(und, 0.0)))
            if mark <= 0.0 and abs(qty) > 1e-15:
                missing.add(und)
                continue
            delta[und] += qty * mark
            instrument_gross += abs(qty * mark)

        gross = instrument_gross
        net = sum(delta.values())
        corr, beta = self.correlation_beta()
        correlated = delta["XBT"] + beta * delta["ETH"]
        concentration = max((abs(x) for x in delta.values()), default=0.0) / gross if gross else 0.0
        equity = max(0.0, float(equity_usd))
        self.peak_equity_usd = max(self.peak_equity_usd, equity)
        drawdown = (
            max(0.0, (self.peak_equity_usd - equity) / self.peak_equity_usd)
            if self.peak_equity_usd > 0.0
            else 1.0
        )
        basis_rate = max(cfg.basis_reserve_rate, abs(float(basis_blowout_frac)))
        initial = gross * cfg.initial_margin_rate + gross * basis_rate
        maintenance = gross * cfg.maintenance_margin_rate + gross * basis_rate
        # Worst same-direction 30/40% move with correlation forced to one.
        stress_loss = abs(delta["XBT"]) * cfg.btc_shock + abs(delta["ETH"]) * cfg.eth_shock
        available = equity - initial if available_margin_usd is None else min(
            float(available_margin_usd), equity - initial
        )
        liquidation_headroom = equity - maintenance - stress_loss
        metrics = RiskMetrics(
            equity_usd=equity,
            available_margin_usd=available,
            gross_usd=gross,
            net_usd=net,
            delta_usd=delta,
            correlated_delta_usd=correlated,
            rolling_correlation=corr,
            stress_beta=beta,
            estimated_initial_margin_usd=initial,
            estimated_maintenance_margin_usd=maintenance,
            stress_loss_usd=stress_loss,
            liquidation_headroom_usd=liquidation_headroom,
            concentration=concentration,
            drawdown_frac=drawdown,
        )

        hard: list[str] = []
        soft: list[str] = []
        stale = not connected
        if not connected:
            hard.append("gateway_disconnected")
        if missing:
            stale = True
            hard.append("missing_mark:" + ",".join(sorted(missing)))
        if account_ts is None or now - account_ts > cfg.stale_after_s:
            stale = True
            hard.append("stale_account")
        for und in ("XBT", "ETH"):
            if abs(delta[und]) > 0.0 and (
                market_ts is None or now - float(market_ts.get(und, -math.inf)) > cfg.stale_after_s
            ):
                stale = True
                hard.append(f"stale_mark:{und}")

        checks = [
            ("gross", gross, cfg.gross_cap_usd),
            ("correlated_delta", abs(correlated), cfg.correlated_delta_cap_usd),
            ("xbt", abs(delta["XBT"]), float(cfg.underlying_caps_usd.get("XBT", 0.0))),
            ("eth", abs(delta["ETH"]), float(cfg.underlying_caps_usd.get("ETH", 0.0))),
            ("drawdown", drawdown, cfg.max_drawdown_frac),
        ]
        for name, value, cap in checks:
            if cap <= 0.0 or value >= cap * cfg.hard_limit_frac:
                hard.append(f"{name}_hard")
            elif value >= cap * cfg.soft_limit_frac:
                soft.append(f"{name}_soft")
        # Concentration only applies when both underlyings carry exposure;
        # a single-asset sleeve is always 100% and must not soft-latch alone.
        both_legs = abs(delta["XBT"]) > 0.0 and abs(delta["ETH"]) > 0.0
        if both_legs and gross > 0.0 and concentration >= cfg.concentration_cap:
            soft.append("concentration")
        min_available = max(cfg.min_available_margin_usd, equity * cfg.min_available_margin_frac)
        if available < 0.0 or liquidation_headroom < 0.0:
            hard.append("margin_hard")
        elif available < min_available or liquidation_headroom < cfg.min_liquidation_headroom_usd:
            soft.append("margin_soft")

        if hard or stale:
            self._latched = True
            self._recovery_good = 0
        elif self._latched:
            self._recovery_good += 1
            if self._recovery_good >= cfg.recovery_good_samples:
                self._latched = False
                self._recovery_good = 0

        if stale:
            mode: RiskMode = "emergency_cancel"
        elif hard or self._latched:
            mode = "close_only"
        elif soft:
            mode = "soft"
        else:
            mode = "normal"
        # Cancel the exposure-adding side: buy when long, sell when short.
        withdraw = {
            und: ("buy" if value > 0.0 else "sell")
            for und, value in delta.items()
            if value != 0.0 and mode != "normal"
        }
        return RiskDecision(
            mode=mode,
            metrics=metrics,
            reasons=tuple(dict.fromkeys(hard + soft + (["recovery_latch"] if self._latched and not hard else []))),
            withdraw_add_sides=withdraw,
            cancel_all=mode == "emergency_cancel",
            allow_speculative_taker=False,
        )

    def permits_order(
        self,
        baseline: RiskDecision,
        candidate: RiskDecision,
        order: OrderExposure,
        positions: Mapping[str, float],
    ) -> bool:
        """Permit only non-worsening orders outside normal mode.

        Hard/emergency modes require venue reduce-only. Soft mode permits a
        passive order only when it reduces both gross and correlated delta.
        """
        if candidate.mode == "emergency_cancel":
            return False
        old = float(positions.get(order.symbol, 0.0))
        genuinely_reducing = old * order.signed_size < 0.0 and abs(order.signed_size) <= abs(old)
        if baseline.mode == "close_only":
            return bool(order.reduce_only and genuinely_reducing)
        if baseline.mode == "soft":
            return (
                candidate.metrics.gross_usd <= baseline.metrics.gross_usd + 1e-9
                and abs(candidate.metrics.correlated_delta_usd)
                <= abs(baseline.metrics.correlated_delta_usd) + 1e-9
            )
        return candidate.mode == "normal"

    def save_state(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "version": 1,
                    "peak_equity_usd": self.peak_equity_usd,
                    "last_marks": self._last_marks,
                    "returns": self._returns,
                    "latched": self._latched,
                    "recovery_good": self._recovery_good,
                    "config": asdict(self.config),
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        tmp.replace(target)

    def load_state(self, path: str | Path) -> None:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("version") != 1:
            raise ValueError("unsupported shared-risk state version")
        self.peak_equity_usd = max(0.0, float(raw.get("peak_equity_usd", 0.0)))
        self._last_marks = {str(k): float(v) for k, v in raw.get("last_marks", {}).items()}
        self._returns = [
            (float(pair[0]), float(pair[1])) for pair in raw.get("returns", [])
        ][-max(2, self.config.rolling_window) :]
        self._latched = bool(raw.get("latched", False))
        self._recovery_good = max(0, int(raw.get("recovery_good", 0)))


__all__ = [
    "OrderExposure",
    "RiskDecision",
    "RiskMetrics",
    "SharedRiskAggregator",
    "SharedRiskConfig",
    "allocate_util_sleeves",
    "estimate_soft_reservation_usd",
]
