"""Auditable analytics for the conservative aggregate-trade MM proxy.

This module consumes an already-produced fill ledger; it never infers fills, BBO,
queue position, or depth.  Its marked PnL is deliberately labelled a simulated
trade-through proxy and must not be interpreted as live or real PnL.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import fmean
from typing import Iterable, Literal


FillSide = Literal["buy", "sell"]

MODEL_ASSUMPTIONS = (
    "Aggregate-trade trade-through proxy; this is not a queue or maker-fill reconstruction.",
    "No historical BBO, queue position, latency, order-book depth, or real fill probability is inferred.",
    "Fills and fees are ledger inputs; all marks are supplied explicitly by the simulator.",
)
RESULT_LABEL = "simulated trade-through proxy result; not real PnL"


@dataclass(frozen=True)
class SimulationProvenance:
    """Identifiers and source context that make one simulated run traceable."""

    strategy_id: str
    config_id: str
    run_id: str
    symbol: str
    source_tape: str
    limitations: tuple[str, ...]

    def __post_init__(self) -> None:
        for field in ("strategy_id", "config_id", "run_id", "symbol", "source_tape"):
            _require_nonempty_text(field, getattr(self, field))
        if not isinstance(self.limitations, tuple) or not self.limitations:
            raise ValueError("limitations must contain at least one explicit limitation")
        for limitation in self.limitations:
            _require_nonempty_text("limitation", limitation)

    def to_dict(self) -> dict[str, object]:
        return {
            "strategy_id": self.strategy_id,
            "config_id": self.config_id,
            "run_id": self.run_id,
            "symbol": self.symbol,
            "source_tape": self.source_tape,
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True)
class LedgerFill:
    """One inferred fill, with an optional later mark for adverse-selection reporting.

    ``fee`` is an absolute currency cost, not a rate.  ``post_fill_price`` is a
    caller-supplied later price and is never inferred by this module.
    """

    interval_id: str
    side: FillSide
    price: float
    quantity: float
    fee: float
    post_fill_price: float | None = None

    def __post_init__(self) -> None:
        _require_nonempty_text("interval_id", self.interval_id)
        if self.side not in ("buy", "sell"):
            raise ValueError("side must be 'buy' or 'sell'")
        _require_positive_finite("price", self.price)
        _require_positive_finite("quantity", self.quantity)
        _require_nonnegative_finite("fee", self.fee)
        if self.post_fill_price is not None:
            _require_positive_finite("post_fill_price", self.post_fill_price)


@dataclass(frozen=True)
class IntervalMark:
    """The explicit end-of-interval mark used to value the preceding ledger state."""

    interval_id: str
    mark_price: float

    def __post_init__(self) -> None:
        _require_nonempty_text("interval_id", self.interval_id)
        _require_positive_finite("mark_price", self.mark_price)


@dataclass(frozen=True)
class LedgerMetrics:
    """Numerical analytics derived from a fill ledger and explicit interval marks."""

    gross_pnl: float
    net_pnl: float
    fill_fees: float
    terminal_close_penalty: float
    total_costs: float
    fill_count: int
    buy_fill_count: int
    sell_fill_count: int
    terminal_inventory: float
    inventory_distribution: tuple[tuple[float, int], ...]
    max_drawdown: float
    max_drawdown_fraction: float | None
    interval_return_volatility: float | None
    interval_return_count: int
    adverse_fill_count: int
    mean_adverse_post_fill_move: float | None
    adverse_post_fill_pnl: float

    def to_dict(self) -> dict[str, object]:
        return {
            "pnl": {"gross": self.gross_pnl, "net": self.net_pnl},
            "costs": {
                "fill_fees": self.fill_fees,
                "terminal_close_penalty": self.terminal_close_penalty,
                "total": self.total_costs,
            },
            "fills": {
                "total": self.fill_count,
                "buy": self.buy_fill_count,
                "sell": self.sell_fill_count,
            },
            "terminal_inventory": self.terminal_inventory,
            "inventory_distribution": {
                "levels": [
                    {"inventory": inventory, "intervals": intervals}
                    for inventory, intervals in self.inventory_distribution
                ]
            },
            "drawdown": {
                "maximum": self.max_drawdown,
                "fraction_of_peak": self.max_drawdown_fraction,
                "definition": "largest peak-to-trough decline in net marked ledger equity",
            },
            "interval_returns": {
                "volatility": self.interval_return_volatility,
                "observations": self.interval_return_count,
                "definition": "population standard deviation of consecutive net-equity changes divided by absolute prior net equity; zero bases are omitted",
            },
            "adverse_post_fill": {
                "observations": self.adverse_fill_count,
                "mean_price_move": self.mean_adverse_post_fill_move,
                "pnl": self.adverse_post_fill_pnl,
                "definition": "positive price move is adverse: buy fill minus later price for buys, later price minus sell fill for sells; pnl is its negative quantity-weighted value",
            },
        }


@dataclass(frozen=True)
class SimulationMetricsArtifact:
    """A JSON-native, explicitly non-live-PnL result artifact."""

    provenance: SimulationProvenance
    metrics: LedgerMetrics

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "result_label": RESULT_LABEL,
            "is_real_pnl": False,
            "model": {
                "kind": "aggregate_trade_trade_through_proxy",
                "assumptions": list(MODEL_ASSUMPTIONS),
                "limitations": list(self.provenance.limitations),
            },
            "provenance": self.provenance.to_dict(),
            "metrics": self.metrics.to_dict(),
        }

    def to_json(self) -> str:
        """Return a deterministic JSON document suitable for an audit artifact."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)


def analyze_ledger(
    provenance: SimulationProvenance,
    fills: Iterable[LedgerFill],
    interval_marks: Iterable[IntervalMark],
    *,
    terminal_mark: float,
    terminal_close_penalty: float = 0.0,
) -> SimulationMetricsArtifact:
    """Compute conservative marked-ledger analytics without simulating any fills.

    Fills are applied in their supplied order within an interval.  Marks are
    applied in supplied chronological order; callers must therefore provide one
    unambiguous mark for every quoted interval.  Any inventory remaining after
    the last mark is valued at ``terminal_mark`` and charged the explicit terminal
    close penalty.  This gives the same marked value as a forced close at that
    mark, while retaining terminal inventory for audit.
    """
    if not isinstance(provenance, SimulationProvenance):
        raise TypeError("provenance must be a SimulationProvenance")
    _require_positive_finite("terminal_mark", terminal_mark)
    _require_nonnegative_finite("terminal_close_penalty", terminal_close_penalty)

    materialized_fills = tuple(fills)
    materialized_marks = tuple(interval_marks)
    if not all(isinstance(fill, LedgerFill) for fill in materialized_fills):
        raise TypeError("fills must contain only LedgerFill values")
    if not all(isinstance(mark, IntervalMark) for mark in materialized_marks):
        raise TypeError("interval_marks must contain only IntervalMark values")
    interval_ids = [mark.interval_id for mark in materialized_marks]
    if len(set(interval_ids)) != len(interval_ids):
        raise ValueError("interval_marks must contain each interval_id at most once")
    known_intervals = set(interval_ids)
    unknown = sorted({fill.interval_id for fill in materialized_fills} - known_intervals)
    if unknown:
        raise ValueError(f"fills reference intervals without marks: {', '.join(unknown)}")

    fills_by_interval: dict[str, list[LedgerFill]] = defaultdict(list)
    for fill in materialized_fills:
        fills_by_interval[fill.interval_id].append(fill)

    cash = 0.0
    inventory = 0.0
    fees_paid = 0.0
    equity_curve: list[float] = []
    inventory_counts: Counter[float] = Counter()
    prior_equity: float | None = None
    interval_returns: list[float] = []
    for mark in materialized_marks:
        for fill in fills_by_interval[mark.interval_id]:
            signed_quantity = fill.quantity if fill.side == "buy" else -fill.quantity
            inventory += signed_quantity
            cash -= signed_quantity * fill.price
            fees_paid += fill.fee
        equity = cash + inventory * mark.mark_price - fees_paid
        equity_curve.append(equity)
        inventory_counts[inventory] += 1
        if prior_equity is not None and prior_equity != 0.0:
            interval_returns.append((equity - prior_equity) / abs(prior_equity))
        prior_equity = equity

    gross_pnl = cash + inventory * terminal_mark
    net_pnl = gross_pnl - fees_paid - terminal_close_penalty
    # Include the forced-close cost in the final equity point used for drawdown.
    equity_curve.append(net_pnl)
    maximum_drawdown, maximum_drawdown_fraction = _maximum_drawdown(equity_curve)
    adverse_moves = [adverse_post_fill_move(fill) for fill in materialized_fills]
    observed_moves = [move for move in adverse_moves if move is not None]
    adverse_pnl = -sum(
        move * fill.quantity
        for fill, move in zip(materialized_fills, adverse_moves)
        if move is not None
    )

    metrics = LedgerMetrics(
        gross_pnl=gross_pnl,
        net_pnl=net_pnl,
        fill_fees=fees_paid,
        terminal_close_penalty=terminal_close_penalty,
        total_costs=fees_paid + terminal_close_penalty,
        fill_count=len(materialized_fills),
        buy_fill_count=sum(fill.side == "buy" for fill in materialized_fills),
        sell_fill_count=sum(fill.side == "sell" for fill in materialized_fills),
        terminal_inventory=inventory,
        inventory_distribution=tuple(sorted(inventory_counts.items())),
        max_drawdown=maximum_drawdown,
        max_drawdown_fraction=maximum_drawdown_fraction,
        interval_return_volatility=_population_stdev(interval_returns),
        interval_return_count=len(interval_returns),
        adverse_fill_count=len(observed_moves),
        mean_adverse_post_fill_move=fmean(observed_moves) if observed_moves else None,
        adverse_post_fill_pnl=adverse_pnl,
    )
    return SimulationMetricsArtifact(provenance=provenance, metrics=metrics)


def adverse_post_fill_move(fill: LedgerFill) -> float | None:
    """Return positive per-unit movement when the supplied later price is adverse."""
    if not isinstance(fill, LedgerFill):
        raise TypeError("fill must be a LedgerFill")
    if fill.post_fill_price is None:
        return None
    if fill.side == "buy":
        return fill.price - fill.post_fill_price
    return fill.post_fill_price - fill.price


def write_metrics_artifact(artifact: SimulationMetricsArtifact, output: str | Path) -> None:
    """Write one deterministic JSON artifact; no custom encoder is required."""
    if not isinstance(artifact, SimulationMetricsArtifact):
        raise TypeError("artifact must be a SimulationMetricsArtifact")
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(artifact.to_json() + "\n", encoding="utf-8")


def _maximum_drawdown(equity_curve: list[float]) -> tuple[float, float | None]:
    peak = 0.0
    maximum = 0.0
    maximum_fraction: float | None = None
    for equity in equity_curve:
        if equity > peak:
            peak = equity
        drawdown = peak - equity
        if drawdown > maximum:
            maximum = drawdown
            maximum_fraction = drawdown / peak if peak > 0.0 else None
    return maximum, maximum_fraction


def _population_stdev(values: list[float]) -> float | None:
    if not values:
        return None
    mean = fmean(values)
    return sqrt(fmean([(value - mean) ** 2 for value in values]))


def _require_nonempty_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_positive_finite(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")


def _require_nonnegative_finite(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative finite number")
