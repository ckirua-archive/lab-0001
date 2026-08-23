"""Side-effect-free counterfactual quote evaluation.

This module deliberately has no exchange, networking, order, or client dependency.
It only turns an accepted out-of-sample signal and an observed baseline quote into
an auditable hypothetical quote, then attaches subsequently observed marks.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from types import MappingProxyType
from typing import Mapping

from .constants import MarketType
from .models import SignalSnapshot
from .ranking import MarketIdentity, RankedCandidate


class InputState(StrEnum):
    """Freshness and validation state of a counterfactual decision."""

    FRESH = "fresh"
    STALE = "stale"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class BaselineQuote:
    """An observed two-sided quote and inventory, retained without execution intent."""

    venue: str
    market_type: MarketType
    symbol: str
    event_time_ms: int
    bid_price: float
    ask_price: float
    inventory_qty: float
    source_file: str = "shadow-baseline"
    source_sha256: str = "0" * 64
    ingest_version: str = "shadow-v1"

    def __post_init__(self) -> None:
        _require_identity(self.venue, self.market_type, self.symbol)
        _require_time(self.event_time_ms, "event_time_ms")
        _require_positive(self.bid_price, "bid_price")
        _require_positive(self.ask_price, "ask_price")
        if self.bid_price >= self.ask_price:
            raise ValueError("bid_price must be less than ask_price")
        _require_finite(self.inventory_qty, "inventory_qty")
        _require_text(self.source_file, "source_file")
        _require_sha256(self.source_sha256)
        _require_text(self.ingest_version, "ingest_version")
        object.__setattr__(self, "market_type", MarketType(self.market_type))

    @property
    def market(self) -> MarketIdentity:
        return MarketIdentity(self.venue, self.market_type, self.symbol)

    @property
    def mid_price(self) -> float:
        return (self.bid_price + self.ask_price) / 2.0

    @property
    def half_spread(self) -> float:
        return (self.ask_price - self.bid_price) / 2.0


@dataclass(frozen=True, slots=True)
class RealizedOutcome:
    """A later observed mark used only to score an already-recorded decision."""

    venue: str
    market_type: MarketType
    symbol: str
    event_time_ms: int
    mark_price: float
    source_file: str = "shadow-mark"
    source_sha256: str = "0" * 64
    ingest_version: str = "shadow-v1"

    def __post_init__(self) -> None:
        _require_identity(self.venue, self.market_type, self.symbol)
        _require_time(self.event_time_ms, "event_time_ms")
        _require_positive(self.mark_price, "mark_price")
        _require_text(self.source_file, "source_file")
        _require_sha256(self.source_sha256)
        _require_text(self.ingest_version, "ingest_version")
        object.__setattr__(self, "market_type", MarketType(self.market_type))

    @property
    def market(self) -> MarketIdentity:
        return MarketIdentity(self.venue, self.market_type, self.symbol)


@dataclass(frozen=True, slots=True)
class ShadowConfig:
    """Bounded controls used for safely scoring a quote counterfactual."""

    max_signal_age_ms: int = 5_000
    max_abs_skew: float = 1.0
    min_spread_multiplier: float = 0.5
    max_spread_multiplier: float = 4.0
    max_size_multiplier: float = 4.0
    max_mid_deviation_fraction: float = 0.05
    fail_closed_spread_multiplier: float = 2.0
    base_inventory_unwind_fraction: float = 0.25
    max_inventory_unwind_fraction: float = 1.0

    def __post_init__(self) -> None:
        _require_positive_int(self.max_signal_age_ms, "max_signal_age_ms")
        _require_positive(self.max_abs_skew, "max_abs_skew")
        if self.max_abs_skew > 1.0:
            raise ValueError("max_abs_skew cannot exceed one")
        _require_positive(self.min_spread_multiplier, "min_spread_multiplier")
        _require_positive(self.max_spread_multiplier, "max_spread_multiplier")
        if self.min_spread_multiplier > self.max_spread_multiplier:
            raise ValueError("min_spread_multiplier cannot exceed max_spread_multiplier")
        _require_positive(self.max_size_multiplier, "max_size_multiplier")
        _require_fraction(self.max_mid_deviation_fraction, "max_mid_deviation_fraction", allow_zero=True)
        _require_positive(self.fail_closed_spread_multiplier, "fail_closed_spread_multiplier")
        if self.fail_closed_spread_multiplier < 1.0:
            raise ValueError("fail_closed_spread_multiplier must be at least one")
        _require_fraction(self.base_inventory_unwind_fraction, "base_inventory_unwind_fraction", allow_zero=True)
        _require_fraction(self.max_inventory_unwind_fraction, "max_inventory_unwind_fraction", allow_zero=True)
        if self.base_inventory_unwind_fraction > self.max_inventory_unwind_fraction:
            raise ValueError("base_inventory_unwind_fraction cannot exceed max_inventory_unwind_fraction")


@dataclass(frozen=True, slots=True)
class CounterfactualQuote:
    """Hypothetical quote controls, never an instruction to submit an order."""

    event_time_ms: int
    bid_price: float
    ask_price: float
    skew_offset: float
    spread_multiplier: float
    inventory_unwind_fraction: float
    inventory_unwind_qty: float
    target_inventory_qty: float


@dataclass(frozen=True, slots=True)
class DecisionAudit:
    """Immutable audit row for one hypothetical quote decision."""

    decision_id: int
    event_time_ms: int
    market: MarketIdentity
    signal_id: str
    accepted_rank: int
    input_state: InputState
    safety_reason: str | None
    baseline: BaselineQuote
    signal: SignalSnapshot
    counterfactual: CounterfactualQuote


@dataclass(frozen=True, slots=True)
class MarkoutAudit:
    """Immutable markout row for a decision once a later market mark is known."""

    decision_id: int
    event_time_ms: int
    market: MarketIdentity
    mark_price: float
    baseline_markout: float
    counterfactual_markout: float
    incremental_markout: float
    outcome: RealizedOutcome


@dataclass(frozen=True, slots=True)
class AdverseSelectionAudit:
    """Immutable adverse-selection row paired one-to-one with a markout row."""

    decision_id: int
    event_time_ms: int
    market: MarketIdentity
    baseline_adverse_selection: float
    counterfactual_adverse_selection: float
    incremental_adverse_selection: float


@dataclass(frozen=True, slots=True)
class ShadowOutcome:
    """The two outcome audit rows generated from a realized mark."""

    markout: MarkoutAudit
    adverse_selection: AdverseSelectionAudit


class ShadowEvaluator:
    """Evaluate only explicitly accepted OOS candidates without side effects.

    ``accepted_candidates`` must be an immutable, explicit shortlist from
    :mod:`volume_mm.ranking`; arbitrary signal identifiers cannot be evaluated.
    The evaluator has no client injection point and returns records only.
    """

    def __init__(self, accepted_candidates: tuple[RankedCandidate, ...], config: ShadowConfig | None = None) -> None:
        if config is None:
            config = ShadowConfig()
        if not isinstance(config, ShadowConfig):
            raise ValueError("config must be a ShadowConfig")
        if not isinstance(accepted_candidates, tuple) or not accepted_candidates:
            raise ValueError("accepted_candidates must be a non-empty tuple of accepted RankedCandidate records")
        candidates: dict[tuple[MarketIdentity, str], RankedCandidate] = {}
        for candidate in accepted_candidates:
            if not isinstance(candidate, RankedCandidate):
                raise ValueError("accepted_candidates must contain RankedCandidate records")
            key = (candidate.market, candidate.signal_id)
            if key in candidates:
                raise ValueError("accepted_candidates cannot contain duplicate market/signal_id pairs")
            candidates[key] = candidate
        self._candidates: Mapping[tuple[MarketIdentity, str], RankedCandidate] = MappingProxyType(candidates)
        self._config = config
        self._decisions: list[DecisionAudit] = []
        self._markouts: list[MarkoutAudit] = []
        self._adverse_selection: list[AdverseSelectionAudit] = []
        self._decision_by_id: dict[int, DecisionAudit] = {}
        self._last_event_time: dict[MarketIdentity, int] = {}

    @property
    def config(self) -> ShadowConfig:
        return self._config

    @property
    def decisions(self) -> tuple[DecisionAudit, ...]:
        return tuple(self._decisions)

    @property
    def markouts(self) -> tuple[MarkoutAudit, ...]:
        return tuple(self._markouts)

    @property
    def adverse_selection(self) -> tuple[AdverseSelectionAudit, ...]:
        return tuple(self._adverse_selection)

    @property
    def accepted_candidates(self) -> tuple[RankedCandidate, ...]:
        return tuple(self._candidates.values())

    def evaluate(self, baseline: BaselineQuote, signal: SignalSnapshot, signal_id: str) -> DecisionAudit:
        """Record one counterfactual decision; no order is constructed or submitted."""
        if not isinstance(baseline, BaselineQuote):
            raise ValueError("baseline must be a BaselineQuote")
        if not isinstance(signal, SignalSnapshot):
            raise ValueError("signal must be a SignalSnapshot")
        _require_text(signal_id, "signal_id")
        if baseline.market != signal_market(signal):
            raise ValueError("baseline and signal market identities must match")
        candidate = self._candidates.get((baseline.market, signal_id))
        if candidate is None:
            raise ValueError("signal_id is not in the explicit accepted shortlist for this market")
        previous_time = self._last_event_time.get(baseline.market)
        if previous_time is not None and baseline.event_time_ms <= previous_time:
            raise ValueError("baseline event_time_ms must strictly increase for each market")

        input_state, reason = self._input_state(baseline, signal)
        quote = self._counterfactual(baseline, signal, input_state)
        decision = DecisionAudit(
            decision_id=len(self._decisions) + 1,
            event_time_ms=baseline.event_time_ms,
            market=baseline.market,
            signal_id=signal_id,
            accepted_rank=candidate.rank,
            input_state=input_state,
            safety_reason=reason,
            baseline=baseline,
            signal=signal,
            counterfactual=quote,
        )
        self._decisions.append(decision)
        self._decision_by_id[decision.decision_id] = decision
        self._last_event_time[baseline.market] = baseline.event_time_ms
        return decision

    def record_outcome(self, decision_id: int, outcome: RealizedOutcome) -> ShadowOutcome:
        """Attach one strictly later realized mark to an existing decision."""
        if isinstance(decision_id, bool) or not isinstance(decision_id, int) or decision_id <= 0:
            raise ValueError("decision_id must be a positive integer")
        if not isinstance(outcome, RealizedOutcome):
            raise ValueError("outcome must be a RealizedOutcome")
        decision = self._decision_by_id.get(decision_id)
        if decision is None:
            raise ValueError("unknown decision_id")
        if outcome.market != decision.market:
            raise ValueError("outcome and decision market identities must match")
        if outcome.event_time_ms <= decision.event_time_ms:
            raise ValueError("outcome event_time_ms must be later than its decision")
        previous_time = self._last_event_time.get(outcome.market)
        if previous_time is not None and outcome.event_time_ms <= previous_time:
            raise ValueError("outcome event_time_ms must strictly increase for each market")
        if any(row.decision_id == decision_id for row in self._markouts):
            raise ValueError("a decision can receive only one realized outcome")

        baseline_markout = _two_sided_markout(decision.baseline.bid_price, decision.baseline.ask_price, outcome.mark_price)
        proposed = decision.counterfactual
        counterfactual_markout = _two_sided_markout(proposed.bid_price, proposed.ask_price, outcome.mark_price)
        baseline_adverse = _two_sided_adverse_selection(decision.baseline.bid_price, decision.baseline.ask_price, outcome.mark_price)
        counterfactual_adverse = _two_sided_adverse_selection(proposed.bid_price, proposed.ask_price, outcome.mark_price)
        markout = MarkoutAudit(
            decision_id=decision_id,
            event_time_ms=outcome.event_time_ms,
            market=outcome.market,
            mark_price=outcome.mark_price,
            baseline_markout=baseline_markout,
            counterfactual_markout=counterfactual_markout,
            incremental_markout=counterfactual_markout - baseline_markout,
            outcome=outcome,
        )
        adverse = AdverseSelectionAudit(
            decision_id=decision_id,
            event_time_ms=outcome.event_time_ms,
            market=outcome.market,
            baseline_adverse_selection=baseline_adverse,
            counterfactual_adverse_selection=counterfactual_adverse,
            incremental_adverse_selection=counterfactual_adverse - baseline_adverse,
        )
        self._markouts.append(markout)
        self._adverse_selection.append(adverse)
        self._last_event_time[outcome.market] = outcome.event_time_ms
        return ShadowOutcome(markout, adverse)

    def _input_state(self, baseline: BaselineQuote, signal: SignalSnapshot) -> tuple[InputState, str | None]:
        age_ms = baseline.event_time_ms - signal.event_time_ms
        if age_ms < 0:
            return InputState.INVALID, "signal_from_future"
        if age_ms > self._config.max_signal_age_ms:
            return InputState.STALE, "signal_stale"
        if abs(signal.skew_multiplier) > self._config.max_abs_skew:
            return InputState.INVALID, "skew_out_of_bounds"
        if not self._config.min_spread_multiplier <= signal.spread_multiplier <= self._config.max_spread_multiplier:
            return InputState.INVALID, "spread_out_of_bounds"
        if signal.size_multiplier > self._config.max_size_multiplier:
            return InputState.INVALID, "size_out_of_bounds"
        if abs(signal.mid_price - baseline.mid_price) / baseline.mid_price > self._config.max_mid_deviation_fraction:
            return InputState.INVALID, "signal_mid_out_of_bounds"
        return InputState.FRESH, None

    def _counterfactual(self, baseline: BaselineQuote, signal: SignalSnapshot, state: InputState) -> CounterfactualQuote:
        if state is InputState.FRESH:
            spread_multiplier = signal.spread_multiplier
            skew_offset = baseline.half_spread * signal.skew_multiplier
            unwind_fraction = min(
                self._config.max_inventory_unwind_fraction,
                self._config.base_inventory_unwind_fraction * signal.size_multiplier,
            )
        else:
            spread_multiplier = max(self._config.fail_closed_spread_multiplier, 1.0)
            skew_offset = 0.0
            unwind_fraction = self._config.max_inventory_unwind_fraction
        half_spread = baseline.half_spread * spread_multiplier
        mid = baseline.mid_price + skew_offset
        bid = mid - half_spread
        ask = mid + half_spread
        # max_abs_skew <= 1 and spread_multiplier >= 1 guarantee positive ordered prices.
        unwind_qty = baseline.inventory_qty * unwind_fraction
        return CounterfactualQuote(
            event_time_ms=baseline.event_time_ms,
            bid_price=bid,
            ask_price=ask,
            skew_offset=skew_offset,
            spread_multiplier=spread_multiplier,
            inventory_unwind_fraction=unwind_fraction,
            inventory_unwind_qty=unwind_qty,
            target_inventory_qty=baseline.inventory_qty - unwind_qty,
        )


def signal_market(signal: SignalSnapshot) -> MarketIdentity:
    """Return a signal's immutable market identity without accepting loose identity input."""
    return MarketIdentity(signal.venue, signal.market_type, signal.symbol)


def _two_sided_markout(bid: float, ask: float, mark: float) -> float:
    return (((mark - bid) / bid) + ((ask - mark) / ask)) / 2.0


def _two_sided_adverse_selection(bid: float, ask: float, mark: float) -> float:
    bid_markout = (mark - bid) / bid
    ask_markout = (ask - mark) / ask
    return (max(0.0, -bid_markout) + max(0.0, -ask_markout)) / 2.0


def _require_identity(venue: str, market_type: MarketType, symbol: str) -> None:
    _require_text(venue, "venue")
    try:
        MarketType(market_type)
    except (TypeError, ValueError) as error:
        raise ValueError("market_type must be a MarketType") from error
    _require_text(symbol, "symbol")


def _require_text(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _require_time(value: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive UTC epoch-millisecond integer")


def _require_positive_int(value: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")


def _require_finite(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{field_name} must be a finite number")


def _require_positive(value: float, field_name: str) -> None:
    _require_finite(value, field_name)
    if value <= 0:
        raise ValueError(f"{field_name} must be positive")


def _require_fraction(value: float, field_name: str, *, allow_zero: bool) -> None:
    _require_finite(value, field_name)
    lower_ok = value >= 0 if allow_zero else value > 0
    if not lower_ok or value > 1:
        raise ValueError(f"{field_name} must be {'between zero and one' if allow_zero else 'greater than zero and at most one'}")


def _require_sha256(value: str) -> None:
    _require_text(value, "source_sha256")
    if len(value) != 64 or any(char not in "0123456789abcdefABCDEF" for char in value):
        raise ValueError("source_sha256 must be a 64-character hexadecimal SHA-256 digest")


__all__ = [
    "AdverseSelectionAudit",
    "BaselineQuote",
    "CounterfactualQuote",
    "DecisionAudit",
    "InputState",
    "MarkoutAudit",
    "RealizedOutcome",
    "ShadowConfig",
    "ShadowEvaluator",
    "ShadowOutcome",
    "signal_market",
]
