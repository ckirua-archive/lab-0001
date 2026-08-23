"""Incremental, fail-closed synthetic paper-pipeline primitives.

This module deliberately has no exchange client.  It accepts normalized UM trades,
explicitly accepted out-of-sample candidates, and baseline quote inputs, then records
the counterfactual quote/flatten decision that *would* have been made.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import isfinite, tanh
from typing import Final, Literal

import numpy as np

from .constants import MarketType
from .models import Profile, SignalSnapshot, Trade
from .profile import raw_profile
from .quote_interface import QuoteControl, build_quote_control
from .ranking import MarketIdentity, RankedCandidate
from .shadow_mode import (
    BaselineQuote,
    DecisionAudit,
    RealizedOutcome,
    ShadowEvaluator,
    ShadowOutcome as EvaluatedShadowOutcome,
)

_FAIL_CLOSED_SPREAD: Final[float] = 4.0


@dataclass(frozen=True, slots=True)
class BaselineQuoteInputs:
    """Fresh, market-bound baseline inputs; signals do not alter quote size."""

    market: MarketIdentity
    event_time_ms: int
    mid_price: float
    inventory: float
    spread_multiplier: float = 1.0
    inventory_unwind_pace: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.market, MarketIdentity):
            raise ValueError("market must be a MarketIdentity")
        _positive_time(self.event_time_ms, "event_time_ms")
        _positive_finite(self.mid_price, "mid_price")
        _finite(self.inventory, "inventory")
        _positive_finite(self.spread_multiplier, "spread_multiplier")
        _positive_finite(self.inventory_unwind_pace, "inventory_unwind_pace")


@dataclass(frozen=True, slots=True)
class PaperPipelineConfig:
    """Bounded state and safety limits for one market-specific paper pipeline."""

    profile_window_ms: int = 60_000
    max_input_age_ms: int = 5_000
    max_abs_inventory: float = 1_000_000.0
    value_area_fraction: float = 0.70

    def __post_init__(self) -> None:
        _positive_int(self.profile_window_ms, "profile_window_ms")
        _positive_int(self.max_input_age_ms, "max_input_age_ms")
        _positive_finite(self.max_abs_inventory, "max_abs_inventory")
        if not isinstance(self.value_area_fraction, (int, float)) or isinstance(self.value_area_fraction, bool):
            raise ValueError("value_area_fraction must be a number")
        if not isfinite(self.value_area_fraction) or not 0 < self.value_area_fraction <= 1:
            raise ValueError("value_area_fraction must be within (0, 1]")


@dataclass(frozen=True, slots=True)
class PipelineState:
    """Observable bounded aggregate state after the attempted event."""

    event_time_ms: int
    observation_count: int
    window_start_time_ms: int | None
    profile_levels: int
    last_error: str | None


@dataclass(frozen=True, slots=True)
class ShadowDecision:
    """An auditable counterfactual only; it has no route or order identifier."""

    event_time_ms: int
    candidate_id: str
    action: Literal["quote", "flatten"]
    snapshot: SignalSnapshot
    audit_fields: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _positive_time(self.event_time_ms, "event_time_ms")
        if not self.candidate_id.strip():
            raise ValueError("candidate_id must be non-empty")
        if not isinstance(self.snapshot, SignalSnapshot):
            raise ValueError("snapshot must be a SignalSnapshot")
        _audit_fields(self.audit_fields)


@dataclass(frozen=True, slots=True)
class ShadowOutcome:
    """Synthetic mark-to-mid outcome, retained separately from the decision."""

    event_time_ms: int
    candidate_id: str
    outcome: Literal["recorded", "blocked"]
    mark_to_mid: float
    audit_fields: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _positive_time(self.event_time_ms, "event_time_ms")
        if not self.candidate_id.strip():
            raise ValueError("candidate_id must be non-empty")
        _finite(self.mark_to_mid, "mark_to_mid")
        _audit_fields(self.audit_fields)


@dataclass(frozen=True, slots=True)
class PaperPipelineResult:
    """One complete data-to-profile-to-shadow audit record."""

    event_time_ms: int
    state: PipelineState
    profile: Profile | None
    snapshot: SignalSnapshot
    decision: ShadowDecision
    outcome: ShadowOutcome
    quote_control: QuoteControl | None = None
    shadow_audit: DecisionAudit | None = None
    evaluated_outcome: EvaluatedShadowOutcome | None = None

    def __post_init__(self) -> None:
        _positive_time(self.event_time_ms, "event_time_ms")
        if not isinstance(self.state, PipelineState):
            raise ValueError("state must be a PipelineState")
        if self.profile is not None and not isinstance(self.profile, Profile):
            raise ValueError("profile must be a Profile or None")
        if not isinstance(self.snapshot, SignalSnapshot):
            raise ValueError("snapshot must be a SignalSnapshot")
        if self.quote_control is not None and not isinstance(self.quote_control, QuoteControl):
            raise ValueError("quote_control must be a QuoteControl or None")
        if self.shadow_audit is not None and not isinstance(self.shadow_audit, DecisionAudit):
            raise ValueError("shadow_audit must be a DecisionAudit or None")
        if self.evaluated_outcome is not None and not isinstance(self.evaluated_outcome, EvaluatedShadowOutcome):
            raise ValueError("evaluated_outcome must be a ShadowOutcome or None")


class PaperPipeline:
    """A one-market rolling UM profile with safe counterfactual evaluations.

    The accepted shortlist is copied at construction and is the required evidence for
    every candidate used later.  Trade updates aggregate by price and evict expired
    observations, so a tick never rebuilds its profile from raw historical trades.
    """

    def __init__(
        self,
        market: MarketIdentity,
        accepted_candidates: tuple[RankedCandidate, ...],
        *,
        config: PaperPipelineConfig | None = None,
    ) -> None:
        if not isinstance(market, MarketIdentity):
            raise ValueError("market must be a MarketIdentity")
        if market.market_type is not MarketType.UM:
            raise ValueError("paper pipeline accepts only normalized UM data")
        if not isinstance(accepted_candidates, tuple) or not accepted_candidates:
            raise ValueError("accepted_candidates must be a non-empty explicit tuple")
        if any(not isinstance(candidate, RankedCandidate) for candidate in accepted_candidates):
            raise ValueError("accepted_candidates must contain RankedCandidate values")
        if any(candidate.market != market for candidate in accepted_candidates):
            raise ValueError("accepted_candidates must retain the pipeline market")
        if len({candidate.signal_id for candidate in accepted_candidates}) != len(accepted_candidates):
            raise ValueError("accepted_candidates must have unique signal IDs")
        if config is None:
            config = PaperPipelineConfig()
        if not isinstance(config, PaperPipelineConfig):
            raise ValueError("config must be a PaperPipelineConfig")
        self._market = market
        self._accepted = accepted_candidates
        self._config = config
        self._observations: deque[Trade] = deque()
        self._base_by_price: dict[float, float] = {}
        self._quote_by_price: dict[float, float] = {}
        self._last_error: str | None = None
        self._last_event_time_ms = 0
        self._shadow = ShadowEvaluator(accepted_candidates)
        self._last_shadow_baseline_time_ms = 0

    @property
    def state(self) -> PipelineState:
        return PipelineState(
            event_time_ms=self._last_event_time_ms,
            observation_count=len(self._observations),
            window_start_time_ms=self._observations[0].event_time_ms if self._observations else None,
            profile_levels=len(self._base_by_price),
            last_error=self._last_error,
        )

    def evaluate(
        self,
        trade: Trade,
        candidate: RankedCandidate,
        baseline: BaselineQuoteInputs,
        *,
        now_ms: int,
    ) -> PaperPipelineResult:
        """Incrementally ingest one trade and record a safe synthetic decision.

        Invalid, stale, unavailable, or cross-market components produce a neutral,
        widened, flattening result and do not mutate rolling profile state.
        """
        _positive_time(now_ms, "now_ms")
        error = self._input_error(trade, candidate, baseline, now_ms)
        event_time_ms = trade.event_time_ms if isinstance(trade, Trade) else now_ms
        if error is not None:
            self._last_error = error
            self._last_event_time_ms = max(self._last_event_time_ms, event_time_ms)
            return self._blocked_result(event_time_ms, candidate.signal_id if isinstance(candidate, RankedCandidate) else "unavailable", baseline, error)

        self._append(trade)
        profile = self._profile(trade)
        raw_snapshot = self._safe_snapshot(trade, candidate, baseline, profile)
        quote_control = build_quote_control(
            (candidate,),
            {candidate.signal_id: raw_snapshot},
            event_time_ms=trade.event_time_ms,
            fallback_fair_value=baseline.mid_price,
        )
        snapshot = quote_control.snapshot
        shadow_audit = self._shadow.evaluate(self._shadow_baseline(baseline), snapshot, candidate.signal_id)
        mark_time_ms = baseline.event_time_ms + 1
        evaluated_outcome = self._shadow.record_outcome(
            shadow_audit.decision_id,
            RealizedOutcome(
                trade.venue,
                trade.market_type,
                trade.symbol,
                mark_time_ms,
                trade.price,
                trade.source_file,
                trade.source_sha256,
                trade.ingest_version,
            ),
        )
        self._last_shadow_baseline_time_ms = baseline.event_time_ms
        self._last_error = None
        self._last_event_time_ms = trade.event_time_ms
        audit = (("mode", "shadow"), ("state", "fresh"), ("candidate_rank", str(candidate.rank)))
        decision = ShadowDecision(trade.event_time_ms, candidate.signal_id, "quote", snapshot, audit)
        outcome = ShadowOutcome(
            mark_time_ms,
            candidate.signal_id,
            "recorded",
            trade.price - baseline.mid_price,
            audit + (("counterfactual", "true"),),
        )
        return PaperPipelineResult(
            trade.event_time_ms, self.state, profile, snapshot, decision, outcome, quote_control, shadow_audit, evaluated_outcome
        )

    def _input_error(
        self, trade: object, candidate: object, baseline: object, now_ms: int
    ) -> str | None:
        if not isinstance(trade, Trade):
            return "trade_unavailable"
        if not isinstance(candidate, RankedCandidate) or candidate not in self._accepted:
            return "candidate_not_explicitly_accepted"
        if not isinstance(baseline, BaselineQuoteInputs):
            return "baseline_unavailable"
        if trade.market_type is not MarketType.UM:
            return "trade_not_um"
        if _identity_of(trade) != self._market or candidate.market != self._market or baseline.market != self._market:
            return "mixed_market"
        if trade.event_time_ms < self._last_event_time_ms:
            return "out_of_order_trade"
        if baseline.event_time_ms <= self._last_shadow_baseline_time_ms:
            return "out_of_order_baseline"
        if now_ms < trade.event_time_ms or now_ms < baseline.event_time_ms:
            return "input_from_future"
        if now_ms - trade.event_time_ms > self._config.max_input_age_ms:
            return "stale_trade"
        if now_ms - baseline.event_time_ms > self._config.max_input_age_ms:
            return "stale_baseline"
        if abs(baseline.inventory) > self._config.max_abs_inventory:
            return "extreme_inventory"
        for value in (
            candidate.metrics.effect_size,
            candidate.metrics.adverse_selection,
            candidate.metrics.net_metric,
            candidate.metrics.fold_net_std,
            candidate.metrics.regime_net_range,
            candidate.metrics.decay_horizon,
            candidate.metrics.computational_cost,
        ):
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not isfinite(value):
                return "invalid_candidate_metrics"
        return None

    def _append(self, trade: Trade) -> None:
        self._observations.append(trade)
        self._base_by_price[trade.price] = self._base_by_price.get(trade.price, 0.0) + float(trade.base_qty or 0.0)
        self._quote_by_price[trade.price] = self._quote_by_price.get(trade.price, 0.0) + float(trade.quote_qty or 0.0)
        cutoff = trade.event_time_ms - self._config.profile_window_ms
        while self._observations and self._observations[0].event_time_ms < cutoff:
            expired = self._observations.popleft()
            self._decrement(self._base_by_price, expired.price, float(expired.base_qty or 0.0))
            self._decrement(self._quote_by_price, expired.price, float(expired.quote_qty or 0.0))

    @staticmethod
    def _decrement(levels: dict[float, float], price: float, quantity: float) -> None:
        remaining = levels[price] - quantity
        if remaining <= 0.0:
            del levels[price]
        else:
            levels[price] = remaining

    def _profile(self, latest: Trade) -> Profile:
        prices = np.fromiter(sorted(self._base_by_price), dtype=np.float64)
        volumes = np.fromiter((self._base_by_price[price] for price in prices), dtype=np.float64)
        levels = raw_profile(prices, volumes, value_area_fraction=self._config.value_area_fraction)
        histogram = tuple((float(price), float(volume)) for price, volume in zip(levels.prices, levels.volumes, strict=True))
        quote_histogram = tuple(
            (price, self._quote_by_price[price]) for price, _volume in histogram if self._quote_by_price.get(price, 0.0) > 0.0
        )
        return Profile(
            venue=latest.venue,
            market_type=latest.market_type,
            symbol=latest.symbol,
            event_time_ms=latest.event_time_ms,
            source_file=latest.source_file,
            source_sha256=latest.source_sha256,
            ingest_version=latest.ingest_version,
            profile_id="paper-rolling",
            window_start_time_ms=self._observations[0].event_time_ms,
            window_end_time_ms=latest.event_time_ms,
            poc_price=levels.poc_price,
            value_area_low_price=levels.value_area_low_price,
            value_area_high_price=levels.value_area_high_price,
            total_base_qty=float(volumes.sum()),
            total_quote_qty=sum(volume for _price, volume in quote_histogram) if quote_histogram else None,
            price_base_qty=histogram,
            price_quote_qty=quote_histogram,
            value_area_fraction=self._config.value_area_fraction,
        )

    def _safe_snapshot(
        self, trade: Trade, candidate: RankedCandidate, baseline: BaselineQuoteInputs, profile: Profile) -> SignalSnapshot:
        skew = tanh(candidate.metrics.net_metric) * 0.25
        spread = baseline.spread_multiplier * (1.0 + min(2.0, max(0.0, candidate.metrics.adverse_selection)))
        pace = baseline.inventory_unwind_pace * (1.0 + min(2.0, abs(baseline.inventory) / self._config.max_abs_inventory))
        return SignalSnapshot(
            venue=trade.venue,
            market_type=trade.market_type,
            symbol=trade.symbol,
            event_time_ms=trade.event_time_ms,
            source_file=trade.source_file,
            source_sha256=trade.source_sha256,
            ingest_version=trade.ingest_version,
            mid_price=baseline.mid_price,
            skew_multiplier=skew,
            spread_multiplier=spread,
            size_multiplier=pace,
            confidence=min(1.0, abs(tanh(candidate.metrics.effect_size))),
            poc_price=profile.poc_price,
            value_area_low_price=profile.value_area_low_price,
            value_area_high_price=profile.value_area_high_price,
            features=(
                ("inventory_unwind_pace", pace),
                ("candidate_rank", float(candidate.rank)),
                ("profile_levels", float(len(self._base_by_price))),
            ),
        )

    @staticmethod
    def _shadow_baseline(baseline: BaselineQuoteInputs) -> BaselineQuote:
        half_spread = baseline.mid_price * 0.0005
        return BaselineQuote(
            baseline.market.venue,
            baseline.market.market_type,
            baseline.market.symbol,
            baseline.event_time_ms,
            baseline.mid_price - half_spread,
            baseline.mid_price + half_spread,
            baseline.inventory,
        )

    def _blocked_result(
        self, event_time_ms: int, candidate_id: str, baseline: object, error: str
    ) -> PaperPipelineResult:
        if isinstance(baseline, BaselineQuoteInputs) and baseline.market == self._market:
            mid_price = baseline.mid_price
            inventory = baseline.inventory
            source_time = baseline.event_time_ms
        else:
            mid_price = 1.0
            inventory = 0.0
            source_time = event_time_ms
        snapshot = SignalSnapshot(
            venue=self._market.venue,
            market_type=self._market.market_type,
            symbol=self._market.symbol,
            event_time_ms=max(1, event_time_ms),
            source_file="paper-pipeline://fail-closed",
            source_sha256="0" * 64,
            ingest_version="paper-pipeline",
            mid_price=mid_price,
            skew_multiplier=0.0,
            spread_multiplier=_FAIL_CLOSED_SPREAD,
            size_multiplier=1.0,
            confidence=0.0,
            features=(("inventory_unwind_pace", max(1.0, abs(inventory))), ("input_time_ms", float(source_time))),
        )
        audit = (("mode", "shadow"), ("state", "blocked"), ("error", error))
        decision = ShadowDecision(snapshot.event_time_ms, candidate_id, "flatten", snapshot, audit)
        outcome = ShadowOutcome(snapshot.event_time_ms, candidate_id, "blocked", 0.0, audit + (("counterfactual", "true"),))
        return PaperPipelineResult(snapshot.event_time_ms, self.state, None, snapshot, decision, outcome)


def _identity_of(record: Trade) -> MarketIdentity:
    return MarketIdentity(record.venue, record.market_type, record.symbol)


def _positive_time(value: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")


def _positive_int(value: int, field_name: str) -> None:
    _positive_time(value, field_name)


def _finite(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{field_name} must be finite")


def _positive_finite(value: float, field_name: str) -> None:
    _finite(value, field_name)
    if value <= 0:
        raise ValueError(f"{field_name} must be positive")


def _audit_fields(fields: tuple[tuple[str, str], ...]) -> None:
    if not isinstance(fields, tuple) or not fields or any(
        not isinstance(name, str) or not name or not isinstance(value, str) for name, value in fields
    ):
        raise ValueError("audit_fields must be immutable non-empty string pairs")


__all__ = [
    "BaselineQuoteInputs",
    "PaperPipeline",
    "PaperPipelineConfig",
    "PaperPipelineResult",
    "PipelineState",
    "ShadowDecision",
    "ShadowOutcome",
]
