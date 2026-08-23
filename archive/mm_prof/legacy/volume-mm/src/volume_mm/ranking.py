"""Transparent out-of-sample signal-candidate ranking.

A ranking invocation represents exactly one market identity.  Each candidate must
supply one result for every configured ``(fold_index, regime)`` pair; missing or
unexpected observations are rejected rather than filled, dropped, or inferred.
The summary metrics below are intentionally simple and fixed:

* effect, adverse selection, and net performance are arithmetic means over all
  mandatory observations;
* fold stability is the population standard deviation of per-fold mean net
  performance;
* regime stability is the range of per-regime mean net performance;
* decay is the minimum observed horizon, and computational cost is the sum.

Accepted candidates are ranked lexicographically by the configured order.  This
avoids an opaque weighted score and makes every trade-off inspectable.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import Iterable

from .constants import MarketType


class RejectionCode(StrEnum):
    """The explicit reasons an out-of-sample candidate cannot be shortlisted."""

    INCOMPLETE_COVERAGE = "incomplete_coverage"
    UNEXPECTED_COVERAGE = "unexpected_coverage"
    EFFECT_SIZE = "effect_size"
    ADVERSE_SELECTION = "adverse_selection"
    NET_METRIC = "net_metric"
    FOLD_INSTABILITY = "fold_instability"
    REGIME_INSTABILITY = "regime_instability"
    DECAY_HORIZON = "decay_horizon"
    COMPUTATIONAL_COST = "computational_cost"


class RankingMetric(StrEnum):
    """Metrics available in the explicit accepted-candidate sort order."""

    NET_METRIC = "net_metric"
    EFFECT_SIZE = "effect_size"
    ADVERSE_SELECTION = "adverse_selection"
    DECAY_HORIZON = "decay_horizon"
    COMPUTATIONAL_COST = "computational_cost"


@dataclass(frozen=True, slots=True, order=True)
class CoverageKey:
    """One required out-of-sample fold and its named market regime."""

    fold_index: int
    regime: str

    def __post_init__(self) -> None:
        if isinstance(self.fold_index, bool) or not isinstance(self.fold_index, int) or self.fold_index < 0:
            raise ValueError("fold_index must be a non-negative integer")
        _require_text(self.regime, "regime")


@dataclass(frozen=True, slots=True)
class MarketIdentity:
    """The venue and product identity retained on every ranking result."""

    venue: str
    market_type: MarketType
    symbol: str

    def __post_init__(self) -> None:
        _require_text(self.venue, "venue")
        if isinstance(self.market_type, MarketType):
            market_type = self.market_type
        elif isinstance(self.market_type, str):
            try:
                market_type = MarketType(self.market_type)
            except ValueError as exc:
                raise ValueError("market_type must be 'um' or 'cm'") from exc
        else:
            raise ValueError("market_type must be 'um' or 'cm'")
        object.__setattr__(self, "market_type", market_type)
        _require_text(self.symbol, "symbol")


@dataclass(frozen=True, slots=True)
class OutOfSampleFoldResult:
    """One measured signal result for a single chronological fold and regime.

    ``evaluated_at_ms`` identifies the out-of-sample evaluation point.  Results
    for a candidate passed to :func:`rank_candidates` must be nondecreasing by
    this timestamp.  ``decay_horizon`` is expressed in the caller's documented
    evaluation intervals; ``computational_cost`` is a non-negative, additive
    cost in a caller-consistent unit such as CPU milliseconds.
    """

    signal_id: str
    market: MarketIdentity
    fold_index: int
    regime: str
    evaluated_at_ms: int
    effect_size: float
    adverse_selection: float
    net_metric: float
    decay_horizon: float
    computational_cost: float

    def __post_init__(self) -> None:
        _require_text(self.signal_id, "signal_id")
        if not isinstance(self.market, MarketIdentity):
            raise ValueError("market must be a MarketIdentity")
        CoverageKey(self.fold_index, self.regime)
        if isinstance(self.evaluated_at_ms, bool) or not isinstance(self.evaluated_at_ms, int) or self.evaluated_at_ms <= 0:
            raise ValueError("evaluated_at_ms must be a positive UTC epoch-millisecond integer")
        _require_finite(self.effect_size, "effect_size")
        _require_finite(self.adverse_selection, "adverse_selection")
        _require_finite(self.net_metric, "net_metric")
        _require_nonnegative_finite(self.decay_horizon, "decay_horizon")
        _require_nonnegative_finite(self.computational_cost, "computational_cost")

    @property
    def coverage(self) -> CoverageKey:
        return CoverageKey(self.fold_index, self.regime)


_DEFAULT_RANKING_ORDER = (
    RankingMetric.NET_METRIC,
    RankingMetric.EFFECT_SIZE,
    RankingMetric.ADVERSE_SELECTION,
    RankingMetric.DECAY_HORIZON,
    RankingMetric.COMPUTATIONAL_COST,
)


@dataclass(frozen=True, slots=True)
class RankingConfig:
    """Mandatory coverage, acceptance thresholds, and deterministic rank order.

    All threshold comparisons are inclusive: a candidate exactly at a minimum or
    maximum passes.  The default order is net metric (descending), effect size
    (descending), adverse selection (ascending), decay horizon (descending),
    computational cost (ascending), then signal ID (ascending).  Supplying an
    order makes a different priority explicit; every metric must appear once.
    """

    market: MarketIdentity
    fold_indices: tuple[int, ...]
    regimes: tuple[str, ...]
    min_effect_size: float
    max_adverse_selection: float
    min_net_metric: float
    max_fold_net_std: float
    max_regime_net_range: float
    min_decay_horizon: float
    max_computational_cost: float
    ranking_order: tuple[RankingMetric, ...] = _DEFAULT_RANKING_ORDER

    def __post_init__(self) -> None:
        if not isinstance(self.market, MarketIdentity):
            raise ValueError("market must be a MarketIdentity")
        if not isinstance(self.fold_indices, tuple) or not self.fold_indices:
            raise ValueError("fold_indices must be a non-empty tuple")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in self.fold_indices):
            raise ValueError("fold_indices must contain non-negative integers")
        if tuple(sorted(self.fold_indices)) != self.fold_indices or len(set(self.fold_indices)) != len(self.fold_indices):
            raise ValueError("fold_indices must be strictly increasing and unique")
        if not isinstance(self.regimes, tuple) or not self.regimes:
            raise ValueError("regimes must be a non-empty tuple")
        for regime in self.regimes:
            _require_text(regime, "regimes entries")
        if len(set(self.regimes)) != len(self.regimes):
            raise ValueError("regimes must be unique")
        _require_finite(self.min_effect_size, "min_effect_size")
        _require_finite(self.max_adverse_selection, "max_adverse_selection")
        _require_finite(self.min_net_metric, "min_net_metric")
        _require_nonnegative_finite(self.max_fold_net_std, "max_fold_net_std")
        _require_nonnegative_finite(self.max_regime_net_range, "max_regime_net_range")
        _require_nonnegative_finite(self.min_decay_horizon, "min_decay_horizon")
        _require_nonnegative_finite(self.max_computational_cost, "max_computational_cost")
        if not isinstance(self.ranking_order, tuple) or set(self.ranking_order) != set(RankingMetric):
            raise ValueError("ranking_order must contain every RankingMetric exactly once")
        if len(self.ranking_order) != len(RankingMetric):
            raise ValueError("ranking_order must contain every RankingMetric exactly once")
        for metric in self.ranking_order:
            if not isinstance(metric, RankingMetric):
                raise ValueError("ranking_order entries must be RankingMetric values")

    @property
    def required_coverage(self) -> tuple[CoverageKey, ...]:
        return tuple(CoverageKey(fold_index, regime) for fold_index in self.fold_indices for regime in self.regimes)


@dataclass(frozen=True, slots=True)
class RejectionReason:
    """One machine-readable failed gate, retaining its observed value and limit."""

    code: RejectionCode
    observed: float | None = None
    threshold: float | None = None
    coverage: tuple[CoverageKey, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.code, RejectionCode):
            raise ValueError("code must be a RejectionCode")
        if self.observed is not None:
            _require_finite(self.observed, "observed")
        if self.threshold is not None:
            _require_finite(self.threshold, "threshold")
        if self.code in (RejectionCode.INCOMPLETE_COVERAGE, RejectionCode.UNEXPECTED_COVERAGE):
            if not self.coverage:
                raise ValueError("coverage rejection reasons require at least one CoverageKey")
        elif self.coverage:
            raise ValueError("only coverage rejection reasons may include coverage")


@dataclass(frozen=True, slots=True)
class CandidateMetrics:
    """The fully measured aggregates used by all acceptance gates and ranking."""

    effect_size: float
    adverse_selection: float
    net_metric: float
    fold_net_std: float
    regime_net_range: float
    decay_horizon: float
    computational_cost: float


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    """An accepted candidate, ranked starting from one within its market."""

    rank: int
    signal_id: str
    market: MarketIdentity
    metrics: CandidateMetrics

    def __post_init__(self) -> None:
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank <= 0:
            raise ValueError("rank must be a positive integer")
        _require_text(self.signal_id, "signal_id")
        if not isinstance(self.market, MarketIdentity):
            raise ValueError("market must be a MarketIdentity")
        if not isinstance(self.metrics, CandidateMetrics):
            raise ValueError("metrics must be CandidateMetrics")


@dataclass(frozen=True, slots=True)
class RejectedCandidate:
    """A candidate that did not enter the shortlist, with all failed gates."""

    signal_id: str
    market: MarketIdentity
    reasons: tuple[RejectionReason, ...]
    metrics: CandidateMetrics | None = None

    def __post_init__(self) -> None:
        _require_text(self.signal_id, "signal_id")
        if not isinstance(self.market, MarketIdentity):
            raise ValueError("market must be a MarketIdentity")
        if not self.reasons or any(not isinstance(reason, RejectionReason) for reason in self.reasons):
            raise ValueError("reasons must be a non-empty tuple of RejectionReason values")
        if self.metrics is not None and not isinstance(self.metrics, CandidateMetrics):
            raise ValueError("metrics must be a CandidateMetrics or None")


@dataclass(frozen=True, slots=True)
class RankingResult:
    """The complete, market-specific decision record for a ranking invocation."""

    market: MarketIdentity
    accepted: tuple[RankedCandidate, ...]
    rejected: tuple[RejectedCandidate, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.market, MarketIdentity):
            raise ValueError("market must be a MarketIdentity")
        if any(candidate.market != self.market for candidate in self.accepted):
            raise ValueError("accepted candidates must retain the result market identity")
        if any(candidate.market != self.market for candidate in self.rejected):
            raise ValueError("rejected candidates must retain the result market identity")


def rank_candidates(
    candidate_ids: Iterable[str],
    fold_results: Iterable[OutOfSampleFoldResult],
    config: RankingConfig,
) -> RankingResult:
    """Gate and rank candidates using only complete out-of-sample measurements.

    Candidate IDs intentionally arrive separately from their results so a signal
    with no out-of-sample observations receives an explicit incomplete-coverage
    rejection.  All rows must have the configured single market identity; UM
    and CM research is therefore never combined by this API.

    The input sequence for each candidate must be chronological by
    ``evaluated_at_ms``.  A duplicate coverage pair is invalid input because it
    makes the aggregate ambiguous.  Unknown fold/regime pairs produce a visible
    ``UNEXPECTED_COVERAGE`` rejection and are not included in metrics.
    """
    if not isinstance(config, RankingConfig):
        raise ValueError("config must be a RankingConfig")
    ids = _candidate_ids(candidate_ids)
    grouped: dict[str, list[OutOfSampleFoldResult]] = defaultdict(list)
    previous_time: dict[str, int] = {}
    for result in fold_results:
        if not isinstance(result, OutOfSampleFoldResult):
            raise ValueError("fold_results must contain OutOfSampleFoldResult values")
        if result.signal_id not in ids:
            raise ValueError("each fold result signal_id must be listed in candidate_ids")
        if result.market != config.market:
            raise ValueError("all fold results must have the configured single market identity")
        prior = previous_time.get(result.signal_id)
        if prior is not None and result.evaluated_at_ms < prior:
            raise ValueError("fold result timestamps must be nondecreasing per candidate")
        previous_time[result.signal_id] = result.evaluated_at_ms
        grouped[result.signal_id].append(result)

    required = frozenset(config.required_coverage)
    accepted_unranked: list[tuple[str, CandidateMetrics]] = []
    rejected: list[RejectedCandidate] = []
    for signal_id in ids:
        results = grouped[signal_id]
        coverage = [result.coverage for result in results]
        if len(set(coverage)) != len(coverage):
            raise ValueError(f"duplicate fold/regime coverage for signal_id {signal_id!r}")
        supplied = frozenset(coverage)
        missing = tuple(sorted(required - supplied))
        unexpected = tuple(sorted(supplied - required))
        reasons: list[RejectionReason] = []
        if missing:
            reasons.append(RejectionReason(RejectionCode.INCOMPLETE_COVERAGE, coverage=missing))
        if unexpected:
            reasons.append(RejectionReason(RejectionCode.UNEXPECTED_COVERAGE, coverage=unexpected))
        if reasons:
            rejected.append(RejectedCandidate(signal_id, config.market, tuple(reasons)))
            continue

        metrics = _metrics(results, config)
        reasons.extend(_threshold_rejections(metrics, config))
        if reasons:
            rejected.append(RejectedCandidate(signal_id, config.market, tuple(reasons), metrics))
        else:
            accepted_unranked.append((signal_id, metrics))

    accepted_unranked.sort(key=lambda item: _rank_key(item[0], item[1], config.ranking_order))
    accepted = tuple(
        RankedCandidate(rank=index, signal_id=signal_id, market=config.market, metrics=metrics)
        for index, (signal_id, metrics) in enumerate(accepted_unranked, start=1)
    )
    rejected.sort(key=lambda candidate: candidate.signal_id)
    return RankingResult(config.market, accepted, tuple(rejected))


def _candidate_ids(candidate_ids: Iterable[str]) -> tuple[str, ...]:
    ids = tuple(candidate_ids)
    if not ids:
        raise ValueError("candidate_ids must contain at least one signal ID")
    for signal_id in ids:
        _require_text(signal_id, "candidate_ids entries")
    if len(set(ids)) != len(ids):
        raise ValueError("candidate_ids must be unique")
    return ids


def _metrics(results: list[OutOfSampleFoldResult], config: RankingConfig) -> CandidateMetrics:
    count = len(results)
    effect_size = sum(result.effect_size for result in results) / count
    adverse_selection = sum(result.adverse_selection for result in results) / count
    net_metric = sum(result.net_metric for result in results) / count

    fold_means = tuple(
        sum(result.net_metric for result in results if result.fold_index == fold_index) / len(config.regimes)
        for fold_index in config.fold_indices
    )
    fold_center = sum(fold_means) / len(fold_means)
    fold_net_std = (sum((value - fold_center) ** 2 for value in fold_means) / len(fold_means)) ** 0.5
    regime_means = tuple(
        sum(result.net_metric for result in results if result.regime == regime) / len(config.fold_indices)
        for regime in config.regimes
    )
    regime_net_range = max(regime_means) - min(regime_means)
    decay_horizon = min(result.decay_horizon for result in results)
    computational_cost = sum(result.computational_cost for result in results)
    return CandidateMetrics(
        effect_size,
        adverse_selection,
        net_metric,
        fold_net_std,
        regime_net_range,
        decay_horizon,
        computational_cost,
    )


def _threshold_rejections(metrics: CandidateMetrics, config: RankingConfig) -> list[RejectionReason]:
    reasons: list[RejectionReason] = []
    if metrics.effect_size < config.min_effect_size:
        reasons.append(RejectionReason(RejectionCode.EFFECT_SIZE, metrics.effect_size, config.min_effect_size))
    if metrics.adverse_selection > config.max_adverse_selection:
        reasons.append(
            RejectionReason(RejectionCode.ADVERSE_SELECTION, metrics.adverse_selection, config.max_adverse_selection)
        )
    if metrics.net_metric < config.min_net_metric:
        reasons.append(RejectionReason(RejectionCode.NET_METRIC, metrics.net_metric, config.min_net_metric))
    if metrics.fold_net_std > config.max_fold_net_std:
        reasons.append(RejectionReason(RejectionCode.FOLD_INSTABILITY, metrics.fold_net_std, config.max_fold_net_std))
    if metrics.regime_net_range > config.max_regime_net_range:
        reasons.append(
            RejectionReason(RejectionCode.REGIME_INSTABILITY, metrics.regime_net_range, config.max_regime_net_range)
        )
    if metrics.decay_horizon < config.min_decay_horizon:
        reasons.append(RejectionReason(RejectionCode.DECAY_HORIZON, metrics.decay_horizon, config.min_decay_horizon))
    if metrics.computational_cost > config.max_computational_cost:
        reasons.append(
            RejectionReason(RejectionCode.COMPUTATIONAL_COST, metrics.computational_cost, config.max_computational_cost)
        )
    return reasons


def _rank_key(
    signal_id: str,
    metrics: CandidateMetrics,
    ranking_order: tuple[RankingMetric, ...],
) -> tuple[float | str, ...]:
    values = {
        RankingMetric.NET_METRIC: -metrics.net_metric,
        RankingMetric.EFFECT_SIZE: -metrics.effect_size,
        RankingMetric.ADVERSE_SELECTION: metrics.adverse_selection,
        RankingMetric.DECAY_HORIZON: -metrics.decay_horizon,
        RankingMetric.COMPUTATIONAL_COST: metrics.computational_cost,
    }
    return tuple(values[metric] for metric in ranking_order) + (signal_id,)


def _require_text(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _require_finite(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{field_name} must be a finite number")


def _require_nonnegative_finite(value: float, field_name: str) -> None:
    _require_finite(value, field_name)
    if value < 0:
        raise ValueError(f"{field_name} must be non-negative")
