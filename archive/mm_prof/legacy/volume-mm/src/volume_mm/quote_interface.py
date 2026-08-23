"""Safe conversion of accepted OOS signals into a canonical quote-control snapshot.

This module deliberately has no exchange dependency and does not submit orders.  It
combines only the explicitly supplied accepted shortlist with current
:class:`~volume_mm.models.SignalSnapshot` values.  ``size_multiplier`` on the
emitted snapshot is the inventory-unwind multiplier; it does not express order
size.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from math import isfinite
from typing import Final

from .models import SignalSnapshot
from .ranking import CandidateMetrics, MarketIdentity, RankedCandidate


_QUOTE_INGEST_VERSION: Final = "quote-interface/v1"
_QUOTE_SOURCE_FILE: Final = "quote-interface/accepted-oos-shortlist"


class QuoteFreshness(StrEnum):
    """Freshness of the live inputs used for a quote control."""

    FRESH = "fresh"
    STALE = "stale"
    UNAVAILABLE = "unavailable"


class QuoteFallbackReason(StrEnum):
    """Why a fail-closed quote control was emitted, when it was."""

    MISSING_INPUT = "missing_input"
    STALE_INPUT = "stale_input"
    FUTURE_INPUT = "future_input"
    OUT_OF_BOUNDS_INPUT = "out_of_bounds_input"


@dataclass(frozen=True, slots=True)
class QuoteControlConfig:
    """Explicit bounds and fail-closed settings for quote-control aggregation.

    Any missing, future-dated, stale, or out-of-bounds source snapshot emits a
    neutral skew, the widest allowed spread, and the fastest allowed inventory
    unwind.  ``fallback_fair_value`` is intentionally supplied per call because
    a quote cannot invent a market price when every live input is unavailable.
    """

    max_input_age_ms: int = 5_000
    max_abs_skew_multiplier: float = 1.0
    min_spread_multiplier: float = 0.5
    max_spread_multiplier: float = 3.0
    min_inventory_unwind_multiplier: float = 0.25
    max_inventory_unwind_multiplier: float = 3.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_input_age_ms, bool)
            or not isinstance(self.max_input_age_ms, int)
            or self.max_input_age_ms < 0
        ):
            raise ValueError("max_input_age_ms must be a non-negative integer")
        _require_positive_finite(self.max_abs_skew_multiplier, "max_abs_skew_multiplier")
        _require_positive_finite(self.min_spread_multiplier, "min_spread_multiplier")
        _require_positive_finite(self.max_spread_multiplier, "max_spread_multiplier")
        _require_positive_finite(self.min_inventory_unwind_multiplier, "min_inventory_unwind_multiplier")
        _require_positive_finite(self.max_inventory_unwind_multiplier, "max_inventory_unwind_multiplier")
        if self.min_spread_multiplier > self.max_spread_multiplier:
            raise ValueError("min_spread_multiplier cannot exceed max_spread_multiplier")
        if self.min_inventory_unwind_multiplier > self.max_inventory_unwind_multiplier:
            raise ValueError(
                "min_inventory_unwind_multiplier cannot exceed max_inventory_unwind_multiplier"
            )


@dataclass(frozen=True, slots=True)
class SourceProvenance:
    """One source signal retained in a quote-control audit trail."""

    signal_id: str
    rank: int
    metrics: CandidateMetrics
    event_time_ms: int
    source_file: str
    source_sha256: str
    ingest_version: str

    def __post_init__(self) -> None:
        if not isinstance(self.signal_id, str) or not self.signal_id.strip():
            raise ValueError("signal_id must be a non-empty string")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank <= 0:
            raise ValueError("rank must be a positive integer")
        if not isinstance(self.metrics, CandidateMetrics):
            raise ValueError("metrics must be CandidateMetrics")
        if isinstance(self.event_time_ms, bool) or not isinstance(self.event_time_ms, int) or self.event_time_ms <= 0:
            raise ValueError("event_time_ms must be a positive UTC epoch-millisecond integer")
        if not isinstance(self.source_file, str) or not self.source_file.strip():
            raise ValueError("source_file must be a non-empty string")
        if (
            not isinstance(self.source_sha256, str)
            or len(self.source_sha256) != 64
            or any(character not in "0123456789abcdefABCDEF" for character in self.source_sha256)
        ):
            raise ValueError("source_sha256 must be a SHA-256 digest")
        if not isinstance(self.ingest_version, str) or not self.ingest_version.strip():
            raise ValueError("ingest_version must be a non-empty string")


@dataclass(frozen=True, slots=True)
class QuoteControl:
    """Compact, immutable control plus its accepted-OOS audit provenance.

    The embedded ``snapshot`` is the canonical value passed to a quoting engine.
    Properties provide the quote-domain names while retaining the shared
    ``SignalSnapshot`` schema: ``fair_value`` is ``mid_price`` and
    ``inventory_unwind_multiplier`` is ``size_multiplier``.
    """

    snapshot: SignalSnapshot
    market: MarketIdentity
    freshness: QuoteFreshness
    accepted_signal_ids: tuple[str, ...]
    provenance: tuple[SourceProvenance, ...]
    fallback_reason: QuoteFallbackReason | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.snapshot, SignalSnapshot):
            raise ValueError("snapshot must be a SignalSnapshot")
        if not isinstance(self.market, MarketIdentity):
            raise ValueError("market must be a MarketIdentity")
        if (self.snapshot.venue, self.snapshot.market_type, self.snapshot.symbol) != (
            self.market.venue,
            self.market.market_type,
            self.market.symbol,
        ):
            raise ValueError("snapshot market must match market")
        if not isinstance(self.freshness, QuoteFreshness):
            raise ValueError("freshness must be a QuoteFreshness")
        if not isinstance(self.accepted_signal_ids, tuple) or not self.accepted_signal_ids:
            raise ValueError("accepted_signal_ids must be a non-empty tuple")
        if len(set(self.accepted_signal_ids)) != len(self.accepted_signal_ids) or any(
            not isinstance(signal_id, str) or not signal_id.strip() for signal_id in self.accepted_signal_ids
        ):
            raise ValueError("accepted_signal_ids must be unique non-empty strings")
        if not isinstance(self.provenance, tuple) or any(
            not isinstance(item, SourceProvenance) for item in self.provenance
        ):
            raise ValueError("provenance must be a tuple of SourceProvenance")
        if tuple(item.signal_id for item in self.provenance) != self.accepted_signal_ids[: len(self.provenance)]:
            raise ValueError("provenance must follow accepted_signal_ids order")
        if self.freshness is QuoteFreshness.FRESH:
            if self.fallback_reason is not None or len(self.provenance) != len(self.accepted_signal_ids):
                raise ValueError("fresh quote controls require complete provenance and no fallback reason")
        elif not isinstance(self.fallback_reason, QuoteFallbackReason):
            raise ValueError("non-fresh quote controls require a fallback reason")

    @property
    def fair_value(self) -> float:
        """The fair value provided to quoting, represented by ``mid_price``."""
        return self.snapshot.mid_price

    @property
    def skew_multiplier(self) -> float:
        return self.snapshot.skew_multiplier

    @property
    def spread_multiplier(self) -> float:
        return self.snapshot.spread_multiplier

    @property
    def inventory_unwind_multiplier(self) -> float:
        """The inventory-unwind pace, represented by ``size_multiplier``."""
        return self.snapshot.size_multiplier


def build_quote_control(
    accepted_shortlist: tuple[RankedCandidate, ...],
    signal_snapshots: Mapping[str, SignalSnapshot],
    *,
    event_time_ms: int,
    fallback_fair_value: float,
    config: QuoteControlConfig | None = None,
) -> QuoteControl:
    """Build an audited quote control from an explicit accepted OOS shortlist.

    ``accepted_shortlist`` must be a non-empty tuple of ranked candidates from
    the OOS ranking stage and all candidates must have one exact market identity.
    A supplied snapshot for an unknown signal, or any supplied snapshot from a
    different market, is rejected.  A missing, stale, future, or out-of-bounds
    accepted input instead produces documented fail-closed controls.
    """
    market, candidate_by_id = _validate_shortlist(accepted_shortlist)
    _require_event_time(event_time_ms)
    _require_positive_finite(fallback_fair_value, "fallback_fair_value")
    if config is None:
        config = QuoteControlConfig()
    elif not isinstance(config, QuoteControlConfig):
        raise ValueError("config must be a QuoteControlConfig")
    if not isinstance(signal_snapshots, Mapping):
        raise ValueError("signal_snapshots must be a mapping keyed by signal_id")

    unknown_ids = set(signal_snapshots).difference(candidate_by_id)
    if unknown_ids:
        raise ValueError("signal_snapshots may contain only accepted shortlist signal IDs")

    ordered_ids = tuple(candidate_by_id)
    provenance: list[SourceProvenance] = []
    reason: QuoteFallbackReason | None = None
    for signal_id in ordered_ids:
        snapshot = signal_snapshots.get(signal_id)
        if snapshot is None:
            reason = QuoteFallbackReason.MISSING_INPUT
            break
        if not isinstance(snapshot, SignalSnapshot):
            raise ValueError("signal_snapshots values must be SignalSnapshot instances")
        if (snapshot.venue, snapshot.market_type, snapshot.symbol) != (
            market.venue,
            market.market_type,
            market.symbol,
        ):
            raise ValueError("signal snapshot market identity must match the accepted shortlist")
        provenance.append(_provenance(candidate_by_id[signal_id], snapshot))
        if snapshot.event_time_ms > event_time_ms:
            reason = QuoteFallbackReason.FUTURE_INPUT
            break
        if event_time_ms - snapshot.event_time_ms > config.max_input_age_ms:
            reason = QuoteFallbackReason.STALE_INPUT
            break
        if not _within_input_bounds(snapshot, config):
            reason = QuoteFallbackReason.OUT_OF_BOUNDS_INPUT
            break

    if reason is None:
        snapshot = _aggregate_fresh_snapshot(
            market, event_time_ms, tuple(provenance), signal_snapshots, config
        )
        if snapshot is not None:
            return QuoteControl(snapshot, market, QuoteFreshness.FRESH, ordered_ids, tuple(provenance))
        reason = QuoteFallbackReason.OUT_OF_BOUNDS_INPUT

    freshness = QuoteFreshness.STALE if reason is QuoteFallbackReason.STALE_INPUT else QuoteFreshness.UNAVAILABLE
    snapshot = _fallback_snapshot(
        market, event_time_ms, fallback_fair_value, ordered_ids, tuple(provenance), freshness, reason, config
    )
    return QuoteControl(snapshot, market, freshness, ordered_ids, tuple(provenance), reason)


def derive_quote_control(
    accepted_shortlist: tuple[RankedCandidate, ...],
    signal_snapshots: Mapping[str, SignalSnapshot],
    *,
    event_time_ms: int,
    fallback_fair_value: float,
    config: QuoteControlConfig | None = None,
) -> SignalSnapshot:
    """Return only the canonical :class:`SignalSnapshot` for a quoting engine."""
    return build_quote_control(
        accepted_shortlist,
        signal_snapshots,
        event_time_ms=event_time_ms,
        fallback_fair_value=fallback_fair_value,
        config=config,
    ).snapshot


def _validate_shortlist(
    accepted_shortlist: tuple[RankedCandidate, ...],
) -> tuple[MarketIdentity, dict[str, RankedCandidate]]:
    if not isinstance(accepted_shortlist, tuple) or not accepted_shortlist:
        raise ValueError("accepted_shortlist must be a non-empty tuple of accepted OOS candidates")
    if any(not isinstance(candidate, RankedCandidate) for candidate in accepted_shortlist):
        raise ValueError("accepted_shortlist must contain only RankedCandidate instances")
    market = accepted_shortlist[0].market
    if any(candidate.market != market for candidate in accepted_shortlist):
        raise ValueError("accepted_shortlist cannot mix market identities")
    candidate_by_id = {candidate.signal_id: candidate for candidate in accepted_shortlist}
    if len(candidate_by_id) != len(accepted_shortlist):
        raise ValueError("accepted_shortlist signal IDs must be unique")
    return market, candidate_by_id


def _provenance(candidate: RankedCandidate, snapshot: SignalSnapshot) -> SourceProvenance:
    return SourceProvenance(
        signal_id=candidate.signal_id,
        rank=candidate.rank,
        metrics=candidate.metrics,
        event_time_ms=snapshot.event_time_ms,
        source_file=snapshot.source_file,
        source_sha256=snapshot.source_sha256,
        ingest_version=snapshot.ingest_version,
    )


def _within_input_bounds(snapshot: SignalSnapshot, config: QuoteControlConfig) -> bool:
    return (
        abs(snapshot.skew_multiplier) <= config.max_abs_skew_multiplier
        and config.min_spread_multiplier <= snapshot.spread_multiplier <= config.max_spread_multiplier
        and config.min_inventory_unwind_multiplier
        <= snapshot.size_multiplier
        <= config.max_inventory_unwind_multiplier
    )


def _aggregate_fresh_snapshot(
    market: MarketIdentity,
    event_time_ms: int,
    provenance: tuple[SourceProvenance, ...],
    signal_snapshots: Mapping[str, SignalSnapshot],
    config: QuoteControlConfig,
) -> SignalSnapshot | None:
    count = len(provenance)
    fair_value = sum(signal_snapshots[item.signal_id].mid_price for item in provenance) / count
    skew = sum(signal_snapshots[item.signal_id].skew_multiplier for item in provenance) / count
    spread = sum(signal_snapshots[item.signal_id].spread_multiplier for item in provenance) / count
    unwind = sum(signal_snapshots[item.signal_id].size_multiplier for item in provenance) / count
    confidence = sum(signal_snapshots[item.signal_id].confidence for item in provenance) / count
    if not (
        isfinite(fair_value)
        and isfinite(skew)
        and isfinite(spread)
        and isfinite(unwind)
        and isfinite(confidence)
        and _within_aggregate_bounds(skew, spread, unwind, config)
        and 0.0 <= confidence <= 1.0
    ):
        return None
    return _make_snapshot(
        market,
        event_time_ms,
        fair_value,
        skew,
        spread,
        unwind,
        confidence,
        provenance,
        QuoteFreshness.FRESH,
        None,
    )


def _fallback_snapshot(
    market: MarketIdentity,
    event_time_ms: int,
    fallback_fair_value: float,
    accepted_signal_ids: tuple[str, ...],
    provenance: tuple[SourceProvenance, ...],
    freshness: QuoteFreshness,
    reason: QuoteFallbackReason,
    config: QuoteControlConfig,
) -> SignalSnapshot:
    return _make_snapshot(
        market,
        event_time_ms,
        fallback_fair_value,
        0.0,
        config.max_spread_multiplier,
        config.max_inventory_unwind_multiplier,
        0.0,
        provenance,
        freshness,
        reason,
        accepted_signal_ids,
    )


def _make_snapshot(
    market: MarketIdentity,
    event_time_ms: int,
    fair_value: float,
    skew: float,
    spread: float,
    unwind: float,
    confidence: float,
    provenance: tuple[SourceProvenance, ...],
    freshness: QuoteFreshness,
    fallback_reason: QuoteFallbackReason | None,
    accepted_signal_ids: tuple[str, ...] | None = None,
) -> SignalSnapshot:
    accepted_ids = accepted_signal_ids or tuple(item.signal_id for item in provenance)
    digest = _provenance_digest(market, event_time_ms, accepted_ids, provenance, freshness, fallback_reason)
    return SignalSnapshot(
        venue=market.venue,
        market_type=market.market_type,
        symbol=market.symbol,
        event_time_ms=event_time_ms,
        source_file=_QUOTE_SOURCE_FILE,
        source_sha256=digest,
        ingest_version=_QUOTE_INGEST_VERSION,
        mid_price=fair_value,
        skew_multiplier=skew,
        spread_multiplier=spread,
        size_multiplier=unwind,
        confidence=confidence,
        features=(
            ("accepted_shortlist_count", float(len(accepted_ids))),
            ("quote_freshness", 1.0 if freshness is QuoteFreshness.FRESH else 0.0),
            ("quote_fallback", 0.0 if fallback_reason is None else 1.0),
        ),
    )


def _provenance_digest(
    market: MarketIdentity,
    event_time_ms: int,
    accepted_signal_ids: tuple[str, ...],
    provenance: tuple[SourceProvenance, ...],
    freshness: QuoteFreshness,
    fallback_reason: QuoteFallbackReason | None,
) -> str:
    parts = [
        market.venue,
        market.market_type.value,
        market.symbol,
        str(event_time_ms),
        freshness.value,
        fallback_reason.value if fallback_reason is not None else "",
        *accepted_signal_ids,
    ]
    for item in provenance:
        metrics = item.metrics
        parts.extend(
            (
                str(item.rank),
                str(item.event_time_ms),
                item.source_file,
                item.source_sha256,
                item.ingest_version,
                repr(metrics.effect_size),
                repr(metrics.adverse_selection),
                repr(metrics.net_metric),
                repr(metrics.fold_net_std),
                repr(metrics.regime_net_range),
                repr(metrics.decay_horizon),
                repr(metrics.computational_cost),
            )
        )
    return sha256("\x1f".join(parts).encode()).hexdigest()


def _within_aggregate_bounds(skew: float, spread: float, unwind: float, config: QuoteControlConfig) -> bool:
    return (
        abs(skew) <= config.max_abs_skew_multiplier
        and config.min_spread_multiplier <= spread <= config.max_spread_multiplier
        and config.min_inventory_unwind_multiplier <= unwind <= config.max_inventory_unwind_multiplier
    )


def _require_event_time(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("event_time_ms must be a positive UTC epoch-millisecond integer")


def _require_positive_finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")


__all__ = [
    "QuoteControl",
    "QuoteControlConfig",
    "QuoteFallbackReason",
    "QuoteFreshness",
    "SourceProvenance",
    "build_quote_control",
    "derive_quote_control",
]
