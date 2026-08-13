"""Phase 3 integration contract — scaffold + paper/shadow publisher (see INTEGRATION.md)."""

from .paper import PaperShadowPublisher, load_session_snapshot_row, parse_results_survivors
from .publisher import NoOpProfileSignalPublisher, ProfileSignalPublisher
from .shadow import (
    CompareToBaseline,
    KillSwitch,
    NullShadowSink,
    PaperQuoteOverlay,
    QuoteView,
    ShadowSink,
)
from .state import (
    NEUTRAL_MULT,
    SKEW_ASK,
    SKEW_BID,
    SKEW_NEUTRAL,
    HotPathProfileState,
    HotPathVWAPState,
    ProfileSignalState,
    SessionProfileSnapshot,
    compose_multipliers,
    neutral_state,
)

__all__ = [
    "NEUTRAL_MULT",
    "SKEW_ASK",
    "SKEW_BID",
    "SKEW_NEUTRAL",
    "CompareToBaseline",
    "HotPathProfileState",
    "HotPathVWAPState",
    "KillSwitch",
    "NoOpProfileSignalPublisher",
    "NullShadowSink",
    "PaperQuoteOverlay",
    "PaperShadowPublisher",
    "ProfileSignalPublisher",
    "ProfileSignalState",
    "QuoteView",
    "SessionProfileSnapshot",
    "ShadowSink",
    "compose_multipliers",
    "load_session_snapshot_row",
    "neutral_state",
    "parse_results_survivors",
]
