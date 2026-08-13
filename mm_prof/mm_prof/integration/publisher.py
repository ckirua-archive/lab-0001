"""Publisher protocol and no-op stub (not wired to a live engine)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .state import (
    HotPathProfileState,
    HotPathVWAPState,
    ProfileSignalState,
    SessionProfileSnapshot,
    neutral_state,
)


@runtime_checkable
class ProfileSignalPublisher(Protocol):
    """Hot-path + snapshot inputs → optional ``ProfileSignalState``.

    C1 binds validated formulas from RESULTS.md; C0 is structural only.
    """

    def on_trade(
        self,
        ts: int,
        price: float,
        qty: float,
        aggressor_side: int,
    ) -> None:
        """Apply one classified trade (``aggressor_side``: +1 buy / -1 sell)."""
        ...

    def on_session_snapshot(self, snapshot: SessionProfileSnapshot) -> None:
        """Replace slow-path session references."""
        ...

    def on_conditioning(
        self,
        *,
        oi_sum: float | None = None,
        funding_rate: float | None = None,
        ts: int | None = None,
    ) -> None:
        """Native-cadence OI/funding conditioning (never tick-resampled)."""
        ...

    def publish(self) -> ProfileSignalState | None:
        """Emit state when multipliers change; ``None`` if unchanged / disabled."""
        ...


class NoOpProfileSignalPublisher:
    """Scaffold publisher: updates local accumulators, never emits signals."""

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol
        self.vwap = HotPathVWAPState()
        self.profile = HotPathProfileState()
        self.session: SessionProfileSnapshot | None = None
        self._oi_sum: float | None = None
        self._funding_rate: float | None = None
        self._cond_ts: int | None = None
        self.enabled: bool = False

    def on_trade(
        self,
        ts: int,
        price: float,
        qty: float,
        aggressor_side: int,
    ) -> None:
        del aggressor_side  # reserved for delta/imbalance signals in C1
        self.vwap.update(ts, price, qty)
        self.profile.update(ts, price, qty)

    def on_session_snapshot(self, snapshot: SessionProfileSnapshot) -> None:
        if snapshot.symbol != self.symbol:
            raise ValueError(
                f"snapshot symbol {snapshot.symbol!r} != publisher {self.symbol!r}"
            )
        self.session = snapshot

    def on_conditioning(
        self,
        *,
        oi_sum: float | None = None,
        funding_rate: float | None = None,
        ts: int | None = None,
    ) -> None:
        if oi_sum is not None:
            self._oi_sum = oi_sum
        if funding_rate is not None:
            self._funding_rate = funding_rate
        if ts is not None:
            self._cond_ts = ts

    def publish(self) -> ProfileSignalState | None:
        if not self.enabled:
            return None
        # Neutral placeholder until RESULTS.md survivors are bound in C1.
        ts = self.vwap.last_ts or (self.session.session_start if self.session else 0)
        state = neutral_state(self.symbol, ts)
        if self.session is not None:
            return ProfileSignalState(
                symbol=self.symbol,
                ts=ts,
                session_id=self.session.session_id,
                ref_poc=self.session.poc,
                ref_vah=self.session.vah,
                ref_val=self.session.val,
                ref_vwap=self.vwap.vwap
                if self.vwap.sum_q > 0.0
                else self.session.vwap,
            )
        return state
