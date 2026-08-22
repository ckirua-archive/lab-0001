"""Event-driven MM loop — wake on book/ticker/fill; drift-gated requote."""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal

log = logging.getLogger("deribit_mm.event_loop")

MmEventReason = Literal["book", "ticker", "fill", "order", "idle"]


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass
class MmEventLoopConfig:
    # SHM wake p99 ≪ 1 ms; coalesce still needed to avoid order spam.
    # CH book sample: |dmid|≥5 bps almost never; ≥1 bps ~0.45% of updates.
    requote_min_ms: float = 400.0
    mid_drift_bps: float = 1.5
    max_idle_s: float = 15.0
    # Own OE echoes: default off (no coalesce-only requote on order wakes).
    order_wake_requote: bool = False
    inflight_guard: bool = True
    prefer_shm_notify: bool = True

    @classmethod
    def from_env(cls) -> MmEventLoopConfig:
        # Prefer SHM wakes when using C++ gateway (default on).
        prefer_shm = _env_bool("DERIBIT_GATEWAY_SHM_NOTIFY", True) or _env_bool(
            "DERIBIT_GATEWAY_SHM", False
        )
        return cls(
            requote_min_ms=_env_float("DERIBIT_MM_REQUOTE_MIN_MS", 400.0),
            mid_drift_bps=_env_float("DERIBIT_MM_MID_DRIFT_BPS", 1.5),
            max_idle_s=_env_float("DERIBIT_MM_MAX_IDLE_S", 15.0),
            order_wake_requote=_env_bool("DERIBIT_MM_ORDER_WAKE_REQUOTE", False),
            inflight_guard=_env_bool("DERIBIT_MM_INFLIGHT_GUARD", True),
            prefer_shm_notify=prefer_shm,
        )


@dataclass
class MmEventLoop:
    """Book/ticker/fill event loop with drift-gated quote refresh."""

    config: MmEventLoopConfig = field(default_factory=MmEventLoopConfig.from_env)
    last_quote_mid: dict[str, float] = field(default_factory=dict)
    last_reconcile_mono: dict[str, float] = field(default_factory=dict)
    reconcile_inflight: dict[str, bool] = field(default_factory=dict)
    _wake: threading.Event = field(default_factory=threading.Event)
    _pending: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    # Last drained batch (SHM / in-proc notify) — for best-effort fill sink hooks.
    last_events: list[dict[str, Any]] = field(default_factory=list)

    def notify(self, kind: str, payload: dict[str, Any] | None = None) -> None:
        with self._lock:
            self._pending.append({"kind": kind, **(payload or {})})
        self._wake.set()

    def drain_pending(self) -> list[dict[str, Any]]:
        with self._lock:
            pending = list(self._pending)
            self._pending.clear()
        return pending

    def wait_events(self) -> MmEventReason:
        self._wake.clear()
        pending = self.drain_pending()
        if pending:
            return self._classify(pending)

        remain = float(self.config.max_idle_s)
        if self.config.prefer_shm_notify:
            try:
                from deribit_mm.gateway import shm_notify

                if shm_notify.notify_ring_available():
                    shm_pending = shm_notify.drain_notifications()
                    if shm_pending:
                        return self._classify(shm_pending)
                    woken = shm_notify.wait_cycle_notifications(remain=remain)
                    shm_pending = shm_notify.drain_notifications()
                    if shm_pending:
                        return self._classify(shm_pending)
                    self.last_events = []
                    return "ticker" if woken else "idle"
            except Exception:
                log.debug(
                    "SHM notify wait unavailable; falling back to sleep-poll",
                    exc_info=True,
                )

        woken = self._wake.wait(timeout=remain)
        pending = self.drain_pending()
        if pending:
            return self._classify(pending)
        self.last_events = []
        return "ticker" if woken else "idle"

    def _classify(self, events: list[dict[str, Any]]) -> MmEventReason:
        self.last_events = list(events)
        for ev in events:
            kind = ev.get("kind", "")
            if isinstance(kind, int):
                from deribit_mm.gateway.shm_notify import classify_kind

                kind = classify_kind(ev)
            else:
                kind = str(kind).lower()
            if kind == "fill":
                return "fill"
            if kind in ("order", "open_order"):
                return "order"
            if kind == "book":
                return "book"
        return "ticker"

    def _coalesce_ok(self, instrument: str) -> bool:
        last = self.last_reconcile_mono.get(instrument, 0.0)
        elapsed_ms = (time.monotonic() - last) * 1000.0
        return elapsed_ms >= float(self.config.requote_min_ms)

    def _mid_drift_bps(self, instrument: str, mid: float) -> float:
        last_mid = self.last_quote_mid.get(instrument, 0.0)
        if last_mid <= 0:
            return float("inf")
        return abs(mid - last_mid) / last_mid * 1e4

    def _idle_elapsed_ok(self, instrument: str) -> bool:
        last = self.last_reconcile_mono.get(instrument, 0.0)
        return (time.monotonic() - last) >= float(self.config.max_idle_s)

    def _mid_drift_ok(self, instrument: str, mid: float) -> bool:
        return self._mid_drift_bps(instrument, mid) >= float(self.config.mid_drift_bps)

    def should_requote(self, instrument: str, mid: float, reason: str) -> bool:
        if mid <= 0:
            return False
        if self.config.inflight_guard and self.reconcile_inflight.get(instrument):
            return False
        # fill: inventory changed — coalesce-only bypass (no mid gate).
        if reason == "fill":
            return self._coalesce_ok(instrument)
        # order: mid drift, or coalesce-only when DERIBIT_MM_ORDER_WAKE_REQUOTE=1.
        if reason == "order":
            if self.config.order_wake_requote:
                return self._coalesce_ok(instrument)
            if self._mid_drift_ok(instrument, mid):
                return self._coalesce_ok(instrument)
            return False
        # idle: mid drift, or elapsed ≥ max_idle_s (still coalesce-gated).
        if reason == "idle":
            if self._mid_drift_ok(instrument, mid) or self._idle_elapsed_ok(instrument):
                return self._coalesce_ok(instrument)
            return False
        # book / ticker: mid drift + coalesce.
        if self._mid_drift_ok(instrument, mid):
            return self._coalesce_ok(instrument)
        return False

    def mark_quoted(self, instrument: str, mid: float) -> None:
        self.last_quote_mid[instrument] = float(mid)
        self.last_reconcile_mono[instrument] = time.monotonic()
        self.reconcile_inflight[instrument] = False

    def set_inflight(self, instrument: str, value: bool = True) -> None:
        self.reconcile_inflight[instrument] = value
