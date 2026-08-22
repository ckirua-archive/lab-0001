"""Event-driven MM loop — wake on MD/notify; drift-gated requote."""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal

log = logging.getLogger("kraken_mm.event_loop")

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
    # Coalesce still needed — REST OE p50 ~670 ms; keep requote << 750 ms poll.
    requote_min_ms: float = 150.0
    mid_drift_bps: float = 1.5
    # 0 = off (use mid_drift_bps only). When >0, requote when mid moves ≥ this
    # many bps (inventory-hygiene mid-follow; default OFF so LIVE unchanged).
    mid_follow_requote_bps: float = 0.0
    max_idle_s: float = 2.0
    order_wake_requote: bool = False
    inflight_guard: bool = True
    prefer_shm_notify: bool = True
    prefer_shm_md: bool = True

    @classmethod
    def from_env(cls) -> MmEventLoopConfig:
        prefer_shm = _env_bool("KRAKEN_GATEWAY_SHM_NOTIFY", True) or _env_bool(
            "KRAKEN_GATEWAY_SHM", False
        )
        prefer_md = (
            _env_bool("KRAKEN_MD_VIA_GATEWAY", True)
            or _env_bool("KRAKEN_GATEWAY_MD_VIA_GATEWAY", False)
            or _env_bool("STINK_MD_VIA_GATEWAY", False)
        )
        # Idle backoff: prefer MAX_IDLE; fall back to legacy POLL_S when unset.
        idle = _env_float("KRAKEN_MM_MAX_IDLE_S", 0.0)
        if idle <= 0:
            idle = _env_float("KRAKEN_MM_POLL_S", 2.0)
        return cls(
            requote_min_ms=_env_float("KRAKEN_MM_REQUOTE_MIN_MS", 150.0),
            mid_drift_bps=_env_float("KRAKEN_MM_MID_DRIFT_BPS", 1.5),
            mid_follow_requote_bps=max(
                0.0, _env_float("KRAKEN_MM_MID_FOLLOW_REQUOTE_BPS", 0.0)
            ),
            max_idle_s=idle,
            order_wake_requote=_env_bool("KRAKEN_MM_ORDER_WAKE_REQUOTE", False),
            inflight_guard=_env_bool("KRAKEN_MM_INFLIGHT_GUARD", True),
            prefer_shm_notify=prefer_shm,
            prefer_shm_md=prefer_md,
        )


@dataclass
class MmEventLoop:
    """MD/notify event loop with drift-gated quote refresh."""

    config: MmEventLoopConfig = field(default_factory=MmEventLoopConfig.from_env)
    last_quote_mid: dict[str, float] = field(default_factory=dict)
    last_reconcile_mono: dict[str, float] = field(default_factory=dict)
    reconcile_inflight: dict[str, bool] = field(default_factory=dict)
    _wake: threading.Event = field(default_factory=threading.Event)
    _pending: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    last_events: list[dict[str, Any]] = field(default_factory=list)
    shm_healthy: bool = False
    stopped: bool = False

    def notify(self, kind: str, payload: dict[str, Any] | None = None) -> None:
        if self.stopped:
            return
        with self._lock:
            self._pending.append({"kind": kind, **(payload or {})})
        self._wake.set()

    def request_stop(self) -> None:
        """Prevent new wakes and release a blocking wait."""
        self.stopped = True
        with self._lock:
            self._pending.clear()
        self._wake.set()

    def drain_pending(self) -> list[dict[str, Any]]:
        with self._lock:
            pending = list(self._pending)
            self._pending.clear()
        return pending

    def wait_events(self) -> MmEventReason:
        if self.stopped:
            return "idle"
        self._wake.clear()
        pending = self.drain_pending()
        if pending:
            return self._classify(pending)

        remain = float(self.config.max_idle_s)
        try:
            from kraken_mm import mid_source
            from kraken_mm import shm_binder

            notify_ok = False
            md_ok = False
            if self.config.prefer_shm_notify and shm_binder.notify_ring_available():
                notify_ok = True
            if self.config.prefer_shm_md and shm_binder.md_ring_available():
                md_ok = True
            self.shm_healthy = notify_ok or md_ok

            if notify_ok:
                shm_pending = shm_binder.drain_notifications()
                if shm_pending:
                    return self._classify(shm_pending)

            if md_ok:
                n_ticks = mid_source.drain_gateway_md()
                if n_ticks > 0:
                    self.last_events = []
                    return "ticker"

            if notify_ok or md_ok:
                # Prefer MD futex for BBO wakes; slice so notify still drains.
                slice_s = min(remain, 0.05)
                deadline = time.monotonic() + remain
                while time.monotonic() < deadline:
                    slice_ms = max(1, int(slice_s * 1000.0))
                    if md_ok and hasattr(shm_binder, "wait_md"):
                        shm_binder.wait_md(timeout_ms=slice_ms)
                    elif notify_ok:
                        shm_binder.wait_notifications(timeout_ms=slice_ms)
                    else:
                        time.sleep(slice_s)

                    if notify_ok:
                        shm_pending = shm_binder.drain_notifications()
                        if shm_pending:
                            return self._classify(shm_pending)
                    if md_ok:
                        n_ticks = mid_source.drain_gateway_md()
                        if n_ticks > 0:
                            self.last_events = []
                            return "ticker"
                    left = deadline - time.monotonic()
                    if left <= 0:
                        break
                    slice_s = min(0.05, left)
                self.last_events = []
                return "idle"
        except Exception:
            log.debug(
                "SHM notify/md wait unavailable; falling back to sleep-poll",
                exc_info=True,
            )
            self.shm_healthy = False

        woken = self._wake.wait(timeout=remain)
        pending = self.drain_pending()
        if pending:
            return self._classify(pending)
        self.last_events = []
        return "ticker" if woken else "idle"

    def _classify(self, events: list[dict[str, Any]]) -> MmEventReason:
        self.last_events = list(events)
        for ev in events:
            kind = str(ev.get("kind", "")).lower()
            if "fill" in kind:
                return "fill"
            if kind in ("order", "open_order", "oo") or "open_orders" in kind:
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

    def _requote_drift_thresh_bps(self) -> float:
        """Effective mid-move threshold for requote.

        Mid-follow flag (default 0/off) overrides to its threshold when set;
        otherwise legacy ``mid_drift_bps`` applies.
        """
        follow = float(self.config.mid_follow_requote_bps or 0.0)
        if follow > 0.0:
            return follow
        return float(self.config.mid_drift_bps)

    def _mid_drift_ok(self, instrument: str, mid: float) -> bool:
        return self._mid_drift_bps(instrument, mid) >= self._requote_drift_thresh_bps()

    def should_requote(self, instrument: str, mid: float, reason: str) -> bool:
        if mid <= 0:
            return False
        if self.config.inflight_guard and self.reconcile_inflight.get(instrument):
            return False
        if reason == "fill":
            return self._coalesce_ok(instrument)
        if reason == "order":
            if self.config.order_wake_requote:
                return self._coalesce_ok(instrument)
            if self._mid_drift_ok(instrument, mid):
                return self._coalesce_ok(instrument)
            return False
        if reason == "idle":
            if self._mid_drift_ok(instrument, mid) or self._idle_elapsed_ok(instrument):
                return self._coalesce_ok(instrument)
            return False
        if self._mid_drift_ok(instrument, mid):
            return self._coalesce_ok(instrument)
        return False

    def mark_quoted(self, instrument: str, mid: float) -> None:
        self.last_quote_mid[instrument] = float(mid)
        self.last_reconcile_mono[instrument] = time.monotonic()
        self.reconcile_inflight[instrument] = False

    def set_inflight(self, instrument: str, value: bool = True) -> None:
        self.reconcile_inflight[instrument] = value
