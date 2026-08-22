"""Event-driven tick MM loop — Kraken ticker + Binance UM profile updates."""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal

log = logging.getLogger("stink_quoter.futures.tick_mm.event_loop")

TickEventReason = Literal["ticker", "binance", "fill", "order", "idle"]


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
class TickMmEventLoopConfig:
    requote_min_ms: float = 500.0
    mid_drift_bps: float = 4.0
    max_idle_s: float = 5.0
    inflight_guard: bool = True
    md_stale_ms: float = 250.0

    @classmethod
    def from_env(cls, *, max_idle_s: float | None = None) -> TickMmEventLoopConfig:
        idle = max_idle_s if max_idle_s is not None else _env_float("STINK_TICK_MM_MAX_IDLE_S", 5.0)
        return cls(
            requote_min_ms=_env_float("STINK_TICK_MM_REQUOTE_MIN_MS", 500.0),
            mid_drift_bps=_env_float("STINK_TICK_MM_MID_DRIFT_BPS", 4.0),
            max_idle_s=idle,
            inflight_guard=_env_bool("STINK_TICK_MM_INFLIGHT_GUARD", True),
            md_stale_ms=_env_float("STINK_TICK_MM_MD_STALE_MS", 250.0),
        )


def resolve_mid(pair: str, kraken: Any, *, stale_ms: float = 250.0) -> float:
    """Gateway MD when ``STINK_MD_VIA_GATEWAY=1``, else Kraken WS ticker."""
    if _env_bool("STINK_MD_VIA_GATEWAY", False):
        try:
            from stink_quoter.gateway import shm_binder

            for tick in shm_binder.poll_md_ticks(max_n=32):
                sym = str(tick.get("symbol") or tick.get("pair") or "")
                if sym != pair:
                    continue
                mid = float(tick.get("mid") or 0.0)
                if mid > 0:
                    return mid
        except Exception:
            log.debug("gateway md poll failed for %s", pair, exc_info=True)
    kt = kraken.tickers([pair]).get(pair)
    if kt is not None and float(getattr(kt, "mid", 0.0) or 0.0) > 0:
        return float(kt.mid)
    if _env_bool("STINK_MD_FALLBACK_PICOWS", True):
        kt = kraken.tickers([pair]).get(pair)
        if kt is not None:
            return float(getattr(kt, "mid", 0.0) or 0.0)
    del stale_ms
    return 0.0


@dataclass
class TickMmEventLoop:
    pairs: list[str]
    kraken: Any
    binance: Any
    engine: Any
    broker: Any
    bridge: Any
    dry_run: bool
    config: TickMmEventLoopConfig
    last_quote_mid: dict[str, float] = field(default_factory=dict)
    last_reconcile_mono: dict[str, float] = field(default_factory=dict)
    last_inv_frac_at_quote: dict[str, float] = field(default_factory=dict)
    reconcile_inflight: dict[str, bool] = field(default_factory=dict)
    _wake: threading.Event = field(default_factory=threading.Event)

    def schedule_update(self) -> None:
        self._wake.set()
        if hasattr(self.kraken, "notify"):
            self.kraken.notify()

    def _classify_notify(self, events: list[dict[str, Any]]) -> TickEventReason:
        for ev in events:
            kind = str(ev.get("kind", "")).lower()
            if kind == "fill":
                return "fill"
            if kind in ("open_order", "order", "oo"):
                return "order"
        return "fill"

    def wait_events(self) -> TickEventReason:
        self._wake.clear()
        remain = float(self.config.max_idle_s)
        ws_ok = bool(self.kraken.connected())

        try:
            from stink_quoter.gateway import shm_binder

            if shm_binder.notify_ring_available():
                pending = shm_binder.drain_notifications()
                if pending:
                    return self._classify_notify(pending)
                woken = shm_binder.wait_cycle_notifications(
                    remain=remain,
                    ws=self.kraken,
                    ws_ok=ws_ok,
                )
                if woken:
                    pending = shm_binder.drain_notifications()
                    if pending:
                        return self._classify_notify(pending)
                    return "ticker"
                if self._wake.is_set():
                    return "binance"
                return "idle"
        except Exception:
            log.debug("notify wait unavailable; falling back to kraken.wait", exc_info=True)

        deadline = time.monotonic() + remain
        if ws_ok:
            slice_s = min(0.25, remain)
            while time.monotonic() < deadline:
                if self.kraken.wait(slice_s) or self._wake.is_set():
                    return "binance" if self._wake.is_set() else "ticker"
        else:
            time.sleep(remain)
        return "idle"

    def _inv_frac(self, pair: str, mid: float) -> float:
        return self.engine._inv_frac(pair, mid)

    def _coalesce_ok(self, pair: str) -> bool:
        last = self.last_reconcile_mono.get(pair, 0.0)
        return (time.monotonic() - last) * 1000.0 >= float(self.config.requote_min_ms)

    def _mid_drift_bps(self, pair: str, mid: float) -> float:
        last_mid = self.last_quote_mid.get(pair, 0.0)
        if last_mid <= 0:
            return float("inf")
        return abs(mid - last_mid) / last_mid * 1e4

    def should_requote(self, pair: str, mid: float, reason: str) -> bool:
        if mid <= 0:
            return False
        if self.config.inflight_guard and self.reconcile_inflight.get(pair):
            return False
        if reason in ("fill", "order"):
            inv_frac = self._inv_frac(pair, mid)
            last_inv = self.last_inv_frac_at_quote.get(pair)
            if last_inv is None or abs(inv_frac - last_inv) > 1e-9:
                return self._coalesce_ok(pair)
        if reason in ("ticker", "binance"):
            if self._mid_drift_bps(pair, mid) >= float(self.config.mid_drift_bps):
                return self._coalesce_ok(pair)
        if reason == "idle":
            return self._coalesce_ok(pair)
        return False

    def refresh_quotes(self, pair: str, mid: float, reason: str) -> None:
        if self.config.inflight_guard and self.reconcile_inflight.get(pair):
            return
        if self.config.inflight_guard:
            self.reconcile_inflight[pair] = True
        t_decision = time.monotonic()
        try:
            intents = self.engine.desired_quotes(pair, mid=mid)
            t_decided = time.monotonic()
            bar_ts = int(time.time() // 60) * 60
            self.broker.reconcile(intents, bar_ts=bar_ts, reason=reason)
            t_done = time.monotonic()
            self.last_quote_mid[pair] = mid
            self.last_reconcile_mono[pair] = time.monotonic()
            self.last_inv_frac_at_quote[pair] = self._inv_frac(pair, mid)
            log.debug(
                "tick_mm path %s decision_us=%.0f reconcile_us=%.0f reason=%s",
                pair,
                (t_decided - t_decision) * 1e6,
                (t_done - t_decided) * 1e6,
                reason,
            )
        finally:
            if self.config.inflight_guard:
                self.reconcile_inflight[pair] = False

    def run_once(self, reason: TickEventReason) -> None:
        now_ms = int(time.time() * 1000)
        self.bridge.ingest_binance(self.binance, now_ms=now_ms)
        if reason in ("fill", "order"):
            self.broker.sync_positions()

        for pair in self.pairs:
            mid = resolve_mid(pair, self.kraken, stale_ms=self.config.md_stale_ms)
            if mid <= 0:
                continue
            if self.should_requote(pair, mid, reason):
                self.refresh_quotes(pair, mid, reason)

    def run_cycle(self) -> TickEventReason:
        reason = self.wait_events()
        self.run_once(reason)
        return reason


__all__ = ["TickMmEventLoop", "TickMmEventLoopConfig", "resolve_mid"]
