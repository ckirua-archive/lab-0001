"""Event-driven inventory MM loop — bar-gated signals, ticker-woken quotes."""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

log = logging.getLogger("stink_quoter.futures.inventory_mm.event_loop")

MmEventReason = Literal["ticker", "bar", "fill", "order", "idle", "signal"]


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
    requote_min_ms: float = 750.0
    mid_drift_bps: float = 5.0
    max_idle_s: float = 5.0
    inflight_guard: bool = True

    @classmethod
    def from_env(cls, *, max_idle_s: float | None = None) -> MmEventLoopConfig:
        idle = max_idle_s if max_idle_s is not None else _env_float("STINK_MM_MAX_IDLE_S", 5.0)
        return cls(
            requote_min_ms=_env_float("STINK_MM_REQUOTE_MIN_MS", 750.0),
            mid_drift_bps=_env_float("STINK_MM_MID_DRIFT_BPS", 5.0),
            max_idle_s=idle,
            inflight_guard=_env_bool("STINK_MM_INFLIGHT_GUARD", True),
        )


@dataclass
class MmEventLoop:
    """Ticker/fill/bar event loop with drift-gated quote refresh."""

    pairs: list[str]
    kraken: Any
    binance: Any
    sig: Any
    engine: Any
    broker: Any
    dry_run: bool
    config: MmEventLoopConfig
    hard_band_frac: float = 1.0
    last_bar: dict[str, int] = field(default_factory=dict)
    last_quote_mid: dict[str, float] = field(default_factory=dict)
    last_reconcile_mono: dict[str, float] = field(default_factory=dict)
    last_target_at_quote: dict[str, float] = field(default_factory=dict)
    last_inv_frac_at_quote: dict[str, float] = field(default_factory=dict)
    reconcile_inflight: dict[str, bool] = field(default_factory=dict)
    _ticker_wake: threading.Event = field(default_factory=threading.Event)
    _last_ticker_mono: float = 0.0
    _pending_events: list[dict[str, Any]] = field(default_factory=list)

    def schedule_ticker(self) -> None:
        """Kraken/Binance on_update callback — lower latency than poll wait."""
        from stink_quoter.futures.inventory_mm.mid_source import drain_gateway_md

        drain_gateway_md()
        self._last_ticker_mono = time.monotonic()
        self._ticker_wake.set()
        self.kraken.notify()

    def _classify_notify(self, events: list[dict[str, Any]]) -> MmEventReason:
        for ev in events:
            kind = str(ev.get("kind", "")).lower()
            if kind == "fill":
                return "fill"
            if kind in ("open_order", "order", "oo"):
                return "order"
        return "fill"

    def wait_events(self) -> MmEventReason:
        """Block until ticker, gateway notify, or max-idle heartbeat."""
        self._ticker_wake.clear()
        self._pending_events.clear()
        remain = float(self.config.max_idle_s)
        ws_ok = bool(self.kraken.connected())

        try:
            from stink_quoter.gateway import shm_binder

            if shm_binder.notify_ring_available():
                pending = shm_binder.drain_notifications()
                if pending:
                    self._pending_events = list(pending)
                    return self._classify_notify(pending)
                woken = shm_binder.wait_cycle_notifications(
                    remain=remain,
                    ws=self.kraken,
                    ws_ok=ws_ok,
                )
                if woken:
                    pending = shm_binder.drain_notifications()
                    if pending:
                        self._pending_events = list(pending)
                        return self._classify_notify(pending)
                    return "ticker"
                return "idle"
        except Exception:
            log.debug("notify wait unavailable; falling back to kraken.wait", exc_info=True)

        if ws_ok:
            if self.kraken.wait(remain) or self._ticker_wake.is_set():
                return "ticker"
        else:
            time.sleep(remain)
        return "idle"

    def new_bar(self, pair: str) -> bool:
        kbars = self.kraken.bars(pair)
        if len(kbars) < 30:
            return False
        bar_ts = int(float(getattr(kbars[-1], "ts", time.time())))
        if self.last_bar.get(pair) == bar_ts:
            return False
        self.last_bar[pair] = bar_ts
        return True

    def _inv_frac(self, pair: str, mid: float) -> float:
        st = self.engine._state.get(pair)
        cap = float(self.engine.pair_cap_usd)
        if st is None or cap <= 0 or mid <= 0:
            return 0.0
        return float(st.inv_size) * mid / cap

    def _coalesce_ok(self, pair: str) -> bool:
        last = self.last_reconcile_mono.get(pair, 0.0)
        elapsed_ms = (time.monotonic() - last) * 1000.0
        return elapsed_ms >= float(self.config.requote_min_ms)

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

        inv_frac = self._inv_frac(pair, mid)
        target = float(self.sig.last_target(pair))

        if reason in ("fill", "order"):
            last_inv = self.last_inv_frac_at_quote.get(pair)
            if last_inv is None or abs(inv_frac - last_inv) > 1e-9:
                return self._coalesce_ok(pair)

        if abs(inv_frac) >= self.hard_band_frac - 1e-9:
            return self._coalesce_ok(pair)

        last_tgt = self.last_target_at_quote.get(pair)
        if last_tgt is not None and abs(target - last_tgt) > 1e-9:
            return self._coalesce_ok(pair)

        if reason == "idle":
            return self._coalesce_ok(pair)

        drift = self._mid_drift_bps(pair, mid)
        if drift >= float(self.config.mid_drift_bps):
            return self._coalesce_ok(pair)

        return False

    def refresh_signal(self, pair: str) -> float | None:
        """Heavy path: numpy features + OFIF targets on new 1m bar."""
        from stink_quoter.futures.binance_toxicity import composite_toxicity_score
        from stink_quoter.futures.inventory_mm.signals import (
            build_features_from_ohlcv,
            merge_binance_tape_volumes,
            pf_to_binance_um,
        )

        kbars = self.kraken.bars(pair)
        if len(kbars) < 30:
            return None
        bar_ts = int(float(getattr(kbars[-1], "ts", time.time())))

        from stink_quoter.futures.inventory_mm.mid_source import resolve_mid

        mid, _src = resolve_mid(pair, self.kraken)
        if mid <= 0:
            return None

        window = kbars[-120:]
        o = np.asarray([float(b.open) for b in window])
        h = np.asarray([float(b.high) for b in window])
        l = np.asarray([float(b.low) for b in window])
        c = np.asarray([float(b.close) for b in window])
        v = np.asarray([float(getattr(b, "volume", 0.0) or 0.0) for b in window])
        bar_ts_arr = np.asarray(
            [int(float(getattr(b, "ts", 0))) for b in window], dtype=np.int64
        )

        um = pf_to_binance_um(pair)
        now_ms = int(time.time() * 1000)
        tox_snap = self.binance.toxicity_snapshot(um, now_ms)
        tox_val = 0.0
        signed_notional: float | None = None
        if tox_snap and tox_snap.get("valid"):
            tox_val = composite_toxicity_score(tox_snap)
            sn = tox_snap.get("signed_notional_60")
            if sn is not None and np.isfinite(sn):
                signed_notional = float(sn)
        tox_arr = np.full(len(c), tox_val)

        bn_mid = float(self.binance.mid(um))
        basis_arr = None
        if bn_mid > 0 and mid > 0:
            basis_usd = self.sig.update_basis(pair, mid, bn_mid)
            basis_bps_val = basis_usd / mid * 1e4
            basis_arr = np.full(len(c), basis_bps_val)

        bn_buy, bn_sell = self.binance.bar_aggressor_volumes(um, bar_ts_arr)
        buy_vol, sell_vol = merge_binance_tape_volumes(
            v,
            binance_buy=bn_buy,
            binance_sell=bn_sell,
            signed_notional_60=signed_notional,
        )
        feats = build_features_from_ohlcv(
            open_=o,
            high=h,
            low=l,
            close=c,
            volume=v,
            buy_vol=buy_vol,
            sell_vol=sell_vol,
            toxicity=tox_arr,
            basis_bps=basis_arr,
        )
        targets = self.sig.targets_from_arrays(pair, feats)
        raw_target = float(targets[-1])
        target = self.sig.apply_target_hysteresis(pair, raw_target)
        flow = float(feats.flow_ema[-1]) if feats.flow_ema.size else 0.0
        self.engine.set_target(pair, target, mid)
        log.info(
            "mm signal %s target=%.4f flow=%.4f tox=%.4f bar_ts=%d",
            pair,
            target,
            flow,
            tox_val,
            bar_ts,
        )
        return target

    def refresh_quotes(self, pair: str, mid: float, reason: str) -> None:
        """Light path: cached target + reconcile."""
        if self.config.inflight_guard and self.reconcile_inflight.get(pair):
            return
        if self.config.inflight_guard:
            self.reconcile_inflight[pair] = True
        t0 = time.monotonic()
        try:
            target = float(self.sig.last_target(pair))
            intents = self.engine.desired_quotes(pair, target_frac=target, mid=mid)
            bar_ts = self.last_bar.get(pair)
            t_reconcile = time.monotonic()
            results = self.broker.reconcile(intents, bar_ts=bar_ts)
            submit_done = time.monotonic()

            self.last_quote_mid[pair] = mid
            prev_reconcile = self.last_reconcile_mono.get(pair, t0)
            self.last_reconcile_mono[pair] = submit_done
            self.last_target_at_quote[pair] = target
            self.last_inv_frac_at_quote[pair] = self._inv_frac(pair, mid)

            drift_bps = self._mid_drift_bps(pair, mid)
            coalesce_ms = (t0 - prev_reconcile) * 1000.0 if prev_reconcile else 0.0
            submit_us = sum(int(r.get("submit_us") or 0) for r in results)
            reconcile_us = int((submit_done - t_reconcile) * 1_000_000)
            log.info(
                "mm requote %s reason=%s target=%.4f mid=%.2f quotes=%d dry=%s "
                "drift_bps=%.2f coalesce_ms=%.1f submit_us=%d reconcile_us=%d",
                pair,
                reason,
                target,
                mid,
                len(intents),
                self.dry_run,
                drift_bps if drift_bps != float("inf") else -1.0,
                coalesce_ms,
                submit_us,
                reconcile_us,
            )
        finally:
            if self.config.inflight_guard:
                self.reconcile_inflight[pair] = False

    def run_once(self, reason: MmEventReason) -> None:
        from stink_quoter.futures.inventory_mm.mid_source import resolve_mid

        if reason in ("fill", "order"):
            marks = {}
            for pair in self.pairs:
                mid, _ = resolve_mid(pair, self.kraken)
                if mid > 0:
                    marks[pair] = mid
            self.broker.sync_positions_on_wake(reason, marks=marks or None)
        elif reason == "idle":
            self.broker.sync_positions()

        for pair in self.pairs:
            mid, mid_src = resolve_mid(pair, self.kraken)
            if mid <= 0:
                continue
            log.debug("mm mid %s src=%s mid=%.2f", pair, mid_src, mid)

            if self.new_bar(pair):
                if self.refresh_signal(pair) is not None:
                    self.refresh_quotes(pair, mid, "bar")
            elif self.should_requote(pair, mid, reason):
                self.refresh_quotes(pair, mid, reason)

    def run_cycle(self) -> MmEventReason:
        reason = self.wait_events()
        self.run_once(reason)
        return reason
