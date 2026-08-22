"""Live/paper Binance forceOrder → ``LiqReversalTracker`` (C++ SHM primary).

Exclusive SPSC consumer for ``binance_force_order`` when ``BINANCE_MD_SHM=1``.
Shadow must not attach to the same ring (use WSS or stay stopped).

Optional ``BINANCE_MD_JSONL_TAIL=1`` tails the C++ JSONL (event_id dedupe).
Apply is gated separately: paper needs ``KRAKEN_MM_LIQ_REVERSAL_APPLY_PAPER=1``;
live needs ``KRAKEN_MM_LIQ_REVERSAL_APPLY_LIVE=1``. ``KRAKEN_MM_LIVE_ORDERS``
alone never enables apply.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from kraken_mm.strategy.liq_reversal import (
    LiqDecision,
    LiqReversalConfig,
    LiqReversalTracker,
    _asof_ts,
    apply_liq_reversal,
    parse_binance_force_order,
)

log = logging.getLogger("kraken_mm.liq_feed")


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def liq_reversal_enabled() -> bool:
    """Master track flag for the MM runner (live or paper/sim)."""
    return (
        _env_bool("KRAKEN_MM_LIQ_REVERSAL", False)
        or _env_bool("LIQ_REVERSAL", False)
        or _env_bool("KRAKEN_MM_LIQ_REVERSAL_APPLY_PAPER", False)
        or _env_bool("KRAKEN_MM_LIQ_REVERSAL_APPLY_LIVE", False)
    )


def liq_apply_quotes(*, paper: bool | None = None) -> bool:
    """When True, ``apply_liq_reversal`` mutates quote intents.

    ``KRAKEN_MM_LIVE_ORDERS`` alone never enables apply. Paper apply and live
    apply are separate explicit flags (both default off).
    """
    if _env_bool("KRAKEN_MM_LIQ_REVERSAL_LOG_ONLY", False):
        return False
    apply_paper = _env_bool("KRAKEN_MM_LIQ_REVERSAL_APPLY_PAPER", False)
    apply_live = _env_bool("KRAKEN_MM_LIQ_REVERSAL_APPLY_LIVE", False)
    if paper is None:
        # LIVE_ORDERS=1 → live path; otherwise treat as paper/sim/dry.
        paper = not _env_bool("KRAKEN_MM_LIVE_ORDERS", False)
    return apply_paper if paper else apply_live


def cpp_force_order_jsonl_path() -> Path | None:
    """Resolve C++ ``BINANCE_MD_JSONL`` path (None = disabled / do not tail)."""
    default = (
        Path(__file__).resolve().parent
        / "research"
        / "out"
        / "binance_md_force_orders.jsonl"
    )
    raw = (
        os.environ.get("BINANCE_MD_JSONL", "").strip()
        or os.environ.get("BINANCE_MD_JSONL_PATH", "").strip()
    )
    if not raw:
        return default
    low = raw.lower()
    if low in ("0", "false", "no", "off", "none", "disabled"):
        return None
    if low in ("1", "true", "yes", "on", "default"):
        return default
    return Path(raw).expanduser()


class LiqReversalFeed:
    """Poll SHM and/or JSONL into a shared tracker."""

    def __init__(self, cfg: LiqReversalConfig | None = None) -> None:
        raw = cfg or LiqReversalConfig.from_env()
        # Runner path always tracks when constructed; apply is gated separately.
        self.cfg = replace(raw, enabled=True)
        self.tracker = LiqReversalTracker(self.cfg)
        self.apply = liq_apply_quotes()
        self.source = "none"
        self.um_events = 0
        self.accepted = 0
        self._last_log_mono = 0.0
        self._last_sig: dict[str, tuple[Any, ...]] = {}
        self._shm_ok = False
        self._jsonl_ok = False
        self._jsonl_path: Path | None = None
        self._jsonl_offset = 0
        self._jsonl_buf = ""
        self._um_filter = {s.upper() for s in self.cfg.um_symbols}
        self._quiet_log_s = max(
            5.0, float(os.environ.get("KRAKEN_MM_LIQ_QUIET_LOG_S", "60") or 60)
        )

    def start(self) -> bool:
        """Attach SHM and/or open JSONL tail. Returns True if any source is live."""
        prefer_shm = _env_bool("BINANCE_MD_SHM", True)
        any_ok = False
        if prefer_shm:
            try:
                from kraken_mm.binance_force_order_shm import (
                    available,
                    open_client,
                    shm_enabled,
                )

                if shm_enabled() and (available() or open_client()):
                    self._shm_ok = True
                    self.source = "shm"
                    ring = os.environ.get(
                        "BINANCE_MD_MD_RING_NAME", "binance_force_order"
                    )
                    log.info(
                        "liq_reversal SHM attached ring=%s apply=%s sparse=%s "
                        "um=%s window_s=%.1f (exclusive SPSC consumer)",
                        ring,
                        int(self.apply),
                        int(self.cfg.sparse.enabled),
                        ",".join(self.cfg.um_symbols),
                        self.cfg.window_s,
                    )
                    any_ok = True
            except Exception as exc:  # noqa: BLE001
                log.warning("liq_reversal SHM attach failed: %s", exc)

        if _env_bool("BINANCE_MD_JSONL_TAIL", False):
            path = cpp_force_order_jsonl_path()
            if path is not None:
                self._jsonl_path = path
                self._jsonl_ok = True
                if path.is_file():
                    self._jsonl_offset = path.stat().st_size
                if self.source == "none":
                    self.source = "jsonl"
                elif self.source == "shm":
                    self.source = "shm+jsonl"
                log.info(
                    "liq_reversal JSONL tail path=%s offset=%d apply=%s",
                    path,
                    self._jsonl_offset,
                    int(self.apply),
                )
                any_ok = True
            else:
                log.info("liq_reversal BINANCE_MD_JSONL_TAIL set but JSONL path disabled")

        if not any_ok:
            self.source = "none"
            self._shm_ok = False
            log.warning(
                "liq_reversal enabled but no forceOrder source "
                "(BINANCE_MD_SHM / BINANCE_MD_JSONL_TAIL) — overlay stays idle"
            )
        return any_ok

    def stop(self) -> None:
        if self._shm_ok:
            try:
                from kraken_mm.binance_force_order_shm import close_client

                close_client()
            except Exception:  # noqa: BLE001
                pass
            self._shm_ok = False
        log.info(
            "liq_reversal detached events=%d accepted=%d src=%s",
            self.um_events,
            self.accepted,
            self.source,
        )

    def _ingest_prints(self, prints: list[Any]) -> int:
        if self._um_filter:
            prints = [p for p in prints if p.symbol.upper() in self._um_filter]
        n = self.tracker.push_many(prints)
        self.accepted += n
        return n

    def _poll_shm(self) -> int:
        if not self._shm_ok:
            return 0
        try:
            from kraken_mm.binance_force_order_shm import (
                events_to_liq_prints,
                poll,
            )
        except Exception:  # noqa: BLE001
            return 0
        rows = poll(max_n=128)
        if not rows:
            return 0
        self.um_events += len(rows)
        return self._ingest_prints(events_to_liq_prints(rows))

    def _poll_jsonl(self) -> int:
        if not self._jsonl_ok or self._jsonl_path is None:
            return 0
        path = self._jsonl_path
        try:
            if not path.is_file():
                return 0
            size = path.stat().st_size
            if size < self._jsonl_offset:
                self._jsonl_offset = 0
                self._jsonl_buf = ""
            if size == self._jsonl_offset:
                return 0
            with path.open("r", encoding="utf-8") as fh:
                fh.seek(self._jsonl_offset)
                chunk = fh.read()
                self._jsonl_offset = fh.tell()
            if not chunk:
                return 0
            self._jsonl_buf += chunk
            added = 0
            while "\n" in self._jsonl_buf:
                line, self._jsonl_buf = self._jsonl_buf.split("\n", 1)
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                event = row.get("event") if isinstance(row, dict) else row
                if not isinstance(event, (dict, list)):
                    continue
                self.um_events += 1
                prints = list(parse_binance_force_order(event, source="um"))
                added += self._ingest_prints(prints)
            return added
        except Exception as exc:  # noqa: BLE001
            log.debug("liq_reversal JSONL poll failed: %s", exc)
            return 0

    def poll(self) -> int:
        """Drain SHM and/or JSONL; return newly accepted prints."""
        return self._poll_shm() + self._poll_jsonl()

    def evaluate(
        self,
        underlying: str,
        *,
        now: float | None = None,
        mid: float | None = None,
    ) -> LiqDecision:
        # Harden here too so a buggy tracker float(now) cannot kill LIVE poll.
        return self.tracker.evaluate(underlying, now=_asof_ts(now), mid=mid)

    def apply_intent(self, intent: Any, decision: LiqDecision) -> tuple[Any, str | None]:
        if not self.apply:
            return intent, None
        return apply_liq_reversal(intent, decision)

    def maybe_log(
        self,
        underlying: str,
        decision: LiqDecision,
        *,
        note: str | None = None,
        force: bool = False,
    ) -> None:
        """Log regime changes immediately; quiet idle at most every quiet_log_s."""
        now_m = time.monotonic()
        cluster = decision.cluster
        sig = (
            decision.regime,
            decision.armed,
            decision.reason,
            decision.fade_side,
            decision.withdraw_bid,
            decision.withdraw_ask,
            round(cluster.total_notional, 0) if cluster else 0,
            int(cluster.n) if cluster else 0,
            note or "",
        )
        prev = self._last_sig.get(underlying)
        changed = prev != sig
        quiet = decision.regime in ("idle", "two_way") or not decision.armed
        if not force and not changed:
            if quiet and (now_m - self._last_log_mono) < self._quiet_log_s:
                return
            if not quiet:
                return
        self._last_sig[underlying] = sig
        self._last_log_mono = now_m
        if quiet:
            log.info(
                "liq_reversal quiet und=%s regime=%s reason=%s armed=%s "
                "n=%s notional=%.0f src=%s events=%d accepted=%d",
                underlying,
                decision.regime,
                decision.reason,
                int(decision.armed),
                int(cluster.n) if cluster else 0,
                float(cluster.total_notional) if cluster else 0.0,
                self.source,
                self.um_events,
                self.accepted,
            )
            return
        log.info(
            "liq_reversal und=%s regime=%s reason=%s fade=%s cascade=%s "
            "withdraw_bid=%s withdraw_ask=%s n=%s notional=%.0f score=%.3f "
            "apply_note=%s src=%s",
            underlying,
            decision.regime,
            decision.reason,
            decision.fade_side or "-",
            decision.cascade_side or "-",
            int(decision.withdraw_bid),
            int(decision.withdraw_ask),
            int(cluster.n) if cluster else 0,
            float(cluster.total_notional) if cluster else 0.0,
            float(cluster.cluster_score) if cluster else 0.0,
            note or "-",
            self.source,
        )


__all__ = [
    "LiqReversalFeed",
    "cpp_force_order_jsonl_path",
    "liq_apply_quotes",
    "liq_reversal_enabled",
]
