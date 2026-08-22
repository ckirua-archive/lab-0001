"""Per-instrument rolling print buffers (TTL + maxlen)."""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque
from typing import Iterable

from deribit_mm.tape.models import PrintEvent, normalize_aggressor_side

DEFAULT_WINDOW_S = 30.0
DEFAULT_MAX_PRINTS = 2048


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(float(raw))
    except ValueError:
        return default


class PrintBuffer:
    """Thread-safe multi-instrument deque of ``PrintEvent``.

    Global monotonic ``seq`` supports strategy-side drain cursors so Cartea
    does not re-ingest the same print every quote cycle.
    """

    def __init__(
        self,
        *,
        window_s: float | None = None,
        max_prints: int | None = None,
    ) -> None:
        self.window_s = float(
            window_s
            if window_s is not None
            else _env_float("DERIBIT_MM_TAPE_WINDOW_S", DEFAULT_WINDOW_S)
        )
        self.max_prints = int(
            max_prints
            if max_prints is not None
            else _env_int("DERIBIT_MM_TAPE_MAX_PRINTS", DEFAULT_MAX_PRINTS)
        )
        self._lock = threading.RLock()
        self._by_inst: dict[str, deque[PrintEvent]] = defaultdict(
            lambda: deque(maxlen=max(1, self.max_prints))
        )
        self._seq = 0
        self._seen_ids: dict[str, set[str]] = defaultdict(set)
        self._n_pushed = 0
        self._n_dup = 0

    def clear(self, instrument: str | None = None) -> None:
        with self._lock:
            if instrument is None:
                self._by_inst.clear()
                self._seen_ids.clear()
            else:
                self._by_inst.pop(instrument, None)
                self._seen_ids.pop(instrument, None)

    @property
    def push_count(self) -> int:
        with self._lock:
            return self._n_pushed

    @property
    def dup_count(self) -> int:
        with self._lock:
            return self._n_dup

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq

    def instruments(self) -> list[str]:
        with self._lock:
            return sorted(self._by_inst.keys())

    def push(self, event: PrintEvent) -> PrintEvent | None:
        """Append one print; returns the stored event (with seq) or None if dup/bad."""
        side = normalize_aggressor_side(event.side)
        if side is None:
            return None
        if not (event.price > 0 and event.ts > 0):
            return None
        name = str(event.instrument or "").strip()
        if not name:
            return None
        tid = str(event.trade_id or "").strip()
        with self._lock:
            if tid:
                seen = self._seen_ids[name]
                if tid in seen:
                    self._n_dup += 1
                    return None
                seen.add(tid)
                # Bound id set roughly with buffer depth.
                if len(seen) > self.max_prints * 2:
                    # Drop oldest ids by rebuilding from buffer contents.
                    keep = {p.trade_id for p in self._by_inst[name] if p.trade_id}
                    keep.add(tid)
                    self._seen_ids[name] = keep
            self._seq += 1
            stored = PrintEvent(
                ts=float(event.ts),
                price=float(event.price),
                size=abs(float(event.size)) if event.size else 1.0,
                side=side,
                instrument=name,
                trade_id=tid,
                seq=self._seq,
            )
            buf = self._by_inst[name]
            buf.append(stored)
            self._trim(name, now=stored.ts)
            self._n_pushed += 1
            return stored

    def push_many(self, events: Iterable[PrintEvent]) -> int:
        n = 0
        for ev in events:
            if self.push(ev) is not None:
                n += 1
        return n

    def recent(
        self,
        instrument: str,
        *,
        window_s: float | None = None,
        now: float | None = None,
        after_seq: int = 0,
    ) -> list[PrintEvent]:
        """Return prints in ``[now-window, now]`` with ``seq > after_seq``."""
        win = float(self.window_s if window_s is None else window_s)
        t_now = float(time.time() if now is None else now)
        lo = t_now - max(0.0, win)
        name = str(instrument)
        with self._lock:
            self._trim(name, now=t_now)
            out = [
                p
                for p in self._by_inst.get(name, ())
                if p.ts >= lo and p.seq > int(after_seq)
            ]
            return list(out)

    def snapshot_counts(self) -> dict[str, int]:
        with self._lock:
            return {k: len(v) for k, v in self._by_inst.items()}

    def _trim(self, instrument: str, *, now: float) -> None:
        win = max(0.0, float(self.window_s))
        lo = float(now) - win
        buf = self._by_inst.get(instrument)
        if not buf:
            return
        while buf and buf[0].ts < lo:
            buf.popleft()
