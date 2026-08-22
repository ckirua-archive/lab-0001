"""Fill markout logger — mid at fill + deferred horizons → ClickHouse.

Port of ``deribit_mm.markout`` for Kraken. Logging-only: does not change the quote
model. Enable with ``KRAKEN_MM_MARKOUT_LOG=1`` (default on when ClickHouse host set).

``kraken_mm.fills_markouts`` existed in the schema but had no writer at all — the
runner never scheduled markouts — which is why the table stayed empty. Wiring is one
call in ``runner._emit_fills_ch``; see ``docs/MARKOUTS.md``.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Sequence

log = logging.getLogger("kraken_mm.markout")

BP = 1e-4
DEFAULT_HORIZONS_S = (1.0, 5.0, 30.0)


def markout_log_enabled() -> bool:
    raw = os.environ.get("KRAKEN_MM_MARKOUT_LOG", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    try:
        from kraken_mm.clickhouse import clickhouse_enabled

        return clickhouse_enabled()
    except Exception:
        return bool((os.environ.get("CLICKHOUSE_HOST") or "").strip())


def signed_markout_bps(
    *,
    side: str,
    mid_at_fill: float,
    mid_later: float | None,
) -> float | None:
    """Maker-perspective: buy fill profits if mid rises; sell if mid falls."""
    if mid_later is None:
        return None
    m0 = float(mid_at_fill)
    m1 = float(mid_later)
    if not (m0 > 0.0 and m1 > 0.0):
        return None
    ret = (m1 - m0) / m0 / BP
    s = str(side).strip().lower()
    if s in ("buy", "bid", "long"):
        return ret
    if s in ("sell", "ask", "short"):
        return -ret
    return None


def fee_bps_from_row(row: Mapping[str, Any], *, mid: float | None = None) -> float | None:
    """Fee as bps of fill notional.

    Kraken Futures ``fee`` is quote-currency (USD). Dividing by coin size alone
    (Deribit-style BTC fee / BTC size) yields nonsense ~price/BP figures.
    """
    fee = row.get("fee_est_btc")
    if fee is None:
        fee = row.get("fee")
    if fee is None:
        return None
    amt = row.get("amount")
    if amt is None:
        amt = row.get("amount_btc")
    if amt is None:
        return None
    try:
        f = abs(float(fee))
        a = abs(float(amt))
    except (TypeError, ValueError):
        return None
    if a <= 0.0:
        return None
    px: float | None = None
    if mid is not None:
        try:
            px = float(mid)
        except (TypeError, ValueError):
            px = None
    if px is None or not (px > 0.0):
        try:
            px = float(row.get("price") or 0.0) or None
        except (TypeError, ValueError):
            px = None
    if px is not None and px > 0.0:
        return (f / (a * px)) / BP
    # Last resort: fee already a fraction of coin notional.
    return (f / a) / BP


@dataclass
class PendingMarkout:
    trade_id: str
    instrument: str
    side: str
    fill_ts: float
    mid_at_fill: float
    price: float
    amount: float
    amount_btc: float | None
    fee_bps: float | None
    live: int
    src: str
    dedupe_key: str
    horizons_s: tuple[float, ...]
    mids: dict[float, float | None]
    done: set[float]


MidProvider = Callable[[str], float | None]


class MarkoutLogger:
    """Schedule mid samples after fills; persist completed rows to ClickHouse."""

    def __init__(
        self,
        *,
        mid_provider: MidProvider,
        horizons_s: Sequence[float] | None = None,
        poll_s: float = 0.25,
    ) -> None:
        raw_h = os.environ.get("KRAKEN_MM_MARKOUT_HORIZONS_S", "").strip()
        if horizons_s is not None:
            hs = tuple(float(x) for x in horizons_s)
        elif raw_h:
            hs = tuple(float(x) for x in raw_h.split(",") if x.strip())
        else:
            hs = DEFAULT_HORIZONS_S
        self.horizons_s = tuple(sorted(set(hs)))
        self.mid_provider = mid_provider
        self.poll_s = float(poll_s)
        self._lock = threading.RLock()
        self._pending: list[PendingMarkout] = []
        self._seen: set[str] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._n_scheduled = 0
        self._n_emitted = 0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="kraken-markout-logger", daemon=True
        )
        self._thread.start()
        log.info("markout logger started horizons_s=%s", list(self.horizons_s))

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None:
            t.join(timeout=3.0)

    def schedule_fills(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        mids_by_instrument: Mapping[str, float] | None = None,
        live: bool | None = None,
    ) -> int:
        """Queue markout jobs for priced fills with a known mid."""
        if not markout_log_enabled():
            return 0
        from kraken_mm.clickhouse import fill_dedupe_key

        live_flag = (
            int(bool(live))
            if live is not None
            else int(
                os.environ.get("KRAKEN_MM_LIVE_ORDERS", "0").strip()
                in ("1", "true", "yes", "on")
            )
        )
        n = 0
        now = time.time()
        with self._lock:
            for row in rows:
                name = str(row.get("instrument") or row.get("symbol") or "").strip()
                side = str(row.get("side") or row.get("direction") or "").strip().lower()
                if side in ("bid", "long"):
                    side = "buy"
                elif side in ("ask", "short"):
                    side = "sell"
                if side not in ("buy", "sell"):
                    continue
                mid = None
                if mids_by_instrument and name:
                    mid = mids_by_instrument.get(name)
                if mid is None and name:
                    try:
                        mid = self.mid_provider(name)
                    except Exception:
                        mid = None
                if mid is None or not (float(mid) > 0.0):
                    continue
                tid = str(row.get("trade_id") or "").strip()
                if not tid:
                    tid = f"synth-{name}-{int(now * 1000)}-{uuid.uuid4().hex[:8]}"
                key = fill_dedupe_key(dict(row, trade_id=tid, side=side))
                if key in self._seen:
                    continue
                self._seen.add(key)
                if len(self._seen) > 50_000:
                    self._seen = set(list(self._seen)[-25_000:])
                ts = row.get("ts", row.get("timestamp", now))
                try:
                    fill_ts = float(ts)
                    if fill_ts > 1e12:
                        fill_ts /= 1000.0
                except (TypeError, ValueError):
                    fill_ts = now
                try:
                    price = float(row.get("price") or 0.0)
                except (TypeError, ValueError):
                    price = 0.0
                try:
                    amount = float(row.get("amount") or 0.0)
                except (TypeError, ValueError):
                    amount = 0.0
                amt_btc = row.get("amount_btc")
                try:
                    amt_btc_f = float(amt_btc) if amt_btc is not None else None
                except (TypeError, ValueError):
                    amt_btc_f = None
                self._pending.append(
                    PendingMarkout(
                        trade_id=tid,
                        instrument=name,
                        side=side,
                        fill_ts=fill_ts,
                        mid_at_fill=float(mid),
                        price=price,
                        amount=amount,
                        amount_btc=amt_btc_f,
                        fee_bps=fee_bps_from_row(row, mid=float(mid)),
                        live=live_flag,
                        src=str(row.get("src") or ("live" if live_flag else "paper")),
                        dedupe_key=key,
                        horizons_s=self.horizons_s,
                        mids={h: None for h in self.horizons_s},
                        done=set(),
                    )
                )
                self._n_scheduled += 1
                n += 1
        return n

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception:
                log.exception("markout tick failed")
            self._stop.wait(self.poll_s)

    def _tick(self) -> None:
        now = time.time()
        done_rows: list[dict[str, Any]] = []
        with self._lock:
            still: list[PendingMarkout] = []
            for p in self._pending:
                age = now - p.fill_ts
                for h in p.horizons_s:
                    if h in p.done or age + 1e-6 < h:
                        continue
                    try:
                        mid = self.mid_provider(p.instrument)
                    except Exception:
                        mid = None
                    p.mids[h] = float(mid) if mid is not None and float(mid) > 0 else None
                    p.done.add(h)
                if len(p.done) >= len(p.horizons_s):
                    done_rows.append(self._to_row(p))
                elif age > max(p.horizons_s, default=30.0) + 60.0:
                    done_rows.append(self._to_row(p))
                else:
                    still.append(p)
            self._pending = still
        if done_rows:
            self._emit(done_rows)

    def _to_row(self, p: PendingMarkout) -> dict[str, Any]:
        mid_1 = mid_5 = mid_30 = None
        for h, v in p.mids.items():
            if abs(h - 1.0) < 1e-9:
                mid_1 = v
            elif abs(h - 5.0) < 1e-9:
                mid_5 = v
            elif abs(h - 30.0) < 1e-9:
                mid_30 = v
        return {
            "ts": datetime.fromtimestamp(p.fill_ts, tz=timezone.utc),
            "instrument": p.instrument,
            "side": p.side,
            "trade_id": p.trade_id,
            "price": p.price,
            "amount": p.amount,
            "amount_btc": p.amount_btc,
            "mid_at_fill": p.mid_at_fill,
            "mid_1s": mid_1,
            "mid_5s": mid_5,
            "mid_30s": mid_30,
            "markout_1s_bps": signed_markout_bps(
                side=p.side, mid_at_fill=p.mid_at_fill, mid_later=mid_1
            ),
            "markout_5s_bps": signed_markout_bps(
                side=p.side, mid_at_fill=p.mid_at_fill, mid_later=mid_5
            ),
            "markout_30s_bps": signed_markout_bps(
                side=p.side, mid_at_fill=p.mid_at_fill, mid_later=mid_30
            ),
            "fee_bps": p.fee_bps,
            "live": p.live,
            "src": p.src,
            "dedupe_key": p.dedupe_key,
        }

    def _emit(self, rows: list[dict[str, Any]]) -> None:
        try:
            from kraken_mm.clickhouse import emit_markouts

            emit_markouts(rows)
            self._n_emitted += len(rows)
            log.info(
                "markout emitted n=%d total_emitted=%d sample=%s/%s mo5=%s",
                len(rows),
                self._n_emitted,
                rows[0].get("instrument"),
                rows[0].get("side"),
                rows[0].get("markout_5s_bps"),
            )
        except Exception:
            log.exception("markout emit failed")
