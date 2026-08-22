"""UTC calendar-day equity baseline for Deribit MM daily PnL.

``daily_pnl = equity - day_open_equity`` (fee-inclusive via equity).

Baseline is the first equity observed on the UTC day, persisted to a local state
file so process restarts mid-day keep the same open. Mirrors Kraken/stink
``day_key`` / ``day_pnl`` persistence, but uses equity mark instead of summing
realized fill PnL (better for inventory MM).

On cold start (missing/stale state), best-effort bootstrap uses the earliest
``account_snapshots.equity`` for that UTC day from ClickHouse when available.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger("deribit_mm.daily_pnl")

DEFAULT_STATE_PATH = (
    Path(__file__).resolve().parents[2] / "logs" / "deribit_mm_daily_pnl.json"
)


def daily_pnl_enabled() -> bool:
    raw = (os.environ.get("DERIBIT_MM_DAILY_PNL") or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def state_path_from_env() -> Path:
    raw = (os.environ.get("DERIBIT_MM_DAILY_PNL_STATE") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return DEFAULT_STATE_PATH


def utc_day_key(now: float | None = None) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(now if now is not None else time.time()))


@dataclass
class DayOpenSnapshot:
    day_key: str
    day_open_equity: float
    daily_pnl: float
    rolled: bool


class DayOpenEquityTracker:
    """Persist UTC day-open equity across MM process restarts."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path or state_path_from_env())
        self.day_key: str = ""
        self.day_open_equity: float | None = None
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text())
        except (OSError, json.JSONDecodeError) as e:
            log.warning("daily_pnl state load failed path=%s err=%s", self.path, e)
            return
        if not isinstance(raw, dict):
            return
        key = str(raw.get("day_key") or "").strip()
        eq = raw.get("day_open_equity")
        if not key or eq is None:
            return
        try:
            self.day_key = key
            self.day_open_equity = float(eq)
        except (TypeError, ValueError):
            self.day_key = ""
            self.day_open_equity = None

    def _bootstrap_from_ch(self, day: str) -> float | None:
        """Best-effort: earliest live equity on ``day`` from account_snapshots."""
        try:
            from deribit_mm.clickhouse import DEFAULT_SNAPSHOTS_TABLE, get_emitter

            em = get_emitter()
            if em is None:
                return None
            client = em._get_client()
            rows = client.execute(
                f"""
                SELECT equity
                FROM {em.database}.{DEFAULT_SNAPSHOTS_TABLE}
                WHERE toDate(ts) = toDate(%(day)s)
                  AND src != 'smoke'
                ORDER BY ts ASC
                LIMIT 1
                """,
                {"day": day},
            )
            if not rows:
                return None
            return float(rows[0][0])
        except Exception:
            log.debug("daily_pnl CH bootstrap skipped", exc_info=True)
            return None

    def save(self) -> None:
        if self.day_open_equity is None or not self.day_key:
            return
        payload: dict[str, Any] = {
            "version": 1,
            "day_key": self.day_key,
            "day_open_equity": float(self.day_open_equity),
            "updated_ts": time.time(),
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2) + "\n")
            tmp.replace(self.path)
        except OSError as e:
            log.warning("daily_pnl state save failed path=%s err=%s", self.path, e)

    def update(self, equity: float, *, now: float | None = None) -> DayOpenSnapshot:
        """Return day-open / daily_pnl for ``equity``; roll baseline on new UTC day."""
        day = utc_day_key(now)
        rolled = False
        if self.day_key != day or self.day_open_equity is None:
            boot = self._bootstrap_from_ch(day) if self.day_key != day else None
            self.day_key = day
            self.day_open_equity = float(boot if boot is not None else equity)
            rolled = True
            self.save()
            src = "ch" if boot is not None else "live"
            log.info(
                "pnl day_open_equity=%.8f day_key=%s src=%s path=%s",
                self.day_open_equity,
                self.day_key,
                src,
                self.path,
            )
        assert self.day_open_equity is not None
        daily = float(equity) - float(self.day_open_equity)
        return DayOpenSnapshot(
            day_key=self.day_key,
            day_open_equity=float(self.day_open_equity),
            daily_pnl=daily,
            rolled=rolled,
        )
