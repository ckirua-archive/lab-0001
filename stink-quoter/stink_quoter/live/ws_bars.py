"""1m OHLC bar aggregation from Kraken spot WS v2 ``ohlc`` / ``trade`` messages."""

from __future__ import annotations

from dataclasses import dataclass, field

from stink_quoter.live.market import OhlcBar, TradeTick

# Max empty minutes rolled per call. Large gaps stay stale (unhealthy) rather
# than fabricating years of candles in one shot; repeated calls can catch up.
DEFAULT_ROLL_MAX_STEPS = 10


def minute_floor(ts: float | int) -> int:
    t = int(ts)
    return t - (t % 60)


@dataclass
class MinuteBarStore:
    """Closed 1m bars + one in-progress bar, keyed by bar-open unix seconds."""

    max_bars: int = 400
    closed: list[OhlcBar] = field(default_factory=list)
    current: OhlcBar | None = None
    last_update_ts: float = 0.0  # wall / message time of last apply

    def bars(self) -> list[OhlcBar]:
        out = list(self.closed)
        if self.current is not None:
            out.append(self.current)
        if len(out) > self.max_bars:
            out = out[-self.max_bars :]
        return out

    def latest_bar_ts(self) -> int | None:
        if self.current is not None:
            return int(self.current.ts)
        if self.closed:
            return int(self.closed[-1].ts)
        return None

    def bar_clock_lag_s(self, now: float) -> float:
        """Seconds wall-clock minute is ahead of the latest bar open minute.

        0 means we have a bar for ``minute_floor(now)`` (closed or in-progress).
        """
        latest = self.latest_bar_ts()
        if latest is None:
            return float("inf")
        return max(0.0, float(minute_floor(now) - latest))

    def apply_ohlc(self, bar: OhlcBar, *, now: float) -> bool:
        """Merge a WS candle (snapshot row or trade-triggered update)."""
        if bar.ts <= 0 or bar.open <= 0:
            return False
        self.last_update_ts = float(now)
        if self.current is None:
            self.current = bar
            return True
        if bar.ts == self.current.ts:
            self.current = bar
            return True
        if bar.ts > self.current.ts:
            self._push_closed(self.current)
            self.current = bar
            return True
        # Historical / out-of-order snapshot row
        return self._upsert_closed(bar)

    def apply_trade(self, tick: TradeTick, *, now: float) -> bool:
        """Aggregate a public trade into the in-progress 1m bar."""
        if tick.price <= 0 or tick.volume <= 0:
            return False
        open_ts = minute_floor(tick.ts)
        self.last_update_ts = float(now)
        cur = self.current
        if cur is not None and open_ts > cur.ts:
            self._push_closed(cur)
            cur = None
            self.current = None
        if cur is None or cur.ts != open_ts:
            if cur is not None and cur.ts < open_ts:
                self._push_closed(cur)
            self.current = OhlcBar(
                ts=open_ts,
                open=tick.price,
                high=tick.price,
                low=tick.price,
                close=tick.price,
                volume=tick.volume,
                n_trades=1,
            )
            return True
        self.current = OhlcBar(
            ts=cur.ts,
            open=cur.open,
            high=max(cur.high, tick.price),
            low=min(cur.low, tick.price) if cur.low > 0 else tick.price,
            close=tick.price,
            volume=cur.volume + tick.volume,
            n_trades=cur.n_trades + 1,
        )
        return True

    def finalize_to(self, now: float) -> bool:
        """Close the in-progress bar once wall clock passes its minute."""
        cur = self.current
        if cur is None:
            return False
        if float(now) < float(cur.ts) + 60.0:
            return False
        self._push_closed(cur)
        self.current = None
        return True

    def roll_empty_to(
        self, now: float, *, max_steps: int = DEFAULT_ROLL_MAX_STEPS
    ) -> int:
        """Advance the bar clock with flat empty candles through ``minute_floor(now)``.

        On each elapsed minute with no trades: close the prior bar and open a new
        in-progress bar from the last close (standard empty candle). Caps
        ``max_steps`` so a huge gap does not fabricate a long history in one call.
        """
        target = minute_floor(now)
        steps = 0
        limit = max(0, int(max_steps))
        while steps < limit:
            cur = self.current
            if cur is not None and int(cur.ts) >= target:
                break
            if cur is not None and int(cur.ts) < target:
                px = cur.close if cur.close > 0 else cur.open
                if px <= 0:
                    break
                closed_ts = int(cur.ts)
                self._push_closed(cur)
                self.current = OhlcBar(
                    ts=closed_ts + 60,
                    open=px,
                    high=px,
                    low=px,
                    close=px,
                    volume=0.0,
                    n_trades=0,
                )
                self.last_update_ts = float(now)
                steps += 1
                continue
            # No in-progress bar — open the next minute from last close if needed.
            if not self.closed:
                break
            last = self.closed[-1]
            next_ts = int(last.ts) + 60
            if next_ts > target:
                break
            px = last.close if last.close > 0 else last.open
            if px <= 0:
                break
            self.current = OhlcBar(
                ts=next_ts,
                open=px,
                high=px,
                low=px,
                close=px,
                volume=0.0,
                n_trades=0,
            )
            self.last_update_ts = float(now)
            steps += 1
        return steps

    def seed_bars(self, rows: list[OhlcBar], *, now: float) -> int:
        """Replace/merge REST seed bars; last row becomes current if open minute."""
        if not rows:
            return 0
        n = 0
        sorted_rows = sorted(rows, key=lambda b: b.ts)
        open_now = minute_floor(now)
        for b in sorted_rows[:-1]:
            if self._upsert_closed(b):
                n += 1
        last = sorted_rows[-1]
        if last.ts >= open_now:
            if self.current is None or last.ts >= self.current.ts:
                self.current = last
                n += 1
        else:
            if self._upsert_closed(last):
                n += 1
        self.last_update_ts = float(now)
        return n

    def _push_closed(self, bar: OhlcBar) -> None:
        self._upsert_closed(bar)
        self.current = None

    def _upsert_closed(self, bar: OhlcBar) -> bool:
        by_ts = {b.ts: b for b in self.closed}
        is_new = bar.ts not in by_ts
        by_ts[bar.ts] = bar
        self.closed = [by_ts[t] for t in sorted(by_ts)][-self.max_bars :]
        return is_new


__all__ = ["MinuteBarStore", "minute_floor", "DEFAULT_ROLL_MAX_STEPS"]
