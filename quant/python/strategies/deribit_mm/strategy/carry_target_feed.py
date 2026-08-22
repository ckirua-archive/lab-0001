"""Fresh, causal paper/live carry feed.

Live operation uses Deribit's public DVOL and BTC-PERPETUAL one-minute APIs.
ClickHouse is deliberately not consulted here: its reproducible historical
panel remains available to research simulations, but stale research data must
never become a live signal.

Both DVOL and RV24 carry exchange timestamps and are subject to a max-age gate.
When either leg is missing or stale, ``target()`` returns zero and the runner
suppresses quotes.
"""

from __future__ import annotations

import math
import json
import os
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from deribit_mm.strategy.carry_target import (
    CarryTargetConfig,
    carry_horizon,
    carry_score,
    carry_target_enabled,
    persistence,
    premium_pp,
    regime_gate_blocks_tilt,
    target_net_delta,
    zscore,
)


def _std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mu = sum(xs) / len(xs)
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs))


PUBLIC_API = "https://www.deribit.com/api/v2/public"
SECONDS_PER_YEAR = 365.25 * 24 * 3600
# Deribit truncates get_volatility_index_data to 1000 rows per request, so a
# single 48h/1m call silently returns only ~16.6h. Page backwards under the cap.
DVOL_CHUNK_MINUTES = 900
# Chart endpoint silently truncates ~5k 1m bars; page backwards for long RV windows.
PRICE_CHUNK_HOURS = 8.0
RV24_WINDOW_S = 24 * 3600
RV30D_WINDOW_S = 30.0 * 86400
RV30D_MIN_COVERAGE_S = 28.0 * 86400
RV30D_BOOTSTRAP_HOURS = 31.0 * 24.0


@dataclass(frozen=True, slots=True)
class TimedValue:
    value: float
    ts_s: float
    source: str


def parse_timestamp_s(value: Any) -> float:
    """Parse ISO-8601 or epoch seconds/ms/us/ns into UTC epoch seconds."""
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError("empty timestamp")
        try:
            value = float(raw)
        except ValueError:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
    ts = float(value)
    magnitude = abs(ts)
    if magnitude >= 1e17:  # ns
        ts /= 1e9
    elif magnitude >= 1e14:  # us
        ts /= 1e6
    elif magnitude >= 1e11:  # ms
        ts /= 1e3
    if not math.isfinite(ts):
        raise ValueError("non-finite timestamp")
    return ts


def _public_json(method: str, params: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
    query = urllib.parse.urlencode(params)
    req = urllib.request.Request(
        f"{PUBLIC_API}/{method}?{query}",
        headers={"User-Agent": "deribit-mm-carry-feed/1"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as response:
        payload = json.load(response)
    if not isinstance(payload, dict) or payload.get("error"):
        raise ValueError(f"Deribit {method} error: {payload.get('error')!r}")
    result = payload.get("result")
    if not isinstance(result, dict):
        raise ValueError(f"Deribit {method} missing result")
    return result


def _fetch_dvol_chunk(
    start_s: float, end_s: float, *, now: float, timeout_s: float
) -> list[TimedValue]:
    result = _public_json(
        "get_volatility_index_data",
        {
            "currency": "BTC",
            "start_timestamp": int(start_s * 1000),
            "end_timestamp": int(end_s * 1000),
            "resolution": "60",  # seconds for this endpoint
        },
        timeout_s=timeout_s,
    )
    out: list[TimedValue] = []
    for row in result.get("data") or []:
        if not isinstance(row, (list, tuple)) or len(row) < 5:
            continue
        try:
            ts_s = parse_timestamp_s(row[0])
            close = float(row[4])
        except (TypeError, ValueError):
            continue
        if close > 0 and math.isfinite(close) and ts_s <= now + 30:
            out.append(TimedValue(close, ts_s, "deribit_public_dvol_1m"))
    return out


def fetch_public_dvol_history(
    *,
    now_s: float | None = None,
    hours: float = 49.0,
    timeout_s: float = 10.0,
) -> list[TimedValue]:
    """Fetch causal BTC DVOL one-minute closes from public Deribit.

    Requests longer than the exchange row cap are paged backwards so the
    z-score lookback is the configured length rather than a truncated prefix.
    """
    now = float(time.time() if now_s is None else now_s)
    oldest_wanted = now - float(hours) * 3600.0
    by_minute: dict[int, TimedValue] = {}
    end = now
    while end > oldest_wanted:
        start = max(oldest_wanted, end - DVOL_CHUNK_MINUTES * 60.0)
        chunk = _fetch_dvol_chunk(start, end, now=now, timeout_s=timeout_s)
        if not chunk:
            break
        for tv in chunk:
            by_minute.setdefault(int(tv.ts_s // 60), tv)
        oldest = min(tv.ts_s for tv in chunk)
        if oldest >= end:  # exchange returned no older rows; stop paging
            break
        end = oldest
    return sorted(by_minute.values(), key=lambda x: x.ts_s)


def fetch_public_price_history(
    *,
    now_s: float | None = None,
    hours: float = 73.0,
    timeout_s: float = 10.0,
) -> list[TimedValue]:
    """Fetch causal BTC-PERPETUAL one-minute closes for RV windows.

    Requests longer than the exchange chart row cap are paged backwards.
    """
    if float(hours) > PRICE_CHUNK_HOURS * 1.25:
        return fetch_public_price_history_paged(
            now_s=now_s, hours=hours, timeout_s=timeout_s
        )
    now = float(time.time() if now_s is None else now_s)
    result = _public_json(
        "get_tradingview_chart_data",
        {
            "instrument_name": "BTC-PERPETUAL",
            "start_timestamp": int((now - hours * 3600) * 1000),
            "end_timestamp": int(now * 1000),
            "resolution": "1",  # minutes for this endpoint
        },
        timeout_s=timeout_s,
    )
    if result.get("status") != "ok":
        raise ValueError(f"Deribit chart status={result.get('status')!r}")
    ticks, closes = result.get("ticks") or [], result.get("close") or []
    if len(ticks) != len(closes):
        raise ValueError("Deribit chart ticks/closes length mismatch")
    out: list[TimedValue] = []
    for raw_ts, raw_close in zip(ticks, closes):
        try:
            ts_s = parse_timestamp_s(raw_ts)
            close = float(raw_close)
        except (TypeError, ValueError):
            continue
        if close > 0 and math.isfinite(close) and ts_s <= now + 30:
            out.append(TimedValue(close, ts_s, "deribit_public_btc_perpetual_1m"))
    out.sort(key=lambda x: x.ts_s)
    return out


def rv_window_series(
    points: list[TimedValue],
    *,
    window_s: float,
    min_coverage_s: float,
    source: str,
) -> list[TimedValue]:
    """Causal trailing realized vol (%) over an arbitrary calendar window (QV-ann)."""
    if len(points) < 2:
        return []
    returns: list[tuple[float, float]] = []
    out: list[TimedValue] = []
    left = 0
    sum_sq = 0.0
    for prev, cur in zip(points, points[1:]):
        dt = cur.ts_s - prev.ts_s
        if dt <= 0 or dt > 5 * 60:
            continue
        ret = math.log(cur.value / prev.value)
        returns.append((cur.ts_s, ret * ret))
        sum_sq += ret * ret
        cutoff = cur.ts_s - window_s
        while left < len(returns) and returns[left][0] < cutoff:
            sum_sq -= returns[left][1]
            left += 1
        window = returns[left:]
        if not window:
            continue
        elapsed = window[-1][0] - window[0][0]
        if elapsed < min_coverage_s:
            continue
        rv = math.sqrt(max(0.0, sum_sq) * SECONDS_PER_YEAR / max(elapsed, 1.0)) * 100.0
        out.append(TimedValue(rv, cur.ts_s, source))
    return out


def rv24_series(points: list[TimedValue], *, min_coverage_s: float = 23 * 3600) -> list[TimedValue]:
    """Causal RV24 from timestamped closes using only observations at or before t."""
    return rv_window_series(
        points,
        window_s=RV24_WINDOW_S,
        min_coverage_s=min_coverage_s,
        source="deribit_public_btc_perpetual_rv24",
    )


def rv30d_series(
    points: list[TimedValue], *, min_coverage_s: float = RV30D_MIN_COVERAGE_S
) -> list[TimedValue]:
    """Causal ~30d trailing RV (QV-ann) for slow-horizon premium scoring."""
    return rv_window_series(
        points,
        window_s=RV30D_WINDOW_S,
        min_coverage_s=min_coverage_s,
        source="deribit_public_btc_perpetual_rv30d",
    )


def fetch_public_price_history_paged(
    *,
    now_s: float | None = None,
    hours: float = 73.0,
    timeout_s: float = 10.0,
) -> list[TimedValue]:
    """Page BTC-PERPETUAL 1m closes backwards past the ~5k-bar chart cap."""
    now = float(time.time() if now_s is None else now_s)
    oldest_wanted = now - float(hours) * 3600.0
    by_minute: dict[int, TimedValue] = {}
    end = now
    n_chunks = 0
    while end > oldest_wanted and n_chunks < 120:
        start = max(oldest_wanted, end - PRICE_CHUNK_HOURS * 3600.0)
        result = _public_json(
            "get_tradingview_chart_data",
            {
                "instrument_name": "BTC-PERPETUAL",
                "start_timestamp": int(start * 1000),
                "end_timestamp": int(end * 1000),
                "resolution": "1",
            },
            timeout_s=timeout_s,
        )
        if result.get("status") != "ok":
            break
        ticks, closes = result.get("ticks") or [], result.get("close") or []
        if not ticks:
            break
        if len(ticks) != len(closes):
            raise ValueError("Deribit chart ticks/closes length mismatch")
        for raw_ts, raw_close in zip(ticks, closes):
            try:
                ts_s = parse_timestamp_s(raw_ts)
                close = float(raw_close)
            except (TypeError, ValueError):
                continue
            if close > 0 and math.isfinite(close) and ts_s <= now + 30:
                by_minute.setdefault(
                    int(ts_s // 60),
                    TimedValue(close, ts_s, "deribit_public_btc_perpetual_1m"),
                )
        oldest = min(parse_timestamp_s(t) for t in ticks)
        if oldest >= end - 60.0:
            break
        end = oldest
        n_chunks += 1
    return sorted(by_minute.values(), key=lambda x: x.ts_s)


@dataclass
class CarryTargetFeed:
    """Timestamp-gated public DVOL + causal RV → carry score / target Δ*.

    Regime gate always uses DVOL−RV24 (``premium``). When
    ``DERIBIT_MM_CARRY_HORIZON=rv30d``, z/score/target map from DVOL−RV≈30d
    (``premium_slow``) once the gate allows.
    """

    z_lookback: int = 48 * 60
    persist_lookback: int = 6 * 60
    rv_window: int = 1440  # minutes of mid buffer for RV24; grown for rv30d
    horizon: str = field(default_factory=carry_horizon)
    dvol_refresh_s: float = 60.0
    max_age_s: float = field(
        default_factory=lambda: max(
            30.0, float(os.environ.get("DERIBIT_MM_CARRY_MAX_AGE_S", "180") or 180)
        )
    )
    request_timeout_s: float = 10.0
    _mids: list[tuple[float, float]] = field(default_factory=list)
    _premiums: list[float] = field(default_factory=list)
    _signs: list[float] = field(default_factory=list)
    _dvol: float | None = None
    _dvol_ts_s: float | None = None
    _rv_ts_s: float | None = None
    _rv_slow_ts_s: float | None = None
    _sample_minute: int | None = None
    _last_dvol_poll: float = 0.0
    _last_score: float = 0.0
    _last_rv: float | None = None  # RV24 (gate / journal)
    _last_rv_slow: float | None = None  # RV30d when horizon=rv30d
    _last_premium: float | None = None  # DVOL−RV24 (gate)
    _last_premium_slow: float | None = None  # DVOL−score-RV
    _last_error: str | None = None

    def __post_init__(self) -> None:
        h = (self.horizon or "rv24").strip().lower()
        object.__setattr__(self, "horizon", h if h in ("rv24", "rv30d") else "rv24")
        if self.horizon == "rv30d" and self.rv_window < int(RV30D_WINDOW_S // 60) + 120:
            object.__setattr__(self, "rv_window", int(RV30D_WINDOW_S // 60) + 120)

    def push_mid(self, ts_s: float, mid: float) -> None:
        if mid <= 0 or not math.isfinite(mid):
            return
        minute_s = math.floor(float(ts_s) / 60.0) * 60.0
        if self._mids and minute_s < self._mids[-1][0]:
            return
        if self._mids and minute_s == self._mids[-1][0]:
            self._mids[-1] = (minute_s, float(mid))
            return
        self._mids.append((minute_s, float(mid)))
        max_n = self.rv_window + 120
        if len(self._mids) > max_n:
            del self._mids[: len(self._mids) - max_n]
        self._recompute()

    def set_dvol(self, dvol_pct: float, ts_s: float | None = None) -> None:
        if math.isfinite(dvol_pct) and dvol_pct > 0:
            self._dvol = float(dvol_pct)
            self._dvol_ts_s = float(time.time() if ts_s is None else ts_s)
            self._recompute()

    def maybe_refresh_dvol(self, now_s: float | None = None) -> None:
        now = float(now_s if now_s is not None else time.time())
        if now - self._last_dvol_poll < self.dvol_refresh_s:
            return
        self._last_dvol_poll = now
        try:
            if not self._mids:
                self._bootstrap_public(now)
            else:
                history = fetch_public_dvol_history(
                    now_s=now, hours=0.25, timeout_s=self.request_timeout_s
                )
                if not history:
                    raise ValueError("empty public DVOL response")
                latest = history[-1]
                self.set_dvol(latest.value, latest.ts_s)
            self._last_error = None
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"

    def _score_rv_series(self, prices: list[TimedValue]) -> list[TimedValue]:
        if self.horizon == "rv30d":
            return rv30d_series(prices)
        return rv24_series(prices)

    def _bootstrap_public(self, now_s: float) -> None:
        price_hours = RV30D_BOOTSTRAP_HOURS if self.horizon == "rv30d" else 73.0
        prices = fetch_public_price_history(
            now_s=now_s, hours=price_hours, timeout_s=self.request_timeout_s
        )
        dvols = fetch_public_dvol_history(
            now_s=now_s, hours=49.0, timeout_s=self.request_timeout_s
        )
        rvs24 = rv24_series(prices)
        rvs_score = self._score_rv_series(prices)
        if not prices or not dvols or not rvs24:
            raise ValueError("insufficient public carry history")
        if self.horizon == "rv30d" and not rvs_score:
            raise ValueError("insufficient public history for RV30d horizon")
        rv24_by_minute = {int(x.ts_s // 60): x for x in rvs24}
        score_by_minute = {int(x.ts_s // 60): x for x in rvs_score}
        premiums: list[float] = []
        signs: list[float] = []
        scores: list[float] = []
        latest_rv24: TimedValue | None = None
        latest_score_rv: TimedValue | None = None
        for dv in dvols[-self.z_lookback :]:
            minute = int(dv.ts_s // 60)
            rv24 = rv24_by_minute.get(minute)
            score_rv = score_by_minute.get(minute)
            if rv24 is None or score_rv is None:
                continue
            # Score / z from horizon tenor; gate premium tracked separately at end.
            prem_score = premium_pp(dv.value, score_rv.value)
            premiums.append(prem_score)
            window = premiums[-self.z_lookback :]
            z = zscore(prem_score, sum(window) / len(window), _std(window))
            signs.append(1.0 if z > 0 else (-1.0 if z < 0 else 0.0))
            pers = persistence(signs, lookback=self.persist_lookback)
            scores.append(carry_score(z, pers))
            latest_rv24 = rv24
            latest_score_rv = score_rv
        if not premiums or latest_rv24 is None or latest_score_rv is None:
            raise ValueError("unable to align public DVOL and RV history")
        latest_dvol = dvols[-1]
        self._mids = [(x.ts_s, x.value) for x in prices[-(self.rv_window + 120) :]]
        self._premiums = premiums[-self.z_lookback :]
        self._signs = signs[-self.persist_lookback :]
        self._dvol = latest_dvol.value
        self._dvol_ts_s = latest_dvol.ts_s
        self._last_rv = latest_rv24.value
        self._rv_ts_s = latest_rv24.ts_s
        self._last_premium = premium_pp(self._dvol, self._last_rv)
        if self.horizon == "rv30d":
            self._last_rv_slow = latest_score_rv.value
            self._rv_slow_ts_s = latest_score_rv.ts_s
            self._last_premium_slow = premium_pp(self._dvol, latest_score_rv.value)
        else:
            self._last_rv_slow = None
            self._rv_slow_ts_s = None
            self._last_premium_slow = self._last_premium
        self._last_score = scores[-1]
        self._sample_minute = int(latest_rv24.ts_s // 60)

    def _recompute(self) -> None:
        if self._dvol is None or len(self._mids) < 30:
            return
        points = [
            TimedValue(value=mid, ts_s=ts_s, source="live_tape_mid")
            for ts_s, mid in self._mids
        ]
        rvs24 = rv24_series(points)
        if not rvs24:
            return
        latest24 = rvs24[-1]
        self._last_rv = latest24.value
        self._rv_ts_s = latest24.ts_s
        prem_gate = premium_pp(self._dvol, latest24.value)
        self._last_premium = prem_gate

        score_rv_val = latest24.value
        if self.horizon == "rv30d":
            rvs_slow = rv30d_series(points)
            if not rvs_slow:
                return
            latest_slow = rvs_slow[-1]
            self._last_rv_slow = latest_slow.value
            self._rv_slow_ts_s = latest_slow.ts_s
            self._last_premium_slow = premium_pp(self._dvol, latest_slow.value)
            score_rv_val = latest_slow.value
        else:
            self._last_rv_slow = None
            self._rv_slow_ts_s = None
            self._last_premium_slow = prem_gate

        prem_score = premium_pp(self._dvol, score_rv_val)
        # One sample per exchange minute: both the DVOL poll and the mid push
        # call this, and double-counting would halve the effective z/persist
        # windows relative to the one-per-minute research panel.
        minute = int(latest24.ts_s // 60)
        resample = minute == self._sample_minute and bool(self._premiums)
        if resample:
            self._premiums[-1] = prem_score
        else:
            self._premiums.append(prem_score)
            self._sample_minute = minute
        if len(self._premiums) > self.z_lookback:
            del self._premiums[: len(self._premiums) - self.z_lookback]
        window = self._premiums
        mu = sum(window) / len(window)
        z = zscore(prem_score, mu, _std(window))
        sign = 1.0 if z > 0 else (-1.0 if z < 0 else 0.0)
        if resample and self._signs:
            self._signs[-1] = sign
        else:
            self._signs.append(sign)
        if len(self._signs) > self.persist_lookback:
            del self._signs[: len(self._signs) - self.persist_lookback]
        pers = persistence(self._signs, lookback=self.persist_lookback)
        self._last_score = carry_score(z, pers)

    def stale_reason(self, now_s: float | None = None) -> str | None:
        now = float(time.time() if now_s is None else now_s)
        if self._last_error and (self._dvol_ts_s is None or self._rv_ts_s is None):
            return self._last_error
        for name, ts_s in (("dvol", self._dvol_ts_s), ("rv24", self._rv_ts_s)):
            if ts_s is None:
                return f"{name}_missing"
            age = now - ts_s
            if age < -30:
                return f"{name}_future_timestamp"
            if age > self.max_age_s:
                return f"{name}_stale age_s={age:.1f} max_age_s={self.max_age_s:.1f}"
        if self._last_rv is None or self._last_premium is None:
            return "signal_missing"
        if self.horizon == "rv30d" and (
            self._last_rv_slow is None or self._last_premium_slow is None
        ):
            return "rv30d_missing"
        return None

    def is_fresh(self, now_s: float | None = None) -> bool:
        return self.stale_reason(now_s) is None

    def regime_gate_reason(self, config: CarryTargetConfig | None = None) -> str | None:
        """Why tilt is suppressed by the regime/sign gate, or None if not blocked.

        Intentionally separate from ``stale_reason`` so ExecStartPre freshness
        preflight still passes when premium is inverted but inputs are live.
        """
        cfg = config or CarryTargetConfig.from_env()
        if not cfg.regime_gate:
            return None
        prem = self._last_premium
        if prem is None:
            return "regime_gate premium_missing"
        if regime_gate_blocks_tilt(
            prem, enabled=True, min_premium_pp=cfg.min_premium_pp
        ):
            return (
                f"regime_gate premium_pp={prem:.4g} "
                f"min_premium_pp={cfg.min_premium_pp:.4g}"
            )
        return None

    def target(
        self,
        equity_btc: float,
        config: CarryTargetConfig | None = None,
        *,
        now_s: float | None = None,
    ) -> float:
        cfg = config or CarryTargetConfig.from_env()
        if not cfg.enabled or not self.is_fresh(now_s):
            return 0.0
        # Fail-closed: inverted / below-floor premium → Δ*=0 (no tilt quotes).
        if self.regime_gate_reason(cfg) is not None:
            return 0.0
        return target_net_delta(
            self._last_score,
            equity_btc=equity_btc,
            tilt_frac=cfg.tilt_frac,
            kappa=cfg.kappa,
            sign=cfg.sign,
        )

    @property
    def score(self) -> float:
        return float(self._last_score)

    @property
    def dvol(self) -> float | None:
        return self._dvol

    @property
    def dvol_ts_s(self) -> float | None:
        return self._dvol_ts_s

    @property
    def rv(self) -> float | None:
        return self._last_rv

    @property
    def rv_ts_s(self) -> float | None:
        return self._rv_ts_s

    @property
    def premium(self) -> float | None:
        """DVOL−RV24 premium used by the regime gate."""
        return self._last_premium

    @property
    def rv_slow(self) -> float | None:
        return self._last_rv_slow

    @property
    def premium_slow(self) -> float | None:
        """Premium used for z/score (RV30d when horizon=rv30d, else RV24)."""
        return self._last_premium_slow

    @property
    def score_tenor(self) -> str:
        return self.horizon

def make_feed_if_enabled() -> CarryTargetFeed | None:
    if not carry_target_enabled():
        return None
    return CarryTargetFeed()


def public_feed_preflight(now_s: float | None = None) -> dict[str, Any]:
    """Fetch and validate the complete live signal; raise when it is not fresh."""
    now = float(time.time() if now_s is None else now_s)
    feed = CarryTargetFeed()
    feed.maybe_refresh_dvol(now)
    reason = feed.stale_reason(now)
    result = {
        "fresh": reason is None,
        "stale_reason": reason,
        "source": "Deribit public DVOL 1m + BTC-PERPETUAL 1m causal RV",
        "horizon": feed.horizon,
        "dvol": feed.dvol,
        "dvol_ts": (
            datetime.fromtimestamp(feed.dvol_ts_s, timezone.utc).isoformat()
            if feed.dvol_ts_s is not None
            else None
        ),
        "rv24": feed.rv,
        "rv_ts": (
            datetime.fromtimestamp(feed.rv_ts_s, timezone.utc).isoformat()
            if feed.rv_ts_s is not None
            else None
        ),
        "rv30d": feed.rv_slow,
        "premium": feed.premium,
        "premium_slow": feed.premium_slow,
        "score": feed.score,
    }
    if reason is not None:
        raise RuntimeError(json.dumps(result, sort_keys=True))
    return result


if __name__ == "__main__":
    try:
        print(json.dumps(public_feed_preflight(), sort_keys=True))
    except Exception as exc:
        print(f"carry feed preflight failed: {exc}")
        raise SystemExit(1)
