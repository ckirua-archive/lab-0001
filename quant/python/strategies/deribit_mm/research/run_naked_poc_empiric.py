#!/usr/bin/env python3
"""Naked POC / HVN must-hit empiric on Deribit trades (CH HTTP — no MCP).

Tracks tick-binned volume-profile POC/HVNs that price has left (naked /
unmitigated), then measures first-touch mitigation, time-to-touch, post-touch
continuation vs rejection, and whether resting at the node would have been
tagged. Compares against equal-distance mirrored controls.

Prefers ``deribit_mm.strategy.naked_poc`` (engine sibling). Falls back to a
minimal inline tracker only if the module is missing — merge note in JSON.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  PYTHONPATH=/home/dev/dev/lab/quant/python/strategies \\
    /home/dev/.venvs/dev/bin/python research/run_naked_poc_empiric.py
"""

from __future__ import annotations

import json
import math
import sys
import time
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

REPO = Path("/home/dev/dev/lab/quant/python/strategies/deribit_mm").resolve()
QUANT = Path("/home/dev/dev/lab/quant/python/strategies")
if str(QUANT) not in sys.path:
    sys.path.insert(0, str(QUANT))

ENV_PATH = Path.home() / ".env"
INSTRUMENT_KEY = "future:BTC-PERPETUAL"
WINDOW_HOURS = 12.0
TICK_SIZE = 0.5
LOOKBACK_TRADES = 2000
SNAPSHOT_EVERY = 100
TOP_HVN = 3
HVN_MIN_FRAC_OF_POC = 0.25
HORIZONS_MS = (30_000, 60_000, 300_000, 900_000, 3_600_000)
MARKOUT_MS = (1_000, 5_000, 30_000)
OUT_JSON = REPO / "research" / "naked_poc_empiric_summary.json"
PARQUET_FALLBACK = REPO / "research" / "btc_perpetual_trades_fallback.parquet"
BP = 1e-4


# ---------------------------------------------------------------------------
# Prefer strategy module; minimal inline only if sibling not landed
# ---------------------------------------------------------------------------

MODULE_OK = False
try:
    from deribit_mm.strategy.naked_poc import (  # noqa: E402
        NakedPocConfig,
        NakedPocTracker,
        NodeEvent,
        TradeTick,
        TouchMode,
        price_to_tick_index,
        tick_index_to_price,
    )

    MODULE_OK = True
except Exception:  # noqa: BLE001
    NakedPocConfig = None  # type: ignore[misc, assignment]
    NakedPocTracker = None  # type: ignore[misc, assignment]
    NodeEvent = None  # type: ignore[misc, assignment]
    TradeTick = None  # type: ignore[misc, assignment]
    TouchMode = None  # type: ignore[misc, assignment]


@dataclass(frozen=True, slots=True)
class _InlineNode:
    tick: int
    price: float
    kind: Literal["poc", "hvn"]
    created_ts_ms: int
    created_idx: int
    volume: float
    creation_mid: float
    side: Literal["above", "below", "at"]


@dataclass
class _InlineTracker:
    """Minimal tick-bin naked-POC — merge to module when ready."""

    tick_size: float = TICK_SIZE
    lookback_trades: int = LOOKBACK_TRADES
    hvn_top_k: int = TOP_HVN
    hvn_min_frac_of_poc: float = HVN_MIN_FRAC_OF_POC
    refresh_every: int = SNAPSHOT_EVERY
    _buf_ticks: deque[int] = field(default_factory=deque, init=False, repr=False)
    _buf_sizes: deque[float] = field(default_factory=deque, init=False, repr=False)
    _n: int = field(default=0, init=False, repr=False)
    _naked: dict[int, _InlineNode] = field(default_factory=dict, init=False, repr=False)
    born: list[dict[str, Any]] = field(default_factory=list, init=False)
    mitigated: list[dict[str, Any]] = field(default_factory=list, init=False)

    def on_trade(self, ts_ms: int, price: float, size: float) -> None:
        tick = int(round(float(price) / self.tick_size))
        self._buf_ticks.append(tick)
        self._buf_sizes.append(max(0.0, float(size)))
        while len(self._buf_ticks) > self.lookback_trades:
            self._buf_ticks.popleft()
            self._buf_sizes.popleft()
        self._n += 1
        idx = self._n - 1
        # mitigate
        if tick in self._naked:
            node = self._naked.pop(tick)
            self.mitigated.append(
                {
                    "tick": tick,
                    "kind": node.kind,
                    "born_ts": node.created_ts_ms,
                    "born_idx": node.created_idx,
                    "hit_ts": int(ts_ms),
                    "hit_idx": idx,
                    "hit_price": float(price),
                    "creation_mid": node.creation_mid,
                    "price": node.price,
                    "volume": node.volume,
                }
            )
        if (
            len(self._buf_ticks) >= min(self.lookback_trades, 200)
            and self._n % max(1, self.refresh_every) == 0
        ):
            self._birth(int(ts_ms), idx, tick, float(price))

    def _birth(self, ts_ms: int, idx: int, cur_tick: int, cur_px: float) -> None:
        ticks = np.fromiter(self._buf_ticks, dtype=np.int64, count=len(self._buf_ticks))
        sizes = np.fromiter(self._buf_sizes, dtype=np.float64, count=len(self._buf_sizes))
        t_min, t_max = int(ticks.min()), int(ticks.max())
        n_bins = t_max - t_min + 1
        if n_bins <= 0 or n_bins > 200_000:
            return
        hist = np.bincount(ticks - t_min, weights=sizes, minlength=n_bins)
        poc_off = int(np.argmax(hist))
        poc_vol = float(hist[poc_off])
        if poc_vol <= 0:
            return
        cands: list[tuple[str, int, float]] = [("poc", t_min + poc_off, poc_vol)]
        peaks: list[tuple[float, int]] = []
        for i in range(n_bins):
            v = float(hist[i])
            if v <= 0 or i == poc_off:
                continue
            left = float(hist[i - 1]) if i > 0 else -1.0
            right = float(hist[i + 1]) if i + 1 < n_bins else -1.0
            if v > left and v >= right and v >= self.hvn_min_frac_of_poc * poc_vol:
                peaks.append((v, i))
        peaks.sort(reverse=True)
        for v, i in peaks[: self.hvn_top_k]:
            cands.append(("hvn", t_min + i, v))
        for kind, nt, vol in cands:
            if nt in self._naked or nt == cur_tick:
                continue
            side: Literal["above", "below", "at"] = (
                "above" if nt > cur_tick else ("below" if nt < cur_tick else "at")
            )
            node = _InlineNode(
                tick=nt,
                price=float(nt) * self.tick_size,
                kind=kind,  # type: ignore[arg-type]
                created_ts_ms=ts_ms,
                created_idx=idx,
                volume=vol,
                creation_mid=cur_px,
                side=side,
            )
            self._naked[nt] = node
            self.born.append(
                {
                    "tick": nt,
                    "kind": kind,
                    "born_ts": ts_ms,
                    "born_idx": idx,
                    "creation_mid": cur_px,
                    "price": node.price,
                    "volume": vol,
                }
            )


# ---------------------------------------------------------------------------
# Data load: CH HTTP → native driver → parquet
# ---------------------------------------------------------------------------


def load_dotenv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _ch_http_raw(host: str, port: int, user: str, password: str, query: str) -> bytes:
    params = urllib.parse.urlencode({"user": user, "password": password})
    url = f"http://{host}:{port}/?{params}"
    req = urllib.request.Request(url, data=query.encode("utf-8"), method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def load_trades_ch_http(env: dict[str, str], window_hours: float) -> tuple[Any, ...]:
    host = env["CLICKHOUSE_HOST"]
    user = env["CLICKHOUSE_USER"]
    password = env["CLICKHOUSE_PASSWORD"]
    http_port = int(env.get("CLICKHOUSE_HTTP_PORT", "8123"))
    q_max = (
        "SELECT max(received_at_ms) FROM deribit_btc.trades "
        f"WHERE instrument_key = '{INSTRUMENT_KEY}'"
    )
    mx = int(
        _ch_http_raw(host, http_port, user, password, q_max + " FORMAT TabSeparated")
        .decode()
        .strip()
        .splitlines()[0]
    )
    t_start = mx - int(window_hours * 3600 * 1000)
    q = f"""
    SELECT coalesce(exchange_ts_ms, received_at_ms) AS ts,
           toFloat64(price) AS price,
           toFloat64(size) AS size,
           side
    FROM deribit_btc.trades
    WHERE instrument_key = '{INSTRUMENT_KEY}'
      AND received_at_ms > {t_start}
      AND received_at_ms <= {mx}
    ORDER BY ts
    FORMAT TabSeparated
    """
    body = _ch_http_raw(host, http_port, user, password, q)
    return _parse_tsv(body, "clickhouse-http")


def _parse_tsv(body: bytes, source: str) -> tuple[Any, ...]:
    lines = body.decode("utf-8").splitlines()
    ts_l: list[int] = []
    px_l: list[float] = []
    sz_l: list[float] = []
    side_l: list[str] = []
    for line in lines:
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        ts_l.append(int(float(parts[0])))
        px_l.append(float(parts[1]))
        sz_l.append(float(parts[2]))
        side_l.append(str(parts[3]).lower())
    if len(ts_l) < 100:
        raise RuntimeError(f"{source}: too few trades ({len(ts_l)})")
    return (
        np.asarray(ts_l, dtype=np.int64),
        np.asarray(px_l, dtype=np.float64),
        np.asarray(sz_l, dtype=np.float64),
        np.asarray(side_l, dtype=object),
        source,
    )


def load_trades_native(env: dict[str, str], window_hours: float) -> tuple[Any, ...]:
    from clickhouse_driver import Client

    client = Client(
        host=env["CLICKHOUSE_HOST"],
        port=int(env.get("CLICKHOUSE_PORT", "9000")),
        user=env["CLICKHOUSE_USER"],
        password=env["CLICKHOUSE_PASSWORD"],
        database="deribit_btc",
        connect_timeout=5,
        settings={"receive_timeout": 120},
    )
    mx = client.execute(
        "SELECT max(received_at_ms) FROM trades "
        f"WHERE instrument_key = '{INSTRUMENT_KEY}'"
    )[0][0]
    t_start = int(mx) - int(window_hours * 3600 * 1000)
    rows = client.execute(
        f"""
        SELECT coalesce(exchange_ts_ms, received_at_ms) AS ts,
               toFloat64(price) AS price,
               toFloat64(size) AS size,
               side
        FROM trades
        WHERE instrument_key = '{INSTRUMENT_KEY}'
          AND received_at_ms > {t_start}
          AND received_at_ms <= {int(mx)}
        ORDER BY ts
        """
    )
    return (
        np.array([int(r[0]) for r in rows], dtype=np.int64),
        np.array([float(r[1]) for r in rows], dtype=np.float64),
        np.array([float(r[2]) for r in rows], dtype=np.float64),
        np.array([str(r[3]).lower() for r in rows], dtype=object),
        "clickhouse-driver",
    )


def load_trades_parquet(path: Path) -> tuple[Any, ...]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    cols = {c.lower(): c for c in table.column_names}
    ts_c = cols.get("ts") or cols.get("exchange_ts_ms") or cols.get("received_at_ms")
    px_c = cols.get("price")
    sz_c = cols.get("size") or cols.get("amount")
    side_c = cols.get("side")
    if not (ts_c and px_c and sz_c):
        raise RuntimeError(f"parquet missing columns: {table.column_names}")
    ts = np.asarray(table[ts_c].to_numpy(), dtype=np.int64)
    px = np.asarray(table[px_c].to_numpy(), dtype=np.float64)
    sz = np.asarray(table[sz_c].to_numpy(), dtype=np.float64)
    if side_c:
        side = np.asarray([str(x).lower() for x in table[side_c].to_pylist()], dtype=object)
    else:
        side = np.array(["unknown"] * len(ts), dtype=object)
    order = np.argsort(ts)
    return ts[order], px[order], sz[order], side[order], f"parquet:{path.name}"


def load_trades(window_hours: float) -> tuple[Any, ...]:
    env = load_dotenv(ENV_PATH)
    errors: list[str] = []
    if env.get("CLICKHOUSE_HOST"):
        try:
            return load_trades_ch_http(env, window_hours)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"http: {type(exc).__name__}: {exc}")
        try:
            return load_trades_native(env, window_hours)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"native: {type(exc).__name__}: {exc}")
    if PARQUET_FALLBACK.exists():
        try:
            return load_trades_parquet(PARQUET_FALLBACK)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"parquet: {type(exc).__name__}: {exc}")
    raise RuntimeError("all trade loaders failed: " + " | ".join(errors))


# ---------------------------------------------------------------------------
# Empiric
# ---------------------------------------------------------------------------


@dataclass
class LevelOutcome:
    kind: str
    level: str
    created_ts_ms: int
    created_idx: int
    price: float
    side: str
    dist_bps: float
    touched: bool
    touch_ts_ms: int | None
    touch_idx: int | None
    time_to_touch_ms: int | None
    approach: str | None
    markouts_bps: dict[str, float | None]
    rejection: dict[str, bool | None]


def _search_fwd(ts: np.ndarray, t0: int, horizon_ms: int) -> int | None:
    j = int(np.searchsorted(ts, t0 + horizon_ms, side="left"))
    return None if j >= len(ts) else j


def _markouts(
    ts: np.ndarray, px: np.ndarray, hit_idx: int, approach: str
) -> tuple[dict[str, float | None], dict[str, bool | None]]:
    p0 = float(px[hit_idx])
    t0 = int(ts[hit_idx])
    mo: dict[str, float | None] = {}
    rej: dict[str, bool | None] = {}
    for h in MARKOUT_MS:
        key = f"{h // 1000}s"
        j = _search_fwd(ts, t0, h)
        if j is None or p0 <= 0:
            mo[key] = None
            rej[key] = None
            continue
        raw = (float(px[j]) - p0) / p0 / BP
        if approach == "from_above":
            signed = raw
        elif approach == "from_below":
            signed = -raw
        else:
            signed = 0.0
        mo[key] = float(signed)
        rej[key] = bool(signed > 0.0)
    return mo, rej


def _first_touch_idx(
    ticks: np.ndarray, start_idx: int, target_tick: int
) -> int | None:
    if start_idx + 1 >= len(ticks):
        return None
    hits = np.flatnonzero(ticks[start_idx + 1 :] == target_tick)
    if hits.size == 0:
        return None
    return int(start_idx + 1 + hits[0])


def _approach(ticks: np.ndarray, hit_idx: int, target: int) -> str:
    if hit_idx <= 0:
        return "at"
    prev = int(ticks[hit_idx - 1])
    if prev > target:
        return "from_above"
    if prev < target:
        return "from_below"
    return "at"


def _ts_to_idx(ts: np.ndarray, t: int) -> int:
    j = int(np.searchsorted(ts, t, side="left"))
    if j >= len(ts):
        return len(ts) - 1
    return j


def collect_events_module(
    ts: np.ndarray, px: np.ndarray, sz: np.ndarray, side: np.ndarray
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    assert MODULE_OK and NakedPocTracker is not None
    cfg = NakedPocConfig(
        tick_size=TICK_SIZE,
        lookback_trades=LOOKBACK_TRADES,
        top_hvn=TOP_HVN,
        hvn_min_frac_of_poc=HVN_MIN_FRAC_OF_POC,
        touch_mode=TouchMode.TRADE,
        snapshot_every_trades=SNAPSHOT_EVERY,
    )
    tr = NakedPocTracker(cfg)
    born: list[dict[str, Any]] = []
    mitigated: list[dict[str, Any]] = []
    # Map node_id → birth context
    birth_ctx: dict[int, dict[str, Any]] = {}

    for i in range(len(ts)):
        events = tr.update(
            ts=float(ts[i]),
            price=float(px[i]),
            size=float(sz[i]),
            side=str(side[i]),
        )
        for ev in events:
            if ev.kind == "born":
                mid = float(px[i])
                n = ev.node
                ctx = {
                    "node_id": n.node_id,
                    "tick": int(n.tick_index),
                    "kind": str(n.kind),
                    "born_ts": int(n.born_ts),
                    "born_idx": i,
                    "creation_mid": mid,
                    "price": float(n.price),
                    "volume": float(n.volume),
                }
                birth_ctx[n.node_id] = ctx
                born.append(ctx)
            elif ev.kind == "mitigated":
                n = ev.node
                ctx = birth_ctx.get(n.node_id, {})
                mitigated.append(
                    {
                        "node_id": n.node_id,
                        "tick": int(n.tick_index),
                        "kind": str(n.kind),
                        "born_ts": int(ctx.get("born_ts", n.born_ts)),
                        "born_idx": int(ctx.get("born_idx", _ts_to_idx(ts, int(n.born_ts)))),
                        "hit_ts": int(ev.ts),
                        "hit_idx": i,
                        "hit_price": float(ev.hit_price or px[i]),
                        "creation_mid": float(ctx.get("creation_mid", px[i])),
                        "price": float(n.price),
                        "volume": float(n.volume),
                    }
                )
    return born, mitigated, "deribit_mm.strategy.naked_poc"


def collect_events_inline(
    ts: np.ndarray, px: np.ndarray, sz: np.ndarray, side: np.ndarray
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    tr = _InlineTracker()
    for i in range(len(ts)):
        tr.on_trade(int(ts[i]), float(px[i]), float(sz[i]))
    return (
        tr.born,
        tr.mitigated,
        "inline_minimal (merge to deribit_mm.strategy.naked_poc when ready)",
    )


def build_outcomes(
    born: list[dict[str, Any]],
    mitigated: list[dict[str, Any]],
    ts: np.ndarray,
    px: np.ndarray,
) -> list[LevelOutcome]:
    ticks = np.asarray(
        [price_to_tick_index(float(p), TICK_SIZE) if MODULE_OK else int(round(float(p) / TICK_SIZE)) for p in px],
        dtype=np.int64,
    )
    # Index mitigations by (born_idx, tick) or node_id
    mit_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    for m in mitigated:
        mit_by_key[(int(m["born_idx"]), int(m["tick"]))] = m

    outcomes: list[LevelOutcome] = []
    for b in born:
        n_tick = int(b["tick"])
        n_idx = int(b["born_idx"])
        n_ts = int(b["born_ts"])
        n_px = float(b["price"])
        mid = float(b["creation_mid"])
        kind = str(b["kind"])
        dist_bps = abs(n_px - mid) / mid / BP if mid > 0 else 0.0
        side_s = "above" if n_px > mid else ("below" if n_px < mid else "at")

        m = mit_by_key.get((n_idx, n_tick))
        if m is None:
            # Fallback scan (censored or tracker miss)
            touch_idx = _first_touch_idx(ticks, n_idx, n_tick)
        else:
            touch_idx = int(m["hit_idx"])

        if touch_idx is not None:
            approach = _approach(ticks, touch_idx, n_tick)
            mo, rej = _markouts(ts, px, touch_idx, approach)
            outcomes.append(
                LevelOutcome(
                    kind=kind,
                    level="naked",
                    created_ts_ms=n_ts,
                    created_idx=n_idx,
                    price=n_px,
                    side=side_s,
                    dist_bps=float(dist_bps),
                    touched=True,
                    touch_ts_ms=int(ts[touch_idx]),
                    touch_idx=touch_idx,
                    time_to_touch_ms=int(ts[touch_idx] - n_ts),
                    approach=approach,
                    markouts_bps=mo,
                    rejection=rej,
                )
            )
        else:
            outcomes.append(
                LevelOutcome(
                    kind=kind,
                    level="naked",
                    created_ts_ms=n_ts,
                    created_idx=n_idx,
                    price=n_px,
                    side=side_s,
                    dist_bps=float(dist_bps),
                    touched=False,
                    touch_ts_ms=None,
                    touch_idx=None,
                    time_to_touch_ms=None,
                    approach=None,
                    markouts_bps={f"{h // 1000}s": None for h in MARKOUT_MS},
                    rejection={f"{h // 1000}s": None for h in MARKOUT_MS},
                )
            )

        # Mirror control
        mid_tick = (
            price_to_tick_index(mid, TICK_SIZE)
            if MODULE_OK
            else int(round(mid / TICK_SIZE))
        )
        mirror_tick = 2 * mid_tick - n_tick
        if mirror_tick == n_tick:
            continue
        m_touch = _first_touch_idx(ticks, n_idx, mirror_tick)
        m_px = (
            tick_index_to_price(mirror_tick, TICK_SIZE)
            if MODULE_OK
            else float(mirror_tick) * TICK_SIZE
        )
        if m_touch is not None:
            m_app = _approach(ticks, m_touch, mirror_tick)
            mo, rej = _markouts(ts, px, m_touch, m_app)
            outcomes.append(
                LevelOutcome(
                    kind=kind,
                    level="mirror",
                    created_ts_ms=n_ts,
                    created_idx=n_idx,
                    price=m_px,
                    side="mirror",
                    dist_bps=float(dist_bps),
                    touched=True,
                    touch_ts_ms=int(ts[m_touch]),
                    touch_idx=m_touch,
                    time_to_touch_ms=int(ts[m_touch] - n_ts),
                    approach=m_app,
                    markouts_bps=mo,
                    rejection=rej,
                )
            )
        else:
            outcomes.append(
                LevelOutcome(
                    kind=kind,
                    level="mirror",
                    created_ts_ms=n_ts,
                    created_idx=n_idx,
                    price=m_px,
                    side="mirror",
                    dist_bps=float(dist_bps),
                    touched=False,
                    touch_ts_ms=None,
                    touch_idx=None,
                    time_to_touch_ms=None,
                    approach=None,
                    markouts_bps={f"{h // 1000}s": None for h in MARKOUT_MS},
                    rejection={f"{h // 1000}s": None for h in MARKOUT_MS},
                )
            )
    return outcomes


def _cohort_stats(rows: list[LevelOutcome], end_ts: int) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    touched = [r for r in rows if r.touched]
    ttt = np.asarray(
        [r.time_to_touch_ms for r in touched if r.time_to_touch_ms is not None],
        dtype=np.float64,
    )
    horizons: dict[str, Any] = {}
    for h in HORIZONS_MS:
        eligible = 0
        hits = 0
        for r in rows:
            if r.touched and r.time_to_touch_ms is not None and r.time_to_touch_ms <= h:
                eligible += 1
                hits += 1
            elif (end_ts - r.created_ts_ms) >= h:
                eligible += 1
        horizons[f"{h // 1000}s"] = {
            "eligible": eligible,
            "hits": hits,
            "touch_rate": (hits / eligible) if eligible else None,
        }

    markout_summary: dict[str, Any] = {}
    reject_summary: dict[str, Any] = {}
    for key in [f"{h // 1000}s" for h in MARKOUT_MS]:
        vals = [r.markouts_bps[key] for r in touched if r.markouts_bps.get(key) is not None]
        rejs = [r.rejection[key] for r in touched if r.rejection.get(key) is not None]
        if vals:
            a = np.asarray(vals, dtype=np.float64)
            markout_summary[key] = {
                "n": int(a.size),
                "mean_rejection_bps": float(np.mean(a)),
                "p50": float(np.median(a)),
            }
        else:
            markout_summary[key] = {"n": 0, "mean_rejection_bps": None, "p50": None}
        reject_summary[key] = {
            "n": len(rejs),
            "rejection_rate": float(np.mean(np.asarray(rejs, dtype=np.float64))) if rejs else None,
        }

    return {
        "n": n,
        "n_touched": len(touched),
        "touch_rate_uncensored": len(touched) / n if n else None,
        "time_to_touch_ms": {
            "n": int(ttt.size),
            "mean": float(np.mean(ttt)) if ttt.size else None,
            "p50": float(np.median(ttt)) if ttt.size else None,
            "p90": float(np.percentile(ttt, 90)) if ttt.size else None,
        },
        "horizons": horizons,
        "post_touch_markout_rejection_bps": markout_summary,
        "post_touch_rejection_rate": reject_summary,
        "mean_dist_bps": float(np.mean([r.dist_bps for r in rows])) if rows else None,
    }


def summarize(
    outcomes: list[LevelOutcome],
    *,
    tracker_source: str,
    n_trades: int,
    ts: np.ndarray,
    px: np.ndarray,
    data_source: str,
    elapsed_s: float,
) -> dict[str, Any]:
    end_ts = int(ts[-1]) if len(ts) else 0
    naked = [o for o in outcomes if o.level == "naked"]
    mirror = [o for o in outcomes if o.level == "mirror"]
    poc = [o for o in naked if o.kind == "poc"]
    hvn = [o for o in naked if o.kind == "hvn"]
    naked_s = _cohort_stats(naked, end_ts)
    mirror_s = _cohort_stats(mirror, end_ts)

    by_key: dict[tuple[int, str], dict[str, LevelOutcome]] = {}
    for o in outcomes:
        by_key.setdefault((o.created_idx, o.kind), {})[o.level] = o
    matched: dict[str, Any] = {}
    for h in HORIZONS_MS:
        diffs: list[float] = []
        n_pairs = 0
        for pair in by_key.values():
            if "naked" not in pair or "mirror" not in pair:
                continue
            a, b = pair["naked"], pair["mirror"]

            def known(r: LevelOutcome) -> bool | None:
                if r.touched and r.time_to_touch_ms is not None and r.time_to_touch_ms <= h:
                    return True
                if (end_ts - r.created_ts_ms) >= h:
                    return False
                return None

            ka, kb = known(a), known(b)
            if ka is None or kb is None:
                continue
            n_pairs += 1
            diffs.append(float(ka) - float(kb))
        matched[f"{h // 1000}s"] = {
            "n_pairs": n_pairs,
            "hit_rate_diff_naked_minus_mirror": float(np.mean(diffs)) if diffs else None,
        }

    quote_tag = {}
    for h in (30_000, 300_000, 900_000):
        elig = tagged = 0
        for r in naked:
            if r.touched and r.time_to_touch_ms is not None and r.time_to_touch_ms <= h:
                elig += 1
                tagged += 1
            elif (end_ts - r.created_ts_ms) >= h:
                elig += 1
        quote_tag[f"{h // 1000}s"] = {
            "eligible": elig,
            "tagged": tagged,
            "tag_rate": (tagged / elig) if elig else None,
        }

    h5 = naked_s.get("horizons", {}).get("300s", {})
    m5 = mirror_s.get("horizons", {}).get("300s", {})
    naked_rate = h5.get("touch_rate")
    mirror_rate = m5.get("touch_rate")
    mo5 = naked_s.get("post_touch_markout_rejection_bps", {}).get("5s", {})
    mean_rej = mo5.get("mean_rejection_bps")
    diff = (
        (naked_rate - mirror_rate)
        if naked_rate is not None and mirror_rate is not None
        else None
    )

    matched_5m = matched.get("300s", {}).get("hit_rate_diff_naked_minus_mirror")
    matched_15m = matched.get("900s", {}).get("hit_rate_diff_naked_minus_mirror")
    tag_30s = quote_tag.get("30s", {}).get("tag_rate")

    useful = False
    notes: list[str] = []
    if naked_s.get("n", 0) < 30:
        notes.append("too few naked nodes for a firm call")
    else:
        if matched_5m is not None and matched_5m > 0.05:
            notes.append(
                f"matched 5m hit-rate naked−mirror = {matched_5m:+.1%} "
                f"(raw {naked_rate:.1%} vs {mirror_rate:.1%}) — weak longer-horizon magnet"
            )
        elif diff is not None and diff < -0.05:
            notes.append(
                f"naked 5m touch lags mirror by {abs(diff):.1%} — not special must-hit"
            )
        else:
            notes.append(
                f"naked vs mirror 5m touch ≈ flat "
                f"(matched Δ={matched_5m if matched_5m is not None else float('nan'):+.1%})"
            )

        if matched_15m is not None:
            notes.append(f"matched 15m Δ={matched_15m:+.1%}")

        if tag_30s is not None:
            notes.append(f"quote-tag @30s only {tag_30s:.1%} — too slow for MM refresh")

        if mean_rej is not None:
            if mean_rej > 0.15:
                notes.append(
                    f"post-touch 5s leans rejection (+{mean_rej:.2f} bps) — fade-friendly if filled"
                )
                # Only "useful" if magnet + rejection + decent short-horizon tags
                useful = (
                    matched_5m is not None
                    and matched_5m > 0.05
                    and tag_30s is not None
                    and tag_30s >= 0.15
                )
            elif mean_rej < -0.15:
                notes.append(
                    f"post-touch 5s leans continuation ({mean_rej:.2f} bps) — "
                    "adverse if resting at node"
                )
                useful = False
            else:
                notes.append("post-touch 5s rejection≈continuation")

    if useful:
        verdict = (
            "WEAKLY USEFUL as shadow magnet / tag diagnostic — not enough to gate LIVE quotes yet"
        )
    else:
        verdict = (
            "NOT USEFUL for Deribit MM quote placement — "
            "do not rest/prefer naked POC/HVN for fills"
        )

    return {
        "status": "ok",
        "instrument": INSTRUMENT_KEY,
        "window_hours": WINDOW_HOURS,
        "n_trades": int(n_trades),
        "tick_size": TICK_SIZE,
        "lookback_trades": LOOKBACK_TRADES,
        "snapshot_every_trades": SNAPSHOT_EVERY,
        "top_hvn": TOP_HVN,
        "hvn_min_frac_of_poc": HVN_MIN_FRAC_OF_POC,
        "touch_mode": "trade",
        "tracker_source": tracker_source,
        "n_naked_created": naked_s.get("n", 0),
        "n_poc": len(poc),
        "n_hvn": len(hvn),
        "naked": naked_s,
        "mirror": mirror_s,
        "matched_hit_rate_diff": matched,
        "quote_at_naked_would_be_tagged": quote_tag,
        "old_near_far_framing": {
            "method": (
                "rolling 500-trade equal-width 40-bin hist; near≤5bps vs far; "
                "5s aggressor markout"
            ),
            "why_wrong": (
                "Near/far asks whether price is currently close to its own profile peak. "
                "Price almost always sits near the rolling POC/HVN, so the 'near' cohort "
                "dominates and the test never asks whether unmitigated nodes get tagged "
                "(must-hit). That framing cannot validate naked-POC magnets."
            ),
            "prior_json": "research/hvn_empiric_summary.json",
            "prior_near_n": 1030,
            "prior_far_n": 82,
            "prior_near_adverse_bps": -0.22,
            "prior_far_adverse_bps": -0.28,
            "prior_verdict": (
                "near more adverse — do not prefer HVN for resting "
                "(correct rejection of wrong test)"
            ),
        },
        "useful_for_mm_quotes": useful,
        "verdict": verdict + " — " + "; ".join(notes),
        "price_span": {
            "min": float(np.min(px)) if len(px) else None,
            "max": float(np.max(px)) if len(px) else None,
            "last": float(px[-1]) if len(px) else None,
        },
        "data_source": data_source,
        "elapsed_s": elapsed_s,
        "mcp": "never — CH HTTP / native / parquet only",
    }


def main() -> int:
    t0 = time.time()
    summary: dict[str, Any] = {"status": "blocked"}
    try:
        ts, px, sz, side, source = load_trades(WINDOW_HOURS)
    except Exception as exc:  # noqa: BLE001
        summary["blocker"] = f"{type(exc).__name__}: {exc}"
        OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        return 1

    if MODULE_OK:
        born, mitigated, tracker_source = collect_events_module(ts, px, sz, side)
    else:
        born, mitigated, tracker_source = collect_events_inline(ts, px, sz, side)

    outcomes = build_outcomes(born, mitigated, ts, px)
    summary = summarize(
        outcomes,
        tracker_source=tracker_source,
        n_trades=len(ts),
        ts=ts,
        px=px,
        data_source=source,
        elapsed_s=time.time() - t0,
    )
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
