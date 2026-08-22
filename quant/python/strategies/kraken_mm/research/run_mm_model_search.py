#!/usr/bin/env python3
"""Walk-forward MM model search: blunt_live vs blunt+ overlays (v4+).

Hard lesson from v0–v3 FAIL: do **NOT** drop fee floor / join-flood on
microprice/OF “strength”. Those arms flooded fills and lost OOS equity+Sharpe.

v4+ design (paper-inspired, blunt width kept):
  A  v4_of_l2_skew   — blank/reduce adverse side from L2 imb + OF (no extra joins)
  B  v5_vol_clip     — σ-scaled clip from trailing return vol (clip ∝ 1/σ)
  C  v6_as_reserv    — AS inventory reservation lean inside blunt floor (worsen only)
  D  v7_q90_liq      — blunt + q90 fade/cascade skew (ETH previously helped)
  E  v8_combo        — OF/L2 skew + vol clip + AS size g(|q|) + mild q90

All arms keep: fee floor (2+3 bps) + early_soft + TTL antifarm.
Primary: PF_ETHUSD OOS fee-adj equity AND period Sharpe vs blunt_live.
Research only — NO LIVE apply. NO ClickHouse MCP.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies
  PYTHONPATH=. /home/dev/.venvs/dev/bin/python \\
    kraken_mm/research/run_mm_model_search.py
  PYTHONPATH=. ... run_mm_model_search.py --smoke
"""
from __future__ import annotations

import argparse
import bisect
import gzip
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, deque
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO = Path(__file__).resolve().parents[1]
RESEARCH = Path(__file__).resolve().parent
STRATEGIES = REPO.parent
OUT_DIR = RESEARCH / "out"
JSON_OUT = OUT_DIR / "mm_model_search_summary.json"
MD_OUT = OUT_DIR / "MM_MODEL_SEARCH_BAKEOFF.md"
PNG_OUT = OUT_DIR / "mm_model_search_equity.png"
DESIGN_MD = RESEARCH / "MM_MODEL_SEARCH.md"
SHADOW_DIR = Path.home() / ".local/share/kraken-mm/orderflow_shadow"

if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.live_equity import scale_knobs  # noqa: E402
from kraken_mm.research.run_liq_reversal_equity import tracker_cfg  # noqa: E402
from kraken_mm.research.run_liq_reversal_tick_equity import (  # noqa: E402
    TradePrint,
    load_or_fetch_trades,
    tick_wick_proxy_prints,
    trades_to_liq_prints,
)
from kraken_mm.strategy import AntifarmConfig, LastFill, apply_antifarm  # noqa: E402
from kraken_mm.strategy.engine import (  # noqa: E402
    EngineConfig,
    MarketMakerEngine,
    QuoteLayer,
)
from kraken_mm.strategy.instruments import catalog_from_symbols  # noqa: E402
from kraken_mm.strategy.liq_reversal import (  # noqa: E402
    LiqDecision,
    LiqPrint,
    LiqReversalTracker,
    apply_liq_reversal,
    default_sparse_presets,
)
from kraken_mm.strategy.orderflow_toxicity import (  # noqa: E402
    OrderflowConfig,
    OrderflowTracker,
)
from kraken_mm.strategy.wick_quote import wick_max_bps, wick_min_bps  # noqa: E402

BPS = 1e-4
MAKER_FEE_BPS = 2.0
FEE_BUFFER_BPS = 3.0
SOFT_FRAC = 0.6
MIN_SEP_BPS = 12.0
L0_INV_WIDEN = 8.0
WICK_LOOKBACK = 3
EQUITY_USD = 297.0
QUOTE_INTERVAL_S = 2.0
MID_FOLLOW_BPS = 1.5
WARMUP_S = 120.0
MARKOUT_S = (1.0, 5.0)
EQUITY_BAR_S = 60.0
SAME_PX_REVERSE_S = 60.0
EARLY_SOFT_BLUNT = 0.5
DEFAULT_TRADE_PAGES = 800
TRAIN_FRAC = 0.60
G_FLOOR = 0.12
PRESSURE_BLANK = 0.85
PRIMARY_SYMBOL = "PF_ETHUSD"
SPARSE_FILTER = "q90_episode"
LIQ_RESERVATION_BPS = 4.0
CASCADE_SIZE_MULT = 0.5
TOXIC_ADD_SIZE_MULT = 0.5
OF_TRADE_WINDOW_S = 10.0
OF_MIN_TRADES = 4
IMB_SKIP = 0.45  # blank adverse side when |against book| ≥ this
IMB_SHRINK = 0.20  # start shrinking adverse side
OF_SKIP = 0.55  # blank on strong adverse trade OF
SIZE_IMB_W = 0.75
VOL_LOOKBACK_S = 180.0
VOL_REF_BPS = 4.0  # bps per √minute reference
VOL_CLIP_LO = 0.40
VOL_CLIP_HI = 1.35
AS_LEAN_MAX_BPS = 6.0
AS_GAMMA = 0.35
AS_SIZE_ETA = 0.55  # inventory size shape (Guéant-style η)
INTENSITY_KAPPA = 0.17  # fitted median κ per bp (fill_intensity)
INTENSITY_A = 1.0  # relative; size scaled to mean λ
VOL_REGIME_HI = 1.35  # σ / VOL_REF → step behind
VOL_REGIME_LO = 0.75
MLOFI_LEVELS = 5
MLOFI_BLANK = 0.55
MLOFI_LEAN_BPS = 5.0
TOX_WINDOW_S = 120.0
TOX_MIN_N = 6
TOX_BLANK_BPS = -1.5  # blank side if mean signed markout < this
QRET_LOOKBACK_S = 300.0
QRET_TARGET_USD = 0.35  # risk budget per clip notionally
REGIME_TREND_BPS = 12.0  # |ret| over 60s
ARRIVAL_WINDOW_S = 60.0
BASIS_LEAN_BPS = 5.0
BASIS_THRESH_BPS = 2.0


@dataclass(frozen=True)
class LiqKnobs:
    """q90 fade/cascade overlays — fee floor untouched; side/size only."""

    sparse_filter: str = SPARSE_FILTER
    reservation_bps: float = LIQ_RESERVATION_BPS
    cascade_size_mult: float = CASCADE_SIZE_MULT
    toxic_add_size_mult: float = TOXIC_ADD_SIZE_MULT

    def label(self) -> str:
        sf = self.sparse_filter.replace("_episode", "").replace("q90_", "q90")
        return (
            f"sf={self.sparse_filter}|r={self.reservation_bps:g}"
            f"|c={self.cascade_size_mult:g}|t={self.toxic_add_size_mult:g}"
        )


DEFAULT_LIQ_KNOBS = LiqKnobs()


# Historical FAIL arms (documented only; not re-run as candidates)
HISTORICAL_FAIL = ("model_mm_v0", "model_mm_v1", "model_mm_v2_micro", "model_mm_v3_l2")

SYMBOL_META = {
    "PF_XBTUSD": {
        "underlying": "XBT",
        "tick": 1.0,
        "ohlc_candidates": ("PF_XBTUSD", "PI_XBTUSD"),
        "clip_hint": 0.0002,
    },
    "PF_ETHUSD": {
        "underlying": "ETH",
        "tick": 0.1,
        "ohlc_candidates": ("PF_ETHUSD", "PI_ETHUSD"),
        "clip_hint": 0.002,
    },
}


@dataclass(frozen=True)
class Trade:
    ts: float
    price: float
    size: float
    side: str
    kind: str = "fill"


@dataclass(frozen=True)
class Bar:
    ts: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class BookLevel:
    price: float
    size: float


@dataclass(frozen=True)
class BookSnap:
    ts: float
    bids: tuple[BookLevel, ...]
    asks: tuple[BookLevel, ...]


@dataclass(frozen=True)
class ArmSpec:
    name: str
    note: str
    paper: str = ""
    use_of_l2_skew: bool = False
    use_vol_clip: bool = False
    use_as_reserv: bool = False
    use_q90_liq: bool = False
    use_inv_size_g: bool = False  # early_soft-like g(|q|) size
    use_intensity_size: bool = False  # Guéant λ=A e^{-κδ}
    use_vol_regime_width: bool = False  # widen (behind) in high σ
    use_mlofi_skew: bool = False  # multi-level book OF imbalance
    use_tox_markout: bool = False  # rolling aggressor markout toxicity
    use_qret_clip: bool = False  # clip from return-quantile risk budget
    use_regime_oneside: bool = False  # trend → one-sided
    use_arrival_asym: bool = False  # size ∝ opposite arrival rate
    use_pf_ff_basis: bool = False  # PF vs FF mid basis lean
    liq_knobs: LiqKnobs | None = None  # overrides when use_q90_liq


def candidate_arms() -> list[ArmSpec]:
    """Distinct mechanisms — not imbalance×clip retunes."""
    return [
        ArmSpec("blunt_live", "fee floor + early_soft + TTL antifarm"),
        # --- prior series (kept for scoreboard continuity) ---
        ArmSpec(
            "v4_of_l2_skew",
            "blunt + OF/L2 adverse blank/shrink (no extra joins)",
            paper="arxiv 2608.07690 OFI skew-first; Cont-Kukanov-Stoikov OFI 2014",
            use_of_l2_skew=True,
        ),
        ArmSpec(
            "v5_vol_clip",
            "blunt + σ-scaled clip (clip ∝ 1/σ trailing)",
            paper="vol targeting / risk parity sizing (practitioner)",
            use_vol_clip=True,
        ),
        ArmSpec(
            "v6_as_reserv",
            "blunt + AS inventory reservation lean (worsen-only) + η size",
            paper="Avellaneda-Stoikov 2008; Guéant η order_amount_shape",
            use_as_reserv=True,
            use_inv_size_g=True,
        ),
        ArmSpec(
            "v7_q90_liq",
            "blunt + q90 fade/cascade liq skew",
            paper="local liq_reversal / cascade-fade (prior ETH PASS)",
            use_q90_liq=True,
        ),
        ArmSpec(
            "v8_combo",
            "blunt + OF/L2 + vol + AS + q90",
            paper="stack of above",
            use_of_l2_skew=True,
            use_vol_clip=True,
            use_as_reserv=True,
            use_q90_liq=True,
            use_inv_size_g=True,
        ),
        ArmSpec(
            "v9_vol_liq",
            "blunt + σ-clip + q90 liq",
            paper="vol targeting + q90 liq",
            use_vol_clip=True,
            use_q90_liq=True,
            use_inv_size_g=True,
        ),
        # --- new distinct paper-inspired arms ---
        ArmSpec(
            "v10_intensity_size",
            "blunt + Guéant intensity size λ=A·e^{-κδ} (size∝λ, fee floor kept)",
            paper="Guéant 2012 Dealing with inventory risk; AS λ=A e^{-kδ}; local κ≈0.17/bp",
            use_intensity_size=True,
        ),
        ArmSpec(
            "v11_vol_regime_width",
            "blunt + high-σ step-behind (never below fee floor); low-σ stay join",
            paper="AS/GLFT half-spread ↑ with σ; fee-honest widen only",
            use_vol_regime_width=True,
        ),
        ArmSpec(
            "v12_mlofi_skew",
            "blunt + multi-level depth-weighted book imbalance skew/blank",
            paper="Xu et al. MLOFI 2019 (doi:10.1142/s2382626619500114); Cont OFI 2014",
            use_mlofi_skew=True,
        ),
        ArmSpec(
            "v13_tox_markout",
            "blunt + rolling aggressor-side markout toxicity blank",
            paper="Cartea-Jaimungal adverse selection / toxicity gating",
            use_tox_markout=True,
        ),
        ArmSpec(
            "v14_qret_clip",
            "blunt + clip from return-quantile risk budget (notional / q90|Δmid|)",
            paper="vol targeting via return distribution quantiles",
            use_qret_clip=True,
        ),
        ArmSpec(
            "v15_regime_oneside",
            "blunt + trend regime → one-sided (inventory-reducing); MR → two-sided",
            paper="regime switch / alpha MM (Market Making with Alpha Signals)",
            use_regime_oneside=True,
        ),
        ArmSpec(
            "v16_arrival_asym",
            "blunt + size ∝ opposite MO arrival rate (asymmetric λ^a,λ^b)",
            paper="Guéant/Cartea arrival asymmetry; persistent order flow SIAM 2021",
            use_arrival_asym=True,
        ),
        ArmSpec(
            "v17_pf_ff_basis",
            "blunt + PF−FF mid basis lean (cross-instrument inventory hedge signal)",
            paper="cross-venue basis / lead-lag (UHFT lead-lag local notebook)",
            use_pf_ff_basis=True,
        ),
        ArmSpec(
            "v18_intensity_tox",
            "blunt + intensity size + tox blank (edge>fee justification path)",
            paper="Guéant intensity + Cartea toxicity; join only if blunt already fee-cleared",
            use_intensity_size=True,
            use_tox_markout=True,
        ),
    ]


ARMS_ORDER = tuple(a.name for a in candidate_arms())


def _mean(xs: list[float]) -> float | None:
    return statistics.mean(xs) if xs else None


def _http_json(url: str, timeout: float = 45.0) -> Any:
    req = urllib.request.Request(
        url, headers={"User-Agent": "kraken-mm-model-search/2.0"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode())


def trades_from_cache_or_fetch(
    symbol: str, *, max_pages: int, refresh: bool
) -> tuple[list[Trade], str, list[TradePrint]]:
    prints, src = load_or_fetch_trades(symbol, max_pages=max_pages, refresh=refresh)
    trades = [
        Trade(ts=p.ts, price=p.price, size=p.size, side=p.side, kind=p.kind)
        for p in prints
    ]
    return trades, src, prints


def _shadow_book_files() -> list[Path]:
    if not SHADOW_DIR.is_dir():
        return []
    files = sorted(SHADOW_DIR.glob("orderflow_shadow*.jsonl.gz"))
    live = SHADOW_DIR / "orderflow_shadow.jsonl"
    if live.is_file():
        files.append(live)
    return files


def load_shadow_l2_books(symbol: str) -> tuple[list[BookSnap], dict[str, Any]]:
    files = _shadow_book_files()
    if not files:
        return [], {
            "available": False,
            "reason": f"no shadow files under {SHADOW_DIR}",
            "n": 0,
        }
    by_ts: dict[float, BookSnap] = {}
    for path in files:
        open_fn = gzip.open if path.suffix == ".gz" else open
        try:
            with open_fn(path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if row.get("symbol") != symbol:
                        continue
                    raw_bids = row.get("bids") or []
                    raw_asks = row.get("asks") or []
                    if not raw_bids or not raw_asks:
                        continue
                    try:
                        ts = float(row.get("ts") or 0)
                        if ts > 1e12:
                            ts /= 1000.0
                        bids = tuple(
                            BookLevel(float(p), float(s))
                            for p, s in raw_bids
                            if float(p) > 0 and float(s) > 0
                        )
                        asks = tuple(
                            BookLevel(float(p), float(s))
                            for p, s in raw_asks
                            if float(p) > 0 and float(s) > 0
                        )
                    except (TypeError, ValueError, IndexError):
                        continue
                    if not bids or not asks or asks[0].price <= bids[0].price:
                        continue
                    by_ts[round(ts, 3)] = BookSnap(ts=ts, bids=bids, asks=asks)
        except OSError:
            continue
    books = sorted(by_ts.values(), key=lambda b: b.ts)
    if not books:
        return [], {
            "available": False,
            "reason": f"no L2 snaps for {symbol} in shadow",
            "n": 0,
            "files": [p.name for p in files],
        }
    span_h = (books[-1].ts - books[0].ts) / 3600.0
    return books, {
        "available": True,
        "source": "orderflow_shadow_l2",
        "n": len(books),
        "span_hours": round(span_h, 3),
        "start": datetime.fromtimestamp(books[0].ts, tz=timezone.utc).isoformat(),
        "end": datetime.fromtimestamp(books[-1].ts, tz=timezone.utc).isoformat(),
        "n_bid_levels": len(books[0].bids),
        "n_ask_levels": len(books[0].asks),
        "files": [p.name for p in files],
    }


def book_asof(books: Sequence[BookSnap], ts: float) -> BookSnap | None:
    if not books:
        return None
    times = [b.ts for b in books]
    i = bisect.bisect_right(times, ts) - 1
    if i < 0:
        return None
    if ts - books[i].ts > 5.0:
        return None
    return books[i]


def load_dotenv() -> None:
    path = Path.home() / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        import os

        os.environ.setdefault(key.strip(), value.strip().strip("'").strip('"'))


def probe_l2_sources(symbol: str) -> dict[str, Any]:
    import os

    load_dotenv()
    out: dict[str, Any] = {
        "symbol": symbol,
        "shadow_l2": {},
        "clickhouse_kraken_eu_book_snapshots": {},
        "gateway_shm": {"path": "/dev/shm/kraken_gateway_md", "historical": False},
    }
    _, shadow_meta = load_shadow_l2_books(symbol)
    out["shadow_l2"] = shadow_meta
    try:
        from clickhouse_driver import Client

        host = os.environ.get("CLICKHOUSE_HOST", "").strip()
        if host:
            c = Client(
                host=host,
                port=int(os.environ.get("CLICKHOUSE_PORT") or 9000),
                user=os.environ.get("CLICKHOUSE_USER") or "default",
                password=os.environ.get("CLICKHOUSE_PASSWORD") or "",
                connect_timeout=8,
                send_receive_timeout=30,
            )
            n_pf = c.execute(
                "SELECT count() FROM kraken_eu.book_snapshots WHERE symbol=%(s)s",
                {"s": symbol},
            )[0][0]
            n_ff = c.execute(
                "SELECT count() FROM kraken_eu.book_snapshots "
                "WHERE symbol LIKE %(p)s",
                {"p": "FF_%" + symbol.replace("PF_", "") + "%"},
            )[0][0]
            out["clickhouse_kraken_eu_book_snapshots"] = {
                "pf_rows": int(n_pf),
                "ff_like_rows": int(n_ff),
                "pf_historical_l2": int(n_pf) > 0,
                "note": "PF_* absent historically; FF_* only",
            }
        else:
            out["clickhouse_kraken_eu_book_snapshots"] = {
                "error": "CLICKHOUSE_HOST unset"
            }
    except Exception as exc:  # noqa: BLE001
        out["clickhouse_kraken_eu_book_snapshots"] = {"error": str(exc)}
    out["gateway_shm"]["exists"] = Path("/dev/shm/kraken_gateway_md").exists()
    return out


def fetch_ohlc(symbol: str) -> list[Bar]:
    meta = SYMBOL_META[symbol]
    errors: list[str] = []
    for candidate in meta["ohlc_candidates"]:
        url = f"https://futures.kraken.com/api/charts/v1/trade/{candidate}/1m"
        try:
            payload = _http_json(url)
            rows = payload.get("candles") if isinstance(payload, dict) else None
            out: list[Bar] = []
            for row in rows or []:
                try:
                    ts = float(row.get("time") or 0)
                    if ts > 10_000_000_000:
                        ts /= 1000.0
                    bar = Bar(
                        ts=ts,
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                if bar.high >= bar.low > 0 and bar.close > 0:
                    out.append(bar)
            if out:
                return sorted({b.ts: b for b in out}.values(), key=lambda b: b.ts)
        except (OSError, ValueError, urllib.error.URLError) as exc:
            errors.append(f"{candidate}:{exc}")
    raise RuntimeError(f"no OHLC for {symbol}; errors={errors}")


def bars_from_trades(trades: Sequence[Trade], *, step_s: float = 60.0) -> list[Bar]:
    if not trades:
        return []
    buckets: dict[int, list[Trade]] = {}
    for tr in trades:
        buckets.setdefault(int(tr.ts // step_s), []).append(tr)
    out: list[Bar] = []
    for idx in sorted(buckets):
        rows = buckets[idx]
        prices = [r.price for r in rows]
        out.append(
            Bar(
                ts=float(idx * step_s),
                high=float(max(prices)),
                low=float(min(prices)),
                close=float(rows[-1].price),
            )
        )
    return out


def clamp_bps(value: float, minimum: float, maximum: float) -> float:
    lo = max(0.0, float(minimum))
    hi = max(lo, float(maximum))
    return min(hi, max(lo, float(value)))


def wick_levels(
    history: list[Bar], reference: float
) -> tuple[float | None, float | None]:
    if not history or reference <= 0:
        return None, None
    structure_high = max(b.high for b in history)
    structure_low = min(b.low for b in history)
    raw_ask = max(0.0, (structure_high - reference) / reference * 1e4)
    raw_bid = max(0.0, (reference - structure_low) / reference * 1e4)
    bid_bps = clamp_bps(raw_bid, wick_min_bps(), wick_max_bps())
    ask_bps = clamp_bps(raw_ask, wick_min_bps(), wick_max_bps())
    return reference * (1.0 - bid_bps * BPS), reference * (1.0 + ask_bps * BPS)


def engine_for(
    *,
    clip: float,
    hard: float,
    soft: float,
    max_pos: float,
) -> MarketMakerEngine:
    cfg = EngineConfig(
        quote_model="join_as",
        max_layers=2,
        maker_fee_bps=MAKER_FEE_BPS,
        fee_buffer_bps=FEE_BUFFER_BPS,
        clip_coin=clip,
        max_position_coin=max_pos,
        max_net_delta_coin=hard,
        soft_net_delta_coin=soft,
        soft_net_delta_frac=SOFT_FRAC,
        inventory_skew_bps=5.0,
        portfolio_skew_bps=8.0,
        pct_lim_long=2.0,
        pct_lim_short=2.0,
        max_book_spread_bps=55.0,
        book_join_buffer_bps=1.5,
        wide_book_opportunistic_bps=55.0,
        layer_offset_bps=(),
        min_layer_sep_bps=MIN_SEP_BPS,
        l0_inv_widen_bps=L0_INV_WIDEN,
        early_soft_frac=EARLY_SOFT_BLUNT,
        max_same_side_non_ro=2,
        inv_outer_first=False,
        as_kappa=0.17,
        as_kappa_width=True,
    )
    return MarketMakerEngine(cfg)


def _price_at(ts: float, trade_ts: list[float], prices: list[float]) -> float | None:
    i = bisect.bisect_right(trade_ts, ts) - 1
    if i < 0:
        return None
    return prices[i]


def _asof_bars(bars: list[Bar], ts: float, n: int) -> list[Bar]:
    times = [b.ts for b in bars]
    end = bisect.bisect_left(times, ts)
    start = max(0, end - n)
    return bars[start:end]


def _sharpe_pair(
    eq_ts: list[float], eq_vals: list[float], bar_s: float = EQUITY_BAR_S
) -> dict[str, Any]:
    if len(eq_ts) < 3:
        return {
            "sharpe_period": None,
            "sharpe": None,
            "n_bars": 0,
            "ret_mean": None,
            "ret_vol": None,
        }
    t0, t1 = eq_ts[0], eq_ts[-1]
    bars_v: list[float] = []
    t = math.ceil(t0 / bar_s) * bar_s
    while t <= t1:
        i = bisect.bisect_right(eq_ts, t) - 1
        if i >= 0:
            bars_v.append(eq_vals[i])
        t += bar_s
    if len(bars_v) < 3:
        return {
            "sharpe_period": None,
            "sharpe": None,
            "n_bars": len(bars_v),
            "ret_mean": None,
            "ret_vol": None,
        }
    rets = [bars_v[i] - bars_v[i - 1] for i in range(1, len(bars_v))]
    mu = statistics.mean(rets)
    sd = statistics.pstdev(rets) if len(rets) > 1 else 0.0
    period = (mu / sd) if sd > 1e-15 else None
    bars_per_year = (365.25 * 24 * 3600) / bar_s
    annual = (period * math.sqrt(bars_per_year)) if period is not None else None
    return {
        "sharpe_period": period,
        "sharpe": annual,
        "n_bars": len(bars_v),
        "ret_mean": mu,
        "ret_vol": sd,
        "final_equity": bars_v[-1],
        "bar_s": bar_s,
    }


def _same_side_refill_rate(
    fills: list[dict[str, Any]], window_s: float, tick: float
) -> float | None:
    if len(fills) < 2:
        return None
    n_refill = 0
    n_eligible = 0
    for i, f in enumerate(fills):
        px = round(float(f["px"]) / tick) * tick
        side = f["side"]
        ts = float(f["ts"])
        found = False
        for g in fills[i + 1 :]:
            if float(g["ts"]) - ts > window_s:
                break
            if g["side"] == side and round(float(g["px"]) / tick) * tick == px:
                found = True
                break
        n_eligible += 1
        if found:
            n_refill += 1
    return n_refill / n_eligible if n_eligible else None


def inventory_clip_mult(pos: float, soft: float) -> float:
    if soft <= 0:
        return 1.0
    pressure = min(1.0, abs(float(pos)) / float(soft))
    if pressure >= PRESSURE_BLANK:
        return 0.0
    return max(G_FLOOR, (1.0 - pressure) ** 2)


def make_of_tracker() -> OrderflowTracker:
    return OrderflowTracker(
        OrderflowConfig(
            enabled=True,
            apply_paper=False,
            trade_window_s=OF_TRADE_WINDOW_S,
            rv_window_s=30.0,
            stale_after_s=60.0,
            widen_threshold=0.60,
            pause_threshold=0.75,
            max_widen_bps=5.0,
            model_path="",
        )
    )


def push_of_l2_window(
    tracker: OrderflowTracker,
    trades: Sequence[Trade],
    trade_ts: list[float],
    book: BookSnap,
    *,
    t_lo: float,
    t_hi: float,
) -> dict[str, float]:
    i0 = bisect.bisect_right(trade_ts, t_lo)
    i1 = bisect.bisect_right(trade_ts, t_hi)
    n_tr = 0
    for tr in trades[i0:i1]:
        tracker.push_trade(tr.ts, side=tr.side, size=tr.size)
        n_tr += 1
    bids = [(lv.price, lv.size) for lv in book.bids]
    asks = [(lv.price, lv.size) for lv in book.asks]
    feats = tracker.push_book(t_hi, bids, asks)
    out = dict(feats) if feats else dict(tracker._last_features)
    out["_n_of_trades"] = float(n_tr)
    return out


def l2_microprice(book: BookSnap) -> tuple[float, float, float]:
    bid, bq = book.bids[0].price, book.bids[0].size
    ask, aq = book.asks[0].price, book.asks[0].size
    mid = 0.5 * (bid + ask)
    den = bq + aq
    if den <= 0:
        return mid, mid, 0.0
    micro = (ask * bq + bid * aq) / den
    imb = (bq - aq) / den
    return micro, mid, imb


def build_liq_prints(
    symbol: str,
    trade_prints: Sequence[TradePrint],
    *,
    underlying: str,
    sparse_filter: str = SPARSE_FILTER,
) -> tuple[list[LiqPrint], dict[str, Any]]:
    kraken = trades_to_liq_prints(trade_prints, symbol=symbol)
    proxy = tick_wick_proxy_prints(
        trade_prints, symbol=symbol, underlying=underlying
    )
    prints = list(kraken) + list(proxy)
    prints.sort(key=lambda p: (p.ts, p.event_id))
    return prints, {
        "n_kraken_liquidation": len(kraken),
        "n_tick_wick_proxy": len(proxy),
        "n_um_force_order": 0,
        "n_liq_prints": len(prints),
        "sparse_filter": sparse_filter,
        "wick_proxy_warning": (
            "UM forceOrder archive empty; signal uses Kraken liquidation "
            "prints + tick-window wick-proxy (research thresholds)."
        ),
    }


def make_liq_tracker(
    underlying: str, knobs: LiqKnobs | None = None
) -> LiqReversalTracker:
    knobs = knobs or DEFAULT_LIQ_KNOBS
    presets = default_sparse_presets()
    if knobs.sparse_filter not in presets:
        raise KeyError(f"unknown sparse_filter={knobs.sparse_filter!r}")
    sparse = presets[knobs.sparse_filter]
    cfg = tracker_cfg(underlying, sparse=sparse)
    cfg = replace(cfg, exhaustion_lag_s=8.0)
    return LiqReversalTracker(cfg)


def _scale_layers(layers: list[QuoteLayer], mult: float) -> list[QuoteLayer]:
    if mult >= 0.999:
        return layers
    out: list[QuoteLayer] = []
    for ly in layers:
        if ly.reduce_only:
            out.append(ly)
        else:
            sz = ly.size * mult
            if sz > 0:
                out.append(
                    QuoteLayer(ly.side, ly.price, sz, ly.layer, ly.reduce_only)
                )
    return out


def _worsen_only_shift(
    intent: Any, lean_bps: float
) -> Any:
    """Shift quotes by lean_bps but never tighten (fee floor safe).

    lean>0 → prices down: worsen bids, keep asks (inventory long → discourage buys).
    lean<0 → prices up: worsen asks, keep bids.
    """
    if abs(lean_bps) < 1e-9:
        return intent
    shifted: list[QuoteLayer] = []
    for ly in list(intent.bids) + list(intent.asks):
        raw = float(ly.price) * (1.0 - lean_bps * BPS)
        if ly.side == "buy":
            px = min(raw, float(ly.price))
        else:
            px = max(raw, float(ly.price))
        shifted.append(QuoteLayer(ly.side, px, ly.size, ly.layer, ly.reduce_only))
    intent.bids = [ly for ly in shifted if ly.side == "buy"]
    intent.asks = [ly for ly in shifted if ly.side == "sell"]
    prev = float(getattr(intent, "skew_bps", 0.0) or 0.0)
    intent.skew_bps = prev + lean_bps
    return intent


class TrailingVol:
    """Causal trailing mid-return volatility in bps per √minute."""

    def __init__(self, lookback_s: float = VOL_LOOKBACK_S) -> None:
        self.lookback_s = lookback_s
        self._pts: deque[tuple[float, float]] = deque()

    def push(self, ts: float, mid: float) -> None:
        if mid <= 0:
            return
        self._pts.append((ts, mid))
        cut = ts - self.lookback_s
        while self._pts and self._pts[0][0] < cut:
            self._pts.popleft()

    def sigma_bps_per_sqrt_min(self) -> float | None:
        if len(self._pts) < 12:
            return None
        # Sample ~5s steps to stabilize.
        samples: list[tuple[float, float]] = []
        last_t = -1e18
        for t, p in self._pts:
            if t - last_t >= 4.5:
                samples.append((t, p))
                last_t = t
        if len(samples) < 8:
            return None
        rets: list[float] = []
        for i in range(1, len(samples)):
            t0, p0 = samples[i - 1]
            t1, p1 = samples[i]
            dt = t1 - t0
            if dt <= 0 or p0 <= 0:
                continue
            r_bps = (p1 - p0) / p0 * 1e4
            # Scale to per-√minute.
            rets.append(r_bps / math.sqrt(dt / 60.0))
        if len(rets) < 5:
            return None
        return float(statistics.pstdev(rets))


def vol_clip_mult(sigma: float | None) -> float:
    """clip ∝ 1/σ relative to VOL_REF_BPS (per √min)."""
    if sigma is None or sigma <= 1e-9:
        return 1.0
    raw = VOL_REF_BPS / sigma
    return max(VOL_CLIP_LO, min(VOL_CLIP_HI, raw))


# (vol constants defined at module top)


def apply_of_l2_skew(
    intent: Any,
    *,
    book_imb: float,
    feats: dict[str, float],
    soft: float,
    pos: float,
) -> tuple[Any, dict[str, int]]:
    """Blank/shrink adverse side from L2 + OF. Never adds joins / never tightens."""
    counts: Counter[str] = Counter()
    trade_imb = float(feats.get("trade_imbalance", 0.0) or 0.0)
    n_tr = float(feats.get("_n_of_trades", 0.0) or 0.0)
    of_on = n_tr >= OF_MIN_TRADES

    def _side_mult(side: str) -> float:
        against_book = (
            max(0.0, -book_imb) if side == "buy" else max(0.0, book_imb)
        )
        against_of = 0.0
        if of_on:
            # trade_imb >0 → buy aggression → toxic for our bid
            against_of = (
                max(0.0, trade_imb) if side == "buy" else max(0.0, -trade_imb)
            )
        if against_book >= IMB_SKIP or against_of >= OF_SKIP:
            counts["adverse_blank"] += 1
            return 0.0
        shrink = 1.0
        if against_book >= IMB_SHRINK:
            shrink *= max(0.0, 1.0 - SIZE_IMB_W * against_book)
            counts["book_shrink"] += 1
        if against_of > 0.25:
            shrink *= max(0.0, 1.0 - 0.6 * against_of)
            counts["of_shrink"] += 1
        return shrink

    out_bids: list[QuoteLayer] = []
    for ly in intent.bids:
        if ly.reduce_only:
            out_bids.append(ly)
            continue
        m = _side_mult("buy")
        if m <= 1e-12:
            continue
        out_bids.append(
            QuoteLayer(ly.side, ly.price, ly.size * m, ly.layer, ly.reduce_only)
        )
    out_asks: list[QuoteLayer] = []
    for ly in intent.asks:
        if ly.reduce_only:
            out_asks.append(ly)
            continue
        m = _side_mult("sell")
        if m <= 1e-12:
            continue
        out_asks.append(
            QuoteLayer(ly.side, ly.price, ly.size * m, ly.layer, ly.reduce_only)
        )
    intent.bids = out_bids
    intent.asks = out_asks
    # Mild worsen-only lean with book (arxiv OFI: skew first-order).
    lean = max(-4.0, min(4.0, -3.0 * book_imb))
    if abs(lean) > 0.25:
        intent = _worsen_only_shift(intent, lean)
        counts["ofi_lean"] += 1
    _ = soft, pos
    intent.reason = f"{intent.reason}+of_l2_skew" if intent.reason else "of_l2_skew"
    return intent, dict(counts)


def apply_as_reserv(
    intent: Any,
    *,
    pos: float,
    soft: float,
    sigma: float | None,
) -> tuple[Any, dict[str, int]]:
    """AS-style reservation: r = s - q γ σ² ; worsen-only lean + η size."""
    counts: Counter[str] = Counter()
    if soft <= 0:
        return intent, dict(counts)
    q_hat = pos / soft
    sig_ratio = 1.0
    if sigma is not None and sigma > 1e-9:
        sig_ratio = max(0.5, min(2.5, (sigma / VOL_REF_BPS) ** 2))
    lean = AS_GAMMA * q_hat * sig_ratio * AS_LEAN_MAX_BPS
    lean = max(-AS_LEAN_MAX_BPS, min(AS_LEAN_MAX_BPS, lean))
    if abs(lean) > 0.2:
        intent = _worsen_only_shift(intent, lean)
        counts["as_lean"] += 1
    # Guéant-style order_amount_shape: shrink add-inventory side more.
    eta = AS_SIZE_ETA
    bid_m = math.exp(-eta * max(0.0, q_hat))
    ask_m = math.exp(-eta * max(0.0, -q_hat))
    intent.bids = _scale_layers(intent.bids, bid_m)
    intent.asks = _scale_layers(intent.asks, ask_m)
    counts["as_size"] += 1
    intent.reason = f"{intent.reason}+as_reserv" if intent.reason else "as_reserv"
    return intent, dict(counts)


def apply_liq_skew_lean(
    intent: Any,
    decision: LiqDecision,
    *,
    mid: float,
    knobs: LiqKnobs | None = None,
) -> tuple[Any, str | None, dict[str, int]]:
    knobs = knobs or DEFAULT_LIQ_KNOBS
    counts: Counter[str] = Counter()
    if (
        not decision.enabled
        or not decision.armed
        or decision.regime in ("idle", "two_way")
    ):
        return intent, None, dict(counts)

    intent, note = apply_liq_reversal(intent, decision)
    if note:
        counts["liq_blank"] += 1

    fade = str(decision.fade_side or "")
    regime = str(decision.regime or "")

    if fade in ("buy", "sell") and mid > 0:
        lean = (
            -knobs.reservation_bps if fade == "buy" else knobs.reservation_bps
        )
        intent = _worsen_only_shift(intent, lean)
        counts["reservation_lean"] += 1

    if regime == "cascade":
        intent.bids = _scale_layers(intent.bids, knobs.cascade_size_mult)
        intent.asks = _scale_layers(intent.asks, knobs.cascade_size_mult)
        counts["cascade_size_lean"] += 1
    elif fade == "buy" and intent.asks:
        intent.asks = _scale_layers(intent.asks, knobs.toxic_add_size_mult)
        counts["toxic_add_size_lean"] += 1
    elif fade == "sell" and intent.bids:
        intent.bids = _scale_layers(intent.bids, knobs.toxic_add_size_mult)
        counts["toxic_add_size_lean"] += 1

    tag = f"liq_{regime}_skew"
    intent.reason = f"{intent.reason}+{tag}" if intent.reason else tag
    return intent, note, dict(counts)


def gueant_intensity(depth_bps: float, *, kappa: float = INTENSITY_KAPPA) -> float:
    """λ(δ) = A · exp(-κ δ) — Guéant/AS fill intensity at depth δ (bps)."""
    return INTENSITY_A * math.exp(-max(0.0, kappa) * max(0.0, depth_bps))


def apply_intensity_size(
    intent: Any, *, mid: float, bid: float, ask: float
) -> tuple[Any, dict[str, int]]:
    """Size ∝ fill intensity at current depth; never tightens quotes."""
    counts: Counter[str] = Counter()
    if mid <= 0:
        return intent, dict(counts)

    def _depth(side: str, px: float) -> float:
        if side == "buy":
            return max(0.0, (mid - px) / mid * 1e4)
        return max(0.0, (px - mid) / mid * 1e4)

    # Reference: intensity at touch depth 0 → mult 1; deeper → smaller.
    lam0 = gueant_intensity(0.0)
    out_b: list[QuoteLayer] = []
    for ly in intent.bids:
        if ly.reduce_only:
            out_b.append(ly)
            continue
        d = _depth("buy", float(ly.price))
        # Also gently use book half as depth floor signal.
        book_half = max(0.0, (mid - bid) / mid * 1e4) if bid > 0 else d
        lam = gueant_intensity(max(d, book_half * 0.5))
        m = max(0.25, min(1.35, lam / max(lam0, 1e-12)))
        out_b.append(QuoteLayer(ly.side, ly.price, ly.size * m, ly.layer, ly.reduce_only))
        counts["intensity_size"] += 1
    out_a: list[QuoteLayer] = []
    for ly in intent.asks:
        if ly.reduce_only:
            out_a.append(ly)
            continue
        d = _depth("sell", float(ly.price))
        book_half = max(0.0, (ask - mid) / mid * 1e4) if ask > 0 else d
        lam = gueant_intensity(max(d, book_half * 0.5))
        m = max(0.25, min(1.35, lam / max(lam0, 1e-12)))
        out_a.append(QuoteLayer(ly.side, ly.price, ly.size * m, ly.layer, ly.reduce_only))
        counts["intensity_size"] += 1
    intent.bids = out_b
    intent.asks = out_a
    intent.reason = (
        f"{intent.reason}+intensity_size" if intent.reason else "intensity_size"
    )
    return intent, dict(counts)


def apply_vol_regime_width(
    intent: Any, *, sigma: float | None, mid: float, tick: float
) -> tuple[Any, dict[str, int]]:
    """High σ → step behind 1 tick (fee-honest widen). Low σ → keep blunt join."""
    counts: Counter[str] = Counter()
    if sigma is None or mid <= 0:
        return intent, dict(counts)
    ratio = sigma / max(VOL_REF_BPS, 1e-9)
    if ratio < VOL_REGIME_HI:
        if ratio <= VOL_REGIME_LO:
            counts["vol_regime_tight_ok"] += 1
        return intent, dict(counts)
    # Worsen only: push bids down / asks up by 1 tick.
    step = max(tick, mid * 1.0 * BPS)
    out_b = []
    for ly in intent.bids:
        if ly.reduce_only:
            out_b.append(ly)
        else:
            out_b.append(
                QuoteLayer(ly.side, ly.price - step, ly.size, ly.layer, ly.reduce_only)
            )
            counts["vol_widen"] += 1
    out_a = []
    for ly in intent.asks:
        if ly.reduce_only:
            out_a.append(ly)
        else:
            out_a.append(
                QuoteLayer(ly.side, ly.price + step, ly.size, ly.layer, ly.reduce_only)
            )
            counts["vol_widen"] += 1
    intent.bids = out_b
    intent.asks = out_a
    intent.reason = f"{intent.reason}+vol_regime" if intent.reason else "vol_regime"
    return intent, dict(counts)


def mlofi_imbalance(book: BookSnap, *, n_levels: int = MLOFI_LEVELS) -> float:
    """Depth-weighted multi-level size imbalance ∈ [-1,1] (MLOFI-lite snapshot)."""
    nb = min(n_levels, len(book.bids), len(book.asks))
    if nb < 1:
        return 0.0
    bid_w = 0.0
    ask_w = 0.0
    for i in range(nb):
        w = 1.0 / (1.0 + i)  # level decay
        bid_w += w * float(book.bids[i].size)
        ask_w += w * float(book.asks[i].size)
    den = bid_w + ask_w
    if den <= 1e-12:
        return 0.0
    return (bid_w - ask_w) / den


def apply_mlofi_skew(
    intent: Any, *, book: BookSnap
) -> tuple[Any, dict[str, int]]:
    counts: Counter[str] = Counter()
    imb = mlofi_imbalance(book)
    counts["mlofi_abs"] += int(abs(imb) * 1000)
    # Blank adverse side when deep book strongly against.
    if imb <= -MLOFI_BLANK:
        intent.bids = [ly for ly in intent.bids if ly.reduce_only]
        counts["mlofi_blank_bid"] += 1
    elif imb >= MLOFI_BLANK:
        intent.asks = [ly for ly in intent.asks if ly.reduce_only]
        counts["mlofi_blank_ask"] += 1
    lean = max(-MLOFI_LEAN_BPS, min(MLOFI_LEAN_BPS, -MLOFI_LEAN_BPS * imb))
    if abs(lean) > 0.25:
        intent = _worsen_only_shift(intent, lean)
        counts["mlofi_lean"] += 1
    # Size tilt with MLOFI.
    bid_m = max(0.2, 1.0 - 0.7 * max(0.0, -imb))
    ask_m = max(0.2, 1.0 - 0.7 * max(0.0, imb))
    intent.bids = _scale_layers(intent.bids, bid_m)
    intent.asks = _scale_layers(intent.asks, ask_m)
    intent.reason = f"{intent.reason}+mlofi" if intent.reason else "mlofi"
    return intent, dict(counts)


class ToxMarkoutTracker:
    """Rolling mean signed markout by fill side (maker perspective)."""

    def __init__(self, window_s: float = TOX_WINDOW_S) -> None:
        self.window_s = window_s
        self._buy: deque[tuple[float, float]] = deque()
        self._sell: deque[tuple[float, float]] = deque()

    def push(self, ts: float, side: str, m1_bps: float) -> None:
        q = self._buy if side == "buy" else self._sell
        q.append((ts, float(m1_bps)))
        self._trim(ts)

    def _trim(self, ts: float) -> None:
        cut = ts - self.window_s
        for q in (self._buy, self._sell):
            while q and q[0][0] < cut:
                q.popleft()

    def mean(self, side: str) -> float | None:
        q = self._buy if side == "buy" else self._sell
        if len(q) < TOX_MIN_N:
            return None
        return float(statistics.mean(v for _, v in q))


def apply_tox_markout(
    intent: Any, tox: ToxMarkoutTracker, *, now: float
) -> tuple[Any, dict[str, int]]:
    counts: Counter[str] = Counter()
    tox._trim(now)
    mb = tox.mean("buy")
    ms = tox.mean("sell")
    if mb is not None and mb < TOX_BLANK_BPS:
        intent.bids = [ly for ly in intent.bids if ly.reduce_only]
        counts["tox_blank_bid"] += 1
    elif mb is not None and mb < 0:
        intent.bids = _scale_layers(intent.bids, max(0.35, 1.0 + mb / 5.0))
        counts["tox_shrink_bid"] += 1
    if ms is not None and ms < TOX_BLANK_BPS:
        intent.asks = [ly for ly in intent.asks if ly.reduce_only]
        counts["tox_blank_ask"] += 1
    elif ms is not None and ms < 0:
        intent.asks = _scale_layers(intent.asks, max(0.35, 1.0 + ms / 5.0))
        counts["tox_shrink_ask"] += 1
    if counts:
        intent.reason = f"{intent.reason}+tox" if intent.reason else "tox"
    return intent, dict(counts)


class ReturnQuantileClip:
    """Causal |Δmid| quantile → clip multiplier for risk budget."""

    def __init__(self, lookback_s: float = QRET_LOOKBACK_S) -> None:
        self.lookback_s = lookback_s
        self._abs: deque[tuple[float, float]] = deque()
        self._last_mid: float | None = None
        self._last_ts: float | None = None

    def push(self, ts: float, mid: float) -> None:
        if mid <= 0:
            return
        if self._last_mid is not None and self._last_ts is not None:
            dt = ts - self._last_ts
            if dt >= 4.0:
                r = abs(mid - self._last_mid) / self._last_mid * 1e4
                self._abs.append((ts, r))
                self._last_mid = mid
                self._last_ts = ts
        else:
            self._last_mid = mid
            self._last_ts = ts
        cut = ts - self.lookback_s
        while self._abs and self._abs[0][0] < cut:
            self._abs.popleft()

    def q90_bps(self) -> float | None:
        if len(self._abs) < 10:
            return None
        xs = sorted(v for _, v in self._abs)
        i = min(len(xs) - 1, int(0.90 * (len(xs) - 1)))
        return float(xs[i])

    def clip_mult(self, *, mid: float, base_clip: float) -> float:
        q = self.q90_bps()
        if q is None or q < 1e-6 or mid <= 0 or base_clip <= 0:
            return 1.0
        # Risk ≈ clip * mid * q_bps * 1e-4  → want ≈ QRET_TARGET_USD
        risk = base_clip * mid * q * BPS
        if risk <= 1e-12:
            return 1.0
        raw = QRET_TARGET_USD / risk
        return max(0.35, min(1.40, raw))


def apply_regime_oneside(
    intent: Any,
    *,
    pos: float,
    ret_60s_bps: float | None,
) -> tuple[Any, dict[str, int]]:
    """Trend regime: quote only inventory-reducing side (or fade if flat)."""
    counts: Counter[str] = Counter()
    if ret_60s_bps is None or abs(ret_60s_bps) < REGIME_TREND_BPS:
        counts["regime_mr"] += 1
        return intent, dict(counts)
    counts["regime_trend"] += 1
    # Price up → prefer sell (blank bids unless RO); price down → prefer buy.
    if ret_60s_bps > 0:
        # also respect inventory: if short, keep bids for cover
        if pos >= -1e-15:
            intent.bids = [ly for ly in intent.bids if ly.reduce_only]
            counts["oneside_sell"] += 1
    else:
        if pos <= 1e-15:
            intent.asks = [ly for ly in intent.asks if ly.reduce_only]
            counts["oneside_buy"] += 1
    intent.reason = f"{intent.reason}+regime" if intent.reason else "regime"
    return intent, dict(counts)


class ArrivalAsym:
    """Buy vs sell market-order arrival counts in a trailing window."""

    def __init__(self, window_s: float = ARRIVAL_WINDOW_S) -> None:
        self.window_s = window_s
        self._buy: deque[float] = deque()
        self._sell: deque[float] = deque()

    def push_trade(self, ts: float, side: str) -> None:
        if side == "buy":
            self._buy.append(ts)
        elif side == "sell":
            self._sell.append(ts)
        self._trim(ts)

    def _trim(self, ts: float) -> None:
        cut = ts - self.window_s
        while self._buy and self._buy[0] < cut:
            self._buy.popleft()
        while self._sell and self._sell[0] < cut:
            self._sell.popleft()

    def rates(self, ts: float) -> tuple[float, float]:
        self._trim(ts)
        # MO buy hits ask → we want ask size; MO sell hits bid → bid size.
        return float(len(self._buy)), float(len(self._sell))


def apply_arrival_asym(
    intent: Any, arr: ArrivalAsym, *, now: float
) -> tuple[Any, dict[str, int]]:
    counts: Counter[str] = Counter()
    buy_n, sell_n = arr.rates(now)
    tot = buy_n + sell_n
    if tot < 8:
        return intent, dict(counts)
    # Size ask ∝ buy arrivals; size bid ∝ sell arrivals (provide where flow is).
    bid_m = max(0.30, min(1.40, (2.0 * sell_n / tot)))
    ask_m = max(0.30, min(1.40, (2.0 * buy_n / tot)))
    intent.bids = _scale_layers(intent.bids, bid_m)
    intent.asks = _scale_layers(intent.asks, ask_m)
    counts["arrival_asym"] += 1
    # Mild worsen on the scarce-flow side.
    if buy_n > sell_n * 1.4:
        intent = _worsen_only_shift(intent, -2.0)  # more buys → worsen asks less? lean -
        # lean<0 worsens asks only
        counts["arrival_lean"] += 1
    elif sell_n > buy_n * 1.4:
        intent = _worsen_only_shift(intent, 2.0)
        counts["arrival_lean"] += 1
    intent.reason = f"{intent.reason}+arrival" if intent.reason else "arrival"
    return intent, dict(counts)


def apply_pf_ff_basis(
    intent: Any,
    *,
    pf_mid: float,
    ff_mid: float | None,
) -> tuple[Any, dict[str, int]]:
    """If PF rich vs FF → lean sell PF (inventory hedge signal)."""
    counts: Counter[str] = Counter()
    if ff_mid is None or pf_mid <= 0 or ff_mid <= 0:
        return intent, dict(counts)
    basis_bps = (pf_mid - ff_mid) / pf_mid * 1e4
    if abs(basis_bps) < BASIS_THRESH_BPS:
        return intent, dict(counts)
    # PF rich → lean positive (worsen bids); PF cheap → lean negative.
    lean = max(-BASIS_LEAN_BPS, min(BASIS_LEAN_BPS, basis_bps * 0.5))
    intent = _worsen_only_shift(intent, lean)
    if basis_bps > BASIS_THRESH_BPS:
        intent.bids = _scale_layers(intent.bids, 0.55)
        counts["basis_shrink_bid"] += 1
    elif basis_bps < -BASIS_THRESH_BPS:
        intent.asks = _scale_layers(intent.asks, 0.55)
        counts["basis_shrink_ask"] += 1
    counts["basis_lean"] += 1
    intent.reason = f"{intent.reason}+basis" if intent.reason else "basis"
    return intent, dict(counts)


def ff_symbol_for(pf_symbol: str) -> str | None:
    if pf_symbol == "PF_ETHUSD":
        return "FF_ETHUSD_260925"
    if pf_symbol == "PF_XBTUSD":
        return "FF_XBTUSD_260925"
    return None


def mid_ret_bps(
    trade_ts: list[float], prices: list[float], ts: float, lookback_s: float
) -> float | None:
    i1 = bisect.bisect_right(trade_ts, ts) - 1
    i0 = bisect.bisect_right(trade_ts, ts - lookback_s) - 1
    if i1 < 0 or i0 < 0 or prices[i0] <= 0:
        return None
    return (prices[i1] - prices[i0]) / prices[i0] * 1e4


def split_walk_forward(
    trades: list[Trade], *, train_frac: float = TRAIN_FRAC
) -> tuple[list[Trade], list[Trade], float]:
    if len(trades) < 400:
        return trades, [], trades[-1].ts if trades else 0.0
    t0 = trades[0].ts
    t1 = trades[-1].ts
    cut = t0 + float(train_frac) * (t1 - t0)
    train = [t for t in trades if t.ts <= cut]
    test = [t for t in trades if t.ts > cut]
    return train, test, cut


def run_arm(
    arm: ArmSpec,
    trades: list[Trade],
    bars: list[Bar],
    books: list[BookSnap],
    *,
    symbol: str,
    underlying: str,
    hard: float,
    soft: float,
    max_pos: float,
    clip: float,
    tick: float,
    liq_prints: list[LiqPrint] | None,
    ff_books: list[BookSnap] | None = None,
    collect_curve: bool = False,
) -> dict[str, Any]:
    if len(trades) < 200:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_tape"}

    spec = catalog_from_symbols([symbol])[0]
    eng = engine_for(clip=clip, hard=hard, soft=soft, max_pos=max_pos)
    fee_rate = MAKER_FEE_BPS * BPS
    trade_ts = [t.ts for t in trades]
    prices = [t.price for t in trades]
    t0 = trade_ts[0] + WARMUP_S
    t1 = trade_ts[-1] - max(MARKOUT_S) - 1.0
    if t1 <= t0 + 60:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_usable"}

    antifarm_cfg = AntifarmConfig(
        enabled=True,
        cooldown_s=60.0,
        min_edge_bps=4.0,
        maker_fee_bps=MAKER_FEE_BPS,
        fee_buffer_bps=2.0,
        ban_ticks=2,
        memory_ttl_s=900.0,
    )

    need_of = arm.use_of_l2_skew
    of_tracker = make_of_tracker() if need_of else None
    of_last_ts = trade_ts[0]
    need_vol = arm.use_vol_clip or arm.use_as_reserv or arm.use_vol_regime_width
    vol_trk = TrailingVol() if need_vol else None
    qret = ReturnQuantileClip() if arm.use_qret_clip else None
    tox = ToxMarkoutTracker() if arm.use_tox_markout else None
    arr = ArrivalAsym() if arm.use_arrival_asym else None
    if arr is not None:
        for tr in trades:
            if tr.ts >= t0:
                break
            arr.push_trade(tr.ts, tr.side)

    liq_trk: LiqReversalTracker | None = None
    liq_knobs = arm.liq_knobs or DEFAULT_LIQ_KNOBS
    if arm.use_q90_liq:
        liq_trk = make_liq_tracker(underlying, liq_knobs)
        liq_trk.push_many(
            p for p in (liq_prints or []) if p.underlying == underlying
        )

    pos = 0.0
    cash = 0.0
    fills: list[dict[str, Any]] = []
    mo1: list[float] = []
    mo5: list[float] = []
    inv_path: list[float] = []
    eq_ts: list[float] = []
    eq_vals: list[float] = []
    two_sided = 0
    quote_steps = 0
    hard_events = 0
    fee_paid = 0.0
    antifarm_blocks = 0
    model_counts: Counter[str] = Counter()
    missing_book_steps = 0
    book_hit_steps = 0

    sticky: list[QuoteLayer] = []
    sticky_mid: float | None = None
    force_requote = True
    decision_ts = math.ceil(t0 / QUOTE_INTERVAL_S) * QUOTE_INTERVAL_S
    last_fill: LastFill | None = None
    signal_ts: list[float] = []
    signal_band: list[str] = []
    signal_blank: list[int] = []
    pending_tox: list[tuple[float, str, float]] = []

    while decision_ts < t1:
        hist_end = bisect.bisect_left(trade_ts, decision_ts)
        if hist_end < 1:
            decision_ts += QUOTE_INTERVAL_S
            continue
        tape_mid = prices[hist_end - 1]
        if tape_mid <= 0:
            decision_ts += QUOTE_INTERVAL_S
            continue

        book = book_asof(books, decision_ts) if books else None
        if book is not None:
            bid = book.bids[0].price
            ask = book.asks[0].price
            mid = 0.5 * (bid + ask)
            book_hit_steps += 1
        else:
            if need_of or arm.use_mlofi_skew:
                missing_book_steps += 1
            half = max(tick, tape_mid * 2e-4)
            bid, ask = tape_mid - half, tape_mid + half
            mid = tape_mid

        if vol_trk is not None:
            vol_trk.push(decision_ts, mid)
        sigma = vol_trk.sigma_bps_per_sqrt_min() if vol_trk else None
        if qret is not None:
            qret.push(decision_ts, mid)
        if tox is not None and pending_tox:
            keep_tox: list[tuple[float, str, float]] = []
            for ready_ts, side, m1v in pending_tox:
                if ready_ts <= decision_ts:
                    tox.push(ready_ts, side, m1v)
                else:
                    keep_tox.append((ready_ts, side, m1v))
            pending_tox = keep_tox

        need = force_requote or sticky_mid is None or not sticky
        if sticky_mid is not None and sticky_mid > 0:
            drift = abs(mid - sticky_mid) / sticky_mid * 1e4
            if drift >= MID_FOLLOW_BPS:
                need = True

        hist_bars = _asof_bars(bars, decision_ts, WICK_LOOKBACK)
        stink_bid, stink_ask = (
            wick_levels(hist_bars, mid) if hist_bars else (None, None)
        )
        equity_coin = EQUITY_USD / mid

        # Vol-target clip: rebuild engine clip via size scale after compute.
        intent = eng.compute_quotes(
            spec,
            bid=bid,
            ask=ask,
            spot=mid,
            position_size=pos,
            n_instruments=1,
            portfolio_net_delta=pos,
            equity_coin=equity_coin,
            stink_bid_px=stink_bid,
            stink_ask_px=stink_ask,
        )

        # --- overlays (never drop fee floor / never join-flood) ---
        if arm.use_vol_clip:
            vm = vol_clip_mult(sigma)
            if abs(vm - 1.0) > 1e-6:
                intent.bids = _scale_layers(intent.bids, vm)
                intent.asks = _scale_layers(intent.asks, vm)
                model_counts["vol_clip"] += 1
                model_counts["vol_clip_sum"] += int(vm * 1000)

        if arm.use_qret_clip and qret is not None:
            qm = qret.clip_mult(mid=mid, base_clip=clip)
            if abs(qm - 1.0) > 1e-6:
                intent.bids = _scale_layers(intent.bids, qm)
                intent.asks = _scale_layers(intent.asks, qm)
                model_counts["qret_clip"] += 1

        if arm.use_intensity_size:
            intent, mc = apply_intensity_size(intent, mid=mid, bid=bid, ask=ask)
            for k, v in mc.items():
                model_counts[k] += int(v)

        if arm.use_vol_regime_width:
            intent, mc = apply_vol_regime_width(
                intent, sigma=sigma, mid=mid, tick=tick
            )
            for k, v in mc.items():
                model_counts[k] += int(v)

        if arm.use_of_l2_skew and book is not None and of_tracker is not None:
            feats = push_of_l2_window(
                of_tracker,
                trades,
                trade_ts,
                book,
                t_lo=of_last_ts,
                t_hi=decision_ts,
            )
            of_last_ts = decision_ts
            _, _, book_imb = l2_microprice(book)
            intent, mc = apply_of_l2_skew(
                intent,
                book_imb=book_imb,
                feats=feats,
                soft=soft,
                pos=pos,
            )
            for k, v in mc.items():
                model_counts[k] += int(v)

        if arm.use_mlofi_skew and book is not None:
            intent, mc = apply_mlofi_skew(intent, book=book)
            for k, v in mc.items():
                model_counts[k] += int(v)

        if arm.use_as_reserv:
            intent, mc = apply_as_reserv(
                intent, pos=pos, soft=soft, sigma=sigma
            )
            for k, v in mc.items():
                model_counts[k] += int(v)

        if arm.use_inv_size_g and not arm.use_as_reserv:
            g = inventory_clip_mult(pos, soft)
            if g < 0.999:
                intent.bids = _scale_layers(intent.bids, g)
                intent.asks = _scale_layers(intent.asks, g)
                model_counts["inv_g"] += 1

        if arm.use_tox_markout and tox is not None:
            intent, mc = apply_tox_markout(intent, tox, now=decision_ts)
            for k, v in mc.items():
                model_counts[k] += int(v)

        if arm.use_arrival_asym and arr is not None:
            intent, mc = apply_arrival_asym(intent, arr, now=decision_ts)
            for k, v in mc.items():
                model_counts[k] += int(v)

        if arm.use_regime_oneside:
            r60 = mid_ret_bps(trade_ts, prices, decision_ts, 60.0)
            intent, mc = apply_regime_oneside(
                intent, pos=pos, ret_60s_bps=r60
            )
            for k, v in mc.items():
                model_counts[k] += int(v)

        if arm.use_pf_ff_basis:
            ff_mid = None
            if ff_books:
                ffb = book_asof(ff_books, decision_ts)
                if ffb is not None:
                    ff_mid = 0.5 * (ffb.bids[0].price + ffb.asks[0].price)
            intent, mc = apply_pf_ff_basis(
                intent, pf_mid=mid, ff_mid=ff_mid
            )
            for k, v in mc.items():
                model_counts[k] += int(v)

        if arm.use_q90_liq and liq_trk is not None:
            d = liq_trk.evaluate(underlying, now=decision_ts, mid=mid)
            intent, _note, mc = apply_liq_skew_lean(
                intent, d, mid=mid, knobs=liq_knobs
            )
            for k, v in mc.items():
                model_counts[k] += int(v)
            i_lo = bisect.bisect_left(trade_ts, decision_ts - QUOTE_INTERVAL_S)
            i_hi = hist_end
            if i_hi > i_lo:
                window_px = prices[i_lo:i_hi]
                liq_trk.observe_range(
                    underlying, decision_ts, max(window_px), min(window_px)
                )

        if last_fill is not None:
            intent, af_msg = apply_antifarm(
                intent,
                last_fill,
                now_mono=decision_ts,
                tick=tick,
                cfg=antifarm_cfg,
            )
            if af_msg:
                antifarm_blocks += 1

        layers = list(intent.bids) + list(intent.asks)

        if need:
            sticky = [] if (intent.no_trade or intent.flatten_required) else layers
            sticky_mid = mid
            force_requote = False
        if not sticky and not (intent.no_trade or intent.flatten_required):
            sticky = layers
            sticky_mid = mid

        quote_steps += 1
        if intent.band == "hard":
            hard_events += 1
        n_bid = sum(1 for ly in sticky if ly.side == "buy")
        n_ask = sum(1 for ly in sticky if ly.side == "sell")
        if n_bid > 0 and n_ask > 0:
            two_sided += 1
        is_blank = n_bid == 0 and n_ask == 0
        if collect_curve:
            signal_ts.append(decision_ts)
            signal_band.append(str(intent.band or "ok"))
            signal_blank.append(1 if is_blank else 0)

        interval_end = min(t1, decision_ts + QUOTE_INTERVAL_S)
        i0 = bisect.bisect_left(trade_ts, decision_ts)
        i1 = bisect.bisect_left(trade_ts, interval_end)
        pending = list(sticky)
        filled_keys: set[tuple[str, float, int]] = set()
        filled_any = False

        for tr in trades[i0:i1]:
            if arr is not None:
                arr.push_trade(tr.ts, tr.side)
            rem: list[QuoteLayer] = []
            for ly in pending:
                key = (ly.side, round(ly.price, 8), int(ly.layer))
                if key in filled_keys:
                    continue
                fillable = (
                    ly.side == "buy"
                    and tr.side == "sell"
                    and tr.price <= ly.price - tick
                ) or (
                    ly.side == "sell"
                    and tr.side == "buy"
                    and tr.price >= ly.price + tick
                )
                if not fillable:
                    rem.append(ly)
                    continue
                notional = ly.size * ly.price
                fee = notional * fee_rate
                fee_paid += fee
                if ly.side == "buy":
                    cash -= notional + fee
                    pos += ly.size
                    signed_mo = +1.0
                else:
                    cash += notional - fee
                    pos -= ly.size
                    signed_mo = -1.0
                filled_keys.add(key)
                filled_any = True
                p1 = _price_at(tr.ts + 1.0, trade_ts, prices)
                p5 = _price_at(tr.ts + 5.0, trade_ts, prices)
                m1v = m5v = None
                if p1 is not None:
                    m1v = signed_mo * (p1 - ly.price) / ly.price * 1e4
                    mo1.append(m1v)
                    if tox is not None:
                        pending_tox.append((tr.ts + 1.0, ly.side, float(m1v)))
                if p5 is not None:
                    m5v = signed_mo * (p5 - ly.price) / ly.price * 1e4
                    mo5.append(m5v)
                fills.append(
                    {
                        "ts": tr.ts,
                        "side": ly.side,
                        "px": ly.price,
                        "sz": ly.size,
                        "layer": ly.layer,
                        "m1": m1v,
                        "m5": m5v,
                    }
                )
                last_fill = LastFill(
                    symbol=symbol,
                    side=ly.side,
                    price=ly.price,
                    mono=tr.ts,
                    ts=tr.ts,
                )
            pending = rem
            sticky = pending
            inv_path.append(pos)
            mark = cash + pos * tr.price
            eq_ts.append(tr.ts)
            eq_vals.append(mark)
            if abs(pos) >= hard - 1e-15:
                hard_events += 1
                sticky = []
                force_requote = True
                break

        if filled_any:
            force_requote = True
        inv_path.append(pos)
        mark = cash + pos * mid
        eq_ts.append(decision_ts)
        eq_vals.append(mark)
        decision_ts += QUOTE_INTERVAL_S

    last_mid = prices[bisect.bisect_right(trade_ts, t1) - 1]
    fee_adj_eq = cash + pos * last_mid
    n_fills = len(fills)
    notional = sum(float(f["px"]) * float(f["sz"]) for f in fills)
    max_abs_net = max((abs(x) for x in inv_path), default=0.0)
    time_two_sided = two_sided / max(1, quote_steps)
    sharpe_stats = _sharpe_pair(eq_ts, eq_vals)
    same_side_refill = _same_side_refill_rate(fills, SAME_PX_REVERSE_S, tick)

    curve = {"ts": [], "values": []}
    if eq_ts:
        n_pts = min(96, len(eq_ts))
        idxs = [
            round(i * (len(eq_ts) - 1) / max(1, n_pts - 1)) for i in range(n_pts)
        ]
        curve = {
            "ts": [eq_ts[i] for i in idxs],
            "values": [eq_vals[i] for i in idxs],
            "labels": [
                datetime.fromtimestamp(eq_ts[i], tz=timezone.utc).strftime("%H:%M")
                for i in idxs
            ],
        }

    out: dict[str, Any] = {
        "arm": arm.name,
        "status": "ok",
        "note": arm.note,
        "symbol": symbol,
        "clip_coin": clip,
        "n_trades_tape": len(trades),
        "n_quote_steps": quote_steps,
        "n_fills": n_fills,
        "same_side_refill_rate_60s": same_side_refill,
        "notional_traded": notional,
        "max_abs_net": max_abs_net,
        "final_net": pos,
        "time_two_sided": time_two_sided,
        "hard_events": hard_events,
        "fee_paid": fee_paid,
        "fee_adj_equity": fee_adj_eq,
        "final_equity": fee_adj_eq,
        "sharpe": sharpe_stats.get("sharpe"),
        "sharpe_period": sharpe_stats.get("sharpe_period"),
        "equity_bar_s": sharpe_stats.get("bar_s"),
        "equity_n_bars": sharpe_stats.get("n_bars"),
        "markout_1s_mean": _mean(mo1),
        "markout_5s_mean": _mean(mo5),
        "antifarm_blocks": antifarm_blocks,
        "model_counts": dict(model_counts),
        "missing_book_steps": missing_book_steps,
        "book_hit_steps": book_hit_steps,
        "tape_start": datetime.fromtimestamp(t0, tz=timezone.utc).isoformat(),
        "tape_end": datetime.fromtimestamp(t1, tz=timezone.utc).isoformat(),
        "equity_curve": curve,
        "fills_head": fills[:80],
    }
    if collect_curve:
        out["signals"] = {
            "ts": signal_ts[:: max(1, len(signal_ts) // 120)] if signal_ts else [],
            "band": signal_band[:: max(1, len(signal_band) // 120)]
            if signal_band
            else [],
            "blank": signal_blank[:: max(1, len(signal_blank) // 120)]
            if signal_blank
            else [],
            "pct_blank": (sum(signal_blank) / max(1, len(signal_blank))),
        }
    return out


def _beats_blunt(row: dict[str, Any], blunt: dict[str, Any]) -> dict[str, Any]:
    if row.get("status") != "ok" or blunt.get("status") != "ok":
        return {
            "pass": False,
            "eq_ok": False,
            "sp_ok": False,
            "activity_ok": False,
            "one_liner": "blocked",
        }
    b_eq = float(blunt["final_equity"])
    m_eq = float(row["final_equity"])
    b_sp = blunt.get("sharpe_period")
    m_sp = row.get("sharpe_period")
    eq_ok = m_eq > b_eq + 1e-9
    sp_ok = (
        m_sp is not None
        and b_sp is not None
        and float(m_sp) > float(b_sp) + 1e-12
    )
    n_b = int(blunt.get("n_fills") or 0)
    n_m = int(row.get("n_fills") or 0)
    min_fills = max(8, int(0.12 * n_b)) if n_b else 8
    activity_ok = n_m >= min_fills
    passed = eq_ok and sp_ok and activity_ok
    return {
        "pass": passed,
        "eq_ok": eq_ok,
        "sp_ok": sp_ok,
        "activity_ok": activity_ok,
        "equity_delta": m_eq - b_eq,
        "sharpe_period_delta": (
            (float(m_sp) - float(b_sp))
            if m_sp is not None and b_sp is not None
            else None
        ),
        "one_liner": (
            f"{row['arm']} {'PASS' if passed else 'FAIL'} vs blunt: "
            f"eq {b_eq:+.4f}->{m_eq:+.4f}, period Sharpe {b_sp}->{m_sp}"
        ),
    }


def verdict_oos(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    blunt = rows.get("blunt_live") or {}
    candidates = [n for n in rows if n != "blunt_live"]
    # Prefer stable ARMS_ORDER when present.
    ordered = [n for n in ARMS_ORDER if n in candidates]
    for n in candidates:
        if n not in ordered:
            ordered.append(n)
    scored: list[tuple[str, dict[str, Any]]] = []
    for name in ordered:
        row = rows.get(name) or {}
        sc = _beats_blunt(row, blunt)
        sc["arm"] = name
        if row.get("status") == "ok":
            sc["final_equity"] = row.get("final_equity")
            sc["sharpe_period"] = row.get("sharpe_period")
            sc["n_fills"] = row.get("n_fills")
            sc["max_abs_net"] = row.get("max_abs_net")
        scored.append((name, sc))

    passers = [(n, s) for n, s in scored if s.get("pass")]
    if passers:
        # Prefer largest equity delta among passers.
        best_name, best_sc = max(
            passers, key=lambda x: float(x[1].get("equity_delta") or -1e9)
        )
        return {
            "verdict": "PASS",
            "pass": True,
            "best_arm": best_name,
            "one_liner": best_sc["one_liner"],
            "missing_signal": None,
            "scoreboard": {n: s for n, s in scored},
        }

    # Least-bad: maximize (eq_delta, sharpe_period_delta) lexicographically.
    def _rank(item: tuple[str, dict[str, Any]]) -> tuple[float, float]:
        s = item[1]
        eqd = float(s.get("equity_delta") or -1e9)
        spd = float(s.get("sharpe_period_delta") or -1e9)
        return (eqd, spd)

    if scored:
        best_name, best_sc = max(scored, key=_rank)
    else:
        best_name, best_sc = "none", {"one_liner": "no candidates"}

    missing = "state_dependent_E[MO|vol|liq]"
    if best_sc.get("eq_ok") and not best_sc.get("sp_ok"):
        missing = "path_stable_equity_increments"
    elif best_sc.get("sp_ok") and not best_sc.get("eq_ok"):
        missing = "fee_adj_edge_after_size_skew"
    elif not best_sc.get("activity_ok"):
        missing = "calibrated_size_vs_blank_rate"

    return {
        "verdict": "FAIL",
        "pass": False,
        "best_arm": best_name,
        "one_liner": (
            f"no PASS arm; least-bad=`{best_name}` — {best_sc.get('one_liner')}"
        ),
        "missing_signal": missing,
        "scoreboard": {n: s for n, s in scored},
    }


def _fmt_row(name: str, row: dict[str, Any]) -> str:
    if row.get("status") != "ok":
        return f"| {name} | blocked ||||||||||"
    m1 = row.get("markout_1s_mean")
    m5 = row.get("markout_5s_mean")
    sh = row.get("sharpe")
    sp = row.get("sharpe_period")
    rf = row.get("same_side_refill_rate_60s")
    return (
        "| {arm} | {nf} | {notional:.2f} | {mn:.6g} | {tw:.0%} | {rf} | "
        "{m1} | {m5} | {eq:+.4f} | {sp} | {sh} |".format(
            arm=name,
            nf=row["n_fills"],
            notional=row["notional_traded"],
            mn=row["max_abs_net"],
            tw=float(row.get("time_two_sided") or 0),
            rf=f"{float(rf):.0%}" if rf is not None else "n/a",
            m1=f"{m1:+.2f}" if m1 is not None else "n/a",
            m5=f"{m5:+.2f}" if m5 is not None else "n/a",
            eq=float(row["final_equity"]),
            sp=f"{float(sp):+.3f}" if sp is not None else "n/a",
            sh=f"{float(sh):+.1f}" if sh is not None else "n/a",
        )
    )


def write_md(payload: dict[str, Any], path: Path) -> None:
    overall = payload["overall"]
    arms = payload.get("arm_notes") or {}
    order = list(payload.get("arms_order") or ARMS_ORDER)
    lines = [
        "# MM model search bakeoff (walk-forward)",
        "",
        f"**Verdict: {overall.get('verdict')}** — primary=`{payload.get('primary_symbol', PRIMARY_SYMBOL)}`",
        "",
        overall.get("one_liner") or "",
        "",
        f"**Best arm:** `{overall.get('best_arm')}`",
        "",
        f"**Missing signal (if FAIL):** {overall.get('missing_signal')}",
        "",
        "## Design constraint (v4+)",
        "",
        "Do **not** drop fee floor / join-flood on microprice/OF strength "
        "(v0–v3 FAIL). All arms keep blunt width (maker 2 + buffer 3 bps) "
        "+ early_soft + antifarm; overlays only change **side / size / inventory**.",
        "",
        "## Arms",
        "",
    ]
    for name in order:
        note = arms.get(name, "")
        paper = (payload.get("arm_papers") or {}).get(name, "")
        extra = f" — *{paper}*" if paper else ""
        lines.append(f"- `{name}`: {note}{extra}")
    lines.extend(
        [
            "",
            f"- Historical FAIL (not re-run): `{', '.join(HISTORICAL_FAIL)}`",
            f"- Maker fee: `{MAKER_FEE_BPS}` bps (+ `{FEE_BUFFER_BPS}` buffer floor)",
            f"- Train frac: `{TRAIN_FRAC}` → OOS remainder",
            f"- Papers: AS reservation + Guéant η size; OFI skew-first "
            f"(arxiv 2608.07690); vol targeting clip∝1/σ; q90 liq fade",
            "",
            "## Pass rule",
            "",
            "PASS if **any** candidate beats `blunt_live` on OOS **fee-adj equity "
            "AND period Sharpe** for the primary symbol (min fill activity).",
            "",
            f"**LIVE applied: {payload.get('live_applied_note') or payload.get('live_applied')}**",
            "",
        ]
    )

    def _scoreboard_table(title: str, sb: dict[str, Any]) -> None:
        if not sb:
            return
        lines.extend(
            [
                f"## {title}",
                "",
                "| Arm | eqΔ | Sharpe_periodΔ | eq_ok | sp_ok | fills | PASS |",
                "|-----|----:|---------------:|:-----:|:-----:|------:|:----:|",
            ]
        )
        for name in order:
            if name == "blunt_live":
                continue
            s = sb.get(name) or {}
            if not s:
                continue
            lines.append(
                "| {a} | {eq} | {sp} | {eo} | {so} | {nf} | {p} |".format(
                    a=name,
                    eq=(
                        f"{float(s['equity_delta']):+.4f}"
                        if s.get("equity_delta") is not None
                        else "n/a"
                    ),
                    sp=(
                        f"{float(s['sharpe_period_delta']):+.4f}"
                        if s.get("sharpe_period_delta") is not None
                        else "n/a"
                    ),
                    eo="Y" if s.get("eq_ok") else "N",
                    so="Y" if s.get("sp_ok") else "N",
                    nf=s.get("n_fills", ""),
                    p="YES" if s.get("pass") else "no",
                )
            )
        lines.append("")

    eth = payload["symbols"].get(PRIMARY_SYMBOL) or {}
    _scoreboard_table(
        "ETH OOS scoreboard",
        (eth.get("oos_verdict") or {}).get("scoreboard") or {},
    )

    btc = payload["symbols"].get("PF_XBTUSD") or {}
    _scoreboard_table(
        "BTC OOS scoreboard (PF_XBTUSD)",
        (btc.get("oos_verdict") or {}).get("scoreboard") or {},
    )
    if btc.get("q90_tune"):
        qt = btc["q90_tune"]
        lines.extend(
            [
                "### BTC q90 tune (train → OOS)",
                "",
                f"- Grid n=`{qt.get('grid_n')}` promoted=`{qt.get('promoted_n')}`",
                "",
            ]
        )
        km = qt.get("knob_map") or {}
        if km:
            lines.append("| tuned arm | knobs |")
            lines.append("|-----------|-------|")
            for name, kn in km.items():
                lines.append(f"| `{name}` | `{kn.get('label')}` |")
            lines.append("")
        lb = qt.get("train_leaderboard") or []
        if lb:
            lines.extend(
                [
                    "| rank | knobs | train eqΔ | train spΔ | fills |",
                    "|-----:|-------|----------:|----------:|------:|",
                ]
            )
            for i, row in enumerate(lb[:10], start=1):
                kn = row.get("knobs") or {}
                lines.append(
                    f"| {i} | `{kn.get('label')}` | "
                    f"{float(row.get('train_eq_delta') or 0):+.4f} | "
                    f"{float(row.get('train_sp_delta') or 0):+.4f} | "
                    f"{row.get('train_n_fills', '')} |"
                )
            lines.append("")

    for sym, block in payload["symbols"].items():
        tape = block["tape"]
        oos_v = block["oos_verdict"]
        lines.extend(
            [
                f"## {sym}",
                "",
                f"**OOS {oos_v.get('verdict')}** — {oos_v.get('one_liner')}",
                "",
                f"- Tape: n=`{tape['n_trades']}` {tape['start']} → {tape['end']} "
                f"({tape.get('span_hours')}h) src=`{tape.get('source')}`",
                f"- L2: n=`{tape.get('n_l2')}` {tape.get('l2_start')} → "
                f"{tape.get('l2_end')} ({tape.get('l2_span_hours')}h) "
                f"src=`{tape.get('l2_source')}`",
                f"- Liq: `{tape.get('liq_meta')}`",
                f"- Split: train≤`{tape.get('cut_iso')}` "
                f"(n_train=`{tape.get('n_train')}`, n_oos=`{tape.get('n_oos')}`)",
                "",
                "### Train",
                "",
                "| Arm | n_fills | notional | max|net| | %2side | refill | m1 | m5 | eq | Sharpe_period | Sharpe_ann |",
                "|-----|--------:|---------:|--------:|-------:|-------:|---:|---:|---:|-------------:|----------:|",
            ]
        )
        for name in order:
            lines.append(_fmt_row(name, (block.get("train") or {}).get(name) or {}))
        lines.extend(
            [
                "",
                "### OOS (primary)",
                "",
                "| Arm | n_fills | notional | max|net| | %2side | refill | m1 | m5 | eq | Sharpe_period | Sharpe_ann |",
                "|-----|--------:|---------:|--------:|-------:|-------:|---:|---:|---:|-------------:|----------:|",
            ]
        )
        for name in order:
            lines.append(_fmt_row(name, (block.get("oos") or {}).get(name) or {}))
        if oos_v.get("missing_signal"):
            lines.append(f"\nMissing signal: `{oos_v['missing_signal']}`\n")
        lines.append("")

    lines.extend(
        [
            "## Notes",
            "",
            "- Fill model: trade-through (+1 tick), real maker fee on fills.",
            "- Period Sharpe = μ/σ of 60s equity increments (not annualized).",
            "- L2 used for OF/imbalance overlays only; quotes stay on blunt fee floor.",
            "- LIVE unchanged.",
            "",
            f"- Design: `{DESIGN_MD.relative_to(REPO)}`",
            f"- JSON: `{JSON_OUT.relative_to(REPO)}`",
            f"- PNG: `{PNG_OUT.relative_to(REPO)}`",
            "",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_equity(payload: dict[str, Any], path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        print(f"skip plot: {exc}")
        return
    # Prefer BTC panel when this run produced a BTC verdict (sim/tune focus).
    sym = str(payload.get("primary_symbol") or PRIMARY_SYMBOL)
    best = payload["overall"].get("best_arm") or ""
    btc_v = (payload.get("overall") or {}).get("btc_verdict") or {}
    if btc_v and "PF_XBTUSD" in (payload.get("symbols") or {}):
        sym = "PF_XBTUSD"
        best = btc_v.get("best_arm") or best
    block = payload["symbols"].get(sym) or {}
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=False)
    ax = axes[0]
    palette = {
        "blunt_live": "#1f77b4",
        best: "#2ca02c",
    }
    for name in ("blunt_live", best):
        if not name:
            continue
        row = (block.get("oos") or {}).get(name) or {}
        curve = row.get("equity_curve") or {}
        if curve.get("ts") or curve.get("values"):
            ax.plot(
                curve["values"],
                label=name,
                color=palette.get(name, "#d62728"),
                lw=1.5,
            )
    ax.axhline(0.0, color="#888", lw=0.6, alpha=0.7)
    verdict = (
        btc_v.get("verdict")
        if sym == "PF_XBTUSD" and btc_v
        else payload["overall"].get("verdict")
    )
    ax.set_title(f"{sym} OOS fee-adj equity — {verdict} (best={best})")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    oos_names = list((block.get("oos") or {}).keys())
    order = [n for n in (payload.get("arms_order") or ARMS_ORDER) if n in oos_names]
    for n in oos_names:
        if n not in order:
            order.append(n)
    for name in order:
        row = (block.get("oos") or {}).get(name) or {}
        curve = row.get("equity_curve") or {}
        if not (curve.get("ts") or curve.get("values")):
            continue
        lw = 1.6 if name in ("blunt_live", best) else 0.9
        alpha = 1.0 if name in ("blunt_live", best) else 0.45
        ax2.plot(curve["values"], label=name, lw=lw, alpha=alpha)
    ax2.axhline(0.0, color="#888", lw=0.6, alpha=0.7)
    ax2.set_title(f"{sym} OOS all arms")
    ax2.legend(fontsize=7, ncol=3)
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_symbol(
    symbol: str,
    *,
    pages: int,
    refresh: bool,
    arms: list[ArmSpec] | None = None,
    tune_q90: bool = False,
) -> dict[str, Any]:
    meta = SYMBOL_META[symbol]
    underlying = meta["underlying"]
    tick = float(meta["tick"])
    arms = arms or candidate_arms()
    print(f"\n=== {symbol} pages={pages} tick={tick} arms={len(arms)} ===")

    l2_probe = probe_l2_sources(symbol)
    books, l2_meta = load_shadow_l2_books(symbol)
    print(
        f"L2 shadow available={l2_meta.get('available')} "
        f"n={l2_meta.get('n')} span={l2_meta.get('span_hours')}h"
    )
    ff_sym = ff_symbol_for(symbol)
    ff_books: list[BookSnap] = []
    ff_meta: dict[str, Any] = {}
    if ff_sym and any(a.use_pf_ff_basis for a in arms):
        ff_books, ff_meta = load_shadow_l2_books(ff_sym)
        print(
            f"FF L2 {ff_sym} available={ff_meta.get('available')} "
            f"n={ff_meta.get('n')} span={ff_meta.get('span_hours')}h"
        )

    trades, src, prints = trades_from_cache_or_fetch(
        symbol, max_pages=pages, refresh=refresh
    )
    print(f"trades n={len(trades)} src={src}")
    if len(trades) < 400:
        blocked = {
            "arm": "all",
            "status": "blocked",
            "blocker": "short_tape",
        }
        return {
            "symbol": symbol,
            "l2_probe": l2_probe,
            "tape": {"n_trades": len(trades), "source": src, "blocker": "short_tape"},
            "train": {},
            "oos": {},
            "oos_verdict": {
                "verdict": "BLOCKED",
                "pass": False,
                "one_liner": "short tape",
                "missing_signal": "longer_tape",
            },
        }

    liq_prints, liq_meta = build_liq_prints(
        symbol, prints, underlying=underlying
    )
    print(
        f"liq prints n={len(liq_prints)} kraken={liq_meta['n_kraken_liquidation']} "
        f"wick={liq_meta['n_tick_wick_proxy']}"
    )

    try:
        bars = fetch_ohlc(symbol)
        ohlc_src = "kraken_1m"
    except Exception as exc:  # noqa: BLE001
        print(f"ohlc fallback: {exc}")
        bars = bars_from_trades(trades)
        ohlc_src = "synthetic_from_trades"

    sizing = scale_knobs(
        EQUITY_USD,
        clip_follows=False,
        ref_clip=float(meta["clip_hint"]),
        size_decimals=3 if underlying == "ETH" else 4,
    )
    clip = float(meta["clip_hint"])
    hard = float(sizing.max_net_delta_coin)
    soft = hard * SOFT_FRAC
    max_pos = float(sizing.max_position_coin)
    if underlying == "ETH":
        mid_ref = float(trades[len(trades) // 2].price) if trades else 2500.0
        eth_soft = max(soft, 58.0 / mid_ref)
        soft = eth_soft
        hard = max(hard, eth_soft / SOFT_FRAC)
        max_pos = max(max_pos, hard)
    print(f"sizing clip={clip} soft={soft:.6g} hard={hard:.6g} max_pos={max_pos:.6g}")

    train, test, cut = split_walk_forward(trades)
    print(
        f"walk-forward cut={datetime.fromtimestamp(cut, tz=timezone.utc).isoformat()} "
        f"train={len(train)} oos={len(test)}"
    )

    train_rows: dict[str, dict[str, Any]] = {}
    for arm in arms:
        print(f"train {arm.name}…")
        train_rows[arm.name] = run_arm(
            arm,
            train,
            bars,
            books,
            symbol=symbol,
            underlying=underlying,
            hard=hard,
            soft=soft,
            max_pos=max_pos,
            clip=clip,
            tick=tick,
            liq_prints=liq_prints,
            ff_books=ff_books,
        )
        row = train_rows[arm.name]
        if row.get("status") == "ok":
            print(
                f"  fills={row['n_fills']} eq={row['final_equity']:+.4f} "
                f"sh_period={row.get('sharpe_period')}"
            )

    oos_rows: dict[str, dict[str, Any]] = {}
    for arm in arms:
        print(f"oos {arm.name}…")
        oos_rows[arm.name] = run_arm(
            arm,
            test if test else train,
            bars,
            books,
            symbol=symbol,
            underlying=underlying,
            hard=hard,
            soft=soft,
            max_pos=max_pos,
            clip=clip,
            tick=tick,
            liq_prints=liq_prints,
            ff_books=ff_books,
            collect_curve=True,
        )
        row = oos_rows[arm.name]
        if row.get("status") == "ok":
            print(
                f"  fills={row['n_fills']} eq={row['final_equity']:+.4f} "
                f"sh_period={row.get('sharpe_period')} sh_ann={row.get('sharpe')} "
                f"max|net|={row.get('max_abs_net')} "
                f"m1={row.get('markout_1s_mean')} m5={row.get('markout_5s_mean')}"
            )

    tune_meta: dict[str, Any] | None = None
    if tune_q90:
        blunt_tr = train_rows.get("blunt_live") or {}
        blunt_oo = oos_rows.get("blunt_live") or {}
        tune_meta = run_q90_tune_on_splits(
            symbol=symbol,
            underlying=underlying,
            train=train,
            test=test,
            bars=bars,
            books=books,
            hard=hard,
            soft=soft,
            max_pos=max_pos,
            clip=clip,
            tick=tick,
            liq_prints=liq_prints,
            ff_books=ff_books,
            blunt_train=blunt_tr,
            blunt_oos=blunt_oo,
            top_k=5,
        )
        train_rows.update(tune_meta.get("train") or {})
        oos_rows.update(tune_meta.get("oos") or {})

    oos_verdict = verdict_oos(oos_rows)
    print(f"OOS verdict: {oos_verdict['verdict']} — {oos_verdict['one_liner']}")
    if oos_verdict.get("missing_signal"):
        print(f"  missing: {oos_verdict['missing_signal']}")

    span_h = (trades[-1].ts - trades[0].ts) / 3600.0 if len(trades) > 1 else 0.0
    out: dict[str, Any] = {
        "symbol": symbol,
        "l2_probe": l2_probe,
        "tape": {
            "n_trades": len(trades),
            "source": src,
            "ohlc_source": ohlc_src,
            "start": datetime.fromtimestamp(trades[0].ts, tz=timezone.utc).isoformat()
            if trades
            else None,
            "end": datetime.fromtimestamp(trades[-1].ts, tz=timezone.utc).isoformat()
            if trades
            else None,
            "span_hours": round(span_h, 3),
            "n_l2": l2_meta.get("n"),
            "l2_source": l2_meta.get("source"),
            "l2_start": l2_meta.get("start"),
            "l2_end": l2_meta.get("end"),
            "l2_span_hours": l2_meta.get("span_hours"),
            "l2_available": l2_meta.get("available"),
            "liq_meta": liq_meta,
            "ff_meta": ff_meta,
            "ff_symbol": ff_sym,
            "cut_iso": datetime.fromtimestamp(cut, tz=timezone.utc).isoformat(),
            "n_train": len(train),
            "n_oos": len(test),
        },
        "sizing": {
            "equity_usd": EQUITY_USD,
            "clip": clip,
            "soft": soft,
            "hard": hard,
            "max_pos": max_pos,
        },
        "train": train_rows,
        "oos": oos_rows,
        "oos_verdict": oos_verdict,
    }
    if tune_meta is not None:
        out["q90_tune"] = {
            "grid_n": tune_meta.get("grid_n"),
            "promoted_n": tune_meta.get("promoted_n"),
            "train_leaderboard": tune_meta.get("train_leaderboard"),
            "knob_map": tune_meta.get("knob_map"),
        }
    return out


def q90_knob_grid() -> list[LiqKnobs]:
    """Train-window search for BTC q90 fade/cascade (fee floor fixed)."""
    sparse = ("q90_episode", "q90_episode_wick", "q90_cascade_fade")
    reservations = (2.0, 4.0, 6.0, 8.0)
    cascades = (0.35, 0.5, 0.75)
    # Keep toxic_add at 0.5 for primary grid (fade/reservation/cascade first).
    toxics = (0.5,)
    out: list[LiqKnobs] = []
    for sf in sparse:
        for r in reservations:
            for c in cascades:
                for t in toxics:
                    kn = LiqKnobs(
                        sparse_filter=sf,
                        reservation_bps=r,
                        cascade_size_mult=c,
                        toxic_add_size_mult=t,
                    )
                    if kn == DEFAULT_LIQ_KNOBS:
                        continue
                    out.append(kn)
    # Secondary: toxic size at default sparse/reservation.
    for t in (0.35, 0.75):
        out.append(
            LiqKnobs(
                sparse_filter="q90_episode",
                reservation_bps=4.0,
                cascade_size_mult=0.5,
                toxic_add_size_mult=t,
            )
        )
    return out


def _train_rank_key(
    row: dict[str, Any], blunt: dict[str, Any]
) -> tuple[float, float, float]:
    """Higher is better: equityΔ, sharpeΔ, fill activity."""
    if row.get("status") != "ok" or blunt.get("status") != "ok":
        return (-1e18, -1e18, -1e18)
    eq_d = float(row["final_equity"]) - float(blunt["final_equity"])
    sp_r = row.get("sharpe_period")
    sp_b = blunt.get("sharpe_period")
    sp_d = (
        float(sp_r) - float(sp_b)
        if sp_r is not None and sp_b is not None
        else -1e9
    )
    fills = float(row.get("n_fills") or 0)
    return (eq_d, sp_d, fills)


def run_q90_tune_on_splits(
    *,
    symbol: str,
    underlying: str,
    train: list[Trade],
    test: list[Trade],
    bars: list[Bar],
    books: list[BookSnap],
    hard: float,
    soft: float,
    max_pos: float,
    clip: float,
    tick: float,
    liq_prints: list[LiqPrint],
    ff_books: list[BookSnap],
    blunt_train: dict[str, Any],
    blunt_oos: dict[str, Any],
    top_k: int = 5,
) -> dict[str, Any]:
    """Grid q90 knobs on train; promote top_k to OOS evaluation."""
    grid = q90_knob_grid()
    print(f"\n=== {symbol} q90 tune grid n={len(grid)} (train select → OOS) ===")
    train_hits: list[tuple[LiqKnobs, dict[str, Any], tuple[float, float, float]]] = []
    for i, kn in enumerate(grid):
        arm = ArmSpec(
            f"v7_tune_cand_{i}",
            f"blunt + tuned q90 ({kn.label()})",
            paper="BTC train-window q90 fade/cascade tune",
            use_q90_liq=True,
            liq_knobs=kn,
        )
        row = run_arm(
            arm,
            train,
            bars,
            books,
            symbol=symbol,
            underlying=underlying,
            hard=hard,
            soft=soft,
            max_pos=max_pos,
            clip=clip,
            tick=tick,
            liq_prints=liq_prints,
            ff_books=ff_books,
            collect_curve=False,
        )
        key = _train_rank_key(row, blunt_train)
        train_hits.append((kn, row, key))
        if (i + 1) % 12 == 0 or i == 0:
            print(
                f"  train [{i+1}/{len(grid)}] {kn.label()} "
                f"eq={row.get('final_equity')} sp={row.get('sharpe_period')} "
                f"rank={key[0]:+.4f}/{key[1]:+.4f}"
            )

    train_hits.sort(key=lambda x: x[2], reverse=True)
    promoted = train_hits[: max(1, top_k)]
    train_rows: dict[str, dict[str, Any]] = {}
    oos_rows: dict[str, dict[str, Any]] = {}
    knob_map: dict[str, dict[str, Any]] = {}
    for rank, (kn, train_row, key) in enumerate(promoted):
        name = f"v7_q90_tuned_r{rank+1}"
        arm = ArmSpec(
            name,
            f"blunt + BTC-tuned q90 ({kn.label()})",
            paper="BTC train-selected q90 fade/cascade; OOS held out",
            use_q90_liq=True,
            liq_knobs=kn,
        )
        train_row = dict(train_row)
        train_row["arm"] = name
        train_row["liq_knobs"] = {
            "sparse_filter": kn.sparse_filter,
            "reservation_bps": kn.reservation_bps,
            "cascade_size_mult": kn.cascade_size_mult,
            "toxic_add_size_mult": kn.toxic_add_size_mult,
            "label": kn.label(),
            "train_rank_key": list(key),
        }
        train_rows[name] = train_row
        print(f"oos {name} knobs={kn.label()}…")
        oos_row = run_arm(
            arm,
            test if test else train,
            bars,
            books,
            symbol=symbol,
            underlying=underlying,
            hard=hard,
            soft=soft,
            max_pos=max_pos,
            clip=clip,
            tick=tick,
            liq_prints=liq_prints,
            ff_books=ff_books,
            collect_curve=True,
        )
        oos_row["liq_knobs"] = train_row["liq_knobs"]
        oos_rows[name] = oos_row
        knob_map[name] = train_row["liq_knobs"]
        if oos_row.get("status") == "ok":
            sc = _beats_blunt(oos_row, blunt_oos)
            print(
                f"  fills={oos_row['n_fills']} eq={oos_row['final_equity']:+.4f} "
                f"sp={oos_row.get('sharpe_period')} pass={sc.get('pass')} "
                f"— {sc.get('one_liner')}"
            )

    # Full train leaderboard (compact)
    leaderboard = []
    for kn, row, key in train_hits[:20]:
        leaderboard.append(
            {
                "knobs": {
                    "sparse_filter": kn.sparse_filter,
                    "reservation_bps": kn.reservation_bps,
                    "cascade_size_mult": kn.cascade_size_mult,
                    "toxic_add_size_mult": kn.toxic_add_size_mult,
                    "label": kn.label(),
                },
                "train_equity": row.get("final_equity"),
                "train_sharpe_period": row.get("sharpe_period"),
                "train_n_fills": row.get("n_fills"),
                "train_eq_delta": key[0],
                "train_sp_delta": key[1],
            }
        )

    return {
        "train": train_rows,
        "oos": oos_rows,
        "knob_map": knob_map,
        "train_leaderboard": leaderboard,
        "grid_n": len(grid),
        "promoted_n": len(promoted),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--trade-pages", type=int, default=DEFAULT_TRADE_PAGES)
    ap.add_argument("--refresh-tape", action="store_true")
    ap.add_argument(
        "--symbols",
        default=f"{PRIMARY_SYMBOL},PF_XBTUSD",
        help="comma list; primary first",
    )
    ap.add_argument(
        "--arms",
        default="",
        help="optional comma subset of arm names (default: all)",
    )
    ap.add_argument(
        "--tune-q90",
        action="store_true",
        help="grid-search q90 fade/cascade knobs on train; promote top-K to OOS",
    )
    ap.add_argument(
        "--merge-existing",
        action="store_true",
        help="keep prior symbol blocks (e.g. ETH) from mm_model_search_summary.json",
    )
    ap.add_argument(
        "--primary",
        default="",
        help="overall verdict symbol (default: PRIMARY_SYMBOL or first run symbol)",
    )
    ap.add_argument(
        "--live-applied-note",
        default="",
        help="optional LIVE status note for bakeoff md (research default: unchanged)",
    )
    args = ap.parse_args()
    pages = 40 if args.smoke else max(40, int(args.trade_pages))
    symbols = [s.strip() for s in str(args.symbols).split(",") if s.strip()]
    all_arms = candidate_arms()
    if args.arms.strip():
        want = {x.strip() for x in args.arms.split(",") if x.strip()}
        # Always include blunt baseline.
        want.add("blunt_live")
        arms = [a for a in all_arms if a.name in want]
    else:
        arms = all_arms

    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    prior: dict[str, Any] = {}
    if args.merge_existing and JSON_OUT.is_file():
        try:
            prior = json.loads(JSON_OUT.read_text(encoding="utf-8"))
            print(f"merge-existing: loaded prior symbols={list((prior.get('symbols') or {}).keys())}")
        except (OSError, json.JSONDecodeError) as exc:
            print(f"warn: could not merge prior JSON: {exc}")
            prior = {}

    blocks: dict[str, Any] = {}
    if prior.get("symbols"):
        # Start from prior so un-run symbols survive.
        for sym, block in prior["symbols"].items():
            blocks[sym] = block

    for sym in symbols:
        if sym not in SYMBOL_META:
            print(f"skip unknown symbol {sym}")
            continue
        blocks[sym] = run_symbol(
            sym,
            pages=pages,
            refresh=bool(args.refresh_tape),
            arms=arms,
            tune_q90=bool(args.tune_q90),
        )

    primary_sym = (
        str(args.primary).strip()
        or (PRIMARY_SYMBOL if PRIMARY_SYMBOL in blocks else "")
        or (symbols[0] if symbols else PRIMARY_SYMBOL)
    )
    primary = blocks.get(primary_sym) or next(iter(blocks.values()), {})
    overall = dict(primary.get("oos_verdict") or {"verdict": "BLOCKED", "pass": False})
    overall["primary_symbol"] = primary_sym
    # Research default: do not claim live apply from this script.
    live_applied = False
    live_note = str(args.live_applied_note or "").strip()
    if not live_note and prior.get("live_applied_note"):
        live_note = str(prior.get("live_applied_note"))
    if not live_note and prior.get("overall", {}).get("live_applied"):
        live_note = (
            "ETH only (prior bakeoff); XBT untouched — this run is research/sim only."
        )
    overall["live_applied"] = live_applied
    overall["model_arm"] = overall.get("best_arm")

    # Attach BTC-specific summary when present.
    btc = blocks.get("PF_XBTUSD") or {}
    if btc:
        overall["btc_verdict"] = btc.get("oos_verdict")
        if btc.get("q90_tune"):
            overall["btc_q90_tune"] = {
                "grid_n": btc["q90_tune"].get("grid_n"),
                "promoted_n": btc["q90_tune"].get("promoted_n"),
                "best_tuned": (btc.get("oos_verdict") or {}).get("best_arm"),
                "knob_map": btc["q90_tune"].get("knob_map"),
            }

    slim_blocks: dict[str, Any] = {}
    for sym, block in blocks.items():
        slim = dict(block)
        for split in ("train", "oos"):
            slim_split = {}
            for name, row in (block.get(split) or {}).items():
                r = dict(row)
                r.pop("fills_head", None)
                if split == "train":
                    r.pop("equity_curve", None)
                    r.pop("signals", None)
                slim_split[name] = r
            slim[split] = slim_split
        # Keep compact tune meta.
        if "q90_tune" in slim and isinstance(slim["q90_tune"], dict):
            qt = dict(slim["q90_tune"])
            # Drop bulky nothing — leaderboard already compact.
            slim["q90_tune"] = qt
        slim_blocks[sym] = slim

    arm_notes = {a.name: a.note for a in candidate_arms()}
    arm_notes.update({a.name: a.note for a in arms})
    arm_papers = {a.name: a.paper for a in candidate_arms() if a.paper}
    arm_papers.update({a.name: a.paper for a in arms if a.paper})
    arms_order = [a.name for a in arms]
    # Preserve ETH arm notes/order from prior when merging (before tuned labels).
    if prior.get("arm_notes"):
        for k, v in prior["arm_notes"].items():
            arm_notes.setdefault(k, v)
    if prior.get("arm_papers"):
        for k, v in prior["arm_papers"].items():
            arm_papers.setdefault(k, v)
    # Append tuned arm names discovered in any symbol block.
    for block in blocks.values():
        for name in (block.get("oos") or {}):
            if name not in arms_order:
                arms_order.append(name)
            if not str(name).startswith("v7_q90_tuned"):
                continue
            row = (block.get("oos") or {}).get(name) or {}
            kn = row.get("liq_knobs") or {}
            arm_notes[name] = f"blunt + BTC-tuned q90 ({kn.get('label', '?')})"
            arm_papers[name] = "BTC train-selected q90 fade/cascade; OOS held out"

    if prior.get("arms_order"):
        merged_order = list(prior["arms_order"])
        for n in arms_order:
            if n not in merged_order:
                merged_order.append(n)
        arms_order = merged_order

    payload = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "elapsed_s": time.time() - t_start,
        "live_applied": live_applied,
        "live_applied_note": live_note
        or "False — research/sim only; do not apply to XBT LIVE from this run",
        "maker_fee_bps": MAKER_FEE_BPS,
        "fee_buffer_bps": FEE_BUFFER_BPS,
        "train_frac": TRAIN_FRAC,
        "primary_symbol": primary_sym,
        "model_arm": overall.get("best_arm"),
        "arm_notes": arm_notes,
        "arm_papers": arm_papers,
        "arms_order": arms_order,
        "historical_fail": list(HISTORICAL_FAIL),
        "micro_knobs": {
            "of_trade_window_s": OF_TRADE_WINDOW_S,
            "imb_skip": IMB_SKIP,
            "of_skip": OF_SKIP,
            "vol_lookback_s": VOL_LOOKBACK_S,
            "vol_ref_bps": VOL_REF_BPS,
            "as_lean_max_bps": AS_LEAN_MAX_BPS,
            "as_gamma": AS_GAMMA,
            "liq_reservation_bps": LIQ_RESERVATION_BPS,
            "sparse_filter": SPARSE_FILTER,
            "maker_fee_bps": MAKER_FEE_BPS,
            "fee_buffer_bps": FEE_BUFFER_BPS,
        },
        "overall": overall,
        "symbols": slim_blocks,
        "design": str(DESIGN_MD.relative_to(REPO)) if DESIGN_MD.exists() else "MM_MODEL_SEARCH.md",
    }
    best = overall.get("best_arm") or "blunt_live"
    payload["notebook_fills"] = {
        name: (blocks.get(primary_sym, {}).get("oos") or {}).get(name, {}).get(
            "fills_head"
        )
        for name in ("blunt_live", best)
    }
    payload["notebook_signals"] = {
        name: (blocks.get(primary_sym, {}).get("oos") or {}).get(name, {}).get(
            "signals"
        )
        for name in ("blunt_live", best)
    }

    JSON_OUT.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    write_md(payload, MD_OUT)
    plot_equity(payload, PNG_OUT)

    try:
        if DESIGN_MD.exists():
            raw = DESIGN_MD.read_bytes()
            if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
                text = raw.decode("utf-16")
            else:
                text = raw.decode("utf-8", errors="replace").replace("\x00", "")
            marker = "\n## Latest bakeoff\n"
            appendix = (
                f"{marker}\n"
                f"**{overall.get('verdict')}** — {overall.get('one_liner')}\n\n"
                f"Best arm: `{overall.get('best_arm')}`\n\n"
                f"Missing signal: `{overall.get('missing_signal')}`\n\n"
                f"- Artifacts: `{JSON_OUT.relative_to(REPO)}`, "
                f"`{MD_OUT.relative_to(REPO)}`, `{PNG_OUT.relative_to(REPO)}`\n"
                f"- LIVE applied: False (XBT untouched)\n"
            )
            if marker in text:
                text = text.split(marker)[0].rstrip() + "\n" + appendix
            else:
                text = text.rstrip() + "\n" + appendix
            DESIGN_MD.write_text(text + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"warn: could not update design note: {exc}")

    print(f"\nwrote {JSON_OUT}")
    print(f"wrote {MD_OUT}")
    print(f"wrote {PNG_OUT}")
    print(f"OVERALL {overall.get('verdict')}: {overall.get('one_liner')}")
    if overall.get("btc_verdict"):
        bv = overall["btc_verdict"]
        print(f"BTC {bv.get('verdict')}: {bv.get('one_liner')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
