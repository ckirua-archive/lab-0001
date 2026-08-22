#!/usr/bin/env python3
"""ATR / volume-node / profile-tail / Bayesian toxic overlay bake-off.

Philosophy (locked): dense lean quotes that follow mid; prefer flat; inventory
must not go toxic. Overlay on hygiene baseline ``D_dense_toxic`` (dense +
mid-follow + rule toxic withdraw). Fee-on; do NOT promote fee-negative arms
as edge — label HYGIENE-ONLY honestly.

Arms:
  A hygiene_base     — dense + mid-follow + rule toxic (prior HYGIENE-ONLY)
  B atr_adaptive     — A + ATR width / mid-follow / caution gate
  C volume_nodes     — A + HVN outer anchors; skip/widen in LVN
  D profile_tails    — A + VAH/VAL outer anchors; caution outside VA
  E bayes_toxic      — A + Beta–Binomial toxic inventory gate
  F best_combo       — A + union of single arms that beat A on hygiene
                       without deep fee blow-up (filled after pass-1)

Usage:
  cd /home/dev/dev/lab/quant/python/strategies
  PYTHONPATH=. /home/dev/.venvs/dev/bin/python \\
    kraken_mm/research/run_atr_volume_profile_bayes_sim.py
  PYTHONPATH=. ... run_atr_volume_profile_bayes_sim.py --smoke
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
RESEARCH = Path(__file__).resolve().parent
STRATEGIES = REPO.parent
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0, str(STRATEGIES))

from kraken_mm.live_equity import scale_knobs  # noqa: E402
from kraken_mm.strategy.atr_volume_profile import (  # noqa: E402
    BayesToxicConfig,
    BayesToxicGate,
    OHLCBar,
    TradePrint,
    bars_as_proxy_trades,
    build_atr_series,
    compute_volume_node_snapshot,
    decide_overlay,
    scale_offsets,
)
from kraken_mm.strategy.engine import (  # noqa: E402
    EngineConfig,
    MarketMakerEngine,
    QuoteIntent,
    QuoteLayer,
    inventory_soft_progress,
)
from kraken_mm.strategy.instruments import catalog_from_symbols  # noqa: E402
from kraken_mm.strategy.inventory_toxicity import (  # noqa: E402
    ToxicInventoryConfig,
    ToxicInventoryGate,
)

BPS = 1e-4
MAKER_FEE_BPS = 2.0
FEE_BUFFER_BPS = 3.0
SOFT_FRAC = 0.6
EARLY_SOFT = 0.5
MIN_SEP_BPS = 12.0
L0_INV_WIDEN = 8.0
EQUITY_USD = 297.0
TICK = 1.0
BASE_MID_FOLLOW_BPS = 3.0
DENSE_OFFSETS = (0.0, 8.0, 20.0, 40.0, 80.0)
WARMUP_BARS = 40

SYMBOLS = ("PF_XBTUSD", "FF_XBTUSD_260925", "FF_XBTUSD_261225")
OUT_DIR = RESEARCH / "out"
JSON_OUT = OUT_DIR / "atr_volume_profile_bayes_summary.json"
PNG_OUT = OUT_DIR / "atr_volume_profile_bayes_summary.png"
MD_OUT = RESEARCH / "ATR_VOLUME_PROFILE_BAYES.md"
SHADOW_DIR = Path.home() / ".local/share/kraken-mm/orderflow_shadow"


@dataclass(frozen=True)
class ArmSpec:
    name: str
    use_atr: bool
    use_volume_nodes: bool
    use_profile_tails: bool
    use_bayes: bool
    use_rule_toxic: bool
    note: str


def _mean(xs: list[float]) -> float | None:
    return statistics.mean(xs) if xs else None


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    ys = sorted(xs)
    pos = min(1.0, max(0.0, q)) * (len(ys) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ys[lo]
    w = pos - lo
    return ys[lo] * (1.0 - w) + ys[hi] * w


def _request_json(url: str, *, timeout: float = 45.0) -> Any:
    req = urllib.request.Request(
        url, headers={"User-Agent": "kraken-mm-atr-vol-profile/1.0"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode())


def _parse_bars(rows: Iterable[Any]) -> list[OHLCBar]:
    out: list[OHLCBar] = []
    for row in rows:
        try:
            if isinstance(row, dict):
                ts = float(row.get("time") or row.get("timestamp") or 0)
                if ts > 1e12:
                    ts /= 1000.0
                bar = OHLCBar(
                    ts=ts,
                    open=float(row.get("open") or row.get("o")),
                    high=float(row.get("high") or row.get("h")),
                    low=float(row.get("low") or row.get("l")),
                    close=float(row.get("close") or row.get("c")),
                    volume=float(row.get("volume") or row.get("v") or 0.0),
                )
            else:
                ts = float(row[0])
                if ts > 1e12:
                    ts /= 1000.0
                vol = float(row[5]) if len(row) > 5 else 0.0
                bar = OHLCBar(
                    ts=ts,
                    open=float(row[1]),
                    high=float(row[2]),
                    low=float(row[3]),
                    close=float(row[4]),
                    volume=vol,
                )
        except (IndexError, KeyError, TypeError, ValueError):
            continue
        if bar.open > 0 and bar.high >= bar.low > 0 and bar.close > 0:
            out.append(bar)
    return sorted({int(b.ts): b for b in out}.values(), key=lambda b: b.ts)


def fetch_ohlc(symbol: str, interval: int = 1) -> tuple[list[OHLCBar], str]:
    futures_symbols = [symbol]
    if symbol.startswith("PF_"):
        futures_symbols.append("PI_" + symbol[3:])
    errors: list[str] = []
    for candidate in futures_symbols:
        url = (
            "https://futures.kraken.com/api/charts/v1/trade/"
            f"{candidate}/{int(interval)}m"
        )
        try:
            payload = _request_json(url)
            rows = payload.get("candles") if isinstance(payload, dict) else None
            bars = _parse_bars(rows or [])
            if bars:
                return bars, f"kraken_futures:{candidate}"
        except (OSError, ValueError, urllib.error.URLError) as exc:
            errors.append(f"{candidate}:{exc}")
    if "XBT" in symbol or "BTC" in symbol:
        url = "https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval=1"
        payload = _request_json(url)
        result = payload.get("result") or {}
        key = next((name for name in result if name != "last"), None)
        bars = _parse_bars(result.get(key) or [])
        if bars:
            return bars, "kraken_spot:XBTUSD"
    raise RuntimeError(f"no candles for {symbol}; errors={errors}")


def fetch_trades_v3(symbol: str, max_pages: int = 120) -> list[TradePrint]:
    """Page exact public fills backward (derivatives history v3)."""
    seen: dict[str, TradePrint] = {}
    cursor: str | None = None
    stalls = 0
    for _page in range(max(1, max_pages)):
        url = (
            "https://futures.kraken.com/derivatives/api/v3/history"
            f"?symbol={symbol}"
        )
        if cursor:
            url += f"&lastTime={urllib.parse.quote(cursor)}"
        try:
            rows = (_request_json(url, timeout=30) or {}).get("history") or []
        except (OSError, ValueError, urllib.error.URLError):
            break
        if not rows:
            break
        added = 0
        for row in rows:
            try:
                uid = str(
                    row.get("uid")
                    or f"{row.get('time')}-{row.get('price')}-{row.get('size')}"
                )
                # ISO timestamp
                t_raw = str(row["time"])
                if t_raw.endswith("Z"):
                    t_raw = t_raw[:-1] + "+00:00"
                # Prefer epoch if present else parse via time module loosely
                from datetime import datetime

                ts = datetime.fromisoformat(t_raw).timestamp()
                tr = TradePrint(
                    ts=ts,
                    price=float(row["price"]),
                    size=abs(float(row["size"])),
                    side=str(row.get("side") or "").lower(),
                )
            except (KeyError, TypeError, ValueError):
                continue
            if uid not in seen:
                seen[uid] = tr
                added += 1
        next_cursor = str(rows[0]["time"])
        stalls = stalls + 1 if added == 0 or next_cursor == cursor else 0
        cursor = next_cursor
        if stalls >= 2:
            break
        time.sleep(0.02)
    return sorted(seen.values(), key=lambda t: (t.ts, t.price))


def load_shadow_trades(symbol: str = "PF_XBTUSD") -> list[TradePrint]:
    path = SHADOW_DIR / "orderflow_shadow.jsonl"
    if not path.is_file():
        return []
    out: list[TradePrint] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("symbol") != symbol:
                continue
            for tr in row.get("trades") or []:
                try:
                    if isinstance(tr, (list, tuple)) and len(tr) >= 3:
                        ts = float(tr[0])
                        price = float(tr[1])
                        size = abs(float(tr[2]))
                        side = str(tr[3] if len(tr) > 3 else "").lower()
                    elif isinstance(tr, dict):
                        ts = float(tr.get("ts") or tr.get("time") or row.get("ts") or 0)
                        price = float(tr["price"])
                        size = abs(float(tr.get("size") or tr.get("qty") or 0))
                        side = str(tr.get("side") or "").lower()
                    else:
                        continue
                    if ts > 1e12:
                        ts /= 1000.0
                    out.append(TradePrint(ts=ts, price=price, size=size, side=side))
                except (KeyError, TypeError, ValueError, IndexError):
                    continue
    return sorted({(t.ts, t.price, t.size, t.side): t for t in out}.values(), key=lambda t: t.ts)


def merge_trades(*groups: list[TradePrint]) -> list[TradePrint]:
    seen: dict[tuple, TradePrint] = {}
    for g in groups:
        for t in g:
            if t.size <= 0 or t.price <= 0:
                continue
            key = (round(t.ts, 3), round(t.price, 4), round(t.size, 8), t.side)
            seen[key] = t
    return sorted(seen.values(), key=lambda t: t.ts)


def arm_specs_pass1() -> list[ArmSpec]:
    return [
        ArmSpec(
            name="A_hygiene_base",
            use_atr=False,
            use_volume_nodes=False,
            use_profile_tails=False,
            use_bayes=False,
            use_rule_toxic=True,
            note="dense + mid-follow + rule toxic (hygiene baseline)",
        ),
        ArmSpec(
            name="B_atr_adaptive",
            use_atr=True,
            use_volume_nodes=False,
            use_profile_tails=False,
            use_bayes=False,
            use_rule_toxic=True,
            note="A + ATR width / mid-follow / caution",
        ),
        ArmSpec(
            name="C_volume_nodes",
            use_atr=False,
            use_volume_nodes=True,
            use_profile_tails=False,
            use_bayes=False,
            use_rule_toxic=True,
            note="A + HVN outer anchors; LVN skip",
        ),
        ArmSpec(
            name="D_profile_tails",
            use_atr=False,
            use_volume_nodes=False,
            use_profile_tails=True,
            use_bayes=False,
            use_rule_toxic=True,
            note="A + VAH/VAL outer anchors",
        ),
        ArmSpec(
            name="E_bayes_toxic",
            use_atr=False,
            use_volume_nodes=False,
            use_profile_tails=False,
            use_bayes=True,
            use_rule_toxic=True,
            note="A + Beta-Binomial toxic gate",
        ),
    ]


def engine_for(
    *,
    hard: float,
    soft: float,
    max_pos: float,
    clip: float,
    offsets: tuple[float, ...],
    toxic_flag: bool,
) -> MarketMakerEngine:
    cfg = EngineConfig(
        quote_model="join_as",
        max_layers=5,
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
        layer_offset_bps=offsets,
        min_layer_sep_bps=MIN_SEP_BPS,
        l0_inv_widen_bps=L0_INV_WIDEN,
        early_soft_frac=EARLY_SOFT,
        max_same_side_non_ro=5,
        inv_outer_first=True,
        toxic_inv_withdraw=toxic_flag,
        strict_flat_early_soft=False,
    )
    return MarketMakerEngine(cfg)


def run_window(
    arm: ArmSpec,
    bars_by: dict[str, list[OHLCBar]],
    symbols: tuple[str, ...],
    trades: list[TradePrint],
    atr_by_sym: dict[str, list[Any]],
    *,
    hard: float,
    soft: float,
    max_pos: float,
    clip: float,
    fee_bps: float = MAKER_FEE_BPS,
    feature_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    specs = {s.symbol: s for s in catalog_from_symbols(list(symbols))}
    pf = symbols[0]
    pf_bars = bars_by.get(pf) or []
    if len(pf_bars) < WARMUP_BARS + 20:
        return {"arm": arm.name, "status": "blocked", "blocker": "short_tape"}

    pos = {n: 0.0 for n in symbols}
    cash = 0.0
    fills: list[dict[str, Any]] = []
    markouts_5s: list[float] = []
    markouts_60s: list[float] = []
    hard_events = 0
    band_ok = band_soft = band_hard = 0
    bars_flat = 0
    bars_total = 0
    requotes = 0
    mid_follow_churn = 0
    toxic_fill_n = 0
    max_abs_net = 0.0
    equity_path: list[float] = []
    fee_rate = float(fee_bps) * BPS
    fee_paid = 0.0
    atr_caution_n = 0
    bayes_trigger_n = 0
    outer_anchor_n = 0
    coverage_quotes = 0

    tox = ToxicInventoryGate(
        ToxicInventoryConfig(
            enabled=arm.use_rule_toxic,
            adverse_markout_bps=2.0,
            flow_imbalance=0.70,
            soft_pressure_frac=EARLY_SOFT,
            cooldown=5,
        )
    )
    bayes = BayesToxicGate(
        BayesToxicConfig(
            enabled=arm.use_bayes,
            alpha0=2.0,
            beta0=8.0,
            threshold=0.55,
            min_obs=12,
            soft_pressure_frac=EARLY_SOFT,
            cooldown=5,
        )
    )

    sticky: list[QuoteLayer] = []
    sticky_mid: float | None = None
    sticky_follow_bps = BASE_MID_FOLLOW_BPS

    idx = {n: {int(b.ts): b for b in (bars_by.get(n) or [])} for n in symbols}
    sorted_ts = {n: sorted(idx[n]) for n in symbols}
    # Pre-merge bar-proxy trades for sparse tick windows (causal: bar.ts only).
    proxy = bars_as_proxy_trades(pf_bars)
    all_prints = merge_trades(trades, proxy)

    def asof_bar(name: str, ts: float) -> OHLCBar | None:
        times = sorted_ts.get(name) or []
        if not times:
            return None
        key = int(ts)
        if key in idx[name]:
            return idx[name][key]
        lo, hi = 0, len(times) - 1
        best = None
        while lo <= hi:
            mid_i = (lo + hi) // 2
            if times[mid_i] <= key:
                best = times[mid_i]
                lo = mid_i + 1
            else:
                hi = mid_i - 1
        return idx[name][best] if best is not None else None

    def net_delta() -> float:
        return float(sum(pos.values()))

    def mark_eq(mids: dict[str, float]) -> float:
        return cash + sum(pos[n] * mids.get(n, 0.0) for n in symbols)

    prev_mid: float | None = None
    atr_series = atr_by_sym.get(pf) or [None] * len(pf_bars)

    for i in range(WARMUP_BARS, len(pf_bars) - 1):
        bar = pf_bars[i]
        mid = float(bar.close)
        if mid <= 0:
            continue
        atr = atr_series[i] if i < len(atr_series) else None
        nodes = compute_volume_node_snapshot(
            all_prints,
            mid=mid,
            asof_ts=float(bar.ts),
            lookback_s=240 * 60.0,
            tick_size=TICK,
            min_trades=30,
        )
        decision = decide_overlay(
            atr=atr,
            nodes=nodes,
            bayes=bayes,
            base_mid_follow_bps=BASE_MID_FOLLOW_BPS,
            use_atr=arm.use_atr,
            use_volume_nodes=arm.use_volume_nodes,
            use_profile_tails=arm.use_profile_tails,
            use_bayes=arm.use_bayes,
            tick_size=TICK,
        )
        follow_bps = (
            decision.mid_follow_bps if arm.use_atr else BASE_MID_FOLLOW_BPS
        )
        if (arm.use_volume_nodes or arm.use_profile_tails) and decision.skip_outers_lvn:
            # Air-pocket / outside-VA: quote L0 join only (no outers into thin air).
            offsets: tuple[float, ...] = ()
        elif arm.use_atr:
            offsets = scale_offsets(DENSE_OFFSETS, decision.width_mult)
        else:
            offsets = DENSE_OFFSETS

        mids: dict[str, float] = {pf: mid}
        for n in symbols[1:]:
            ob = asof_bar(n, bar.ts)
            if ob is not None:
                mids[n] = float(ob.close)

        net = net_delta()
        max_abs_net = max(max_abs_net, abs(net))
        bars_total += 1
        if abs(net) < 1e-12:
            bars_flat += 1
        equity_coin = (EQUITY_USD / mid) if mid > 0 else None
        inv_prog = inventory_soft_progress(net, soft)
        ret_bps = 0.0
        if prev_mid and prev_mid > 0:
            ret_bps = (mid - prev_mid) / prev_mid * 1e4
        tox.on_bar(ret_bps=ret_bps, inv_prog=inv_prog)

        atr_regime = atr.regime if atr is not None else "mid"
        ofi_sign = 0
        bucket = bayes.bucket_key(
            atr_regime=atr_regime,
            in_lvn=bool(nodes.in_lvn),
            in_value_area=bool(nodes.in_value_area),
            dist_poc_bps=float(nodes.dist_poc_bps),
            ofi_sign=ofi_sign,
        )
        bayes.on_bar(
            bucket=bucket,
            inv_prog=inv_prog,
            force_rule_toxic=False,
        )
        if decision.caution:
            atr_caution_n += 1

        toxic_active = bool(tox.active) or bool(decision.toxic_withdraw)
        if bayes.active:
            bayes_trigger_n += 1

        need_requote = True
        if sticky_mid is not None:
            drift = abs(mid - sticky_mid) / sticky_mid * 1e4
            need_requote = drift >= follow_bps or not sticky
            if need_requote and sticky:
                mid_follow_churn += 1

        eng = engine_for(
            hard=hard,
            soft=soft,
            max_pos=max_pos,
            clip=clip,
            offsets=offsets,
            toxic_flag=arm.use_rule_toxic or arm.use_bayes or arm.use_atr,
        )

        intents: list[tuple[str, float, QuoteIntent]] = []
        if need_requote:
            sticky = []
            for n, m in mids.items():
                meta = specs.get(n)
                if meta is None:
                    continue
                half = max(TICK, m * 2e-4)
                stink_bid = stink_ask = None
                if (
                    n == pf
                    and (arm.use_volume_nodes or arm.use_profile_tails)
                    and not decision.skip_outers_lvn
                ):
                    stink_bid = decision.outer_bid_px
                    stink_ask = decision.outer_ask_px
                    if stink_bid or stink_ask:
                        outer_anchor_n += 1
                intent = eng.compute_quotes(
                    meta,
                    bid=m - half,
                    ask=m + half,
                    spot=m,
                    position_size=pos[n],
                    n_instruments=len(mids),
                    portfolio_net_delta=net,
                    equity_coin=equity_coin,
                    stink_bid_px=stink_bid,
                    stink_ask_px=stink_ask,
                    toxic_active=toxic_active,
                )
                intents.append((n, m, intent))
                requotes += 1
                coverage_quotes += 1
                if intent.band == "ok":
                    band_ok += 1
                elif intent.band == "soft":
                    band_soft += 1
                elif intent.band == "hard":
                    band_hard += 1
                    hard_events += 1
                if n == pf and not intent.no_trade:
                    sticky = list(intent.bids) + list(intent.asks)
                    sticky_mid = mid
                    sticky_follow_bps = follow_bps
        else:
            for n, m in mids.items():
                meta = specs.get(n)
                if meta is None:
                    continue
                half = max(TICK, m * 2e-4)
                intent = eng.compute_quotes(
                    meta,
                    bid=m - half,
                    ask=m + half,
                    spot=m,
                    position_size=pos[n],
                    n_instruments=len(mids),
                    portfolio_net_delta=net,
                    equity_coin=equity_coin,
                    toxic_active=toxic_active,
                )
                if intent.band == "ok":
                    band_ok += 1
                elif intent.band == "soft":
                    band_soft += 1
                elif intent.band == "hard":
                    band_hard += 1
                    hard_events += 1
            syn = QuoteIntent(symbol=pf)
            syn.bids = [ly for ly in sticky if ly.side == "buy"]
            syn.asks = [ly for ly in sticky if ly.side == "sell"]
            intents.append((pf, mid, syn))
            _ = sticky_follow_bps

        nxt = pf_bars[i + 1]
        for n, m, intent in intents:
            if getattr(intent, "no_trade", False) or getattr(
                intent, "flatten_required", False
            ):
                continue
            if n != pf:
                continue
            j5 = min(i + 1 + 5, len(pf_bars) - 1)
            j60 = min(i + 1 + 60, len(pf_bars) - 1)
            m5 = pf_bars[j5].close
            m60 = pf_bars[j60].close
            filled_layers: list[QuoteLayer] = []
            for ly in sorted(intent.bids, key=lambda x: -x.price):
                if nxt.low <= ly.price:
                    notional = ly.size * ly.price
                    fee = notional * fee_rate
                    fee_paid += fee
                    cash -= notional + fee
                    pos[n] += ly.size
                    mo5 = (m5 - ly.price) / ly.price * 1e4
                    mo60 = (m60 - ly.price) / ly.price * 1e4
                    fills.append(
                        {
                            "ts": nxt.ts,
                            "side": "buy",
                            "px": ly.price,
                            "sz": ly.size,
                            "layer": ly.layer,
                        }
                    )
                    markouts_5s.append(mo5)
                    markouts_60s.append(mo60)
                    adverse = mo5 < 0
                    if adverse:
                        toxic_fill_n += 1
                    tox.on_fill(side="buy", notional=notional, markout_bps=mo5)
                    bayes.on_outcome(bucket, adverse=adverse)
                    filled_layers.append(ly)
                    if feature_rows is not None and arm.name == "A_hygiene_base":
                        feature_rows.append(
                            {
                                "ts": bar.ts,
                                "adverse": int(adverse),
                                "mo5": mo5,
                                "atr_bps": atr.atr_bps if atr else None,
                                "atr_z": atr.atr_z if atr else None,
                                "atr_regime": atr_regime,
                                "park_bps": atr.parkinson_bps if atr else None,
                                "yz_bps": atr.yang_zhang_bps if atr else None,
                                "dist_poc_bps": nodes.dist_poc_bps,
                                "dist_vah_bps": nodes.dist_vah_bps,
                                "dist_val_bps": nodes.dist_val_bps,
                                "in_lvn": int(nodes.in_lvn),
                                "in_va": int(nodes.in_value_area),
                                "vol_pct_mid": nodes.volume_percentile_at_mid,
                                "inv_prog": inv_prog,
                                "side": 1,
                            }
                        )
            for ly in sorted(intent.asks, key=lambda x: x.price):
                if nxt.high >= ly.price:
                    notional = ly.size * ly.price
                    fee = notional * fee_rate
                    fee_paid += fee
                    cash += notional - fee
                    pos[n] -= ly.size
                    mo5 = (ly.price - m5) / ly.price * 1e4
                    mo60 = (ly.price - m60) / ly.price * 1e4
                    fills.append(
                        {
                            "ts": nxt.ts,
                            "side": "sell",
                            "px": ly.price,
                            "sz": ly.size,
                            "layer": ly.layer,
                        }
                    )
                    markouts_5s.append(mo5)
                    markouts_60s.append(mo60)
                    adverse = mo5 < 0
                    if adverse:
                        toxic_fill_n += 1
                    tox.on_fill(side="sell", notional=notional, markout_bps=mo5)
                    bayes.on_outcome(bucket, adverse=adverse)
                    filled_layers.append(ly)
                    if feature_rows is not None and arm.name == "A_hygiene_base":
                        feature_rows.append(
                            {
                                "ts": bar.ts,
                                "adverse": int(adverse),
                                "mo5": mo5,
                                "atr_bps": atr.atr_bps if atr else None,
                                "atr_z": atr.atr_z if atr else None,
                                "atr_regime": atr_regime,
                                "park_bps": atr.parkinson_bps if atr else None,
                                "yz_bps": atr.yang_zhang_bps if atr else None,
                                "dist_poc_bps": nodes.dist_poc_bps,
                                "dist_vah_bps": nodes.dist_vah_bps,
                                "dist_val_bps": nodes.dist_val_bps,
                                "in_lvn": int(nodes.in_lvn),
                                "in_va": int(nodes.in_value_area),
                                "vol_pct_mid": nodes.volume_percentile_at_mid,
                                "inv_prog": inv_prog,
                                "side": -1,
                            }
                        )
            if filled_layers and sticky:
                rem = []
                for ly in sticky:
                    if any(
                        f.side == ly.side
                        and abs(f.price - ly.price) < 1e-9
                        and abs(f.size - ly.size) < 1e-12
                        and f.layer == ly.layer
                        for f in filled_layers
                    ):
                        continue
                    rem.append(ly)
                sticky = rem

        equity_path.append(mark_eq(mids))
        prev_mid = mid

    final_mids = {pf: float(pf_bars[-1].close)}
    for n in symbols[1:]:
        if bars_by.get(n):
            final_mids[n] = float(bars_by[n][-1].close)
    fee_adj_eq = mark_eq(final_mids)
    n_bars = max(1, bars_total)
    time_in_band = band_ok / max(1, band_ok + band_soft + band_hard)
    n_fills = len(fills)
    return {
        "arm": arm.name,
        "status": "ok",
        "note": arm.note,
        "n_bars": n_bars,
        "n_fills": n_fills,
        "fee_adj_equity": fee_adj_eq,
        "fee_paid": fee_paid,
        "max_abs_net": max_abs_net,
        "hard_events": hard_events,
        "time_in_band_ok": time_in_band,
        "time_flat": bars_flat / n_bars,
        "toxic_fill_rate": (toxic_fill_n / n_fills) if n_fills else 0.0,
        "toxic_triggers": tox.triggers,
        "bayes_triggers": bayes.triggers,
        "atr_caution_n": atr_caution_n,
        "outer_anchor_n": outer_anchor_n,
        "requotes": requotes,
        "mid_follow_churn": mid_follow_churn,
        "coverage": coverage_quotes / n_bars,
        "band_counts": {"ok": band_ok, "soft": band_soft, "hard": band_hard},
        "markout_5s_mean": _mean(markouts_5s),
        "markout_5s_p50": _pct(markouts_5s, 0.5),
        "markout_60s_mean": _mean(markouts_60s),
        "markout_60s_p50": _pct(markouts_60s, 0.5),
        "equity_end": equity_path[-1] if equity_path else fee_adj_eq,
        "equity_min": min(equity_path) if equity_path else fee_adj_eq,
        "flags": {
            "atr": arm.use_atr,
            "volume_nodes": arm.use_volume_nodes,
            "profile_tails": arm.use_profile_tails,
            "bayes": arm.use_bayes,
            "rule_toxic": arm.use_rule_toxic,
        },
    }


def split_windows(bars: list[OHLCBar], n_windows: int) -> list[list[OHLCBar]]:
    if n_windows <= 1 or len(bars) < 80:
        return [bars]
    chunk = len(bars) // n_windows
    out = []
    for w in range(n_windows):
        start = w * chunk
        end = (w + 1) * chunk if w < n_windows - 1 else len(bars)
        if end - start >= WARMUP_BARS + 30:
            out.append(bars[start:end])
    return out or [bars]


def rank_features(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Walk-forward-ish ranking: point-biserial / |corr| of feature vs adverse."""
    if len(rows) < 40:
        return []
    y = [float(r["adverse"]) for r in rows]
    y_mean = statistics.mean(y)
    y_var = statistics.pstdev(y) or 1e-9
    keys = [
        "atr_bps",
        "atr_z",
        "park_bps",
        "yz_bps",
        "dist_poc_bps",
        "dist_vah_bps",
        "dist_val_bps",
        "in_lvn",
        "in_va",
        "vol_pct_mid",
        "inv_prog",
        # mo5 excluded: tautological with adverse label (adverse := mo5 < 0)
    ]
    ranked: list[dict[str, Any]] = []
    # Simple 2-fold: first half fit sign, second half score |corr|
    mid = len(rows) // 2
    for k in keys:
        xs_all = []
        ys_all = []
        for r in rows:
            v = r.get(k)
            if v is None:
                continue
            try:
                xs_all.append(float(v))
                ys_all.append(float(r["adverse"]))
            except (TypeError, ValueError):
                continue
        if len(xs_all) < 30:
            continue
        # Holdout corr on second half
        xs_h = []
        ys_h = []
        for r in rows[mid:]:
            v = r.get(k)
            if v is None:
                continue
            xs_h.append(float(v))
            ys_h.append(float(r["adverse"]))
        if len(xs_h) < 15:
            xs_h, ys_h = xs_all, ys_all
        x_mean = statistics.mean(xs_h)
        x_std = statistics.pstdev(xs_h) or 1e-9
        y_mean_h = statistics.mean(ys_h)
        y_std = statistics.pstdev(ys_h) or 1e-9
        cov = sum((a - x_mean) * (b - y_mean_h) for a, b in zip(xs_h, ys_h)) / len(xs_h)
        corr = cov / (x_std * y_std)
        # Train fold mean difference for sign stability
        xs_tr = [float(r[k]) for r in rows[:mid] if r.get(k) is not None]
        ys_tr = [float(r["adverse"]) for r in rows[:mid] if r.get(k) is not None]
        pos = [x for x, yy in zip(xs_tr, ys_tr) if yy > 0.5]
        neg = [x for x, yy in zip(xs_tr, ys_tr) if yy <= 0.5]
        delta = (statistics.mean(pos) if pos else 0) - (statistics.mean(neg) if neg else 0)
        ranked.append(
            {
                "feature": k,
                "holdout_corr_adverse": corr,
                "abs_corr": abs(corr),
                "train_mean_diff_adverse_minus_ok": delta,
                "n": len(xs_all),
                "note": (
                    "higher→more toxic"
                    if corr > 0
                    else "higher→less toxic" if corr < 0 else "flat"
                ),
            }
        )
    ranked.sort(key=lambda r: r["abs_corr"], reverse=True)
    # silence unused
    _ = (y_mean, y_var)
    return ranked


def hygiene_key(s: dict[str, Any]) -> tuple:
    return (
        float(s.get("time_flat_mean") or 0.0),
        -float(s.get("max_abs_net_mean") or 1e9),
        -float(s.get("toxic_fill_rate_mean") or 1.0),
        -float(s.get("hard_events_sum") or 0),
        float(s.get("markout_5s_mean") or -1e9),
        float(s.get("fee_adj_equity_mean") or -1e9),
    )


def aggregate_arms(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("status") != "ok":
            continue
        by.setdefault(r["arm"], []).append(r)

    def agg(arm: str, xs: list[dict]) -> dict[str, Any]:
        return {
            "arm": arm,
            "fee_adj_equity_mean": _mean([float(x["fee_adj_equity"]) for x in xs]),
            "markout_5s_mean": _mean(
                [
                    float(x["markout_5s_mean"])
                    for x in xs
                    if x.get("markout_5s_mean") is not None
                ]
            ),
            "markout_60s_mean": _mean(
                [
                    float(x["markout_60s_mean"])
                    for x in xs
                    if x.get("markout_60s_mean") is not None
                ]
            ),
            "n_fills_mean": _mean([float(x["n_fills"]) for x in xs]),
            "max_abs_net_mean": _mean([float(x["max_abs_net"]) for x in xs]),
            "hard_events_sum": sum(int(x["hard_events"]) for x in xs),
            "time_in_band_ok_mean": _mean([float(x["time_in_band_ok"]) for x in xs]),
            "time_flat_mean": _mean([float(x["time_flat"]) for x in xs]),
            "toxic_fill_rate_mean": _mean([float(x["toxic_fill_rate"]) for x in xs]),
            "requotes_mean": _mean([float(x["requotes"]) for x in xs]),
            "mid_follow_churn_mean": _mean([float(x["mid_follow_churn"]) for x in xs]),
            "fee_paid_mean": _mean([float(x["fee_paid"]) for x in xs]),
            "coverage_mean": _mean([float(x.get("coverage") or 0) for x in xs]),
            "bayes_triggers_sum": sum(int(x.get("bayes_triggers") or 0) for x in xs),
            "atr_caution_sum": sum(int(x.get("atr_caution_n") or 0) for x in xs),
            "outer_anchor_sum": sum(int(x.get("outer_anchor_n") or 0) for x in xs),
            "note": xs[0].get("note"),
        }

    return {a: agg(a, xs) for a, xs in by.items()}


def pick_improvers(summary: dict[str, dict[str, Any]]) -> list[str]:
    base = summary.get("A_hygiene_base")
    if base is None:
        return []
    out = []
    for name in ("B_atr_adaptive", "C_volume_nodes", "D_profile_tails", "E_bayes_toxic"):
        s = summary.get(name)
        if s is None:
            continue
        d_flat = float(s["time_flat_mean"] or 0) - float(base["time_flat_mean"] or 0)
        d_net = float(base["max_abs_net_mean"] or 0) - float(s["max_abs_net_mean"] or 0)
        d_tox = float(base["toxic_fill_rate_mean"] or 0) - float(
            s["toxic_fill_rate_mean"] or 0
        )
        d_eq = float(s["fee_adj_equity_mean"] or 0) - float(
            base["fee_adj_equity_mean"] or 0
        )
        hard_ok = int(s["hard_events_sum"]) <= int(base["hard_events_sum"]) + 1
        hygiene_up = (d_flat > 0.01 or d_net > 1e-5 or d_tox > 0.01) and hard_ok
        fee_not_deep = d_eq > -0.5
        if hygiene_up and fee_not_deep:
            out.append(name)
    return out


def verdict_for(summary: dict[str, dict[str, Any]]) -> dict[str, Any]:
    base = summary.get("A_hygiene_base")
    if base is None:
        return {"verdict": "FAIL", "winner": None, "reason": "missing baseline", "label": None}
    ranked = sorted(summary.values(), key=hygiene_key, reverse=True)
    winner = ranked[0]["arm"]
    w = summary[winner]
    kills: list[str] = []
    for arm, s in summary.items():
        if arm == "A_hygiene_base":
            continue
        if (s["hard_events_sum"] or 0) > (base["hard_events_sum"] or 0) + 2:
            kills.append(f"{arm}:hard_worse")
        if (s["max_abs_net_mean"] or 0) > (base["max_abs_net_mean"] or 0) * 1.5 + 1e-9:
            kills.append(f"{arm}:net_blowup")

    hygiene_edge = (
        float(w["time_flat_mean"] or 0) - float(base["time_flat_mean"] or 0),
        float(base["max_abs_net_mean"] or 0) - float(w["max_abs_net_mean"] or 0),
        float(base["toxic_fill_rate_mean"] or 0) - float(w["toxic_fill_rate_mean"] or 0),
    )
    eq = float(w["fee_adj_equity_mean"] or 0.0)
    base_eq = float(base["fee_adj_equity_mean"] or 0.0)
    hard_ok = int(w["hard_events_sum"]) <= int(base["hard_events_sum"]) + 1
    hygiene_better = (
        hygiene_edge[0] > 0.015
        or hygiene_edge[1] > 1e-5
        or hygiene_edge[2] > 0.015
    ) and hard_ok and winner != "A_hygiene_base"

    if winner == "A_hygiene_base":
        # Check if any overlay improves vs A even if A ranks first on composite
        improvers = pick_improvers(summary)
        if not improvers:
            return {
                "verdict": "FAIL",
                "winner": winner,
                "reason": "no overlay beats hygiene baseline on inventory metrics",
                "label": None,
                "kills": kills,
                "hygiene_edge_vs_base": {
                    "d_time_flat": 0.0,
                    "d_max_abs_net": 0.0,
                    "d_toxic_fill_rate": 0.0,
                },
                "arms": summary,
            }

    if eq >= 0.0 and hygiene_better:
        verdict, label = "PASS", "EDGE_OR_HYGIENE"
        reason = (
            f"{winner} non-negative fee-adj ({eq:.4f}) with hygiene edge vs "
            f"base (d_flat={hygiene_edge[0]:+.3f} d_net={hygiene_edge[1]:+.6g} "
            f"d_tox={hygiene_edge[2]:+.3f})"
        )
    elif hygiene_better and eq > base_eq - 0.5:
        verdict, label = "HYGIENE-ONLY", "HYGIENE-ONLY"
        reason = (
            f"{winner} improves inventory hygiene vs A_hygiene_base but fee-adj "
            f"still {eq:.4f} (baseline {base_eq:.4f}) — NOT edge; do not promote as P&L"
        )
    elif hygiene_better:
        verdict, label = "FAIL", None
        reason = (
            f"{winner} hygiene better but fee-adj deeply worse "
            f"({eq:.4f} vs {base_eq:.4f})"
        )
    else:
        verdict, label = "FAIL", None
        reason = (
            f"winner={winner} eq={eq:.4f} hygiene_better={hygiene_better} — insufficient"
        )

    return {
        "verdict": verdict,
        "winner": winner,
        "reason": reason,
        "label": label,
        "kills": kills,
        "hygiene_edge_vs_base": {
            "d_time_flat": hygiene_edge[0],
            "d_max_abs_net": hygiene_edge[1],
            "d_toxic_fill_rate": hygiene_edge[2],
        },
        "arms": summary,
    }


def plot_summary(agg_rows: list[dict[str, Any]], path: Path) -> None:
    if not agg_rows:
        return
    names = [r["arm"] for r in agg_rows]
    flats = [float(r.get("time_flat_mean") or 0.0) for r in agg_rows]
    nets = [float(r.get("max_abs_net_mean") or 0.0) for r in agg_rows]
    tox = [float(r.get("toxic_fill_rate_mean") or 0.0) for r in agg_rows]
    eqs = [float(r.get("fee_adj_equity_mean") or 0.0) for r in agg_rows]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    axes[0].bar(names, flats, color="#2f4b7c")
    axes[0].set_title("Time flat")
    axes[1].bar(names, nets, color="#a05195")
    axes[1].set_title("max|net|")
    axes[2].bar(names, tox, color="#c45c26")
    axes[2].set_title("Toxic fill%")
    axes[3].bar(names, eqs, color="#00897b")
    axes[3].set_title("Fee-adj equity (secondary)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=40)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_md(
    path: Path,
    *,
    verdict: dict[str, Any],
    sizing: dict[str, Any],
    sources: dict[str, str],
    feature_rank: list[dict[str, Any]],
    promote: dict[str, Any],
    paper_map: list[str],
    combo_parts: list[str],
) -> None:
    arms = verdict.get("arms") or {}
    label = verdict.get("label") or verdict.get("verdict")
    lines = [
        "# ATR / volume-profile / Bayesian toxic overlay",
        "",
        f"**Verdict: {verdict.get('verdict')}** — winner=`{verdict.get('winner')}`"
        + (f" — label=`{label}`" if label else ""),
        "",
        verdict.get("reason") or "",
        "",
        "## Philosophy",
        "",
        "Lots of small quotes that follow mid; no need to be in a trade; "
        "inventory must not go toxic. Overlay on hygiene `D_dense_toxic` baseline. "
        "Fee-negative arms are **not** edge — label HYGIENE-ONLY honestly.",
        "",
        "## Sizing freeze",
        "",
        f"- Equity reference: `${sizing['equity_usd']:.2f}`",
        f"- Lean clip: `{sizing['lean_clip']}` hard=`{sizing['hard']}` "
        f"soft=`{sizing['soft']:.6g}` pos=`{sizing['max_pos']}`",
        f"- early_soft_frac=`{EARLY_SOFT}` base_mid_follow_bps=`{BASE_MID_FOLLOW_BPS}`",
        "",
        "## Data",
        "",
    ]
    for sym, src in sources.items():
        lines.append(f"- `{sym}`: {src}")
    lines.extend(
        [
            "",
            "## Feature ranking (holdout |corr| vs adverse 5s markout)",
            "",
            "| Rank | Feature | |corr| | corr | train Δ | n | note |",
            "|-----:|---------|-------:|-----:|-------:|--:|------|",
        ]
    )
    for i, fr in enumerate(feature_rank[:12], 1):
        lines.append(
            "| {i} | `{f}` | {a:.3f} | {c:+.3f} | {d:+.3f} | {n} | {note} |".format(
                i=i,
                f=fr["feature"],
                a=fr["abs_corr"],
                c=fr["holdout_corr_adverse"],
                d=fr["train_mean_diff_adverse_minus_ok"],
                n=fr["n"],
                note=fr["note"],
            )
        )
    if not feature_rank:
        lines.append("| — | insufficient fills | — | — | — | — | — |")
    lines.extend(
        [
            "",
            "## Arm table (mean across windows) — hygiene primary",
            "",
            "| Arm | Time flat | max\\|net\\| | Toxic fill% | MO 5s | Coverage | Fee-adj eq | Hard |",
            "|-----|----------:|-----------:|------------:|------:|---------:|-----------:|-----:|",
        ]
    )
    for name, s in arms.items():
        lines.append(
            "| {arm} | {tf:.2%} | {mx:.6g} | {tox:.1%} | {m5} | {cov:.2f} | {eq:.4f} | {hd} |".format(
                arm=name,
                tf=float(s.get("time_flat_mean") or 0.0),
                mx=float(s.get("max_abs_net_mean") or 0.0),
                tox=float(s.get("toxic_fill_rate_mean") or 0.0),
                m5=(
                    "—"
                    if s.get("markout_5s_mean") is None
                    else f"{s['markout_5s_mean']:.2f}"
                ),
                cov=float(s.get("coverage_mean") or 0.0),
                eq=float(s.get("fee_adj_equity_mean") or 0.0),
                hd=int(s.get("hard_events_sum") or 0),
            )
        )
    lines.extend(
        [
            "",
            "## What improves what",
            "",
        ]
    )
    base = arms.get("A_hygiene_base") or {}
    for name, s in arms.items():
        if name == "A_hygiene_base":
            continue
        d_flat = float(s.get("time_flat_mean") or 0) - float(base.get("time_flat_mean") or 0)
        d_net = float(base.get("max_abs_net_mean") or 0) - float(
            s.get("max_abs_net_mean") or 0
        )
        d_tox = float(base.get("toxic_fill_rate_mean") or 0) - float(
            s.get("toxic_fill_rate_mean") or 0
        )
        d_eq = float(s.get("fee_adj_equity_mean") or 0) - float(
            base.get("fee_adj_equity_mean") or 0
        )
        lines.append(
            f"- **{name}**: Δflat={d_flat:+.3%} Δmax|net|={d_net:+.6g} "
            f"Δtox={d_tox:+.3%} Δfee_eq={d_eq:+.4f} — {s.get('note')}"
        )
    if combo_parts:
        lines.append(f"- **F_best_combo** parts: {', '.join(combo_parts)}")
    lines.extend(
        [
            "",
            "## Kill / caution flags",
            "",
        ]
    )
    kills = verdict.get("kills") or []
    if kills:
        for k in kills:
            lines.append(f"- `{k}`")
    else:
        lines.append("- none")
    lines.extend(
        [
            "",
            "## Auto-research MM papers overlap (do not re-fail known losers)",
            "",
        ]
    )
    for p in paper_map:
        lines.append(f"- {p}")
    lines.extend(
        [
            "",
            "## Promote recommendation",
            "",
            f"- Verdict: **{verdict.get('verdict')}**",
            f"- {promote.get('summary', '')}",
            "",
            "### Documented knobs (default OFF — do not apply to LIVE)",
            "",
            "```",
        ]
    )
    for k, v in (promote.get("env") or {}).items():
        lines.append(f"{k}={v}")
    lines.extend(
        [
            "```",
            "",
            f"- LIVE drop-in changed: **{promote.get('live_drop_in_changed', False)}**",
            f"- Paper soak: **{promote.get('paper_soak', 'OFF')}**",
            "",
            "## Artifacts",
            "",
            f"- `{JSON_OUT.relative_to(REPO)}`",
            f"- `{PNG_OUT.relative_to(REPO)}`",
            f"- `notebooks/kraken_atr_volume_profile_bayes.ipynb`",
            "",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


PAPER_MAP = [
    "**MLOFI / Cont–Kolm OF** (`Market_Impact_…_MLOFI`): overlaps Bayesian bucket "
    "`ofi_sign` slot + orderflow shadow features — keep as toxicity feature, "
    "**not** placement (OB1b FAIL). This battery does not re-run MLOFI placement.",
    "**Aït-Sahalia inventory withdraw**: same spirit as rule/Bayes toxic gate + "
    "ATR caution — already covered by hygiene `TOXIC_INV_WITHDRAW`; Bayes is the "
    "soft probabilistic sibling.",
    "**Volume clock (Easley)**: VBP / HVN lookbacks are chrono-rolling here; equal-volume "
    "clock is a future tweak, not required to kill vibes on this tape.",
    "**Liquidity stink HVN/gap** (`KRAKEN_LIQUIDITY_STINK.md`): CONDITIONAL / sparse "
    "fills — volume-node + profile-tail arms reuse that geometry on the lean grid; "
    "do not claim new edge from the old sparse wick PASS.",
    "**RV widen / OB1b / naked POC / Cartea OLS**: known losers or parked — not reopened.",
    "**Trend fair Bayes (Normal–Normal VWAP)**: different conjugate (fair mid), not "
    "inventory toxicity; leave `KRAKEN_MM_TREND_FAIR=0`.",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--symbols", default=",".join(SYMBOLS))
    ap.add_argument("--trade-pages", type=int, default=80)
    args = ap.parse_args()

    symbols = tuple(s.strip() for s in args.symbols.split(",") if s.strip())
    n_windows = 1 if args.smoke else max(1, int(args.windows))
    trade_pages = 15 if args.smoke else max(10, int(args.trade_pages))

    sizing_lean = scale_knobs(EQUITY_USD, clip_follows=False)
    lean_clip = float(sizing_lean.clip_coin)
    hard = float(sizing_lean.max_net_delta_coin)
    max_pos = float(sizing_lean.max_position_coin)
    soft = hard * SOFT_FRAC

    print(
        f"sizing equity={EQUITY_USD} lean_clip={lean_clip} "
        f"hard={hard} soft={soft} pos={max_pos}"
    )

    sources: dict[str, str] = {}
    bars_by: dict[str, list[OHLCBar]] = {}
    for sym in symbols:
        try:
            bars, src = fetch_ohlc(sym)
            if args.smoke:
                bars = bars[-max(220, len(bars) // 8) :]
            bars_by[sym] = bars
            sources[sym] = f"{src} n={len(bars)}"
            print(f"loaded {sym}: {sources[sym]}")
        except Exception as exc:
            sources[sym] = f"FAILED:{exc}"
            print(f"skip {sym}: {exc}")

    if symbols[0] not in bars_by:
        print("FATAL: no PF tape", file=sys.stderr)
        return 2

    # Tick trades + shadow + bar proxy note
    print(f"fetching trades pages={trade_pages}…")
    tick_trades = fetch_trades_v3(symbols[0], max_pages=trade_pages)
    shadow = load_shadow_trades(symbols[0])
    trades = merge_trades(tick_trades, shadow)
    sources["trades"] = (
        f"v3_history n={len(tick_trades)} + shadow n={len(shadow)} "
        f"merged={len(trades)} (+ OHLC typical-price proxy in-sim)"
    )
    print(sources["trades"])

    atr_by: dict[str, list[Any]] = {
        symbols[0]: build_atr_series(bars_by[symbols[0]])
    }

    arms = arm_specs_pass1()
    pf_windows = split_windows(bars_by[symbols[0]], n_windows)
    window_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    t0 = time.time()

    def run_arms(arm_list: list[ArmSpec], collect_features: bool) -> None:
        for wi, pf_slice in enumerate(pf_windows):
            t_lo, t_hi = pf_slice[0].ts, pf_slice[-1].ts
            slice_by = {symbols[0]: pf_slice}
            for sym in symbols[1:]:
                if sym not in bars_by:
                    continue
                slice_by[sym] = [
                    b for b in bars_by[sym] if t_lo <= b.ts <= t_hi
                ]
            atr_slice = {
                symbols[0]: build_atr_series(pf_slice),
            }
            trade_slice = [t for t in trades if t_lo - 3600 <= t.ts < t_hi + 1]
            print(f"window {wi+1}/{len(pf_windows)} bars={len(pf_slice)}")
            for arm in arm_list:
                row = run_window(
                    arm,
                    slice_by,
                    symbols,
                    trade_slice,
                    atr_slice,
                    hard=hard,
                    soft=soft,
                    max_pos=max_pos,
                    clip=lean_clip,
                    feature_rows=feature_rows if collect_features else None,
                )
                row["window"] = wi
                row["ts_start"] = t_lo
                row["ts_end"] = t_hi
                window_rows.append(row)
                print(
                    f"  {arm.name}: flat={row.get('time_flat')} "
                    f"tox={row.get('toxic_fill_rate')} "
                    f"maxnet={row.get('max_abs_net')} eq={row.get('fee_adj_equity')}"
                )

    run_arms(arms, collect_features=True)
    summary = aggregate_arms(window_rows)
    improvers = pick_improvers(summary)
    combo_parts = list(improvers)
    if improvers:
        combo = ArmSpec(
            name="F_best_combo",
            use_atr="B_atr_adaptive" in improvers,
            use_volume_nodes="C_volume_nodes" in improvers,
            use_profile_tails="D_profile_tails" in improvers,
            use_bayes="E_bayes_toxic" in improvers,
            use_rule_toxic=True,
            note=f"A + {','.join(improvers)}",
        )
        print(f"combo parts: {combo_parts}")
        run_arms([combo], collect_features=False)
        summary = aggregate_arms(window_rows)
    else:
        print("no single-arm improvers → skip F_best_combo")

    feature_rank = rank_features(feature_rows)
    verd = verdict_for(summary)
    agg_list = list((verd.get("arms") or {}).values())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_summary(agg_list, PNG_OUT)

    v = verd.get("verdict")
    winner = verd.get("winner")
    env_recipe = {
        "KRAKEN_MM_CLIP_FOLLOWS_EQUITY": "0",
        "KRAKEN_MM_CLIP_COIN": str(lean_clip),
        "KRAKEN_MM_MAX_LAYERS": "5",
        "KRAKEN_MM_DENSE_OFFSETS": "1",
        "KRAKEN_MM_LAYER_OFFSET_BPS": "0,8,20,40,80",
        "KRAKEN_MM_INV_OUTER_FIRST": "1",
        "KRAKEN_MM_MID_FOLLOW_REQUOTE_BPS": str(BASE_MID_FOLLOW_BPS),
        "KRAKEN_MM_TOXIC_INV_WITHDRAW": "1",
        "KRAKEN_MM_ATR_WIDTH": "0",
        "KRAKEN_MM_VOLUME_NODE_OUTERS": "0",
        "KRAKEN_MM_PROFILE_TAIL_OUTERS": "0",
        "KRAKEN_MM_BAYES_TOXIC_GATE": "0",
        "KRAKEN_MM_EARLY_SOFT_FRAC": str(EARLY_SOFT),
        "KRAKEN_MM_WICK_STINK": "0",
    }
    if v == "PASS":
        use = set(combo_parts) if winner == "F_best_combo" else {winner}
        env_recipe["KRAKEN_MM_ATR_WIDTH"] = (
            "1" if "B_atr_adaptive" in use or winner == "B_atr_adaptive" else "0"
        )
        env_recipe["KRAKEN_MM_VOLUME_NODE_OUTERS"] = (
            "1" if "C_volume_nodes" in use or winner == "C_volume_nodes" else "0"
        )
        env_recipe["KRAKEN_MM_PROFILE_TAIL_OUTERS"] = (
            "1" if "D_profile_tails" in use or winner == "D_profile_tails" else "0"
        )
        env_recipe["KRAKEN_MM_BAYES_TOXIC_GATE"] = (
            "1" if "E_bayes_toxic" in use or winner == "E_bayes_toxic" else "0"
        )

    if v == "PASS":
        promote = {
            "summary": (
                "PASS: hygiene+fee non-negative. Still no LIVE drop-in without "
                "operator review; paper soak optional with recipe."
            ),
            "env": env_recipe,
            "live_drop_in_changed": False,
            "paper_soak": "OPTIONAL",
        }
    elif v == "HYGIENE-ONLY":
        promote = {
            "summary": (
                "HYGIENE-ONLY: inventory metrics improve but fee-adj still "
                "negative — do NOT call this edge. Leave LIVE alone; keep "
                "paper soak OFF unless operator wants hygiene-only shadow. "
                "Knobs documented default OFF."
            ),
            "env": env_recipe,
            "live_drop_in_changed": False,
            "paper_soak": "OFF",
        }
    else:
        promote = {
            "summary": (
                "FAIL: keep hygiene baseline flags as previously documented; "
                "ATR/volume/Bayes overlays stay default OFF; no paper soak."
            ),
            "env": env_recipe,
            "live_drop_in_changed": False,
            "paper_soak": "OFF",
        }

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": time.time() - t0,
        "philosophy": "hygiene_overlay_atr_volume_bayes",
        "sizing": {
            "equity_usd": EQUITY_USD,
            "lean_clip": lean_clip,
            "hard": hard,
            "soft": soft,
            "max_pos": max_pos,
        },
        "sources": sources,
        "windows": n_windows,
        "combo_parts": combo_parts,
        "feature_ranking": feature_rank,
        "window_rows": window_rows,
        "verdict": verd,
        "promote": promote,
        "paper_map": PAPER_MAP,
    }
    JSON_OUT.write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    write_md(
        MD_OUT,
        verdict=verd,
        sizing=payload["sizing"],
        sources=sources,
        feature_rank=feature_rank,
        promote=promote,
        paper_map=PAPER_MAP,
        combo_parts=combo_parts,
    )
    print(f"verdict={v} winner={winner} label={verd.get('label')}")
    print(f"wrote {JSON_OUT}")
    print(f"wrote {PNG_OUT}")
    print(f"wrote {MD_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
