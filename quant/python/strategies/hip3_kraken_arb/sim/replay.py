"""Event-time pair replay: basis/carry -> engine -> fills -> marked equity.

Two tapes:
  synthetic  -- labeled SYNTHETIC; unit tests and pipeline smoke only
  tardis     -- public first-of-month samples when fetch/cache works

Does not invent fills on missing data. Funding is applied only when a
series is provided; otherwise funding PnL is explicitly 0 / missing.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Literal

from hip3_kraken_arb.data.tardis import Quote, Trade
from hip3_kraken_arb.strategy.carry import (
    CarryConfig,
    CarrySignal,
    build_carry_signal_series,
    signal_at,
)
from hip3_kraken_arb.strategy.engine import ArbEngine, Book, EngineConfig
from hip3_kraken_arb.strategy.fees import FeeSchedule, fee_usd
from hip3_kraken_arb.strategy.instruments import InstrumentPair, pair_from_underlying

TapeKind = Literal["synthetic", "tardis", "wal"]


@dataclass
class Fill:
    ts_us: int
    venue: str
    side: str
    price: float
    size: float
    fee_usd: float
    liquidity: str
    reason: str
    action: str = ""
    gross_edge_bps: float | None = None
    required_bps: float | None = None
    net_edge_bps: float | None = None
    residual_after: float = 0.0
    qty_hip3_after: float = 0.0
    qty_kraken_after: float = 0.0


@dataclass
class EquityPoint:
    ts_us: int
    equity_usd: float
    mtm_usd: float
    fees_usd: float
    residual: float
    qty_hip3: float
    qty_kraken: float
    basis_bps: float | None
    score: float


@dataclass
class ReplayResult:
    kind: TapeKind
    pair: InstrumentPair
    n_quotes: int
    n_signals: int
    fills: list[Fill]
    equity: list[EquityPoint]
    final_equity_usd: float
    fees_usd: float
    max_abs_residual: float
    max_abs_error: float
    time_in_band: float
    note: str
    missing: list[str] = field(default_factory=list)
    start_equity_usd: float = 10_000.0
    mode: str = "carry_mm"

    @property
    def n_fills(self) -> int:
        return len(self.fills)


def _join_mids(
    kraken: list[Quote],
    hip3: list[Quote],
    *,
    max_age_us: int,
) -> tuple[list[int], list[float], list[float]]:
    events = [(q.time_us, 0, q) for q in kraken]
    events.extend((q.time_us, 1, q) for q in hip3)
    events.sort(key=lambda r: (r[0], r[1]))
    latest: list[Quote | None] = [None, None]
    ts: list[int] = []
    km: list[float] = []
    hm: list[float] = []
    for now, venue, q in events:
        latest[venue] = q
        k, h = latest
        if k is None or h is None:
            continue
        if now - k.time_us > max_age_us or now - h.time_us > max_age_us:
            continue
        if k.mid <= 0 or h.mid <= 0:
            continue
        ts.append(now)
        km.append(k.mid)
        hm.append(h.mid)
    return ts, hm, km


def synthetic_tape(
    *,
    underlying: str = "AAPL",
    steps: int = 2000,
    seed: int = 42,
    mid0: float = 180.0,
    basis0_bps: float = 8.0,
    dt_us: int = 250_000,
) -> tuple[list[Quote], list[Quote], list[Trade], list[Trade]]:
    """Mean-reverting HIP-3 richness + occasional HIP-3 aggressors.

    SYNTHETIC. Not market data. Used to prove accounting and engine wiring.
    """
    rng = random.Random(seed)
    kq: list[Quote] = []
    hq: list[Quote] = []
    ht: list[Trade] = []
    kt: list[Trade] = []
    kmid = mid0
    basis = basis0_bps
    t0 = 1_700_000_000_000_000
    for i in range(steps):
        t = t0 + i * dt_us
        kmid *= math.exp(rng.gauss(0.0, 0.00015))
        basis = 0.92 * basis + rng.gauss(0.0, 2.5)
        hmid = kmid * (1.0 + basis * 1e-4)
        kspread = max(0.01, kmid * 4e-4)
        hspread = max(0.01, hmid * 5e-4)
        kq.append(Quote(t, kmid - 0.5 * kspread, kmid + 0.5 * kspread, 20.0, 20.0))
        hq.append(Quote(t + 40_000, hmid - 0.5 * hspread, hmid + 0.5 * hspread, 8.0, 8.0))
        # HIP-3 aggressor that can consume a posted touch ~12% of ticks.
        if rng.random() < 0.12:
            side = "buy" if basis > 0 else "sell"
            px = hmid + (0.5 * hspread if side == "buy" else -0.5 * hspread)
            ht.append(Trade(t + 80_000, side, px, 3.0))
    return kq, hq, kt, ht


def _fillable(side: str, quote_px: float, trade: Trade) -> bool:
    if side == "buy":
        return trade.side == "sell" and trade.price <= quote_px + 1e-12
    return trade.side == "buy" and trade.price >= quote_px - 1e-12


def replay(
    pair: InstrumentPair,
    kraken_quotes: list[Quote],
    hip3_quotes: list[Quote],
    *,
    hip3_trades: list[Trade] | None = None,
    kraken_trades: list[Trade] | None = None,
    kind: TapeKind = "tardis",
    equity_usd: float = 10_000.0,
    carry_cfg: CarryConfig | None = None,
    engine_cfg: EngineConfig | None = None,
    fees: FeeSchedule | None = None,
    max_age_ms: int = 250,
    mark_every: int = 25,
    mode: str = "carry_mm",
) -> ReplayResult:
    carry_cfg = carry_cfg or CarryConfig(lookback=64, persist_lookback=16)
    engine_cfg = engine_cfg or EngineConfig()
    fees = fees or FeeSchedule()
    missing: list[str] = []
    if kind == "synthetic":
        missing.append("SYNTHETIC tape — not market PnL")
    if not hip3_trades:
        missing.append("no HIP-3 trades; maker fills will be 0 unless taker_taker fires")
    if not kraken_trades:
        missing.append("no Kraken trades (hedge is BBO-take, not tape-take)")

    ts, hm, km = _join_mids(kraken_quotes, hip3_quotes, max_age_us=max_age_ms * 1000)
    signals = build_carry_signal_series(ts, hm, km, cfg=carry_cfg)

    engine = ArbEngine(
        pair,
        equity_usd=equity_usd,
        fees=fees,
        carry_cfg=carry_cfg,
        engine_cfg=engine_cfg,
    )

    events: list[tuple[int, str, int, Any]] = []
    for q in kraken_quotes:
        events.append((q.time_us, "q", 0, q))
    for q in hip3_quotes:
        events.append((q.time_us, "q", 1, q))
    for tr in hip3_trades or []:
        events.append((tr.time_us, "t", 1, tr))
    events.sort(key=lambda r: (r[0], r[1]))

    latest: list[Quote | None] = [None, None]
    # side, px, opened_us, gross_edge_bps, required_bps
    resting: tuple[str, float, int, float | None, float] | None = None
    fills: list[Fill] = []
    equity: list[EquityPoint] = []
    fees_tot = 0.0
    max_abs_r = 0.0
    max_abs_e = 0.0
    in_band = 0
    ticks = 0
    max_age_us = max_age_ms * 1000
    last_mark = -1

    def mark(now: int, sig: CarrySignal | None) -> None:
        k = latest[0]
        h = latest[1]
        if k is None or h is None:
            return
        mtm = engine.qty_kraken * k.mid + engine.qty_hip3 * h.mid
        eq = equity_usd + mtm - fees_tot
        bps = None
        sc = 0.0
        if sig is not None:
            bps = sig.basis_bps
            sc = sig.score
        residual = engine.qty_hip3 + engine.qty_kraken
        equity.append(
            EquityPoint(
                ts_us=now,
                equity_usd=eq,
                mtm_usd=mtm,
                fees_usd=fees_tot,
                residual=residual,
                qty_hip3=engine.qty_hip3,
                qty_kraken=engine.qty_kraken,
                basis_bps=bps,
                score=sc,
            )
        )

    def take(
        venue: str,
        side: str,
        px: float,
        sz: float,
        now: int,
        liq: str,
        reason: str,
        bps: float,
        *,
        action: str = "",
        gross_edge_bps: float | None = None,
        required_bps: float | None = None,
        net_edge_bps: float | None = None,
    ) -> None:
        nonlocal fees_tot
        fee = fee_usd(sz * px, bps)
        fees_tot += fee
        engine.apply_fill(venue, side, sz)
        residual = engine.qty_hip3 + engine.qty_kraken
        fills.append(
            Fill(
                ts_us=now,
                venue=venue,
                side=side,
                price=px,
                size=sz,
                fee_usd=fee,
                liquidity=liq,
                reason=reason,
                action=action,
                gross_edge_bps=gross_edge_bps,
                required_bps=required_bps,
                net_edge_bps=net_edge_bps,
                residual_after=residual,
                qty_hip3_after=engine.qty_hip3,
                qty_kraken_after=engine.qty_kraken,
            )
        )

    n_ev = 0
    for now, kind_e, venue, payload in events:
        n_ev += 1
        if kind_e == "q":
            latest[venue] = payload
            if resting and venue == 1:
                q = latest[1]
                assert q is not None
                touch = q.bid if resting[0] == "buy" else q.ask
                if abs(touch - resting[1]) > 1e-9:
                    resting = None
        k, h = latest
        if k is None or h is None:
            continue
        k_age = (now - k.time_us) / 1000.0
        h_age = (now - h.time_us) / 1000.0
        sig = signal_at(signals, now)
        kb = Book(k.bid, k.ask, k.bid_size, k.ask_size)
        hb = Book(h.bid, h.ask, h.bid_size, h.ask_size)
        dec = engine.decide(hb, kb, sig, hip3_age_ms=h_age, kraken_age_ms=k_age)
        ticks += 1
        max_abs_r = max(max_abs_r, abs(dec.residual))
        max_abs_e = max(max_abs_e, abs(dec.error))
        if dec.band_residual != "hard" and dec.band_error != "hard":
            in_band += 1

        edge = dec.taker_edge_bps
        req = dec.required_bps
        net = None if edge is None else float(edge) - float(req)

        if kind_e == "t" and resting and venue == 1:
            tr = payload
            if _fillable(resting[0], resting[1], tr):
                g_bps, r_bps = resting[3], resting[4]
                n_bps = None if g_bps is None else float(g_bps) - float(r_bps)
                take(
                    "hip3",
                    resting[0],
                    resting[1],
                    engine_cfg.clip,
                    now,
                    "maker",
                    "hip3_maker",
                    fees.hip3_maker_bps,
                    action="quote_hip3",
                    gross_edge_bps=g_bps,
                    required_bps=r_bps,
                    net_edge_bps=n_bps,
                )
                hedge_side = "buy" if resting[0] == "sell" else "sell"
                hpx = k.ask if hedge_side == "buy" else k.bid
                take(
                    "kraken",
                    hedge_side,
                    hpx,
                    engine_cfg.clip,
                    now,
                    "taker",
                    "kraken_hedge",
                    fees.kraken_taker_bps,
                    action="quote_hip3",
                    gross_edge_bps=g_bps,
                    required_bps=r_bps,
                    net_edge_bps=n_bps,
                )
                resting = None

        if dec.action == "taker_taker":
            for intent in dec.intents:
                bps = fees.hip3_taker_bps if intent.venue == "hip3" else fees.kraken_taker_bps
                take(
                    intent.venue,
                    intent.side,
                    intent.price,
                    intent.size,
                    now,
                    "taker",
                    dec.reason,
                    bps,
                    action=dec.action,
                    gross_edge_bps=edge,
                    required_bps=req,
                    net_edge_bps=net,
                )
            resting = None
        elif dec.action == "flatten_residual":
            for intent in dec.intents:
                bps = fees.hip3_taker_bps if intent.venue == "hip3" else fees.kraken_taker_bps
                take(
                    intent.venue,
                    intent.side,
                    intent.price,
                    intent.size,
                    now,
                    "taker",
                    dec.reason,
                    bps,
                    action=dec.action,
                    gross_edge_bps=edge,
                    required_bps=req,
                    net_edge_bps=net,
                )
            resting = None
        elif dec.action == "hedge_residual":
            for intent in dec.intents:
                take(
                    intent.venue,
                    intent.side,
                    intent.price,
                    intent.size,
                    now,
                    "taker",
                    dec.reason,
                    fees.kraken_taker_bps,
                    action=dec.action,
                    gross_edge_bps=edge,
                    required_bps=req,
                    net_edge_bps=net,
                )
            resting = None
        elif dec.action == "quote_hip3" and dec.intents:
            intent = dec.intents[0]
            resting = (intent.side, intent.price, now, edge, req)

        if last_mark < 0 or n_ev - last_mark >= mark_every:
            mark(now, sig)
            last_mark = n_ev

    if latest[0] is not None:
        mark(latest[0].time_us, signal_at(signals, latest[0].time_us))

    final = equity[-1].equity_usd if equity else equity_usd
    tib = (in_band / ticks) if ticks else 0.0
    note = (
        f"kind={kind} quotes_k={len(kraken_quotes)} quotes_h={len(hip3_quotes)} "
        f"signals={len(signals)} fills={len(fills)}"
    )
    return ReplayResult(
        kind=kind,
        pair=pair,
        n_quotes=len(kraken_quotes) + len(hip3_quotes),
        n_signals=len(signals),
        fills=fills,
        equity=equity,
        final_equity_usd=final,
        fees_usd=fees_tot,
        max_abs_residual=max_abs_r,
        max_abs_error=max_abs_e,
        time_in_band=tib,
        note=note,
        missing=missing,
        start_equity_usd=equity_usd,
        mode=mode,
    )


def replay_synthetic(**kwargs: Any) -> ReplayResult:
    und = str(kwargs.pop("underlying", "AAPL"))
    steps = int(kwargs.pop("steps", 2000))
    seed = int(kwargs.pop("seed", 42))
    pair = pair_from_underlying(und)
    kq, hq, kt, ht = synthetic_tape(underlying=und, steps=steps, seed=seed)
    return replay(
        pair,
        kq,
        hq,
        hip3_trades=ht,
        kraken_trades=kt,
        kind="synthetic",
        **kwargs,
    )
