"""Pair-inventory engine: residual + error-vs-target bands, hedge / quote intent.

Shape matches Deribit/Kraken MM: soft/hard bands, hedge-only soft, flatten on
hard. The controlled quantity is **pair error** (HIP-3 qty vs target) and
**residual** (HIP-3 + Kraken, the unhedged sleeve).

LIVE unused. This module never opens sockets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from hip3_kraken_arb.strategy.carry import CarryConfig, CarrySignal, evaluate_pair_target
from hip3_kraken_arb.strategy.fees import FeeSchedule, round_trip_cost_bps
from hip3_kraken_arb.strategy.instruments import InstrumentPair

BandMode = Literal["ok", "soft", "hard"]
HedgeSide = Literal["bid", "ask"]
Action = Literal[
    "flat",
    "quote_hip3",
    "taker_taker",
    "flatten_residual",
    "hedge_residual",
    "no_trade",
]


def hedge_side(net: float) -> HedgeSide | None:
    if net > 0.0:
        return "ask"
    if net < 0.0:
        return "bid"
    return None


def band_mode(abs_net: float, soft: float, hard: float) -> BandMode:
    a = abs(float(abs_net))
    if hard > 0.0 and a >= hard:
        return "hard"
    if soft > 0.0 and a >= soft:
        return "soft"
    return "ok"


@dataclass(frozen=True)
class EngineConfig:
    clip: float = 1.0
    hard_residual: float = 2.0
    soft_residual: float | None = None
    hard_err: float = 4.0
    soft_err: float | None = None
    max_quote_age_ms: int = 250
    maker_model: str = "maker_hip3"  # maker_hip3 | maker_kraken
    allow_taker_taker: bool = True
    allow_maker_quote: bool = True
    imbalance_gate: float = 0.35

    def soft_residual_qty(self, cfg: CarryConfig | None = None) -> float:
        if self.soft_residual is not None:
            return max(0.0, float(self.soft_residual))
        frac = cfg.soft_frac if cfg is not None else 0.6
        return max(0.0, float(self.hard_residual) * frac)

    def soft_err_qty(self, cfg: CarryConfig | None = None) -> float:
        if self.soft_err is not None:
            return max(0.0, float(self.soft_err))
        frac = cfg.soft_frac if cfg is not None else 0.6
        return max(0.0, float(self.hard_err) * frac)


@dataclass
class QuoteIntent:
    venue: str  # hip3 | kraken
    side: str  # buy | sell
    price: float
    size: float
    reduce_only: bool = False
    reason: str = ""


@dataclass(frozen=True)
class ArbDecision:
    action: Action
    band_residual: BandMode
    band_error: BandMode
    residual: float
    error: float
    target_hip3: float
    score: float
    hedge: HedgeSide | None
    flatten_required: bool
    taker_edge_bps: float | None
    required_bps: float
    intents: tuple[QuoteIntent, ...] = field(default_factory=tuple)
    reason: str = ""


@dataclass
class Book:
    bid: float
    ask: float
    bid_size: float = 0.0
    ask_size: float = 0.0

    @property
    def mid(self) -> float:
        return 0.5 * (float(self.bid) + float(self.ask))

    @property
    def spread_bps(self) -> float | None:
        m = self.mid
        if m <= 0.0:
            return None
        return 10_000.0 * (float(self.ask) - float(self.bid)) / m

    @property
    def imbalance(self) -> float:
        tot = float(self.bid_size) + float(self.ask_size)
        if tot <= 0.0:
            return 0.0
        return (float(self.bid_size) - float(self.ask_size)) / tot


def _gross_cross_bps(buy: float, sell: float) -> float | None:
    if buy <= 0.0 or sell <= 0.0:
        return None
    return 10_000.0 * (sell - buy) / buy


def _best_taker_cross(hip3: Book, kraken: Book) -> tuple[str, float] | None:
    """Return (direction, gross_bps) for the better displayed BBO cross.

    direction:
      buy_hip3_sell_kraken — HIP-3 cheap
      buy_kraken_sell_hip3 — HIP-3 rich
    """
    a = _gross_cross_bps(hip3.ask, kraken.bid)
    b = _gross_cross_bps(kraken.ask, hip3.bid)
    cands: list[tuple[str, float]] = []
    if a is not None:
        cands.append(("buy_hip3_sell_kraken", a))
    if b is not None:
        cands.append(("buy_kraken_sell_hip3", b))
    if not cands:
        return None
    return max(cands, key=lambda x: x[1])


def _maker_hedge_edge_bps(hip3: Book, kraken: Book, side: str) -> float | None:
    """Projected locked edge if we make HIP-3 ``side`` and take Kraken hedge."""
    if side == "sell":
        return _gross_cross_bps(kraken.ask, hip3.ask)
    if side == "buy":
        return _gross_cross_bps(hip3.bid, kraken.bid)
    return None


def evaluate_arb(
    *,
    pair: InstrumentPair,
    hip3: Book,
    kraken: Book,
    qty_hip3: float,
    qty_kraken: float,
    signal: CarrySignal | None,
    equity_usd: float,
    fees: FeeSchedule | None = None,
    carry_cfg: CarryConfig | None = None,
    engine_cfg: EngineConfig | None = None,
    hip3_age_ms: float = 0.0,
    kraken_age_ms: float = 0.0,
) -> ArbDecision:
    """One-tick portfolio decision. Pure function."""
    fees = fees or FeeSchedule()
    carry_cfg = carry_cfg or CarryConfig()
    engine_cfg = engine_cfg or EngineConfig()

    residual = float(qty_hip3) + float(qty_kraken)
    mid = kraken.mid if kraken.mid > 0.0 else hip3.mid
    score = 0.0
    target_h = 0.0
    if signal is not None:
        score = float(signal.score)
        tgt = evaluate_pair_target(score, equity_usd=equity_usd, mid=mid, cfg=carry_cfg)
        target_h = tgt.target_hip3
    error = float(qty_hip3) - target_h

    soft_r = engine_cfg.soft_residual_qty(carry_cfg)
    hard_r = max(0.0, float(engine_cfg.hard_residual))
    soft_e = engine_cfg.soft_err_qty(carry_cfg)
    hard_e = max(0.0, float(engine_cfg.hard_err))
    band_r = band_mode(abs(residual), soft_r, hard_r)
    band_e = band_mode(abs(error), soft_e, hard_e)

    stale = (
        hip3_age_ms > engine_cfg.max_quote_age_ms
        or kraken_age_ms > engine_cfg.max_quote_age_ms
    )
    clip = max(0.0, float(engine_cfg.clip))
    req_maker = round_trip_cost_bps(fees, model=engine_cfg.maker_model)
    req_tt = round_trip_cost_bps(fees, model="taker_taker")

    if stale:
        return ArbDecision(
            action="no_trade",
            band_residual=band_r,
            band_error=band_e,
            residual=residual,
            error=error,
            target_hip3=target_h,
            score=score,
            hedge=hedge_side(residual if abs(residual) >= abs(error) else error),
            flatten_required=band_r == "hard",
            taker_edge_bps=None,
            required_bps=req_maker,
            reason=f"stale hip3_age_ms={hip3_age_ms:.1f} kraken_age_ms={kraken_age_ms:.1f}",
        )

    # 1. Hard residual fuse — flatten the unhedged sleeve first.
    if band_r == "hard" and clip > 0.0:
        side = "sell" if residual > 0.0 else "buy"
        # Flatten on the venue that currently holds the overweight sign.
        venue = "hip3" if (residual > 0.0) == (qty_hip3 > 0.0) else "kraken"
        book = hip3 if venue == "hip3" else kraken
        px = book.bid if side == "sell" else book.ask
        return ArbDecision(
            action="flatten_residual",
            band_residual=band_r,
            band_error=band_e,
            residual=residual,
            error=error,
            target_hip3=target_h,
            score=score,
            hedge=hedge_side(residual),
            flatten_required=True,
            taker_edge_bps=None,
            required_bps=req_tt,
            intents=(
                QuoteIntent(
                    venue=venue,
                    side=side,
                    price=px,
                    size=min(clip, abs(residual)),
                    reduce_only=True,
                    reason="hard_residual",
                ),
            ),
            reason="hard residual fuse",
        )

    # 2. Soft residual — hedge-only (no add).
    if band_r == "soft" and clip > 0.0:
        side = "sell" if residual > 0.0 else "buy"
        return ArbDecision(
            action="hedge_residual",
            band_residual=band_r,
            band_error=band_e,
            residual=residual,
            error=error,
            target_hip3=target_h,
            score=score,
            hedge=hedge_side(residual),
            flatten_required=False,
            taker_edge_bps=None,
            required_bps=req_maker,
            intents=(
                QuoteIntent(
                    venue="kraken",
                    side=side,
                    price=kraken.bid if side == "sell" else kraken.ask,
                    size=min(clip, abs(residual)),
                    reduce_only=True,
                    reason="soft_residual_hedge",
                ),
            ),
            reason="soft residual — hedge only",
        )

    # 3. Two-leg taker if displayed cross clears conservative RT costs.
    cross = _best_taker_cross(hip3, kraken)
    if engine_cfg.allow_taker_taker and cross is not None and cross[1] >= req_tt:
        direction, edge = cross
        if direction == "buy_hip3_sell_kraken":
            intents = (
                QuoteIntent("hip3", "buy", hip3.ask, clip, False, "taker_taker"),
                QuoteIntent("kraken", "sell", kraken.bid, clip, False, "taker_taker"),
            )
        else:
            intents = (
                QuoteIntent("hip3", "sell", hip3.bid, clip, False, "taker_taker"),
                QuoteIntent("kraken", "buy", kraken.ask, clip, False, "taker_taker"),
            )
        return ArbDecision(
            action="taker_taker",
            band_residual=band_r,
            band_error=band_e,
            residual=residual,
            error=error,
            target_hip3=target_h,
            score=score,
            hedge=hedge_side(error),
            flatten_required=False,
            taker_edge_bps=edge,
            required_bps=req_tt,
            intents=intents,
            reason=f"taker_taker edge={edge:.2f} >= {req_tt:.2f}",
        )

    # 4. Maker HIP-3 toward pair target if projected hedge edge clears costs.
    #    score>0 / target_hip3<0 / error>target → we are long vs short-HIP3 target → sell HIP-3
    side = "sell" if error > 0.0 else "buy"
    if abs(error) < 1e-12 and score != 0.0:
        side = "sell" if score > 0.0 else "buy"
    edge = _maker_hedge_edge_bps(hip3, kraken, side)
    imb = hip3.imbalance
    adverse = (side == "buy" and imb < -engine_cfg.imbalance_gate) or (
        side == "sell" and imb > engine_cfg.imbalance_gate
    )
    if (
        engine_cfg.allow_maker_quote
        and edge is not None
        and edge >= req_maker
        and not adverse
        and clip > 0.0
        and (band_e != "ok" or abs(score) > 0.25)
    ):
        px = hip3.bid if side == "buy" else hip3.ask
        return ArbDecision(
            action="quote_hip3",
            band_residual=band_r,
            band_error=band_e,
            residual=residual,
            error=error,
            target_hip3=target_h,
            score=score,
            hedge=hedge_side(error),
            flatten_required=False,
            taker_edge_bps=edge,
            required_bps=req_maker,
            intents=(
                QuoteIntent(
                    venue="hip3",
                    side=side,
                    price=px,
                    size=clip,
                    reduce_only=False,
                    reason="maker_hip3_toward_target",
                ),
            ),
            reason=f"maker_hip3 {side} edge={edge:.2f} >= {req_maker:.2f}",
        )

    return ArbDecision(
        action="flat",
        band_residual=band_r,
        band_error=band_e,
        residual=residual,
        error=error,
        target_hip3=target_h,
        score=score,
        hedge=hedge_side(error),
        flatten_required=False,
        taker_edge_bps=None if cross is None else cross[1],
        required_bps=req_maker,
        reason="no cost-clearing edge",
    )


class ArbEngine:
    """Thin stateful wrapper so the sim / notebook share one object."""

    def __init__(
        self,
        pair: InstrumentPair,
        *,
        equity_usd: float,
        fees: FeeSchedule | None = None,
        carry_cfg: CarryConfig | None = None,
        engine_cfg: EngineConfig | None = None,
    ) -> None:
        self.pair = pair
        self.equity_usd = float(equity_usd)
        self.fees = fees or FeeSchedule()
        self.carry_cfg = carry_cfg or CarryConfig()
        self.engine_cfg = engine_cfg or EngineConfig()
        self.qty_hip3 = 0.0
        self.qty_kraken = 0.0

    def decide(
        self,
        hip3: Book,
        kraken: Book,
        signal: CarrySignal | None,
        *,
        hip3_age_ms: float = 0.0,
        kraken_age_ms: float = 0.0,
    ) -> ArbDecision:
        return evaluate_arb(
            pair=self.pair,
            hip3=hip3,
            kraken=kraken,
            qty_hip3=self.qty_hip3,
            qty_kraken=self.qty_kraken,
            signal=signal,
            equity_usd=self.equity_usd,
            fees=self.fees,
            carry_cfg=self.carry_cfg,
            engine_cfg=self.engine_cfg,
            hip3_age_ms=hip3_age_ms,
            kraken_age_ms=kraken_age_ms,
        )

    def apply_fill(self, venue: str, side: str, size: float) -> None:
        signed = float(size) if str(side).lower() in ("buy", "bid") else -float(size)
        if venue == "hip3":
            self.qty_hip3 += signed
        else:
            self.qty_kraken += signed
