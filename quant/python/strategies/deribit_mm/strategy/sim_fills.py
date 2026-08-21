"""Sim-only fill matching helpers for MM tape replay.

Historical Deribit BTC futures books are often **1 tick** wide while maker
quotes sit ~fee-floor behind mid (≈1–2 bps ≈ 20–40 ticks). A strict
``trade_px`` crosses quote rule then yields **zero fills** for both legacy and
AS paths — not a model comparison, just an empty tape.

``touch_slack_ticks`` approximates near-touch / queue participation: a public
aggressor fill can hit a resting quote within ``slack`` ticks of the print
(still side-correct). Use only in research sims / paper telemetry; never for
live routing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

TradeSide = Literal["buy", "sell"]


def default_fee_floor_slack_ticks(
    mid: float,
    tick: float,
    *,
    half_spread_bps: float = 2.0,
    pad_ticks: float = 5.0,
) -> float:
    """Ticks covering ``half_spread_bps`` behind mid, plus a small pad.

    At mid≈1e5 and tick=0.5, 2 bps → ~40 ticks; pad keeps fee-floor quotes
    reachable when prints sit on the far touch of a 1-tick book.
    """
    m = float(mid)
    t = float(tick)
    if not (m > 0.0 and t > 0.0):
        return max(0.0, float(pad_ticks))
    bps = max(0.0, float(half_spread_bps))
    ticks = (m * bps * 1e-4) / t
    return max(0.0, ticks + max(0.0, float(pad_ticks)))


def aggressor_hits_quote(
    *,
    trade_side: str,
    trade_px: float,
    quote_px: float,
    tick: float,
    slack_ticks: float = 0.0,
) -> bool:
    """Return True if a public trade can fill a resting maker quote.

    - Aggressor ``buy`` lifts asks: fill when ``trade_px + slack >= quote_px``.
    - Aggressor ``sell`` hits bids: fill when ``trade_px - slack <= quote_px``.

    ``slack_ticks=0`` recovers strict price crossing. ``trade_side`` is the
    *public* aggressor side (not our maker side).
    """
    side = str(trade_side).strip().lower()
    px = float(trade_px)
    qpx = float(quote_px)
    t = float(tick)
    slack = max(0.0, float(slack_ticks))
    slack_px = slack * t if t > 0.0 else 0.0
    if not (px > 0.0 and qpx > 0.0):
        return False
    if side == "buy":
        # Our resting ask is hit when the lift reaches (or nearly reaches) it.
        return px + slack_px + 1e-12 >= qpx
    if side == "sell":
        return px - slack_px - 1e-12 <= qpx
    return False


@dataclass(frozen=True, slots=True)
class SimFill:
    """One synthetic maker fill against a resting paper quote."""

    instrument: str
    side: str  # our maker side: buy | sell
    price: float
    amount: float  # USD notional (Deribit inverse amount)
    amount_btc: float
    ts: float
    trade_id: str
    layer: int
    aggressor_side: str
    aggressor_px: float


def apply_aggressor_to_quotes(
    *,
    instrument: str,
    trade_side: str,
    trade_px: float,
    trade_sz: float,
    trade_ts: float,
    trade_id: str,
    bids: list[tuple[int, float, float]],
    asks: list[tuple[int, float, float]],
    tick: float,
    slack_ticks: float,
) -> tuple[list[SimFill], list[tuple[int, float, float]], list[tuple[int, float, float]]]:
    """Match one public aggressor print to resting maker layers (USD amounts).

    ``bids`` / ``asks`` are ``(layer, price, amount_usd)``. Returns fills plus
    residual books. Maker fill price is the resting quote (not the print).
    """
    side = str(trade_side).strip().lower()
    rem = max(0.0, float(trade_sz))
    fills: list[SimFill] = []
    new_bids = list(bids)
    new_asks = list(asks)
    if rem <= 1e-12 or tick < 0.0:
        return fills, new_bids, new_asks

    if side == "buy" and new_asks:
        leftover: list[tuple[int, float, float]] = []
        for layer_i, qpx, qamt in sorted(new_asks, key=lambda x: x[1]):
            if rem <= 1e-12:
                leftover.append((layer_i, qpx, qamt))
                continue
            if not aggressor_hits_quote(
                trade_side=side,
                trade_px=trade_px,
                quote_px=qpx,
                tick=tick,
                slack_ticks=slack_ticks,
            ):
                leftover.append((layer_i, qpx, qamt))
                continue
            fill_usd = min(rem, qamt)
            if fill_usd <= 1e-12 or qpx <= 0.0:
                leftover.append((layer_i, qpx, qamt))
                continue
            fills.append(
                SimFill(
                    instrument=instrument,
                    side="sell",
                    price=float(qpx),
                    amount=float(fill_usd),
                    amount_btc=float(fill_usd) / float(qpx),
                    ts=float(trade_ts),
                    trade_id=str(trade_id or ""),
                    layer=int(layer_i),
                    aggressor_side=side,
                    aggressor_px=float(trade_px),
                )
            )
            rem -= fill_usd
            left = qamt - fill_usd
            if left > 1e-9:
                leftover.append((layer_i, qpx, left))
        new_asks = leftover
    elif side == "sell" and new_bids:
        leftover = []
        for layer_i, qpx, qamt in sorted(new_bids, key=lambda x: -x[1]):
            if rem <= 1e-12:
                leftover.append((layer_i, qpx, qamt))
                continue
            if not aggressor_hits_quote(
                trade_side=side,
                trade_px=trade_px,
                quote_px=qpx,
                tick=tick,
                slack_ticks=slack_ticks,
            ):
                leftover.append((layer_i, qpx, qamt))
                continue
            fill_usd = min(rem, qamt)
            if fill_usd <= 1e-12 or qpx <= 0.0:
                leftover.append((layer_i, qpx, qamt))
                continue
            fills.append(
                SimFill(
                    instrument=instrument,
                    side="buy",
                    price=float(qpx),
                    amount=float(fill_usd),
                    amount_btc=float(fill_usd) / float(qpx),
                    ts=float(trade_ts),
                    trade_id=str(trade_id or ""),
                    layer=int(layer_i),
                    aggressor_side=side,
                    aggressor_px=float(trade_px),
                )
            )
            rem -= fill_usd
            left = qamt - fill_usd
            if left > 1e-9:
                leftover.append((layer_i, qpx, left))
        new_bids = leftover
    return fills, new_bids, new_asks


def sim_fill_to_ch_row(
    fill: SimFill,
    *,
    src: str = "sim",
    maker_fee_bps: float = 1.5,
    strategy_id: str = "",
) -> dict[str, Any]:
    """Normalize a ``SimFill`` into a ClickHouse fill row (paper/live=0 path)."""
    fee_frac = max(0.0, float(maker_fee_bps)) * 1e-4
    fee_btc = abs(float(fill.amount_btc)) * fee_frac
    tid = str(fill.trade_id or "").strip()
    sid = str(strategy_id or "").strip() or "paper"
    if not tid:
        tid = f"sim:{sid}:{fill.instrument}:{fill.side}:{fill.ts:.3f}:{fill.price}:{fill.amount}"
    elif not tid.startswith("sim:"):
        tid = f"sim:{sid}:{tid}"
    return {
        "ts": float(fill.ts),
        "instrument": fill.instrument,
        "side": fill.side,
        "price": float(fill.price),
        "amount": float(fill.amount),
        "amount_btc": float(fill.amount_btc),
        "fee_est_btc": fee_btc,
        "fee": fee_btc,
        "fee_currency": "BTC",
        "liquidity": "M",
        "order_id": f"sim-quote:{sid}:{fill.instrument}:{fill.side}:L{fill.layer}",
        "trade_id": tid,
        "src": src,
        "strategy_id": sid,
    }


def quotes_from_intent_layers(
    layers: Sequence[Any],
) -> list[tuple[int, float, float]]:
    """Convert ``QuoteLayer``-like objects to ``(layer, price, amount_usd)``."""
    out: list[tuple[int, float, float]] = []
    for i, layer in enumerate(layers or ()):
        try:
            px = float(getattr(layer, "price", 0.0) or 0.0)
            amt = float(getattr(layer, "amount", 0.0) or 0.0)
            idx = int(getattr(layer, "layer", i) or i)
        except (TypeError, ValueError):
            continue
        if px > 0.0 and amt > 0.0:
            out.append((idx, px, amt))
    return out
