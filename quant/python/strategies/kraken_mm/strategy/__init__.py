"""Pure strategy logic for Kraken multi-future MM (no network I/O)."""

from dataclasses import dataclass

from kraken_mm.strategy.engine import EngineConfig, MarketMakerEngine, QuoteIntent
from kraken_mm.strategy.instruments import InstrumentSpec, default_spain_symbols
from kraken_mm.strategy.portfolio import (
    band_mode,
    build_delta_state,
    hedge_side,
    select_portfolio,
    soft_band_coin,
    soft_hard_bands,
    target_flatten_sizes,
)
from kraken_mm.strategy.risk import FlattenConfig, reserve_hedge_side_clips

BP = 1e-4


@dataclass(frozen=True)
class LastFill:
    symbol: str
    side: str
    price: float
    mono: float
    ts: float = 0.0
    provisional: bool = False


@dataclass(frozen=True)
class AntifarmConfig:
    enabled: bool = True
    cooldown_s: float = 60.0
    min_edge_bps: float = 4.0
    maker_fee_bps: float = 2.0
    fee_buffer_bps: float = 2.0
    ban_ticks: int = 2
    memory_ttl_s: float = 900.0
    memory_max_fills: int = 64

    @property
    def required_edge_bps(self) -> float:
        return max(
            0.0,
            float(self.min_edge_bps),
            2.0 * max(0.0, float(self.maker_fee_bps))
            + max(0.0, float(self.fee_buffer_bps)),
        )


def opposite_side(side: str) -> str:
    value = str(side).lower()
    if value in ("buy", "bid", "long", "b"):
        return "sell"
    if value in ("sell", "ask", "short", "s"):
        return "buy"
    return ""


def reverse_gross_edge_bps(fill: LastFill, side: str, price: float) -> float | None:
    proposed = opposite_side(opposite_side(side))
    if proposed != opposite_side(fill.side) or float(fill.price) <= 0:
        return None
    if proposed == "buy":
        return (float(fill.price) - float(price)) / float(fill.price) / BP
    return (float(price) - float(fill.price)) / float(fill.price) / BP


def reverse_cap_price(
    fill: LastFill, *, tick: float, min_edge_bps: float, ban_ticks: int
) -> tuple[str, float]:
    from kraken_mm.strategy.engine import tick_ceil, tick_floor

    px = float(fill.price)
    edge = max(0.0, float(min_edge_bps)) * BP
    tick = max(0.0, float(tick))
    tick_ban = max(0, int(ban_ticks)) * tick
    side = opposite_side(fill.side)
    if side == "buy":
        bound = min(px * (1.0 - edge), px - tick_ban) if tick_ban else px * (1.0 - edge)
        return side, tick_floor(bound, tick) if tick else bound
    if side == "sell":
        bound = max(px * (1.0 + edge), px + tick_ban) if tick_ban else px * (1.0 + edge)
        return side, tick_ceil(bound, tick) if tick else bound
    return "", 0.0


def unsafe_reverse(
    fill: LastFill,
    *,
    side: str,
    price: float,
    now_mono: float,
    tick: float,
    cfg: AntifarmConfig,
    ttl_s: float | None = None,
) -> tuple[bool, float | None, float]:
    edge = reverse_gross_edge_bps(fill, side, price)
    age = float(now_mono) - float(fill.mono)
    ttl = float(cfg.memory_ttl_s if ttl_s is None else ttl_s)
    if edge is None or age < 0.0 or age > ttl:
        return False, edge, 0.0
    constrained, bound = reverse_cap_price(
        fill,
        tick=tick,
        min_edge_bps=cfg.required_edge_bps,
        ban_ticks=cfg.ban_ticks,
    )
    unsafe = (
        float(price) > bound + 1e-12
        if constrained == "buy"
        else float(price) < bound - 1e-12
    )
    return unsafe, edge, bound


def apply_antifarm(
    intent: QuoteIntent,
    fill: LastFill | None,
    *,
    now_mono: float,
    tick: float,
    cfg: AntifarmConfig,
    ask: float | None = None,
    bid: float | None = None,
) -> tuple[QuoteIntent, str | None]:
    del ask, bid
    if not cfg.enabled or fill is None or fill.symbol != intent.symbol:
        return intent, None
    if float(now_mono) - fill.mono > cfg.cooldown_s:
        return intent, None
    side, bound = reverse_cap_price(
        fill,
        tick=tick,
        min_edge_bps=cfg.required_edge_bps,
        ban_ticks=cfg.ban_ticks,
    )
    blocked: list[float] = []
    if side == "buy":
        safe = [layer for layer in intent.bids if layer.price <= bound + 1e-12]
        blocked = [layer.price for layer in intent.bids if layer.price > bound + 1e-12]
        intent.bids = safe
    elif side == "sell":
        safe = [layer for layer in intent.asks if layer.price >= bound - 1e-12]
        blocked = [layer.price for layer in intent.asks if layer.price < bound - 1e-12]
        intent.asks = safe
    if not blocked:
        return intent, None
    intent.reason = f"{intent.reason}+antifarm" if intent.reason else "antifarm"
    age = float(now_mono) - fill.mono
    return intent, (
        f"side={side} fill_side={fill.side} fill_px={fill.price:.8g} "
        f"proposed_px={blocked[0]:.8g} required_edge_bps={cfg.required_edge_bps:.2f} "
        f"bound={bound:.8g} age_s={age:.3f} blocked={len(blocked)}"
    )

__all__ = [
    "EngineConfig",
    "MarketMakerEngine",
    "QuoteIntent",
    "InstrumentSpec",
    "default_spain_symbols",
    "band_mode",
    "build_delta_state",
    "hedge_side",
    "select_portfolio",
    "soft_band_coin",
    "soft_hard_bands",
    "target_flatten_sizes",
    "FlattenConfig",
    "reserve_hedge_side_clips",
    "AntifarmConfig",
    "LastFill",
    "apply_antifarm",
    "opposite_side",
    "reverse_cap_price",
    "reverse_gross_edge_bps",
    "unsafe_reverse",
]
