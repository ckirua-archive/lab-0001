"""join_as quote placement with fee floor + kalman_sleeve_ou pair skew."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from kraken_mm.strategy.as_quote import fee_floor_bps, join_half_spread_bps
from kraken_mm.strategy.engine import (
    BP,
    EngineConfig,
    MarketMakerEngine,
    tick_ceil,
    tick_floor,
    _join_bbo_ask,
    _join_bbo_bid,
)
from kraken_mm.strategy.instruments import catalog_from_symbols
from kraken_mm.strategy.pair_residual import (
    PairResidualEpoch,
    apply_pair_residual_intent,
    compute_kalman_sleeve_ou_epoch,
)

BTC_SYMBOL = "PF_XBTUSD"
ETH_SYMBOL = "PF_ETHUSD"


@dataclass(frozen=True)
class PairQuoteConfig:
    maker_fee_bps: float = 2.0
    fee_buffer_bps: float = 1.0
    book_join_buffer_bps: float = 0.5
    max_book_spread_bps: float = 25.0
    clip_btc: float = 0.0001
    clip_eth: float = 0.002
    max_pos_btc: float = 0.0005
    max_pos_eth: float = 0.006
    hard_btc: float = 0.0004
    hard_eth: float = 0.004
    equity_usd: float = 500.0
    Br_usd: float = 70.0
    quote_interval_s: float = 2.0


@dataclass
class QuoteSnapshot:
    ts: float
    instrument: str
    underlying: str
    bid_px: float
    ask_px: float
    mid: float
    book_spread_bps: float
    half_bps: float
    fee_floor_bps: float
    bid_dist_bps: float
    ask_dist_bps: float
    skew_bps: float
    pair_skew_bps: float
    reason: str


def _engine_for(
    symbol: str,
    cfg: PairQuoteConfig,
    *,
    portfolio_skew_bps: float = 0.0,
) -> MarketMakerEngine:
    spec = catalog_from_symbols([symbol])[0]
    is_btc = symbol == BTC_SYMBOL
    ecfg = EngineConfig(
        quote_model="join_as",
        max_layers=1,
        maker_fee_bps=cfg.maker_fee_bps,
        fee_buffer_bps=cfg.fee_buffer_bps,
        clip_coin=cfg.clip_btc if is_btc else cfg.clip_eth,
        max_position_coin=cfg.max_pos_btc if is_btc else cfg.max_pos_eth,
        max_net_delta_coin=cfg.hard_btc if is_btc else cfg.hard_eth,
        soft_net_delta_coin=(cfg.hard_btc if is_btc else cfg.hard_eth) * 0.6,
        inventory_skew_bps=5.0,
        portfolio_skew_bps=portfolio_skew_bps,
        max_book_spread_bps=cfg.max_book_spread_bps,
        book_join_buffer_bps=cfg.book_join_buffer_bps,
        as_kappa=0.17,
        as_kappa_width=False,
    )
    return MarketMakerEngine(ecfg), spec


def compute_pair_quotes(
    *,
    ts: float,
    btc_bid: float,
    btc_ask: float,
    btc_mid: float,
    eth_bid: float,
    eth_ask: float,
    eth_mid: float,
    pos_btc: float,
    pos_eth: float,
    net_delta_usd: float,
    epoch: PairResidualEpoch | None,
    cfg: PairQuoteConfig,
) -> tuple[QuoteSnapshot, QuoteSnapshot]:
    """Return quote snapshots for both legs after join_as + worsen-only pair skew."""
    floor = fee_floor_bps(cfg.maker_fee_bps, cfg.fee_buffer_bps)
    out: list[QuoteSnapshot] = []

    for symbol, und, bid, ask, mid, pos in (
        (BTC_SYMBOL, "XBT", btc_bid, btc_ask, btc_mid, pos_btc),
        (ETH_SYMBOL, "ETH", eth_bid, eth_ask, eth_mid, pos_eth),
    ):
        eng, spec = _engine_for(symbol, cfg)
        eq_coin = cfg.equity_usd / mid if mid > 0 else 0.0
        net_delta_coin = net_delta_usd / mid if mid > 0 else 0.0
        intent = eng.compute_quotes(
            spec,
            bid=bid,
            ask=ask,
            spot=mid,
            position_size=pos,
            n_instruments=2,
            portfolio_net_delta=net_delta_coin,
            equity_coin=eq_coin,
        )
        pair_skew = 0.0
        if epoch is not None:
            intent, pair_skew = apply_pair_residual_intent(intent, epoch, und)

        bid_px = ask_px = 0.0
        if intent.bids:
            bid_px = float(intent.bids[0].price)
        elif bid > 0:
            bid_px = _join_bbo_bid(
                mid=mid,
                best_bid=bid,
                best_ask=ask,
                fee_floor_bps=floor,
                tick=float(spec.tick_size),
            )
        if intent.asks:
            ask_px = float(intent.asks[0].price)
        elif ask > 0:
            ask_px = _join_bbo_ask(
                mid=mid,
                best_bid=bid,
                best_ask=ask,
                fee_floor_bps=floor,
                tick=float(spec.tick_size),
            )

        book_spread_bps = (ask - bid) / mid * 1e4 if mid > 0 and ask > bid else 0.0
        half_bps = join_half_spread_bps(
            fee_floor=floor,
            book_spread_bps=book_spread_bps,
            join_buffer_bps=cfg.book_join_buffer_bps,
        )
        bid_dist = (mid - bid_px) / mid * 1e4 if mid > 0 and bid_px > 0 else 0.0
        ask_dist = (ask_px - mid) / mid * 1e4 if mid > 0 and ask_px > 0 else 0.0

        out.append(
            QuoteSnapshot(
                ts=ts,
                instrument=symbol,
                underlying=und,
                bid_px=bid_px,
                ask_px=ask_px,
                mid=mid,
                book_spread_bps=book_spread_bps,
                half_bps=half_bps,
                fee_floor_bps=floor,
                bid_dist_bps=bid_dist,
                ask_dist_bps=ask_dist,
                skew_bps=float(getattr(intent, "skew_bps", 0.0) or 0.0),
                pair_skew_bps=pair_skew,
                reason=str(getattr(intent, "reason", "") or ""),
            )
        )
    return out[0], out[1]


def build_epoch_from_inventory(
    *,
    delta_btc_usd: float,
    delta_eth_usd: float,
    beta: float,
    kappa_ou: float,
    ts: float,
    epoch_i: int,
    cfg: PairQuoteConfig,
) -> PairResidualEpoch:
    return compute_kalman_sleeve_ou_epoch(
        delta_btc_usd=delta_btc_usd,
        delta_eth_usd=delta_eth_usd,
        beta=beta,
        kappa_ou=kappa_ou,
        Br_usd=cfg.Br_usd,
        ts_unix=ts,
        epoch=epoch_i,
        shadow=True,
    )
