"""Sim loop: portfolio select → quote → paper fill → soft/hard flatten.

Modes:
  - offline synthetic books (default ``--sim``)
  - public REST BBO + paper fills (``--sim --public``) — still LIVE=0
  - continuous public/paper (``--sim --public --loop``) for systemd journal follow
"""

from __future__ import annotations

import json
import logging
import signal
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from kraken_mm.config import MmConfig, assert_paper_only
from kraken_mm.liq_feed import LiqReversalFeed, liq_reversal_enabled
from kraken_mm.strategy.clip_pace import (
    ClipPaceConfig,
    ClipPaceState,
    apply_clip_pace,
    effective_clip_coin,
    record_clip_pace_fill,
)
from kraken_mm.strategy.engine import EngineConfig, MarketMakerEngine, QuoteIntent
from kraken_mm.strategy.instruments import InstrumentSpec, group_by_underlying
from kraken_mm.strategy.portfolio import select_portfolio, target_flatten_sizes
from kraken_mm.strategy.risk import FlattenConfig
from kraken_mm.strategy.venue import snap_flatten_deltas, snap_up
from kraken_mm.sim.gateway import HybridBookFeed, SimAccount, SyntheticBookFeed

log = logging.getLogger("kraken_mm.sim")

# Set by SIGTERM/SIGINT so the continuous loop can exit cleanly.
_STOP = False


def _request_stop(signum: int, _frame: Any) -> None:
    global _STOP
    _STOP = True
    log.info("stop requested signal=%s", signum)


@dataclass
class SimStepResult:
    step: int
    t: float
    intents: list[dict[str, Any]] = field(default_factory=list)
    fills: int = 0
    flatten_events: int = 0
    nets: dict[str, float] = field(default_factory=dict)
    positions: dict[str, float] = field(default_factory=dict)


@dataclass
class SimSummary:
    steps: int
    total_fills: int
    flatten_events: int
    final_positions: dict[str, float]
    final_nets: dict[str, float]
    symbols: list[str]
    live: bool = False
    mode: str = "sim"
    md_source: str = "synthetic"
    md_sources: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _engine_cfg(cfg: MmConfig) -> EngineConfig:
    soft, hard = cfg.soft_hard()
    return EngineConfig(
        max_layers=cfg.max_layers,
        quote_bps=cfg.quote_bps,
        maker_fee_bps=cfg.maker_fee_bps,
        fee_buffer_bps=cfg.fee_buffer_bps,
        clip_coin=cfg.clip_coin,
        max_position_coin=cfg.max_position_coin,
        max_net_delta_coin=hard,
        soft_net_delta_coin=soft,
        soft_net_delta_frac=cfg.soft_net_delta_frac,
        inventory_skew_bps=getattr(cfg, "inventory_skew_bps", 5.0),
        portfolio_skew_bps=getattr(cfg, "portfolio_skew_bps", 8.0),
        max_book_spread_bps=cfg.max_book_spread_bps,
        max_book_spread_bps_by_symbol=dict(
            getattr(cfg, "max_book_spread_bps_by_symbol", {}) or {}
        ),
        wide_book_opportunistic_bps=float(
            getattr(cfg, "wide_book_opportunistic_bps", 55.0) or 0.0
        ),
        book_join_buffer_bps=cfg.book_join_buffer_bps,
        quote_model=getattr(cfg, "quote_model", "join_as"),
        as_gamma=getattr(cfg, "as_gamma", 0.1),
        as_kappa=getattr(cfg, "as_kappa", 0.17),
        as_horizon_s=getattr(cfg, "as_horizon_s", 3600.0),
        as_sigma=getattr(cfg, "as_sigma", 0.4),
        as_max_shift_bps=getattr(cfg, "as_max_shift_bps", 25.0),
        as_use_vol_term=getattr(cfg, "as_use_vol_term", True),
        as_kappa_width=bool(getattr(cfg, "as_kappa_width", True)),
        layer_offset_bps=tuple(getattr(cfg, "layer_offset_bps", ()) or ()),
        min_layer_sep_bps=float(getattr(cfg, "min_layer_sep_bps", 0.0) or 0.0),
        l0_inv_widen_bps=float(getattr(cfg, "l0_inv_widen_bps", 0.0) or 0.0),
        early_soft_frac=float(getattr(cfg, "early_soft_frac", 0.0) or 0.0),
        max_same_side_non_ro=int(getattr(cfg, "max_same_side_non_ro", 0) or 0),
        inv_outer_first=bool(getattr(cfg, "inv_outer_first", False)),
        toxic_inv_withdraw=bool(getattr(cfg, "toxic_inv_withdraw", False)),
        strict_flat_early_soft=bool(getattr(cfg, "strict_flat_early_soft", False)),
        pct_lim_long=float(getattr(cfg, "pct_lim_long", 0.5)),
        pct_lim_short=float(getattr(cfg, "pct_lim_short", 1.0)),
    )


def _spots_from_books(books: dict[str, Any], selected: list[InstrumentSpec]) -> dict[str, float]:
    """Best-effort underlying spot from perp mid, else any mid for that und."""
    by_und = group_by_underlying(selected)
    out: dict[str, float] = {}
    for und, insts in by_und.items():
        perp = next((i for i in insts if i.is_perp), None)
        if perp and perp.symbol in books:
            out[und] = float(books[perp.symbol].mid)
            continue
        for i in insts:
            if i.symbol in books:
                out[und] = float(books[i.symbol].mid)
                break
    return out


def run_sim(cfg: MmConfig | None = None, *, verbose: bool = False) -> SimSummary:
    """Run multi-name MM sim (synthetic or public MD). Refuses live flags.

    With ``cfg.continuous`` (CLI ``--loop`` / ``KRAKEN_MM_LOOP=1``), polls until
    SIGTERM/SIGINT. Finite ``sim_steps`` is used only when continuous is false.
    """
    global _STOP
    cfg = cfg or MmConfig.from_env()
    assert_paper_only(cfg)
    _STOP = False

    catalog = cfg.instrument_catalog()
    by_und = group_by_underlying(catalog)
    selected: list[InstrumentSpec] = []
    reasons: dict[str, str] = {}
    for und, insts in by_und.items():
        picked, reason = select_portfolio(
            insts,
            mode=cfg.portfolio_mode,
            max_n=cfg.portfolio_max_n,
            min_names=min(cfg.portfolio_min_names, len(insts)),
            underlying=und,
        )
        reasons[und] = reason
        selected.extend(picked)
    if not selected:
        raise RuntimeError(f"empty portfolio: {reasons}")

    account = SimAccount(equity_usd=cfg.equity_usd)
    if cfg.use_public_md:
        feed: SyntheticBookFeed | HybridBookFeed = HybridBookFeed(
            selected,
            seed=cfg.seed,
            poll_trades=cfg.public_poll_trades,
            half_spread_bps=1.5,
        )
        md_label = "public+hybrid"
        fill_prob = 0.05  # public path prefers BBO/trade-through
        mode_name = "public" if cfg.mode == "public" else "sim_public"
    else:
        feed = SyntheticBookFeed(selected, seed=cfg.seed, half_spread_bps=1.5)
        md_label = "synthetic"
        fill_prob = 0.35
        mode_name = cfg.mode

    if cfg.continuous:
        mode_name = f"{mode_name}_loop"

    pace_cfg = ClipPaceConfig.from_env()
    pace_state = ClipPaceState()
    base_clip = float(cfg.clip_coin)
    eff_clip = effective_clip_coin(base_clip, pace_cfg)
    eng_cfg = _engine_cfg(cfg)
    if pace_cfg.enabled and abs(eff_clip - base_clip) > 1e-15:
        eng_cfg = replace(eng_cfg, clip_coin=eff_clip)
    engine = MarketMakerEngine(eng_cfg)
    flatten_cfg = FlattenConfig.from_env()
    if pace_cfg.enabled:
        log.info(
            "clip_pace ON (B_clip_schedule) base_clip=%.6g eff_clip=%.6g "
            "mult=%.3f band_cap=%s band_bps=%.1f window_s=%.1f "
            "band_max_mult=%.2f flow_trail=%s trail_bps=%.1f — "
            "enter slower; do not reload same price level until max size",
            base_clip,
            eff_clip,
            pace_cfg.clip_mult,
            int(pace_cfg.band_cap),
            pace_cfg.band_bps,
            pace_cfg.band_window_s,
            pace_cfg.band_max_mult,
            int(pace_cfg.flow_trail),
            pace_cfg.trail_bps,
        )

    liq: LiqReversalFeed | None = None
    if (
        liq_reversal_enabled()
        or bool(getattr(cfg, "liq_reversal", False))
        or bool(getattr(cfg, "liq_reversal_apply_paper", False))
    ):
        liq = LiqReversalFeed()
        liq.start()
        log.info(
            "liq_reversal paper feed src=%s apply=%s sparse=%s",
            liq.source,
            int(liq.apply),
            int(liq.cfg.sparse.enabled),
        )

    total_fills = 0
    flatten_events = 0
    last_flatten_t = -1e9
    history: list[SimStepResult] = []

    # Pre-seed BTC above hard fuse so short offline runs exercise flatten.
    # Skip for continuous/public long poll — start flat for journal following.
    soft0, hard0 = cfg.soft_hard()
    if (
        not cfg.continuous
        and not cfg.use_public_md
        and hard0 > 0
        and any(s.symbol == "PF_XBTUSD" for s in selected)
    ):
        # A venue position is always a whole number of lots; seeding a fraction
        # of one would let the sim reduce risk in sizes Kraken would reject.
        seed_decimals = next(
            (s.size_decimals for s in selected if s.symbol == "PF_XBTUSD"), 4
        )
        account.positions["PF_XBTUSD"] = snap_up(hard0 * 1.15, seed_decimals)

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)
    if cfg.continuous:
        signal.signal(signal.SIGTERM, _request_stop)
        signal.signal(signal.SIGINT, _request_stop)
        log.info(
            "kraken_mm continuous start live=0 md=%s symbols=%s poll_s=%.3f",
            md_label,
            [s.symbol for s in selected],
            cfg.public_poll_sleep_s if cfg.use_public_md else cfg.sim_dt_s,
        )

    step = 0
    try:
        while True:
            if cfg.continuous and _STOP:
                break
            if not cfg.continuous and step >= cfg.sim_steps:
                break

            books = feed.step(cfg.sim_dt_s)
            if cfg.use_public_md:
                spots = _spots_from_books(books, selected)
                if isinstance(feed, HybridBookFeed):
                    for und, px in spots.items():
                        feed.update_spot(und, px)
                if cfg.public_poll_sleep_s > 0:
                    time.sleep(cfg.public_poll_sleep_s)
            else:
                spots = feed.spots()

            if cfg.continuous and _STOP:
                break

            last_trades: dict[str, float] = {}
            if isinstance(feed, HybridBookFeed):
                last_trades = feed.last_trades()
            else:
                last_trades = {s: b.last for s, b in books.items() if b.last > 0}

            intents: list[QuoteIntent] = []
            flatten_this = 0

            for und, insts in group_by_underlying(selected).items():
                names = [i.symbol for i in insts]
                net = account.net_for(names)
                soft, hard = cfg.soft_hard()
                if hard > 0 and abs(net) >= hard and flatten_cfg.enabled:
                    if (feed.t - last_flatten_t) >= flatten_cfg.cooldown_s:
                        sizes = {n: account.position(n) for n in names}
                        deltas = target_flatten_sizes(
                            names, sizes, target_abs_net=soft * 0.5, min_clip=cfg.clip_coin
                        )
                        # Model the venue lot: an unsnapped delta is an
                        # invalidSize reject live, and sub-lot residue is
                        # untradeable dust — not a fill.
                        deltas = snap_flatten_deltas(
                            deltas,
                            sizes,
                            size_decimals={i.symbol: i.size_decimals for i in insts},
                        )
                        marks = {n: books[n].mid for n in names if n in books}
                        account.cancel_all()
                        fills = account.apply_flatten(deltas, marks, feed.t)
                        flatten_this += 1
                        flatten_events += 1
                        last_flatten_t = feed.t
                        total_fills += len(fills)
                        net = account.net_for(names)
                        if verbose:
                            log.info("flatten und=%s net=%.6g deltas=%s", und, net, deltas)

                n_inst = len(insts)
                spot = float(spots.get(und, 0.0))
                equity_coin = (cfg.equity_usd / spot) if spot > 0 else None
                liq_decision = None
                if liq is not None:
                    try:
                        liq.poll()
                    except Exception:
                        log.warning(
                            "liq_reversal poll failed und=%s", und, exc_info=True
                        )
                    try:
                        mid_und = float(spot) if spot > 0 else None
                        liq_decision = liq.evaluate(
                            und, now=time.time(), mid=mid_und
                        )
                        liq.maybe_log(und, liq_decision)
                    except Exception:
                        log.warning(
                            "liq_reversal evaluate failed und=%s", und, exc_info=True
                        )
                        liq_decision = None
                for inst in insts:
                    book = books.get(inst.symbol)
                    if book is None:
                        continue
                    intent = engine.compute_quotes(
                        inst,
                        bid=book.bid,
                        ask=book.ask,
                        spot=spot,
                        position_size=account.position(inst.symbol),
                        n_instruments=n_inst,
                        portfolio_net_delta=net,
                        equity_coin=equity_coin,
                    )
                    if pace_cfg.enabled:
                        mid_px = float(book.mid) if book.mid > 0 else float(spot)
                        intent, pace_note = apply_clip_pace(
                            intent,
                            pace_state,
                            cfg=pace_cfg,
                            mid=mid_px,
                            tick=float(inst.tick_size),
                            clip_coin=eff_clip,
                            now=float(feed.t),
                        )
                        if pace_note:
                            log.info(
                                "clip_pace symbol=%s mid=%.4f clip=%.6g %s "
                                "reason=%s",
                                inst.symbol,
                                mid_px,
                                eff_clip,
                                pace_note,
                                intent.reason,
                            )
                    if liq is not None and liq_decision is not None:
                        try:
                            intent, liq_note = liq.apply_intent(intent, liq_decision)
                            if liq_note:
                                log.info(
                                    "liq_reversal apply symbol=%s und=%s "
                                    "regime=%s note=%s",
                                    inst.symbol,
                                    und,
                                    liq_decision.regime,
                                    liq_note,
                                )
                        except Exception:
                            log.warning(
                                "liq_reversal apply failed symbol=%s und=%s",
                                inst.symbol,
                                und,
                                exc_info=True,
                            )
                    intents.append(intent)
                    if intent.flatten_required or intent.cancel_all:
                        account.cancel_all()
                    elif intent.cancel_instrument or intent.no_trade:
                        account.cancel_symbol(inst.symbol)
                    else:
                        account.replace_quotes(intent)

            fills = account.match_touch(
                books,
                feed.t,
                fill_prob=fill_prob,
                rng=feed.rng,
                last_trades=last_trades,
            )
            if pace_cfg.enabled and fills:
                for fill in fills:
                    record_clip_pace_fill(
                        pace_state,
                        side=fill.side,
                        price=fill.price,
                        size=fill.size,
                        ts=float(fill.ts),
                        reduce_only=bool(fill.reduce_only),
                    )
                    log.info(
                        "clip_pace fill %s %s@%.8g sz=%.6g reason=%s "
                        "recent_n=%d",
                        fill.side,
                        fill.symbol,
                        fill.price,
                        fill.size,
                        fill.reason,
                        len(pace_state.recent),
                    )
            total_fills += len(fills)

            nets = {
                und: account.net_for([i.symbol for i in insts])
                for und, insts in group_by_underlying(selected).items()
            }
            rec = SimStepResult(
                step=step,
                t=feed.t,
                intents=[
                    {
                        "symbol": i.symbol,
                        "reason": i.reason,
                        "band": i.band,
                        "bids": len(i.bids),
                        "asks": len(i.asks),
                        "flatten": i.flatten_required,
                    }
                    for i in intents
                ],
                fills=len(fills),
                flatten_events=flatten_this,
                nets=nets,
                positions=dict(account.positions),
            )
            history.append(rec)
            if len(history) > 50:
                history = history[-50:]

            # Continuous: heartbeat every step so journalctl -f stays alive.
            # Finite+verbose: sparse like before.
            sparse = verbose and (step % 10 == 0 or fills or flatten_this)
            if cfg.continuous or sparse:
                mids = {
                    s.symbol: round(float(books[s.symbol].mid), 2)
                    for s in selected
                    if s.symbol in books
                }
                log.info(
                    "tick step=%d nets=%s fills=%d resting=%d mids=%s md=%s",
                    step,
                    {k: round(v, 6) for k, v in nets.items()},
                    len(fills),
                    len(account.orders),
                    mids,
                    getattr(feed, "source_by_symbol", {}),
                )

            step += 1
    finally:
        if liq is not None:
            try:
                liq.stop()
            except Exception:
                pass
        if cfg.continuous:
            signal.signal(signal.SIGTERM, prev_sigterm)
            signal.signal(signal.SIGINT, prev_sigint)

    final_nets = {
        und: account.net_for([i.symbol for i in insts])
        for und, insts in group_by_underlying(selected).items()
    }
    sources = dict(getattr(feed, "source_by_symbol", {s.symbol: md_label for s in selected}))
    summary = SimSummary(
        steps=step,
        total_fills=total_fills,
        flatten_events=flatten_events,
        final_positions={k: round(v, 8) for k, v in account.positions.items()},
        final_nets={k: round(v, 8) for k, v in final_nets.items()},
        symbols=[s.symbol for s in selected],
        live=False,
        mode=mode_name,
        md_source=md_label,
        md_sources=sources,
    )
    summary_path_extra = {"portfolio_reasons": reasons, "history_tail": [asdict(h) for h in history[-3:]]}
    if verbose or cfg.continuous:
        log.info("summary %s", json.dumps({**summary.to_dict(), **summary_path_extra}, indent=2))
    return summary
