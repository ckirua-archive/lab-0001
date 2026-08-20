"""CLI multipair stink runner — paper or gated LIVE Kraken spot.

Default research profile: ``vol5_lb48_lvn`` on 7 pairs, $100 risk, global max1.

Paper::

    python -m stink_quoter.live.runner --paper --cycles 3

Live (real post-only GTC buys + market exits). Requires ALL of:
``--live``, ``STINK_LIVE=1``, ``STINK_LIVE_ORDERS=1``.

    STINK_LIVE=1 STINK_LIVE_ORDERS=1 python -m stink_quoter.live.runner --live

Kill switch: ``STINK_KILL=1`` cancels all and idles.
Max daily loss: ``STINK_MAX_DAILY_LOSS_USD`` (default 15).
Max open orders: ``STINK_MAX_OPEN_ORDERS`` (default 7).

Public market WS (ticker/book mids + 1m ohlc/trade): on by default;
``STINK_SPOT_PUBLIC_WS=0`` forces REST-only tickers/bars. When WS is healthy,
armed/holding poll targets ~2–3s with a floor (``STINK_SPOT_WS_POLL_FLOOR_S``);
idle uses full ``poll_idle`` sleep — ticker floods must not collapse the loop.

OHLC REST: seed once at startup when ``STINK_SPOT_OHLC_SEED_REST=1`` (default).
Steady state builds 1m bars from WS — no ``client.ohlc`` / trades REST.
Optional kill-switch fallback: ``STINK_SPOT_OHLC_REST_FALLBACK=1`` (default off).

Account note: this host funds **USDC** — live defaults to USDC pairs
(XBTUSDC, …). HYPE has no USDC market; skipped unless ZUSD is funded.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

log = logging.getLogger("stink_quoter.live.runner")


def _load_dotenv() -> None:
    env_path = Path.home() / ".env"
    if not env_path.is_file():
        return
    try:
        for line in env_path.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k, v = k.strip(), v.strip().strip("'").strip('"')
            os.environ.setdefault(k, v)
    except OSError:
        pass


def _setup_logging(verbose: bool, log_file: str | None) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(path))
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )


def build_parser() -> argparse.ArgumentParser:
    from stink_quoter.live.exchange import default_live_pairs
    from stink_quoter.strategy.stink import DEFAULT_EQUITY_USD

    p = argparse.ArgumentParser(description="Stink-quoter multipair paper / live runner")
    p.add_argument(
        "--pair",
        default=None,
        help="Single-pair override (disables multipair list)",
    )
    p.add_argument(
        "--pairs",
        default=None,
        help="Comma-separated execution pairs (default: USDC-mapped research 7)",
    )
    p.add_argument(
        "--quote",
        default="USDC",
        choices=("USDC", "USD"),
        help="Map research USD names to this quote (default USDC for funded balance)",
    )
    p.add_argument("--paper", action="store_true", help="Force paper/virtual fills")
    p.add_argument("--live", action="store_true", help="Request live mode (needs env latches)")
    p.add_argument("--poll", type=float, default=15.0, help="Seconds between cycles")
    p.add_argument("--cycles", type=int, default=0, help="Stop after N cycles (0 = forever)")
    p.add_argument("--warmup-ohlc", type=int, default=200, help="Initial OHLC bars to pull")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--log-file", default=None, help="Also append logs to this path")
    p.add_argument(
        "--profile",
        default="vol5_lb48_lvn",
        choices=("vol5_lb48_lvn", "fixed_2pct"),
        help="Placement profile (default research winner)",
    )
    p.add_argument(
        "--equity",
        type=float,
        default=None,
        metavar="USD",
        help=f"Bankroll for risk sizing (default: STINK_EQUITY_USD or {DEFAULT_EQUITY_USD:g})",
    )
    p.add_argument(
        "--flat",
        action="store_true",
        help="Use flat research sizing instead of risk / $100 defaults",
    )
    p.add_argument(
        "--validate-only",
        action="store_true",
        help="In live mode, call AddOrder with validate=true (no real orders)",
    )
    p.add_argument(
        "--online",
        action="store_true",
        help="(paper) Enable online depth adapter — ignored for profile multipair",
    )
    # keep default pairs discoverable in help
    p.set_defaults(_default_pairs=default_live_pairs(quote="USDC"))
    return p


def _live_allowed() -> tuple[bool, str]:
    if os.environ.get("STINK_LIVE", "").strip() != "1":
        return False, "STINK_LIVE!=1"
    return True, "ok"


def _orders_allowed() -> tuple[bool, str]:
    if os.environ.get("STINK_LIVE_ORDERS", "").strip() != "1":
        return False, "STINK_LIVE_ORDERS!=1"
    return True, "ok"


def _kill_set() -> bool:
    return os.environ.get("STINK_KILL", "").strip() in ("1", "true", "TRUE", "yes")


def _bars_refresh_due(
    last_mono: float,
    *,
    now_mono: float,
    interval_s: float,
) -> bool:
    """True when optional REST OHLC fallback should run (slow cadence).

    Cap: at most once per ``interval_s`` (default 15s ≈ once per new 1m bar).
    Unused in steady state when WS bars are healthy and fallback is off.
    """
    if last_mono <= 0.0:
        return True
    return (now_mono - last_mono) >= max(1.0, float(interval_s))


def _steady_state_rest_ohlc_allowed(
    *,
    rest_fallback: bool,
    bars_ok: bool,
    last_mono: float,
    now_mono: float,
    interval_s: float,
) -> bool:
    """Steady-state REST OHLC only when fallback is enabled and WS bars are bad."""
    if not rest_fallback:
        return False
    if bars_ok:
        return False
    return _bars_refresh_due(last_mono, now_mono=now_mono, interval_s=interval_s)


# At most one "WS bars unhealthy" warning per pair in this window.
_BARS_UNHEALTHY_LOG_INTERVAL_S = 300.0


def _log_bars_unhealthy(
    pair: str,
    age_s: float,
    *,
    now_mono: float,
    last_log_mono: dict[str, float],
    interval_s: float = _BARS_UNHEALTHY_LOG_INTERVAL_S,
) -> None:
    prev = last_log_mono.get(pair, 0.0)
    if prev > 0.0 and (now_mono - prev) < max(1.0, float(interval_s)):
        return
    last_log_mono[pair] = now_mono
    log.warning(
        "WS bars unhealthy pair=%s age=%.1fs; skip arming",
        pair,
        age_s,
    )


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return float(raw)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return int(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _resolve_pairs(args: argparse.Namespace) -> list[str]:
    from stink_quoter.live.exchange import default_live_pairs, research_to_execution_pair

    if args.pair:
        return [research_to_execution_pair(args.pair, quote=args.quote)]
    if args.pairs:
        return [p.strip() for p in args.pairs.split(",") if p.strip()]
    return default_live_pairs(quote=args.quote)


def _build_params(args: argparse.Namespace):
    from stink_quoter.live.engine import vol5_lb48_lvn_params
    from stink_quoter.strategy.multipair import multipair_paper_params
    from stink_quoter.strategy.stink import equity_from_env, tuned_params

    equity = float(args.equity) if args.equity is not None else equity_from_env()
    if args.profile == "vol5_lb48_lvn":
        params = vol5_lb48_lvn_params(equity_usd=equity)
    else:
        params = multipair_paper_params(equity_usd=equity)
    if args.flat:
        params = tuned_params().with_updates(
            equity_usd=equity,
            placement_mode=params.placement_mode,
            info_bar_kind=params.info_bar_kind,
            tick_n=params.tick_n,
            volume_v=params.volume_v,
            profile_lookback_bars=params.profile_lookback_bars,
            profile_bin_mode=params.profile_bin_mode,
            profile_bin_size=params.profile_bin_size,
            profile_min_depth=params.profile_min_depth,
            profile_max_depth=params.profile_max_depth,
            max_base_qty=None,
        )
    exit_hz = os.environ.get("STINK_EXIT_HORIZON_M", "").strip()
    if exit_hz:
        params = params.with_updates(exit_horizon_m=int(exit_hz))
    return params


def _cycle_wait(
    *,
    ws,
    quote_policy,
    rate_clients: list,
    armed: bool,
    holding: bool,
    floor_s: float,
    cycle_started: float,
    log: logging.Logger,
) -> float:
    """Sleep until next cycle.

    Idle (flat book, no inventory): honor full ``poll_idle`` — do **not** early-wake
    on every WS ticker (9 pairs spam wakes and spins the loop at tens of Hz).

    Armed/holding: enforce ``floor_s``, then allow WS wake up to the adaptive delay
    so quotes can react without busy-looping.
    """
    from stink_quoter.live.quote_policy import resolve_poll_delay

    delay = 0.0
    for client in rate_clients:
        delay = max(
            delay,
            resolve_poll_delay(
                quote_policy,
                client,
                armed=armed,
                holding=holding,
            ),
        )
    if not rate_clients:
        delay = resolve_poll_delay(
            quote_policy, None, armed=armed, holding=holding
        )

    elapsed = time.monotonic() - cycle_started
    early_wake = bool(armed or holding)
    if not early_wake:
        remain = max(0.0, float(delay) - elapsed)
        if remain > 0:
            time.sleep(remain)
        return float(delay)

    delay = max(float(floor_s), float(delay))
    pad = max(0.0, float(floor_s) - elapsed)
    if pad > 0:
        time.sleep(pad)
    remain = max(0.0, delay - max(elapsed, float(floor_s)))
    ws_ok = ws is not None and ws.is_healthy()
    if remain > 0:
        try:
            from stink_quoter.gateway import shm_binder

            if shm_binder.notify_ring_available():
                shm_binder.wait_cycle_notifications(
                    remain=remain,
                    armed=armed,
                    holding=holding,
                    ws=ws,
                    ws_ok=ws_ok,
                )
            elif ws_ok:
                ws.wait(remain)
            else:
                time.sleep(remain)
        except Exception:
            if ws_ok:
                ws.wait(remain)
            elif remain > 0:
                time.sleep(remain)
    if ws is not None and not ws_ok:
        log.debug(
            "ws unhealthy; REST pacing poll=%.1fs status=%s",
            delay,
            ws.status(),
        )
    return delay


def run_loop(args: argparse.Namespace) -> int:
    from stink_quoter.gateway.factory import (
        fetch_asset_pairs,
        gateway_enabled,
        make_spot_private,
        make_spot_public,
    )
    from stink_quoter.live.broker import LiveBroker
    from stink_quoter.live.engine import LiveExecPolicy, MultipairEngine
    from stink_quoter.live.exchange import resolve_tradeable_pairs
    from stink_quoter.live.kraken_rest import is_rate_limit_error
    from stink_quoter.live.quote_policy import (
        is_rate_limited,
        load_quote_policy,
        resolve_poll_delay,
    )

    paper_flag = bool(args.paper) and not args.live
    live_requested = bool(args.live)
    real_orders = False
    validate_only = bool(args.validate_only)

    if live_requested:
        ok, why = _live_allowed()
        if not ok:
            log.error("Refusing --live: %s. Use paper or set STINK_LIVE=1.", why)
            return 2
        ok_ord, why_ord = _orders_allowed()
        if not ok_ord:
            log.error("Refusing live orders: %s.", why_ord)
            return 2
        real_orders = True
    elif paper_flag or not live_requested:
        real_orders = False

    # Default: if neither flag, paper (safe). systemd live unit passes --live.
    if not args.live and not args.paper:
        log.info("No --live/--paper flag; defaulting to paper")
        real_orders = False

    params = _build_params(args)
    pairs = _resolve_pairs(args)
    max_daily_loss = _env_float("STINK_MAX_DAILY_LOSS_USD", 15.0)
    max_open_orders = _env_int("STINK_MAX_OPEN_ORDERS", 7)
    use_ws = _env_bool("STINK_SPOT_PUBLIC_WS", True)
    quote_policy = load_quote_policy(poll_active_s=float(args.poll))
    # Min seconds between armed/holding cycles even if WS ticker wakes fire.
    floor_s = max(1.0, _env_float("STINK_SPOT_WS_POLL_FLOOR_S", 2.0))
    if use_ws:
        # Prefer ~2–3s when armed/holding once WS supplies mids; idle stays slow.
        # Env STINK_POLL_* still wins when set; explicit non-default --poll wins for active.
        ws_overrides: dict[str, float] = {}
        if not os.environ.get("STINK_POLL_ACTIVE_S", "").strip():
            if abs(float(args.poll) - 15.0) < 1e-9:
                ws_overrides["poll_active_s"] = _env_float("STINK_SPOT_WS_POLL_ACTIVE_S", 3.0)
        if not os.environ.get("STINK_POLL_HOLDING_S", "").strip():
            ws_overrides["poll_holding_s"] = _env_float("STINK_SPOT_WS_POLL_HOLDING_S", 2.5)
        if ws_overrides:
            quote_policy = replace(quote_policy, **ws_overrides)

    private = None
    balances: dict[str, float] = {}
    if real_orders:
        private = make_spot_private()
        balances = private.balance()
        nz = {k: v for k, v in balances.items() if abs(v) > 1e-12}
        log.info(
            "balances (non-zero): %s via=%s",
            {k: round(v, 8) for k, v in nz.items()},
            "gateway" if gateway_enabled() else "direct",
        )

    metas = fetch_asset_pairs(pairs)
    if real_orders:
        ok_pairs, notes = resolve_tradeable_pairs(pairs, balances, metas)
        for n in notes:
            log.warning("pair filter: %s", n)
        if not ok_pairs:
            log.error("No tradeable pairs after balance/meta filter — aborting")
            return 3
        pairs = ok_pairs
    else:
        # paper: keep pairs that exist on exchange
        pairs = [p for p in pairs if p in metas]
        if not pairs:
            log.error("No known pairs")
            return 3

    pair_meta = {p: metas[p] for p in pairs if p in metas}
    # Also index by pair_key
    for p, m in list(pair_meta.items()):
        pair_meta[m.pair_key] = m
        pair_meta[m.altname] = m

    btc_ref = "XBTUSDC" if "XBTUSDC" in pairs else ("XBTUSD" if "XBTUSD" in pairs else pairs[0])
    min_hold_s = _env_float("STINK_MIN_HOLD_S", 45.0)
    exit_trail_arm_delay_s = _env_float("STINK_EXIT_TRAIL_ARM_DELAY_S", 60.0)
    exec_policy = LiveExecPolicy(
        min_hold_s=min_hold_s,
        exit_trail_arm_delay_s=exit_trail_arm_delay_s,
    )
    engine = MultipairEngine(
        params,
        pairs,
        pair_meta=pair_meta,
        btc_ref_pair=btc_ref,
        exec_policy=exec_policy,
    )
    log.info(
        "exec_policy min_hold_s=%.0f exit_trail_arm_delay_s=%.0f exit_min_gross_bps=%s",
        exec_policy.min_hold_s,
        exec_policy.exit_trail_arm_delay_s,
        params.exit_min_gross_bps,
    )
    client = make_spot_public()
    broker: LiveBroker | None = None
    state_path = Path(
        os.environ.get("STINK_LIVE_STATE", "").strip()
        or str(_ROOT / "logs" / "stink_live_state.json")
    )
    if real_orders and private is not None:
        from stink_quoter.live.portfolio import Portfolio

        portfolio = Portfolio.load(state_path, cancel_remainder_on_partial=True)
        broker = LiveBroker(
            private,
            engine,
            pair_meta,
            max_open_orders=max_open_orders,
            dry_validate_only=validate_only,
            portfolio=portfolio,
            state_path=state_path,
            quote_policy=quote_policy,
        )
        log.info(
            "portfolio state=%s inventory=%s entries=%d cancel_remainder_on_partial=%s",
            state_path,
            {p: round(lot.qty, 8) for p, lot in portfolio.inventory.items()},
            len(portfolio.entries),
            portfolio.cancel_remainder_on_partial,
        )

    mode = "LIVE" if real_orders else "paper"
    if real_orders and validate_only:
        mode = "LIVE_VALIDATE"

    from stink_quoter.live.ws_market import SpotWsMarketFeed

    seed_rest = _env_bool("STINK_SPOT_OHLC_SEED_REST", True)
    rest_fallback = _env_bool("STINK_SPOT_OHLC_REST_FALLBACK", False)
    bars_refresh_s = _env_float(
        "STINK_SPOT_OHLC_MIN_INTERVAL_S",
        _env_float("STINK_BARS_REFRESH_S", 15.0),
    )
    bars_stale_s = _env_float("STINK_SPOT_WS_BARS_STALE_S", 120.0)

    ws: SpotWsMarketFeed | None = None
    if use_ws:
        ws = SpotWsMarketFeed(
            pairs,
            stale_after_s=_env_float("STINK_SPOT_PUBLIC_WS_STALE_S", 8.0),
            bars_stale_after_s=bars_stale_s,
        )
        ws.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not ws.connected():
            time.sleep(0.05)
        log.info("spot WS status=%s", ws.status())
    else:
        log.info("spot WS disabled (STINK_SPOT_PUBLIC_WS=0); REST-only tickers/bars")

    log.info(
        "starting mode=%s profile=%s pairs=%s poll_active=%.1fs poll_idle=%.1fs "
        "poll_holding=%.1fs poll_floor=%.1fs amend_bps=%.1f post_only_cd=%.0fs equity=%.2f "
        "risk_bps=%.0f max_notional=%s max_pos=%d max_daily_loss=%.2f "
        "max_open_orders=%d placement=%s exit_mode=%s exit_trail=+%.0f/-%.0f "
        "exit_h=%dm ws=%s ohlc_seed_rest=%s ohlc_rest_fallback=%s",
        mode,
        args.profile,
        pairs,
        quote_policy.poll_active_s,
        quote_policy.poll_idle_s,
        quote_policy.poll_holding_s,
        floor_s,
        quote_policy.amend_bps,
        quote_policy.post_only_cooldown_s,
        params.equity_usd,
        params.risk_bps,
        params.max_notional,
        params.max_positions,
        max_daily_loss,
        max_open_orders,
        params.placement_mode,
        params.exit_mode,
        float(params.exit_trail_activate_bps or 0.0),
        float(params.exit_trail_bps or 0.0),
        params.exit_horizon_m,
        "on" if ws is not None else "off",
        "on" if seed_rest else "off",
        "on" if rest_fallback else "off",
    )

    # Seed markets — one REST OHLC/trades pass per pair (optional); then WS-only.
    last_bars_refresh_mono: dict[str, float] = {p: 0.0 for p in pairs}
    last_bars_unhealthy_log_mono: dict[str, float] = {}

    def _seed_pair(pair: str) -> None:
        market = engine.market(pair)
        if not seed_rest:
            log.info("seed skipped (STINK_SPOT_OHLC_SEED_REST=0) pair=%s", pair)
            return
        backoff = 2.0
        ohlc: list = []
        for attempt in range(6):
            try:
                ohlc = client.ohlc(pair, interval=1)
                break
            except Exception as e:
                if is_rate_limit_error(str(e)) and attempt < 5:
                    log.warning(
                        "seed OHLC TMR pair=%s attempt=%d; sleep %.1fs",
                        pair,
                        attempt + 1,
                        backoff,
                    )
                    time.sleep(backoff)
                    backoff = min(60.0, backoff * 2.0)
                    continue
                log.exception(
                    "seed OHLC failed pair=%s; waiting for WS bars",
                    pair,
                )
                ohlc = []
                break
        if args.warmup_ohlc and len(ohlc) > args.warmup_ohlc:
            ohlc = ohlc[-args.warmup_ohlc :]
        if ohlc:
            market.ingest_ohlc(ohlc)
            if ws is not None:
                ws.seed_bars(pair, ohlc)
        try:
            trades, since = client.trades(pair)
            market.ingest_trades(trades)
            market.last_trade_since = since
        except Exception as e:
            if is_rate_limit_error(str(e)):
                log.warning("seed trades TMR pair=%s; continuing with WS", pair)
            else:
                log.exception("seed trades failed pair=%s", pair)
        last_bars_refresh_mono[pair] = time.monotonic()
        log.info(
            "seeded %s bars=%d trades=%d (rest_ohlc=%d)",
            pair,
            len(market.bars),
            len(market.trades),
            len(ohlc),
        )

    for pair in pairs:
        try:
            _seed_pair(pair)
        except Exception:
            log.exception("seed failed for %s", pair)

    cycle = 0
    last_ch_snapshot_mono = 0.0
    last_ws_log_mono = 0.0
    last_md_shadow_log_mono = 0.0
    md_shadow_on = _env_bool("STINK_MD_SHADOW", False)
    if md_shadow_on:
        log.info("md_shadow ON (picows remains quote source; gateway MD ring optional)")
    try:
        while True:
            cycle += 1
            cycle_started = time.monotonic()
            armed: list[str] = []
            desired: list = []
            md_src = "rest"
            try:
                if _kill_set():
                    log.error("STINK_KILL=1 — cancelling and idling")
                    if broker:
                        broker.kill()
                    time.sleep(max(5.0, quote_policy.poll_idle_s))
                    if args.cycles and cycle >= args.cycles:
                        return 0
                    continue

                if engine.state.day_pnl <= -abs(max_daily_loss):
                    log.error(
                        "max daily loss hit day_pnl=%.4f limit=%.2f — kill",
                        engine.state.day_pnl,
                        max_daily_loss,
                    )
                    if broker:
                        broker.kill()
                    time.sleep(max(5.0, quote_policy.poll_idle_s))
                    continue

                ws_ok = ws is not None and ws.is_healthy()
                tickers = {}
                if ws_ok and ws is not None:
                    tickers = ws.tickers(pairs)
                    if len(tickers) >= max(1, len(pairs) // 2):
                        md_src = "ws"
                    else:
                        md_src = "ws+rest"

                # Ingest WS trades + OHLC bars every cycle (no REST in steady state).
                new_trades: dict = {}
                ws_trades: dict = {}
                if ws is not None:
                    ws_trades = ws.drain_trades()
                bars_rl_hot = is_rate_limited(client)
                skip_arm = False
                for pair in pairs:
                    market = engine.market(pair)
                    try:
                        need_rest_ticker = pair not in tickers or md_src != "ws"
                        if need_rest_ticker:
                            ticker = client.ticker(pair)
                            # Prefer fresher WS snap when present.
                            if pair not in tickers:
                                tickers[pair] = ticker
                            if md_src == "rest" and ws_ok:
                                md_src = "ws+rest"

                        ticks = ws_trades.get(pair) or []
                        if ticks:
                            market.ingest_trades(ticks)
                        new_trades[pair] = ticks

                        pair_bars_ok = True
                        if ws is not None:
                            ws_bars = ws.get_ohlc(pair)
                            if ws_bars:
                                market.ingest_ohlc(ws_bars)
                            pair_bars_ok = ws.bars_healthy(
                                pair, max_age_s=bars_stale_s
                            )
                            if not pair_bars_ok:
                                skip_arm = True
                                _log_bars_unhealthy(
                                    pair,
                                    ws.bars_age_s(pair),
                                    now_mono=cycle_started,
                                    last_log_mono=last_bars_unhealthy_log_mono,
                                )

                        # Zero REST OHLC after seed when WS is on (unless fallback).
                        # REST-only mode (WS off) keeps the slow refresh cadence.
                        if ws is None:
                            use_rest_bars = (not bars_rl_hot) and _bars_refresh_due(
                                last_bars_refresh_mono.get(pair, 0.0),
                                now_mono=cycle_started,
                                interval_s=bars_refresh_s,
                            )
                        else:
                            use_rest_bars = (not bars_rl_hot) and _steady_state_rest_ohlc_allowed(
                                rest_fallback=rest_fallback,
                                bars_ok=pair_bars_ok,
                                last_mono=last_bars_refresh_mono.get(pair, 0.0),
                                now_mono=cycle_started,
                                interval_s=bars_refresh_s,
                            )
                        if use_rest_bars:
                            ohlc = client.ohlc(
                                pair, interval=1, since=market.last_ohlc_since
                            )
                            market.ingest_ohlc(ohlc)
                            if ws is not None and ohlc:
                                ws.seed_bars(pair, ohlc)
                            trades, since_t = client.trades(
                                pair, since=market.last_trade_since
                            )
                            n_new = market.ingest_trades(trades)
                            if since_t is not None:
                                market.last_trade_since = since_t
                            last_bars_refresh_mono[pair] = cycle_started
                            if n_new:
                                new_trades[pair] = list(new_trades.get(pair) or []) + list(
                                    trades
                                )
                    except Exception as e:
                        if is_rate_limit_error(str(e)):
                            rl = getattr(client, "rate_limit", None)
                            note = getattr(rl, "note", None) if rl is not None else None
                            if callable(note):
                                note(str(e), cooldown_s=max(15.0, bars_refresh_s))
                            bars_rl_hot = True
                            log.warning(
                                "market poll rate-limited pair=%s; using cached bars err=%s",
                                pair,
                                e,
                            )
                        else:
                            log.exception("market poll failed pair=%s", pair)

                now = time.time()
                if broker:
                    broker.set_mids({p: t.mid for p, t in tickers.items()})
                    broker.detect_fills()
                    broker.advance_exit_orders(tickers)
                    due = engine.check_timeouts_and_stops(tickers, now=now, live=True)
                    if due:
                        broker.execute_exits(due, tickers)
                    # Persist trail book peak/stop each cycle while inventory open
                    if engine.state.open_positions:
                        for pos in engine.state.open_positions:
                            book = pos.exit_book
                            if book is not None:
                                broker.portfolio.sync_exit_book(
                                    pos.pair,
                                    peak_px=book.peak_px,
                                    trail_stop=book.trail_stop,
                                    trail_armed=book.trail_armed,
                                    tp_px=book.tp_px,
                                    scaled_out=book.scaled_out,
                                )
                        broker.persist()
                    if skip_arm:
                        desired = []
                        broker.reconcile_buys(desired)
                    else:
                        desired = engine.decide(tickers, now=now)
                        broker.reconcile_buys(desired)
                    open_n = len(broker.state.open_buys)
                else:
                    due = engine.check_timeouts_and_stops(tickers, now=now, live=False)
                    if skip_arm:
                        desired = []
                    else:
                        desired = engine.decide(tickers, now=now)
                    engine.paper_fill_orders(desired, tickers, new_trades, now=now)
                    open_n = len(desired)

                summ = engine.state.summary()
                mids = {p: round(tickers[p].mid, 4) for p in tickers}
                armed = [d.pair for d in desired]
                log.info(
                    "cycle=%d mode=%s md=%s armed=%s open_orders=%d open_pos=%d "
                    "realized=%.4f day_pnl=%.4f mids=%s",
                    cycle,
                    mode,
                    md_src,
                    armed,
                    open_n,
                    summ["open_pos"],
                    summ["realized_pnl"],
                    summ["day_pnl"],
                    mids,
                )
                if private is not None:
                    try:
                        from stink_quoter.futures.clickhouse import maybe_emit_account_snapshots

                        last_ch_snapshot_mono = maybe_emit_account_snapshots(
                            last_emit_mono=last_ch_snapshot_mono,
                            spot_private=private,
                            realized_pnl=float(summ.get("realized_pnl") or 0.0),
                            day_pnl=float(summ.get("day_pnl") or 0.0),
                            open_positions_count=int(summ.get("open_pos") or 0),
                            open_orders_count=int(open_n),
                            src="live",
                        )
                    except Exception:
                        log.debug("clickhouse account snapshot skipped", exc_info=True)
                if ws is not None and (cycle_started - last_ws_log_mono) >= 60.0:
                    log.info("spot WS heartbeat status=%s", ws.status())
                    last_ws_log_mono = cycle_started
                if md_shadow_on and tickers:
                    from stink_quoter.gateway.md_shadow import log_md_shadow_cycle

                    last_md_shadow_log_mono = log_md_shadow_cycle(
                        tickers,
                        pairs=pairs,
                        venue="spot",
                        logger=log,
                        last_log_mono=last_md_shadow_log_mono,
                    )
            except KeyboardInterrupt:
                log.info("interrupted; summary=%s", engine.state.summary())
                if broker and real_orders and not validate_only:
                    log.info("leaving resting orders (use STINK_KILL=1 or cancel-all to flatten)")
                return 0
            except Exception:
                log.exception("cycle error; backing off")
                time.sleep(min(60.0, quote_policy.poll_idle_s * 2))

            if args.cycles and cycle >= args.cycles:
                log.info("done after %d cycles; summary=%s", cycle, engine.state.summary())
                return 0

            holding = bool(engine.state.open_positions)
            if private is not None:
                rl = getattr(private, "rate_limit", None)
                if rl is not None and getattr(rl, "should_slow_poll", lambda: False)():
                    rem = (
                        float(rl.cooldown_remaining())
                        if callable(getattr(rl, "cooldown_remaining", None))
                        else 0.0
                    )
                    log.warning(
                        "rate_limit active; stretching poll (remaining=%.1fs)",
                        rem,
                    )
            _cycle_wait(
                ws=ws,
                quote_policy=quote_policy,
                rate_clients=[c for c in (private, client) if c is not None] or [None],
                armed=bool(armed),
                holding=holding,
                floor_s=floor_s,
                cycle_started=cycle_started,
                log=log,
            )
    finally:
        if ws is not None:
            ws.stop()


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose, args.log_file)
    return run_loop(args)


if __name__ == "__main__":
    raise SystemExit(main())
