"""PF_ futures stink live runner (separate from spot).

Safety latches (all required for real orders)::

    STINK_FUTURES_LIVE=1
    STINK_FUTURES_LIVE_ORDERS=1

Credentials: ``KRAKEN_KEY`` / ``KRAKEN_SECRET`` (futures — not spot keys).

Risk defaults: equity $100, day-loss $15, max_notional $40 (~0.4x), mode=both,
post-only entries, trail exits, dead-man cancel.

Market data: public Kraken Futures WebSocket (ticker + trade) is primary.
1m OHLC is built from WS trade prints after a one-shot REST charts seed at
startup — **no steady-state** ``futures.ohlc``. Optional kill-switch fallback:
``STINK_FUTURES_OHLC_REST_FALLBACK=1`` (default off). Spot-proxy REST remains
for flow/LVN only (not bars). Private fills/orders/positions are cached on the
gateway private WS (RPC); sendorder/cancel/deadman stay REST.
Kill-switch: ``STINK_FUTURES_PRIVATE_WS=0``.

Mode note: research best was ``both`` @1x; flow/LVN still uses **spot trade proxy**
plus thin PF_ history (same caveat as FUTURES_RESULTS.md).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

log = logging.getLogger("stink_quoter.futures.live_runner")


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
            os.environ.setdefault(k.strip(), v.strip().strip("'").strip('"'))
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
    p = argparse.ArgumentParser(description="PF_ futures stink live / dry runner")
    p.add_argument("--live", action="store_true", help="Request live mode (needs env latches)")
    p.add_argument("--dry-run", action="store_true", help="Force no real orders (signals only)")
    p.add_argument(
        "--mode",
        default="both",
        choices=("long_only", "short_only", "both"),
        help="Entry side mode (default both = research best)",
    )
    p.add_argument(
        "--pairs",
        default=None,
        help="Comma-separated PF_ symbols (default research 6 majors)",
    )
    p.add_argument("--equity", type=float, default=None, help="Risk equity USD (default 100)")
    p.add_argument(
        "--poll",
        type=float,
        default=3.0,
        help="Armed/active cycle target seconds (WS wake; default 3)",
    )
    p.add_argument(
        "--no-ws",
        action="store_true",
        help="Disable public Futures WS; REST poll only",
    )
    p.add_argument("--cycles", type=int, default=0)
    p.add_argument("--warmup-ohlc", type=int, default=200)
    p.add_argument("--log-file", default=None)
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument(
        "--state",
        default=None,
        help="State JSON path (default logs/stink_futures_live_state.json)",
    )
    return p


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _live_allowed() -> tuple[bool, str]:
    if os.environ.get("STINK_FUTURES_LIVE", "").strip() != "1":
        return False, "STINK_FUTURES_LIVE!=1"
    return True, "ok"


def _orders_allowed() -> tuple[bool, str]:
    if os.environ.get("STINK_FUTURES_LIVE_ORDERS", "").strip() != "1":
        return False, "STINK_FUTURES_LIVE_ORDERS!=1"
    return True, "ok"


def _kill_set() -> bool:
    return os.environ.get("STINK_FUTURES_KILL", "").strip() in ("1", "true", "TRUE", "yes")


def _load_futures_poll_policy(*, poll_active_s: float):
    """Adaptive REST/backoff pacing (WS is primary; these bound cycle gaps)."""
    from stink_quoter.live.quote_policy import QuotePolicy

    # Futures-specific knobs first, then shared STINK_POLL_*, then defaults.
    def _pick(fut_key: str, shared_key: str, default: float) -> float:
        if os.environ.get(fut_key, "").strip():
            return _env_float(fut_key, default)
        if os.environ.get(shared_key, "").strip():
            return _env_float(shared_key, default)
        return default

    if os.environ.get("STINK_FUTURES_POLL_ACTIVE_S", "").strip():
        active = _env_float("STINK_FUTURES_POLL_ACTIVE_S", poll_active_s)
    elif os.environ.get("STINK_POLL_ACTIVE_S", "").strip():
        active = _env_float("STINK_POLL_ACTIVE_S", poll_active_s)
    else:
        active = float(poll_active_s)

    return QuotePolicy(
        poll_idle_s=_pick("STINK_FUTURES_POLL_IDLE_S", "STINK_POLL_IDLE_S", 15.0),
        poll_active_s=active,
        poll_holding_s=_pick("STINK_FUTURES_POLL_HOLDING_S", "STINK_POLL_HOLDING_S", 3.0),
        rate_limit_extra_s=_pick(
            "STINK_FUTURES_RATE_LIMIT_EXTRA_S", "STINK_RATE_LIMIT_EXTRA_S", 30.0
        ),
    )


def _ingest_ws_trades(engine, ws_trades: dict) -> int:
    n = 0
    for pair, ticks in ws_trades.items():
        if not ticks:
            continue
        try:
            n += engine.market(pair).ingest_trades(ticks)
        except Exception:
            log.exception("ws trade ingest failed %s", pair)
    return n


def _bars_refresh_due(last_mono: float, *, now_mono: float, interval_s: float) -> bool:
    """True when optional REST OHLC fallback may run (slow cadence)."""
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


def _poll_flow_only(market_client, market) -> list:
    """Spot-proxy flow refresh without REST OHLC (works for direct + gateway clients)."""
    poll_flow = getattr(market_client, "poll_flow", None)
    if callable(poll_flow):
        return list(poll_flow(market) or [])
    new: list = []
    spot, since = market_client.spot_proxy_trades(
        market.pair, since=market.last_trade_since
    )
    n = market.ingest_trades(spot)
    if since is not None:
        market.last_trade_since = since
    if n:
        new.extend(spot[-n:])
    return new


def _cycle_wait(
    *,
    ws,
    quote_policy,
    rate_client,
    armed: bool,
    holding: bool,
    floor_s: float,
    cycle_started: float,
    log: logging.Logger,
) -> float:
    """Sleep until next cycle: WS wake (primary) or adaptive REST backoff."""
    from stink_quoter.live.quote_policy import resolve_poll_delay

    adaptive = resolve_poll_delay(
        quote_policy,
        rate_client,
        armed=armed,
        holding=holding,
    )
    adaptive = max(float(floor_s), float(adaptive))
    elapsed = time.monotonic() - cycle_started
    pad = max(0.0, float(floor_s) - elapsed)
    if pad > 0:
        time.sleep(pad)

    remain = max(0.0, adaptive - max(elapsed, float(floor_s)))
    ws_ok = ws is not None and ws.is_healthy()
    if remain > 0:
        try:
            from stink_quoter.gateway import shm_binder

            if shm_binder.notify_ring_available():
                woken = shm_binder.wait_cycle_notifications(
                    remain=remain,
                    armed=armed,
                    holding=holding,
                    ws=ws,
                    ws_ok=ws_ok,
                )
                delay = max(elapsed, float(floor_s)) + (0.0 if woken else remain)
                return delay
            if ws_ok:
                woken = ws.wait(remain)
                delay = max(elapsed, float(floor_s)) + (0.0 if woken else remain)
                return delay
            time.sleep(remain)
        except Exception:
            if ws_ok:
                woken = ws.wait(remain)
                return max(elapsed, float(floor_s)) + (0.0 if woken else remain)
            time.sleep(remain)
    if ws is not None and not ws_ok:
        log.debug(
            "ws unhealthy; REST pacing poll=%.1fs status=%s",
            adaptive,
            ws.status(),
        )
    return adaptive


def run_loop(args: argparse.Namespace) -> int:
    from stink_quoter.futures.live_broker import DEFAULT_STATE, FuturesLiveBroker
    from stink_quoter.futures.live_engine import (
        DEFAULT_LIVE_PF,
        FuturesExecPolicy,
        FuturesLiveEngine,
        futures_live_params,
    )
    from stink_quoter.futures.portfolio.config import portfolio_router_enabled
    from stink_quoter.futures.portfolio.risk import PortfolioRiskEngine
    from stink_quoter.futures.portfolio.router import PairLock, SmartOrderRouter
    from stink_quoter.futures.ws_market import FuturesWsMarketFeed
    from stink_quoter.gateway.factory import (
        gateway_enabled,
        make_futures_public,
        make_futures_rest,
    )
    from stink_quoter.live.quote_policy import resolve_poll_delay

    real_orders = False
    if args.live and not args.dry_run:
        ok, why = _live_allowed()
        if not ok:
            log.error("Refusing --live: %s", why)
            return 2
        ok_o, why_o = _orders_allowed()
        if not ok_o:
            log.error("Refusing live orders: %s", why_o)
            return 2
        real_orders = True

    equity = float(args.equity) if args.equity is not None else _env_float("STINK_FUTURES_EQUITY_USD", 100.0)
    max_daily_loss = _env_float("STINK_FUTURES_MAX_DAILY_LOSS_USD", 15.0)
    pairs = (
        [x.strip() for x in args.pairs.split(",") if x.strip()]
        if args.pairs
        else list(DEFAULT_LIVE_PF)
    )
    # Spain/EU: PF_ only
    bad = [p for p in pairs if not p.startswith("PF_")]
    if bad:
        log.error("Only PF_ symbols allowed (got %s)", bad)
        return 2

    params = futures_live_params(equity_usd=equity)
    exit_hz = os.environ.get("STINK_FUTURES_EXIT_HORIZON_M", "").strip()
    if exit_hz:
        params = params.with_updates(exit_horizon_m=int(exit_hz))
    # Exit / trail retune via env (deploy drop-ins).
    min_gross_raw = os.environ.get("STINK_FUTURES_EXIT_MIN_GROSS_BPS", "").strip()
    if min_gross_raw:
        params = params.with_updates(exit_min_gross_bps=float(min_gross_raw))
    trail_act_raw = os.environ.get("STINK_FUTURES_EXIT_TRAIL_ACTIVATE_BPS", "").strip()
    if trail_act_raw:
        params = params.with_updates(exit_trail_activate_bps=float(trail_act_raw))
    trail_bps_raw = os.environ.get("STINK_FUTURES_EXIT_TRAIL_BPS", "").strip()
    if trail_bps_raw:
        params = params.with_updates(exit_trail_bps=float(trail_bps_raw))
    from stink_quoter.futures.exit_profit import ExitProfitPolicy

    min_net_raw = os.environ.get("STINK_FUTURES_EXIT_MIN_NET_BPS", "").strip()
    # Explicit opt-in keeps an unpromoted working-tree change from altering
    # live behavior on a later unrelated restart.
    min_net_bps = float(min_net_raw) if min_net_raw else 0.0
    exit_profit_policy = ExitProfitPolicy(
        enabled=min_net_bps > 0.0,
        min_net_bps=min_net_bps,
        maker_fee_bps=_env_float("STINK_FUTURES_MAKER_FEE_BPS", 2.0),
        taker_fee_bps=_env_float("STINK_FUTURES_TAKER_FEE_BPS", 5.0),
        unknown_entry_fee_bps=_env_float(
            "STINK_FUTURES_ENTRY_UNKNOWN_FEE_BPS", 5.0
        ),
        exit_fallback_buffer_bps=_env_float(
            "STINK_FUTURES_EXIT_FALLBACK_BUFFER_BPS", 3.0
        ),
        timeout_max_defer_s=_env_float(
            "STINK_FUTURES_EXIT_FEE_MAX_DEFER_S", 1800.0
        ),
    )
    if exit_profit_policy.enabled:
        # Fee-aware filtering is performed against executable prices after the
        # exit signal; disable the legacy gross-only gate inside exit_logic.
        params = params.with_updates(exit_min_gross_bps=0.0)
    place_raw = os.environ.get("STINK_FUTURES_PLACEMENT_MODE", "").strip()
    if place_raw:
        params = params.with_updates(placement_mode=place_raw)
    from stink_quoter.futures.stop_loss import parse_stop_loss_env, parse_trail_env

    stop_loss_policy = parse_stop_loss_env(
        params,
        stop_loss_raw=os.environ.get("STINK_FUTURES_STOP_LOSS", ""),
        pairs_json=os.environ.get("STINK_FUTURES_STOP_LOSS_PAIRS", ""),
        vol_floor_raw=os.environ.get("STINK_FUTURES_STOP_LOSS_VOL_FLOOR", ""),
        vol_cap_raw=os.environ.get("STINK_FUTURES_STOP_LOSS_VOL_CAP", ""),
    )
    # Legacy: numeric STINK_FUTURES_STOP_LOSS also sets params.stop_loss for logs/sim parity.
    if stop_loss_policy.mode == "fixed" and stop_loss_policy.fixed_frac > 0:
        params = params.with_updates(stop_loss=float(stop_loss_policy.fixed_frac))
    trail_policy = parse_trail_env(
        params,
        trail_mode_raw=os.environ.get("STINK_FUTURES_TRAIL_MODE", ""),
        activate_floor_raw=os.environ.get("STINK_FUTURES_TRAIL_ACTIVATE_FLOOR", ""),
        activate_cap_raw=os.environ.get("STINK_FUTURES_TRAIL_ACTIVATE_CAP", ""),
        trail_floor_raw=os.environ.get("STINK_FUTURES_TRAIL_BPS_FLOOR", ""),
        trail_cap_raw=os.environ.get("STINK_FUTURES_TRAIL_BPS_CAP", ""),
    )
    from stink_quoter.futures.fee_hurdle import (
        fee_hurdle_env_enabled,
        frozen_fee_hurdle_policy,
        make_live_entry_size_mult,
    )

    entry_cb, fee_gate = make_live_entry_size_mult(logger=log)
    fee_on = fee_gate is not None and fee_hurdle_env_enabled(True)
    client = make_futures_rest()
    meta = client.instrument_meta(pairs)
    pairs = [p for p in pairs if p in meta and meta[p].tradeable]
    if not pairs:
        log.error("No tradeable PF_ pairs")
        return 3

    margin = client.flex_margin()
    log.info(
        "flex margin available=%.4f portfolio=%.4f collateral=%.4f via=%s",
        margin["available_margin"],
        margin["portfolio_value"],
        margin["collateral_value"],
        "gateway" if gateway_enabled() else "direct",
    )
    if margin["available_margin"] < 10.0:
        log.error("available margin too low (%.2f) — abort", margin["available_margin"])
        return 4

    positions = client.open_positions()
    orders = client.open_orders()
    log.info("exchange open_positions=%d open_orders=%d", len(positions), len(orders))

    # Sanity: fee hurdle must be able to score a completed-bar shaped context.
    if fee_on:
        pol = frozen_fee_hurdle_policy()
        probe = {
            "pair": pairs[0],
            "side": "long",
            "depth": float(params.profile_min_depth),
            "hour": 15,
            "us_hour": 1,
            "rv_ratio": 1.0,
            "flow_share": 0.5,
            "flow_ratio": 1.0,
            "flow_vol": 10.0,
            "dd": 0.01,
        }
        assert fee_gate is not None
        dec = fee_gate.decide(probe)
        if not dec.features_ok:
            log.error(
                "fee hurdle cannot compute live features safely (%s) — abort deploy",
                dec.reason,
            )
            return 5
        log.info(
            "fee_hurdle ON skip=%.2f full=%.2f probe_score=%.3f action=%s "
            "(kill-switch STINK_FEE_HURDLE=0)",
            pol.skip_below_bps,
            pol.full_above_bps,
            dec.predicted_edge_bps,
            dec.action,
        )
    else:
        log.info("fee_hurdle OFF (STINK_FEE_HURDLE=0)")

    rearm_cooldown_s = _env_float("STINK_FUTURES_REARM_COOLDOWN_S", 120.0)
    min_rearm_gap_s = _env_float("STINK_FUTURES_MIN_REARM_GAP_S", 600.0)
    same_side_rearm_s = _env_float("STINK_FUTURES_SAME_SIDE_REARM_S", 900.0)
    min_hold_s = _env_float("STINK_FUTURES_MIN_HOLD_S", 120.0)
    exit_trail_arm_delay_s = _env_float("STINK_EXIT_TRAIL_ARM_DELAY_S", 180.0)
    trail_min_armed_s = _env_float("STINK_FUTURES_TRAIL_MIN_ARMED_S", 60.0)
    exec_policy = FuturesExecPolicy(
        rearm_cooldown_s_after_trail=rearm_cooldown_s,
        min_rearm_gap_s=min_rearm_gap_s,
        same_side_rearm_s=same_side_rearm_s,
        min_hold_s=min_hold_s,
        exit_trail_arm_delay_s=exit_trail_arm_delay_s,
        trail_min_armed_s=trail_min_armed_s,
    )
    log.info(
        "exec_policy rearm_cooldown_s=%.0f min_rearm_gap_s=%.0f same_side_rearm_s=%.0f "
        "min_hold_s=%.0f exit_trail_arm_delay_s=%.0f trail_min_armed_s=%.0f "
        "arm_cancel_mid_walk_bps=%.0f exit_min_gross_bps=%s exit_min_net_bps=%.1f "
        "maker_fee_bps=%.1f taker_fee_bps=%.1f unknown_entry_fee_bps=%.1f "
        "exit_fallback_buffer_bps=%.1f fee_max_defer_s=%.0f",
        exec_policy.rearm_cooldown_s_after_trail,
        exec_policy.min_rearm_gap_s,
        exec_policy.same_side_rearm_s,
        exec_policy.min_hold_s,
        exec_policy.exit_trail_arm_delay_s,
        exec_policy.trail_min_armed_s,
        exec_policy.arm_cancel_mid_walk_bps,
        params.exit_min_gross_bps,
        exit_profit_policy.min_net_bps,
        exit_profit_policy.maker_fee_bps,
        exit_profit_policy.taker_fee_bps,
        exit_profit_policy.unknown_entry_fee_bps,
        exit_profit_policy.exit_fallback_buffer_bps,
        exit_profit_policy.timeout_max_defer_s,
    )

    log.info(
        "entry_pack sell_flow_arm=%s profile_min_depth=%.4f profile_max_depth=%.4f "
        "placement_mode=%s",
        params.sell_flow_arm,
        params.profile_min_depth,
        params.profile_max_depth,
        params.placement_mode,
    )

    engine = FuturesLiveEngine(
        params,
        pairs,
        mode=args.mode,
        meta=meta,
        exec_policy=exec_policy,
        entry_size_mult=entry_cb,
        stop_loss_policy=stop_loss_policy,
        trail_policy=trail_policy,
        exit_profit_policy=exit_profit_policy,
    )
    market_client = make_futures_public()
    state_path = Path(args.state or os.environ.get("STINK_FUTURES_LIVE_STATE") or DEFAULT_STATE)
    broker = FuturesLiveBroker(
        client,
        engine,
        state_path=state_path,
        dry_run=not real_orders,
        deadman_s=int(_env_float("STINK_FUTURES_DEADMAN_S", 90)),
    )
    if portfolio_router_enabled():
        risk = PortfolioRiskEngine(client)

        def _stink_state(pair: str) -> tuple[bool, bool]:
            has_pos = engine.open_position_for(pair) is not None
            has_rest = any(o.pair == pair for o in broker.state.open_entries.values())
            if has_pos or has_rest:
                return has_pos, has_rest
            now = time.time()
            if pair in broker._awaiting_flat_confirm:
                age = now - float(broker._awaiting_flat_confirm[pair])
                if age < float(broker.flat_confirm_grace_s):
                    return True, False
            if engine.pair_rearm_blocked(pair, now=now):
                return True, False
            return False, False

        broker._router = SmartOrderRouter(
            client,
            risk,
            PairLock(),
            stink_state=_stink_state,
            dry_run=not real_orders,
        )
        log.info(
            "portfolio_router ON (STINK_PORTFOLIO_ROUTER) — stink orders via SmartOrderRouter"
        )
    else:
        log.info(
            "portfolio_router OFF — direct gateway orders "
            "(set STINK_PORTFOLIO_ROUTER=1 when MM co-runs)"
        )

    quote_policy = _load_futures_poll_policy(poll_active_s=float(args.poll))
    floor_s = max(2.0, _env_float("STINK_FUTURES_POLL_FLOOR_S", 2.0))
    # Spot-proxy flow cadence only (not OHLC). Legacy name kept for ops familiarity.
    # Default 90s/pair + round-robin (≤1 REST/cycle) keeps shared public bucket calm.
    flow_refresh_s = max(5.0, _env_float("STINK_FUTURES_REST_REFRESH_S", 90.0))
    bars_refresh_s = max(15.0, _env_float("STINK_FUTURES_BARS_REFRESH_S", 60.0))
    rest_fallback = _env_bool("STINK_FUTURES_OHLC_REST_FALLBACK", False)
    bars_stale_s = _env_float("STINK_FUTURES_WS_BARS_STALE_S", 120.0)
    use_ws = (not args.no_ws) and _env_bool("STINK_FUTURES_WS", True)

    ws: FuturesWsMarketFeed | None = None
    if use_ws:
        ws = FuturesWsMarketFeed(
            pairs,
            stale_after_s=_env_float("STINK_FUTURES_WS_STALE_S", 8.0),
            bars_stale_after_s=bars_stale_s,
        )
        ws.start()
        # Brief wait for first subscribe/ticker so startup log reflects reality.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not ws.connected():
            time.sleep(0.05)
        log.info("futures WS status=%s", ws.status())
    else:
        log.info("futures WS disabled (--no-ws or STINK_FUTURES_WS=0); REST-only")

    def _private_ws_status() -> dict:
        fn = getattr(client, "private_ws_status", None)
        if not callable(fn):
            return {"enabled": False, "healthy": False, "reason": "no_client_helper"}
        try:
            return dict(fn() or {})
        except Exception as e:
            return {"enabled": True, "healthy": False, "error": str(e)}

    priv_st = _private_ws_status()
    log.info(
        "private_ws=%s healthy=%s status=%s",
        "on" if priv_st.get("enabled", True) and priv_st.get("connected") is not False else "off",
        priv_st.get("healthy"),
        priv_st,
    )

    mode = "LIVE" if real_orders else "DRY"
    log.info(
        "starting mode=%s side_mode=%s pairs=%s equity=%.2f max_notional=%s "
        "max_daily_loss=%.2f max_pos=%d poll_active=%.1fs poll_idle=%.1fs "
        "poll_holding=%.1fs poll_floor=%.1fs flow_refresh=%.1fs "
        "ohlc_rest_fallback=%s bars_stale=%.0fs ws=%s "
        "private_ws=%s exit_trail=+%.0f/-%.0f else %dm trail_mode=%s stop_loss=%s "
        "stop_loss_policy=%s state=%s signal_note=ws_trade_bars+spot_proxy_flow",
        mode,
        args.mode,
        pairs,
        params.equity_usd,
        params.max_notional,
        max_daily_loss,
        params.max_positions,
        quote_policy.poll_active_s,
        quote_policy.poll_idle_s,
        quote_policy.poll_holding_s,
        floor_s,
        flow_refresh_s,
        "on" if rest_fallback else "off",
        bars_stale_s,
        "on" if ws is not None else "off",
        "on" if priv_st.get("healthy") or priv_st.get("connected") else "off",
        float(params.exit_trail_activate_bps or 0.0),
        float(params.exit_trail_bps or 0.0),
        int(params.exit_horizon_m),
        trail_policy.mode,
        f"{params.stop_loss:.4f}" if params.stop_loss is not None else "off",
        stop_loss_policy.mode,
        state_path,
    )

    for pair in pairs:
        try:
            market = engine.market(pair)
            market_client.seed_market(market, warmup_ohlc=args.warmup_ohlc)
            if ws is not None and market.bars:
                n_seed = ws.seed_bars(pair, list(market.bars))
                log.info("ws bar seed %s n=%d bars=%d", pair, n_seed, len(ws.bars(pair)))
        except Exception:
            log.exception("seed failed %s", pair)

    if real_orders:
        broker.renew_deadman()

    cycle = 0
    last_flow_mono = 0.0
    last_bars_refresh_mono: dict[str, float] = {}
    last_bars_unhealthy_log_mono: dict[str, float] = {}
    last_flow_pair_mono: dict[str, float] = {}
    last_ws_log_mono = 0.0
    last_priv_ws_log_mono = 0.0
    last_ch_snapshot_mono = 0.0
    last_md_shadow_log_mono = 0.0
    md_shadow_on = _env_bool("STINK_MD_SHADOW", False)
    if md_shadow_on:
        log.info("md_shadow ON (picows remains quote source; gateway MD ring optional)")
    try:
        while True:
            cycle += 1
            cycle_started = time.monotonic()
            armed_list: list[str] = []
            md_src = "rest"
            skip_arm = False
            try:
                if _kill_set():
                    log.error("STINK_FUTURES_KILL=1 — cancel all and idle")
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
                    broker.kill()
                    time.sleep(max(5.0, quote_policy.poll_idle_s))
                    continue

                ws_ok = ws is not None and ws.is_healthy()
                if ws is not None:
                    n_ws = _ingest_ws_trades(engine, ws.drain_trades())
                    if n_ws and cycle <= 3:
                        log.info("ws ingested trades=%d", n_ws)

                # Steady-state: WS trade bars; never REST OHLC unless fallback /
                # REST-only mode. Spot-proxy flow refreshes slowly, ≤1 pair/cycle.
                if ws is None:
                    for pair in pairs:
                        last_p = last_flow_pair_mono.get(pair, 0.0)
                        if last_p > 0.0 and (
                            cycle_started - last_p
                        ) < flow_refresh_s:
                            continue
                        try:
                            poll = getattr(market_client, "poll_market", None)
                            if callable(poll):
                                try:
                                    poll(engine.market(pair), include_ohlc=True)
                                except TypeError:
                                    # Gateway client has no include_ohlc kw.
                                    poll(engine.market(pair))
                            else:
                                ohlc = market_client.ohlc(pair, lookback_m=5)
                                engine.market(pair).ingest_ohlc(ohlc)
                                _poll_flow_only(market_client, engine.market(pair))
                            last_flow_pair_mono[pair] = cycle_started
                            last_flow_mono = cycle_started
                        except Exception:
                            log.exception("poll failed %s", pair)
                        break  # one REST-heavy pair per cycle
                else:
                    for pair in pairs:
                        market = engine.market(pair)
                        try:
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
                            use_rest_bars = _steady_state_rest_ohlc_allowed(
                                rest_fallback=rest_fallback,
                                bars_ok=pair_bars_ok,
                                last_mono=last_bars_refresh_mono.get(pair, 0.0),
                                now_mono=cycle_started,
                                interval_s=bars_refresh_s,
                            )
                            if use_rest_bars:
                                ohlc = market_client.ohlc(pair, lookback_m=5)
                                market.ingest_ohlc(ohlc)
                                if ohlc:
                                    ws.seed_bars(pair, ohlc)
                                last_bars_refresh_mono[pair] = cycle_started
                                log.warning(
                                    "REST OHLC fallback pair=%s n=%d "
                                    "(STINK_FUTURES_OHLC_REST_FALLBACK=1)",
                                    pair,
                                    len(ohlc),
                                )
                        except Exception:
                            log.exception("ws bar ingest failed %s", pair)
                            skip_arm = True

                    # Spot-proxy: per-pair cadence, at most one public REST/cycle.
                    for pair in pairs:
                        last_p = last_flow_pair_mono.get(pair, 0.0)
                        due = (not ws_ok) or (
                            last_p <= 0.0
                            or (cycle_started - last_p) >= flow_refresh_s
                        )
                        if not due:
                            continue
                        try:
                            _poll_flow_only(market_client, engine.market(pair))
                            last_flow_pair_mono[pair] = cycle_started
                            last_flow_mono = cycle_started
                        except Exception:
                            log.exception("flow poll failed %s", pair)
                        break

                tickers = {}
                if ws_ok and ws is not None:
                    tickers = ws.tickers(pairs)
                    if len(tickers) >= max(1, len(pairs) // 2):
                        md_src = "ws"
                    else:
                        md_src = "ws+rest"
                if not tickers or md_src != "ws":
                    try:
                        rest_tickers = market_client.tickers(pairs)
                    except Exception:
                        log.exception("REST tickers failed")
                        rest_tickers = {}
                    # Prefer fresher WS snaps when present.
                    merged = dict(rest_tickers)
                    merged.update(tickers)
                    tickers = merged
                    if md_src == "rest" and ws_ok:
                        md_src = "ws+rest"

                now = time.time()
                broker.detect_fills()
                broker.advance_exit_orders(tickers)
                due = engine.check_exits(tickers, now=now)
                if due:
                    broker.execute_exits(due, tickers)
                if skip_arm:
                    desired = []
                    broker.reconcile_entries(desired)
                else:
                    desired = engine.decide(tickers, now=now)
                    broker.reconcile_entries(desired)
                if real_orders:
                    broker.renew_deadman()
                broker.persist()

                summ = engine.state.summary()
                mids = {p: round(tickers[p].mid, 4) for p in tickers if p in tickers}
                signal_list = [f"{d.side}:{d.pair}@{d.limit:g}" for d in desired]
                resting_list = broker.resting_summary(stink_only=True)
                holding_list = [
                    f"{p.side}:{p.pair}" for p in engine.state.open_positions
                ]
                # ``armed`` = stink resting/holding; fall back to signal when idle.
                # MM quotes on shared pairs are excluded from resting_list.
                armed_list = (
                    resting_list
                    if resting_list
                    else (holding_list if holding_list else signal_list)
                )
                log.info(
                    "cycle=%d mode=%s md=%s armed=%s signal=%s resting=%s "
                    "holding=%s open_orders=%d open_pos=%d "
                    "realized=%.4f day_pnl=%.4f mids=%s",
                    cycle,
                    mode,
                    md_src,
                    armed_list,
                    signal_list,
                    resting_list,
                    holding_list,
                    len(broker.state.open_entries),
                    summ["open_pos"],
                    summ["realized_pnl"],
                    summ["day_pnl"],
                    mids,
                )
                try:
                    from stink_quoter.futures.clickhouse import maybe_emit_account_snapshots

                    last_ch_snapshot_mono = maybe_emit_account_snapshots(
                        last_emit_mono=last_ch_snapshot_mono,
                        now_mono=cycle_started,
                        futures_client=client,
                        realized_pnl=float(summ.get("realized_pnl") or 0.0),
                        day_pnl=float(summ.get("day_pnl") or 0.0),
                        # Local book counts — avoid extra private REST on snapshot cadence.
                        open_positions_count=int(summ.get("open_pos") or 0),
                        open_orders_count=len(broker.state.open_entries),
                        src="live",
                    )
                except Exception:
                    log.debug("clickhouse account snapshot skipped", exc_info=True)
                if ws is not None and (cycle_started - last_ws_log_mono) >= 60.0:
                    log.info("futures WS heartbeat status=%s", ws.status())
                    last_ws_log_mono = cycle_started
                if (cycle_started - last_priv_ws_log_mono) >= 60.0:
                    pst = _private_ws_status()
                    log.info(
                        "private_ws=%s healthy=%s status=%s",
                        "on" if pst.get("connected") or pst.get("healthy") else "off",
                        pst.get("healthy"),
                        pst,
                    )
                    last_priv_ws_log_mono = cycle_started
                if md_shadow_on and tickers:
                    from stink_quoter.gateway.md_shadow import log_md_shadow_cycle

                    last_md_shadow_log_mono = log_md_shadow_cycle(
                        tickers,
                        pairs=pairs,
                        venue="futures",
                        logger=log,
                        last_log_mono=last_md_shadow_log_mono,
                    )
            except KeyboardInterrupt:
                log.info("interrupted; cancelling entries")
                if real_orders:
                    broker.cancel_all()
                return 0
            except Exception:
                log.exception("cycle error")
                time.sleep(
                    min(
                        60.0,
                        resolve_poll_delay(
                            quote_policy, client, armed=False, holding=False
                        )
                        * 2,
                    )
                )

            if args.cycles and cycle >= args.cycles:
                log.info("done after %d cycles summary=%s", cycle, engine.state.summary())
                return 0

            holding = bool(engine.state.open_positions)
            _cycle_wait(
                ws=ws,
                quote_policy=quote_policy,
                rate_client=client,
                armed=bool(armed_list),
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
