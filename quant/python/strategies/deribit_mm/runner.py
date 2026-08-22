"""Event-driven MM runner — wires gateway client + strategy engine."""

from __future__ import annotations

import logging
import math
import os
import signal
import time
from datetime import datetime, timezone
from typing import Any

from deribit_mm.event_loop import MmEventLoop, MmEventLoopConfig
from deribit_mm.gateway.client import GatewayClient
from deribit_mm.strategy.engine import EngineConfig, MarketMakerEngine
from deribit_mm.strategy.portfolio import (
    hedge_side,
    portfolio_snapshot,
    select_portfolio,
    soft_band_btc,
    target_flatten_sizes,
)
from deribit_mm.strategy.daily_pnl import (
    DayOpenEquityTracker,
    daily_pnl_enabled,
)
from deribit_mm.strategy.fees import FeeSchedule
from deribit_mm.strategy.pnl import (
    estimate_fee_delta_btc,
    position_sizes_btc,
    snapshot_from_account,
)
from deribit_mm.strategy.risk import (
    FlattenConfig,
    MaxLossConfig,
    MdFreshnessConfig,
    ShmMdCache,
    kill_switch_active,
    max_loss_breach,
    position_size_btc,
    reserve_hedge_side_clips,
)
from deribit_mm.strategy.discrete_hedge import discrete_hedge_enabled
from deribit_mm.tape import TapeClient, tape_enabled
from deribit_mm.markout import MarkoutLogger, markout_log_enabled
from deribit_mm import hot_control as hot_ctrl

log = logging.getLogger("deribit_mm.runner")


def live_orders_enabled() -> bool:
    # Hard default off — never enable via missing env. Units keep this at 0.
    return os.environ.get("DERIBIT_MM_LIVE_ORDERS", "0").strip() in (
        "1",
        "true",
        "True",
    )


def paper_sim_fills_enabled() -> bool:
    """Synthetic fills vs live tape while ``LIVE_ORDERS=0`` (paper telemetry).

    Never places venue orders. Opt-in via ``DERIBIT_MM_PAPER_SIM_FILLS=1``.
    """
    if live_orders_enabled():
        return False
    return os.environ.get("DERIBIT_MM_PAPER_SIM_FILLS", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def use_prod() -> bool:
    # C++ gateway units set DERIBIT_USE_PROD=1; local default remains off.
    return os.environ.get("DERIBIT_USE_PROD", "0").strip() in ("1", "true", "True")


def _instrument_allowlist() -> set[str] | None:
    """``DERIBIT_MM_INSTRUMENTS=A,B`` — optional hard filter before portfolio select."""
    raw = os.environ.get("DERIBIT_MM_INSTRUMENTS", "").strip()
    if not raw:
        return None
    return {x.strip() for x in raw.split(",") if x.strip()}


def _order_result_summary(result: Any) -> str:
    if not isinstance(result, dict):
        return repr(result)
    if result.get("dry_run"):
        return "dry_run"
    err = result.get("error") or result.get("message")
    if err:
        return f"error={err}"
    order = result.get("order") if isinstance(result.get("order"), dict) else result
    if isinstance(order, dict):
        oid = order.get("order_id") or order.get("orderId")
        state = order.get("order_state") or order.get("state")
        return f"order_id={oid} state={state}"
    return "ok"


def requote_tick_eps() -> float:
    """Skip edit when price moved less than ``tick * eps`` (default 1.0 tick)."""
    try:
        return max(0.0, float(os.environ.get("DERIBIT_MM_REQUOTE_TICK_EPS", "1.0") or 1.0))
    except ValueError:
        return 1.0


def layer_within_tick(
    *,
    opx: float,
    oamt: float,
    price: float,
    amount: float,
    tick: float,
    contract_size: float,
    tick_eps: float | None = None,
) -> bool:
    """True when resting order matches desired layer within tick / contract step."""
    eps = requote_tick_eps() if tick_eps is None else float(tick_eps)
    t = float(tick) if tick and tick > 0 else 0.0
    con = float(contract_size) if contract_size and contract_size > 0 else 10.0
    if t > 0:
        px_ok = abs(float(opx) - float(price)) < t * eps
    else:
        px_ok = abs(float(opx) - float(price)) < 1e-9
    amt_ok = abs(float(oamt) - float(amount)) < max(1e-9, 0.5 * con)
    return px_ok and amt_ok


def _refuse_live_if_needed(portfolio_reason: str, n_names: int) -> None:
    """Block LIVE when portfolio cannot be formed (keep paper dry-run allowed)."""
    if not live_orders_enabled():
        return
    if n_names < 2:
        raise RuntimeError(
            "LIVE blocked: delta-neutral portfolio needs ≥2 futures; "
            f"got n={n_names} reason={portfolio_reason}. "
            "Set DERIBIT_MM_LIVE_ORDERS=0 or raise equity / shrink book."
        )


class MarketMakerRunner:
    def __init__(
        self,
        gateway: GatewayClient | None = None,
        engine: MarketMakerEngine | None = None,
        *,
        run_seconds: float | None = None,
    ) -> None:
        self.gw = gateway or GatewayClient()
        self.engine = engine or MarketMakerEngine(EngineConfig.from_env())
        self.loop = MmEventLoop(config=MmEventLoopConfig.from_env())
        self.md_cache = ShmMdCache(MdFreshnessConfig.from_env())
        self._stop = False
        self._stale_cancel_sent = False
        self._book_cancel_mono = 0.0
        self._book_cancel_reason = ""
        self._book_cancel_cooldown_s = float(
            os.environ.get("DERIBIT_MM_BOOK_CANCEL_COOLDOWN_S", "5") or 5
        )
        self.run_seconds = run_seconds
        if run_seconds is None:
            raw = os.environ.get("DERIBIT_MM_RUN_SECONDS", "").strip()
            self.run_seconds = float(raw) if raw else None
        self._equity_btc = float(os.environ.get("DERIBIT_MM_EQUITY_BTC", "1.0") or 1.0)
        self._spot_fallback = float(os.environ.get("DERIBIT_MM_SPOT_FALLBACK", "0") or 0)
        self._equity_btc_init: float | None = None
        self._pnl_every_s = float(os.environ.get("DERIBIT_MM_PNL_EVERY_S", "30") or 30)
        self._daily_pnl_on = daily_pnl_enabled()
        self._day_open: DayOpenEquityTracker | None = (
            DayOpenEquityTracker() if self._daily_pnl_on else None
        )
        self._fees = FeeSchedule.from_env()
        self._fees_est_btc = 0.0
        self._prev_pos_sizes: dict[str, float] = {}
        self._flatten_cfg = FlattenConfig.from_env()
        self._flatten_mono = 0.0
        self._max_loss_cfg = MaxLossConfig.from_env()
        self._max_loss_tripped = False
        self._portfolio_names: list[str] = []
        self._ch_snapshot_mono = 0.0
        self._ch_hb_mono = 0.0
        self._ch_hb_every_s = float(
            os.environ.get("DERIBIT_MM_CLICKHOUSE_HB_S", "30") or 30
        )
        self._tape: TapeClient | None = None
        self._tape_window_s = float(
            os.environ.get("DERIBIT_MM_TAPE_WINDOW_S", "30") or 30
        )
        self._tox_on = os.environ.get("DERIBIT_MM_TOXICITY", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        self._mo_log_mono = 0.0
        self._basis_log_mono = 0.0
        self._basis_on = os.environ.get("DERIBIT_MM_BASIS_FEATURES", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        self._binance_symbol = (
            os.environ.get("DERIBIT_MM_BINANCE_SYMBOL", "BTCUSDT").strip().upper()
            or "BTCUSDT"
        )
        self._binance_max_age_s = float(
            os.environ.get("DERIBIT_MM_BINANCE_STALE_S", "5") or 5
        )
        self._markout: MarkoutLogger | None = None
        self._last_mids: dict[str, float] = {}
        # Optional antifarm (default OFF). Paper XS unit may enable.
        try:
            from deribit_mm.strategy.antifarm import AntifarmConfig, LastFill

            self._antifarm = AntifarmConfig.from_env()
            self._last_fill_by_inst: dict[str, LastFill] = {}
        except ImportError:
            self._antifarm = None
            self._last_fill_by_inst = {}
        # Carry-target feed (default OFF). Paper unit may enable CARRY_TARGET=1.
        try:
            from deribit_mm.strategy.carry_target_feed import make_feed_if_enabled

            self._carry_feed = make_feed_if_enabled()
        except ImportError:
            self._carry_feed = None
        self._carry_log_mono = 0.0
        # Paper sim fills: virtual resting quotes + local inventory (LIVE_ORDERS=0).
        self._paper_sim_fills = paper_sim_fills_enabled()
        self._paper_pos_btc: dict[str, float] = {}
        # instrument -> (bids, asks) as list[(layer, px, amt_usd)]
        self._paper_quotes: dict[
            str, tuple[list[tuple[int, float, float]], list[tuple[int, float, float]]]
        ] = {}
        self._paper_sim_src = (
            os.environ.get("DERIBIT_MM_PAPER_SIM_SRC", "sim").strip() or "sim"
        )
        self._strategy_id = (
            os.environ.get("DERIBIT_MM_STRATEGY_ID", "").strip()
            or os.environ.get("DERIBIT_OE_STRATEGY_ID", "").strip()
            or "paper"
        )
        try:
            self._paper_slack_bps = float(
                os.environ.get("DERIBIT_MM_PAPER_SIM_SLACK_BPS", "2.0") or 2.0
            )
        except ValueError:
            self._paper_slack_bps = 2.0
        try:
            self._paper_slack_pad = float(
                os.environ.get("DERIBIT_MM_PAPER_SIM_SLACK_PAD_TICKS", "5.0") or 5.0
            )
        except ValueError:
            self._paper_slack_pad = 5.0

    def stop(self) -> None:
        try:
            hot_ctrl.close_publisher()
        except Exception:
            pass
        self._stop = True
        self.loop.notify("idle", {})
        if self._markout is not None:
            try:
                self._markout.stop()
            except Exception:
                pass

    def _cancel_on_stop(self) -> None:
        # Paper units share the live gateway — never cancel_all unless LIVE.
        if not live_orders_enabled():
            log.info("cancel_all on stop skipped (LIVE_ORDERS=0)")
            return
        try:
            result = self.gw.cancel_all()
            log.info("cancel_all on stop: %s", result)
        except Exception:
            log.warning("cancel_all on stop failed", exc_info=True)

    def run(self) -> None:
        t0 = time.monotonic()
        shm_ok = False
        try:
            shm_ok = bool(self.gw.shm_notify_available())
        except Exception:
            shm_ok = False
        log.info(
            "deribit-mm starting live_orders=%s use_prod=%s gateway=%s shm_notify=%s "
            "equity_btc=%.8f max_pos_btc=%.8f max_layers=%s quote_model=%s "
            "requote_min_ms=%s mid_drift_bps=%s mkt_impact_bps=%.2f skew_bps=%.2f",
            live_orders_enabled(),
            use_prod(),
            self.gw.url,
            shm_ok,
            self._equity_btc,
            self.engine.config.max_position_btc,
            self.engine.config.max_layers,
            self.engine.config.quote_model,
            self.loop.config.requote_min_ms,
            self.loop.config.mid_drift_bps,
            self.engine.config.mkt_impact / 1e-4,
            self.engine.config.inventory_skew_bps,
        )
        if use_prod():
            log.warning("DERIBIT_USE_PROD=1 — production URL gated; confirm before live use")
        if live_orders_enabled():
            log.warning("DERIBIT_MM_LIVE_ORDERS=1 — real orders enabled")
        log.info(
            "fees maker_bps=%.2f taker_bps=%.2f buffer_bps=%.2f half_spread_floor_bps=%.2f mkt_impact_bps=%.2f",
            self._fees.maker_fee_bps,
            self._fees.taker_fee_bps,
            self._fees.fee_buffer_bps,
            self._fees.min_half_spread_bps,
            self.engine.config.mkt_impact / 1e-4,
        )
        tox_on = os.environ.get("DERIBIT_MM_TOXICITY", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        mo_on = os.environ.get("DERIBIT_MM_MO_ALPHA", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        carry_on = os.environ.get("DERIBIT_MM_CARRY_TARGET", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        trend_on = os.environ.get("DERIBIT_MM_TREND_FAIR", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        fair_on = os.environ.get("DERIBIT_MM_FAIR_MID", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        log.info(
            "quote_model=%s max_layers=%s toxicity=%s mo_alpha=%s fair_mid=%s "
            "carry_target=%s trend_fair=%s paper_sim_fills=%s strategy_id=%s "
            "(paper AS soak: QUOTE_MODEL=as — LIVE_ORDERS stays off for Cartea)",
            self.engine.config.quote_model,
            self.engine.config.max_layers,
            int(tox_on),
            int(mo_on),
            int(fair_on),
            int(carry_on),
            int(trend_on),
            int(self._paper_sim_fills),
            self._strategy_id,
        )
        need_tape = (
            tape_enabled()
            or self._basis_on
            or self._paper_sim_fills
            or tox_on
            or mo_on
            or fair_on
        )
        if need_tape:
            try:
                self._tape = TapeClient()
                th = self._tape.health()
                log.info(
                    "tape bus attached url=%s ok=%s push_count=%s seq=%s "
                    "binance_mid=%s binance_ws=%s basis=%s",
                    self._tape.url,
                    th.get("ok"),
                    th.get("push_count"),
                    th.get("seq"),
                    th.get("binance_mid"),
                    th.get("binance_ws_connected"),
                    int(self._basis_on),
                )
            except Exception as exc:
                log.warning(
                    "tape bus attach failed (Cartea/basis may stay inert): %s", exc
                )
                self._tape = None
        elif mo_on or tox_on:
            log.warning(
                "MO_ALPHA/TOXICITY on but DERIBIT_MM_TAPE_URL/TAPE unset — recent_prints empty"
            )
        elif self._basis_on:
            log.warning(
                "BASIS_FEATURES on but tape bus unavailable — binance_mid empty (A0-inert)"
            )

        if markout_log_enabled():
            try:
                self._markout = MarkoutLogger(mid_provider=self._mid_for_markout)
                self._markout.start()
                log.info(
                    "markout logger on live_orders=%s horizons default 1/5/30s",
                    int(live_orders_enabled()),
                )
            except Exception as exc:
                log.warning("markout logger start failed: %s", exc)
                self._markout = None
        log.info(
            "auto_flatten=%s cooldown_s=%.1f timeout_s=%.1f",
            self._flatten_cfg.enabled,
            self._flatten_cfg.cooldown_s,
            self._flatten_cfg.timeout_s,
        )
        log.info(
            "max_loss_usd=%.2f flatten=%s (0=off; latch clears only on restart)",
            self._max_loss_cfg.max_loss_usd,
            int(self._max_loss_cfg.flatten),
        )

        # Poll health until ready (RPC fallback path when SHM not yet up)
        for _ in range(60):
            try:
                h = self.gw.health()
                if h.get("ok") or h.get("connected"):
                    break
            except Exception as e:
                log.info("waiting for gateway: %s", e)
            time.sleep(1.0)
        else:
            raise RuntimeError("gateway not healthy")

        all_inst = list(self.gw.instruments() or [])
        try:
            pos_list = list(self.gw.positions() or [])
        except Exception:
            pos_list = []
        spot0 = self._spot(all_inst) or self._spot_fallback
        instruments, port_reason = select_portfolio(
            all_inst,
            positions=pos_list,
            equity_btc=self._equity_btc,
            spot=spot0 if spot0 > 0 else 70_000.0,
            pct_lim_long=self.engine.config.pct_lim_long,
            pct_lim_short=self.engine.config.pct_lim_short,
            min_order_usd=self.engine.config.min_order_size,
            allowlist=_instrument_allowlist(),
        )
        names = [i["instrument_name"] for i in instruments if i.get("instrument_name")]
        _refuse_live_if_needed(port_reason, len(names))
        if not names:
            raise RuntimeError(
                f"no delta-neutral portfolio selectable: {port_reason} "
                f"(allowlist={_instrument_allowlist()!r})"
            )
        self._portfolio_names = list(names)
        self.engine.ensure_symbols(names)
        snap0 = portfolio_snapshot(
            pos_list, names=names, equity_btc=self._equity_btc, spot=spot0 or 1.0
        )
        log.info(
            "portfolio %s n=%d net_delta_btc=%.6g names=%s",
            port_reason,
            len(names),
            snap0.net_delta_btc,
            ",".join(names),
        )

        vol_every_s = float(os.environ.get("DERIBIT_MM_VOL_EVERY_S", "15") or 15)
        last_vol = 0.0
        last_pnl = 0.0
        # Immediate baseline so journal has a pnl line at start.
        self._log_pnl(names)
        last_pnl = time.monotonic()

        try:
            while not self._stop:
                if self.run_seconds is not None and (time.monotonic() - t0) >= self.run_seconds:
                    log.info("run_seconds=%.1f elapsed — stopping", self.run_seconds)
                    break
                if kill_switch_active() or self._max_loss_tripped:
                    why = (
                        "max_loss_usd"
                        if self._max_loss_tripped
                        else "kill_switch"
                    )
                    log.warning(
                        "%s — cancel_all and pause quoting (kill=%s max_loss_latched=%s)",
                        why,
                        int(kill_switch_active()),
                        int(self._max_loss_tripped),
                    )
                    self._cancel_book_once(why)
                    time.sleep(min(1.0, float(self.loop.config.max_idle_s)))
                    continue
                # Prefer SHM notify wakes; event_loop falls back to idle sleep-poll.
                reason = self.loop.wait_events()
                if reason == "fill":
                    self._emit_fills_ch()
                    # Faster max-loss poll on fills than the idle PnL cadence.
                    if self._max_loss_cfg.max_loss_usd > 0:
                        self._log_pnl(names)
                        last_pnl = time.monotonic()
                self.md_cache.drain()
                self._poll_and_requote(instruments, reason)
                now = time.monotonic()
                if now - last_vol >= vol_every_s:
                    self._update_vols(instruments)
                    last_vol = now
                if self._pnl_every_s > 0 and now - last_pnl >= self._pnl_every_s:
                    self._log_pnl(names)
                    last_pnl = now
                self._maybe_emit_heartbeat_ch(now)
        finally:
            self._cancel_on_stop()
            if self._tape is not None:
                try:
                    self._tape.close()
                except Exception:
                    pass
                self._tape = None
            self.gw.close()
            log.info("deribit-mm stopped")

    def _bbo(self, name: str) -> dict[str, Any]:
        """Prefer fresh SHM MD; fall back to gateway RPC."""
        q = self.md_cache.get(name)
        if q is not None and self.md_cache.is_fresh(name):
            return {
                "instrument_name": name,
                "bid": q.bid,
                "ask": q.ask,
                "mid": q.mid,
                "source": "shm_md",
            }
        bbo = self.gw.bbo(name)
        if isinstance(bbo, dict):
            bbo = dict(bbo)
            bbo.setdefault("source", "rpc")
            return bbo
        return {"instrument_name": name, "bid": None, "ask": None, "source": "rpc"}

    def _spot(self, instruments: list[dict[str, Any]]) -> float:
        # Prefer index from any ticker / bbo mid of first instrument
        for inst in instruments:
            name = inst.get("instrument_name")
            if not name:
                continue
            try:
                bbo = self._bbo(name)
            except Exception:
                continue
            bid, ask = bbo.get("bid"), bbo.get("ask")
            if bid and ask:
                return 0.5 * (float(bid) + float(ask))
            if bid:
                return float(bid)
            if ask:
                return float(ask)
        if self._spot_fallback > 0:
            return self._spot_fallback
        return 0.0

    def _update_vols(self, instruments: list[dict[str, Any]]) -> None:
        spot = self._spot(instruments)
        if spot <= 0:
            return
        mids: dict[str, float] = {}
        for inst in instruments:
            name = inst.get("instrument_name")
            if not name:
                continue
            try:
                bbo = self._bbo(name)
            except Exception:
                continue
            bid, ask = bbo.get("bid"), bbo.get("ask")
            if bid is not None and ask is not None:
                mids[name] = 0.5 * (float(bid) + float(ask))
        self.engine.update_vol_from_mids(spot, mids)

    def _log_pnl(self, names: list[str] | None = None) -> None:
        """Structured journal line: equity / session_upl / fees_est / delta."""
        try:
            acct = self.gw.account_summary("BTC")
        except Exception:
            log.debug("account_summary failed", exc_info=True)
            acct = None
        try:
            pos_list = list(self.gw.positions() or [])
        except Exception:
            pos_list = []
        if names:
            want = set(names)
            filtered = [
                p
                for p in pos_list
                if isinstance(p, dict)
                and str(p.get("instrument_name") or "") in want
            ]
            if filtered:
                pos_list = filtered
        curr_sizes = position_sizes_btc(pos_list)
        if self._prev_pos_sizes:
            # Quote path is post_only → assume maker; flatten/market elsewhere is rare.
            self._fees_est_btc += estimate_fee_delta_btc(
                self._prev_pos_sizes, curr_sizes, self._fees, taker=False
            )
        self._prev_pos_sizes = curr_sizes
        if (
            self._equity_btc_init is None
            and isinstance(acct, dict)
            and acct.get("equity") is not None
        ):
            try:
                self._equity_btc_init = float(acct["equity"])
                log.info("pnl equity_init=%.8f", self._equity_btc_init)
            except (TypeError, ValueError):
                pass
        day_key: str | None = None
        day_open_eq: float | None = None
        daily_pnl: float | None = None
        if self._day_open is not None and isinstance(acct, dict) and acct.get("equity") is not None:
            try:
                day_snap = self._day_open.update(float(acct["equity"]))
                day_key = day_snap.day_key
                day_open_eq = day_snap.day_open_equity
                daily_pnl = day_snap.daily_pnl
            except (TypeError, ValueError):
                pass
        snap = snapshot_from_account(
            acct if isinstance(acct, dict) else None,
            pos_list,
            equity_btc_init=self._equity_btc_init,
            fees_est_btc=self._fees_est_btc,
            fees=self._fees,
            day_key=day_key,
            day_open_equity_btc=day_open_eq,
            daily_pnl_btc=daily_pnl,
        )
        log.info("%s", snap.log_line())
        self._emit_account_ch(snap, pos_list)
        self._maybe_trip_max_loss(snap, names)

    def _emit_fills_ch(self) -> None:
        """Best-effort fill sink on SHM fill wake — never blocks trading."""
        try:
            from deribit_mm.clickhouse import (
                emit_fills,
                fills_from_notify_events,
                fills_from_size_delta,
            )

            rows = fills_from_notify_events(self.loop.last_events)
            try:
                pos_list = list(self.gw.positions() or [])
            except Exception:
                pos_list = []
            curr = position_sizes_btc(pos_list)
            hint = ""
            for ev in self.loop.last_events or []:
                kind = ev.get("kind")
                if kind == 4 or str(kind).lower() == "fill":
                    hint = str(ev.get("hint") or hint)
            if self._prev_pos_sizes:
                rows.extend(
                    fills_from_size_delta(
                        self._prev_pos_sizes,
                        curr,
                        fee_est_per_btc=self._fees.maker_rate,
                        trade_id_hint=hint,
                    )
                )
                self._fees_est_btc += estimate_fee_delta_btc(
                    self._prev_pos_sizes, curr, self._fees, taker=False
                )
            # Advance size baseline so _log_pnl fee estimate does not double-count.
            self._prev_pos_sizes = curr
            if rows:
                emit_fills(rows)
                if self._markout is not None:
                    try:
                        self._markout.schedule_fills(
                            rows,
                            mids_by_instrument=dict(self._last_mids),
                            live=live_orders_enabled(),
                        )
                    except Exception:
                        log.debug("markout schedule skipped", exc_info=True)
        except Exception:
            log.debug("clickhouse fill emit skipped", exc_info=True)

    def _emit_account_ch(self, snap: Any, pos_list: list[Any]) -> None:
        try:
            from deribit_mm.clickhouse import maybe_emit_account_snapshot

            self._ch_snapshot_mono = maybe_emit_account_snapshot(
                snap,
                last_emit_mono=self._ch_snapshot_mono,
                open_positions_count=len(pos_list or []),
                open_orders_count=0,
            )
        except Exception:
            log.debug("clickhouse account snapshot skipped", exc_info=True)

    def _maybe_emit_heartbeat_ch(self, now_mono: float) -> None:
        if self._ch_hb_every_s <= 0:
            return
        if self._ch_hb_mono > 0 and (now_mono - self._ch_hb_mono) < self._ch_hb_every_s:
            return
        try:
            from deribit_mm.clickhouse import emit_gateway_heartbeat, clickhouse_enabled

            if not clickhouse_enabled():
                return
            health: dict[str, Any] = {}
            try:
                h = self.gw.health()
                if isinstance(h, dict):
                    health = h
            except Exception:
                log.debug("heartbeat health rpc failed", exc_info=True)
            shm_ok = False
            try:
                shm_ok = bool(self.gw.shm_notify_available())
            except Exception:
                shm_ok = False
            emit_gateway_heartbeat(health, shm_notify=shm_ok, component="mm")
            self._ch_hb_mono = now_mono
        except Exception:
            log.debug("clickhouse heartbeat skipped", exc_info=True)

    def _emit_quote_ch(
        self,
        *,
        name: str,
        intent: Any,
        touch_bid: float | None,
        touch_ask: float | None,
        tick: float,
    ) -> None:
        """Best-effort quote snapshot for Grafana — never blocks trading."""
        try:
            from deribit_mm.clickhouse import emit_quotes, quote_book_metrics

            our_bid = float(intent.bids[0].price) if getattr(intent, "bids", None) else None
            our_ask = float(intent.asks[0].price) if getattr(intent, "asks", None) else None
            metrics = quote_book_metrics(
                touch_bid=float(touch_bid) if touch_bid else None,
                touch_ask=float(touch_ask) if touch_ask else None,
                our_bid=our_bid,
                our_ask=our_ask,
                tick=float(tick or 0),
            )
            mid = getattr(intent, "mid", None) or metrics.get("mid")
            emit_quotes(
                [
                    {
                        "ts": time.time(),
                        "instrument": name,
                        "mid": mid,
                        "bid_px": our_bid,
                        "ask_px": our_ask,
                        "bid_amt": (
                            float(intent.bids[0].amount)
                            if getattr(intent, "bids", None)
                            else None
                        ),
                        "ask_amt": (
                            float(intent.asks[0].amount)
                            if getattr(intent, "asks", None)
                            else None
                        ),
                        "n_bids": len(getattr(intent, "bids", None) or []),
                        "n_asks": len(getattr(intent, "asks", None) or []),
                        "reason": str(getattr(intent, "reason", "") or ""),
                        "book_spread_bps": getattr(intent, "book_spread_bps", None)
                        or metrics.get("book_spread_bps"),
                        "touch_bid": metrics.get("touch_bid"),
                        "touch_ask": metrics.get("touch_ask"),
                        "bid_dist_bps": metrics.get("bid_dist_bps"),
                        "ask_dist_bps": metrics.get("ask_dist_bps"),
                        "src": "live" if live_orders_enabled() else "paper",
                    }
                ]
            )
        except Exception:
            log.debug("clickhouse quote emit skipped", exc_info=True)

    def _maybe_trip_max_loss(
        self, snap: Any, names: list[str] | None = None
    ) -> None:
        """Latch hard USD max-loss kill from fee-on session/daily equity PnL."""
        if self._max_loss_tripped:
            return
        cfg = self._max_loss_cfg
        if cfg.max_loss_usd <= 0.0:
            return
        spot = 0.0
        try:
            if names:
                instruments = [{"instrument_name": n} for n in names]
                spot = float(self._spot(instruments) or 0.0)
        except Exception:
            spot = 0.0
        if spot <= 0.0:
            spot = float(self._spot_fallback or 0.0)
        tripped, pnl_usd, src = max_loss_breach(
            session_pnl_btc=getattr(snap, "session_pnl_btc", None),
            daily_pnl_btc=getattr(snap, "daily_pnl_btc", None),
            spot_usd=spot,
            max_loss_usd=cfg.max_loss_usd,
        )
        if not tripped or pnl_usd is None:
            return
        self._max_loss_tripped = True
        log.critical(
            "MAX_LOSS_USD TRIPPED pnl_usd=%.4f limit=%.2f src=%s spot=%.2f "
            "session_pnl_btc=%s daily_pnl_btc=%s — cancel + %s; disarm via "
            "DERIBIT_MM_MAX_LOSS_USD=0 (or raise) + restart deribit-mm",
            pnl_usd,
            cfg.max_loss_usd,
            src,
            spot,
            getattr(snap, "session_pnl_btc", None),
            getattr(snap, "daily_pnl_btc", None),
            "flatten" if cfg.flatten and self._flatten_cfg.enabled else "pause",
        )
        book_names = list(names or self._portfolio_names or [])
        if cfg.flatten and self._flatten_cfg.enabled and book_names and spot > 0:
            try:
                self._auto_flatten(book_names, spot, reason="max_loss_usd")
            except Exception:
                log.warning("max_loss flatten failed", exc_info=True)
                self._cancel_book_once("max_loss_usd")
        else:
            self._cancel_book_once("max_loss_usd")

    def _cancel_book_once(self, reason: str) -> None:
        """At most one cancel_all per cooldown window (portfolio / kill / stale)."""
        now = time.monotonic()
        if (
            reason == self._book_cancel_reason
            and (now - self._book_cancel_mono) < self._book_cancel_cooldown_s
        ):
            return
        try:
            result = self.gw.cancel_all()
            self._book_cancel_mono = now
            self._book_cancel_reason = reason
            log.warning("cancel_all once reason=%s result=%s", reason, result)
        except Exception:
            log.warning("cancel_all failed reason=%s", reason, exc_info=True)

    def _flatten_usd_amount(self, size_btc: float, spot: float) -> float:
        """Map |BTC delta| → Deribit USD ``amount`` stepped by contract size."""
        con = float(self.engine.config.contract_size or 10.0)
        min_o = float(self.engine.config.min_order_size or 10.0)
        if spot <= 0 or con <= 0:
            return min_o
        raw = abs(float(size_btc)) * float(spot)
        n = max(1, int(round(raw / con)))
        return max(min_o, float(n * con))

    def _auto_flatten(
        self,
        names: list[str],
        spot: float,
        *,
        reason: str = "max_net_delta",
    ) -> None:
        """Cancel resting, then reduce-only market closes until ``|net| < soft``.

        Consumes Agent D ``target_flatten_sizes`` / ``soft_band_btc`` and Agent E
        ``flatten_required``. Cooldown between bursts; no idle "waiting" path.
        """
        cfg = self._flatten_cfg
        hard = float(self.engine.config.max_net_delta_btc or 0.0)
        soft = soft_band_btc(hard) if hard > 0 else 0.0
        min_usd = float(self.engine.config.min_order_size or 10.0)

        self._cancel_book_once(reason)

        if not cfg.enabled:
            log.warning(
                "flatten skipped auto_flatten=0 net fuse reason=%s — enable "
                "DERIBIT_MM_AUTO_FLATTEN=1",
                reason,
            )
            return

        now = time.monotonic()
        if self._flatten_mono > 0 and (now - self._flatten_mono) < cfg.cooldown_s:
            log.info(
                "flatten cooldown remaining=%.1fs reason=%s",
                cfg.cooldown_s - (now - self._flatten_mono),
                reason,
            )
            return
        self._flatten_mono = now

        t_end = now + cfg.timeout_s
        placed = 0
        while not self._stop and time.monotonic() < t_end:
            try:
                # Force private snapshot before reduce-only decisions.
                pos_list = list(self.gw.positions(refresh=True) or [])
            except Exception:
                log.warning("flatten positions() failed", exc_info=True)
                break
            snap = portfolio_snapshot(
                pos_list, names=names, equity_btc=self._equity_btc, spot=spot
            )
            net = float(snap.net_delta_btc)
            if abs(net) < soft or (soft <= 0 and abs(net) <= 0):
                log.warning(
                    "flatten done net=%.6g soft=%.6g hard=%.6g placed=%d reason=%s",
                    net,
                    soft,
                    hard,
                    placed,
                    reason,
                )
                return

            targets = target_flatten_sizes(
                names,
                snap.sizes_btc,
                spot,
                target_abs_net=soft,
                min_order_usd=min_usd,
            )
            if not targets:
                log.warning(
                    "flatten no targets net=%.6g soft=%.6g reason=%s",
                    net,
                    soft,
                    reason,
                )
                return

            hs = hedge_side(net)
            flatten_rows: list[dict[str, Any]] = []
            for name, delta_btc in targets.items():
                amt = self._flatten_usd_amount(delta_btc, spot)
                side = "sell" if delta_btc < 0 else "buy"
                place = self.gw.sell if side == "sell" else self.gw.buy
                try:
                    res = place(
                        instrument_name=name,
                        amount=amt,
                        type="market",
                        reduce_only=True,
                    )
                    placed += 1
                    log.warning(
                        "flatten %s %s amt=%.0f delta_btc=%.6g net=%.6g hedge=%s → %s",
                        side,
                        name,
                        amt,
                        delta_btc,
                        net,
                        hs,
                        _order_result_summary(res),
                    )
                    flatten_rows.append(
                        {
                            "ts": time.time(),
                            "instrument": name,
                            "side": side,
                            "price": float(spot),
                            "amount": float(amt),
                            "amount_btc": abs(float(delta_btc)),
                            "liquidity": "T",
                            "trade_id": f"flatten:{reason}:{name}",
                            "src": "flatten",
                        }
                    )
                except Exception as e:
                    log.warning(
                        "flatten reject %s %s amt=%.0f: %s",
                        side,
                        name,
                        amt,
                        e,
                    )
            if flatten_rows:
                try:
                    from deribit_mm.clickhouse import emit_fills

                    emit_fills(flatten_rows)
                except Exception:
                    log.debug("clickhouse flatten emit skipped", exc_info=True)
            time.sleep(cfg.poll_s)

        try:
            pos_list = list(self.gw.positions() or [])
            snap = portfolio_snapshot(
                pos_list, names=names, equity_btc=self._equity_btc, spot=spot
            )
            net_end = float(snap.net_delta_btc)
        except Exception:
            net_end = float("nan")
        log.warning(
            "flatten timeout net=%.6g soft=%.6g placed=%d reason=%s",
            net_end,
            soft,
            placed,
            reason,
        )

    def _cancel_instrument_orders(self, name: str) -> int:
        """Cancel resting orders on one name only (never book-wide)."""
        n = 0
        try:
            for o in self.gw.open_orders(name) or []:
                if not isinstance(o, dict):
                    continue
                oid = o.get("order_id") or o.get("orderId")
                if not oid:
                    continue
                try:
                    self.gw.cancel(order_id=str(oid))
                    n += 1
                except Exception:
                    log.debug("cancel %s oid=%s failed", name, oid, exc_info=True)
        except Exception:
            log.debug("open_orders failed for %s", name, exc_info=True)
        return n

    def _order_side(self, order: dict[str, Any]) -> str:
        raw = str(order.get("direction") or order.get("side") or "").lower()
        if raw in ("buy", "bid", "long"):
            return "buy"
        if raw in ("sell", "ask", "short"):
            return "sell"
        return raw

    def _reconcile_side(
        self,
        *,
        name: str,
        side: str,
        desired: list[Any],
        resting: list[dict[str, Any]],
        tick: float = 0.0,
        contract_size: float = 10.0,
    ) -> None:
        """Amend in place when possible; cancel extras; place missing layers.

        Skip edit when price is within ``tick * DERIBIT_MM_REQUOTE_TICK_EPS`` of
        the desired layer and amount is unchanged within half a contract step.
        """
        place = self.gw.buy if side == "buy" else self.gw.sell
        for i, layer in enumerate(desired):
            if i < len(resting):
                o = resting[i]
                oid = o.get("order_id") or o.get("orderId")
                opx = float(o.get("price") or 0)
                oamt = float(o.get("amount") or o.get("remaining_amount") or 0)
                if oid and layer_within_tick(
                    opx=opx,
                    oamt=oamt,
                    price=float(layer.price),
                    amount=float(layer.amount),
                    tick=tick,
                    contract_size=contract_size,
                ):
                    continue  # already correct within tick — no cancel/edit
                if oid:
                    try:
                        edit_kwargs: dict[str, Any] = {
                            "order_id": str(oid),
                            "amount": layer.amount,
                            "price": layer.price,
                        }
                        ro = bool(getattr(layer, "reduce_only", False))
                        if ro:
                            edit_kwargs["reduce_only"] = True
                        res = self.gw.edit(**edit_kwargs)
                        log.info(
                            "edit %s %s oid=%s px=%s amt=%.0f ro=%s → %s",
                            side,
                            name,
                            oid,
                            layer.price,
                            layer.amount,
                            ro,
                            _order_result_summary(res),
                        )
                        continue
                    except Exception as e:
                        log.debug(
                            "edit failed %s %s: %s — cancel+replace", name, oid, e
                        )
                        try:
                            self.gw.cancel(order_id=str(oid))
                        except Exception:
                            pass
            try:
                place_kwargs: dict[str, Any] = {
                    "instrument_name": name,
                    "amount": layer.amount,
                    "type": "limit",
                    "price": layer.price,
                    "post_only": True,
                }
                ro = bool(getattr(layer, "reduce_only", False))
                if ro:
                    place_kwargs["reduce_only"] = True
                res = place(**place_kwargs)
                log.info(
                    "%s %s amt=%.0f px=%s ro=%s → %s",
                    side,
                    name,
                    layer.amount,
                    layer.price,
                    ro,
                    _order_result_summary(res),
                )
            except Exception as e:
                log.warning(
                    "%s reject %s amt=%.0f px=%s: %s",
                    side,
                    name,
                    layer.amount,
                    layer.price,
                    e,
                )
        for o in resting[len(desired) :]:
            oid = o.get("order_id") or o.get("orderId")
            if oid:
                try:
                    self.gw.cancel(order_id=str(oid))
                except Exception:
                    log.debug("excess cancel failed %s", oid, exc_info=True)

    def _paper_pos_overlay(
        self, pos_list: list[Any], names: list[str]
    ) -> list[dict[str, Any]]:
        """Merge local paper inventory onto gateway positions (account stays flat)."""
        by_name: dict[str, dict[str, Any]] = {}
        for p in pos_list or []:
            if isinstance(p, dict) and p.get("instrument_name"):
                by_name[str(p["instrument_name"])] = dict(p)
        for name in names:
            paper = float(self._paper_pos_btc.get(name, 0.0) or 0.0)
            if abs(paper) < 1e-12:
                continue
            row = by_name.get(name) or {"instrument_name": name}
            try:
                base = float(row.get("size_currency") or 0.0)
            except (TypeError, ValueError):
                base = 0.0
            row["size_currency"] = base + paper
            by_name[name] = row
        return list(by_name.values())

    def _store_paper_quotes(self, intent: Any) -> None:
        if not self._paper_sim_fills or live_orders_enabled():
            return
        from deribit_mm.strategy.sim_fills import quotes_from_intent_layers

        name = str(getattr(intent, "instrument_name", "") or "")
        if not name:
            return
        if getattr(intent, "cancel_all", False) or getattr(intent, "cancel_instrument", False):
            self._paper_quotes.pop(name, None)
            return
        if getattr(intent, "no_trade", False):
            self._paper_quotes[name] = ([], [])
            return
        bids = quotes_from_intent_layers(getattr(intent, "bids", None) or [])
        asks = quotes_from_intent_layers(getattr(intent, "asks", None) or [])
        self._paper_quotes[name] = (bids, asks)

    def _emit_paper_sim_fills(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        try:
            from deribit_mm.clickhouse import emit_fills

            emit_fills(rows)
        except Exception:
            log.debug("paper sim fill emit skipped", exc_info=True)
        if self._markout is not None:
            try:
                self._markout.schedule_fills(
                    rows,
                    mids_by_instrument=dict(self._last_mids),
                    live=False,
                )
            except Exception:
                log.debug("paper sim markout schedule skipped", exc_info=True)

    def _match_paper_sim_prints(
        self,
        name: str,
        prints: list[Any],
        *,
        tick: float,
        mid: float | None,
    ) -> int:
        """Match public tape prints to virtual paper quotes → CH fills (live=0)."""
        if not self._paper_sim_fills or live_orders_enabled():
            return 0
        if not prints:
            return 0
        book = self._paper_quotes.get(name)
        if not book:
            return 0
        bids, asks = list(book[0]), list(book[1])
        if not bids and not asks:
            return 0
        from deribit_mm.strategy.sim_fills import (
            apply_aggressor_to_quotes,
            default_fee_floor_slack_ticks,
            sim_fill_to_ch_row,
        )

        mid_f = float(mid) if mid is not None and float(mid) > 0 else 0.0
        if mid_f <= 0.0 and self._last_mids.get(name):
            mid_f = float(self._last_mids[name])
        slack = default_fee_floor_slack_ticks(
            mid_f if mid_f > 0 else 1.0,
            float(tick) if tick > 0 else 0.5,
            half_spread_bps=self._paper_slack_bps,
            pad_ticks=self._paper_slack_pad,
        )
        rows: list[dict[str, Any]] = []
        n_fills = 0
        for ev in prints:
            side = str(getattr(ev, "side", "") or "").strip().lower()
            try:
                px = float(getattr(ev, "price", 0.0) or 0.0)
                sz = float(getattr(ev, "size", 0.0) or 0.0)
                ts = float(getattr(ev, "ts", time.time()) or time.time())
            except (TypeError, ValueError):
                continue
            tid = str(getattr(ev, "trade_id", "") or "")
            fills, bids, asks = apply_aggressor_to_quotes(
                instrument=name,
                trade_side=side,
                trade_px=px,
                trade_sz=sz,
                trade_ts=ts,
                trade_id=tid,
                bids=bids,
                asks=asks,
                tick=float(tick) if tick > 0 else 0.5,
                slack_ticks=slack,
            )
            for fill in fills:
                # buy fill → +btc; sell fill → -btc
                signed = float(fill.amount_btc) if fill.side == "buy" else -float(
                    fill.amount_btc
                )
                self._paper_pos_btc[name] = float(
                    self._paper_pos_btc.get(name, 0.0) or 0.0
                ) + signed
                self._fees_est_btc += abs(float(fill.amount_btc)) * (
                    float(self._fees.maker_fee_bps) * 1e-4
                )
                rows.append(
                    sim_fill_to_ch_row(
                        fill,
                        src=self._paper_sim_src,
                        maker_fee_bps=float(self._fees.maker_fee_bps),
                        strategy_id=self._strategy_id,
                    )
                )
                n_fills += 1
                if self._antifarm is not None:
                    try:
                        from deribit_mm.strategy.antifarm import LastFill

                        self._last_fill_by_inst[name] = LastFill(
                            instrument=name,
                            side=fill.side,
                            price=float(fill.price),
                            mono=time.monotonic(),
                            ts=float(fill.ts),
                        )
                    except Exception:
                        pass
        self._paper_quotes[name] = (bids, asks)
        if rows:
            self._emit_paper_sim_fills(rows)
            log.info(
                "paper_sim_fills name=%s n=%d src=%s live=0 pos_btc=%.6g "
                "bids_left=%d asks_left=%d",
                name,
                n_fills,
                self._paper_sim_src,
                float(self._paper_pos_btc.get(name, 0.0) or 0.0),
                len(bids),
                len(asks),
            )
        return n_fills

    def _paper_sim_flatten(
        self, names: list[str], spot: float, *, reason: str
    ) -> None:
        """Synthetic flatten of paper inventory only — no venue orders."""
        if not self._paper_sim_fills or live_orders_enabled():
            return
        from deribit_mm.strategy.sim_fills import SimFill, sim_fill_to_ch_row

        rows: list[dict[str, Any]] = []
        now = time.time()
        for name in names:
            pos = float(self._paper_pos_btc.get(name, 0.0) or 0.0)
            if abs(pos) < 1e-12:
                self._paper_quotes.pop(name, None)
                continue
            mid = self._last_mids.get(name) or spot
            if mid is None or float(mid) <= 0:
                self._paper_pos_btc[name] = 0.0
                self._paper_quotes.pop(name, None)
                continue
            mid_f = float(mid)
            side = "sell" if pos > 0 else "buy"
            amt_btc = abs(pos)
            amt_usd = amt_btc * mid_f
            fill = SimFill(
                instrument=name,
                side=side,
                price=mid_f,
                amount=amt_usd,
                amount_btc=amt_btc,
                ts=now,
                trade_id=f"sim-flatten:{reason}:{name}:{now:.3f}",
                layer=0,
                aggressor_side="buy" if side == "sell" else "sell",
                aggressor_px=mid_f,
            )
            rows.append(
                sim_fill_to_ch_row(
                    fill,
                    src=self._paper_sim_src,
                    maker_fee_bps=float(self._fees.maker_fee_bps),
                    strategy_id=self._strategy_id,
                )
            )
            self._paper_pos_btc[name] = 0.0
            self._paper_quotes.pop(name, None)
        if rows:
            self._emit_paper_sim_fills(rows)
            log.info(
                "paper_sim_flatten reason=%s n=%d src=%s live=0",
                reason,
                len(rows),
                self._paper_sim_src,
            )

    def _poll_and_requote(self, instruments: list[dict[str, Any]], reason: str) -> None:
        spot = self._spot(instruments)
        if spot <= 0:
            return
        try:
            pos_list = list(self.gw.positions() or [])
            positions = {p.get("instrument_name"): p for p in pos_list}
        except Exception:
            pos_list = []
            positions = {}
        names = [i["instrument_name"] for i in instruments if i.get("instrument_name")]
        if self._paper_sim_fills and not live_orders_enabled():
            pos_list = self._paper_pos_overlay(pos_list, names)
            positions = {p.get("instrument_name"): p for p in pos_list if p.get("instrument_name")}
        snap = portfolio_snapshot(
            pos_list, names=names, equity_btc=self._equity_btc, spot=spot
        )
        n = max(1, len(instruments))

        # Hard net-delta fuse: coalesce cancel + reduce-only flatten (no idle wait).
        # When DERIBIT_MM_DISCRETE_HEDGE=1 (paper soak only — live stays 0):
        # Carr soft-PT also fires at soft band (pull toward soft via _auto_flatten).
        max_net = float(self.engine.config.max_net_delta_btc or 0.0)
        soft_net = soft_band_btc(max_net) if max_net > 0 else 0.0
        abs_net = abs(snap.net_delta_btc)
        if max_net > 0 and abs_net >= max_net:
            if self._paper_sim_fills and not live_orders_enabled():
                self._paper_sim_flatten(names, spot, reason="max_net_delta")
            else:
                self._auto_flatten(names, spot, reason="max_net_delta")
            return
        if (
            discrete_hedge_enabled()
            and soft_net > 0
            and abs_net >= soft_net
        ):
            if self._paper_sim_fills and not live_orders_enabled():
                self._paper_sim_flatten(names, spot, reason="discrete_soft_pt")
            else:
                self._auto_flatten(names, spot, reason="discrete_soft_pt")
            return

        # Same-cycle + multi-cycle fill races on micro equity: N names can each
        # post a min clip before positions refresh, and a stale snapshot lets the
        # next cycle add another full set. Cap concurrent clips (default 4/side
        # ≈ headroom under max_net≈0.0008), charge resting once at cycle start,
        # and only shrink budget if mid-book refresh shows net moving toward kill.
        min_clip = float(self.engine.config.min_order_size) / float(spot)
        try:
            max_side_clips = max(
                1, int(os.environ.get("DERIBIT_MM_MAX_SIDE_CLIPS", "4") or 4)
            )
        except ValueError:
            max_side_clips = 4

        def _side_budgets(net: float) -> tuple[int, int]:
            if max_net <= 0 or min_clip <= 0 or not math.isfinite(min_clip):
                return 10**9, 10**9
            budget_cap = float(max_net) * 0.85
            bids = max(0, int(math.floor((budget_cap - net) / min_clip)))
            asks = max(0, int(math.floor((budget_cap + net) / min_clip)))
            return min(bids, max_side_clips), min(asks, max_side_clips)

        bid_clips_left, ask_clips_left = _side_budgets(snap.net_delta_btc)
        try:
            # Cache-first (gateway default). Avoid private REST spam.
            all_oo = [o for o in (self.gw.open_orders() or []) if isinstance(o, dict)]
        except Exception:
            all_oo = []
        rest_buys = sum(1 for o in all_oo if self._order_side(o) == "buy")
        rest_sells = sum(1 for o in all_oo if self._order_side(o) == "sell")
        bid_clips_left = max(0, bid_clips_left - rest_buys)
        ask_clips_left = max(0, ask_clips_left - rest_sells)
        # Never starve the correcting side when book is skewed.
        bid_clips_left, ask_clips_left = reserve_hedge_side_clips(
            bid_clips_left, ask_clips_left, snap.net_delta_btc
        )

        stale_hit = False
        # intent = this-cycle names with ≥1 post-clip side surviving cancel/no_trade
        # (dry→dry_run place; live→OE submit). quoted (log) = exchange presence only.
        intent_n = 0
        woken = 0
        hot_intents: list[Any] = []
        hot_ticks: dict[str, float] = {}
        for inst in instruments:
            name = inst.get("instrument_name")
            if not name:
                continue
            # Mid-book: recompute clip budgets from cycle-start net + local resting
            # accounting only. Do NOT private/get_positions per name (starves OE).
            try:
                hb, ha = _side_budgets(snap.net_delta_btc)
                bid_clips_left = min(bid_clips_left, hb)
                ask_clips_left = min(ask_clips_left, ha)
                bid_clips_left, ask_clips_left = reserve_hedge_side_clips(
                    bid_clips_left, ask_clips_left, snap.net_delta_btc
                )
            except Exception:
                log.debug("mid-book budget refresh failed", exc_info=True)
            try:
                bbo = self._bbo(name)
            except Exception:
                continue
            # Thin dated futures: soft stale → RPC. Hard-stop only if REQUIRE_SHM_MD.
            if self.md_cache.config.require_shm_md and not self.md_cache.is_fresh(name):
                stale_hit = True
                continue
            bid, ask = bbo.get("bid"), bbo.get("ask")
            mid = None
            if bid is not None and ask is not None:
                mid = 0.5 * (float(bid) + float(ask))
            elif bid is not None:
                mid = float(bid)
            elif ask is not None:
                mid = float(ask)
            if mid is not None:
                self._last_mids[name] = float(mid)
            tick = float(inst.get("tick_size") or inst.get("tickSize") or 0.5)
            recent_prints = None
            # Paper sim fills: drain tape every cycle (not only on requote) so
            # resting virtual quotes can fill between mid-drift wakes.
            # When TOXICITY=1 use full TTL window (same as quote path); otherwise
            # cursor drain for Cartea. Matching must still run with tox on.
            if (
                self._paper_sim_fills
                and not live_orders_enabled()
                and self._tape is not None
            ):
                try:
                    if self._tox_on:
                        recent_prints = self._tape.recent_window(
                            name, window_s=self._tape_window_s
                        )
                    else:
                        recent_prints = self._tape.recent_prints(
                            name, window_s=self._tape_window_s
                        )
                except Exception:
                    log.debug("tape recent_prints failed name=%s", name, exc_info=True)
                    recent_prints = None
                if recent_prints:
                    self._match_paper_sim_prints(
                        name, recent_prints, tick=tick, mid=mid
                    )
                    # Account is flat; paper inventory is authoritative for this unit.
                    positions[name] = {
                        "instrument_name": name,
                        "size_currency": float(
                            self._paper_pos_btc.get(name, 0.0) or 0.0
                        ),
                    }
                    try:
                        snap = portfolio_snapshot(
                            list(positions.values()),
                            names=names,
                            equity_btc=self._equity_btc,
                            spot=spot,
                        )
                    except Exception:
                        log.debug("paper snap refresh failed", exc_info=True)
            if mid is None or not self.loop.should_requote(name, mid, reason):
                continue
            woken += 1
            self.loop.set_inflight(name, True)
            try:
                # Refund this name's resting clips (charged book-wide at cycle start)
                # before applying desired layers for this name.
                name_oo = [
                    o
                    for o in all_oo
                    if isinstance(o, dict) and o.get("instrument_name") == name
                ]
                bid_clips_left += sum(1 for o in name_oo if self._order_side(o) == "buy")
                ask_clips_left += sum(1 for o in name_oo if self._order_side(o) == "sell")
                pos = positions.get(name) or {}
                size = position_size_btc(pos, spot)
                if recent_prints is None and self._tape is not None:
                    try:
                        if self._tox_on:
                            # Toxicity needs the full TTL window (not Cartea cursor drain).
                            recent_prints = self._tape.recent_window(
                                name, window_s=self._tape_window_s
                            )
                        else:
                            # Incremental drain for Cartea; engine also dedupes by trade_id.
                            recent_prints = self._tape.recent_prints(
                                name, window_s=self._tape_window_s
                            )
                    except Exception:
                        log.debug("tape recent_prints failed name=%s", name, exc_info=True)
                        recent_prints = None
                bn = self._fetch_binance_mid()
                bn_kwargs: dict[str, Any] = {}
                if bn is not None:
                    bn_kwargs = {
                        "binance_mid": float(bn["mid"]),
                        "binance_bid": (
                            float(bn["bid"]) if bn.get("bid") is not None else None
                        ),
                        "binance_ask": (
                            float(bn["ask"]) if bn.get("ask") is not None else None
                        ),
                        "binance_bid_sz": (
                            float(bn["bid_sz"]) if bn.get("bid_sz") is not None else None
                        ),
                        "binance_ask_sz": (
                            float(bn["ask_sz"]) if bn.get("ask_sz") is not None else None
                        ),
                        "ts_ms": (
                            int(bn["ts_exch_ms"])
                            if bn.get("ts_exch_ms") is not None
                            else int(float(bn.get("ts") or 0) * 1000)
                        ),
                    }
                _bid_sz = bbo.get("bid_amount")
                if _bid_sz is None:
                    _bid_sz = bbo.get("bid_sz")
                _ask_sz = bbo.get("ask_amount")
                if _ask_sz is None:
                    _ask_sz = bbo.get("ask_sz")
                carry_kwargs: dict[str, Any] = {}
                if self._carry_feed is not None:
                    now_s = time.time()
                    self._carry_feed.maybe_refresh_dvol(now_s)
                    if spot is not None and float(spot) > 0:
                        self._carry_feed.push_mid(now_s, float(spot))
                    stale_reason = self._carry_feed.stale_reason(now_s)
                    carry_kwargs = {
                        "carry_target_btc": self._carry_feed.target(
                            self._equity_btc, now_s=now_s
                        ),
                        "carry_score": self._carry_feed.score,
                    }
                    if now_s - self._carry_log_mono >= 30.0:
                        self._carry_log_mono = now_s
                        log.info(
                            "carry_target fresh=%s stale_reason=%s target=%.6g score=%.4f "
                            "horizon=%s dvol=%s dvol_ts=%s rv24=%s rv_ts=%s "
                            "rv30d=%s premium=%s premium_slow=%s",
                            int(stale_reason is None),
                            stale_reason,
                            carry_kwargs["carry_target_btc"],
                            float(self._carry_feed.score),
                            self._carry_feed.horizon,
                            self._carry_feed.dvol,
                            self._carry_feed.dvol_ts_s,
                            self._carry_feed.rv,
                            self._carry_feed.rv_ts_s,
                            self._carry_feed.rv_slow,
                            self._carry_feed.premium,
                            self._carry_feed.premium_slow,
                        )
                    # Carry is a required input for this env-gated strategy.
                    # Missing/stale input fails closed: target=0 and no quote intents.
                    if stale_reason is not None:
                        continue
                intent = self.engine.compute_quotes(
                    inst,
                    bid=float(bid) if bid is not None else None,
                    ask=float(ask) if ask is not None else None,
                    spot=spot,
                    equity_btc=self._equity_btc,
                    position_size=size,
                    n_instruments=n,
                    portfolio_net_delta_btc=snap.net_delta_btc,
                    now=datetime.now(timezone.utc),
                    recent_prints=recent_prints,
                    bid_sz=float(_bid_sz) if _bid_sz is not None else None,
                    ask_sz=float(_ask_sz) if _ask_sz is not None else None,
                    **bn_kwargs,
                    **carry_kwargs,
                )
                self._maybe_log_mo_alpha(name, intent, recent_prints)
                self._maybe_log_trend_fair(name, intent)
                self._maybe_log_basis(name, intent, bn)
                if intent.bids and bid_clips_left <= 0:
                    intent.bids = []
                elif intent.bids and len(intent.bids) > bid_clips_left:
                    intent.bids = list(intent.bids)[:bid_clips_left]
                if intent.asks and ask_clips_left <= 0:
                    intent.asks = []
                elif intent.asks and len(intent.asks) > ask_clips_left:
                    intent.asks = list(intent.asks)[:ask_clips_left]
                tick = float(
                    inst.get("tick_size") or inst.get("tickSize") or 0.5
                )
                con = float(
                    inst.get("contract_size")
                    or inst.get("contractSize")
                    or self.engine.config.contract_size
                    or 10.0
                )
                hot_intents.append(intent)
                hot_ticks[name] = tick
                self._apply_intent(intent, tick=tick, contract_size=con)
                self._store_paper_quotes(intent)
                self._emit_quote_ch(
                    name=name,
                    intent=intent,
                    touch_bid=float(bid) if bid is not None else None,
                    touch_ask=float(ask) if ask is not None else None,
                    tick=tick,
                )
                bid_clips_left = max(0, bid_clips_left - len(intent.bids))
                ask_clips_left = max(0, ask_clips_left - len(intent.asks))
                # intent_n: surviving place sides only (not cancel/no_trade/empty).
                if (
                    (intent.bids or intent.asks)
                    and not getattr(intent, "cancel_all", False)
                    and not getattr(intent, "cancel_instrument", False)
                    and not getattr(intent, "no_trade", False)
                    and not getattr(intent, "flatten_required", False)
                ):
                    intent_n += 1
                if intent.mid is not None:
                    self.loop.mark_quoted(name, intent.mid)
            finally:
                self.loop.set_inflight(name, False)

        if hot_ctrl.publish_enabled() and hot_intents:
            try:
                hot_ctrl.publish_from_intents(
                    hot_intents,
                    requote_min_ms=float(self.loop.config.requote_min_ms),
                    tick_by_instrument=hot_ticks,
                )
            except Exception:
                log.debug("hot_ctrl publish failed", exc_info=True)

        # resting = portfolio names with ≥1 OE open order (live only).
        # quoted (operator-facing) == resting: never count dry_run phantoms as
        # quoted while LIVE_ORDERS=0 (Deribit UI empty ⇒ quoted=0/n).
        live = live_orders_enabled()
        resting = 0
        if live:
            try:
                oo_end = [
                    o for o in (self.gw.open_orders() or []) if isinstance(o, dict)
                ]
                name_set = set(names)
                resting = len(
                    {
                        str(o.get("instrument_name") or "")
                        for o in oo_end
                        if str(o.get("instrument_name") or "") in name_set
                        and self._order_side(o) in ("buy", "sell")
                    }
                )
            except Exception:
                log.debug("resting open_orders count failed", exc_info=True)
                resting = 0
        quoted = resting if live else 0

        # Always log when any name was woken (incl. cancel-only → quoted=0/n).
        if woken or resting:
            log.info(
                "book net_delta_btc=%.6g pct_delta=%s quoted=%d/%d intent=%d "
                "resting=%d live=%s",
                snap.net_delta_btc,
                f"{100.0 * snap.pct_delta:.2f}%" if snap.pct_delta is not None else "n/a",
                quoted,
                n,
                intent_n,
                resting,
                live,
            )

        if stale_hit and not self._stale_cancel_sent:
            self._cancel_book_once("shm_md_stale_required")
            self._stale_cancel_sent = True
        elif not stale_hit:
            self._stale_cancel_sent = False



    def _mid_for_markout(self, instrument: str) -> float | None:
        name = str(instrument)
        mid = self._last_mids.get(name)
        if mid is not None and mid > 0:
            return float(mid)
        try:
            bbo = self._bbo(name)
        except Exception:
            bbo = None
        if not isinstance(bbo, dict):
            return None
        bid, ask = bbo.get("bid"), bbo.get("ask")
        if bid is not None and ask is not None:
            return 0.5 * (float(bid) + float(ask))
        if bid is not None:
            return float(bid)
        if ask is not None:
            return float(ask)
        return None

    def _fetch_binance_mid(self) -> dict[str, Any] | None:
        if self._tape is None or not self._basis_on:
            return None
        try:
            return self._tape.binance_mid(
                self._binance_symbol, max_age_s=self._binance_max_age_s
            )
        except Exception:
            log.debug("binance_mid fetch failed", exc_info=True)
            return None

    def _maybe_log_basis(
        self,
        name: str,
        intent: Any,
        bn: dict[str, Any] | None,
    ) -> None:
        if not self._basis_on:
            return
        now = time.monotonic()
        if now - self._basis_log_mono < 5.0:
            return
        reason = str(getattr(intent, "reason", "") or "")
        bn_mid = None if bn is None else bn.get("mid")
        interesting = (
            bn_mid is not None
            or reason.startswith("basis")
            or "basis" in reason
        )
        if not interesting and bn is None:
            # Still log occasionally when feed missing so soak is not silent.
            if now - self._basis_log_mono < 30.0:
                return
        self._basis_log_mono = now
        snap = getattr(self.engine, "_last_basis_snap", None)
        log.info(
            "basis name=%s binance_mid=%s fair_mid=%s skew_bps=%s basis_bps=%s "
            "reason=%s bids=%d asks=%d",
            name,
            bn_mid,
            None if snap is None else getattr(snap, "fair_mid", None),
            None if snap is None else getattr(snap, "skew_bps", None),
            None if snap is None else getattr(snap, "basis_bps", None),
            reason or "-",
            len(getattr(intent, "bids", None) or ()),
            len(getattr(intent, "asks", None) or ()),
        )

    def _maybe_log_trend_fair(self, name: str, intent: Any) -> None:
        """Info-log trend regulator snapshot on paper soak (throttled)."""
        trend_on = os.environ.get("DERIBIT_MM_TREND_FAIR", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        if not trend_on:
            return
        now = time.monotonic()
        last = getattr(self, "_trend_log_mono", 0.0)
        if now - float(last) < 5.0:
            return
        regime = str(getattr(intent, "trend_regime", "") or "")
        z = getattr(intent, "trend_z", None)
        skew = getattr(intent, "trend_skew_bps", None)
        if not regime and z is None and skew is None:
            return
        self._trend_log_mono = now
        log.info(
            "trend_fair name=%s regime=%s z=%s zf_skew=%s q*=%s pad=%s fair=%s reason=%s",
            name,
            regime or "-",
            None if z is None else f"{float(z):.3f}",
            None if skew is None else f"{float(skew):.3f}",
            None
            if getattr(intent, "trend_q_target", None) is None
            else f"{float(intent.trend_q_target):.5g}",
            None
            if getattr(intent, "trend_width_pad_bps", None) is None
            else f"{float(intent.trend_width_pad_bps):.3f}",
            None
            if getattr(intent, "trend_fair", None) is None
            else f"{float(intent.trend_fair):.2f}",
            str(getattr(intent, "reason", "") or "-"),
        )

    def _maybe_log_mo_alpha(
        self,
        name: str,
        intent: Any,
        recent_prints: list[Any] | None,
    ) -> None:
        """Info-log Cartea α/skew/pause so paper soak is not silent."""
        mo_on = os.environ.get("DERIBIT_MM_MO_ALPHA", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        if not mo_on:
            return
        now = time.monotonic()
        if now - self._mo_log_mono < 5.0:
            return
        tr = getattr(self.engine, "_mo_alpha", {}).get(name)
        alpha = float(getattr(tr, "alpha", 0.0) or 0.0) if tr is not None else 0.0
        n_prints = len(recent_prints or ())
        reason = str(getattr(intent, "reason", "") or "")
        interesting = (
            n_prints > 0
            or abs(alpha) > 1e-6
            or reason.startswith("mo_alpha")
            or "mo_alpha" in reason
        )
        if not interesting:
            return
        self._mo_log_mono = now
        log.info(
            "mo_alpha name=%s alpha=%.4f n_new_prints=%d no_trade=%s reason=%s "
            "bids=%d asks=%d",
            name,
            alpha,
            n_prints,
            bool(getattr(intent, "no_trade", False)),
            reason or "-",
            len(getattr(intent, "bids", None) or ()),
            len(getattr(intent, "asks", None) or ()),
        )

    def _apply_intent(
        self,
        intent: Any,
        *,
        tick: float = 0.5,
        contract_size: float = 10.0,
    ) -> None:
        # Hard fuse: cancel + reduce-only flatten (Agent E flatten_required).
        # Sepp/Carr soft-PT is gated by DERIBIT_MM_DISCRETE_HEDGE (default off);
        # live deribit-mm keeps the flag at 0. Paper discrete-hedge unit enables it.
        if getattr(intent, "flatten_required", False) or (
            intent.cancel_all and intent.reason == "max_net_delta"
        ):
            names = list(self._portfolio_names) or [intent.instrument_name]
            spot = float(intent.mid or 0.0)
            if spot <= 0:
                spot = self._spot_fallback if self._spot_fallback > 0 else 0.0
            if self._paper_sim_fills and not live_orders_enabled():
                self._paper_sim_flatten(
                    names, spot if spot > 0 else 1.0, reason=intent.reason or "max_net_delta"
                )
                return
            if spot <= 0:
                self._cancel_book_once(intent.reason or "max_net_delta")
                return
            self._auto_flatten(
                names,
                spot,
                reason=intent.reason or "max_net_delta",
            )
            return
        # Book-wide only for non-flatten cancel_all (coalesced).
        if intent.cancel_all:
            if self._paper_sim_fills and not live_orders_enabled():
                for n in list(self._portfolio_names) or [intent.instrument_name]:
                    self._paper_quotes.pop(n, None)
                return
            self._cancel_book_once(intent.reason or "cancel_all")
            return
        # Per-name risk / BB: cancel that instrument only.
        if getattr(intent, "cancel_instrument", False):
            if self._paper_sim_fills and not live_orders_enabled():
                self._paper_quotes.pop(intent.instrument_name, None)
                log.info(
                    "%s paper_sim cancel_instrument (%s)",
                    intent.instrument_name,
                    intent.reason or "risk",
                )
                return
            n = self._cancel_instrument_orders(intent.instrument_name)
            log.info(
                "%s cancel_instrument (%s) n=%d",
                intent.instrument_name,
                intent.reason or "risk",
                n,
            )
            return
        if intent.no_trade:
            if self._paper_sim_fills and not live_orders_enabled():
                self._paper_quotes[intent.instrument_name] = ([], [])
            log.debug("%s no_trade reason=%s", intent.instrument_name, intent.reason)
            return

        name = intent.instrument_name
        # Antifarm: block reverse quotes that don't clear required edge after a fill.
        if self._antifarm is not None and getattr(self._antifarm, "enabled", False):
            try:
                from deribit_mm.strategy.antifarm import apply_antifarm

                fill = self._last_fill_by_inst.get(name)
                intent, af_msg = apply_antifarm(
                    intent,
                    fill,
                    now_mono=time.monotonic(),
                    tick=tick,
                    cfg=self._antifarm,
                )
                if af_msg:
                    log.info("antifarm %s %s", name, af_msg)
            except Exception:
                log.debug("antifarm apply failed %s", name, exc_info=True)

        # Paper sim fills: keep virtual resting quotes only — never hit OE/gateway
        # mutates (dry_run spam was rate-limiting the shared router).
        if self._paper_sim_fills and not live_orders_enabled():
            self._store_paper_quotes(intent)
            log.info(
                "requote %s bids=%d asks=%d mid=%s reason=%s model=%s half_bps=%s "
                "skew_bps=%s book_bps=%s bid_ro=%s ask_ro=%s xs=%s "
                "trend=%s tz=%s tskew=%s tq=%s live=%s paper_sim=1",
                name,
                len(intent.bids),
                len(intent.asks),
                intent.mid,
                intent.reason or "ok",
                getattr(intent, "quote_model", None) or self.engine.config.quote_model,
                None if getattr(intent, "half_bps", None) is None else f"{float(intent.half_bps):.2f}",
                None if getattr(intent, "skew_bps", None) is None else f"{float(intent.skew_bps):.2f}",
                None
                if getattr(intent, "book_spread_bps", None) is None
                else f"{float(intent.book_spread_bps):.2f}",
                bool(getattr(intent, "bid_reduce_only", False))
                or any(bool(getattr(x, "reduce_only", False)) for x in intent.bids),
                bool(getattr(intent, "ask_reduce_only", False))
                or any(bool(getattr(x, "reduce_only", False)) for x in intent.asks),
                getattr(intent, "xs_reason", None) or getattr(intent, "xs_band", None) or "-",
                getattr(intent, "trend_regime", None) or "-",
                None
                if getattr(intent, "trend_z", None) is None
                else f"{float(intent.trend_z):.2f}",
                None
                if getattr(intent, "trend_skew_bps", None) is None
                else f"{float(intent.trend_skew_bps):.2f}",
                None
                if getattr(intent, "trend_q_target", None) is None
                else f"{float(intent.trend_q_target):.5g}",
                False,
            )
            return

        # Paper soak: ignore exchange resting (may belong to live unit) so we
        # only emit dry_run places and never edit/cancel live oids.
        if live_orders_enabled():
            try:
                open_orders = [
                    o for o in (self.gw.open_orders(name) or []) if isinstance(o, dict)
                ]
            except Exception:
                open_orders = []
        else:
            open_orders = []
        buys = [o for o in open_orders if self._order_side(o) == "buy"]
        sells = [o for o in open_orders if self._order_side(o) == "sell"]
        buys.sort(key=lambda o: float(o.get("price") or 0), reverse=True)
        sells.sort(key=lambda o: float(o.get("price") or 0))

        self._reconcile_side(
            name=name,
            side="buy",
            desired=list(intent.bids),
            resting=buys,
            tick=tick,
            contract_size=contract_size,
        )
        self._reconcile_side(
            name=name,
            side="sell",
            desired=list(intent.asks),
            resting=sells,
            tick=tick,
            contract_size=contract_size,
        )
        log.info(
            "requote %s bids=%d asks=%d mid=%s reason=%s model=%s half_bps=%s "
            "skew_bps=%s book_bps=%s bid_ro=%s ask_ro=%s xs=%s live=%s",
            name,
            len(intent.bids),
            len(intent.asks),
            intent.mid,
            intent.reason or "ok",
            getattr(intent, "quote_model", None) or self.engine.config.quote_model,
            None if getattr(intent, "half_bps", None) is None else f"{float(intent.half_bps):.2f}",
            None if getattr(intent, "skew_bps", None) is None else f"{float(intent.skew_bps):.2f}",
            None
            if getattr(intent, "book_spread_bps", None) is None
            else f"{float(intent.book_spread_bps):.2f}",
            bool(getattr(intent, "bid_reduce_only", False))
            or any(bool(getattr(x, "reduce_only", False)) for x in intent.bids),
            bool(getattr(intent, "ask_reduce_only", False))
            or any(bool(getattr(x, "reduce_only", False)) for x in intent.asks),
            getattr(intent, "xs_reason", None) or getattr(intent, "xs_band", None) or "-",
            live_orders_enabled(),
        )



def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    runner = MarketMakerRunner()

    def _sig(signum: int, _frame: Any) -> None:
        log.info("signal %s — stopping MM", signum)
        runner.stop()

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    runner.run()


if __name__ == "__main__":
    main()
