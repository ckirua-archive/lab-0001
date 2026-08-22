"""Paper inventory MM: SHM BBO → join_as quotes → mid-cross sim fills.

LIVE OE is hard-off. Gateway dry OE exists on the C++ side but this runner never
submits orders — quote logging + paper fills only.

Sober stack (mirrors deribit live-fair-tox + inventory):
  join_as + κ width floor + soft/hard inventory skew/withdraw
  + toxicity widen / one-side pause
  + fair_cross (Kraken+BN) reservation
  + optional light OLS fair offset (arm-B)
"""

from __future__ import annotations

import json
import logging
import os
import signal
from datetime import datetime, timezone
from typing import Any

from hype_mm import shm_binder
from hype_mm.as_quote import make_join_as_quote
from hype_mm.clickhouse import HypeClickHouseSink
from hype_mm.config import HypeMmConfig
from hype_mm.cross_feeds import CrossVenueFeeds
from hype_mm.fair_cross import FairCrossConfig, compose_fair_cross
from hype_mm.inventory import InventoryBands, evaluate_inventory
from hype_mm.paper_sim import PaperState, apply_mid_cross
from hype_mm.signal_ols import SignalOlsConfig, SignalOlsTracker
from hype_mm.toxicity import ToxicityConfig, ToxicityTracker

log = logging.getLogger("hype_mm")

BP = 1e-4


class Runner:
    def __init__(self, cfg: HypeMmConfig) -> None:
        self.cfg = cfg
        self.state = PaperState()
        self.ch = HypeClickHouseSink()
        if not cfg.clickhouse:
            self.ch.enabled = False
        self._stop = False
        self._ticks = 0
        self._quotes = 0
        self._fills = 0
        self._tox_pauses = 0
        self._inv_pauses = 0
        self._fair_cfg = FairCrossConfig.from_env()
        self._tox_cfg = ToxicityConfig.from_env()
        if cfg.toxicity and not self._tox_cfg.enabled:
            self._tox_cfg = ToxicityConfig(
                enabled=True,
                window_s=self._tox_cfg.window_s,
                jump_bps=self._tox_cfg.jump_bps,
                imbalance=self._tox_cfg.imbalance,
                widen_bps=self._tox_cfg.widen_bps,
                widen_score=self._tox_cfg.widen_score,
                no_trade_score=self._tox_cfg.no_trade_score,
                min_prints=self._tox_cfg.min_prints,
                one_side_pause=self._tox_cfg.one_side_pause,
            )
        self._tox = ToxicityTracker(self._tox_cfg) if self._tox_cfg.enabled else None
        self._inv_bands = InventoryBands.from_env(
            soft_frac=cfg.soft_frac,
            hard_frac=cfg.hard_frac,
            max_position_coin=cfg.max_position_coin,
        )
        if cfg.inventory_withdraw and not self._inv_bands.withdraw:
            self._inv_bands = InventoryBands(
                soft_frac=self._inv_bands.soft_frac,
                hard_frac=self._inv_bands.hard_frac,
                max_position_coin=self._inv_bands.max_position_coin,
                withdraw=True,
                withdraw_soft=self._inv_bands.withdraw_soft,
                withdraw_hard=self._inv_bands.withdraw_hard,
            )
        self._sig_cfg = SignalOlsConfig.from_env()
        if cfg.signal_ols and not self._sig_cfg.enabled:
            self._sig_cfg = SignalOlsConfig(
                enabled=True,
                horizon_s=self._sig_cfg.horizon_s,
                lookback_s=self._sig_cfg.lookback_s,
                refit_every_s=self._sig_cfg.refit_every_s,
                min_obs=self._sig_cfg.min_obs,
                ridge=self._sig_cfg.ridge,
                max_offset_bps=self._sig_cfg.max_offset_bps,
                purge_s=self._sig_cfg.purge_s,
            )
        self._sig = SignalOlsTracker(self._sig_cfg) if self._sig_cfg.enabled else None
        self._feeds: CrossVenueFeeds | None = None
        if self._fair_cfg.enabled or cfg.fair_cross:
            if not self._fair_cfg.enabled:
                self._fair_cfg = FairCrossConfig(
                    enabled=True,
                    w_hl=self._fair_cfg.w_hl,
                    w_kraken=self._fair_cfg.w_kraken,
                    w_bn=self._fair_cfg.w_bn,
                    max_basis_skew_bps=self._fair_cfg.max_basis_skew_bps,
                    stale_ms=self._fair_cfg.stale_ms,
                    kraken_symbol=self._fair_cfg.kraken_symbol,
                    bn_symbol=self._fair_cfg.bn_symbol,
                    kraken_poll_ms=self._fair_cfg.kraken_poll_ms,
                    use_kraken=self._fair_cfg.use_kraken,
                    use_binance=self._fair_cfg.use_binance,
                )
            self._feeds = CrossVenueFeeds(self._fair_cfg)

    def request_stop(self, *_args: Any) -> None:
        self._stop = True

    def run(self) -> int:
        if self.cfg.live_orders:
            log.error("HYPE_MM refusing LIVE_ORDERS — paper skeleton only")
            return 2
        if not shm_binder.lib_present():
            log.error("libhip3_gateway_shm.so not found — build hip3 gateway first")
            return 2
        if not shm_binder.open_notify_client():
            log.error("notify ring attach failed (is hype-gateway-cpp running?)")
            return 2
        if not shm_binder.open_md_client():
            log.error("md ring attach failed")
            return 2
        if self._feeds is not None:
            self._feeds.start()
        log.info(
            "hype_mm paper start coin=%s quote_model=%s kappa=%.4f kappa_width=%s "
            "soft=%.2f hard=%.2f inv_withdraw=%s skew=%.1f fair_cross=%s tox=%s "
            "signal_ols=%s gueant=%s as_res=%s ofi=%.1f live_orders=0 rings=hype_gateway_*",
            self.cfg.coin,
            self.cfg.quote_model,
            self.cfg.kappa,
            int(self.cfg.as_kappa_width),
            self.cfg.soft_frac,
            self.cfg.hard_frac,
            int(self._inv_bands.withdraw),
            self.cfg.inventory_skew_bps,
            int(bool(self._fair_cfg.enabled)),
            int(bool(self._tox is not None)),
            int(bool(self._sig is not None)),
            int(self.cfg.use_gueant),
            int(self.cfg.as_reservation),
            float(self.cfg.ofi_skew_bps),
        )
        try:
            while not self._stop:
                shm_binder.wait_notifications(timeout_ms=self.cfg.wait_ms)
                _ = shm_binder.drain_notifications(max_n=256)
                ticks = shm_binder.poll_md_ticks(max_n=256)
                for tick in ticks:
                    self._on_tick(tick)
        finally:
            if self._feeds is not None:
                self._feeds.stop()
            shm_binder.close_md_client()
            shm_binder.close_notify_client()
        log.info(
            "hype_mm stop ticks=%d quotes=%d paper_fills=%d tox_pauses=%d "
            "inv_pauses=%d pos=%.4f",
            self._ticks,
            self._quotes,
            self._fills,
            self._tox_pauses,
            self._inv_pauses,
            self.state.position_coin,
        )
        return 0

    def _on_tick(self, tick: dict[str, Any]) -> None:
        inst = str(tick.get("instrument") or tick.get("coin") or "")
        if inst and inst != self.cfg.coin:
            return
        bid = tick.get("bid")
        ask = tick.get("ask")
        mid = tick.get("mid")
        try:
            bid_f = float(bid) if bid is not None else None
            ask_f = float(ask) if ask is not None else None
            mid_f = float(mid) if mid is not None else None
        except (TypeError, ValueError):
            return
        if bid_f is None or ask_f is None or bid_f <= 0 or ask_f <= bid_f:
            return
        if mid_f is None or mid_f <= 0:
            mid_f = 0.5 * (bid_f + ask_f)
        self._ticks += 1

        fair_px = None
        basis_bps = 0.0
        fair_snap = None
        if self._fair_cfg.enabled:
            kr_mid = bn_mid = None
            if self._feeds is not None:
                kr_mid, bn_mid = self._feeds.mids()
            fair_snap = compose_fair_cross(
                mid_f,
                kraken_mid=kr_mid,
                bn_mid=bn_mid,
                w_hl=self._fair_cfg.w_hl,
                w_kraken=self._fair_cfg.w_kraken,
                w_bn=self._fair_cfg.w_bn,
                max_basis_skew_bps=self._fair_cfg.max_basis_skew_bps,
                use_kraken=self._fair_cfg.use_kraken,
                use_binance=self._fair_cfg.use_binance,
            )
            fair_px = fair_snap.fair
            basis_bps = fair_snap.basis_skew_clipped_bps

        now = float(tick.get("ts_ms") or tick.get("exchange_ts_ms") or 0) / 1000.0
        if now <= 0:
            from time import time as _time

            now = _time()

        ols_bps = 0.0
        if self._sig is not None:
            self._sig.push_mid(now, mid_f)
            sig = self._sig.evaluate(now)
            ols_bps = float(sig.offset_bps) if sig.ok else 0.0
            if fair_px is not None and fair_px > 0 and abs(ols_bps) > 0:
                fair_px = fair_px * (1.0 + ols_bps * BP)
            elif abs(ols_bps) > 0:
                fair_px = mid_f * (1.0 + ols_bps * BP)

        tox_widen = 0.0
        tox_no_bid = False
        tox_no_ask = False
        tox_reason = ""
        if self._tox is not None:
            self._tox.push_mid(now, mid_f)
            decision = self._tox.evaluate(now)
            tox_widen = float(decision.widen_bps)
            tox_no_bid = bool(decision.no_trade_bid)
            tox_no_ask = bool(decision.no_trade_ask)
            tox_reason = str(decision.reason or "")
            if tox_no_bid or tox_no_ask:
                self._tox_pauses += 1

        inv = evaluate_inventory(self.state.position_coin, self._inv_bands)
        if inv.no_trade_bid or inv.no_trade_ask:
            self._inv_pauses += 1

        bid_sz = tick.get("bid_sz") or tick.get("bid_size")
        ask_sz = tick.get("ask_sz") or tick.get("ask_size")
        try:
            bid_sz_f = float(bid_sz) if bid_sz is not None else None
            ask_sz_f = float(ask_sz) if ask_sz is not None else None
        except (TypeError, ValueError):
            bid_sz_f = ask_sz_f = None

        quote = make_join_as_quote(
            bid=bid_f,
            ask=ask_f,
            position_coin=self.state.position_coin,
            max_position_coin=self.cfg.max_position_coin,
            maker_fee_bps=self.cfg.maker_fee_bps,
            fee_buffer_bps=self.cfg.fee_buffer_bps,
            join_buffer_bps=self.cfg.book_join_buffer_bps,
            inventory_skew_bps_max=self.cfg.inventory_skew_bps,
            soft_frac=self.cfg.soft_frac,
            kappa=self.cfg.kappa,
            gamma=self.cfg.gamma,
            use_kappa_width=self.cfg.as_kappa_width,
            funding_tilt_bps=self.cfg.funding_tilt_bps,
            fair_mid=fair_px,
            basis_skew_bps=basis_bps,
            toxicity_widen_bps=tox_widen,
            ofi_skew_bps=self.cfg.ofi_skew_bps,
            use_as_reservation=self.cfg.as_reservation,
            as_sigma=self.cfg.as_sigma,
            as_horizon_s=self.cfg.as_horizon_s,
            as_reservation_weight=self.cfg.as_reservation_weight,
            use_gueant=self.cfg.use_gueant,
            gueant_A=self.cfg.gueant_A,
            bid_sz=bid_sz_f,
            ask_sz=ask_sz_f,
        )
        if quote is None:
            return

        allow_buy = not (tox_no_bid or inv.no_trade_bid)
        allow_sell = not (tox_no_ask or inv.no_trade_ask)
        self.state.quote_bid = quote.bid if allow_buy else None
        self.state.quote_ask = quote.ask if allow_sell else None
        self._quotes += 1

        clip = self.cfg.clip_coin * float(inv.clip_mult)
        fill = apply_mid_cross(
            self.state,
            mid=mid_f,
            clip=clip,
            max_position=self.cfg.max_position_coin,
            allow_buy=allow_buy,
            allow_sell=allow_sell,
        )
        if fill is not None:
            self._fills += 1
            fill = dict(fill)
            fill["tox_reason"] = tox_reason
            fill["inv_reason"] = inv.reason
            log.info(
                "paper_fill %s",
                json.dumps(fill, separators=(",", ":"), sort_keys=True),
            )
            self.ch.insert_fill(fill)

        if self._ticks % self.cfg.log_every_n == 0:
            row: dict[str, Any] = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "coin": self.cfg.coin,
                "bid": bid_f,
                "ask": ask_f,
                "mid": mid_f,
                "q_bid": self.state.quote_bid,
                "q_ask": self.state.quote_ask,
                "half_bps": quote.half_bps,
                "skew_bps": quote.skew_bps,
                "reason": quote.reason,
                "position_coin": self.state.position_coin,
                "ticks": self._ticks,
                "paper_fills": self._fills,
                "tox_widen_bps": tox_widen,
                "tox_no_bid": int(tox_no_bid),
                "tox_no_ask": int(tox_no_ask),
                "tox_reason": tox_reason,
                "tox_pauses": self._tox_pauses,
                "inv_reason": inv.reason,
                "inv_no_bid": int(inv.no_trade_bid),
                "inv_no_ask": int(inv.no_trade_ask),
                "inv_pauses": self._inv_pauses,
                "ols_offset_bps": ols_bps,
                "stack": "sober_fair_tox_inv",
            }
            if fair_snap is not None:
                row.update(
                    {
                        "fair_mid": fair_snap.fair,
                        "fair_blend": fair_snap.blend,
                        "fair_reason": fair_snap.reason,
                        "basis_skew_bps": fair_snap.basis_skew_bps,
                        "basis_skew_clipped_bps": fair_snap.basis_skew_clipped_bps,
                        "kraken_mid": fair_snap.kraken_mid,
                        "bn_mid": fair_snap.bn_mid,
                        "kraken_symbol": self._fair_cfg.kraken_symbol,
                        "bn_symbol": self._fair_cfg.bn_symbol,
                    }
                )
                if self._feeds is not None:
                    row["feeds"] = self._feeds.meta()
            log.info("quote %s", json.dumps(row, separators=(",", ":"), sort_keys=True))
            self.ch.insert_quote(row)


def main(argv: list[str] | None = None) -> int:
    _ = argv
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    os.environ["HL_LIVE_ORDERS"] = "0"
    os.environ["HYPE_MM_LIVE_ORDERS"] = "0"
    cfg = HypeMmConfig.from_env()
    runner = Runner(cfg)
    signal.signal(signal.SIGINT, runner.request_stop)
    signal.signal(signal.SIGTERM, runner.request_stop)
    return runner.run()


if __name__ == "__main__":
    raise SystemExit(main())
