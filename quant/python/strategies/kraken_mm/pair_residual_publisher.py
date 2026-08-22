"""Continuous pair-residual epoch publisher (gateway inventory + mids).

Refreshes ``~/.local/state/kraken-mm/pair_residual_epoch.json`` from live
account positions and PF mids. Shadow / paper only — never sends orders.
``backstop_clip`` is written for consumers to log; OE remains disabled.

Usage::

    python3 -m kraken_mm.pair_residual_publisher
    python3 -m kraken_mm.pair_residual_publisher --once
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import signal
import time
from pathlib import Path
from typing import Any

from kraken_mm.gateway.client import GatewayClient
from kraken_mm.strategy.instruments import parse_underlying
from kraken_mm.strategy.pair_residual import (
    KalmanBeta,
    ResidualOU,
    compute_kalman_sleeve_ou_epoch,
    epoch_path,
    write_epoch,
)
from kraken_mm.strategy.shared_risk_runtime import (
    marks_from_tickers_positions,
    positions_to_map,
)

log = logging.getLogger("kraken_mm.pair_residual_publisher")

STATE_PATH = Path(
    os.path.expanduser(
        os.environ.get(
            "KRAKEN_MM_PAIR_PUBLISHER_STATE",
            "~/.local/state/kraken-mm/pair_residual_publisher_state.json",
        )
    )
).resolve()
MARK_SYMBOLS = ("PF_XBTUSD", "PF_ETHUSD")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _mid_from_row(row: Any) -> float:
    if not isinstance(row, dict):
        return 0.0
    mid = float(row.get("mid") or 0.0)
    if mid > 0.0:
        return mid
    bid = float(row.get("bid") or 0.0)
    ask = float(row.get("ask") or 0.0)
    if bid > 0.0 and ask > 0.0:
        return 0.5 * (bid + ask)
    return float(row.get("last") or 0.0)


def _usd_deltas(
    pos_map: dict[str, float], marks: dict[str, float]
) -> tuple[float, float]:
    delta = {"XBT": 0.0, "ETH": 0.0}
    for symbol, qty in pos_map.items():
        und = parse_underlying(symbol)
        if und is None:
            continue
        mark = float(marks.get(symbol, marks.get(und, 0.0)))
        if mark <= 0.0:
            continue
        delta[und] += float(qty) * mark
    return float(delta["XBT"]), float(delta["ETH"])


class PairResidualPublisher:
    def __init__(self, *, gateway: GatewayClient | None = None) -> None:
        self.gw = gateway or GatewayClient()
        self.kalman = KalmanBeta()
        self.ou = ResidualOU(maxlen=80)
        self.epoch_i = 0
        self._prev_btc: float | None = None
        self._prev_eth: float | None = None
        self._stop = False
        self._load_state()

    def _load_state(self) -> None:
        if not STATE_PATH.is_file():
            return
        try:
            raw = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return
        self.kalman.x = float(raw.get("beta", self.kalman.x) or self.kalman.x)
        self.kalman.p = float(raw.get("kalman_p", self.kalman.p) or self.kalman.p)
        self.epoch_i = int(raw.get("epoch", 0) or 0)
        buf = raw.get("ou_buf") or []
        if isinstance(buf, list):
            self.ou._buf = [float(x) for x in buf[-self.ou.maxlen :]]
        pb = raw.get("prev_btc_mid")
        pe = raw.get("prev_eth_mid")
        self._prev_btc = float(pb) if pb else None
        self._prev_eth = float(pe) if pe else None

    def _save_state(self) -> None:
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "beta": float(self.kalman.x),
            "kalman_p": float(self.kalman.p),
            "epoch": int(self.epoch_i),
            "ou_buf": list(self.ou._buf),
            "prev_btc_mid": self._prev_btc,
            "prev_eth_mid": self._prev_eth,
            "ts": time.time(),
        }
        tmp = STATE_PATH.with_suffix(STATE_PATH.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(STATE_PATH)

    def stop(self, *_args: Any) -> None:
        self._stop = True

    def step(self) -> dict[str, Any]:
        positions = list(self.gw.open_positions() or [])
        tickers = self.gw.tickers(list(MARK_SYMBOLS)) or {}
        pos_map = positions_to_map(positions)
        marks = marks_from_tickers_positions(tickers, positions)
        btc_mid = float(marks.get("XBT") or _mid_from_row(tickers.get("PF_XBTUSD")))
        eth_mid = float(marks.get("ETH") or _mid_from_row(tickers.get("PF_ETHUSD")))
        db, de = _usd_deltas(pos_map, marks)

        if (
            self._prev_btc
            and self._prev_btc > 0
            and btc_mid > 0
            and self._prev_eth
            and self._prev_eth > 0
            and eth_mid > 0
        ):
            rb = math.log(btc_mid / self._prev_btc)
            re = math.log(eth_mid / self._prev_eth)
            beta = self.kalman.update(rb, re)
        else:
            beta = float(self.kalman.x)

        r_pre = de - beta * db
        kappa = self.ou.push(r_pre)
        self.epoch_i += 1
        ep = compute_kalman_sleeve_ou_epoch(
            delta_btc_usd=db,
            delta_eth_usd=de,
            beta=beta,
            kappa_ou=kappa,
            ts_unix=time.time(),
            epoch=self.epoch_i,
            shadow=True,
        )
        path = write_epoch(ep)
        if btc_mid > 0:
            self._prev_btc = btc_mid
        if eth_mid > 0:
            self._prev_eth = eth_mid
        self._save_state()
        return {
            "path": str(path),
            "epoch": ep.epoch,
            "residual_usd": ep.residual_usd,
            "beta": ep.beta,
            "kappa_ou": ep.kappa_ou,
            "backstop_clip": ep.backstop_clip,
            "delta_xbt": db,
            "delta_eth": de,
            "btc_mid": btc_mid,
            "eth_mid": eth_mid,
            "XBT_skew_bps": float(
                getattr(ep.units.get("XBT"), "portfolio_skew_bps", 0.0) or 0.0
            ),
            "ETH_skew_bps": float(
                getattr(ep.units.get("ETH"), "portfolio_skew_bps", 0.0) or 0.0
            ),
        }

    def run(self, *, interval_s: float = 5.0) -> None:
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        log.info(
            "pair_residual publisher start interval_s=%.1f epoch=%s state=%s",
            interval_s,
            epoch_path(),
            STATE_PATH,
        )
        while not self._stop:
            t0 = time.monotonic()
            try:
                snap = self.step()
                log.info(
                    "pair_residual publish epoch=%d r=%.2f beta=%.3f kappa=%.3f "
                    "backstop=%d d_xbt=%.2f d_eth=%.2f XBT_skew=%.2f ETH_skew=%.2f "
                    "mids=%.1f/%.2f",
                    snap["epoch"],
                    snap["residual_usd"],
                    snap["beta"],
                    snap["kappa_ou"],
                    int(snap["backstop_clip"]),
                    snap["delta_xbt"],
                    snap["delta_eth"],
                    snap["XBT_skew_bps"],
                    snap["ETH_skew_bps"],
                    snap["btc_mid"],
                    snap["eth_mid"],
                )
            except Exception:
                log.exception("pair_residual publish step failed")
            elapsed = time.monotonic() - t0
            sleep_s = max(0.2, float(interval_s) - elapsed)
            end = time.monotonic() + sleep_s
            while not self._stop and time.monotonic() < end:
                time.sleep(min(0.5, end - time.monotonic()))
        log.info("pair_residual publisher stopped")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--once", action="store_true", help="Single publish then exit")
    p.add_argument(
        "--interval-s",
        type=float,
        default=_env_float("KRAKEN_MM_PAIR_PUBLISH_S", 5.0),
        help="Publish cadence seconds (default 5)",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    pub = PairResidualPublisher()
    if args.once:
        snap = pub.step()
        print(json.dumps(snap, indent=2, sort_keys=True))
        return 0
    pub.run(interval_s=max(1.0, float(args.interval_s)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
