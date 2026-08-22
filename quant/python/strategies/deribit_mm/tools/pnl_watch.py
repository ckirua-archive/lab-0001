"""Live equity / PnL watcher via the C++ gateway.

Usage:
  python -m deribit_mm.tools.pnl_watch
  python -m deribit_mm.tools.pnl_watch --every 15
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

from deribit_mm.gateway.client import GatewayClient
from deribit_mm.strategy.daily_pnl import DayOpenEquityTracker, daily_pnl_enabled
from deribit_mm.strategy.fees import FeeSchedule
from deribit_mm.strategy.pnl import snapshot_from_account


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Watch Deribit BTC equity / PnL via gateway")
    ap.add_argument("--every", type=float, default=15.0, help="Poll interval seconds")
    ap.add_argument("--once", action="store_true", help="Single snapshot then exit")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    gw = GatewayClient(attach_shm_notify=False)
    fees = FeeSchedule.from_env()
    equity_init: float | None = None
    day_tracker = DayOpenEquityTracker() if daily_pnl_enabled() else None
    try:
        while True:
            try:
                acct = gw.account_summary("BTC") or {}
                pos = gw.positions() or []
            except Exception as e:
                print(f"pnl error={e}", flush=True)
                if args.once:
                    return 1
                time.sleep(max(1.0, args.every))
                continue
            if not isinstance(acct, dict):
                acct = {}
            if equity_init is None and acct.get("equity") is not None:
                try:
                    equity_init = float(acct["equity"])
                except (TypeError, ValueError):
                    equity_init = None
            day_key = None
            day_open = None
            daily = None
            if day_tracker is not None and acct.get("equity") is not None:
                try:
                    ds = day_tracker.update(float(acct["equity"]))
                    day_key, day_open, daily = ds.day_key, ds.day_open_equity, ds.daily_pnl
                except (TypeError, ValueError):
                    pass
            snap = snapshot_from_account(
                acct,
                pos,
                equity_btc_init=equity_init,
                fees_est_btc=None,
                fees=fees,
                day_key=day_key,
                day_open_equity_btc=day_open,
                daily_pnl_btc=daily,
            )
            print(snap.log_line(), flush=True)
            if args.once:
                return 0
            time.sleep(max(1.0, args.every))
    except KeyboardInterrupt:
        return 0
    finally:
        gw.close()


if __name__ == "__main__":
    sys.exit(main())
