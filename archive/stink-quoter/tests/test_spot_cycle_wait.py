"""Spot runner cycle wait: idle must ignore WS ticker wakes."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stink_quoter.live.quote_policy import QuotePolicy
from stink_quoter.live.runner import _cycle_wait


class _FakeWs:
    def __init__(self) -> None:
        self.wait_calls = 0

    def is_healthy(self) -> bool:
        return True

    def wait(self, timeout: float) -> bool:
        self.wait_calls += 1
        # Simulate immediate ticker wake (the pre-fix spin).
        return True

    def status(self) -> dict:
        return {"healthy": True}


def test_idle_skips_ws_wait_and_sleeps_poll_idle():
    ws = _FakeWs()
    # choose_poll_seconds floors at 1.0s.
    policy = QuotePolicy(poll_idle_s=12.0, poll_active_s=3.0, poll_holding_s=2.5)
    log = logging.getLogger("test_spot_cycle_wait")
    t0 = time.monotonic()
    with mock.patch("stink_quoter.live.runner.time.sleep") as sleep:
        delay = _cycle_wait(
            ws=ws,
            quote_policy=policy,
            rate_clients=[None],
            armed=False,
            holding=False,
            floor_s=2.0,
            cycle_started=t0,
            log=log,
        )
    assert delay == 12.0
    assert ws.wait_calls == 0
    assert sleep.call_count == 1
    assert float(sleep.call_args.args[0]) >= 11.5


def test_armed_uses_ws_wait_after_floor():
    ws = _FakeWs()
    policy = QuotePolicy(poll_idle_s=45.0, poll_active_s=3.0, poll_holding_s=2.5)
    log = logging.getLogger("test_spot_cycle_wait")
    t0 = time.monotonic()
    with mock.patch("stink_quoter.live.runner.time.sleep") as sleep:
        delay = _cycle_wait(
            ws=ws,
            quote_policy=policy,
            rate_clients=[None],
            armed=True,
            holding=False,
            floor_s=2.0,
            cycle_started=t0,
            log=log,
        )
    assert delay == 3.0
    assert ws.wait_calls == 1
    # Floor pad then WS wait for remainder.
    assert sleep.call_count == 1
    assert float(sleep.call_args.args[0]) >= 1.5
