"""PnL snapshot helpers."""

from __future__ import annotations

from deribit_mm.strategy.pnl import PnlSnapshot, positions_pnl, snapshot_from_account


def test_positions_pnl_sums():
    net, upl, rpnl, total = positions_pnl(
        [
            {
                "instrument_name": "A",
                "size_currency": 0.0001,
                "floating_profit_loss": 1e-6,
                "realized_profit_loss": 2e-6,
                "total_profit_loss": 3e-6,
            },
            {
                "instrument_name": "B",
                "size_currency": -0.00005,
                "floating_profit_loss": -1e-6,
                "realized_profit_loss": 0.0,
                "total_profit_loss": -1e-6,
            },
        ]
    )
    assert abs(net - 5e-5) < 1e-12
    assert abs(upl - 0.0) < 1e-12
    assert abs(rpnl - 2e-6) < 1e-12
    assert abs(total - 2e-6) < 1e-12


def test_session_pnl_from_equity():
    snap = snapshot_from_account(
        {"equity": 0.00102, "session_upl": 1e-5, "total_pl": 2e-5, "delta_total": 0.0},
        [],
        equity_btc_init=0.001,
        fees_est_btc=1.5e-7,
        day_key="2026-08-20",
        day_open_equity_btc=0.00101,
    )
    assert isinstance(snap, PnlSnapshot)
    assert abs(snap.session_pnl_btc - 2e-5) < 1e-12
    assert abs(snap.daily_pnl_btc - 1e-5) < 1e-12
    line = snap.log_line()
    assert line.startswith("pnl ")
    assert "equity=" in line and "session_upl=" in line and "fees_est=" in line
    assert "daily_pnl=" in line and "maker_bps=" in line


def test_day_open_equity_tracker_rolls(tmp_path):
    from deribit_mm.strategy.daily_pnl import DayOpenEquityTracker

    path = tmp_path / "daily.json"
    t = DayOpenEquityTracker(path)
    # 2026-08-20 12:00 UTC
    s1 = t.update(0.001, now=1_787_220_000.0)
    assert s1.day_key == "2026-08-20"
    assert abs(s1.day_open_equity - 0.001) < 1e-15
    assert abs(s1.daily_pnl) < 1e-15
    assert s1.rolled is True
    s2 = t.update(0.00102, now=1_787_220_100.0)
    assert abs(s2.daily_pnl - 0.00002) < 1e-15
    assert s2.rolled is False
    # reload mid-day
    t2 = DayOpenEquityTracker(path)
    s3 = t2.update(0.00103, now=1_787_220_200.0)
    assert abs(s3.day_open_equity - 0.001) < 1e-15
    assert abs(s3.daily_pnl - 0.00003) < 1e-15
    # next UTC day rolls
    s4 = t2.update(0.00104, now=1_787_220_000.0 + 86400)
    assert s4.day_key == "2026-08-21"
    assert abs(s4.day_open_equity - 0.00104) < 1e-15
    assert abs(s4.daily_pnl) < 1e-15
    assert s4.rolled is True


def test_fee_spread_floor():
    from deribit_mm.strategy.fees import FeeSchedule
    from deribit_mm.strategy.engine import EngineConfig, BP

    fees = FeeSchedule(maker_fee_bps=1.5, taker_fee_bps=3.5, fee_buffer_bps=0.5)
    assert abs(fees.min_half_spread_bps - 2.0) < 1e-9
    # configured 1bp impact must rise to fee floor
    assert abs(fees.effective_half_spread(1.0 * BP) - 2.0 * BP) < 1e-12
    # already wider stays
    assert abs(fees.effective_half_spread(3.0 * BP) - 3.0 * BP) < 1e-12
    # fee on 0.0001 BTC size @ 1.5bps
    assert abs(fees.fee_btc_on_size(0.0001) - 0.0001 * 1.5e-4) < 1e-15
