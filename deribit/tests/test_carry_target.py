"""Tests for carry → target portfolio + variance bands."""

from __future__ import annotations

import os
import math
from pathlib import Path

from deribit_mm.strategy.carry_target import (
    CarryTargetConfig,
    allocate_target_legs,
    bands_around_target,
    build_carry_signal_series,
    carry_horizon,
    carry_min_premium_pp,
    carry_regime_gate_enabled,
    carry_score,
    classify_error,
    evaluate_carry_target,
    gross_size_mult,
    persistence,
    premium_pp,
    regime_gate_blocks_tilt,
    signal_at,
    target_error,
    target_net_delta,
    zscore,
)
from deribit_mm.strategy.carry_target_feed import (
    SECONDS_PER_YEAR,
    CarryTargetFeed,
    TimedValue,
    fetch_public_dvol_history,
    parse_timestamp_s,
    rv24_series,
    rv30d_series,
)
from deribit_mm.strategy.engine import EngineConfig, InstrumentMeta, MarketMakerEngine
from deribit_mm.strategy.xs_delta_hedge import XsDeltaConfig


def test_premium_and_zscore():
    assert abs(premium_pp(35.0, 17.0) - 18.0) < 1e-12
    assert zscore(20.0, 10.0, 5.0, cap=2.5) == 2.0
    assert zscore(100.0, 0.0, 1.0, cap=2.5) == 2.5


def test_persistence_and_score():
    assert persistence([1, 1, 1, -1], lookback=4) == 0.75
    sc = carry_score(2.0, 1.0, persist_weight=0.5, z_cap=2.5)
    assert abs(sc - 2.0) < 1e-12  # 2 * (0.5 + 0.5*1)


def test_target_mapping_formula():
    # Δ* = sign * tilt_frac * equity * tanh(κ * score)
    eq = 0.05
    tilt = 0.15
    kappa = 0.75
    score = 1.0
    expected = tilt * eq * math.tanh(kappa * score)
    got = target_net_delta(score, equity_btc=eq, tilt_frac=tilt, kappa=kappa, sign=1.0)
    assert abs(got - expected) < 1e-12
    got_neg = target_net_delta(score, equity_btc=eq, tilt_frac=tilt, kappa=kappa, sign=-1.0)
    assert abs(got_neg + expected) < 1e-12


def test_bands_around_target_not_zero():
    soft, hard = bands_around_target(hard_dev_btc=0.001, soft_dev_btc=0.0006)
    assert soft == 0.0006 and hard == 0.001
    # net=0.0008, target=0.0005 → error=0.0003 → ok if soft=0.0006
    err = target_error(0.0008, 0.0005)
    band, hs = classify_error(err, soft, hard)
    assert abs(err - 0.0003) < 1e-15
    assert band == "ok"
    assert hs == "ask"  # still positive error → prefer asks
    # too long vs target
    band2, hs2 = classify_error(0.0007, soft, hard)
    assert band2 == "soft"
    assert hs2 == "ask"


def test_evaluate_hedges_error_not_raw_net():
    # Raw net near hard vs zero, but near target → ok band
    target = 0.0004
    sizes = {"BTC-PERPETUAL": 0.00035, "BTC-29AUG25": 0.00005}
    d = evaluate_carry_target(
        sizes,
        target=target,
        equity_btc=0.05,
        hard_dev_btc=0.00035,
        soft_dev_btc=0.0002,
        score=1.0,
        config=CarryTargetConfig(enabled=True),
        xs_config=XsDeltaConfig(enabled=True, inventory_withdraw=False),
    )
    assert abs(d.abs_net - 0.0004) < 1e-12
    assert abs(d.error) < 1e-12
    assert d.band == "ok"
    assert d.target == target


def test_hard_on_error_blank():
    d = evaluate_carry_target(
        {"A": 0.001},
        target=0.0,
        equity_btc=0.05,
        hard_dev_btc=0.00035,
        soft_dev_btc=0.0002,
        config=CarryTargetConfig(enabled=True),
        xs_config=XsDeltaConfig(enabled=True, inventory_withdraw=False),
    )
    assert d.band == "hard"
    assert d.plans["A"].reason == "hard_fuse"


def test_leg_alloc_perp():
    legs = allocate_target_legs(
        0.001, ["BTC-29AUG25", "BTC-PERPETUAL", "BTC-26SEP25"], mode="perp"
    )
    assert legs["BTC-PERPETUAL"] == 0.001
    assert legs["BTC-29AUG25"] == 0.0


def test_signal_series_asof():
    ts = list(range(0, 10_000, 1000))
    dvol = [30.0 + 0.01 * i for i in range(len(ts))]
    rv = [20.0] * len(ts)
    sigs = build_carry_signal_series(
        ts_ms=ts,
        dvol_pct=dvol,
        rv_pct=rv,
        z_lookback=5,
        persist_lookback=3,
    )
    assert len(sigs) == len(ts)
    s = signal_at(sigs, 4500)
    assert s is not None and s.ts_ms == 4000


def test_gross_size_mult():
    assert gross_size_mult(0.0, shrink=0.25) == 1.0
    assert 0.74 < gross_size_mult(10.0, shrink=0.25) < 0.76


def test_carry_feed_timestamp_parsing():
    expected = 1_787_327_160.0
    assert parse_timestamp_s(expected) == expected
    assert parse_timestamp_s(expected * 1_000) == expected
    assert parse_timestamp_s(expected * 1_000_000) == expected
    assert parse_timestamp_s("2026-08-21T15:46:00Z") == expected


def test_public_carry_feed_bootstraps_fresh_causal_signal(monkeypatch):
    import deribit_mm.strategy.carry_target_feed as feed_module

    now = 1_787_327_160.0
    minute_now = math.floor(now / 60) * 60
    prices = [
        TimedValue(
            75_000.0 * math.exp(0.0008 * math.sin(i / 17.0) + 0.00005 * i),
            minute_now - (73 * 60 - i) * 60,
            "test_price",
        )
        for i in range(73 * 60 + 1)
    ]
    dvols = [
        TimedValue(42.0 + 0.8 * math.sin(i / 31.0), minute_now - (49 * 60 - i) * 60, "test_dvol")
        for i in range(49 * 60 + 1)
    ]
    monkeypatch.setattr(feed_module, "fetch_public_price_history", lambda **_: prices)
    monkeypatch.setattr(feed_module, "fetch_public_dvol_history", lambda **_: dvols)

    feed = CarryTargetFeed(max_age_s=180.0)
    feed.maybe_refresh_dvol(now)

    assert feed.is_fresh(now)
    assert feed.dvol_ts_s == minute_now
    assert feed.rv_ts_s == minute_now
    assert feed.rv is not None and feed.rv > 0
    assert feed.premium is not None
    assert math.isfinite(feed.score)


MINUTES_PER_YEAR = 365.25 * 24 * 60


def _alternating_minute_path(
    *, minute_bps: float, n_minutes: int, end_minute_s: float, start_px: float = 75_000.0
) -> list[TimedValue]:
    """Minute-aligned closes whose 1m log returns are exactly ±``minute_bps``."""
    step = minute_bps * 1e-4
    out: list[TimedValue] = []
    log_px = math.log(start_px)
    for i in range(n_minutes + 1):
        out.append(
            TimedValue(
                math.exp(log_px), end_minute_s - (n_minutes - i) * 60.0, "fixture"
            )
        )
        log_px += step if i % 2 == 0 else -step
    return out


def test_rv24_annualization_and_units_pinned_to_fixture():
    """RV24 must be annualized vol *points* (percent), sqrt(365.25*24*60) scaling."""
    minute_bps = 10.0  # 10 bps per minute, constant magnitude
    points = _alternating_minute_path(
        minute_bps=minute_bps, n_minutes=1440, end_minute_s=1_787_327_160.0
    )
    rvs = rv24_series(points)
    assert rvs, "24h of 1m closes must produce an RV24 sample"
    got = rvs[-1].value

    # Closed form: sigma_1m * sqrt(minutes per year) * 100
    expected = (minute_bps * 1e-4) * math.sqrt(MINUTES_PER_YEAR) * 100.0
    assert abs(expected - 72.523) < 0.01, "fixture drifted"
    assert abs(got - expected) / expected < 2e-3, f"{got} vs {expected}"

    # Percent, not fraction and not variance.
    assert 10.0 < got < 300.0
    # sqrt(seconds/year / seconds elapsed) must equal sqrt(minutes/year) for 60s bars
    assert abs(SECONDS_PER_YEAR / 60.0 - MINUTES_PER_YEAR) < 1e-6


def test_live_rv24_matches_research_panel_definition():
    """Live time-based estimator must agree with the sim's count-based std estimator."""
    points = _alternating_minute_path(
        minute_bps=7.5, n_minutes=1440, end_minute_s=1_787_327_160.0
    )
    live = rv24_series(points)[-1].value

    rets = [
        math.log(b.value / a.value) for a, b in zip(points, points[1:])
    ][-1440:]
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    research = math.sqrt(var) * math.sqrt(MINUTES_PER_YEAR) * 100.0

    assert abs(live - research) / research < 5e-3, f"live={live} research={research}"


def test_dvol_history_pages_past_exchange_row_cap(monkeypatch):
    """A single request is capped at 1000 rows; 48h must still return ~48h."""
    import deribit_mm.strategy.carry_target_feed as feed_module

    now = 1_787_327_160.0
    minute_now = math.floor(now / 60) * 60
    exchange_row_cap = 1000
    calls: list[int] = []

    def fake_public_json(method, params, *, timeout_s):
        assert method == "get_volatility_index_data"
        start = params["start_timestamp"] / 1000.0
        end = params["end_timestamp"] / 1000.0
        rows = [
            [int(ts * 1000), 42.0, 42.0, 42.0, 42.0]
            for ts in range(int(start // 60 * 60), int(end) + 1, 60)
            if start <= ts <= end
        ]
        calls.append(len(rows))
        return {"data": rows[-exchange_row_cap:]}  # exchange truncation

    monkeypatch.setattr(feed_module, "_public_json", fake_public_json)

    single = fake_public_json(
        "get_volatility_index_data",
        {
            "start_timestamp": int((now - 48 * 3600) * 1000),
            "end_timestamp": int(now * 1000),
        },
        timeout_s=1.0,
    )
    assert len(single["data"]) == exchange_row_cap, "cap fixture must actually truncate"

    out = fetch_public_dvol_history(now_s=now, hours=48.0)
    span_min = (out[-1].ts_s - out[0].ts_s) / 60.0
    assert len(calls) > 1, "must issue more than one request"
    assert span_min >= 48 * 60 - 5, f"only {span_min / 60:.2f}h of DVOL history"
    assert len(out) >= 48 * 60 - 5
    minutes = [int(x.ts_s // 60) for x in out]
    assert minutes == sorted(set(minutes)), "paged chunks must dedupe and stay sorted"
    assert out[-1].ts_s <= minute_now + 60


def test_premium_sign_and_tilt_direction_match_research():
    """rich IV vs its own norm → long; cheap IV → short (CARRY_SIGN=+1)."""
    equity, tilt, kappa = 0.001, 0.15, 0.75

    # Observed live regime: DVOL 42.53 vs RV24 75.156 over a 48h premium norm.
    prem_cheap = premium_pp(42.53, 75.156)
    assert abs(prem_cheap - -32.626) < 1e-3
    z_cheap = zscore(prem_cheap, -25.33, 4.288, cap=2.5)
    assert -1.71 < z_cheap < -1.70
    score_cheap = carry_score(z_cheap, 0.0, persist_weight=0.5, z_cap=2.5)
    assert abs(score_cheap - 0.5 * z_cheap) < 1e-12
    target_cheap = target_net_delta(
        score_cheap, equity_btc=equity, tilt_frac=tilt, kappa=kappa, sign=1.0
    )
    assert target_cheap < 0.0, "cheap IV vs norm must be a SHORT tilt"
    assert abs(target_cheap - -8.5e-5) < 5e-6

    # Research regime: DVOL 35.82 vs RV24 17.78 → +18.04pp, rich vs norm → long.
    prem_rich = premium_pp(35.821428571428584, 17.779451900431617)
    assert abs(prem_rich - 18.041976670996966) < 1e-9
    z_rich = zscore(prem_rich, 10.0, 4.288, cap=2.5)
    target_rich = target_net_delta(
        carry_score(z_rich, 1.0, persist_weight=0.5, z_cap=2.5),
        equity_btc=equity,
        tilt_frac=tilt,
        kappa=kappa,
        sign=1.0,
    )
    assert target_rich > 0.0, "rich IV vs norm must be a LONG tilt"

    # Sign is a strict mirror; CARRY_SIGN=-1 is the fade control.
    assert target_net_delta(
        score_cheap, equity_btc=equity, tilt_frac=tilt, kappa=kappa, sign=-1.0
    ) == -target_cheap


def test_carry_feed_samples_once_per_minute(monkeypatch):
    """DVOL poll + mid push in the same minute must not double-count the window."""
    import deribit_mm.strategy.carry_target_feed as feed_module

    now = 1_787_327_160.0
    minute_now = math.floor(now / 60) * 60
    prices = _alternating_minute_path(
        minute_bps=8.0, n_minutes=73 * 60, end_minute_s=minute_now
    )
    dvols = [
        TimedValue(42.0, minute_now - (48 * 60 - i) * 60, "test_dvol")
        for i in range(48 * 60 + 1)
    ]
    monkeypatch.setattr(feed_module, "fetch_public_price_history", lambda **_: prices)
    monkeypatch.setattr(feed_module, "fetch_public_dvol_history", lambda **_: dvols)

    feed = CarryTargetFeed(max_age_s=180.0)
    feed.maybe_refresh_dvol(now)
    n0 = len(feed._premiums)
    assert n0 > 0

    # Same minute: repeated DVOL sets and mid pushes refresh, never append.
    for _ in range(5):
        feed.set_dvol(42.1, minute_now)
        feed.push_mid(minute_now + 5.0, prices[-1].value)
    assert len(feed._premiums) == n0
    assert len(feed._signs) <= feed.persist_lookback

    # New minute appends exactly one sample.
    nxt = minute_now + 60.0
    feed.push_mid(nxt, prices[-1].value * 1.0001)
    feed.set_dvol(42.2, nxt)
    assert len(feed._premiums) == min(n0 + 1, feed.z_lookback)


def test_carry_feed_stale_rejected_and_target_zero():
    now = 1_787_327_160.0
    feed = CarryTargetFeed(max_age_s=180.0)
    feed._dvol = 42.0
    feed._dvol_ts_s = now - 181.0
    feed._last_rv = 35.0
    feed._rv_ts_s = now
    feed._last_premium = 7.0
    feed._last_score = 2.0

    assert "dvol_stale" in (feed.stale_reason(now) or "")
    assert feed.target(
        0.01,
        CarryTargetConfig(enabled=True, tilt_frac=0.15, kappa=0.75),
        now_s=now,
    ) == 0.0


def test_carry_paper_unit_has_unique_state_and_collision_guards():
    deploy = Path(__file__).resolve().parents[1] / "deploy"
    unit_path = deploy / "deribit-mm-paper-carry-target.service"
    unit = unit_path.read_text(encoding="utf-8")
    router = (deploy / "deribit-oe-router-paper-carry-target.service").read_text(
        encoding="utf-8"
    )
    state = "/home/dev/.local/state/deribit-mm/paper-carry-target/daily_pnl.json"
    router_url = "unix:///tmp/deribit-oe-router-paper-carry-target.sock"

    assert "Environment=DERIBIT_MM_LIVE_ORDERS=0" in unit
    assert "Environment=DERIBIT_MM_CARRY_REGIME_GATE=1" in unit
    assert "Environment=DERIBIT_MM_CARRY_MIN_PREMIUM_PP=0" in unit
    assert "Environment=DERIBIT_MM_STRATEGY_ID=paper-carry-target" in unit
    assert "Environment=DERIBIT_OE_STRATEGY_ID=paper-carry-target" in unit
    assert f"Environment=DERIBIT_GATEWAY_URL={router_url}" in unit
    assert f"Environment=DERIBIT_OE_ROUTER_URL={router_url}" in unit
    assert f"Environment=DERIBIT_MM_DAILY_PNL_STATE={state}" in unit
    assert "Environment=DERIBIT_MM_HOT_CTRL_SHM=deribit_mm_hot_ctrl_paper_carry_target" in unit
    assert "Environment=DERIBIT_OE_SHM=0" in unit
    assert "SyslogIdentifier=deribit-mm-paper-carry-target" in unit
    assert "ExecStartPre=/home/dev/.venvs/dev/bin/python -m deribit_mm.strategy.carry_target_feed" in unit
    assert f"Environment=DERIBIT_OE_ROUTER_URL={router_url}" in router
    assert "Environment=DERIBIT_OE_FORCE_DRY_RUN=1" in router
    assert "Environment=DERIBIT_MM_LIVE_ORDERS=0" in router
    assert "Environment=DERIBIT_OE_CANCEL_ON_STOP=0" in router
    assert "Environment=DERIBIT_OE_SHM=0" in router

    other_units = [
        path.read_text(encoding="utf-8")
        for path in deploy.glob("deribit-mm-paper-*.service")
        if path != unit_path
    ]
    assert all(state not in other for other in other_units)
    assert all("paper-carry-target" not in other for other in other_units)
    assert all("deribit_mm_hot_ctrl_paper_carry_target" not in other for other in other_units)
    assert all(router_url not in other for other in other_units)


def test_engine_carry_bands_env(monkeypatch=None):
    os.environ["DERIBIT_MM_CARRY_TARGET"] = "1"
    os.environ["DERIBIT_MM_XS_DELTA_HEDGE"] = "1"
    os.environ["DERIBIT_MM_INVENTORY_WITHDRAW"] = "0"
    os.environ["DERIBIT_MM_QUOTE_MODEL"] = "join_as"
    try:
        cfg = EngineConfig(max_net_delta_btc=0.00035, max_layers=1, quote_model="join_as")
        eng = MarketMakerEngine(cfg)
        meta = InstrumentMeta(instrument_name="BTC-PERPETUAL", tick_size=0.5, contract_size=10.0)
        # net == target → inside band even if |net| would be soft vs zero
        intent = eng.compute_quotes(
            meta,
            bid=100000.0,
            ask=100000.5,
            spot=100000.25,
            equity_btc=0.05,
            position_size=0.0003,
            n_instruments=1,
            portfolio_net_delta_btc=0.0003,
            carry_target_btc=0.0003,
            carry_score=1.0,
        )
        assert intent.flatten_required is False
        assert intent.reason != "max_net_delta"
    finally:
        os.environ["DERIBIT_MM_CARRY_TARGET"] = "0"
        os.environ.pop("DERIBIT_MM_XS_DELTA_HEDGE", None)


def test_regime_gate_helper_default_off(monkeypatch):
    monkeypatch.delenv("DERIBIT_MM_CARRY_REGIME_GATE", raising=False)
    monkeypatch.delenv("DERIBIT_MM_CARRY_MIN_PREMIUM_PP", raising=False)
    assert carry_regime_gate_enabled() is False
    assert carry_min_premium_pp() == 0.0
    # Off → never blocks, even on deep negative premium.
    assert regime_gate_blocks_tilt(-32.6) is False
    assert regime_gate_blocks_tilt(-32.6, enabled=False) is False


def test_regime_gate_blocks_negative_and_below_floor(monkeypatch):
    monkeypatch.setenv("DERIBIT_MM_CARRY_REGIME_GATE", "1")
    monkeypatch.setenv("DERIBIT_MM_CARRY_MIN_PREMIUM_PP", "0")
    assert carry_regime_gate_enabled() is True
    assert regime_gate_blocks_tilt(-0.01, enabled=True, min_premium_pp=0.0) is True
    assert regime_gate_blocks_tilt(0.0, enabled=True, min_premium_pp=0.0) is False
    assert regime_gate_blocks_tilt(18.0, enabled=True, min_premium_pp=0.0) is False
    # Calibration floor: positive but below floor still blocked.
    assert regime_gate_blocks_tilt(3.0, enabled=True, min_premium_pp=5.0) is True
    assert regime_gate_blocks_tilt(5.0, enabled=True, min_premium_pp=5.0) is False
    # Non-finite premiums fail closed when gate is on.
    assert regime_gate_blocks_tilt(float("nan"), enabled=True) is True


def test_regime_gate_sign_flip_suppresses_feed_target():
    """Live-like cheap IV (negative premium) → target=0 when gate on; off keeps tilt."""
    now = 1_787_327_160.0
    equity, tilt, kappa = 0.001, 0.15, 0.75
    # Mirror research fixture: DVOL 42.53 vs RV24 75.156 → ≈ −32.6pp.
    feed = CarryTargetFeed(max_age_s=180.0)
    feed._dvol = 42.53
    feed._dvol_ts_s = now
    feed._last_rv = 75.156
    feed._rv_ts_s = now
    feed._last_premium = premium_pp(42.53, 75.156)
    feed._last_score = -0.85  # would produce a short tilt without the gate

    cfg_off = CarryTargetConfig(
        enabled=True,
        tilt_frac=tilt,
        kappa=kappa,
        sign=1.0,
        regime_gate=False,
        min_premium_pp=0.0,
    )
    cfg_on = CarryTargetConfig(
        enabled=True,
        tilt_frac=tilt,
        kappa=kappa,
        sign=1.0,
        regime_gate=True,
        min_premium_pp=0.0,
    )

    ungated = feed.target(equity, cfg_off, now_s=now)
    assert ungated < 0.0, "without gate, cheap-IV score must still short-tilt"
    assert feed.target(equity, cfg_on, now_s=now) == 0.0
    assert feed.regime_gate_reason(cfg_on) is not None
    assert feed.regime_gate_reason(cfg_off) is None
    # Freshness / max-age gate unchanged: inverted premium is not "stale".
    assert feed.is_fresh(now)
    assert feed.stale_reason(now) is None

    # Positive premium passes the gate and yields a long tilt.
    feed._last_premium = 18.0
    feed._last_score = 1.5
    gated_long = feed.target(equity, cfg_on, now_s=now)
    assert gated_long > 0.0
    assert feed.regime_gate_reason(cfg_on) is None


def test_regime_gate_from_env_config(monkeypatch):
    monkeypatch.setenv("DERIBIT_MM_CARRY_TARGET", "1")
    monkeypatch.setenv("DERIBIT_MM_CARRY_REGIME_GATE", "1")
    monkeypatch.setenv("DERIBIT_MM_CARRY_MIN_PREMIUM_PP", "2.5")
    try:
        cfg = CarryTargetConfig.from_env()
        assert cfg.regime_gate is True
        assert abs(cfg.min_premium_pp - 2.5) < 1e-12
    finally:
        monkeypatch.setenv("DERIBIT_MM_CARRY_TARGET", "0")
        monkeypatch.delenv("DERIBIT_MM_CARRY_REGIME_GATE", raising=False)
        monkeypatch.delenv("DERIBIT_MM_CARRY_MIN_PREMIUM_PP", raising=False)

def test_carry_horizon_default_off_preserves_rv24(monkeypatch):
    monkeypatch.delenv("DERIBIT_MM_CARRY_HORIZON", raising=False)
    assert carry_horizon() == "rv24"
    cfg = CarryTargetConfig.from_env()
    assert cfg.horizon == "rv24"
    feed = CarryTargetFeed()
    assert feed.horizon == "rv24"


def test_carry_horizon_rv30d_from_env(monkeypatch):
    monkeypatch.setenv("DERIBIT_MM_CARRY_HORIZON", "rv30d")
    assert carry_horizon() == "rv30d"
    cfg = CarryTargetConfig.from_env()
    assert cfg.horizon == "rv30d"
    feed = CarryTargetFeed()
    assert feed.horizon == "rv30d"
    assert feed.rv_window >= 30 * 1440


def test_regime_gate_still_zeros_on_negative_rv24_with_slow_horizon():
    """Gate keys off RV24 premium even when score tenor is rv30d."""
    now = 1_787_327_160.0
    equity = 0.001
    feed = CarryTargetFeed(horizon="rv30d", max_age_s=180.0)
    feed._dvol = 42.53
    feed._dvol_ts_s = now
    feed._last_rv = 75.156  # RV24 → inverted gate premium
    feed._rv_ts_s = now
    feed._last_premium = premium_pp(42.53, 75.156)
    # Slow horizon looks PASS-like positive — must NOT un-gate tilt.
    feed._last_rv_slow = 32.0
    feed._rv_slow_ts_s = now
    feed._last_premium_slow = premium_pp(42.53, 32.0)
    feed._last_score = 1.2  # would long-tilt if gate ignored

    cfg = CarryTargetConfig(
        enabled=True,
        tilt_frac=0.15,
        kappa=0.75,
        sign=1.0,
        regime_gate=True,
        min_premium_pp=0.0,
        horizon="rv30d",
    )
    assert feed.premium < 0.0
    assert feed.premium_slow is not None and feed.premium_slow > 0.0
    assert feed.target(equity, cfg, now_s=now) == 0.0
    assert feed.regime_gate_reason(cfg) is not None


def test_slow_horizon_score_uses_rv30d_premium():
    """With horizon=rv30d, z/score series is built from DVOL−RV30d, not RV24."""
    # Synthetic 1m path: quiet then a short spike so RV24 >> RV30d.
    n = 32 * 1440
    prices: list[TimedValue] = []
    px = 100_000.0
    t0 = 1_700_000_000.0
    for i in range(n):
        # Tiny noise; last 24h add large moves so RV24 >> RV30d.
        if i >= n - 1440:
            px *= 1.002 if (i % 2 == 0) else (1.0 / 1.002)
        else:
            px *= 1.00005 if (i % 2 == 0) else (1.0 / 1.00005)
        prices.append(TimedValue(px, t0 + i * 60.0, "synth"))
    r24 = rv24_series(prices)
    r30 = rv30d_series(prices)
    assert r24 and r30
    assert r24[-1].value > r30[-1].value + 5.0

    dvol = 40.0
    prem24 = premium_pp(dvol, r24[-1].value)
    prem30 = premium_pp(dvol, r30[-1].value)
    assert prem24 < prem30  # slow less inverted / more positive

    feed = CarryTargetFeed(horizon="rv30d", max_age_s=1e9)
    feed._mids = [(x.ts_s, x.value) for x in prices]
    feed.set_dvol(dvol, prices[-1].ts_s)
    assert feed.premium is not None
    assert feed.premium_slow is not None
    assert abs(feed.premium - prem24) < 1e-6
    assert abs(feed.premium_slow - prem30) < 1e-6
    # Score path must track slow premium sign when z is dominated by level.
    assert feed._premiums[-1] == feed.premium_slow


def test_horizon_env_off_preserves_old_score_path(monkeypatch):
    monkeypatch.delenv("DERIBIT_MM_CARRY_HORIZON", raising=False)
    n = 2 * 1440
    prices: list[TimedValue] = []
    px = 50_000.0
    t0 = 1_700_000_000.0
    for i in range(n):
        px *= 1.0001 if (i % 2 == 0) else (1.0 / 1.0001)
        prices.append(TimedValue(px, t0 + i * 60.0, "synth"))
    feed = CarryTargetFeed(horizon="rv24", max_age_s=1e9)
    feed._mids = [(x.ts_s, x.value) for x in prices]
    feed.set_dvol(35.0, prices[-1].ts_s)
    assert feed.rv_slow is None
    assert feed.premium_slow == feed.premium
    assert feed.horizon == "rv24"


def test_fair_tox_arm_env_matrix(monkeypatch):
    """Track B arms set fair+tox+carry env correctly (and clear off-flags)."""
    import run_carry_target_mm_sim as sim

    keys = [
        "DERIBIT_MM_FAIR_MID",
        "DERIBIT_MM_TOXICITY",
        "DERIBIT_MM_CARRY_TARGET",
        "DERIBIT_MM_CARRY_SIGN",
        "DERIBIT_MM_CARRY_HORIZON",
        "DERIBIT_MM_CARRY_REGIME_GATE",
        "DERIBIT_MM_CONT_PHI",
        "DERIBIT_MM_XS_DELTA_HEDGE",
        "DERIBIT_MM_MO_ALPHA",
    ]
    for k in keys:
        monkeypatch.delenv(k, raising=False)

    by = {a.name: a for a in sim.FAIR_TOX_ARMS}
    assert set(by) >= {"fair_tox", "carry_on_fair_tox"}

    sim._set_arm_env(by["fair_tox"])
    assert os.environ["DERIBIT_MM_FAIR_MID"] == "1"
    assert os.environ["DERIBIT_MM_TOXICITY"] == "1"
    assert os.environ["DERIBIT_MM_CARRY_TARGET"] == "0"
    assert os.environ["DERIBIT_MM_CARRY_REGIME_GATE"] == "0"
    assert os.environ["DERIBIT_MM_CONT_PHI"] == "1"
    assert os.environ["DERIBIT_MM_XS_DELTA_HEDGE"] == "1"
    assert os.environ["DERIBIT_MM_MO_ALPHA"] == "1"
    assert by["fair_tox"].fair_mid and by["fair_tox"].toxicity and not by["fair_tox"].carry

    sim._set_arm_env(by["carry_on_fair_tox"])
    assert os.environ["DERIBIT_MM_FAIR_MID"] == "1"
    assert os.environ["DERIBIT_MM_TOXICITY"] == "1"
    assert os.environ["DERIBIT_MM_CARRY_TARGET"] == "1"
    assert os.environ["DERIBIT_MM_CARRY_SIGN"] == "1.0"
    assert os.environ["DERIBIT_MM_CARRY_HORIZON"] == "rv30d"
    assert os.environ["DERIBIT_MM_CARRY_REGIME_GATE"] == "1"
    assert by["carry_on_fair_tox"].carry and by["carry_on_fair_tox"].regime_gate

    # Thin carry arms leave fair/tox off.
    thin = next(a for a in sim.ARMS if a.name == "carry_target_mm")
    sim._set_arm_env(thin)
    assert os.environ["DERIBIT_MM_FAIR_MID"] == "0"
    assert os.environ["DERIBIT_MM_TOXICITY"] == "0"
    assert os.environ["DERIBIT_MM_CARRY_TARGET"] == "1"


def test_fair_mid_px_override_shifts_reservation(monkeypatch):
    """Engine fair_mid_px override is used for AS reservation (research path)."""
    monkeypatch.setenv("DERIBIT_MM_QUOTE_MODEL", "join_as")
    monkeypatch.setenv("DERIBIT_MM_MO_ALPHA", "0")
    monkeypatch.setenv("DERIBIT_MM_TOXICITY", "0")
    monkeypatch.setenv("DERIBIT_MM_XS_DELTA_HEDGE", "0")
    monkeypatch.setenv("DERIBIT_MM_CARRY_TARGET", "0")
    cfg = EngineConfig(max_net_delta_btc=0.01, max_layers=1, quote_model="join_as")
    eng = MarketMakerEngine(cfg)
    meta = InstrumentMeta(
        instrument_name="BTC-PERPETUAL", tick_size=0.5, contract_size=10.0
    )
    mid = 100_000.0
    intent_raw = eng.compute_quotes(
        meta,
        bid=mid - 5.0,
        ask=mid + 5.0,
        spot=mid,
        equity_btc=0.05,
        position_size=0.0,
        n_instruments=1,
        portfolio_net_delta_btc=0.0,
    )
    intent_fair = eng.compute_quotes(
        meta,
        bid=mid - 5.0,
        ask=mid + 5.0,
        spot=mid,
        equity_btc=0.05,
        position_size=0.0,
        n_instruments=1,
        portfolio_net_delta_btc=0.0,
        fair_mid_px=mid + 50.0,
    )
    assert intent_raw.bids and intent_fair.bids
    # Higher fair mid with flat inventory → higher reservation → higher bid L0.
    assert intent_fair.bids[0].price > intent_raw.bids[0].price - 1e-9
    assert "fair_mid" in (intent_fair.reason or "")


def test_verdict_fair_tox_pass_fail_bars():
    import run_carry_target_mm_sim as sim

    fair = {"arm": "fair_tox", "markout_adj_pnl_usd": -1.0}
    carry_pass = {"arm": "carry_on_fair_tox", "markout_adj_pnl_usd": -0.5}
    refs = {"fair_tox": fair, "carry_on_fair_tox": carry_pass}
    v, note = sim.verdict_fair_tox(carry_pass, refs, xs_cont_phi_ref=-1.4)
    assert v == "PASS"
    assert "fair_tox" in note

    carry_fail = {"arm": "carry_on_fair_tox", "markout_adj_pnl_usd": -1.5}
    v2, _ = sim.verdict_fair_tox(carry_fail, {"fair_tox": fair}, xs_cont_phi_ref=-1.4)
    assert v2 == "FAIL"

    v3, _ = sim.verdict_fair_tox(fair, refs, xs_cont_phi_ref=-1.4)
    assert v3 == "REFERENCE"
