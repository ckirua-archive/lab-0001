#!/usr/bin/env python3
"""Carry-target MM sim: DVOL−RV → target portfolio; MM executes with variance bands.

Arms (same holdout tape, maker fees ON equity):
  1. cartea_fixed      — bake-off winner (REFERENCE for quote alpha)
  2. xs_delta_hedge    — flat-zero soft/hard (inventory baseline)
  3. xs_cont_phi       — Cont-φ overlay PASS vs XS
  4. carry_target_mm   — carry sets target; bands on |net−target|
  5. carry_fade_mm     — sign−1 kill check (fade premium)

Track B (--carry-on-fair): fair_full mid + toxicity stack
  - fair_tox           — join_as + Cartea + XS/Cont-φ + fair mid + tox; carry OFF
  - carry_on_fair_tox  — same + carry target (rv30d score, RV24 regime gate)

Track C (--ridge-bakeoff): ridge fair-mid artifact consumer arms
  - mid_raw / fixed_cartea / equal_weight_all / best_single_family_ridge / ridge_all
  - fair_tox / ridge_fair_tox / carry_on_fair_tox / ridge_carry_on_fair_tox
  - ridge_carry_fade_control
  Fair override: fair_mid = mid * exp(clipped_prediction_bps * 1e-4)
  Model: research/out/ridge_signal_bakeoff/model.json (or --model-json)

Track D (--ridge-visibility): diagnose join_as L0 BBO overwrite + AS/cap sweep
  - mid_raw_join / ridge_join_c0.5 (expect identical L0 under join_as)
  - mid_raw_as / ridge_as_c{0.5,2,5,10} (AS reservation path where fair can move quotes)
  Research-only; does not retrain. LIVE untouched.

Track F (--signal-consumer-bakeoff): join-compatible consumers of the frozen ridge
  - fair_tox (champion reference) + mid_raw (context)
  - Ch1 size asymmetry: sig_size
  - Ch2 adverse-side gate: sig_gate (no-quote) / sig_pad (widen)
  - sig_size_gate (Ch1+Ch2a composition) + sig_*_inverted kill controls
  Consumes the prediction through clip size and side suppression/width — never
  the L0 price, which join_as overwrites with the external BBO. Frozen model, no
  retrain; scale/gate thresholds from train+val rows only. Inventory-target skew
  (q*) and layer depth are deliberately out of scope for this wave.

Track E (--budget-resim): ERC weight → clip/tilt scales under single mid ``fair_tox``
  - fair_tox baseline + composed erc_budget_fair_tox (scaled carry/fade tilt)
  - Promote vs fair_tox + equal-weight synthetic (research diagnostic; not paper/LIVE)

Track F (--fair-tox-sweep): sweep the champion ``fair_tox`` arm's own knobs
  - OFAT around the frozen default + small 2-axis refinement
  - Per-UTC-session (Aug 10 / Aug 11) consistency required by the promote bar
  - See research/run_fair_tox_param_sweep.py + research/fair_tox_sweep.py

LIVE untouched. No options OE. Native ~/.env ClickHouse (no MCP).

Usage:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  PYTHONPATH=/home/dev/dev/lab/quant/python/strategies \\
    /home/dev/.venvs/dev/bin/python research/run_carry_target_mm_sim.py
  PYTHONPATH=... python research/run_carry_target_mm_sim.py --carry-on-fair
  PYTHONPATH=... python research/run_carry_target_mm_sim.py --ridge-visibility
  PYTHONPATH=... python research/run_carry_target_mm_sim.py --budget-resim --window-hours 66
  PYTHONPATH=... python research/run_carry_target_mm_sim.py \\
    --ridge-bakeoff --currency ETH --window-hours 66 --arms fair_tox,mid_raw
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path("/home/dev/dev/lab/quant/python/strategies/deribit_mm").resolve()
QUANT_STRATEGIES = Path("/home/dev/dev/lab/quant/python/strategies")

# Research runs can be pinned to a snapshot of the strategy package instead of
# the live working tree. The working tree is shared with LIVE development, so an
# in-flight engine edit can silently change sim quoting between two bakeoff
# waves and make cross-wave numbers incomparable (this happened: an uncommitted
# inventory reduce-only change dropped fair_tox from ~6.2k fills to 49). Setting
# DERIBIT_MM_SIM_ENGINE_ROOT binds `deribit_mm` to the snapshot *before* any
# submodule import, so every arm in a wave sees identical strategy code.
_ENGINE_ROOT = os.environ.get("DERIBIT_MM_SIM_ENGINE_ROOT", "").strip()
if _ENGINE_ROOT:
    if str(_ENGINE_ROOT) not in sys.path:
        sys.path.insert(0, str(_ENGINE_ROOT))
    import deribit_mm as _dmm  # noqa: E402

    if not str(getattr(_dmm, "__file__", "") or "").startswith(str(_ENGINE_ROOT)):
        raise RuntimeError(
            f"engine pin failed: deribit_mm resolved to {_dmm.__file__!r}, "
            f"expected under {_ENGINE_ROOT!r}"
        )

if str(QUANT_STRATEGIES) not in sys.path:
    sys.path.insert(0, str(QUANT_STRATEGIES))
if str(REPO / "research") not in sys.path:
    sys.path.insert(0, str(REPO / "research"))

from deribit_mm.strategy.carry_target import (  # noqa: E402
    CarryTargetConfig,
    build_carry_signal_series,
    regime_gate_blocks_tilt,
    signal_at,
    target_net_delta,
)
from deribit_mm.strategy.engine import (  # noqa: E402
    MKT_IMPACT,
    EngineConfig,
    InstrumentMeta,
    MarketMakerEngine,
)
from deribit_mm.strategy.fair_mid import FairMidConfig, FairMidState  # noqa: E402
from deribit_mm.strategy.fees import FeeSchedule  # noqa: E402
from deribit_mm.strategy import inventory as AS_INVENTORY  # noqa: E402
from deribit_mm.strategy.mo_alpha import MoAlphaConfig, MoAlphaTracker  # noqa: E402
from deribit_mm.strategy.sim_fair_mid import asof_mid  # noqa: E402
from deribit_mm.strategy.sim_fills import (  # noqa: E402
    aggressor_hits_quote,
    default_fee_floor_slack_ticks,
)
from deribit_mm.strategy.toxicity import MidSample, prints_from_dicts  # noqa: E402

import baseline_sanity as _BS  # noqa: E402
import ridge_signal_model as _RIDGE  # noqa: E402
import signal_consumers as _SC  # noqa: E402
from ridge_sim_accounting import (  # noqa: E402
    MARKOUT_HORIZONS_S,
    decompose_conventional_pnl,
    signed_fill_markouts_usd,
)
import run_layer_step_binance_mid as _LS  # noqa: E402

WINDOW_HOURS = 4.0
WINDOW_HOURS_MULTI = 8.0
HOLDOUT_FRAC = 0.5
AS_EQUITY = _LS.AS_EQUITY
AS_LAYERS = _LS.AS_LAYERS
AS_GAMMA_FAT = 1.0
AS_GAMMA_JOIN = 0.1
AS_KAPPA = _LS.AS_KAPPA
AS_HORIZON_S = _LS.AS_HORIZON_S
TICK_SIZE = _LS.TICK_SIZE
CONTRACT_SIZE = _LS.CONTRACT_SIZE
MIN_ORDER_USD = getattr(_LS, "MIN_ORDER_USD", 10.0)
REQUOTE_MS = _LS.REQUOTE_MS
VOL_SPOT_NAME = _LS.VOL_SPOT_NAME
EQUITY_STRIDE_MS = 2_000
FILL_SLACK_BPS = _LS.FILL_SLACK_BPS
FILL_SLACK_PAD = _LS.FILL_SLACK_PAD_TICKS
JOIN_BUFFER_BPS = 1.0
SIM_CURRENCY = getattr(_LS, "SIM_CURRENCY", "BTC")


def sync_sim_venue_globals() -> str:
    """Re-bind module knobs after ``_LS.configure_sim_currency`` (BTC default / ETH)."""
    global AS_EQUITY, TICK_SIZE, CONTRACT_SIZE, MIN_ORDER_USD, VOL_SPOT_NAME, SIM_CURRENCY
    AS_EQUITY = float(_LS.AS_EQUITY)
    TICK_SIZE = float(_LS.TICK_SIZE)
    CONTRACT_SIZE = float(_LS.CONTRACT_SIZE)
    MIN_ORDER_USD = float(getattr(_LS, "MIN_ORDER_USD", 10.0))
    VOL_SPOT_NAME = str(_LS.VOL_SPOT_NAME)
    SIM_CURRENCY = str(getattr(_LS, "SIM_CURRENCY", "BTC"))
    return SIM_CURRENCY


def apply_sim_currency(currency: str | None = None, *, database: str | None = None) -> str:
    """Configure shared loaders + local globals for BTC|ETH bakeoffs."""
    _LS.configure_sim_currency(currency, database=database)
    return sync_sim_venue_globals()


def _tick_for(instrument_name: str) -> float:
    fn = getattr(_LS, "tick_size_for", None)
    if callable(fn):
        return float(fn(instrument_name))
    return float(TICK_SIZE)

CARRY_TILT_FRAC = 0.15
CARRY_KAPPA = 0.75
CARRY_Z_CAP = 2.5
RV_WINDOW_MIN = 1440  # 24h
Z_LOOKBACK_MIN = 48 * 60
PERSIST_LOOKBACK_MIN = 6 * 60

OUT_DIR = REPO / "research" / "out"
PATH_OUT = OUT_DIR / "carry_target_mm_summary.json"
PNG_EQ = OUT_DIR / "carry_target_mm_equity.png"
PNG_BAND = OUT_DIR / "carry_target_mm_bands.png"
MD_OUT = REPO / "research" / "CARRY_TARGET_MM.md"
PATH_FAIR_OUT = OUT_DIR / "carry_on_fair_mm_summary.json"
PNG_FAIR_EQ = OUT_DIR / "carry_on_fair_mm_equity.png"
MD_FAIR_OUT = REPO / "research" / "CARRY_ON_FAIR_MM.md"
PATH_RIDGE_OUT = OUT_DIR / "ridge_signal_bakeoff" / "strategy_bakeoff_summary.json"
PNG_RIDGE_EQ = OUT_DIR / "ridge_signal_bakeoff" / "strategy_bakeoff_equity.png"
PATH_RIDGE_EQUITY_PARQUET = (
    OUT_DIR / "ridge_signal_bakeoff" / "arm_equity_curves.parquet"
)
PATH_RIDGE_VIS_OUT = OUT_DIR / "ridge_signal_bakeoff" / "visibility_bakeoff_summary.json"
PNG_RIDGE_VIS_EQ = OUT_DIR / "ridge_signal_bakeoff" / "visibility_bakeoff_equity.png"
MD_RIDGE_VIS_OUT = REPO / "research" / "RIDGE_VISIBILITY.md"
PATH_SIGNAL_CONSUMER = (
    OUT_DIR / "signal_consumer_bakeoff" / "signal_consumer_bakeoff.json"
)
PNG_SIGNAL_CONSUMER_EQ = OUT_DIR / "signal_consumer_bakeoff" / "equity.png"
PNG_SIGNAL_CONSUMER_CH = OUT_DIR / "signal_consumer_bakeoff" / "channels.png"
PATH_SIGNAL_CONSUMER_PARQUET = (
    OUT_DIR / "signal_consumer_bakeoff" / "arm_equity_curves.parquet"
)
MD_SIGNAL_CONSUMER = REPO / "research" / "SIGNAL_CONSUMER_BAKEOFF.md"
DEFAULT_RIDGE_MODEL = OUT_DIR / "ridge_signal_bakeoff" / "model.json"
FIXTURE_RIDGE_MODEL = REPO / "research" / "fixtures" / "ridge_signal_model.json"
PATH_ALLOC_JSON = OUT_DIR / "multi_strat_risk_alloc" / "multi_strat_risk_alloc.json"
PATH_BUDGET_RESIM = OUT_DIR / "multi_strat_risk_alloc" / "budget_resim.json"
MD_ALLOC_OUT = OUT_DIR / "multi_strat_risk_alloc" / "multi_strat_risk_alloc.md"
PNG_BUDGET_EQ = OUT_DIR / "multi_strat_risk_alloc" / "budget_resim_equity.png"
BP = 1e-4
BN_ALPHA = 0.5
ETA_BPS = 0.5
FAIR_INV_GAMMA = AS_GAMMA_JOIN
FAIR_INV_HORIZON_S = AS_HORIZON_S
XS_CONT_PHI_REF_JSON = PATH_OUT


@dataclass
class Arm:
    name: str
    quote_model: str
    gamma: float
    mo_alpha: bool = False
    xs_delta: bool = False
    inv_withdraw: bool = False
    cont_phi: bool = False
    carry: bool = False
    carry_sign: float = 1.0
    fair_mid: bool = False
    toxicity: bool = False
    carry_horizon: str = "rv24"
    regime_gate: bool = False
    # Ridge fair-mid override: fair_mid = mid * exp(clipped_pred_bps * 1e-4)
    ridge_fair: bool = False
    ridge_model_key: str | None = None
    # Optional runtime cap override (visibility / AS sweep). None → model.json cap.
    ridge_cap_bps: float | None = None
    # Track F: evaluate the frozen ridge prediction WITHOUT overriding fair mid,
    # then consume it through join-compatible channels (size/q*/pad/gate).
    ridge_signal: bool = False
    consumer: _SC.ConsumerConfig | None = None
    # Phase-B risk budget scales (None tilt → CARRY_TILT_FRAC). Hard caps unscaled.
    tilt_frac: float | None = None
    clip_scale: float = 1.0
    # Track F (--fair-tox-sweep) knob overrides. ``None`` keeps the frozen
    # default so a sweep arm differs from base ``fair_tox`` in one place only.
    max_layers: int | None = None
    layer_step_bps: float | None = None
    size_growth: float | None = None
    pct_qty_base_bps: float | None = None
    mkt_impact_bps: float | None = None
    hard_scale: float = 1.0
    # Extra ``DERIBIT_MM_*`` env applied after the arm flags (sweep knobs).
    env_overrides: dict[str, str] | None = None
    notes: str = ""


ARMS = [
    Arm(
        "cartea_fixed",
        "as",
        AS_GAMMA_FAT,
        mo_alpha=True,
        notes="Bake-off winner: AS L3 + fixed Cartea MO-α",
    ),
    Arm(
        "xs_delta_hedge",
        "join_as",
        AS_GAMMA_JOIN,
        mo_alpha=True,
        xs_delta=True,
        inv_withdraw=True,
        notes="Flat-zero target + soft/hard + RO",
    ),
    Arm(
        "xs_cont_phi",
        "join_as",
        AS_GAMMA_JOIN,
        mo_alpha=True,
        xs_delta=True,
        inv_withdraw=True,
        cont_phi=True,
        notes="XS + Cont-φ soft size (prior PASS vs XS)",
    ),
    Arm(
        "carry_target_mm",
        "join_as",
        AS_GAMMA_JOIN,
        mo_alpha=True,
        xs_delta=True,
        inv_withdraw=True,
        cont_phi=True,
        carry=True,
        carry_sign=1.0,
        notes="Carry→target; bands on |net−target|; MM executes",
    ),
    Arm(
        "carry_fade_mm",
        "join_as",
        AS_GAMMA_JOIN,
        mo_alpha=True,
        xs_delta=True,
        inv_withdraw=True,
        cont_phi=True,
        carry=True,
        carry_sign=-1.0,
        notes="Sign−1 kill check (fade premium tilt)",
    ),
]

# Track B: fair_full mid + toxicity; carry as target overlay (paper convention).
FAIR_TOX_ARMS = [
    Arm(
        "fair_tox",
        "join_as",
        AS_GAMMA_JOIN,
        mo_alpha=True,
        xs_delta=True,
        inv_withdraw=True,
        cont_phi=True,
        fair_mid=True,
        toxicity=True,
        notes="join_as+Cartea+XS/Cont-φ+fair_full+tox; carry OFF",
    ),
    Arm(
        "carry_on_fair_tox",
        "join_as",
        AS_GAMMA_JOIN,
        mo_alpha=True,
        xs_delta=True,
        inv_withdraw=True,
        cont_phi=True,
        carry=True,
        carry_sign=1.0,
        fair_mid=True,
        toxicity=True,
        carry_horizon="rv30d",
        regime_gate=True,
        notes="fair_tox + carry target (rv30d score, RV24 regime gate)",
    ),
]


# Track C: frozen holdout ridge bakeoff arms (Wave 3). Identical events/fees/latency.
_JOIN_KW = dict(
    mo_alpha=True,
    xs_delta=True,
    inv_withdraw=True,
    cont_phi=True,
)
RIDGE_BAKEOFF_ARMS = [
    Arm(
        "mid_raw",
        "join_as",
        AS_GAMMA_JOIN,
        mo_alpha=False,
        xs_delta=True,
        inv_withdraw=True,
        cont_phi=True,
        notes="No predictive mid offset (raw mid)",
    ),
    Arm(
        "fixed_cartea",
        "join_as",
        AS_GAMMA_JOIN,
        **_JOIN_KW,
        notes="Fixed Cartea MO-\u03b1 on join_as + XS/Cont-\u03c6",
    ),
    Arm(
        "equal_weight_all",
        "join_as",
        AS_GAMMA_JOIN,
        **_JOIN_KW,
        ridge_fair=True,
        ridge_model_key="equal_weight_all",
        notes="Equal-weight standardized features \u2192 fair mid",
    ),
    Arm(
        "best_single_family_ridge",
        "join_as",
        AS_GAMMA_JOIN,
        **_JOIN_KW,
        ridge_fair=True,
        ridge_model_key="best_single_family_ridge",
        notes="Validation-best single feature-family ridge \u2192 fair mid",
    ),
    Arm(
        "ridge_all",
        "join_as",
        AS_GAMMA_JOIN,
        **_JOIN_KW,
        ridge_fair=True,
        ridge_model_key="ridge_all",
        notes="Selected all-feature ridge \u2192 fair mid",
    ),
    Arm(
        "fair_tox",
        "join_as",
        AS_GAMMA_JOIN,
        **_JOIN_KW,
        fair_mid=True,
        toxicity=True,
        notes="fair_full + toxicity (carry OFF)",
    ),
    Arm(
        "ridge_fair_tox",
        "join_as",
        AS_GAMMA_JOIN,
        **_JOIN_KW,
        ridge_fair=True,
        ridge_model_key="ridge_all",
        toxicity=True,
        notes="ridge fair mid + toxicity (carry OFF)",
    ),
    Arm(
        "carry_on_fair_tox",
        "join_as",
        AS_GAMMA_JOIN,
        **_JOIN_KW,
        carry=True,
        carry_sign=1.0,
        fair_mid=True,
        toxicity=True,
        carry_horizon="rv30d",
        regime_gate=True,
        notes="fair_tox + carry target (rv30d, RV24 gate)",
    ),
    Arm(
        "ridge_carry_on_fair_tox",
        "join_as",
        AS_GAMMA_JOIN,
        **_JOIN_KW,
        carry=True,
        carry_sign=1.0,
        ridge_fair=True,
        ridge_model_key="ridge_all",
        toxicity=True,
        carry_horizon="rv30d",
        regime_gate=True,
        notes="ridge fair mid + tox + carry target",
    ),
    Arm(
        "ridge_carry_fade_control",
        "join_as",
        AS_GAMMA_JOIN,
        **_JOIN_KW,
        carry=True,
        carry_sign=-1.0,
        ridge_fair=True,
        ridge_model_key="ridge_all",
        toxicity=True,
        carry_horizon="rv30d",
        regime_gate=True,
        notes="ridge+tox+carry with sign-1 fade control",
    ),
]

# Track D: join_as visibility control + AS reservation cap sweep (Wave-1 follow-up).
# join_as L0 always joins BBO → ridge fair offset is invisible at L0 regardless of cap.
# AS path uses reservation around fair_mid → quotes can move when |pred| is large enough.
_VIS_JOIN_KW = dict(
    mo_alpha=True,
    xs_delta=True,
    inv_withdraw=True,
    cont_phi=True,
)
RIDGE_VISIBILITY_ARMS = [
    Arm(
        "mid_raw_join",
        "join_as",
        AS_GAMMA_JOIN,
        **_VIS_JOIN_KW,
        notes="join_as baseline (no ridge)",
    ),
    Arm(
        "ridge_join_c0.5",
        "join_as",
        AS_GAMMA_JOIN,
        **_VIS_JOIN_KW,
        ridge_fair=True,
        ridge_model_key="ridge_all",
        ridge_cap_bps=0.5,
        notes="frozen ridge on join_as; expect L0 ≡ mid_raw_join",
    ),
    Arm(
        "mid_raw_as",
        "as",
        AS_GAMMA_JOIN,
        **_VIS_JOIN_KW,
        notes="AS reservation baseline (no ridge)",
    ),
    Arm(
        "ridge_as_c0.5",
        "as",
        AS_GAMMA_JOIN,
        **_VIS_JOIN_KW,
        ridge_fair=True,
        ridge_model_key="ridge_all",
        ridge_cap_bps=0.5,
        notes="AS + ridge cap 0.5bps (model freeze)",
    ),
    Arm(
        "ridge_as_c2",
        "as",
        AS_GAMMA_JOIN,
        **_VIS_JOIN_KW,
        ridge_fair=True,
        ridge_model_key="ridge_all",
        ridge_cap_bps=2.0,
        notes="AS + ridge cap 2bps",
    ),
    Arm(
        "ridge_as_c5",
        "as",
        AS_GAMMA_JOIN,
        **_VIS_JOIN_KW,
        ridge_fair=True,
        ridge_model_key="ridge_all",
        ridge_cap_bps=5.0,
        notes="AS + ridge cap 5bps",
    ),
    Arm(
        "ridge_as_c10",
        "as",
        AS_GAMMA_JOIN,
        **_VIS_JOIN_KW,
        ridge_fair=True,
        ridge_model_key="ridge_all",
        ridge_cap_bps=10.0,
        notes="AS + ridge cap 10bps",
    ),
]


# Track F: join-compatible signal consumers vs the `fair_tox` champion.
#
# Every arm keeps the full fair_tox stack (join_as + Cartea + XS/Cont-φ +
# fair_full mid + toxicity) and adds exactly one consumption channel, so the
# delta vs `fair_tox` is attributable to that channel alone. Parameters are
# pre-registered from train+validation rows only (see SIGNAL_CONSUMER_SCALE_BPS)
# — nothing here is tuned on the Aug 10/11 holdout.
SIGNAL_CONSUMER_SCALE_BPS = 0.1285  # train+val p90 of |prediction|
SIGNAL_CONSUMER_GATE_BPS = 0.1285  # same p90; ~top decile of |prediction|

_FAIR_TOX_KW = dict(
    mo_alpha=True,
    xs_delta=True,
    inv_withdraw=True,
    cont_phi=True,
    fair_mid=True,
    toxicity=True,
)


def _consumer(**kw) -> _SC.ConsumerConfig:
    base = dict(
        scale_bps=SIGNAL_CONSUMER_SCALE_BPS,
        gate_bps=SIGNAL_CONSUMER_GATE_BPS,
        contract_step=CONTRACT_SIZE,
    )
    base.update(kw)
    return _SC.ConsumerConfig(**base)


SIGNAL_CONSUMER_ARMS = [
    Arm(
        "mid_raw",
        "join_as",
        AS_GAMMA_JOIN,
        mo_alpha=False,
        xs_delta=True,
        inv_withdraw=True,
        cont_phi=True,
        notes="Context baseline: no predictive mid, no tox",
    ),
    Arm(
        "fair_tox",
        "join_as",
        AS_GAMMA_JOIN,
        **_FAIR_TOX_KW,
        notes="CHAMPION reference: fair_full + toxicity, carry OFF",
    ),
    Arm(
        "sig_size",
        "join_as",
        AS_GAMMA_JOIN,
        **_FAIR_TOX_KW,
        ridge_signal=True,
        ridge_model_key="ridge_all",
        consumer=_consumer(size=True),
        notes="Ch1 size asymmetry: clip scaled per side by predicted drift",
    ),
    Arm(
        "sig_gate",
        "join_as",
        AS_GAMMA_JOIN,
        **_FAIR_TOX_KW,
        ridge_signal=True,
        ridge_model_key="ridge_all",
        consumer=_consumer(gate=True),
        notes="Ch2a no-quote gate: suppress the side about to be run over",
    ),
    Arm(
        "sig_pad",
        "join_as",
        AS_GAMMA_JOIN,
        **_FAIR_TOX_KW,
        ridge_signal=True,
        ridge_model_key="ridge_all",
        consumer=_consumer(pad=True),
        notes="Ch2b width gate: adverse side stepped off BBO join by whole ticks",
    ),
    Arm(
        "sig_size_gate",
        "join_as",
        AS_GAMMA_JOIN,
        **_FAIR_TOX_KW,
        ridge_signal=True,
        ridge_model_key="ridge_all",
        consumer=_consumer(size=True, gate=True),
        notes="Composition: size lean + gate (pre-registered, not post-hoc)",
    ),
    # Sign-flipped kill controls. If an inverted twin matches or beats its signed
    # arm, the channel is noise no matter what its absolute PnL looks like.
    Arm(
        "sig_gate_inverted",
        "join_as",
        AS_GAMMA_JOIN,
        **_FAIR_TOX_KW,
        ridge_signal=True,
        ridge_model_key="ridge_all",
        consumer=_consumer(gate=True, sign=-1.0),
        notes="KILL CONTROL: gate with inverted signal sign",
    ),
    Arm(
        "sig_size_inverted",
        "join_as",
        AS_GAMMA_JOIN,
        **_FAIR_TOX_KW,
        ridge_signal=True,
        ridge_model_key="ridge_all",
        consumer=_consumer(size=True, sign=-1.0),
        notes="KILL CONTROL: size lean with inverted signal sign",
    ),
]


def _slack_ticks(mid: float) -> float:
    return default_fee_floor_slack_ticks(
        mid, TICK_SIZE, half_spread_bps=FILL_SLACK_BPS, pad_ticks=FILL_SLACK_PAD
    )


# Env keys the fair_tox sweep may set. Cleared before every arm so a knob
# override never leaks into the next arm (OFAT isolation).
SWEEP_ENV_KEYS = (
    "DERIBIT_MM_TOXICITY_WINDOW_S",
    "DERIBIT_MM_TOXICITY_JUMP_BPS",
    "DERIBIT_MM_TOXICITY_IMBALANCE",
    "DERIBIT_MM_TOXICITY_WIDEN_BPS",
    "DERIBIT_MM_TOXICITY_WIDEN_SCORE",
    "DERIBIT_MM_TOXICITY_NO_TRADE_SCORE",
    "DERIBIT_MM_TOXICITY_MIN_PRINTS",
    "DERIBIT_MM_TOXICITY_RET_WEIGHT",
    "DERIBIT_MM_TOXICITY_COUNT_WEIGHT",
    "DERIBIT_MM_TOXICITY_FLOW_WEIGHT",
    "DERIBIT_MM_TOXICITY_JUMP_WEIGHT",
    "DERIBIT_MM_TOXICITY_GATE_MODE",
    "DERIBIT_MM_TOXICITY_GATE_QUANTILE",
    "DERIBIT_MM_TOXICITY_GATE_ABS",
    "DERIBIT_MM_FAIR_MID_EMA_HALFLIFE_S",
    "DERIBIT_MM_AS_Q_CAP",
    "DERIBIT_MM_AS_MAX_SHIFT_BPS",
    "DERIBIT_MM_SOFT_NET_DELTA_FRAC",
    "DERIBIT_MM_SOFT_NET_DELTA_BTC",
    "DERIBIT_MM_CONT_PHI_SIZE_FLOOR",
)


def _set_arm_env(arm: Arm) -> None:
    for key in SWEEP_ENV_KEYS:
        os.environ.pop(key, None)
    os.environ["DERIBIT_MM_QUOTE_MODEL"] = arm.quote_model
    os.environ["DERIBIT_MM_AS_GAMMA"] = str(arm.gamma)
    os.environ["DERIBIT_MM_AS_KAPPA"] = str(AS_KAPPA)
    os.environ["DERIBIT_MM_AS_HORIZON_S"] = str(AS_HORIZON_S)
    os.environ["DERIBIT_MM_MO_ALPHA"] = "1" if arm.mo_alpha else "0"
    os.environ["DERIBIT_MM_XS_DELTA_HEDGE"] = "1" if arm.xs_delta else "0"
    os.environ["DERIBIT_MM_INVENTORY_WITHDRAW"] = "1" if arm.inv_withdraw else "0"
    os.environ["DERIBIT_MM_XS_REDUCE_ONLY"] = "1" if arm.xs_delta else "0"
    os.environ["DERIBIT_MM_BOOK_JOIN_BUFFER_BPS"] = str(JOIN_BUFFER_BPS)
    os.environ["DERIBIT_MM_CONT_PHI"] = "1" if arm.cont_phi else "0"
    # q* consumer drives the same band-centre machinery as the carry overlay.
    qstar_on = bool(arm.consumer is not None and arm.consumer.qstar)
    os.environ["DERIBIT_MM_CARRY_TARGET"] = "1" if (arm.carry or qstar_on) else "0"
    os.environ["DERIBIT_MM_CARRY_SIGN"] = str(arm.carry_sign)
    tilt = float(arm.tilt_frac) if arm.tilt_frac is not None else float(CARRY_TILT_FRAC)
    os.environ["DERIBIT_MM_CARRY_TILT_FRAC"] = str(tilt)
    os.environ["DERIBIT_MM_CARRY_KAPPA"] = str(CARRY_KAPPA)
    os.environ["DERIBIT_MM_CARRY_Z_CAP"] = str(CARRY_Z_CAP)
    os.environ["DERIBIT_MM_FAIR_MID"] = "1" if arm.fair_mid else "0"
    os.environ["DERIBIT_MM_FAIR_MID_BN_ALPHA"] = str(BN_ALPHA)
    os.environ["DERIBIT_MM_FAIR_MID_ETA_BPS"] = str(ETA_BPS)
    os.environ["DERIBIT_MM_FAIR_MID_INV_GAMMA"] = str(FAIR_INV_GAMMA)
    os.environ["DERIBIT_MM_FAIR_MID_INV_HORIZON_S"] = str(FAIR_INV_HORIZON_S)
    os.environ["DERIBIT_MM_TOXICITY"] = "1" if arm.toxicity else "0"
    os.environ["DERIBIT_MM_CARRY_HORIZON"] = str(arm.carry_horizon or "rv24")
    os.environ["DERIBIT_MM_CARRY_REGIME_GATE"] = "1" if arm.regime_gate else "0"
    if arm.regime_gate:
        os.environ.setdefault("DERIBIT_MM_CARRY_MIN_PREMIUM_PP", "0")
    # Sweep knobs win over the arm flags above (e.g. fair-mid / AS overrides).
    for key, val in (arm.env_overrides or {}).items():
        os.environ[str(key)] = str(val)


def _build_events(books: pd.DataFrame, trades: pd.DataFrame) -> list:
    events: list = []
    has_sz = "bid_sz" in books.columns and "ask_sz" in books.columns
    for r in books.itertuples(index=False):
        bid_sz = float(getattr(r, "bid_sz", 0.0) or 0.0) if has_sz else 0.0
        ask_sz = float(getattr(r, "ask_sz", 0.0) or 0.0) if has_sz else 0.0
        events.append(
            (
                int(r.ts_ms),
                0,
                str(r.instrument),
                float(r.bid),
                float(r.ask),
                float(r.mid),
                bid_sz,
                ask_sz,
            )
        )
    for r in trades.itertuples(index=False):
        events.append(
            (
                int(r.ts_ms),
                1,
                str(r.instrument),
                float(r.price),
                float(r.size),
                str(r.side),
            )
        )
    events.sort(key=lambda e: (e[0], e[1], e[2]))
    return events


def load_carry_panel(t0_ms: int, t1_ms: int) -> tuple[list, dict]:
    """Load 1m DVOL + rolling RV24 from CH; return CarrySignal list + meta."""
    env = _LS.load_dotenv(Path.home() / ".env")
    from clickhouse_driver import Client

    client = Client(
        host=env["CLICKHOUSE_HOST"],
        port=int(env.get("CLICKHOUSE_PORT", "9000")),
        user=env.get("CLICKHOUSE_USER", "default"),
        password=env.get("CLICKHOUSE_PASSWORD", ""),
        database="deribit_btc",
        connect_timeout=10,
        settings={"receive_timeout": 300},
    )
    pad = max(Z_LOOKBACK_MIN, RV_WINDOW_MIN) + 120
    start = int(t0_ms) - pad * 60_000
    end = int(t1_ms)
    dvol_rows = client.execute(
        """
        SELECT intDiv(received_at_ms, 60000)*60000 AS ts, avg(toFloat64(volatility))
        FROM volatility_indexes
        WHERE received_at_ms >= %(s)s AND received_at_ms <= %(e)s
          AND index_name='btc_usd'
        GROUP BY ts ORDER BY ts
        """,
        {"s": start, "e": end},
    )
    idx_rows = client.execute(
        """
        SELECT intDiv(received_at_ms, 60000)*60000 AS ts, avg(toFloat64(price))
        FROM price_indexes
        WHERE received_at_ms >= %(s)s AND received_at_ms <= %(e)s
          AND index_name='btc_usd'
        GROUP BY ts ORDER BY ts
        """,
        {"s": start, "e": end},
    )
    if not dvol_rows or not idx_rows:
        return [], {"status": "empty", "n_dvol": len(dvol_rows), "n_idx": len(idx_rows)}

    idx = {int(t): float(p) for t, p in idx_rows if p and float(p) > 0}
    ts_sorted = sorted(idx)
    # 1m log returns
    rets: dict[int, float] = {}
    for i in range(1, len(ts_sorted)):
        t0, t1 = ts_sorted[i - 1], ts_sorted[i]
        if t1 - t0 > 120_000:
            continue
        rets[t1] = math.log(idx[t1] / idx[t0])

    ret_ts = sorted(rets)
    # rolling RV at each ret timestamp
    rv_at: dict[int, float] = {}
    for i, t in enumerate(ret_ts):
        lo = i - RV_WINDOW_MIN + 1
        if lo < 0:
            continue
        chunk = [rets[ret_ts[j]] for j in range(lo, i + 1)]
        if len(chunk) < 30:
            continue
        sd = float(np.std(chunk, ddof=0))
        rv_at[t] = sd * math.sqrt(365.25 * 24 * 60) * 100.0

    # align dvol to common grid
    ts_list: list[int] = []
    dvol_list: list[float] = []
    rv_list: list[float] = []
    last_rv = None
    rv_keys = sorted(rv_at)
    ri = 0
    for t, dv in dvol_rows:
        t = int(t)
        while ri < len(rv_keys) and rv_keys[ri] <= t:
            last_rv = rv_at[rv_keys[ri]]
            ri += 1
        if last_rv is None:
            continue
        ts_list.append(t)
        dvol_list.append(float(dv))
        rv_list.append(float(last_rv))

    signals = build_carry_signal_series(
        ts_ms=ts_list,
        dvol_pct=dvol_list,
        rv_pct=rv_list,
        z_lookback=Z_LOOKBACK_MIN,
        persist_lookback=PERSIST_LOOKBACK_MIN,
        z_cap=CARRY_Z_CAP,
        tenor="rv24",
    )
    # filter to window with pad for warm-up already in z
    in_win = [s for s in signals if t0_ms <= s.ts_ms <= t1_ms]
    prem = [s.premium_pp for s in in_win] if in_win else []
    meta = {
        "status": "ok",
        "n_dvol_raw": len(dvol_rows),
        "n_signals": len(signals),
        "n_in_window": len(in_win),
        "premium_mean_pp": float(np.mean(prem)) if prem else None,
        "premium_std_pp": float(np.std(prem)) if prem else None,
        "score_mean": float(np.mean([s.score for s in in_win])) if in_win else None,
        "dvol_last": in_win[-1].dvol_pct if in_win else None,
        "rv_last": in_win[-1].rv_pct if in_win else None,
        "premium_last_pp": in_win[-1].premium_pp if in_win else None,
    }
    return signals, meta


def session_report(
    path_df: pd.DataFrame,
    fill_df: pd.DataFrame,
    books: pd.DataFrame,
) -> dict[str, dict]:
    """Per-UTC-session fee-on equity / markout / fills.

    The holdout tape straddles two UTC days; a promote claim that only holds on
    one of them is a coin flip, not an edge. ``equity_usd`` is already the fee-on
    mark (cash + inventory MTM) so a session contribution is its endpoint delta.
    """
    out: dict[str, dict] = {}
    if path_df is None or not len(path_df) or "ts_ms" not in path_df.columns:
        return out
    df = path_df.sort_values("ts_ms")
    day = pd.to_datetime(df["ts_ms"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    fills_day = None
    if fill_df is not None and len(fill_df) and "ts_ms" in fill_df.columns:
        fills_day = pd.to_datetime(
            fill_df["ts_ms"], unit="ms", utc=True
        ).dt.strftime("%Y-%m-%d")
        mo = signed_fill_markouts_usd(fill_df, books, MARKOUT_HORIZONS_S)

    for d in sorted(day.unique()):
        seg = df.loc[day == d, "equity_usd"].to_numpy(dtype=float)
        if not len(seg):
            continue
        # Contribution = end - start of the session segment.
        contrib = float(seg[-1] - seg[0]) if len(seg) > 1 else 0.0
        peak = np.maximum.accumulate(seg)
        rec: dict = {
            "fee_on_equity_usd": contrib,
            "max_drawdown_usd": float(np.max(peak - seg)),
            "n_path_points": int(len(seg)),
        }
        if fills_day is not None:
            mask = (fills_day == d).to_numpy()
            rec["n_fills"] = int(mask.sum())
            m5 = np.asarray(mo.get(5.0, []), dtype=float)
            # signed_fill_markouts_usd preserves fill row order.
            if len(m5) == len(mask):
                sel = m5[mask]
                rec["signed_markout_5s_usd"] = (
                    float(np.mean(sel)) if len(sel) else float("nan")
                )
            else:
                rec["signed_markout_5s_usd"] = float("nan")
        else:
            rec["n_fills"] = 0
            rec["signed_markout_5s_usd"] = float("nan")
        out[str(d)] = rec
    return out


def run_arm(
    arm: Arm,
    books: pd.DataFrame,
    trades: pd.DataFrame,
    signals: list,
    *,
    bn_ts: np.ndarray | None = None,
    bn_mid: np.ndarray | None = None,
    gate_signals: list | None = None,
    ridge_models: dict[str, _RIDGE.RidgeSignalModel] | None = None,
    feature_ts_ms: np.ndarray | None = None,
    feature_matrix: np.ndarray | None = None,
    feature_names: tuple[str, ...] | list[str] | None = None,
    return_frames: bool = False,
) -> dict:
    t0 = time.time()
    _set_arm_env(arm)
    clip_scale = float(arm.clip_scale) if arm.clip_scale is not None else 1.0
    if not math.isfinite(clip_scale) or clip_scale < 0.0:
        clip_scale = 0.0
    soft_base, hard = _LS._scaled_bands(AS_EQUITY)  # hard caps unchanged
    hard = float(hard) * max(0.0, float(arm.hard_scale))
    soft = float(soft_base) * clip_scale
    equity_quote = float(AS_EQUITY) * clip_scale
    tilt_frac_eff = (
        float(arm.tilt_frac) if arm.tilt_frac is not None else float(CARRY_TILT_FRAC)
    )
    names = sorted(set(books["instrument"].unique()) | set(trades["instrument"].unique()))
    n_inst = max(1, len(names))
    fees = FeeSchedule()
    maker_rate = float(fees.maker_rate)
    fee_floor_bps = float(fees.min_half_spread_bps)
    carry_cfg = CarryTargetConfig.from_env()

    base_layers = AS_LAYERS if arm.quote_model == "as" else 1
    impact = (
        float(arm.mkt_impact_bps) * BP if arm.mkt_impact_bps is not None else MKT_IMPACT
    )
    cfg_kw: dict = {}
    if arm.layer_step_bps is not None:
        cfg_kw["layer_step_bps"] = float(arm.layer_step_bps)
    if arm.size_growth is not None:
        cfg_kw["size_growth"] = float(arm.size_growth)
    if arm.pct_qty_base_bps is not None:
        cfg_kw["pct_qty_base"] = float(arm.pct_qty_base_bps) * BP
    cfg = EngineConfig(
        max_net_delta_btc=hard,
        max_position_btc=0.0,
        max_layers=int(arm.max_layers) if arm.max_layers is not None else base_layers,
        fees=fees,
        mkt_impact=fees.effective_half_spread(impact),
        quote_model=arm.quote_model,
        book_join_buffer_bps=JOIN_BUFFER_BPS,
        min_order_size=float(MIN_ORDER_USD),
        contract_size=float(CONTRACT_SIZE),
        **cfg_kw,
    )
    eng = MarketMakerEngine(cfg)
    metas = {
        n: InstrumentMeta(
            instrument_name=n,
            tick_size=_tick_for(n),
            contract_size=CONTRACT_SIZE,
        )
        for n in names
    }
    eng.ensure_symbols(names)

    events = _build_events(books, trades)
    pos = {n: 0.0 for n in names}
    cash = 0.0
    fees_paid = 0.0
    last_quote_ts = {n: -(10**18) for n in names}
    q_bids: dict[str, list] = {n: [] for n in names}
    q_asks: dict[str, list] = {n: [] for n in names}
    last_mid = {
        n: float(books.loc[books["instrument"] == n, "mid"].iloc[0]) for n in names
    }
    fills: list[dict] = []
    path: list[dict] = []
    n_quote = 0
    n_hard = 0
    n_in_band = 0
    n_band_obs = 0
    cum_fills = 0
    last_eq = -(10**18)
    max_abs_err = 0.0
    sum_abs_err = 0.0
    n_err = 0
    last_target = 0.0
    last_score = 0.0
    n_bn_used = 0
    n_fair_updates = 0
    n_regime_gate = 0

    mo_tr = (
        MoAlphaTracker(replace(MoAlphaConfig.from_env(), enabled=True))
        if arm.mo_alpha
        else None
    )
    recent_prints: list[dict] = []
    print_seq = 0
    recent_mids: list[tuple[float, float]] = []

    has_bn = bn_ts is not None and bn_mid is not None and len(bn_ts) > 0
    fair_states: dict[str, FairMidState] = {}
    if arm.fair_mid:
        # ``_set_arm_env`` already wrote the frozen sim defaults (BN_ALPHA /
        # ETA_BPS / FAIR_INV_*), so from_env reproduces them exactly while
        # letting sweep ``env_overrides`` move a single knob.
        fair_cfg = replace(FairMidConfig.from_env(), enabled=True)
        fair_states = {
            n: FairMidState(
                fair_cfg,
                mo_config=MoAlphaConfig(enabled=True, kappa=1.0, eta_pos=1.0, eta_neg=1.0),
            )
            for n in names
        }

    ridge_model = None
    if arm.ridge_fair or arm.ridge_signal:
        key = arm.ridge_model_key or "ridge_all"
        if ridge_models and key in ridge_models:
            ridge_model = ridge_models[key]
        elif ridge_models and len(ridge_models) == 1:
            ridge_model = next(iter(ridge_models.values()))
        else:
            raise ValueError(
                f"arm {arm.name!r} needs ridge model key {key!r} in ridge_models"
            )
        if arm.ridge_cap_bps is not None:
            ridge_model = replace(ridge_model, cap_bps=float(arm.ridge_cap_bps))
    consumer_cfg = arm.consumer
    consumer_diag = _SC.ConsumerDiagnostics() if consumer_cfg is not None else None
    consumer_qstar = bool(consumer_cfg is not None and consumer_cfg.qstar)
    # Bands centre on a non-zero target for both the carry overlay and the q*
    # consumer, so equity-path accounting must follow either one.
    target_active = bool(arm.carry or consumer_qstar)
    n_ridge_updates = 0
    last_ridge_pred = 0.0
    ridge_pred_abs: list[float] = []
    ridge_pred_ticks: list[float] = []
    l0_bid_sum = 0.0
    l0_ask_sum = 0.0
    n_l0_quotes = 0
    n_l0_moved_ge_1tick_vs_bbo = 0
    reason_counts: dict[str, int] = {}
    # Quote cycles the engine refused outright. Tracked as its own counter (not
    # derived from ``reason_counts``, which is truncated to the top keys) so the
    # baseline sanity gate can detect wholesale quote suppression.
    n_noquote = 0

    def net_delta() -> float:
        return float(sum(pos.values()))

    def mark_equity() -> float:
        return cash + sum(pos[n] * last_mid[n] for n in names)

    for ev in events:
        ts, kind, name = ev[0], ev[1], ev[2]
        if name not in metas:
            continue
        ts_s = ts / 1000.0

        if kind == 0:
            bid, ask, mid = ev[3], ev[4], ev[5]
            bid_sz = float(ev[6]) if len(ev) > 6 else 0.0
            ask_sz = float(ev[7]) if len(ev) > 7 else 0.0
            last_mid[name] = mid
            recent_mids.append((ts_s, mid))
            cutoff_m = ts_s - 30.0
            while recent_mids and float(recent_mids[0][0]) < cutoff_m:
                recent_mids.pop(0)
            if ts - last_quote_ts[name] < REQUOTE_MS:
                if ts - last_eq >= EQUITY_STRIDE_MS or not path:
                    last_eq = ts
                    net = net_delta()
                    tgt = last_target if target_active else 0.0
                    err = net - tgt
                    path.append(
                        {
                            "ts_ms": ts,
                            "equity_usd": mark_equity(),
                            "cash_usd": float(cash),
                            "fees_paid_usd": float(fees_paid),
                            "portfolio_net_delta": net,
                            "target_delta": tgt,
                            "error_delta": err,
                            "n_fills": cum_fills,
                            "n_quote_attempts": n_quote,
                            "n_hard_fuse": n_hard,
                        }
                    )
                continue

            n_quote += 1
            now = datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
            eng.update_vol_from_mids(
                spot=float(last_mid.get(VOL_SPOT_NAME, mid)),
                mids={n: last_mid[n] for n in names},
                now=now,
            )
            net = net_delta()

            # Frozen-signal evaluation. Computed before the target/band block so
            # the q* consumer can re-centre the bands on this cycle's forecast.
            # No retrain: `ridge_model` is the frozen artifact.
            have_pred = False
            sig_z = 0.0
            if ridge_model is not None:
                feat = None
                if feature_ts_ms is not None and feature_matrix is not None:
                    feat = _RIDGE.asof_feature_row(feature_ts_ms, feature_matrix, ts)
                if feat is not None:
                    # Multi-variant packs share one panel matrix with a union
                    # column order; map by name so subset models select their own.
                    if feature_names is not None and len(feature_names) == len(feat):
                        feat = {
                            str(fn): float(v)
                            for fn, v in zip(feature_names, feat, strict=True)
                        }
                    last_ridge_pred = ridge_model.predict_bps(feat, apply_cap=True)
                    have_pred = True
                    n_ridge_updates += 1
                    ridge_pred_abs.append(abs(float(last_ridge_pred)))
                    if mid > 0.0 and TICK_SIZE > 0.0:
                        shift_ticks = abs(mid * float(last_ridge_pred) * BP) / TICK_SIZE
                        ridge_pred_ticks.append(float(shift_ticks))
                    if consumer_cfg is not None:
                        sig_z = _SC.signal_z(last_ridge_pred, consumer_cfg)

            carry_tgt = None
            carry_sc = None
            if consumer_qstar:
                # Prediction sets the inventory target (band centre) instead of
                # the mid — survives the join_as L0 BBO overwrite.
                last_target = _SC.qstar_target_btc(sig_z, soft, consumer_cfg)
                last_score = float(sig_z)
                carry_tgt = last_target
                carry_sc = last_score
            if arm.carry and signals:
                sig = signal_at(signals, ts)
                if sig is not None:
                    last_score = float(sig.score)
                    gate_prem = float(sig.premium_pp)
                    if gate_signals:
                        gsig = signal_at(gate_signals, ts)
                        if gsig is not None:
                            gate_prem = float(gsig.premium_pp)
                    if arm.regime_gate and regime_gate_blocks_tilt(gate_prem):
                        last_target = 0.0
                        last_score = 0.0
                        n_regime_gate += 1
                    else:
                        last_target = target_net_delta(
                            sig.score,
                            equity_btc=AS_EQUITY,
                            tilt_frac=tilt_frac_eff,
                            kappa=CARRY_KAPPA,
                            sign=arm.carry_sign,
                        )
                    carry_tgt = last_target
                    carry_sc = last_score
            tgt = last_target if target_active else 0.0
            err = net - tgt
            max_abs_err = max(max_abs_err, abs(err))
            sum_abs_err += abs(err)
            n_err += 1
            n_band_obs += 1
            if abs(err) <= soft + 1e-15:
                n_in_band += 1

            cutoff = ts_s - 30.0
            while recent_prints and float(recent_prints[0]["ts"]) < cutoff:
                recent_prints.pop(0)

            fair_px = None
            if arm.fair_mid and name in fair_states:
                bn = None
                if has_bn:
                    bn = asof_mid(ts, bn_ts, bn_mid)  # type: ignore[arg-type]
                    if bn is not None:
                        n_bn_used += 1
                sigma = float(eng.vols.get("btc", eng.vols.get(name, cfg.vol_prior)))
                q_inv = AS_INVENTORY.combined_inventory_q(
                    pos[name], net, AS_EQUITY, soft
                )
                fair_px = fair_states[name].update(
                    mid=mid,
                    bid=bid,
                    ask=ask,
                    bid_sz=bid_sz if bid_sz > 0 else None,
                    ask_sz=ask_sz if ask_sz > 0 else None,
                    bn_mid=bn,
                    inv_q=q_inv,
                    sigma=sigma,
                    ts_ms=ts,
                    now_s=ts_s,
                )
                n_fair_updates += 1

            # Ridge artifact fair-mid override (takes precedence over fair_full).
            # Track F arms deliberately do NOT take this path: under join_as the
            # L0 overwrite makes it mute (RIDGE_VISIBILITY.md), which is the whole
            # reason the consumer channels exist.
            if arm.ridge_fair and have_pred:
                fair_px = _RIDGE.fair_mid_from_prediction_bps(mid, last_ridge_pred)

            tox_prints = None
            tox_mids = None
            if arm.mo_alpha or arm.toxicity:
                tox_prints = (
                    prints_from_dicts(recent_prints)
                    if arm.toxicity
                    else list(recent_prints)
                )
            if arm.toxicity:
                tox_mids = [MidSample(ts=float(t), mid=float(m)) for t, m in recent_mids]
            kw = dict(
                bid=bid,
                ask=ask,
                spot=mid,
                equity_btc=equity_quote,
                position_size=pos[name],
                n_instruments=n_inst,
                portfolio_net_delta_btc=net,
                now=now,
                recent_prints=tox_prints,
                recent_mids=tox_mids,
                bid_sz=bid_sz if bid_sz > 0 else None,
                ask_sz=ask_sz if ask_sz > 0 else None,
                ts_ms=ts,
            )
            if target_active and carry_tgt is not None:
                kw["carry_target_btc"] = carry_tgt
                kw["carry_score"] = carry_sc
            if fair_px is not None and float(fair_px) > 0.0:
                kw["fair_mid_px"] = float(fair_px)
            intent = eng.compute_quotes(metas[name], **kw)
            last_quote_ts[name] = ts
            # Why did a cycle produce no quotes? Without this, a suppressed book
            # looks identical to a signal that simply never fired.
            _r = str(getattr(intent, "reason", "") or "none")
            _suppressed = bool(
                intent.no_trade or intent.cancel_all or intent.flatten_required
            )
            if _suppressed:
                _r = f"NOQUOTE:{_r}"
                n_noquote += 1
            reason_counts[_r] = reason_counts.get(_r, 0) + 1
            if intent.flatten_required or intent.reason == "max_net_delta":
                n_hard += 1

            if intent.no_trade or intent.cancel_all or intent.flatten_required:
                q_bids[name] = []
                q_asks[name] = []
            else:
                q_bids[name] = [
                    (ly.layer, float(ly.price), float(ly.amount), bool(ly.reduce_only))
                    for ly in intent.bids
                ]
                q_asks[name] = [
                    (ly.layer, float(ly.price), float(ly.amount), bool(ly.reduce_only))
                    for ly in intent.asks
                ]
                # Join-compatible consumption happens here, AFTER the engine's
                # join_as L0 BBO overwrite — the only point where a size, price
                # pad or side suppression survives to the tape.
                if (
                    consumer_cfg is not None
                    and consumer_cfg.any_enabled
                    and have_pred
                ):
                    q_bids[name], q_asks[name] = _SC.apply_join_consumer(
                        q_bids[name],
                        q_asks[name],
                        prediction_bps=last_ridge_pred,
                        cfg=consumer_cfg,
                        tick=TICK_SIZE,
                        diag=consumer_diag,
                    )
                # Fingerprint the quotes that actually reach the tape (post
                # consumer), so a pad/gate arm cannot look mute when it is not.
                out_b = q_bids[name]
                out_a = q_asks[name]
                if out_b or out_a:
                    n_l0_quotes += 1
                    b0 = float(out_b[0][1]) if out_b else 0.0
                    a0 = float(out_a[0][1]) if out_a else 0.0
                    l0_bid_sum += b0
                    l0_ask_sum += a0
                    # Distance from raw BBO join (tick-rounded): measures whether
                    # fair/reservation actually moved L0 off the join path.
                    try:
                        from deribit_mm.strategy.engine import (
                            _join_bbo_ask,
                            _join_bbo_bid,
                        )

                        fee_bps = float(getattr(intent, "fee_floor_bps", 0.0) or 0.0)
                        jb = _join_bbo_bid(
                            mid=float(mid),
                            best_bid=float(bid),
                            best_ask=float(ask),
                            fee_floor_bps=fee_bps,
                            tick=float(TICK_SIZE),
                        )
                        ja = _join_bbo_ask(
                            mid=float(mid),
                            best_bid=float(bid),
                            best_ask=float(ask),
                            fee_floor_bps=fee_bps,
                            tick=float(TICK_SIZE),
                        )
                        moved = False
                        if out_b and abs(b0 - jb) >= 0.5 * TICK_SIZE:
                            moved = True
                        if out_a and abs(a0 - ja) >= 0.5 * TICK_SIZE:
                            moved = True
                        if moved:
                            n_l0_moved_ge_1tick_vs_bbo += 1
                    except Exception:
                        pass

            if ts - last_eq >= EQUITY_STRIDE_MS or not path:
                last_eq = ts
                path.append(
                    {
                        "ts_ms": ts,
                        "equity_usd": mark_equity(),
                        "cash_usd": float(cash),
                        "fees_paid_usd": float(fees_paid),
                        "portfolio_net_delta": net_delta(),
                        "target_delta": tgt,
                        "error_delta": err,
                        "n_fills": cum_fills,
                        "n_quote_attempts": n_quote,
                        "n_hard_fuse": n_hard,
                    }
                )
        else:
            _, _, _, px, sz, side = ev
            if arm.mo_alpha or arm.toxicity:
                print_seq += 1
                recent_prints.append(
                    {
                        "ts": ts_s,
                        "side": side,
                        "price": px,
                        "size": float(sz),
                        "trade_id": f"{name}:{ts}:{print_seq}",
                        "weight": 1.0,
                    }
                )
                if mo_tr is not None:
                    mo_tr.push_aggressor(ts_s, side=side)
            if name in fair_states:
                fair_states[name].push_trade(ts_s, side)
            slack = _slack_ticks(last_mid[name])
            if side == "buy" and q_asks[name]:
                rem = float(sz)
                new_asks: list = []
                for layer_i, qpx, qamt, ro in sorted(q_asks[name], key=lambda x: x[1]):
                    if rem <= 1e-12:
                        new_asks.append((layer_i, qpx, qamt, ro))
                        continue
                    if not aggressor_hits_quote(
                        trade_side=side,
                        trade_px=px,
                        quote_px=qpx,
                        tick=TICK_SIZE,
                        slack_ticks=slack,
                    ):
                        new_asks.append((layer_i, qpx, qamt, ro))
                        continue
                    fill_usd = min(rem, qamt)
                    btc = fill_usd / qpx
                    if ro and btc > abs(pos[name]) + 1e-12 and pos[name] > 0:
                        btc = abs(pos[name])
                        fill_usd = btc * qpx
                    fee = fill_usd * maker_rate
                    pos[name] -= btc
                    cash += fill_usd - fee
                    fees_paid += fee
                    rem -= fill_usd
                    cum_fills += 1
                    fills.append(
                        {
                            "ts_ms": ts,
                            "instrument": name,
                            "side": "sell",
                            "price": qpx,
                            "size_usd": fill_usd,
                            "size_btc": btc,
                            "fee_usd": fee,
                            "layer": int(layer_i),
                            "reduce_only": ro,
                            "portfolio_net_delta": net_delta(),
                            "mid": last_mid[name],
                        }
                    )
                    left = qamt - fill_usd
                    if left > 1e-9:
                        new_asks.append((layer_i, qpx, left, ro))
                q_asks[name] = new_asks
            elif side == "sell" and q_bids[name]:
                rem = float(sz)
                new_bids: list = []
                for layer_i, qpx, qamt, ro in sorted(q_bids[name], key=lambda x: -x[1]):
                    if rem <= 1e-12:
                        new_bids.append((layer_i, qpx, qamt, ro))
                        continue
                    if not aggressor_hits_quote(
                        trade_side=side,
                        trade_px=px,
                        quote_px=qpx,
                        tick=TICK_SIZE,
                        slack_ticks=slack,
                    ):
                        new_bids.append((layer_i, qpx, qamt, ro))
                        continue
                    fill_usd = min(rem, qamt)
                    btc = fill_usd / qpx
                    if ro and btc > abs(pos[name]) + 1e-12 and pos[name] < 0:
                        btc = abs(pos[name])
                        fill_usd = btc * qpx
                    fee = fill_usd * maker_rate
                    pos[name] += btc
                    cash -= fill_usd + fee
                    fees_paid += fee
                    rem -= fill_usd
                    cum_fills += 1
                    fills.append(
                        {
                            "ts_ms": ts,
                            "instrument": name,
                            "side": "buy",
                            "price": qpx,
                            "size_usd": fill_usd,
                            "size_btc": btc,
                            "fee_usd": fee,
                            "layer": int(layer_i),
                            "reduce_only": ro,
                            "portfolio_net_delta": net_delta(),
                            "mid": last_mid[name],
                        }
                    )
                    left = qamt - fill_usd
                    if left > 1e-9:
                        new_bids.append((layer_i, qpx, left, ro))
                q_bids[name] = new_bids

    path_df = pd.DataFrame(path)
    fill_df = pd.DataFrame(fills) if fills else pd.DataFrame()
    summ = {
        "status": "ok",
        "arm": arm.name,
        "notes": arm.notes,
        "n_fills": len(fills),
        "final_pnl_usd": mark_equity(),
        "fees_paid_usd": float(fees_paid),
        "final_net_delta": net_delta(),
        "n_quote_attempts": n_quote,
        "n_hard_fuse": n_hard,
        "hard_fuse_rate": (n_hard / n_quote) if n_quote else 0.0,
        "fee_floor_bps": fee_floor_bps,
        "time_in_band": (n_in_band / n_band_obs) if n_band_obs else float("nan"),
        "max_abs_err_vs_target": float(max_abs_err),
        "mean_abs_err_vs_target": (sum_abs_err / n_err) if n_err else float("nan"),
        "final_target": float(last_target) if target_active else 0.0,
        "final_score": float(last_score) if target_active else 0.0,
        "n_bn_used": int(n_bn_used),
        "n_fair_updates": int(n_fair_updates),
        "n_ridge_updates": int(n_ridge_updates),
        "last_ridge_pred_bps": (
            float(last_ridge_pred) if (arm.ridge_fair or arm.ridge_signal) else None
        ),
        "ridge_cap_bps": (
            float(arm.ridge_cap_bps)
            if arm.ridge_cap_bps is not None
            else (float(ridge_model.cap_bps) if ridge_model is not None else None)
        ),
        "l0_bid_sum": float(l0_bid_sum),
        "l0_ask_sum": float(l0_ask_sum),
        "n_l0_quotes": int(n_l0_quotes),
        "frac_l0_moved_vs_bbo": (
            (n_l0_moved_ge_1tick_vs_bbo / n_l0_quotes) if n_l0_quotes else 0.0
        ),
        "n_regime_gate": int(n_regime_gate),
        "n_noquote_cycles": int(n_noquote),
        "noquote_frac": (n_noquote / n_quote) if n_quote else float("nan"),
        "reason_counts": dict(
            sorted(reason_counts.items(), key=lambda kv: -kv[1])[:12]
        ),
        "final_cash_usd": float(cash),
        "inventory_mtm_usd": float(sum(pos[n] * last_mid[n] for n in names)),
    }
    if ridge_pred_abs:
        arr = np.asarray(ridge_pred_abs, dtype=float)
        summ["ridge_pred_abs_p50"] = float(np.percentile(arr, 50))
        summ["ridge_pred_abs_p90"] = float(np.percentile(arr, 90))
        summ["ridge_pred_abs_p99"] = float(np.percentile(arr, 99))
        summ["ridge_pred_abs_max"] = float(np.max(arr))
    if ridge_pred_ticks:
        tarr = np.asarray(ridge_pred_ticks, dtype=float)
        summ["ridge_pred_ticks_p50"] = float(np.percentile(tarr, 50))
        summ["ridge_pred_ticks_p90"] = float(np.percentile(tarr, 90))
        summ["ridge_pred_ticks_p99"] = float(np.percentile(tarr, 99))
        summ["frac_pred_ge_1_tick"] = float(np.mean(tarr >= 1.0))
        summ["frac_pred_ge_5_tick"] = float(np.mean(tarr >= 5.0))
    if "equity_usd" in path_df.columns:
        path_df = path_df.assign(pnl_usd=path_df["equity_usd"])
    met = _LS.compute_grid_metrics(
        path_df, fill_df, books, summ, horizons_s=MARKOUT_HORIZONS_S
    )
    met = decompose_conventional_pnl(
        path_df=path_df,
        fill_df=fill_df,
        books=books,
        summary=met,
        final_mids=last_mid,
        positions=pos,
    )
    eq = (
        path_df.sort_values("ts_ms")["equity_usd"].to_numpy(dtype=float)
        if len(path_df)
        else np.array([])
    )
    met["final_equity_usd"] = float(eq[-1]) if len(eq) else float(summ["final_pnl_usd"])
    if len(eq):
        peak = np.maximum.accumulate(eq)
        met["max_drawdown_usd"] = float(np.max(peak - eq))
    else:
        met["max_drawdown_usd"] = 0.0
    met["max_abs_net_delta"] = (
        float(path_df["portfolio_net_delta"].abs().max()) if len(path_df) else 0.0
    )
    met["sessions"] = session_report(path_df, fill_df, books)
    if consumer_diag is not None:
        met.update(consumer_diag.as_dict())
        met["consumer_channels"] = list(consumer_cfg.channels) if consumer_cfg else []
        met["consumer_config"] = {
            "scale_bps": consumer_cfg.scale_bps,
            "sign": consumer_cfg.sign,
            "size_gain": consumer_cfg.size_gain,
            "qstar_frac": consumer_cfg.qstar_frac,
            "pad_z_floor": consumer_cfg.pad_z_floor,
            "pad_max_ticks": consumer_cfg.pad_max_ticks,
            "gate_bps": consumer_cfg.gate_bps,
            "protect_reduce_only": consumer_cfg.protect_reduce_only,
        }
    curve = []
    if len(path_df):
        df = path_df.sort_values("ts_ms").drop_duplicates("ts_ms", keep="last")
        if len(df) > 600:
            idx = np.linspace(0, len(df) - 1, 600).astype(int)
            df = df.iloc[idx]
        for r in df.itertuples(index=False):
            curve.append(
                {
                    "ts_ms": int(r.ts_ms),
                    "equity_usd": float(r.equity_usd),
                    "net_delta": float(r.portfolio_net_delta),
                    "target_delta": float(getattr(r, "target_delta", 0.0) or 0.0),
                    "error_delta": float(getattr(r, "error_delta", 0.0) or 0.0),
                    "n_fills": int(r.n_fills),
                    "fees_paid_usd": float(getattr(r, "fees_paid_usd", 0.0) or 0.0),
                }
            )
    met["equity_curve"] = curve
    met["runtime_s"] = round(time.time() - t0, 2)
    met["params"] = {
        "quote_model": arm.quote_model,
        "gamma": arm.gamma,
        "mo_alpha": arm.mo_alpha,
        "xs_delta": arm.xs_delta,
        "inv_withdraw": arm.inv_withdraw,
        "cont_phi": arm.cont_phi,
        "carry": arm.carry,
        "carry_sign": arm.carry_sign,
        "fair_mid": arm.fair_mid,
        "toxicity": arm.toxicity,
        "carry_horizon": arm.carry_horizon,
        "regime_gate": arm.regime_gate,
        "ridge_fair": arm.ridge_fair,
        "ridge_signal": arm.ridge_signal,
        "ridge_model_key": arm.ridge_model_key,
        "ridge_cap_bps": arm.ridge_cap_bps,
        "soft_btc": soft,
        "hard_btc": hard,
        "tilt_frac": tilt_frac_eff,
        "clip_scale": clip_scale,
        "kappa": CARRY_KAPPA,
        "bn_alpha": BN_ALPHA if arm.fair_mid else 0.0,
        "carry_cfg": {
            "tilt_frac": carry_cfg.tilt_frac,
            "kappa": carry_cfg.kappa,
            "z_cap": carry_cfg.z_cap,
            "horizon": carry_cfg.horizon,
            "regime_gate": carry_cfg.regime_gate,
        },
        "max_layers": int(cfg.max_layers),
        "layer_step_bps": float(cfg.layer_step_bps),
        "size_growth": float(cfg.size_growth),
        "pct_qty_base_bps": float(cfg.pct_qty_base) / BP,
        "mkt_impact_bps": float(cfg.mkt_impact) / BP,
        "hard_scale": float(arm.hard_scale),
        "env_overrides": dict(arm.env_overrides or {}),
    }
    if return_frames:
        met["_path_df"] = path_df
        met["_fill_df"] = fill_df
    print(
        f"  [{met['runtime_s']:.1f}s] {arm.name}: "
        f"fee_on={met.get('fee_on_equity_usd', met['final_equity_usd']):.4f} "
        f"fees={fees_paid:.4f} "
        f"inv_mtm={met.get('inventory_mtm_usd', float('nan')):.4f} "
        f"mo5={met.get('signed_markout_5s_usd', float('nan')):.6g} "
        f"fills={met['n_fills']} "
        f"max|net|={met['max_abs_net_delta']:.6g} "
        f"fuse={met.get('hard_fuse_rate', float('nan')):.4f}"
    )
    return met



def verdict_arm(arm: dict, refs: dict) -> tuple[str, str]:
    """PASS/FAIL/CONDITIONAL vs cartea / xs / cont-phi baselines."""
    name = arm["arm"]
    adj = float(arm.get("markout_adj_pnl_usd", float("nan")))
    fills = float(arm.get("n_fills", 0))
    max_net = float(arm.get("max_abs_net_delta", float("nan")))
    max_err = float(arm.get("max_abs_err_vs_target", float("nan")))
    tib = float(arm.get("time_in_band", float("nan")))
    fuse = float(arm.get("hard_fuse_rate", 0.0))
    car = refs["cartea_fixed"]
    xs = refs["xs_delta_hedge"]
    phi = refs.get("xs_cont_phi", xs)
    car_adj = float(car.get("markout_adj_pnl_usd", float("nan")))
    xs_adj = float(xs.get("markout_adj_pnl_usd", float("nan")))
    phi_adj = float(phi.get("markout_adj_pnl_usd", float("nan")))
    car_fills = float(car.get("n_fills", 1) or 1)
    xs_net = float(xs.get("max_abs_net_delta", float("nan")))

    if name == "cartea_fixed":
        return "REFERENCE", "quote-alpha baseline (fees ON)"
    if name == "xs_delta_hedge":
        return "REFERENCE", "flat-zero inventory baseline"
    if name == "xs_cont_phi":
        if math.isfinite(adj) and adj > xs_adj + 0.05:
            return "PASS", f"adj {adj:.4f} > xs {xs_adj:.4f}"
        if math.isfinite(adj) and adj >= xs_adj - 0.05:
            return "CONDITIONAL", f"adj≈xs ({adj:.4f} vs {xs_adj:.4f})"
        return "FAIL", f"adj {adj:.4f} < xs {xs_adj:.4f}"

    # carry arms
    reasons = []
    # Kill: adds risk without edge
    if math.isfinite(adj) and adj + 1e-9 < min(xs_adj, phi_adj) - 0.35:
        reasons.append(f"adj {adj:.4f} << xs/phi")
    if fills < 0.5 * car_fills:
        reasons.append("fills < 0.5× cartea")
    if math.isfinite(max_net) and math.isfinite(xs_net) and max_net > xs_net * 1.5 + 1e-12:
        reasons.append(f"max|net| {max_net:.6g} > 1.5× xs")
    if math.isfinite(tib) and tib < 0.40:
        reasons.append(f"time_in_band {tib:.2f} < 0.40")
    if fuse > float(xs.get("hard_fuse_rate", 0.0)) + 0.08:
        reasons.append("hard fuse rate up")

    better_than_xs = math.isfinite(adj) and adj >= xs_adj - 1e-9
    better_than_phi = math.isfinite(adj) and adj >= phi_adj - 0.05
    err_ok = (not math.isfinite(max_err)) or max_err <= hard_from_arm(arm) * 1.05

    if name == "carry_fade_mm":
        # Kill check: if fade beats signed, signed thesis is fragile
        signed = refs.get("carry_target_mm")
        if signed and math.isfinite(adj):
            s_adj = float(signed.get("markout_adj_pnl_usd", float("nan")))
            if math.isfinite(s_adj) and adj > s_adj + 0.15:
                return "FAIL", f"fade adj {adj:.4f} >> signed {s_adj:.4f} (tilt direction fragile)"
        if reasons:
            return "FAIL", "; ".join(reasons)
        return "CONDITIONAL", "fade control — not promote"

    if reasons:
        if better_than_xs and err_ok:
            return "CONDITIONAL", "; ".join(reasons) + " (still ≥ xs adj)"
        return "FAIL", "; ".join(reasons)

    if better_than_phi and better_than_xs and err_ok and (
        not math.isfinite(tib) or tib >= 0.55
    ):
        return "PASS", (
            f"adj={adj:.4f} ≥ phi={phi_adj:.4f}; tib={tib:.2f}; "
            f"max|err|={max_err:.6g}"
        )
    if better_than_xs:
        return "CONDITIONAL", (
            f"adj={adj:.4f} vs xs={xs_adj:.4f} phi={phi_adj:.4f}; tib={tib:.2f}"
        )
    return "FAIL", f"adj={adj:.4f} behind xs={xs_adj:.4f}"


def hard_from_arm(arm: dict) -> float:
    p = arm.get("params") or {}
    return float(p.get("hard_btc") or 0.0)


def write_md(payload: dict) -> None:
    arms = payload["arms"]
    by = {a["arm"]: a for a in arms}
    carry = by.get("carry_target_mm", {})
    formula = payload.get("target_formula", {})
    lines = [
        "# Carry-target MM (DVOL−RV → portfolio → MM execution)",
        "",
        f"**Run:** {payload.get('run_ts', '')}",
        "",
        "**LIVE untouched.** Futures-only. No options OE. Carry is vol premium, not arb.",
        "",
        "## Architecture",
        "",
        "1. **Carry / vol-premium signal** sets a **target portfolio** (net Δ tilt)",
        "2. **Market making** (join_as + Cartea + XS/RO + Cont-φ) **executes** toward target",
        "3. Soft/hard bands on **|net − target|** (variance around target, not flat zero)",
        "",
        "## Target mapping formula",
        "",
        "```",
        "premium_pp(t) = DVOL(t) − RV_24h(t)          # annualized vol pp",
        "z(t) = clip( (premium − μ_L) / σ_L , ±Z_cap) # L=48h lookback",
        "persist(t) = frac{ z>0 over last P minutes } # P=6h",
        "score(t) = z(t) * (w + (1−w)*persist(t))     # w=0.5",
        "Δ*(t) = sign * (tilt_frac * equity) * tanh(κ * score)",
        "error(t) = net(t) − Δ*(t)",
        "band = soft/hard on |error|; hedge side = sign(error)",
        "```",
        "",
        f"- Defaults: tilt_frac={formula.get('tilt_frac')}, κ={formula.get('kappa')}, "
        f"Z_cap={formula.get('z_cap')}, sign=+1 (rich IV → mild long)",
        "- Legs: target allocated to **perp** (dated help RO/XS close error)",
        "- Absolute fuse: `|net| ≥ |Δ*| + hard_dev`",
        "",
        "## Futures-only economic read",
        "",
        "- Positive carry (IV rich vs RV) → mild **long** futures tilt (vol-crush / risk-on hypothesis)",
        "- Negative carry → mild **short**",
        "- `carry_fade_mm` is the sign−1 control — if fade wins, kill the tilt direction",
        "- Later options path: same score → short/long vol tilt once CH options books exist",
        "",
        "## Sim freeze",
        "",
        f"- Window {payload.get('window_hours')}h holdout frac={payload.get('holdout_frac')}",
        f"- Equity={AS_EQUITY} BTC; fee floor slack ON; maker fees on equity",
        f"- Data: {payload.get('data_note', '')}",
        f"- Carry panel: {payload.get('carry_note', '')}",
        "",
        "## Verdict table (primary holdout)",
        "",
        "| arm | verdict | equity | markout-adj | fills | fees | max\\|net\\| | max\\|err\\| | time-in-band | notes |",
        "|-----|---------|-------:|------------:|------:|-----:|----------:|----------:|-------------:|-------|",
    ]
    for a in arms:
        lines.append(
            f"| `{a['arm']}` | **{a['verdict']}** | {a['final_equity_usd']:.4f} | "
            f"{float(a.get('markout_adj_pnl_usd', float('nan'))):.4f} | {a['n_fills']} | "
            f"{float(a.get('fees_paid_usd', 0)):.4f} | "
            f"{float(a.get('max_abs_net_delta', 0)):.6g} | "
            f"{float(a.get('max_abs_err_vs_target', 0)):.6g} | "
            f"{float(a.get('time_in_band', float('nan'))):.3f} | "
            f"{a.get('verdict_note', a.get('notes', ''))} |"
        )

    multi = payload.get("multi_window") or []
    if multi:
        lines += [
            "",
            f"## Multi-window ({payload.get('multi_window_hours')}h holdout)",
            "",
            "| arm | markout-adj | equity | fills | max|err| | tib | verdict |",
            "|-----|------------:|-------:|------:|---------:|----:|---------|",
        ]
        for a in multi:
            lines.append(
                f"| `{a['arm']}` | {float(a.get('markout_adj_pnl_usd', float('nan'))):.4f} | "
                f"{a['final_equity_usd']:.4f} | {a['n_fills']} | "
                f"{float(a.get('max_abs_err_vs_target', 0)):.6g} | "
                f"{float(a.get('time_in_band', float('nan'))):.3f} | **{a['verdict']}** |"
            )

    v = carry.get("verdict", "?")
    lines += [
        "",
        "## Promote rules (paper unit)",
        "",
        "- Holdout adj ≥ `xs_cont_phi` − 0.05 **and** ≥ `xs_delta_hedge`",
        "- time_in_band ≥ 0.55; max|err| ≤ ~hard_dev",
        "- fills ≥ 0.5× cartea; hard-fuse rate not materially worse than XS",
        "- Multi-window: no FAIL on secondary window",
        "- `carry_fade_mm` must **not** dominate signed tilt",
        "- LIVE_ORDERS=0 only; never flip LIVE from this doc",
        "",
        f"### Current: `{v}` — {carry.get('verdict_note', '')}",
        "",
    ]
    if v in ("PASS", "CONDITIONAL"):
        lines += [
            "## Paper unit (proposed)",
            "",
            "- `deribit-mm-paper-carry-target` — LIVE_ORDERS=0",
            "- Flags: QUOTE_MODEL=join_as, MO_ALPHA=1, XS_DELTA_HEDGE=1, "
            "INVENTORY_WITHDRAW=1, CONT_PHI=1, CARRY_TARGET=1, CARRY_SIGN=+1",
            "- Dual soak vs paper-cartea / paper-xs-delta / paper-xs-cont-phi",
            "",
        ]
    else:
        lines += [
            "## Paper unit",
            "",
            "- **Not promoted** — carry sizing failed kill criteria on this freeze.",
            "",
        ]

    lines += [
        "## Path to options carry",
        "",
        "1. Ingest option books into CH (`deribit_btc` / `deribit_opt`) ≥5 UTC days",
        "2. Extend target map: score → net Δ **and** target vol-tilt / short-gamma proxy",
        "3. Keep MM futures as delta execution; options OE only after signal-only PASS",
        "4. See `OPTIONS_ARB_SIGNAL_SCAN.md` — hard arb FAIL; IV−RV CONDITIONAL carry",
        "",
        "## Artifacts",
        "",
        f"- JSON: `{PATH_OUT.relative_to(REPO)}`",
        f"- Equity PNG: `{PNG_EQ.relative_to(REPO)}`",
        f"- Bands PNG: `{PNG_BAND.relative_to(REPO)}`",
        f"- Module: `quant/.../deribit_mm/strategy/carry_target.py`",
        f"- Runner: `research/run_carry_target_mm_sim.py`",
        f"- Notebook: `notebooks/carry_target_mm.ipynb`",
        "",
        "## Honesty",
        "",
        "- Queue slack is a research participation proxy, not LIVE routing.",
        "- Carry tilt is a hypothesis; fade control exists to kill fragile sign.",
        "- If carry only adds |net| without adj lift → FAIL regardless of narrative.",
        "- The freeze covers one vol regime. A PASS on positive premium says",
        "  nothing about the negative-premium/short-tilt quadrant; check the sign of",
        "  `premium_last` above before reading the live tilt as in-sample.",
        "- The live feed is public-API only and never reads this CH panel. Verify",
        "  live RV24 against public 1m closes (and a second venue) before calling a",
        "  premium sign flip a bug — see the live signal audit section.",
        "",
    ]
    MD_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_window(window_hours: float, label: str) -> tuple[list, dict, list, dict]:
    print(f"=== load {label} {window_hours}h ===")
    books, trades, dmeta = _LS.load_deribit(window_hours)
    _, _, books_h, trades_h = _LS._split_holdout(books, trades, HOLDOUT_FRAC)
    t0 = int(books_h["ts_ms"].iloc[0])
    t1 = int(books_h["ts_ms"].iloc[-1])
    signals, cmeta = load_carry_panel(t0, t1)
    print(
        f"DATA books={len(books_h)} trades={len(trades_h)} "
        f"carry_signals={cmeta.get('n_in_window')} "
        f"premium_last={cmeta.get('premium_last_pp')}"
    )
    results = []
    for arm in ARMS:
        print(f"-- {arm.name}")
        met = run_arm(arm, books_h, trades_h, signals)
        results.append(met)
    by = {r["arm"]: r for r in results}
    for r in results:
        v, note = verdict_arm(r, by)
        r["verdict"] = v
        r["verdict_note"] = note
    note = (
        f"books={len(books_h)} trades={len(trades_h)} "
        f"{datetime.fromtimestamp(t0/1000, tz=timezone.utc)} → "
        f"{datetime.fromtimestamp(t1/1000, tz=timezone.utc)}"
    )
    return results, dmeta, signals, {**cmeta, "data_note": note}


def main() -> int:
    print("=== Carry-target MM sim (LIVE untouched) ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    results, dmeta, signals, cmeta = _run_window(WINDOW_HOURS, "primary")
    multi_results = []
    multi_cmeta = {}
    try:
        multi_results, _, _, multi_cmeta = _run_window(WINDOW_HOURS_MULTI, "multi")
    except Exception as exc:
        print(f"multi-window skipped: {exc}")

    # plots
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    colors = {
        "cartea_fixed": "#8e44ad",
        "xs_delta_hedge": "#7f8c8d",
        "xs_cont_phi": "#2980b9",
        "carry_target_mm": "#27ae60",
        "carry_fade_mm": "#c0392b",
    }
    for r in results:
        curve = r.get("equity_curve") or []
        if not curve:
            continue
        xs = [(c["ts_ms"] - curve[0]["ts_ms"]) / 3600_000 for c in curve]
        ys = [c["equity_usd"] for c in curve]
        ax.plot(
            xs,
            ys,
            label=f"{r['arm']} ({r['verdict']})",
            color=colors.get(r["arm"]),
            lw=1.4,
        )
    ax.set_xlabel("hours (holdout)")
    ax.set_ylabel("equity USD (fees on)")
    ax.set_title("Carry-target MM vs baselines")
    ax.legend(loc="best", fontsize=7)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(PNG_EQ, dpi=120)
    plt.close(fig)

    # bands / target path for carry arm
    carry_r = next((r for r in results if r["arm"] == "carry_target_mm"), None)
    fig2, axes = plt.subplots(2, 1, figsize=(10.5, 6.0), sharex=True)
    if carry_r and carry_r.get("equity_curve"):
        curve = carry_r["equity_curve"]
        xs = [(c["ts_ms"] - curve[0]["ts_ms"]) / 3600_000 for c in curve]
        soft, hard = _LS._scaled_bands(AS_EQUITY)
        axes[0].plot(xs, [c["net_delta"] for c in curve], label="net", color="#2c3e50")
        axes[0].plot(xs, [c["target_delta"] for c in curve], label="target Δ*", color="#27ae60")
        axes[0].fill_between(
            xs,
            [c["target_delta"] - soft for c in curve],
            [c["target_delta"] + soft for c in curve],
            alpha=0.2,
            color="#27ae60",
            label="soft band",
        )
        axes[0].fill_between(
            xs,
            [c["target_delta"] - hard for c in curve],
            [c["target_delta"] + hard for c in curve],
            alpha=0.08,
            color="#c0392b",
            label="hard band",
        )
        axes[0].set_ylabel("BTC Δ")
        axes[0].legend(fontsize=7, loc="best")
        axes[0].set_title("Carry target + variance bands")
        axes[0].grid(True, alpha=0.25)
        axes[1].plot(xs, [c["error_delta"] for c in curve], color="#8e44ad", label="error")
        axes[1].axhline(soft, color="#27ae60", ls="--", lw=0.8)
        axes[1].axhline(-soft, color="#27ae60", ls="--", lw=0.8)
        axes[1].axhline(hard, color="#c0392b", ls=":", lw=0.8)
        axes[1].axhline(-hard, color="#c0392b", ls=":", lw=0.8)
        axes[1].set_xlabel("hours (holdout)")
        axes[1].set_ylabel("error = net − target")
        axes[1].grid(True, alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(PNG_BAND, dpi=120)
    plt.close(fig2)

    run_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    payload = {
        "run_ts": run_ts,
        "window_hours": WINDOW_HOURS,
        "multi_window_hours": WINDOW_HOURS_MULTI,
        "holdout_frac": HOLDOUT_FRAC,
        "data_note": cmeta.get("data_note", ""),
        "carry_note": (
            f"n_in_window={cmeta.get('n_in_window')} "
            f"premium_last={cmeta.get('premium_last_pp')} "
            f"dvol={cmeta.get('dvol_last')} rv24={cmeta.get('rv_last')}"
        ),
        "carry_panel": cmeta,
        "target_formula": {
            "tilt_frac": CARRY_TILT_FRAC,
            "kappa": CARRY_KAPPA,
            "z_cap": CARRY_Z_CAP,
            "rv_window_min": RV_WINDOW_MIN,
            "z_lookback_min": Z_LOOKBACK_MIN,
            "persist_lookback_min": PERSIST_LOOKBACK_MIN,
            "sign_default": 1.0,
            "leg_mode": "perp",
        },
        "arms": [
            {k: v for k, v in r.items() if k != "equity_curve"} | {
                "equity_curve_n": len(r.get("equity_curve") or [])
            }
            for r in results
        ],
        "multi_window": [
            {k: v for k, v in r.items() if k != "equity_curve"}
            for r in multi_results
        ],
        "paths": {
            "summary_json": str(PATH_OUT),
            "equity_png": str(PNG_EQ),
            "bands_png": str(PNG_BAND),
            "markdown": str(MD_OUT),
            "module": str(QUANT_STRATEGIES / "deribit_mm/strategy/carry_target.py"),
        },
    }
    # attach curves separately for notebook (lighter main arms already without full curve in json — keep curves)
    payload["arms_full"] = results
    PATH_OUT.write_text(json.dumps(payload, default=str, indent=2), encoding="utf-8")
    write_md(payload)
    print(f"Wrote {PATH_OUT}")
    print(f"Wrote {MD_OUT}")
    carry = next(r for r in results if r["arm"] == "carry_target_mm")
    print(f"VERDICT carry_target_mm={carry['verdict']} — {carry['verdict_note']}")
    return 0


def _load_xs_cont_phi_ref() -> float:
    """Markout-adj from thin carry bakeoff (xs_cont_phi reference bar)."""
    if not XS_CONT_PHI_REF_JSON.exists():
        return float("nan")
    try:
        payload = json.loads(XS_CONT_PHI_REF_JSON.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return float("nan")
    for a in payload.get("arms") or []:
        if a.get("arm") == "xs_cont_phi":
            return float(a.get("markout_adj_pnl_usd", float("nan")))
    return float("nan")


def verdict_fair_tox(arm: dict, refs: dict, *, xs_cont_phi_ref: float) -> tuple[str, str]:
    """PASS/FAIL for carry-on-fair stack vs fair_tox + thin xs_cont_phi bar."""
    name = arm["arm"]
    adj = float(arm.get("markout_adj_pnl_usd", float("nan")))
    fair = refs.get("fair_tox") or {}
    fair_adj = float(fair.get("markout_adj_pnl_usd", float("nan")))

    if name == "fair_tox":
        return "REFERENCE", "fair_full+tox baseline (carry off)"

    if name == "carry_fade_on_fair_tox":
        signed = refs.get("carry_on_fair_tox")
        if signed and math.isfinite(adj):
            s_adj = float(signed.get("markout_adj_pnl_usd", float("nan")))
            if math.isfinite(s_adj) and adj > s_adj + 0.15:
                return "FAIL", f"fade adj {adj:.4f} >> signed {s_adj:.4f}"
        return "CONDITIONAL", "fade control — not promote"

    # carry_on_fair_tox
    reasons = []
    beats_fair = math.isfinite(adj) and math.isfinite(fair_adj) and adj >= fair_adj - 1e-9
    beats_phi = math.isfinite(adj) and math.isfinite(xs_cont_phi_ref) and (
        adj >= xs_cont_phi_ref - 0.05
    )
    if not beats_fair:
        reasons.append(
            f"adj {adj:.4f} < fair_tox {fair_adj:.4f}"
            if math.isfinite(adj) and math.isfinite(fair_adj)
            else "missing fair_tox adj"
        )
    if not beats_phi:
        reasons.append(
            f"adj {adj:.4f} < xs_cont_phi_ref {xs_cont_phi_ref:.4f}−0.05"
            if math.isfinite(adj) and math.isfinite(xs_cont_phi_ref)
            else "missing xs_cont_phi ref"
        )
    if beats_fair and beats_phi:
        return "PASS", (
            f"adj={adj:.4f} ≥ fair_tox={fair_adj:.4f} and "
            f"≥ xs_cont_phi_ref={xs_cont_phi_ref:.4f}−0.05"
        )
    if beats_fair or beats_phi:
        return "CONDITIONAL", "; ".join(reasons)
    return "FAIL", "; ".join(reasons)


def write_md_fair(payload: dict) -> None:
    arms = payload["arms"]
    by = {a["arm"]: a for a in arms}
    carry = by.get("carry_on_fair_tox", {})
    fair = by.get("fair_tox", {})
    lines = [
        "# Carry on fair-mid + toxicity",
        "",
        f"**Run:** {payload.get('run_ts', '')}",
        "",
        "**LIVE untouched.** Paper/research only. Thin-carry PASS does **not** transfer automatically.",
        "",
        "## Stack",
        "",
        "- Mid: `fair_full` (micro + Binance blend α=0.5 + Cartea μ̂ ± inv skew)",
        "- Toxicity: `DERIBIT_MM_TOXICITY=1` widen/pause on recent prints",
        "- Base MM: join_as + Cartea MO-α + XS/RO + Cont-φ",
        "- Carry overlay: target Δ* from DVOL−RV30d score; RV24 regime gate (paper convention)",
        "",
        "## PASS rule",
        "",
        "- `carry_on_fair_tox` markout-adj ≥ `fair_tox` (same stack, carry off)",
        "- **and** ≥ thin-carry `xs_cont_phi` reference − 0.05",
        "- Fade-sign control must not dominate (optional arm)",
        "",
        "## Sim freeze",
        "",
        f"- Window {payload.get('window_hours')}h holdout frac={payload.get('holdout_frac')}",
        f"- Equity={AS_EQUITY} BTC; fee floor slack ON; maker fees on equity",
        f"- Data: {payload.get('data_note', '')}",
        f"- Carry panel: {payload.get('carry_note', '')}",
        f"- Thin `xs_cont_phi` ref adj: {payload.get('xs_cont_phi_ref_adj')}",
        "",
        "## Verdict table",
        "",
        "| arm | verdict | equity | markout-adj | fills | fees | max\\|net\\| | max\\|err\\| | tib | notes |",
        "|-----|---------|-------:|------------:|------:|-----:|----------:|----------:|----:|-------|",
    ]
    for a in arms:
        lines.append(
            f"| `{a['arm']}` | **{a['verdict']}** | {a['final_equity_usd']:.4f} | "
            f"{float(a.get('markout_adj_pnl_usd', float('nan'))):.4f} | {a['n_fills']} | "
            f"{float(a.get('fees_paid_usd', 0)):.4f} | "
            f"{float(a.get('max_abs_net_delta', 0)):.6g} | "
            f"{float(a.get('max_abs_err_vs_target', 0)):.6g} | "
            f"{float(a.get('time_in_band', float('nan'))):.3f} | "
            f"{a.get('verdict_note', a.get('notes', ''))} |"
        )

    v = carry.get("verdict", "?")
    lines += [
        "",
        f"### Current: `carry_on_fair_tox` = **{v}** — {carry.get('verdict_note', '')}",
        "",
        f"- `fair_tox` adj={float(fair.get('markout_adj_pnl_usd', float('nan'))):.4f} "
        f"(equity={float(fair.get('final_equity_usd', float('nan'))):.4f})",
        "",
        "## Honesty",
        "",
        "- Absolute MM equity on this stack is the fair/AS story; carry is an inventory overlay.",
        "- A PASS on thin join_as+XS carry is **not** a claim of absolute alpha here.",
        "- LIVE stays FAIR_MID=0 / TOXICITY=0 / CARRY off until soak + promote rules clear.",
        "",
        "## Artifacts",
        "",
        f"- JSON: `{PATH_FAIR_OUT.relative_to(REPO)}`",
        f"- Equity PNG: `{PNG_FAIR_EQ.relative_to(REPO)}`",
        f"- Runner: `research/run_carry_target_mm_sim.py --carry-on-fair`",
        "",
    ]
    MD_FAIR_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main_carry_on_fair() -> int:
    """Track B bakeoff: fair_tox vs carry_on_fair_tox on carry holdout tape."""
    print("=== Carry-on-fair + toxicity sim (LIVE untouched) ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Prefer books with BBO sizes for microprice (fair_full).
    try:
        import run_fair_mid_equity_sim as _FM

        books, trades, dmeta = _FM.load_deribit_with_sizes(WINDOW_HOURS)
        print(
            f"books(with sizes) size_coverage={dmeta.get('size_coverage')} "
            f"n={dmeta.get('books_total')}"
        )
    except Exception as exc:
        print(f"size books unavailable ({exc}); falling back to BBO-only")
        books, trades, dmeta = _LS.load_deribit(WINDOW_HOURS)

    _, _, books_h, trades_h = _LS._split_holdout(books, trades, HOLDOUT_FRAC)
    t0 = int(books_h["ts_ms"].iloc[0])
    t1 = int(books_h["ts_ms"].iloc[-1])

    bn_df, bn_meta = _LS.load_binance_mids(dmeta["t0_ms"], dmeta["t1_ms"])
    print("binance:", bn_meta)
    bn_ts = bn_mid = None
    if len(bn_df) and "ts_ms" in bn_df.columns and "mid" in bn_df.columns:
        bn_ts = bn_df["ts_ms"].to_numpy(dtype=np.int64)
        bn_mid = bn_df["mid"].to_numpy(dtype=float)

    # Score tenor rv30d + RV24 gate panel (public if CH too shallow).
    gate_signals: list = []
    signals: list = []
    cmeta: dict = {}
    try:
        import run_carry_horizon_repass as _HR

        gate_signals, gate_meta = _HR.load_public_carry_panel(t0, t1, tenor="rv24")
        signals, cmeta = _HR.load_public_carry_panel(t0, t1, tenor="rv30d")
        cmeta = {
            **cmeta,
            "gate_panel": gate_meta,
            "score_tenor": "rv30d",
            "gate_tenor": "rv24",
            "source": "public",
        }
        print(
            f"public carry rv30d n={cmeta.get('n_in_window')} "
            f"prem={cmeta.get('premium_last_pp')} "
            f"gate_prem={gate_meta.get('gate_premium_last_pp')}"
        )
    except Exception as exc:
        print(f"public rv30d panel failed ({exc}); CH rv24 fallback")
        signals, cmeta = load_carry_panel(t0, t1)
        gate_signals = signals
        cmeta = {**cmeta, "score_tenor": "rv24", "gate_tenor": "rv24", "source": "ch"}

    if not signals:
        print("ERROR: empty carry panel")
        return 1

    xs_ref = _load_xs_cont_phi_ref()
    print(f"xs_cont_phi_ref_adj={xs_ref}")

    results = []
    for arm in FAIR_TOX_ARMS:
        print(f"-- {arm.name}")
        met = run_arm(
            arm,
            books_h,
            trades_h,
            signals,
            bn_ts=bn_ts,
            bn_mid=bn_mid,
            gate_signals=gate_signals,
        )
        results.append(met)

    by = {r["arm"]: r for r in results}
    for r in results:
        v, note = verdict_fair_tox(r, by, xs_cont_phi_ref=xs_ref)
        r["verdict"] = v
        r["verdict_note"] = note

    data_note = (
        f"books={len(books_h)} trades={len(trades_h)} "
        f"{datetime.fromtimestamp(t0/1000, tz=timezone.utc)} → "
        f"{datetime.fromtimestamp(t1/1000, tz=timezone.utc)}"
    )

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    colors = {"fair_tox": "#7f8c8d", "carry_on_fair_tox": "#27ae60"}
    for r in results:
        curve = r.get("equity_curve") or []
        if not curve:
            continue
        xs = [(c["ts_ms"] - curve[0]["ts_ms"]) / 3600_000 for c in curve]
        ys = [c["equity_usd"] for c in curve]
        ax.plot(
            xs,
            ys,
            label=f"{r['arm']} ({r['verdict']})",
            color=colors.get(r["arm"]),
            lw=1.5,
        )
    ax.set_xlabel("hours (holdout)")
    ax.set_ylabel("equity USD (fees on)")
    ax.set_title("Carry on fair-mid + toxicity")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(PNG_FAIR_EQ, dpi=120)
    plt.close(fig)

    run_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    payload = {
        "run_ts": run_ts,
        "window_hours": WINDOW_HOURS,
        "holdout_frac": HOLDOUT_FRAC,
        "data_note": data_note,
        "carry_note": (
            f"source={cmeta.get('source')} score={cmeta.get('score_tenor')} "
            f"gate={cmeta.get('gate_tenor')} n_in_window={cmeta.get('n_in_window')} "
            f"premium_last={cmeta.get('premium_last_pp')} "
            f"gate_premium_last={((cmeta.get('gate_panel') or {}).get('gate_premium_last_pp'))}"
        ),
        "carry_panel": cmeta,
        "binance": bn_meta,
        "xs_cont_phi_ref_adj": xs_ref,
        "xs_cont_phi_ref_path": str(XS_CONT_PHI_REF_JSON),
        "target_formula": {
            "tilt_frac": CARRY_TILT_FRAC,
            "kappa": CARRY_KAPPA,
            "z_cap": CARRY_Z_CAP,
            "sign_default": 1.0,
            "score_tenor": cmeta.get("score_tenor", "rv30d"),
            "regime_gate": "RV24",
            "fair_mid": "fair_full",
            "bn_alpha": BN_ALPHA,
            "toxicity": True,
        },
        "arms": [
            {k: v for k, v in r.items() if k != "equity_curve"}
            | {"equity_curve_n": len(r.get("equity_curve") or [])}
            for r in results
        ],
        "arms_full": results,
        "paths": {
            "summary_json": str(PATH_FAIR_OUT),
            "equity_png": str(PNG_FAIR_EQ),
            "markdown": str(MD_FAIR_OUT),
        },
    }
    PATH_FAIR_OUT.write_text(json.dumps(payload, default=str, indent=2), encoding="utf-8")
    write_md_fair(payload)
    print(f"Wrote {PATH_FAIR_OUT}")
    print(f"Wrote {MD_FAIR_OUT}")
    carry = by["carry_on_fair_tox"]
    print(f"VERDICT carry_on_fair_tox={carry['verdict']} — {carry['verdict_note']}")
    return 0




def load_ridge_models_for_arms(
    model_json: Path,
    arms: list[Arm] | None = None,
) -> dict[str, _RIDGE.RidgeSignalModel]:
    """Load every ``ridge_model_key`` referenced by arms from a model pack/flat JSON."""
    arms = arms or RIDGE_BAKEOFF_ARMS
    keys = sorted({a.ridge_model_key for a in arms if a.ridge_fair and a.ridge_model_key})
    out: dict[str, _RIDGE.RidgeSignalModel] = {}
    raw = json.loads(Path(model_json).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("models"), dict):
        for k in keys:
            out[k] = _RIDGE.load_ridge_model(model_json, variant=k)
    else:
        # Flat artifact: map all keys to the single selected model.
        m = _RIDGE.load_ridge_model(model_json)
        for k in keys:
            out[k] = m
    return out


def feature_matrix_from_panel(
    panel: pd.DataFrame,
    feature_order: tuple[str, ...] | list[str],
    *,
    ts_col: str = "feature_ts_ms",
) -> tuple[np.ndarray, np.ndarray]:
    """Build sorted as-of arrays from a causal panel DataFrame."""
    col = ts_col if ts_col in panel.columns else "ts_ms"
    df = panel.sort_values(col)
    ts = df[col].to_numpy(dtype=np.int64)
    missing = [c for c in feature_order if c not in df.columns]
    if missing:
        raise KeyError(f"panel missing feature columns: {missing[:8]}")
    x = df.loc[:, list(feature_order)].to_numpy(dtype=float)
    return ts, x


def write_arm_equity_curves_parquet(
    results: list[dict],
    path: Path = PATH_RIDGE_EQUITY_PARQUET,
) -> pd.DataFrame:
    """Persist fee-on equity curves for multi-strat allocator (sidecar parquet).

    Columns: arm, ts_ms, equity_usd, net_delta. JSON summary still strips the
    heavy curve from the thin ``arms`` list; this sidecar keeps the series.
    """
    rows: list[dict] = []
    for r in results:
        arm = str(r.get("arm", ""))
        for c in r.get("equity_curve") or []:
            rows.append(
                {
                    "arm": arm,
                    "ts_ms": int(c["ts_ms"]),
                    "equity_usd": float(c["equity_usd"]),
                    "net_delta": float(c.get("net_delta", float("nan"))),
                }
            )
    df = pd.DataFrame(rows, columns=["arm", "ts_ms", "equity_usd", "net_delta"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def main_ridge_bakeoff(argv: list[str] | None = None) -> int:
    """Wave 3 entry: frozen holdout multi-arm bakeoff with ridge fair-mid consumer.

    Does not train models. Requires ``--model-json`` (defaults to bakeoff artifact,
    falls back to research fixture only when explicitly passed).

    ``--currency ETH`` (or ``DERIBIT_SIM_DATABASE=deribit_eth``) loads the ETH
    7-name panel from ``deribit_eth`` with ``eth_venue`` sizing; BTC remains default.
    """
    import argparse

    ap = argparse.ArgumentParser(description="Ridge fair-mid strategy bakeoff (research)")
    ap.add_argument(
        "--model-json",
        type=Path,
        default=DEFAULT_RIDGE_MODEL,
        help="Path to model.json (flat or multi-variant pack)",
    )
    ap.add_argument(
        "--window-hours",
        type=float,
        default=WINDOW_HOURS,
        help="Tape window hours ending at latest CH data (holdout frac applied)",
    )
    ap.add_argument(
        "--arms",
        type=str,
        default="",
        help="Comma-separated arm name subset (default: all RIDGE_BAKEOFF_ARMS)",
    )
    ap.add_argument(
        "--feature-panel",
        type=Path,
        default=REPO / "research" / "out" / "causal_ridge_panel" / "panel.parquet",
        help="Causal feature panel parquet for as-of ridge features",
    )
    ap.add_argument(
        "--currency",
        type=str,
        default="",
        help="BTC (default) or ETH — ETH uses deribit_eth + eth_venue sizing",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Override artifact directory (ETH default: research/out/eth_fair_tox_bakeoff)",
    )
    args = ap.parse_args(argv)

    cur_arg = (args.currency or "").strip().upper() or None
    apply_sim_currency(cur_arg)
    print(
        f"=== Ridge signal strategy bakeoff (LIVE untouched) "
        f"currency={SIM_CURRENCY} db={_LS.SIM_DATABASE} ==="
    )
    if SIM_CURRENCY == "ETH":
        import eth_venue as _EV

        print(f"size feasibility: {_EV.size_feasibility_note()}")

    # Artifact paths (ETH bakeoff lands under eth_fair_tox_bakeoff/).
    out_dir = args.out_dir
    if out_dir is None and SIM_CURRENCY == "ETH":
        out_dir = OUT_DIR / "eth_fair_tox_bakeoff"
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path_out = out_dir / "summary.json"
        png_eq = out_dir / "equity.png"
        path_eq_parquet = out_dir / "arm_equity_curves.parquet"
    else:
        OUT_DIR.joinpath("ridge_signal_bakeoff").mkdir(parents=True, exist_ok=True)
        path_out = PATH_RIDGE_OUT
        png_eq = PNG_RIDGE_EQ
        path_eq_parquet = PATH_RIDGE_EQUITY_PARQUET

    arms = list(RIDGE_BAKEOFF_ARMS)
    if args.arms.strip():
        want = {a.strip() for a in args.arms.split(",") if a.strip()}
        arms = [a for a in arms if a.name in want]
        missing = want - {a.name for a in arms}
        if missing:
            print(f"ERROR: unknown arms {sorted(missing)}")
            return 1

    # ETH fair_tox vs mid_raw bakeoff does not need ridge models / feature panel.
    need_ridge = any(a.ridge_fair or a.ridge_signal for a in arms)
    model_path = Path(args.model_json)
    ridge_models: dict = {}
    if need_ridge:
        if not model_path.exists():
            print(f"ERROR: model.json not found at {model_path}")
            print(
                f"  Train Wave-2 ridge artifact, or pass --model-json {FIXTURE_RIDGE_MODEL}"
            )
            return 1
        ridge_models = load_ridge_models_for_arms(model_path, arms)
        print(f"model={model_path} variants={sorted(ridge_models)}")
    else:
        print(f"model={model_path} (unused for selected arms)")

    # Prefer size books for fair_tox microprice; ridge arms also benefit from sizes in panel.
    try:
        import run_fair_mid_equity_sim as _FM

        books, trades, dmeta = _FM.load_deribit_with_sizes(float(args.window_hours))
    except Exception as exc:
        print(f"size books unavailable ({exc}); BBO-only fallback")
        try:
            books, trades, dmeta = _LS.load_deribit(float(args.window_hours))
        except Exception as exc2:
            print(
                f"ERROR: no Deribit tape for currency={SIM_CURRENCY} "
                f"db={_LS.SIM_DATABASE}: {exc2}"
            )
            if SIM_CURRENCY == "ETH":
                print(
                    "  Coverage gate: need ≥72h books+trades in deribit_eth "
                    "(see research/out/eth_fair_tox_bakeoff/ETH_FAIR_TOX_BAKEOFF.md)"
                )
            return 1

    _, _, books_h, trades_h = _LS._split_holdout(books, trades, HOLDOUT_FRAC)
    t0 = int(books_h["ts_ms"].iloc[0])
    t1 = int(books_h["ts_ms"].iloc[-1])

    bn_ts = bn_mid = None
    bn_df, bn_meta = _LS.load_binance_mids(dmeta["t0_ms"], dmeta["t1_ms"])
    if len(bn_df) and "ts_ms" in bn_df.columns and "mid" in bn_df.columns:
        bn_ts = bn_df["ts_ms"].to_numpy(dtype=np.int64)
        bn_mid = bn_df["mid"].to_numpy(dtype=float)

    # Feature panel as-of for ridge arms
    feat_ts = feat_x = None
    feature_names: list[str] | None = None
    if any(a.ridge_fair for a in arms):
        panel_path = Path(args.feature_panel)
        if not panel_path.exists():
            print(f"ERROR: feature panel missing at {panel_path}")
            return 1
        import causal_ridge_panel as _CRP

        panel = _CRP.load_panel(panel_path)
        # Restrict to holdout window with small pad for as-of warm start
        ts_col = "feature_ts_ms" if "feature_ts_ms" in panel.columns else "ts_ms"
        pad = 60_000
        panel = panel[(panel[ts_col] >= t0 - pad) & (panel[ts_col] <= t1)].copy()
        # Union of feature columns across variants (ridge_all vs single-family, etc.)
        order: list[str] = []
        seen: set[str] = set()
        for m in ridge_models.values():
            for c in m.feature_order:
                if c not in seen:
                    seen.add(c)
                    order.append(c)
        feat_ts, feat_x = feature_matrix_from_panel(panel, order, ts_col=ts_col)
        feature_names = order
        print(f"feature panel rows={len(panel)} order_n={len(order)}")

    # Carry panels for carry arms
    gate_signals: list = []
    signals: list = []
    cmeta: dict = {}
    if any(a.carry for a in arms):
        try:
            import run_carry_horizon_repass as _HR

            gate_signals, gate_meta = _HR.load_public_carry_panel(t0, t1, tenor="rv24")
            signals, cmeta = _HR.load_public_carry_panel(t0, t1, tenor="rv30d")
            cmeta = {
                **cmeta,
                "gate_panel": gate_meta,
                "score_tenor": "rv30d",
                "gate_tenor": "rv24",
                "source": "public",
            }
        except Exception as exc:
            print(f"public carry panel failed ({exc}); CH rv24 fallback")
            signals, cmeta = load_carry_panel(t0, t1)
            gate_signals = signals
            cmeta = {**cmeta, "score_tenor": "rv24", "gate_tenor": "rv24", "source": "ch"}

    results = []
    for arm in arms:
        print(f"-- {arm.name}")
        met = run_arm(
            arm,
            books_h,
            trades_h,
            signals,
            bn_ts=bn_ts,
            bn_mid=bn_mid,
            gate_signals=gate_signals,
            ridge_models=ridge_models,
            feature_ts_ms=feat_ts,
            feature_matrix=feat_x,
            feature_names=feature_names,
        )
        results.append(met)

    eq_df = write_arm_equity_curves_parquet(results, path_eq_parquet)
    run_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    size_note = None
    if SIM_CURRENCY == "ETH":
        import eth_venue as _EV

        size_note = _EV.size_feasibility()
    payload = {
        "run_ts": run_ts,
        "currency": SIM_CURRENCY,
        "database": getattr(_LS, "SIM_DATABASE", "deribit_btc"),
        "equity_coin": AS_EQUITY,
        "min_order_usd": MIN_ORDER_USD,
        "contract_size": CONTRACT_SIZE,
        "size_feasibility": size_note,
        "model_json": str(model_path),
        "window_hours": float(args.window_hours),
        "holdout_frac": HOLDOUT_FRAC,
        "data_note": (
            f"books={len(books_h)} trades={len(trades_h)} "
            f"{datetime.fromtimestamp(t0/1000, tz=timezone.utc)} → "
            f"{datetime.fromtimestamp(t1/1000, tz=timezone.utc)}"
        ),
        "carry_panel": cmeta,
        "binance": bn_meta,
        "arms": [
            {k: v for k, v in r.items() if k != "equity_curve"}
            | {"equity_curve_n": len(r.get("equity_curve") or [])}
            for r in results
        ],
        "arms_full": results,
        "conventional_keys": list(
            results[0].get("conventional_report", {}).keys() if results else []
        ),
        "paths": {
            "summary_json": str(path_out),
            "equity_png": str(png_eq),
            "equity_curves_parquet": str(path_eq_parquet),
            "model_json": str(model_path),
        },
    }
    path_out.write_text(json.dumps(payload, default=str, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(11.0, 5.0))
    for r in results:
        curve = r.get("equity_curve") or []
        if not curve:
            continue
        xs = [(c["ts_ms"] - curve[0]["ts_ms"]) / 3600_000 for c in curve]
        ys = [c["equity_usd"] for c in curve]
        ax.plot(xs, ys, label=r["arm"], lw=1.2)
    ax.set_xlabel("hours (holdout)")
    ax.set_ylabel("fee-on equity USD")
    title = "Ridge signal bakeoff arms"
    if SIM_CURRENCY == "ETH":
        title = "ETH fair_tox bakeoff (fair_tox vs mid_raw)"
    ax.set_title(title)
    ax.legend(loc="best", fontsize=7)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(png_eq, dpi=120)
    plt.close(fig)

    print(f"Wrote {path_out}")
    print(f"Wrote {png_eq}")
    print(
        f"Wrote {path_eq_parquet} "
        f"rows={len(eq_df)} arms={eq_df['arm'].nunique() if len(eq_df) else 0}"
    )
    # Print conventional table (not markout_adj sole metric)
    print(
        f"{'arm':28s} {'fee_on':>10s} {'fees':>8s} {'mo5_usd':>10s} "
        f"{'fills':>6s} {'fill_r':>7s} {'max|d|':>8s} {'fuse':>7s}"
    )
    for r in results:
        print(
            f"{r['arm']:28s} "
            f"{float(r.get('fee_on_equity_usd', float('nan'))):10.4f} "
            f"{float(r.get('fees_paid_usd', 0.0)):8.4f} "
            f"{float(r.get('signed_markout_5s_usd', float('nan'))):10.6g} "
            f"{int(r.get('n_fills', 0)):6d} "
            f"{float(r.get('fill_ratio', float('nan'))):7.4f} "
            f"{float(r.get('max_abs_net_delta', float('nan'))):8.5g} "
            f"{float(r.get('hard_fuse_rate', 0.0)):7.4f}"
        )
    return 0



def _write_ridge_visibility_md(payload: dict) -> None:
    """Write RIDGE_VISIBILITY.md from visibility bakeoff payload."""
    arms = {a["arm"]: a for a in payload.get("arms", [])}
    run_ts = payload.get("run_ts", "")
    lines: list[str] = [
        "# Ridge fair-mid visibility bakeoff",
        "",
        f"**Run:** {run_ts} (`research/run_carry_target_mm_sim.py --ridge-visibility`).",
        "",
        "**LIVE unchanged** — research-only follow-up to ridge strategy FAIL "
        "(join_as + ≤0.5bps → no tick-level L0 quote change).",
        "",
        "## Hypothesis",
        "",
        "`QUOTE_MODEL=join_as` overwrites L0 to external BBO after reservation. "
        "A ridge fair-mid offset therefore cannot change L0 prices regardless of "
        "prediction cap. Under `QUOTE_MODEL=as`, reservation sits on "
        "`fair_mid = mid·exp(pred_bps·1e-4)`, so larger caps can move quotes and "
        "(possibly) fee-on equity.",
        "",
        "## Data",
        "",
        f"- {payload.get('data_note', '')}",
        f"- Model: `{payload.get('model_json', '')}`",
        f"- Window hours: {payload.get('window_hours')}",
        "",
        "## L0 fingerprint / move vs BBO",
        "",
        "| arm | quote | cap | n_l0 | frac L0≠BBO | L0 bidΣ | L0 askΣ | "
        "pred\\|\\| p50 | pred ticks p90 | frac ≥1 tick |",
        "|-----|-------|-----|------|-------------|---------|---------|----------|----------------|--------------|",
    ]
    for name in (
        "mid_raw_join",
        "ridge_join_c0.5",
        "mid_raw_as",
        "ridge_as_c0.5",
        "ridge_as_c2",
        "ridge_as_c5",
        "ridge_as_c10",
    ):
        a = arms.get(name)
        if not a:
            continue
        params = a.get("params") or {}
        lines.append(
            "| `{name}` | {qm} | {cap} | {nl0} | {frac:.4f} | {bs:.4f} | {as_:.4f} | "
            "{p50} | {t90} | {g1} |".format(
                name=name,
                qm=params.get("quote_model", ""),
                cap=a.get("ridge_cap_bps", "—"),
                nl0=a.get("n_l0_quotes", 0),
                frac=float(a.get("frac_l0_moved_vs_bbo", 0.0) or 0.0),
                bs=float(a.get("l0_bid_sum", 0.0) or 0.0),
                as_=float(a.get("l0_ask_sum", 0.0) or 0.0),
                p50=(
                    f"{float(a['ridge_pred_abs_p50']):.4g}"
                    if a.get("ridge_pred_abs_p50") is not None
                    else "—"
                ),
                t90=(
                    f"{float(a['ridge_pred_ticks_p90']):.3g}"
                    if a.get("ridge_pred_ticks_p90") is not None
                    else "—"
                ),
                g1=(
                    f"{float(a['frac_pred_ge_1_tick']):.3f}"
                    if a.get("frac_pred_ge_1_tick") is not None
                    else "—"
                ),
            )
        )

    join_eq = False
    if "mid_raw_join" in arms and "ridge_join_c0.5" in arms:
        m, r = arms["mid_raw_join"], arms["ridge_join_c0.5"]
        join_eq = (
            abs(float(m.get("l0_bid_sum", 0)) - float(r.get("l0_bid_sum", 0))) < 1e-6
            and abs(float(m.get("l0_ask_sum", 0)) - float(r.get("l0_ask_sum", 0))) < 1e-6
            and abs(
                float(m.get("fee_on_equity_usd", 0)) - float(r.get("fee_on_equity_usd", 0))
            )
            < 1e-9
        )

    lines.extend(
        [
            "",
            f"**join_as ridge≡twin L0+equity:** "
            f"{'YES (confirms invisible fair)' if join_eq else 'NO (unexpected — investigate)'}",
            "",
            "## Fee-on equity (holdout)",
            "",
            "| arm | fee-on equity | max DD | signed mo5 USD | fills | fill ratio | "
            "TW \\|Δ\\| | max \\|Δ\\| |",
            "|-----|---------------|--------|----------------|-------|------------|"
            "---------|----------|",
        ]
    )
    for name in (
        "mid_raw_join",
        "ridge_join_c0.5",
        "mid_raw_as",
        "ridge_as_c0.5",
        "ridge_as_c2",
        "ridge_as_c5",
        "ridge_as_c10",
    ):
        a = arms.get(name)
        if not a:
            continue
        lines.append(
            "| `{name}` | {eq:.4f} | {dd:.4f} | {mo:.6g} | {nf} | {fr:.4f} | "
            "{tw:.6g} | {mx:.6g} |".format(
                name=name,
                eq=float(a.get("fee_on_equity_usd", float("nan"))),
                dd=float(a.get("max_drawdown_usd", float("nan"))),
                mo=float(a.get("signed_markout_5s_usd", float("nan"))),
                nf=int(a.get("n_fills", 0)),
                fr=float(a.get("fill_ratio", float("nan"))),
                tw=float(
                    (a.get("conventional_report") or {}).get(
                        "inv_tw_abs_delta", a.get("mean_abs_err_vs_target", float("nan"))
                    )
                ),
                mx=float(a.get("max_abs_net_delta", float("nan"))),
            )
        )

    # Verdict: AS path incremental vs mid_raw_as
    as_base = arms.get("mid_raw_as")
    best_as = None
    best_d_eq = 0.0
    if as_base is not None:
        base_eq = float(as_base.get("fee_on_equity_usd", 0.0))
        base_mo = float(as_base.get("signed_markout_5s_usd", 0.0))
        for name in ("ridge_as_c0.5", "ridge_as_c2", "ridge_as_c5", "ridge_as_c10"):
            a = arms.get(name)
            if not a:
                continue
            d_eq = float(a.get("fee_on_equity_usd", 0.0)) - base_eq
            d_mo = float(a.get("signed_markout_5s_usd", 0.0)) - base_mo
            moved = float(a.get("frac_l0_moved_vs_bbo", 0.0) or 0.0)
            if best_as is None or d_eq > best_d_eq:
                best_as = (name, d_eq, d_mo, moved)
                best_d_eq = d_eq

    promote = False
    cap_binds = False
    for name in ("ridge_as_c0.5", "ridge_as_c2", "ridge_as_c5", "ridge_as_c10"):
        a = arms.get(name)
        if a and a.get("ridge_pred_abs_p99") is not None:
            if float(a["ridge_pred_abs_p99"]) > float(a.get("ridge_cap_bps") or 0.5) * 0.99:
                cap_binds = True
                break
    if best_as is not None:
        name, d_eq, d_mo, moved = best_as
        join_base = arms.get("mid_raw_join")
        beats_join = False
        if join_base is not None:
            beats_join = float(arms[name].get("fee_on_equity_usd", 0.0)) > float(
                join_base.get("fee_on_equity_usd", 0.0)
            ) and float(arms[name].get("signed_markout_5s_usd", 0.0)) > float(
                join_base.get("signed_markout_5s_usd", 0.0)
            )
        promote = d_eq > 0.0 and d_mo > 0.0 and moved > 0.0 and beats_join

    lines.extend(
        [
            "",
            "## Verdict",
            "",
            f"- **join_as visibility:** ridge fair remains non-executable at L0 "
            f"({'confirmed' if join_eq else 'not confirmed'}).",
            f"- **Cap sweep binds on holdout:** {'yes' if cap_binds else 'no (preds already under 0.5bps)'}.",
            (
                f"- **Best AS ridge arm:** `{best_as[0]}` "
                f"(Δequity={best_as[1]:+.4f}, Δmo5={best_as[2]:+.6g}, "
                f"frac_L0≠BBO={best_as[3]:.3f})."
                if best_as
                else "- **Best AS ridge arm:** n/a"
            ),
            f"- **Promote / paper:** "
            f"{'PASS candidate (beats join baseline) — still requires paper soak gate'
            if promote else '**do-not-promote**'} "
            f"(join_as overlay mute; AS path must beat join baseline to promote).",
            "",
            "## Artifacts",
            "",
            f"- Summary: `{PATH_RIDGE_VIS_OUT}`",
            f"- Equity PNG: `{PNG_RIDGE_VIS_EQ}`",
            f"- This memo: `{MD_RIDGE_VIS_OUT}`",
            "",
            "## Follow-on",
            "",
            "1. Larger prediction caps alone are exhausted if p99 < 0.5bps.",
            "2. Next research slice (if any): a join-compatible ridge consumer "
            "(skew/size/`q*`, not fair→reservation under BBO join).",
            "3. Do not promote frozen join_as ridge overlay; it is mechanically mute.",
            "4. Do not switch paper/LIVE to `QUOTE_MODEL=as` solely for ridge visibility.",
            "",
        ]
    )
    MD_RIDGE_VIS_OUT.write_text("\n".join(lines), encoding="utf-8")


def main_ridge_visibility(argv: list[str] | None = None) -> int:
    """Wave-1 follow-up: join_as invisibility check + AS/cap sweep."""
    import argparse

    ap = argparse.ArgumentParser(
        description="Ridge fair-mid visibility / AS cap bakeoff (research)"
    )
    ap.add_argument("--model-json", type=Path, default=DEFAULT_RIDGE_MODEL)
    ap.add_argument("--window-hours", type=float, default=66.0)
    ap.add_argument("--arms", type=str, default="")
    ap.add_argument(
        "--feature-panel",
        type=Path,
        default=REPO / "research" / "out" / "causal_ridge_panel" / "panel.parquet",
    )
    args = ap.parse_args(argv)

    print("=== Ridge visibility bakeoff (LIVE untouched) ===")
    model_path = Path(args.model_json)
    if not model_path.exists():
        print(f"ERROR: model.json not found at {model_path}")
        return 1

    arms = list(RIDGE_VISIBILITY_ARMS)
    if args.arms.strip():
        want = {a.strip() for a in args.arms.split(",") if a.strip()}
        arms = [a for a in arms if a.name in want]
        missing = want - {a.name for a in arms}
        if missing:
            print(f"ERROR: unknown arms {sorted(missing)}")
            return 1

    ridge_models = load_ridge_models_for_arms(model_path, arms)
    print(f"model={model_path} variants={sorted(ridge_models)}")

    try:
        import run_fair_mid_equity_sim as _FM

        books, trades, dmeta = _FM.load_deribit_with_sizes(float(args.window_hours))
    except Exception as exc:
        print(f"size books unavailable ({exc}); BBO-only fallback")
        books, trades, dmeta = _LS.load_deribit(float(args.window_hours))

    _, _, books_h, trades_h = _LS._split_holdout(books, trades, HOLDOUT_FRAC)
    t0 = int(books_h["ts_ms"].iloc[0])
    t1 = int(books_h["ts_ms"].iloc[-1])

    bn_ts = bn_mid = None
    bn_df, bn_meta = _LS.load_binance_mids(dmeta["t0_ms"], dmeta["t1_ms"])
    if len(bn_df) and "ts_ms" in bn_df.columns and "mid" in bn_df.columns:
        bn_ts = bn_df["ts_ms"].to_numpy(dtype=np.int64)
        bn_mid = bn_df["mid"].to_numpy(dtype=float)

    feat_ts = feat_x = None
    feature_names: list[str] | None = None
    if any(a.ridge_fair for a in arms):
        panel_path = Path(args.feature_panel)
        if not panel_path.exists():
            print(f"ERROR: feature panel missing at {panel_path}")
            return 1
        import causal_ridge_panel as _CRP

        panel = _CRP.load_panel(panel_path)
        ts_col = "feature_ts_ms" if "feature_ts_ms" in panel.columns else "ts_ms"
        pad = 60_000
        panel = panel[(panel[ts_col] >= t0 - pad) & (panel[ts_col] <= t1)].copy()
        order: list[str] = []
        seen: set[str] = set()
        for m in ridge_models.values():
            for c in m.feature_order:
                if c not in seen:
                    seen.add(c)
                    order.append(c)
        feat_ts, feat_x = feature_matrix_from_panel(panel, order, ts_col=ts_col)
        feature_names = order
        print(f"feature panel rows={len(panel)} order_n={len(order)}")

    results = []
    for arm in arms:
        print(f"-- {arm.name}")
        met = run_arm(
            arm,
            books_h,
            trades_h,
            [],
            bn_ts=bn_ts,
            bn_mid=bn_mid,
            gate_signals=[],
            ridge_models=ridge_models,
            feature_ts_ms=feat_ts,
            feature_matrix=feat_x,
            feature_names=feature_names,
        )
        results.append(met)

    OUT_DIR.joinpath("ridge_signal_bakeoff").mkdir(parents=True, exist_ok=True)
    run_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    payload = {
        "run_ts": run_ts,
        "track": "ridge_visibility",
        "model_json": str(model_path),
        "window_hours": float(args.window_hours),
        "holdout_frac": HOLDOUT_FRAC,
        "data_note": (
            f"books={len(books_h)} trades={len(trades_h)} "
            f"{datetime.fromtimestamp(t0/1000, tz=timezone.utc)} → "
            f"{datetime.fromtimestamp(t1/1000, tz=timezone.utc)}"
        ),
        "binance": bn_meta,
        "arms": [
            {k: v for k, v in r.items() if k != "equity_curve"}
            | {"equity_curve_n": len(r.get("equity_curve") or [])}
            for r in results
        ],
        "arms_full": results,
        "paths": {
            "summary_json": str(PATH_RIDGE_VIS_OUT),
            "equity_png": str(PNG_RIDGE_VIS_EQ),
            "memo_md": str(MD_RIDGE_VIS_OUT),
            "model_json": str(model_path),
        },
    }
    PATH_RIDGE_VIS_OUT.write_text(
        json.dumps(payload, default=str, indent=2), encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(11.0, 5.0))
    for r in results:
        curve = r.get("equity_curve") or []
        if not curve:
            continue
        xs = [(c["ts_ms"] - curve[0]["ts_ms"]) / 3600_000 for c in curve]
        ys = [c["equity_usd"] for c in curve]
        ax.plot(xs, ys, label=r["arm"], lw=1.2)
    ax.set_xlabel("hours (holdout)")
    ax.set_ylabel("fee-on equity USD")
    ax.set_title("Ridge visibility / AS cap sweep")
    ax.legend(loc="best", fontsize=7)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(PNG_RIDGE_VIS_EQ, dpi=120)
    plt.close(fig)

    _write_ridge_visibility_md(payload)

    print(f"Wrote {PATH_RIDGE_VIS_OUT}")
    print(f"Wrote {PNG_RIDGE_VIS_EQ}")
    print(f"Wrote {MD_RIDGE_VIS_OUT}")
    print(
        f"{'arm':20s} {'fee_on':>10s} {'mo5':>10s} {'fills':>6s} "
        f"{'L0≠BBO':>8s} {'|p|p50':>8s} {'tk_p90':>8s}"
    )
    for r in results:
        print(
            f"{r['arm']:20s} "
            f"{float(r.get('fee_on_equity_usd', float('nan'))):10.4f} "
            f"{float(r.get('signed_markout_5s_usd', float('nan'))):10.6g} "
            f"{int(r.get('n_fills', 0)):6d} "
            f"{float(r.get('frac_l0_moved_vs_bbo', 0.0)):8.4f} "
            f"{float(r.get('ridge_pred_abs_p50', float('nan'))):8.4g} "
            f"{float(r.get('ridge_pred_ticks_p90', float('nan'))):8.3g}"
        )
    return 0



def _sanity_banner(payload: dict) -> str:
    """Loud, unmissable header stating whether the run's numbers are usable.

    A memo whose baseline failed the gate must announce it in the first screen,
    not bury it in a footnote — the whole failure mode being guarded against is a
    plausible-looking table built on rubble.
    """
    s = payload.get("baseline_sanity") or {}
    if s.get("ok"):
        return (
            "> **Baseline sanity: PASS.** The `fair_tox` reference reproduces its "
            "documented fills and fee-on equity on this tape, so the arm-vs-"
            "reference deltas below are meaningful."
        )
    fails = s.get("failures") or ["baseline sanity gate did not run"]
    bullets = "\n".join(f"> - {x}" for x in fails)
    return (
        "> # DO NOT TRUST THE NUMBERS IN THIS RUN\n>\n"
        "> **Baseline sanity: FAIL.** The `fair_tox` reference did not reproduce "
        "its documented behaviour on this tape, so every arm-vs-reference delta "
        "below is measured against a broken baseline and is not evidence about "
        "any signal channel.\n>\n" + bullets
    )


def _write_signal_consumer_md(payload: dict) -> None:
    """Write SIGNAL_CONSUMER_BAKEOFF.md from the Track F payload."""
    arms = {a["arm"]: a for a in payload.get("arms", [])}
    promote = payload.get("promote", {})
    ref = arms.get("fair_tox", {})
    order = [a["arm"] for a in payload.get("arms", [])]

    def f(a: dict, k: str, d: float = float("nan")) -> float:
        try:
            return float(a.get(k, d))
        except (TypeError, ValueError):
            return d

    lines: list[str] = [
        "# Join-compatible signal consumer bakeoff",
        "",
        f"**Run:** {payload.get('run_ts', '')} "
        "(`research/run_carry_target_mm_sim.py --signal-consumer-bakeoff`).",
        "",
        "**LIVE unchanged. Paper unchanged. Research-only, no commits.**",
        "",
        _sanity_banner(payload),
        "",
        "## Question",
        "",
        "Prior waves proved the frozen ridge forecasts well (holdout sign_nz 0.811) "
        "but is *mechanically mute* under `join_as`: the engine overwrites L0 with "
        "the external BBO after the AS reservation, so a <=0.5bps fair-mid offset "
        "never changes a tick and every ridge arm came out byte-identical to its "
        "non-ridge twin (`RIDGE_VISIBILITY.md`).",
        "",
        "This wave stops pushing the mid and instead consumes the **same frozen "
        "model** through the two channels that survive BBO joining, benchmarked "
        "against the current champion `fair_tox`. Inventory-target skew (`q*`) "
        "and layer depth are out of scope here.",
        "",
        "| channel | arm | mechanism |",
        "|---------|-----|-----------|",
        "| 1. Size/skew asymmetry | `sig_size` | keep joining BBO; scale clip per side by predicted drift |",
        "| 2a. Adverse-side no-quote | `sig_gate` | suppress the side about to be run over |",
        "| 2b. Adverse-side width | `sig_pad` | step the adverse side off the join price by whole ticks |",
        "| 1+2a composition | `sig_size_gate` | pre-registered, not chosen post-hoc |",
        "| kill controls | `sig_*_inverted` | same channel, inverted signal sign |",
        "",
        "## Freeze / anti-overfit discipline",
        "",
        f"- Model: `{payload.get('model_json', '')}` — **frozen, not retrained**.",
        f"- `scale_bps = {payload.get('scale_bps')}` and "
        f"`gate_bps = {payload.get('gate_bps')}` are the **train+validation** p90 of "
        "`|prediction|`. No holdout row touched the calibration.",
        "- One pre-registered parameter set. No sweep, no post-hoc arm selection.",
        "- Sign-flipped kill controls run alongside the signed arms.",
        f"- Tape: {payload.get('data_note', '')}",
        f"- Strategy code: `{payload.get('engine_root') or 'working tree (unpinned)'}`"
        + (
            " — pinned snapshot, identical for every arm."
            if payload.get("engine_root")
            else " — **unpinned**, results are only comparable within this run."
        ),
        "",
        "## Visibility check (did the consumer change anything?)",
        "",
        "The prior wave's fatal flaw was reporting PnL deltas for arms that could "
        "not move a quote. `frac_effective` is the fraction of quote cycles where "
        "the outbound quote actually differed from the unmodified intent. **An arm "
        "with `frac_effective = 0` is mute and its PnL delta is meaningless.**",
        "",
        "| arm | channels | frac_effective | gated bid/ask | resized bid/ask | padded bid/ask | mean \\|z\\| | frac L0≠BBO |",
        "|-----|----------|---------------:|---------------|-----------------|----------------|----------:|------------:|",
    ]
    for name in order:
        a = arms.get(name, {})
        ch = a.get("consumer_channels")
        if not ch:
            continue
        lines.append(
            f"| `{name}` | {'+'.join(ch)} | {f(a, 'consumer_frac_effective'):.4f} | "
            f"{int(f(a, 'consumer_n_gate_bid', 0))}/{int(f(a, 'consumer_n_gate_ask', 0))} | "
            f"{int(f(a, 'consumer_n_size_bid', 0))}/{int(f(a, 'consumer_n_size_ask', 0))} | "
            f"{int(f(a, 'consumer_n_pad_bid', 0))}/{int(f(a, 'consumer_n_pad_ask', 0))} | "
            f"{f(a, 'consumer_mean_abs_z'):.4f} | "
            f"{f(a, 'frac_l0_moved_vs_bbo'):.4f} |"
        )

    lines += [
        "",
        "## Conventional decomposition (primary holdout, maker fees ON)",
        "",
        "| arm | verdict | fee-on equity | fees | inv MTM | max DD | mo1s | mo5s | mo30s | fills | fill ratio | inv TW \\|Δ\\| | max \\|Δ\\| | hard-fuse |",
        "|-----|---------|--------------:|-----:|--------:|-------:|-----:|-----:|------:|------:|-----------:|------------:|----------:|----------:|",
    ]
    for name in order:
        a = arms.get(name, {})
        v = a.get("verdict", "—")
        lines.append(
            f"| `{name}` | **{v}** | {f(a, 'fee_on_equity_usd'):.4f} | "
            f"{f(a, 'fees_paid_usd'):.4f} | {f(a, 'inventory_mtm_usd'):.4f} | "
            f"{f(a, 'max_drawdown_usd'):.4f} | "
            f"{f(a, 'signed_markout_1s_usd'):.6g} | "
            f"{f(a, 'signed_markout_5s_usd'):.6g} | "
            f"{f(a, 'signed_markout_30s_usd'):.6g} | "
            f"{int(f(a, 'n_fills', 0))} | {f(a, 'fill_ratio'):.4f} | "
            f"{f(a, 'inventory_tw_abs'):.6g} | {f(a, 'max_abs_net_delta'):.6g} | "
            f"{f(a, 'hard_fuse_rate'):.4f} |"
        )

    sessions = sorted(payload.get("session_days") or [])
    if sessions:
        lines += [
            "",
            "## Per-session split (noise check)",
            "",
            "Session contribution = fee-on equity endpoint delta within that UTC day.",
            "",
            "| arm | " + " | ".join(f"{d} equity" for d in sessions)
            + " | " + " | ".join(f"{d} fills" for d in sessions) + " |",
            "|-----|" + "|".join(["---:"] * (2 * len(sessions))) + "|",
        ]
        for name in order:
            a = arms.get(name, {})
            s = a.get("sessions") or {}
            eq = " | ".join(
                f"{float((s.get(d) or {}).get('fee_on_equity_usd', float('nan'))):.4f}"
                for d in sessions
            )
            nf = " | ".join(
                f"{int((s.get(d) or {}).get('n_fills', 0))}" for d in sessions
            )
            lines.append(f"| `{name}` | {eq} | {nf} |")

    lines += [
        "",
        "## Promote bar (applied strictly vs `fair_tox`)",
        "",
        "An arm promotes only if **all** hold:",
        "",
        "1. Fee-on equity **>** `fair_tox`",
        "2. Signed 5s markout **>** `fair_tox`",
        "3. Fills >= 75% of `fair_tox`",
        "4. Inventory TW \\|Δ\\| <= 1.2x `fair_tox`",
        "5. Max \\|Δ\\| <= 1.2x `fair_tox`",
        "6. Max drawdown <= 1.2x `fair_tox`",
        "7. Not mute (`consumer_n_effective > 0`)",
        "8. Improves **both** holdout UTC sessions (Aug 10 and Aug 11)",
        "",
        f"`fair_tox` reference: fee-on **{f(ref, 'fee_on_equity_usd'):.4f}**, "
        f"mo5 **{f(ref, 'signed_markout_5s_usd'):.6g}**, "
        f"fills **{int(f(ref, 'n_fills', 0))}**, "
        f"TW\\|Δ\\| **{f(ref, 'inventory_tw_abs'):.6g}**, "
        f"max\\|Δ\\| **{f(ref, 'max_abs_net_delta'):.6g}**, "
        f"max DD **{f(ref, 'max_drawdown_usd'):.4f}**.",
        "",
        "| arm | verdict | Δ fee-on | Δ mo5 | fills ratio | TW ratio | max\\|Δ\\| ratio | DD ratio | failed checks |",
        "|-----|---------|---------:|------:|------------:|---------:|--------------:|---------:|---------------|",
    ]
    for name in order:
        pr = (promote.get(name) or {})
        if not pr:
            continue
        d = pr.get("deltas", {})
        failed = ", ".join(f"`{x}`" for x in pr.get("failed", [])) or "—"
        lines.append(
            f"| `{name}` | **{pr.get('verdict', '?')}** | "
            f"{float(d.get('d_fee_on_equity_usd', float('nan'))):+.4f} | "
            f"{float(d.get('d_signed_markout_5s_usd', float('nan'))):+.6g} | "
            f"{float(d.get('fills_ratio_vs_ref', float('nan'))):.3f} | "
            f"{float(d.get('inv_tw_ratio_vs_ref', float('nan'))):.3f} | "
            f"{float(d.get('max_abs_delta_ratio_vs_ref', float('nan'))):.3f} | "
            f"{float(d.get('max_dd_ratio_vs_ref', float('nan'))):.3f} | {failed} |"
        )

    winners = payload.get("winners") or []
    lines += [
        "",
        "## Verdict",
        "",
    ]
    if winners:
        lines += [
            f"**{len(winners)} arm(s) clear the promote bar:** "
            + ", ".join(f"`{w}`" for w in winners),
            "",
            "Promotion still requires a paper soak before any unit change; this is a "
            "research freeze on one 33h tape, not a deployment decision.",
        ]
    else:
        lines += [
            "**FAIL — nothing clears the promote bar.**",
            "",
            "This is a clean negative, not a broken run: the visibility table above "
            "shows the consumers *did* change outbound quotes (unlike the prior "
            "fair-mid wave), so the channels were genuinely tested and the frozen "
            "signal did not pay for itself against `fair_tox` on this tape.",
        ]

    kill = payload.get("kill_controls") or {}
    if kill:
        lines += [
            "",
            "## Kill controls (is it noise?)",
            "",
            "| signed arm | inverted twin | signed fee-on | inverted fee-on | read |",
            "|------------|---------------|--------------:|----------------:|------|",
        ]
        for signed, inv in kill.items():
            a_s, a_i = arms.get(signed, {}), arms.get(inv, {})
            s_eq, i_eq = f(a_s, "fee_on_equity_usd"), f(a_i, "fee_on_equity_usd")
            if math.isfinite(s_eq) and math.isfinite(i_eq):
                read = (
                    "signed > inverted (direction has content)"
                    if s_eq > i_eq
                    else "**inverted >= signed — channel is noise**"
                )
            else:
                read = "n/a"
            lines.append(
                f"| `{signed}` | `{inv}` | {s_eq:.4f} | {i_eq:.4f} | {read} |"
            )

    lines += [
        "",
        "## Honesty",
        "",
        "- One tape, one regime, 33h. A single-window result is a hypothesis.",
        "- Queue position is a slack-based participation proxy, not real routing; "
        "the pad channel in particular would behave differently against a real "
        "queue where losing the touch costs more than one tick of price.",
        "- Fee-on equity here is dollars on a 0.05 BTC book — the absolute numbers "
        "are small and the arm ordering is what matters.",
        "- The frozen model's cap is 0.5bps and holdout `|pred|` p99 is ~0.24bps, "
        "so every channel is being driven by a sub-tick forecast. Channels that "
        "need a price move (pad) are structurally handicapped versus channels that "
        "need only a binary decision (gate).",
        "",
        "## Artifacts",
        "",
        f"- Summary JSON: `{payload.get('paths', {}).get('summary_json', '')}`",
        f"- Equity PNG: `{payload.get('paths', {}).get('equity_png', '')}`",
        f"- Channel PNG: `{payload.get('paths', {}).get('channel_png', '')}`",
        f"- Consumer module: `research/signal_consumers.py`",
        f"- Unit tests: `tests/test_signal_consumers.py`",
        f"- This memo: `{MD_SIGNAL_CONSUMER}`",
        "",
    ]
    MD_SIGNAL_CONSUMER.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main_signal_consumer_bakeoff(argv: list[str] | None = None) -> int:
    """Track F: join-compatible consumers of the frozen ridge signal vs fair_tox."""
    import argparse

    ap = argparse.ArgumentParser(
        description="Join-compatible signal consumer bakeoff (research)"
    )
    ap.add_argument("--model-json", type=Path, default=DEFAULT_RIDGE_MODEL)
    ap.add_argument("--window-hours", type=float, default=66.0)
    ap.add_argument("--arms", type=str, default="")
    ap.add_argument(
        "--feature-panel",
        type=Path,
        default=REPO / "research" / "out" / "causal_ridge_panel" / "panel.parquet",
    )
    ap.add_argument(
        "--allow-broken-baseline",
        action="store_true",
        help=(
            "run even if the fair_tox reference fails the sanity gate. "
            "Diagnostic only: such a run must never be reported as a verdict."
        ),
    )
    args = ap.parse_args(argv)

    print("=== Signal consumer bakeoff (LIVE untouched, frozen model) ===")
    model_path = Path(args.model_json)
    if not model_path.exists():
        print(f"ERROR: model.json not found at {model_path}")
        return 1

    arms = list(SIGNAL_CONSUMER_ARMS)
    if args.arms.strip():
        want = {a.strip() for a in args.arms.split(",") if a.strip()}
        arms = [a for a in arms if a.name in want]
        missing = want - {a.name for a in arms}
        if missing:
            print(f"ERROR: unknown arms {sorted(missing)}")
            return 1
    if not any(a.name == "fair_tox" for a in arms):
        print("ERROR: fair_tox reference arm must be included")
        return 1

    ridge_models: dict[str, _RIDGE.RidgeSignalModel] = {}
    keys = sorted({a.ridge_model_key for a in arms if a.ridge_signal and a.ridge_model_key})
    if keys:
        raw = json.loads(model_path.read_text(encoding="utf-8"))
        for k in keys:
            if isinstance(raw, dict) and isinstance(raw.get("models"), dict):
                ridge_models[k] = _RIDGE.load_ridge_model(model_path, variant=k)
            else:
                ridge_models[k] = _RIDGE.load_ridge_model(model_path)
    print(f"model={model_path} variants={sorted(ridge_models)} (frozen, no retrain)")
    print(
        f"pre-registered scale_bps={SIGNAL_CONSUMER_SCALE_BPS} "
        f"gate_bps={SIGNAL_CONSUMER_GATE_BPS} (train+val p90, no holdout leakage)"
    )

    try:
        import run_fair_mid_equity_sim as _FM

        books, trades, dmeta = _FM.load_deribit_with_sizes(float(args.window_hours))
    except Exception as exc:
        print(f"size books unavailable ({exc}); BBO-only fallback")
        books, trades, dmeta = _LS.load_deribit(float(args.window_hours))

    _, _, books_h, trades_h = _LS._split_holdout(books, trades, HOLDOUT_FRAC)
    t0 = int(books_h["ts_ms"].iloc[0])
    t1 = int(books_h["ts_ms"].iloc[-1])
    data_note = (
        f"books={len(books_h)} trades={len(trades_h)} "
        f"{datetime.fromtimestamp(t0/1000, tz=timezone.utc)} → "
        f"{datetime.fromtimestamp(t1/1000, tz=timezone.utc)}"
    )
    print(f"DATA {data_note}")

    bn_ts = bn_mid = None
    bn_df, bn_meta = _LS.load_binance_mids(dmeta["t0_ms"], dmeta["t1_ms"])
    if len(bn_df) and "ts_ms" in bn_df.columns and "mid" in bn_df.columns:
        bn_ts = bn_df["ts_ms"].to_numpy(dtype=np.int64)
        bn_mid = bn_df["mid"].to_numpy(dtype=float)

    feat_ts = feat_x = None
    feature_names: list[str] | None = None
    if ridge_models:
        panel_path = Path(args.feature_panel)
        if not panel_path.exists():
            print(f"ERROR: feature panel missing at {panel_path}")
            return 1
        import causal_ridge_panel as _CRP

        panel = _CRP.load_panel(panel_path)
        ts_col = "feature_ts_ms" if "feature_ts_ms" in panel.columns else "ts_ms"
        pad = 60_000
        panel = panel[(panel[ts_col] >= t0 - pad) & (panel[ts_col] <= t1)].copy()
        order: list[str] = []
        seen: set[str] = set()
        for m in ridge_models.values():
            for c in m.feature_order:
                if c not in seen:
                    seen.add(c)
                    order.append(c)
        feat_ts, feat_x = feature_matrix_from_panel(panel, order, ts_col=ts_col)
        feature_names = order
        print(f"feature panel rows={len(panel)} order_n={len(order)}")

    def _run(arm: Arm) -> dict:
        print(f"-- {arm.name}")
        return run_arm(
            arm,
            books_h,
            trades_h,
            [],
            bn_ts=bn_ts,
            bn_mid=bn_mid,
            gate_signals=[],
            ridge_models=ridge_models or None,
            feature_ts_ms=feat_ts,
            feature_matrix=feat_x,
            feature_names=feature_names,
        )

    # Reference arm goes first and must clear the sanity gate. Candidate arms are
    # only worth running if the thing they are measured against is trustworthy;
    # two prior waves published conclusions off a collapsed baseline.
    ref_arm = next(a for a in arms if a.name == "fair_tox")
    ref_met = _run(ref_arm)
    try:
        sanity = _BS.assert_baseline_sane(
            ref_met,
            arm="fair_tox",
            window_hours=float(args.window_hours),
            holdout_frac=HOLDOUT_FRAC,
            allow_broken=bool(args.allow_broken_baseline),
        )
    except _BS.BaselineSanityError as exc:
        print(str(exc))
        print(
            "\nABORTED before running candidate arms: the reference arm is not "
            "usable, so no comparison this run could produce would be evidence "
            "about a signal channel. No artifacts were written."
            "\nFix the baseline first, or pass --allow-broken-baseline for a "
            "diagnostic-only run whose numbers must not be reported."
        )
        return 1

    results: list[dict] = [ref_met]
    for arm in arms:
        if arm.name == "fair_tox":
            continue
        results.append(_run(arm))

    degenerate = _BS.check_arms_not_degenerate(results)
    for w in degenerate.warnings:
        print(f"[wave sanity] WARN {w}")

    by = {r["arm"]: r for r in results}
    ref = by["fair_tox"]
    ref_sessions = ref.get("sessions") or {}
    session_days = sorted(ref_sessions)

    promote: dict[str, dict] = {}
    winners: list[str] = []
    for r in results:
        name = r["arm"]
        if name in ("fair_tox", "mid_raw"):
            r["verdict"] = "REFERENCE" if name == "fair_tox" else "CONTEXT"
            continue
        pr = _SC.evaluate_promote(
            r,
            ref,
            sessions=r.get("sessions") or {},
            ref_sessions=ref_sessions,
        )
        promote[name] = pr
        is_control = "inverted" in name
        if pr["verdict"] == "PASS" and not is_control:
            winners.append(name)
            r["verdict"] = "PASS"
        elif is_control:
            r["verdict"] = "CONTROL"
        else:
            r["verdict"] = "FAIL"

    kill_controls = {
        "sig_gate": "sig_gate_inverted",
        "sig_size": "sig_size_inverted",
    }
    kill_controls = {
        k: v for k, v in kill_controls.items() if k in by and v in by
    }
    # A signed arm whose inverted twin does at least as well is noise, whatever
    # the promote checks say.
    for signed, inv in kill_controls.items():
        s_eq = float(by[signed].get("fee_on_equity_usd", float("nan")))
        i_eq = float(by[inv].get("fee_on_equity_usd", float("nan")))
        if signed in winners and math.isfinite(s_eq) and math.isfinite(i_eq):
            if i_eq >= s_eq:
                winners.remove(signed)
                by[signed]["verdict"] = "FAIL"
                promote[signed]["verdict"] = "FAIL"
                promote[signed]["failed"] = list(promote[signed]["failed"]) + [
                    "inverted_control_not_beaten"
                ]

    out_dir = OUT_DIR / "signal_consumer_bakeoff"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    payload = {
        "run_ts": run_ts,
        "track": "signal_consumer_bakeoff",
        "reference_arm": "fair_tox",
        "model_json": str(model_path),
        "retrained": False,
        "scale_bps": SIGNAL_CONSUMER_SCALE_BPS,
        "gate_bps": SIGNAL_CONSUMER_GATE_BPS,
        "scale_source": "train+validation p90 of |prediction| (no holdout rows)",
        "engine_root": _ENGINE_ROOT or None,
        "engine_module": getattr(
            sys.modules.get("deribit_mm.strategy.engine"), "__file__", None
        ),
        "baseline_sanity": sanity.as_dict(),
        "baseline_sanity_overridden": bool(args.allow_broken_baseline),
        "results_trustworthy": bool(sanity.ok),
        "wave_degeneracy": degenerate.as_dict(),
        "window_hours": float(args.window_hours),
        "holdout_frac": HOLDOUT_FRAC,
        "data_note": data_note,
        "session_days": session_days,
        "binance": bn_meta,
        "arms": [
            {k: v for k, v in r.items() if k != "equity_curve"}
            | {"equity_curve_n": len(r.get("equity_curve") or [])}
            for r in results
        ],
        "arms_full": results,
        "promote": promote,
        "winners": winners,
        "kill_controls": kill_controls,
        "paths": {
            "summary_json": str(PATH_SIGNAL_CONSUMER),
            "equity_png": str(PNG_SIGNAL_CONSUMER_EQ),
            "channel_png": str(PNG_SIGNAL_CONSUMER_CH),
            "equity_curves_parquet": str(PATH_SIGNAL_CONSUMER_PARQUET),
            "memo_md": str(MD_SIGNAL_CONSUMER),
            "module": str(REPO / "research" / "signal_consumers.py"),
        },
    }
    PATH_SIGNAL_CONSUMER.write_text(
        json.dumps(payload, default=str, indent=2), encoding="utf-8"
    )
    write_arm_equity_curves_parquet(results, PATH_SIGNAL_CONSUMER_PARQUET)

    # Equity curves
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    styles = {
        "mid_raw": ("#95a5a6", "--", 1.1),
        "fair_tox": ("#2c3e50", "-", 2.2),
        "sig_size": ("#2980b9", "-", 1.3),
        "sig_pad": ("#8e44ad", "-", 1.3),
        "sig_gate": ("#e67e22", "-", 1.3),
        "sig_size_gate": ("#c0392b", "-", 1.3),
        "sig_gate_inverted": ("#e67e22", ":", 1.0),
        "sig_size_inverted": ("#2980b9", ":", 1.0),
    }
    for r in results:
        curve = r.get("equity_curve") or []
        if not curve:
            continue
        xs = [(c["ts_ms"] - curve[0]["ts_ms"]) / 3600_000 for c in curve]
        ys = [c["equity_usd"] for c in curve]
        col, ls, lw = styles.get(r["arm"], (None, "-", 1.2))
        ax.plot(
            xs,
            ys,
            label=f"{r['arm']} ({r.get('verdict', '')})",
            color=col,
            ls=ls,
            lw=lw,
        )
    ax.axhline(0.0, color="#7f8c8d", lw=0.6, alpha=0.6)
    ax.set_xlabel("hours (Aug 10 00:00 → Aug 11 09:00 UTC holdout)")
    ax.set_ylabel("fee-on equity USD")
    ax.set_title("Join-compatible signal consumers vs fair_tox (frozen ridge)")
    ax.legend(loc="best", fontsize=7, ncol=2)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(PNG_SIGNAL_CONSUMER_EQ, dpi=130)
    plt.close(fig)

    # Channel summary: promote deltas + visibility
    fig2, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    cand = [r["arm"] for r in results if r["arm"] not in ("fair_tox", "mid_raw")]
    d_eq = [float(promote.get(n, {}).get("deltas", {}).get("d_fee_on_equity_usd", 0.0)) for n in cand]
    d_mo = [
        float(promote.get(n, {}).get("deltas", {}).get("d_signed_markout_5s_usd", 0.0))
        for n in cand
    ]
    eff = [float(by[n].get("consumer_frac_effective", 0.0)) for n in cand]
    cols = ["#c0392b" if "inverted" in n else "#2980b9" for n in cand]
    for axi, vals, title in (
        (axes[0], d_eq, "Δ fee-on equity vs fair_tox (USD)"),
        (axes[1], d_mo, "Δ signed 5s markout vs fair_tox (USD)"),
        (axes[2], eff, "frac of cycles consumer changed quotes"),
    ):
        axi.barh(range(len(cand)), vals, color=cols)
        axi.set_yticks(range(len(cand)))
        axi.set_yticklabels(cand, fontsize=8)
        axi.axvline(0.0, color="#2c3e50", lw=0.8)
        axi.set_title(title, fontsize=9)
        axi.grid(True, axis="x", alpha=0.25)
    axes[2].set_xlim(0, 1)
    fig2.suptitle(
        "Signal consumer channels — solid blue = signed, red = inverted kill control",
        fontsize=10,
    )
    fig2.tight_layout()
    fig2.savefig(PNG_SIGNAL_CONSUMER_CH, dpi=130)
    plt.close(fig2)

    _write_signal_consumer_md(payload)

    print(f"Wrote {PATH_SIGNAL_CONSUMER}")
    print(f"Wrote {PNG_SIGNAL_CONSUMER_EQ}")
    print(f"Wrote {PNG_SIGNAL_CONSUMER_CH}")
    print(f"Wrote {MD_SIGNAL_CONSUMER}")
    print()
    print(
        f"{'arm':22s} {'fee_on':>9s} {'mo5':>11s} {'fills':>6s} {'TW|d|':>9s} "
        f"{'max|d|':>9s} {'DD':>7s} {'eff':>6s} {'verdict':>9s}"
    )
    for r in results:
        print(
            f"{r['arm']:22s} "
            f"{float(r.get('fee_on_equity_usd', float('nan'))):9.4f} "
            f"{float(r.get('signed_markout_5s_usd', float('nan'))):11.6g} "
            f"{int(r.get('n_fills', 0)):6d} "
            f"{float(r.get('inventory_tw_abs', float('nan'))):9.6f} "
            f"{float(r.get('max_abs_net_delta', float('nan'))):9.6f} "
            f"{float(r.get('max_drawdown_usd', float('nan'))):7.3f} "
            f"{float(r.get('consumer_frac_effective', float('nan'))):6.3f} "
            f"{str(r.get('verdict', '')):>9s}"
        )
    print()
    if winners:
        print(f"PROMOTE: {winners}")
    else:
        print("PROMOTE: none — clean FAIL vs fair_tox")
    return 0


def main_budget_resim(argv: list[str] | None = None) -> int:
    """Phase B: map ERC weights → clip/tilt; re-sim fair_tox-composed arm on holdout."""
    import argparse

    from multi_strat_risk_alloc import (
        evaluate_budget_promote,
        map_erc_weights_to_budget,
    )

    ap = argparse.ArgumentParser(
        description="Multi-strat ERC budget re-sim under single fair_tox mid (research)"
    )
    ap.add_argument(
        "--alloc-json",
        type=Path,
        default=PATH_ALLOC_JSON,
        help="multi_strat_risk_alloc.json with ERC weights",
    )
    ap.add_argument("--window-hours", type=float, default=66.0)
    ap.add_argument("--tilt-frac-base", type=float, default=CARRY_TILT_FRAC)
    ap.add_argument(
        "--out-json",
        type=Path,
        default=PATH_BUDGET_RESIM,
    )
    args = ap.parse_args(argv)

    alloc_path = Path(args.alloc_json)
    if not alloc_path.is_file():
        print(f"ERROR: alloc JSON missing at {alloc_path}")
        return 1
    alloc = json.loads(alloc_path.read_text(encoding="utf-8"))
    weights = {str(k): float(v) for k, v in (alloc.get("weights") or {}).items()}
    if "fair_tox" not in weights:
        print("ERROR: alloc JSON missing fair_tox weight")
        return 1

    budget = map_erc_weights_to_budget(
        weights, w_ref_arm="fair_tox", tilt_frac_base=float(args.tilt_frac_base)
    )
    composed = budget["composed"]
    print("=== Budget re-sim (LIVE untouched) ===")
    print(f"alloc={alloc_path}")
    print(f"weights={weights}")
    print(
        f"composed tilt_frac_eff={composed['tilt_frac_eff']:.6g} "
        f"sign={composed['carry_sign']} clip_scale={composed['clip_scale']} "
        f"(hard caps unchanged)"
    )

    try:
        import run_fair_mid_equity_sim as _FM

        books, trades, dmeta = _FM.load_deribit_with_sizes(float(args.window_hours))
    except Exception as exc:
        print(f"size books unavailable ({exc}); BBO-only fallback")
        books, trades, dmeta = _LS.load_deribit(float(args.window_hours))

    _, _, books_h, trades_h = _LS._split_holdout(books, trades, HOLDOUT_FRAC)
    t0 = int(books_h["ts_ms"].iloc[0])
    t1 = int(books_h["ts_ms"].iloc[-1])

    bn_ts = bn_mid = None
    bn_df, bn_meta = _LS.load_binance_mids(dmeta["t0_ms"], dmeta["t1_ms"])
    if len(bn_df) and "ts_ms" in bn_df.columns and "mid" in bn_df.columns:
        bn_ts = bn_df["ts_ms"].to_numpy(dtype=np.int64)
        bn_mid = bn_df["mid"].to_numpy(dtype=float)

    gate_signals: list = []
    signals: list = []
    cmeta: dict = {}
    try:
        import run_carry_horizon_repass as _HR

        gate_signals, gate_meta = _HR.load_public_carry_panel(t0, t1, tenor="rv24")
        signals, cmeta = _HR.load_public_carry_panel(t0, t1, tenor="rv30d")
        cmeta = {
            **cmeta,
            "gate_panel": gate_meta,
            "score_tenor": "rv30d",
            "gate_tenor": "rv24",
            "source": "public",
        }
    except Exception as exc:
        print(f"public carry panel failed ({exc}); CH rv24 fallback")
        signals, cmeta = load_carry_panel(t0, t1)
        gate_signals = signals
        cmeta = {**cmeta, "score_tenor": "rv24", "gate_tenor": "rv24", "source": "ch"}

    fair_arm = Arm(
        "fair_tox",
        "join_as",
        AS_GAMMA_JOIN,
        mo_alpha=True,
        xs_delta=True,
        inv_withdraw=True,
        cont_phi=True,
        fair_mid=True,
        toxicity=True,
        notes="Phase-B baseline: fair_tox mid, carry OFF",
    )
    # Enable carry overlay only when effective tilt is material; else pure fair_tox mid.
    use_carry = float(composed["tilt_frac_eff"]) > 1e-12
    budget_arm = Arm(
        "erc_budget_fair_tox",
        "join_as",
        AS_GAMMA_JOIN,
        mo_alpha=True,
        xs_delta=True,
        inv_withdraw=True,
        cont_phi=True,
        fair_mid=True,
        toxicity=True,
        carry=use_carry,
        carry_sign=float(composed["carry_sign"]),
        carry_horizon="rv30d",
        regime_gate=True,
        tilt_frac=float(composed["tilt_frac_eff"]),
        clip_scale=float(composed["clip_scale"]),
        notes=(
            "fair_tox mid + ERC-scaled carry/fade tilt "
            f"(tilt_frac_eff={composed['tilt_frac_eff']:.6g}, "
            f"clip_scale={composed['clip_scale']})"
        ),
    )

    results: list[dict] = []
    for arm in (fair_arm, budget_arm):
        print(f"-- {arm.name}")
        met = run_arm(
            arm,
            books_h,
            trades_h,
            signals if arm.carry else [],
            bn_ts=bn_ts,
            bn_mid=bn_mid,
            gate_signals=gate_signals if arm.carry else [],
        )
        results.append(met)

    by = {r["arm"]: r for r in results}
    fair = by["fair_tox"]
    resim = by["erc_budget_fair_tox"]
    ew_eq = float(
        ((alloc.get("synthetic") or {}).get("equal_weight") or {}).get(
            "final_equity_usd", float("nan")
        )
    )
    promote = evaluate_budget_promote(
        resim, fair, equal_weight_synth_equity=ew_eq, inv_mult=1.2
    )

    run_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    payload = {
        "run_ts": run_ts,
        "mode": "research_budget_resim",
        "window_hours": float(args.window_hours),
        "holdout_frac": HOLDOUT_FRAC,
        "data_note": (
            f"books={len(books_h)} trades={len(trades_h)} "
            f"{datetime.fromtimestamp(t0/1000, tz=timezone.utc)} → "
            f"{datetime.fromtimestamp(t1/1000, tz=timezone.utc)}"
        ),
        "alloc_json": str(alloc_path),
        "weights": weights,
        "budget": budget,
        "carry_panel": cmeta,
        "binance": bn_meta,
        "arms": [
            {k: v for k, v in r.items() if k != "equity_curve"}
            | {"equity_curve_n": len(r.get("equity_curve") or [])}
            for r in results
        ],
        "arms_full": results,
        "promote": promote,
        "synthetic_baselines": {
            "equal_weight": (alloc.get("synthetic") or {}).get("equal_weight"),
            "erc": (alloc.get("synthetic") or {}).get("erc"),
            "fair_tox_100pct": (alloc.get("synthetic") or {}).get("fair_tox_100pct"),
        },
        "paths": {
            "budget_resim_json": str(Path(args.out_json)),
            "alloc_json": str(alloc_path),
            "equity_png": str(PNG_BUDGET_EQ),
        },
        "note": (
            "Phase A synthetic equity is a capital-split upper bound "
            "(independent books). Phase B is a single-book executable re-sim "
            "under fair_tox mid — upper bound ≠ single-book. Not paper/LIVE."
        ),
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    # Strip heavy curves from thin write? Keep arms_full for notebook; OK size for 2 arms.
    out_json.write_text(json.dumps(payload, default=str, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(11.0, 5.0))
    colors = {"fair_tox": "#7f8c8d", "erc_budget_fair_tox": "#2980b9"}
    for r in results:
        curve = r.get("equity_curve") or []
        if not curve:
            continue
        xs = [(c["ts_ms"] - curve[0]["ts_ms"]) / 3600_000 for c in curve]
        ys = [c["equity_usd"] for c in curve]
        ax.plot(xs, ys, label=r["arm"], lw=1.4, color=colors.get(r["arm"]))
    ax.set_xlabel("hours (holdout)")
    ax.set_ylabel("fee-on equity USD")
    ax.set_title("Budget re-sim: fair_tox vs ERC-scaled composed")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(PNG_BUDGET_EQ, dpi=120)
    plt.close(fig)

    # Append Phase B section to alloc MD
    md_path = MD_ALLOC_OUT
    phase_b = [
        "",
        "## Phase B — budget re-sim (single-book)",
        "",
        f"- Run: {run_ts}",
        f"- Composed: `erc_budget_fair_tox` mid=`fair_tox` "
        f"tilt_frac_eff={composed['tilt_frac_eff']:.6g} "
        f"sign={composed['carry_sign']} clip_scale={composed['clip_scale']}",
        f"- fair_tox fee-on={float(fair.get('fee_on_equity_usd', float('nan'))):.4f} "
        f"mo5={float(fair.get('signed_markout_5s_usd', float('nan'))):.6g} "
        f"TW|Δ|={float(fair.get('inventory_tw_abs', float('nan'))):.6g} "
        f"max|Δ|={float(fair.get('max_abs_net_delta', float('nan'))):.6g}",
        f"- composed fee-on={float(resim.get('fee_on_equity_usd', float('nan'))):.4f} "
        f"mo5={float(resim.get('signed_markout_5s_usd', float('nan'))):.6g} "
        f"TW|Δ|={float(resim.get('inventory_tw_abs', float('nan'))):.6g} "
        f"max|Δ|={float(resim.get('max_abs_net_delta', float('nan'))):.6g}",
        f"- Equal-weight synthetic final equity (upper bound): {ew_eq:.4f}",
        f"- **Promote verdict: {promote['verdict']}** "
        f"{'(diagnostic-only)' if promote.get('diagnostic_only') else ''}",
        f"- Checks: `{json.dumps(promote['checks'])}`",
        "",
        "> Upper bound (Phase A capital-split) ≠ single-book executable (Phase B).",
        "> Research-only — no paper/LIVE promote.",
        "",
        f"- Artifacts: `{out_json}`, `{PNG_BUDGET_EQ}`",
        "",
    ]
    if md_path.is_file():
        md = md_path.read_text(encoding="utf-8")
        marker = "## Phase B — budget re-sim"
        if marker in md:
            md = md.split(marker)[0].rstrip() + "\n"
        md_path.write_text(md + "\n".join(phase_b), encoding="utf-8")

    print(f"Wrote {out_json}")
    print(f"Wrote {PNG_BUDGET_EQ}")
    print(f"PROMOTE {promote['verdict']} — {promote['checks']}")
    for r in results:
        print(
            f"{r['arm']:24s} fee_on={float(r.get('fee_on_equity_usd', float('nan'))):8.4f} "
            f"mo5={float(r.get('signed_markout_5s_usd', float('nan'))):10.6g} "
            f"TW={float(r.get('inventory_tw_abs', float('nan'))):.6g} "
            f"max|Δ|={float(r.get('max_abs_net_delta', float('nan'))):.6g}"
        )
    return 0



if __name__ == "__main__":
    if "--fair-tox-sweep" in sys.argv:
        # Track F: sweep the champion fair_tox arm's own knobs (research-only).
        from run_fair_tox_param_sweep import main as _fair_tox_sweep_main

        argv = [a for a in sys.argv[1:] if a != "--fair-tox-sweep"]
        raise SystemExit(_fair_tox_sweep_main(argv))
    if "--signal-consumer-bakeoff" in sys.argv:
        argv = [a for a in sys.argv[1:] if a != "--signal-consumer-bakeoff"]
        raise SystemExit(main_signal_consumer_bakeoff(argv))
    if "--ridge-visibility" in sys.argv:
        argv = [a for a in sys.argv[1:] if a != "--ridge-visibility"]
        raise SystemExit(main_ridge_visibility(argv))
    if "--ridge-bakeoff" in sys.argv:
        # Strip flag so argparse only sees its own options.
        argv = [a for a in sys.argv[1:] if a != "--ridge-bakeoff"]
        raise SystemExit(main_ridge_bakeoff(argv))
    if "--budget-resim" in sys.argv:
        argv = [a for a in sys.argv[1:] if a != "--budget-resim"]
        raise SystemExit(main_budget_resim(argv))
    if "--carry-on-fair" in sys.argv:
        raise SystemExit(main_carry_on_fair())
    raise SystemExit(main())
