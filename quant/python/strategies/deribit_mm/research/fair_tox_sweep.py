"""fair_tox own-knob sweep: specs, per-session accounting, promote bar.

Research-only helper for ``run_carry_target_mm_sim.py --fair-tox-sweep``. The
champion arm ``fair_tox`` (join_as + Cartea + XS/Cont-phi + fair_full +
toxicity, carry OFF) had never had its *own* knobs swept -- only its presence
vs other mids. This module defines that sweep.

Knob reality check (read from code, not assumed)
------------------------------------------------
``fair_tox`` runs ``quote_model=join_as`` with ``max_layers=1``. In
``engine._fill_quotes_as`` the single L0 price is **overwritten** by
``_join_bbo_bid`` / ``_join_bbo_ask`` after the ladder is built. Everything that
only moves the AS reservation or the base half-spread therefore cannot change an
L0 quote price, and is expected to be a **flat (muted) knob**:

- fair_mid composition: ``bn_alpha``, ``eta_bps``, ``inv_gamma``, EMA halflife
- AS reservation: ``gamma``, ``kappa``, ``q_cap``, ``max_shift_bps``
- toxicity ``widen_bps`` (width only), ``book_join_buffer_bps``
- toxicity ``no_trade_score`` -- in ``gate_mode="ar"`` it only relabels the
  reason / adds a token widen; the side-pause is gated by ``widen_score``
- toxicity ``gate_quantile`` -- ``engine._toxicity_adjust`` never passes
  ``abs_pred_history``, so ``gate_threshold`` always returns the ``gate_abs``
  floor

Knobs that *can* move fair_tox fills:

- toxicity side-pause gates: ``widen_score``, ``gate_abs``, ``window_s``,
  ``jump_bps``, ``imbalance``, ``min_prints``, feature weights, ``gate_mode``
- clip / capacity: ``pct_qty_base_bps``, ``clip_scale`` (equity), band scales
- fee floor: ``mkt_impact_bps`` feeds ``_join_bbo_*`` step-outside -> real price
- structure: ``max_layers`` > 1 un-mutes the ladder (and with it every knob
  above), ``layer_step_bps``, ``size_growth``

The muted knobs are kept in the sweep as **negative controls**: if any of them
moves fee-on equity, the reading above is wrong and the memo must say so.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd

BP = 1e-4

# Promote bar (frozen before the run; applied strictly).
MIN_FILL_FRAC = 0.75
MAX_RISK_RATIO = 1.2
MAX_FUSE_ABS_INCREASE = 0.02

PRIMARY_METRICS = ("fee_on_equity_usd", "signed_markout_5s_usd")
# A "win" whose relative margin is below this on any scope is almost certainly
# tape noise rather than a real edge. It does not change the verdict (the bar is
# a strict inequality) but it is surfaced so the memo cannot quietly promote a
# rounding artefact.
NOISE_MARGIN_REL = 0.01
GUARDRAIL_MAX_RATIO = (
    "inventory_tw_abs",
    "max_abs_net_delta",
    "max_drawdown_usd",
)

SESSION_REPORT_KEYS = (
    "fee_on_equity_usd",
    "gross_spread_capture_usd",
    "fees_paid_usd",
    "inventory_mtm_usd",
    "cash_usd",
    "max_drawdown_usd",
    "signed_markout_1s_usd",
    "signed_markout_5s_usd",
    "signed_markout_30s_usd",
    "signed_markout_1s_bps_mean",
    "signed_markout_5s_bps_mean",
    "signed_markout_30s_bps_mean",
    "n_fills",
    "fill_ratio",
    "n_quote_attempts",
    "inventory_tw_abs",
    "max_abs_net_delta",
    "hard_fuse_rate",
    "n_hard_fuse",
)


@dataclass(frozen=True)
class KnobSpec:
    """One tunable knob of the fair_tox path.

    Attributes:
        name: sweep-facing knob id (also the JSON key).
        group: coarse family for the memo tables.
        default: frozen fair_tox value.
        values: coarse OFAT grid (default excluded when building arms).
        env: ``DERIBIT_MM_*`` key, when the knob is env-driven.
        arm_field: ``Arm`` dataclass field, when the knob is a harness field.
        expected_live: False when code reading says the knob cannot move an L0
            quote in the join_as / max_layers=1 path (negative control).
        note: why it is (or is not) expected to bite.
    """

    name: str
    group: str
    default: float | int | str
    values: tuple[float | int | str, ...]
    env: str | None = None
    arm_field: str | None = None
    expected_live: bool = True
    note: str = ""

    def __post_init__(self) -> None:
        if self.env is None and self.arm_field is None:
            raise ValueError(f"knob {self.name!r} needs env or arm_field")
        if self.env is not None and self.arm_field is not None:
            raise ValueError(f"knob {self.name!r} cannot set both env and arm_field")

    def off_default(self) -> tuple[float | int | str, ...]:
        """Grid values excluding the frozen default (no duplicate base run)."""
        return tuple(v for v in self.values if not same_value(v, self.default))


def same_value(a: Any, b: Any) -> bool:
    """Type-tolerant equality for knob values (str knobs vs numeric knobs)."""
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)
    except (TypeError, ValueError):
        return a == b


# --- Knob table -----------------------------------------------------------
# Defaults mirror the frozen fair_tox arm: ToxicityConfig defaults, FairMidConfig
# with BN_ALPHA=0.5 / ETA_BPS=0.5 / inv_gamma=AS_GAMMA_JOIN, AS gamma=0.1,
# kappa=5000, EngineConfig(max_layers=1, pct_qty_base=50bps, mkt_impact=1bp).
KNOBS: tuple[KnobSpec, ...] = (
    # --- toxicity: the live lever (side pause) ---
    KnobSpec(
        "tox_widen_score",
        "toxicity_gate",
        0.40,
        (0.20, 0.30, 0.40, 0.50, 0.60, 0.75),
        env="DERIBIT_MM_TOXICITY_WIDEN_SCORE",
        note="score floor for widen AND side pause (ar mode) -- primary lever",
    ),
    KnobSpec(
        "tox_gate_abs",
        "toxicity_gate",
        0.35,
        (0.15, 0.25, 0.35, 0.45, 0.60),
        env="DERIBIT_MM_TOXICITY_GATE_ABS",
        note="abs(pred) floor; effective threshold (quantile path never fed)",
    ),
    KnobSpec(
        "tox_window_s",
        "toxicity_features",
        3.0,
        (1.0, 2.0, 3.0, 5.0, 10.0),
        env="DERIBIT_MM_TOXICITY_WINDOW_S",
        note="feature window for ret / imbalance / flow",
    ),
    KnobSpec(
        "tox_jump_bps",
        "toxicity_features",
        2.0,
        (1.0, 2.0, 4.0, 8.0),
        env="DERIBIT_MM_TOXICITY_JUMP_BPS",
        note="ret_1 tanh normaliser -> pred magnitude",
    ),
    KnobSpec(
        "tox_imbalance",
        "toxicity_features",
        0.55,
        (0.35, 0.45, 0.55, 0.70, 0.85),
        env="DERIBIT_MM_TOXICITY_IMBALANCE",
        note="score mapping breakpoint",
    ),
    KnobSpec(
        "tox_min_prints",
        "toxicity_features",
        3,
        (1, 2, 3, 5, 8),
        env="DERIBIT_MM_TOXICITY_MIN_PRINTS",
        note="min prints before the gate may fire",
    ),
    KnobSpec(
        "tox_ret_weight",
        "toxicity_weights",
        0.40,
        (0.20, 0.40, 0.60, 0.80),
        env="DERIBIT_MM_TOXICITY_RET_WEIGHT",
        note="AR compact-set weight on ret_1 (renormalised)",
    ),
    KnobSpec(
        "tox_flow_weight",
        "toxicity_weights",
        0.30,
        (0.10, 0.30, 0.50, 0.70),
        env="DERIBIT_MM_TOXICITY_FLOW_WEIGHT",
        note="AR compact-set weight on signed flow",
    ),
    KnobSpec(
        "tox_gate_mode",
        "toxicity_gate",
        "ar",
        ("ar", "legacy"),
        env="DERIBIT_MM_TOXICITY_GATE_MODE",
        note="ar side-filter vs legacy continuation gate",
    ),
    # --- size / capacity ---
    KnobSpec(
        "clip_pct_qty_base_bps",
        "size",
        50.0,
        (25.0, 50.0, 100.0, 200.0),
        arm_field="pct_qty_base_bps",
        note="base clip = pct_qty_base * equity (real size lever)",
    ),
    KnobSpec(
        "clip_scale",
        "size",
        1.0,
        (0.5, 1.0, 2.0),
        arm_field="clip_scale",
        note="scales quoted equity and soft band together",
    ),
    # --- inventory bands ---
    KnobSpec(
        "soft_band_frac",
        "inventory",
        0.6,
        (0.3, 0.45, 0.6, 0.8, 1.0),
        env="DERIBIT_MM_SOFT_NET_DELTA_FRAC",
        note="soft band as frac of hard fuse -> XS hedge / RO behaviour",
    ),
    KnobSpec(
        "hard_scale",
        "inventory",
        1.0,
        (0.5, 1.0, 2.0),
        arm_field="hard_scale",
        note="scales hard net-delta fuse (and soft band with it)",
    ),
    # --- fee floor / width that survives the BBO join ---
    KnobSpec(
        "mkt_impact_bps",
        "width",
        1.0,
        (0.0, 0.5, 1.0, 2.0, 4.0),
        arm_field="mkt_impact_bps",
        note="fee floor in _join_bbo_* step-outside -> real L0 price lever",
    ),
    # --- structure: un-mutes the ladder ---
    KnobSpec(
        "max_layers",
        "structure",
        1,
        (1, 2, 3),
        arm_field="max_layers",
        note="join_as L0 is BBO-overwritten; L1+ come from the AS ladder",
    ),
    KnobSpec(
        "layer_step_bps",
        "structure",
        1.0,
        (0.5, 1.0, 2.0, 4.0),
        arm_field="layer_step_bps",
        expected_live=False,
        note="no effect at max_layers=1 (only one layer exists)",
    ),
    # --- negative controls: muted by the L0 BBO overwrite ---
    KnobSpec(
        "fair_bn_alpha",
        "control_fair_mid",
        0.5,
        (0.0, 0.25, 0.5, 0.75, 1.0),
        env="DERIBIT_MM_FAIR_MID_BN_ALPHA",
        expected_live=False,
        note="control: fair mid feeds reservation only -> L0 overwritten",
    ),
    KnobSpec(
        "fair_eta_bps",
        "control_fair_mid",
        0.5,
        (0.0, 0.5, 2.0, 5.0),
        env="DERIBIT_MM_FAIR_MID_ETA_BPS",
        expected_live=False,
        note="control: Cartea mu term in fair mid",
    ),
    KnobSpec(
        "fair_inv_gamma",
        "control_fair_mid",
        0.1,
        (0.0, 0.1, 1.0, 10.0),
        env="DERIBIT_MM_FAIR_MID_INV_GAMMA",
        expected_live=False,
        note="control: inventory skew inside fair mid",
    ),
    KnobSpec(
        "as_gamma",
        "control_as",
        0.1,
        (0.01, 0.1, 1.0, 10.0),
        arm_field="gamma",
        expected_live=False,
        note="control: AS risk aversion -> reservation only under join_as",
    ),
    KnobSpec(
        "as_q_cap",
        "control_as",
        2.0,
        (0.5, 2.0, 8.0),
        env="DERIBIT_MM_AS_Q_CAP",
        expected_live=False,
        note="control: inventory clamp before reservation",
    ),
    KnobSpec(
        "tox_widen_bps",
        "control_toxicity",
        2.0,
        (0.0, 1.0, 2.0, 5.0, 10.0),
        env="DERIBIT_MM_TOXICITY_WIDEN_BPS",
        expected_live=False,
        note="control: widen is width-only -> erased by BBO join at L0",
    ),
    KnobSpec(
        "tox_no_trade_score",
        "control_toxicity",
        0.75,
        (0.40, 0.60, 0.75, 0.95),
        env="DERIBIT_MM_TOXICITY_NO_TRADE_SCORE",
        expected_live=False,
        note="control: ar mode only relabels reason / token widen",
    ),
    KnobSpec(
        "tox_gate_quantile",
        "control_toxicity",
        0.50,
        (0.0, 0.5, 0.9),
        env="DERIBIT_MM_TOXICITY_GATE_QUANTILE",
        expected_live=False,
        note="control: engine never passes abs_pred_history",
    ),
)

KNOBS_BY_NAME: dict[str, KnobSpec] = {k.name: k for k in KNOBS}


def knob(name: str) -> KnobSpec:
    try:
        return KNOBS_BY_NAME[name]
    except KeyError as exc:
        raise KeyError(f"unknown knob {name!r}; have {sorted(KNOBS_BY_NAME)}") from exc


def default_config() -> dict[str, Any]:
    """Frozen fair_tox knob vector."""
    return {k.name: k.default for k in KNOBS}


def knob_groups() -> list[str]:
    seen: list[str] = []
    for k in KNOBS:
        if k.group not in seen:
            seen.append(k.group)
    return seen


# --- Arm construction -----------------------------------------------------


def fmt_value(v: Any) -> str:
    """Compact env / label rendering of a knob value."""
    if isinstance(v, str):
        return v
    f = float(v)
    if f.is_integer() and abs(f) < 1e15:
        return str(int(f))
    return f"{f:g}"


def diff_from_default(config: dict[str, Any]) -> dict[str, Any]:
    """Knobs in ``config`` that differ from the frozen default."""
    return {
        name: val
        for name, val in config.items()
        if not same_value(val, knob(name).default)
    }


def arm_name(config: dict[str, Any], *, base_name: str = "fair_tox") -> str:
    """Stable arm id from the knobs that differ from the frozen default."""
    diffs = diff_from_default(config)
    if not diffs:
        return base_name
    body = ",".join(f"{n}={fmt_value(diffs[n])}" for n in sorted(diffs))
    return f"{base_name}[{body}]"


def apply_config(base_arm: Any, config: dict[str, Any], *, name: str | None = None) -> Any:
    """Return a copy of ``base_arm`` with ``config`` applied.

    ``base_arm`` is a ``run_carry_target_mm_sim.Arm``; passed in by the caller so
    this module stays importable without the sim harness. Only knobs that differ
    from their frozen default are written, so an OFAT arm differs from base
    ``fair_tox`` in exactly one place.
    """
    from dataclasses import replace as _replace

    env: dict[str, str] = dict(getattr(base_arm, "env_overrides", None) or {})
    fields: dict[str, Any] = {}
    for kname, val in diff_from_default(config).items():
        spec = knob(kname)
        if spec.env is not None:
            env[spec.env] = fmt_value(val)
        else:
            fields[str(spec.arm_field)] = (
                int(val) if spec.arm_field == "max_layers" else float(val)
            )
    fields["env_overrides"] = env or None
    fields["name"] = name or arm_name(config)
    diffs = diff_from_default(config)
    fields["notes"] = "fair_tox knob sweep: " + (
        ", ".join(f"{n}={fmt_value(diffs[n])}" for n in sorted(diffs))
        or "frozen default"
    )
    return _replace(base_arm, **fields)


def ofat_configs(
    knob_names: Sequence[str] | None = None,
) -> list[tuple[str, Any, dict[str, Any]]]:
    """One-factor-at-a-time configs around the frozen default.

    Returns ``(knob_name, value, config)`` triples; the base default config is
    **not** included (the caller runs it once as the reference arm).
    """
    names = list(knob_names) if knob_names else [k.name for k in KNOBS]
    base = default_config()
    out: list[tuple[str, Any, dict[str, Any]]] = []
    for n in names:
        spec = knob(n)
        for v in spec.off_default():
            cfg = dict(base)
            cfg[n] = v
            out.append((n, v, cfg))
    return out


def grid_configs(axes: dict[str, Sequence[Any]]) -> list[dict[str, Any]]:
    """Full-factorial refinement grid over ``axes`` (defaults elsewhere)."""
    base = default_config()
    combos: list[dict[str, Any]] = [dict(base)]
    for name, values in axes.items():
        knob(name)  # validate
        nxt: list[dict[str, Any]] = []
        for cfg in combos:
            for v in values:
                c = dict(cfg)
                c[name] = v
                nxt.append(c)
        combos = nxt
    seen: set[tuple] = set()
    uniq: list[dict[str, Any]] = []
    for cfg in combos:
        key = tuple(sorted((k, fmt_value(v)) for k, v in cfg.items()))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(cfg)
    return uniq


# --- Per-session accounting ----------------------------------------------


def utc_date(ts_ms: int | float) -> str:
    return datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=timezone.utc).strftime(
        "%Y-%m-%d"
    )


def session_windows(path_df: pd.DataFrame) -> list[tuple[str, int, int]]:
    """UTC-day sessions covered by an equity path: ``(label, t0_ms, t1_ms)``."""
    if path_df is None or len(path_df) == 0 or "ts_ms" not in path_df.columns:
        return []
    ts = path_df["ts_ms"].to_numpy(dtype=np.int64)
    labels = np.array([utc_date(t) for t in ts])
    out: list[tuple[str, int, int]] = []
    for lab in pd.unique(labels):
        sel = labels == lab
        out.append((str(lab), int(ts[sel].min()), int(ts[sel].max())))
    out.sort(key=lambda r: r[1])
    return out


def _delta(series: pd.Series) -> float:
    if series is None or len(series) == 0:
        return float("nan")
    return float(series.iloc[-1]) - float(series.iloc[0])


def _tw_abs(ts: np.ndarray, net: np.ndarray) -> float:
    if len(ts) < 2:
        return float(abs(net[0])) if len(net) else 0.0
    dt = np.clip(np.diff(ts.astype(float)), 0.0, None)
    denom = max(dt.sum(), 1.0)
    return float(np.sum(np.abs(net[:-1]) * dt) / denom)


def session_metrics(
    path_df: pd.DataFrame,
    fill_df: pd.DataFrame,
    books: pd.DataFrame,
    *,
    t0_ms: int,
    t1_ms: int,
    markout_fn: Callable[..., dict[float, list[float]]] | None = None,
    markout_bps_fn: Callable[..., dict[float, list[float]]] | None = None,
) -> dict[str, Any]:
    """Conventional decomposition restricted to ``[t0_ms, t1_ms]``.

    Equity / fees / cash are **deltas** across the session (the path level is
    cumulative from the start of the holdout), so ``fee_on_equity_usd`` is the
    session's fee-on PnL contribution. Markouts / fills / inventory stats are
    computed on the session slice only.
    """
    from ridge_sim_accounting import (
        signed_fill_markouts_bps,
        signed_fill_markouts_usd,
    )

    mo_usd_fn = markout_fn or signed_fill_markouts_usd
    mo_bps_fn = markout_bps_fn or signed_fill_markouts_bps

    out: dict[str, Any] = {
        "t0_ms": int(t0_ms),
        "t1_ms": int(t1_ms),
        "session": utc_date(t0_ms),
    }

    p = (
        path_df[(path_df["ts_ms"] >= int(t0_ms)) & (path_df["ts_ms"] <= int(t1_ms))]
        .sort_values("ts_ms")
        if path_df is not None and len(path_df)
        else pd.DataFrame()
    )
    if len(p) == 0:
        return {**out, **{k: float("nan") for k in SESSION_REPORT_KEYS}}

    eq = p["equity_usd"].to_numpy(dtype=float)
    fee_on = float(eq[-1] - eq[0])
    fees = _delta(p["fees_paid_usd"]) if "fees_paid_usd" in p.columns else float("nan")
    cash = _delta(p["cash_usd"]) if "cash_usd" in p.columns else float("nan")
    inv_mtm = fee_on - cash if math.isfinite(cash) else float("nan")

    out["fee_on_equity_usd"] = fee_on
    out["fees_paid_usd"] = fees
    out["cash_usd"] = cash
    out["inventory_mtm_usd"] = inv_mtm
    out["gross_spread_capture_usd"] = (
        fee_on + fees if math.isfinite(fees) else float("nan")
    )
    peak = np.maximum.accumulate(eq)
    out["max_drawdown_usd"] = float(np.max(peak - eq)) if len(eq) else 0.0

    net = p["portfolio_net_delta"].to_numpy(dtype=float)
    ts = p["ts_ms"].to_numpy(dtype=np.int64)
    out["inventory_tw_abs"] = _tw_abs(ts, net)
    out["max_abs_net_delta"] = float(np.max(np.abs(net))) if len(net) else 0.0

    n_quote = (
        _delta(p["n_quote_attempts"])
        if "n_quote_attempts" in p.columns
        else float("nan")
    )
    n_fuse = _delta(p["n_hard_fuse"]) if "n_hard_fuse" in p.columns else float("nan")
    out["n_quote_attempts"] = int(n_quote) if math.isfinite(n_quote) else 0
    out["n_hard_fuse"] = int(n_fuse) if math.isfinite(n_fuse) else 0
    out["hard_fuse_rate"] = (
        float(n_fuse) / float(n_quote)
        if math.isfinite(n_quote) and n_quote > 0
        else 0.0
    )

    f = (
        fill_df[(fill_df["ts_ms"] >= int(t0_ms)) & (fill_df["ts_ms"] <= int(t1_ms))]
        if fill_df is not None and len(fill_df)
        else pd.DataFrame()
    )
    out["n_fills"] = int(len(f))
    out["fill_ratio"] = (
        float(len(f)) / float(n_quote)
        if math.isfinite(n_quote) and n_quote > 0
        else float("nan")
    )
    mo_usd = mo_usd_fn(f, books)
    mo_bps = mo_bps_fn(f, books)
    for h in (1.0, 5.0, 30.0):
        tag = int(h)
        vals = mo_usd.get(h, [])
        out[f"signed_markout_{tag}s_usd"] = (
            float(np.mean(vals)) if vals else float("nan")
        )
        vb = mo_bps.get(h, [])
        out[f"signed_markout_{tag}s_bps_mean"] = (
            float(np.mean(vb)) if vb else float("nan")
        )
    return out


def split_sessions(
    met: dict[str, Any],
    books: pd.DataFrame,
    *,
    windows: Sequence[tuple[str, int, int]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Per-UTC-session metrics for an arm result carrying _path_df / _fill_df."""
    path_df = met.get("_path_df")
    fill_df = met.get("_fill_df")
    if path_df is None:
        return {}
    wins = list(windows) if windows is not None else session_windows(path_df)
    return {
        lab: session_metrics(path_df, fill_df, books, t0_ms=t0, t1_ms=t1)
        for lab, t0, t1 in wins
    }


# --- Promote bar ----------------------------------------------------------


def _ratio(cand: float, base: float) -> float:
    if not math.isfinite(cand) or not math.isfinite(base):
        return float("nan")
    if base == 0.0:
        return 1.0 if cand == 0.0 else float("inf")
    return cand / base


def evaluate_promote(
    cand: dict[str, Any],
    base: dict[str, Any],
    cand_sessions: dict[str, dict[str, Any]],
    base_sessions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Strict promote bar for a sweep config vs default fair_tox.

    PASS requires, on **every** shared session and on the full holdout:

    1. higher fee-on equity than default
    2. higher signed 5s markout than default
    3. fills >= 75% of default
    4. inventory TW abs-delta / max abs-delta / max drawdown <= 1.2x default
    5. hard-fuse rate <= default + 2pp

    Improving one session but not the other is reported as ``SINGLE_SESSION``
    (curve-fit suspect), never PASS.
    """
    scopes: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {"full": (cand, base)}
    shared = [s for s in sorted(cand_sessions) if s in base_sessions]
    for s in shared:
        scopes[s] = (cand_sessions[s], base_sessions[s])

    checks: dict[str, dict[str, Any]] = {}
    for scope, (c, b) in scopes.items():
        row: dict[str, Any] = {}
        for m in PRIMARY_METRICS:
            cv = float(c.get(m, float("nan")))
            bv = float(b.get(m, float("nan")))
            ok = bool(math.isfinite(cv) and math.isfinite(bv) and cv > bv)
            rel = (
                (cv - bv) / abs(bv)
                if math.isfinite(cv) and math.isfinite(bv) and bv != 0.0
                else float("nan")
            )
            row[m] = {
                "cand": cv,
                "base": bv,
                "delta": cv - bv,
                "rel_delta": rel,
                "pass": ok,
                "noise_margin": bool(
                    ok and math.isfinite(rel) and rel < NOISE_MARGIN_REL
                ),
            }
        cf = float(c.get("n_fills", 0) or 0)
        bf = float(b.get("n_fills", 0) or 0)
        row["n_fills"] = {
            "cand": cf,
            "base": bf,
            "frac": _ratio(cf, bf),
            "pass": bool(bf <= 0 or cf >= MIN_FILL_FRAC * bf),
        }
        for m in GUARDRAIL_MAX_RATIO:
            cv = float(c.get(m, float("nan")))
            bv = float(b.get(m, float("nan")))
            r = _ratio(cv, bv)
            row[m] = {
                "cand": cv,
                "base": bv,
                "ratio": r,
                "pass": bool(math.isfinite(r) and r <= MAX_RISK_RATIO),
            }
        cfz = float(c.get("hard_fuse_rate", 0.0) or 0.0)
        bfz = float(b.get("hard_fuse_rate", 0.0) or 0.0)
        row["hard_fuse_rate"] = {
            "cand": cfz,
            "base": bfz,
            "pass": bool(cfz <= bfz + MAX_FUSE_ABS_INCREASE),
        }
        checks[scope] = row

    guard_keys = ("n_fills", *GUARDRAIL_MAX_RATIO, "hard_fuse_rate")

    def _all(scope: str, keys: Iterable[str]) -> bool:
        return all(bool(checks[scope][k]["pass"]) for k in keys)

    primary_by_scope = {s: _all(s, PRIMARY_METRICS) for s in checks}
    guards_by_scope = {s: _all(s, guard_keys) for s in checks}

    session_primary = [primary_by_scope[s] for s in shared]
    all_primary = all(primary_by_scope.values())
    all_guards = all(guards_by_scope.values())

    if all_primary and all_guards:
        verdict = "PASS"
    elif shared and any(session_primary) and not all(session_primary):
        verdict = "SINGLE_SESSION"
    else:
        verdict = "FAIL"

    reasons: list[str] = []
    for scope in checks:
        if not primary_by_scope[scope]:
            bad = [m for m in PRIMARY_METRICS if not checks[scope][m]["pass"]]
            reasons.append(f"{scope}: primary {'/'.join(bad)}")
        if not guards_by_scope[scope]:
            bad = [k for k in guard_keys if not checks[scope][k]["pass"]]
            reasons.append(f"{scope}: guard {'/'.join(bad)}")

    noise_scopes = sorted(
        s
        for s in checks
        if any(checks[s][m].get("noise_margin") for m in PRIMARY_METRICS)
    )
    return {
        "verdict": verdict,
        "sessions": shared,
        "primary_by_scope": primary_by_scope,
        "guards_by_scope": guards_by_scope,
        "checks": checks,
        "reasons": reasons,
        "noise_suspect": bool(verdict == "PASS" and noise_scopes),
        "noise_scopes": noise_scopes,
        "min_primary_rel_margin": min(
            (
                float(checks[s][m].get("rel_delta", float("nan")))
                for s in checks
                for m in PRIMARY_METRICS
                if math.isfinite(float(checks[s][m].get("rel_delta", float("nan"))))
            ),
            default=float("nan"),
        ),
        "rule": {
            "min_fill_frac": MIN_FILL_FRAC,
            "max_risk_ratio": MAX_RISK_RATIO,
            "max_fuse_abs_increase": MAX_FUSE_ABS_INCREASE,
            "primary_metrics": list(PRIMARY_METRICS),
            "guardrails": list(GUARDRAIL_MAX_RATIO),
            "requires_all_sessions": True,
            "noise_margin_rel": NOISE_MARGIN_REL,
        },
    }


# --- Response-curve diagnostics ------------------------------------------


def response_stats(
    values: Sequence[Any],
    metric: Sequence[float],
    *,
    default_value: Any = None,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Flatness / peakiness of one knob's response curve.

    ``n_distinct`` counts distinct metric outcomes (within ``tol``): a muted
    knob collapses to 1 and is reported as ``flat``. ``peak_over_spread``
    compares the best-vs-median gap to the curve's own spread, which is the
    honest way to say "this optimum is one noisy point".
    """
    arr = np.asarray([float(m) for m in metric], dtype=float)
    ok = np.isfinite(arr)
    out: dict[str, Any] = {"n_points": int(len(arr)), "n_finite": int(ok.sum())}
    if ok.sum() == 0:
        return {**out, "flat": True, "n_distinct": 0}

    v = arr[ok]
    vals = [values[i] for i in range(len(values)) if ok[i]]
    uniq: list[float] = []
    for x in v:
        if not any(abs(x - u) <= tol for u in uniq):
            uniq.append(float(x))
    best_i = int(np.argmax(v))
    worst_i = int(np.argmin(v))
    med = float(np.median(v))
    spread = float(np.max(v) - np.min(v))
    out.update(
        {
            "n_distinct": len(uniq),
            "flat": len(uniq) <= 1,
            "min": float(np.min(v)),
            "max": float(np.max(v)),
            "median": med,
            "mean": float(np.mean(v)),
            "std": float(np.std(v)),
            "spread": spread,
            "best_value": vals[best_i],
            "best_metric": float(v[best_i]),
            "worst_value": vals[worst_i],
            "worst_metric": float(v[worst_i]),
            "peak_over_spread": (
                float((v[best_i] - med) / spread) if spread > tol else 0.0
            ),
        }
    )
    if default_value is not None:
        for i, val in enumerate(vals):
            if same_value(val, default_value):
                out["default_metric"] = float(v[i])
                out["best_minus_default"] = float(v[best_i] - v[i])
                break
    return out


def _sort_key(v: Any) -> tuple[int, float, str]:
    try:
        return (0, float(v), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(v))


def summarize_ofat(
    rows: Sequence[dict[str, Any]],
    *,
    metric: str = "fee_on_equity_usd",
    session_labels: Sequence[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Per-knob response stats on the full window and each session.

    ``rows`` are sweep records with ``knob``, ``value``, ``full`` metrics and
    ``sessions`` maps (the shape written to the sweep JSON).
    """
    by_knob: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_knob.setdefault(str(r["knob"]), []).append(r)
    out: dict[str, dict[str, Any]] = {}
    for kname, items in by_knob.items():
        items = sorted(items, key=lambda r: _sort_key(r["value"]))
        spec = KNOBS_BY_NAME.get(kname)
        vals = [r["value"] for r in items]
        entry: dict[str, Any] = {
            "group": spec.group if spec else "",
            "expected_live": bool(spec.expected_live) if spec else True,
            "note": spec.note if spec else "",
            "default": spec.default if spec else None,
            "values": vals,
            "full": response_stats(
                vals,
                [float(r.get("full", {}).get(metric, float("nan"))) for r in items],
                default_value=spec.default if spec else None,
            ),
        }
        for lab in session_labels or []:
            entry[f"session::{lab}"] = response_stats(
                vals,
                [
                    float(
                        (r.get("sessions", {}).get(lab, {}) or {}).get(
                            metric, float("nan")
                        )
                    )
                    for r in items
                ],
                default_value=spec.default if spec else None,
            )
        out[kname] = entry
    return out


__all__ = [
    "KNOBS",
    "KNOBS_BY_NAME",
    "KnobSpec",
    "MAX_FUSE_ABS_INCREASE",
    "MAX_RISK_RATIO",
    "MIN_FILL_FRAC",
    "SESSION_REPORT_KEYS",
    "apply_config",
    "arm_name",
    "default_config",
    "diff_from_default",
    "evaluate_promote",
    "fmt_value",
    "grid_configs",
    "knob",
    "knob_groups",
    "ofat_configs",
    "response_stats",
    "same_value",
    "session_metrics",
    "session_windows",
    "split_sessions",
    "summarize_ofat",
    "utc_date",
]
