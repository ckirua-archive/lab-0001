"""Join-compatible consumers of the frozen ridge signal (research / sim only).

Prior waves proved the failure mode: under ``QUOTE_MODEL=join_as`` the engine
overwrites L0 with the external BBO *after* the AS reservation is computed, so a
fair-mid offset of <=0.5bps can never change an outbound tick. Every ridge arm
came out byte-identical to its non-ridge twin (see ``RIDGE_VISIBILITY.md``).

This module consumes the same frozen prediction through channels that survive
BBO joining, i.e. everything except the L0 price level itself:

``size``
    Keep joining the BBO, but scale the per-side clip by predicted drift.
    Lean **size**, not price.
``qstar``
    Feed the prediction into the inventory target (band centre), so the engine's
    own hedge-side selection does the leaning.
``pad``
    Step the adverse side *off* the join price by whole ticks (applied after the
    BBO overwrite, which is the only place a price edit survives).
``gate``
    Suppress the side the model says is about to be run over.

Sign convention
---------------
``prediction_bps > 0`` means the mid is forecast to rise over the model horizon.
A maker who gets **lifted** (ask filled) into a rising mid is adversely selected;
a maker who gets **hit** (bid filled) is favoured. So::

    z > 0  ->  adverse side = ask, favourable side = bid
    z < 0  ->  adverse side = bid, favourable side = ask

Normalisation
-------------
``z = clip(prediction_bps / scale_bps, -1, +1)``. ``scale_bps`` must be frozen
from **non-holdout** rows (see :func:`prediction_scale_bps`); the bakeoff uses
the train+validation p90 of ``|prediction|``.

Quote representation
--------------------
Functions operate on the sim harness tuple form ``(layer, price, amount_usd,
reduce_only)`` so they are unit-testable without constructing an engine.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

BP = 1e-4

Quote = tuple[int, float, float, bool]

CONSUMER_CHANNELS = ("size", "qstar", "pad", "gate")


@dataclass(frozen=True)
class ConsumerConfig:
    """Pre-registered parameters for join-compatible signal consumption.

    ``sign`` is the fade/kill control: ``-1.0`` inverts the signal so a
    sign-flipped twin can be run as a noise check. If an inverted arm matches or
    beats the signed arm, the channel is noise regardless of its absolute PnL.
    """

    scale_bps: float = 0.1285
    sign: float = 1.0

    size: bool = False
    size_gain: float = 0.6
    size_floor_mult: float = 0.4
    size_cap_mult: float = 1.6

    qstar: bool = False
    qstar_frac: float = 0.5

    pad: bool = False
    pad_z_floor: float = 0.5
    pad_max_ticks: int = 2

    gate: bool = False
    gate_bps: float = 0.1285

    # Never shrink, pad or gate an inventory-reducing clip: the promote bar caps
    # inventory TW |delta| at 1.2x the reference, and starving the closing side
    # is the classic way to fail it.
    protect_reduce_only: bool = True

    contract_step: float = 10.0
    min_order_usd: float = 10.0

    @property
    def any_enabled(self) -> bool:
        return bool(self.size or self.qstar or self.pad or self.gate)

    @property
    def channels(self) -> tuple[str, ...]:
        return tuple(c for c in CONSUMER_CHANNELS if getattr(self, c))


@dataclass
class ConsumerDiagnostics:
    """Counters proving the consumer actually changed outbound quotes.

    The prior ridge wave reported a forecast PASS while every arm was mechanically
    identical to its twin. ``n_effective`` is the guard against repeating that:
    an arm whose ``n_effective`` is 0 is mute by construction, and its PnL delta
    vs the reference is definitionally 0 rather than evidence about the signal.
    """

    n_calls: int = 0
    n_effective: int = 0
    n_size_bid: int = 0
    n_size_ask: int = 0
    n_pad_bid: int = 0
    n_pad_ask: int = 0
    n_gate_bid: int = 0
    n_gate_ask: int = 0
    n_ro_protected: int = 0
    sum_abs_z: float = 0.0
    sum_bid_usd: float = 0.0
    sum_ask_usd: float = 0.0
    abs_z: list[float] = field(default_factory=list)

    def as_dict(self) -> dict[str, float]:
        n = max(1, self.n_calls)
        out: dict[str, float] = {
            "consumer_n_calls": int(self.n_calls),
            "consumer_n_effective": int(self.n_effective),
            "consumer_frac_effective": self.n_effective / n,
            "consumer_n_size_bid": int(self.n_size_bid),
            "consumer_n_size_ask": int(self.n_size_ask),
            "consumer_n_pad_bid": int(self.n_pad_bid),
            "consumer_n_pad_ask": int(self.n_pad_ask),
            "consumer_n_gate_bid": int(self.n_gate_bid),
            "consumer_n_gate_ask": int(self.n_gate_ask),
            "consumer_n_ro_protected": int(self.n_ro_protected),
            "consumer_mean_abs_z": self.sum_abs_z / n,
            "consumer_sum_bid_usd": float(self.sum_bid_usd),
            "consumer_sum_ask_usd": float(self.sum_ask_usd),
        }
        if self.abs_z:
            arr = np.asarray(self.abs_z, dtype=float)
            out["consumer_abs_z_p50"] = float(np.percentile(arr, 50))
            out["consumer_abs_z_p90"] = float(np.percentile(arr, 90))
            out["consumer_abs_z_p99"] = float(np.percentile(arr, 99))
            out["consumer_frac_z_saturated"] = float(np.mean(arr >= 0.999))
        return out


def prediction_scale_bps(
    predictions_bps: Iterable[float],
    *,
    quantile: float = 0.90,
    floor_bps: float = 1e-4,
) -> float:
    """Frozen ``|prediction|`` quantile used to normalise ``z``.

    Must be called on train/validation rows only. Using holdout rows here would
    leak the evaluation window into the consumer's calibration.
    """
    arr = np.abs(np.asarray(list(predictions_bps), dtype=float))
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float(floor_bps)
    return max(float(floor_bps), float(np.percentile(arr, 100.0 * quantile)))


def signal_z(prediction_bps: float, cfg: ConsumerConfig) -> float:
    """Signed, clipped drift score in ``[-1, +1]`` (``sign`` applies the fade control)."""
    p = float(prediction_bps)
    if not math.isfinite(p):
        return 0.0
    scale = float(cfg.scale_bps)
    if not (math.isfinite(scale) and scale > 0.0):
        return 0.0
    z = (p * float(cfg.sign)) / scale
    return max(-1.0, min(1.0, z))


def signed_prediction_bps(prediction_bps: float, cfg: ConsumerConfig) -> float:
    """Prediction after the fade-control sign, in bps (for the bps-threshold gate)."""
    p = float(prediction_bps)
    if not math.isfinite(p):
        return 0.0
    return p * float(cfg.sign)


def round_amount_usd(
    amount_usd: float, *, contract_step: float = 10.0, min_usd: float = 10.0
) -> float:
    """Round a USD clip to whole contracts, matching ``engine._usd_amount``."""
    con = float(contract_step) if float(contract_step) > 0.0 else 10.0
    raw = abs(float(amount_usd))
    if not math.isfinite(raw):
        return float(min_usd)
    n = max(1, int(round(raw / con)))
    return max(float(min_usd), float(n * con))


def size_multipliers(z: float, cfg: ConsumerConfig) -> tuple[float, float]:
    """``(bid_mult, ask_mult)``; favourable side up, adverse side down.

    ``z > 0`` (mid forecast up) favours the bid.
    """
    g = float(cfg.size_gain)
    lo, hi = float(cfg.size_floor_mult), float(cfg.size_cap_mult)
    bid = min(hi, max(lo, 1.0 + g * z))
    ask = min(hi, max(lo, 1.0 - g * z))
    return bid, ask


def qstar_target_btc(z: float, soft_btc: float, cfg: ConsumerConfig) -> float:
    """Inventory target (band centre) implied by the drift score.

    ``z > 0`` -> want to be long -> positive target net delta. Bounded by
    ``qstar_frac * soft_btc`` so the target can never exceed the soft band and
    trip the absolute ``|net| >= |target| + hard`` fuse on its own.
    """
    soft = max(0.0, float(soft_btc))
    frac = max(0.0, min(1.0, float(cfg.qstar_frac)))
    return float(z) * frac * soft


def pad_ticks(z: float, cfg: ConsumerConfig) -> tuple[int, int]:
    """``(bid_pad_ticks, ask_pad_ticks)`` stepping the adverse side away from BBO.

    Graduated: no pad below ``pad_z_floor``, then one tick per ``pad_z_floor`` of
    ``|z|``, capped at ``pad_max_ticks``.
    """
    floor_z = float(cfg.pad_z_floor)
    if not (math.isfinite(floor_z) and floor_z > 0.0):
        return 0, 0
    az = abs(float(z))
    if az < floor_z:
        return 0, 0
    n = min(int(cfg.pad_max_ticks), int(az // floor_z))
    if n <= 0:
        return 0, 0
    return (0, n) if z > 0.0 else (n, 0)


def gate_sides(prediction_bps: float, cfg: ConsumerConfig) -> tuple[bool, bool]:
    """``(keep_bid, keep_ask)``   drop the side about to be run over.

    Thresholded in **bps** rather than ``z`` so the gate stays tied to the
    economics (expected adverse drift vs the maker half-spread floor) instead of
    to the normalisation constant.
    """
    p = signed_prediction_bps(prediction_bps, cfg)
    thr = abs(float(cfg.gate_bps))
    if not (math.isfinite(thr) and thr > 0.0):
        return True, True
    if p >= thr:
        return True, False
    if p <= -thr:
        return False, True
    return True, True


def _scale_quotes(
    quotes: Sequence[Quote],
    mult: float,
    cfg: ConsumerConfig,
) -> tuple[list[Quote], int, int]:
    """Scale clip sizes; returns ``(quotes, n_changed, n_ro_protected)``."""
    out: list[Quote] = []
    n_changed = 0
    n_ro = 0
    for layer, price, amount, ro in quotes:
        if ro and cfg.protect_reduce_only:
            out.append((layer, price, amount, ro))
            n_ro += 1
            continue
        new_amt = round_amount_usd(
            float(amount) * float(mult),
            contract_step=cfg.contract_step,
            min_usd=cfg.min_order_usd,
        )
        if abs(new_amt - float(amount)) > 1e-9:
            n_changed += 1
        out.append((layer, price, new_amt, ro))
    return out, n_changed, n_ro


def _pad_quotes(
    quotes: Sequence[Quote],
    n_ticks: int,
    tick: float,
    side: str,
    cfg: ConsumerConfig,
) -> tuple[list[Quote], int, int]:
    """Step quotes away from the touch by ``n_ticks``; ``(quotes, n_changed, n_ro)``."""
    out: list[Quote] = []
    n_changed = 0
    n_ro = 0
    if n_ticks <= 0 or not (math.isfinite(tick) and tick > 0.0):
        return list(quotes), 0, 0
    # Away from the touch: bids move down, asks move up.
    delta = -float(n_ticks) * float(tick) if side == "bid" else float(n_ticks) * float(tick)
    for layer, price, amount, ro in quotes:
        if ro and cfg.protect_reduce_only:
            out.append((layer, price, amount, ro))
            n_ro += 1
            continue
        new_px = float(price) + delta
        if new_px <= 0.0:
            out.append((layer, price, amount, ro))
            continue
        out.append((layer, new_px, amount, ro))
        n_changed += 1
    return out, n_changed, n_ro


def _gate_quotes(
    quotes: Sequence[Quote], cfg: ConsumerConfig
) -> tuple[list[Quote], int, int]:
    """Drop a whole side; reduce-only clips survive when protected."""
    if not quotes:
        return [], 0, 0
    if cfg.protect_reduce_only:
        kept = [q for q in quotes if q[3]]
        n_ro = len(kept)
        dropped = len(quotes) - n_ro
        return kept, (1 if dropped else 0), n_ro
    return [], 1, 0


def apply_join_consumer(
    bids: Sequence[Quote],
    asks: Sequence[Quote],
    *,
    prediction_bps: float,
    cfg: ConsumerConfig,
    tick: float,
    diag: ConsumerDiagnostics | None = None,
) -> tuple[list[Quote], list[Quote]]:
    """Apply the enabled join-compatible channels to one quote cycle.

    Order matters: gate first (a suppressed side needs no size or pad), then
    size, then pad. ``qstar`` is not applied here   it is an engine input (band
    centre), not a quote edit; use :func:`qstar_target_btc` before quoting.
    """
    out_b = list(bids)
    out_a = list(asks)
    z = signal_z(prediction_bps, cfg)
    changed = 0

    if diag is not None:
        diag.n_calls += 1
        diag.sum_abs_z += abs(z)
        diag.abs_z.append(abs(z))

    if cfg.gate:
        keep_bid, keep_ask = gate_sides(prediction_bps, cfg)
        if not keep_bid and out_b:
            out_b, n_ch, n_ro = _gate_quotes(out_b, cfg)
            changed += n_ch
            if diag is not None:
                diag.n_gate_bid += n_ch
                diag.n_ro_protected += n_ro
        if not keep_ask and out_a:
            out_a, n_ch, n_ro = _gate_quotes(out_a, cfg)
            changed += n_ch
            if diag is not None:
                diag.n_gate_ask += n_ch
                diag.n_ro_protected += n_ro

    if cfg.size:
        bid_mult, ask_mult = size_multipliers(z, cfg)
        if out_b:
            out_b, n_ch, n_ro = _scale_quotes(out_b, bid_mult, cfg)
            changed += n_ch
            if diag is not None:
                diag.n_size_bid += 1 if n_ch else 0
                diag.n_ro_protected += n_ro
        if out_a:
            out_a, n_ch, n_ro = _scale_quotes(out_a, ask_mult, cfg)
            changed += n_ch
            if diag is not None:
                diag.n_size_ask += 1 if n_ch else 0
                diag.n_ro_protected += n_ro

    if cfg.pad:
        bid_pad, ask_pad = pad_ticks(z, cfg)
        if bid_pad and out_b:
            out_b, n_ch, n_ro = _pad_quotes(out_b, bid_pad, tick, "bid", cfg)
            changed += n_ch
            if diag is not None:
                diag.n_pad_bid += 1 if n_ch else 0
                diag.n_ro_protected += n_ro
        if ask_pad and out_a:
            out_a, n_ch, n_ro = _pad_quotes(out_a, ask_pad, tick, "ask", cfg)
            changed += n_ch
            if diag is not None:
                diag.n_pad_ask += 1 if n_ch else 0
                diag.n_ro_protected += n_ro

    if diag is not None:
        if changed:
            diag.n_effective += 1
        diag.sum_bid_usd += float(sum(q[2] for q in out_b))
        diag.sum_ask_usd += float(sum(q[2] for q in out_a))

    return out_b, out_a


def evaluate_promote(
    cand: dict,
    ref: dict,
    *,
    fill_frac_min: float = 0.75,
    risk_mult: float = 1.2,
    sessions: dict[str, dict] | None = None,
    ref_sessions: dict[str, dict] | None = None,
) -> dict:
    """Strict promote bar vs the ``fair_tox`` champion.

    An arm passes only if it beats ``fair_tox`` on **both** fee-on equity and
    signed 5s markout, keeps at least ``fill_frac_min`` of its fills, holds
    inventory TW |delta|, max |delta| and max drawdown within ``risk_mult``, is
    not mute (``consumer_n_effective > 0``), and improves both holdout UTC
    sessions.
    """

    def _f(d: dict, k: str) -> float:
        try:
            return float(d.get(k, float("nan")))
        except (TypeError, ValueError):
            return float("nan")

    c_eq, r_eq = _f(cand, "fee_on_equity_usd"), _f(ref, "fee_on_equity_usd")
    c_mo, r_mo = _f(cand, "signed_markout_5s_usd"), _f(ref, "signed_markout_5s_usd")
    c_fills, r_fills = _f(cand, "n_fills"), _f(ref, "n_fills")
    c_tw, r_tw = _f(cand, "inventory_tw_abs"), _f(ref, "inventory_tw_abs")
    c_mx, r_mx = _f(cand, "max_abs_net_delta"), _f(ref, "max_abs_net_delta")
    c_dd, r_dd = _f(cand, "max_drawdown_usd"), _f(ref, "max_drawdown_usd")
    n_eff = _f(cand, "consumer_n_effective")

    checks = {
        "fee_on_equity_beats_ref": bool(c_eq > r_eq),
        "signed_mo5_beats_ref": bool(c_mo > r_mo),
        "fills_ge_75pct_ref": bool(
            r_fills <= 0 or c_fills >= fill_frac_min * r_fills
        ),
        "inv_tw_le_1_2x": bool(r_tw <= 0 or c_tw <= risk_mult * r_tw),
        "max_abs_delta_le_1_2x": bool(r_mx <= 0 or c_mx <= risk_mult * r_mx),
        "max_dd_le_1_2x": bool(r_dd <= 0 or c_dd <= risk_mult * r_dd),
        "not_mute": bool(math.isnan(n_eff) or n_eff > 0),
    }

    session_checks: dict[str, bool] = {}
    if sessions and ref_sessions:
        for day, s in sorted(sessions.items()):
            r = ref_sessions.get(day)
            if not r:
                continue
            session_checks[day] = bool(
                float(s.get("fee_on_equity_usd", float("nan")))
                > float(r.get("fee_on_equity_usd", float("nan")))
            )
        if session_checks:
            checks["both_sessions_improve"] = all(session_checks.values())

    failed = [k for k, v in checks.items() if not v]
    verdict = "PASS" if not failed else "FAIL"
    return {
        "verdict": verdict,
        "checks": checks,
        "failed": failed,
        "session_checks": session_checks,
        "deltas": {
            "d_fee_on_equity_usd": c_eq - r_eq,
            "d_signed_markout_5s_usd": c_mo - r_mo,
            "fills_ratio_vs_ref": (c_fills / r_fills) if r_fills else float("nan"),
            "inv_tw_ratio_vs_ref": (c_tw / r_tw) if r_tw else float("nan"),
            "max_abs_delta_ratio_vs_ref": (c_mx / r_mx) if r_mx else float("nan"),
            "max_dd_ratio_vs_ref": (c_dd / r_dd) if r_dd else float("nan"),
        },
    }
