"""Structured exit evaluation for stink inventory (NumPy-friendly helpers).

Modes (``StinkParams.exit_mode``)
---------------------------------
- ``timeout`` — close at horizon (legacy).
- ``hvn_tp`` / ``soft_hvn`` — take-profit at nearest HVN above fill; else timeout.
- ``reclaim_mid`` — TP at ``fill + reclaim_frac * (ref_high - fill)``; else timeout.
- ``fixed_tp`` — take at ``book.tp_px`` (research VA mid / VWAP / POC); else timeout.
- ``trail_from_tp`` — arm trail once price reaches ``book.tp_px``, then trail; else timeout.
- ``trail`` — after +activate bps, trail by ``exit_trail_bps``; else timeout.
  Optional: ``exit_scale_on_activate`` / ``exit_partial_tp_bps`` scale-out;
  ``early_flatten`` kwarg for unarmed flatten.
- ``scale_hvn`` — close ``exit_scale_frac`` at HVN, remainder at timeout.

Hard ``stop_loss`` / fixed fraction ``take_profit`` still apply when set.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .profile import tp_from_hvn_levels
from .stink import StinkParams

EXIT_MODES = (
    "timeout",
    "hvn_tp",
    "reclaim_mid",
    "fixed_tp",
    "trail_from_tp",
    "trail",
    "scale_hvn",
    "soft_hvn",
)


@dataclass(slots=True)
class ExitBook:
    """Mutable per-position exit state."""

    tp_px: float = float("nan")
    peak_px: float = float("nan")
    trail_stop: float = float("nan")
    trail_armed: bool = False
    trail_armed_ts: float = float("nan")
    scaled_out: bool = False
    ref_high_at_fill: float = float("nan")


def _trail_can_fire(
    book: ExitBook,
    *,
    just_armed: bool,
    block_trail_fire_same_eval: bool,
    now: float | None,
    trail_min_armed_s: float,
) -> bool:
    """Whether an armed trail may exit on this eval.

    ``block_trail_fire_same_eval`` blocks the arming poll. ``trail_min_armed_s``
    additionally requires the trail to have been armed for that many seconds
    (needs ``now`` + ``trail_armed_ts``).
    """
    if not book.trail_armed:
        return False
    if just_armed and block_trail_fire_same_eval:
        return False
    min_armed = float(trail_min_armed_s)
    if min_armed <= 0.0:
        return True
    if now is None or not np.isfinite(float(now)):
        return False
    armed_ts = float(book.trail_armed_ts)
    if not np.isfinite(armed_ts):
        return False
    return (float(now) - armed_ts) >= min_armed


def _mark_trail_armed(book: ExitBook, *, now: float | None) -> None:
    book.trail_armed = True
    if now is not None and np.isfinite(float(now)):
        book.trail_armed_ts = float(now)
    elif not np.isfinite(float(book.trail_armed_ts)):
        book.trail_armed_ts = 0.0


@dataclass(frozen=True, slots=True)
class ExitSlice:
    """One exit action (full or partial).

    ``size_frac`` is the fraction of the *current remaining* open size to close.
    For scale-then-timeout on the same bar: first slice uses ``exit_scale_frac``,
    second uses ``1.0`` of what remains.
    """

    reason: str
    px: float
    size_frac: float


def normalize_exit_mode(p: StinkParams) -> str:
    return p.exit_mode.lower().strip()


def exit_gross_bps(fill_px: float, exit_px: float, *, long: bool) -> float:
    """Gross edge in bps at exit price vs entry fill."""
    if long:
        return (float(exit_px) - float(fill_px)) / float(fill_px) * 1e4
    return (float(fill_px) - float(exit_px)) / float(fill_px) * 1e4


def exit_gross_meets_min(
    p: StinkParams, fill_px: float, exit_px: float, *, long: bool
) -> bool:
    """True when exit gross clears ``exit_min_gross_bps`` (or knob is off). SL bypasses at call site."""
    min_bps = p.exit_min_gross_bps
    if min_bps is None or float(min_bps) <= 0:
        return True
    return exit_gross_bps(fill_px, exit_px, long=long) >= float(min_bps)


def trail_gross_bps(fill_px: float, trail_px: float, *, long: bool) -> float:
    """Gross edge in bps at the trail stop vs entry fill."""
    return exit_gross_bps(fill_px, trail_px, long=long)


def trail_gross_meets_min(
    p: StinkParams, fill_px: float, trail_px: float, *, long: bool
) -> bool:
    """True when trail exit gross clears ``exit_min_gross_bps`` (or knob is off)."""
    return exit_gross_meets_min(p, fill_px, trail_px, long=long)


def _fee_gated_slice(
    p: StinkParams, fill_px: float, slc: ExitSlice, *, long: bool
) -> ExitSlice | None:
    """Return slice when fee hurdle passes; ``sl`` always passes."""
    if slc.reason == "sl":
        return slc
    if exit_gross_meets_min(p, fill_px, slc.px, long=long):
        return slc
    return None


def needs_hvn_levels(p: StinkParams) -> bool:
    return normalize_exit_mode(p) in ("hvn_tp", "soft_hvn", "scale_hvn")


def init_exit_book(
    p: StinkParams,
    *,
    fill_px: float,
    ref_high: float,
    hvn_levels_row: np.ndarray | None = None,
    tp_px: float | None = None,
) -> ExitBook:
    """Build exit targets at fill time."""
    mode = normalize_exit_mode(p)
    book = ExitBook(
        peak_px=float(fill_px),
        ref_high_at_fill=float(ref_high) if np.isfinite(ref_high) else float("nan"),
    )
    if tp_px is not None and np.isfinite(tp_px):
        book.tp_px = float(tp_px)
    elif mode in ("hvn_tp", "soft_hvn", "scale_hvn"):
        book.tp_px = tp_from_hvn_levels(
            hvn_levels_row if hvn_levels_row is not None else np.empty(0),
            fill_px,
            min_bps=p.exit_hvn_min_bps,
            max_bps=p.exit_hvn_max_bps,
        )
    elif mode == "reclaim_mid":
        if np.isfinite(ref_high) and ref_high > fill_px:
            book.tp_px = float(
                fill_px + float(p.exit_reclaim_frac) * (ref_high - fill_px)
            )
    return book


def evaluate_exit_with_fill(
    p: StinkParams,
    book: ExitBook,
    *,
    fill_px: float,
    high: float,
    low: float,
    close: float,
    timed_out: bool,
    last: float | None = None,
    early_flatten: bool = False,
    stop_loss_frac: float | None = None,
    exit_trail_activate_bps: float | None = None,
    exit_trail_bps: float | None = None,
    trail_arm_eligible: bool = True,
    block_trail_fire_same_eval: bool = True,
    now: float | None = None,
    trail_min_armed_s: float = 0.0,
) -> list[ExitSlice]:
    """Return zero or more exit slices; mutates ``book`` trail/scale state.

    Bar path: pass OHLC. Live path: pass ``last`` (high/low/close can equal last).
    Priority: hard SL → fixed fraction TP (timeout mode) → structured → timeout.
    ``early_flatten`` (trail only): force flat at close if trail never armed.
    ``exit_trail_activate_bps`` / ``exit_trail_bps`` override params when set
    (live freezes vol-scaled values per fill).
    ``trail_min_armed_s``: once armed, wait this many seconds before trail fire
    (requires ``now``); same-eval arm+fire remains blocked when
    ``block_trail_fire_same_eval``.
    """
    mode = normalize_exit_mode(p)
    trail_act_bps = (
        float(exit_trail_activate_bps)
        if exit_trail_activate_bps is not None
        else float(p.exit_trail_activate_bps)
    )
    trail_bps = (
        float(exit_trail_bps) if exit_trail_bps is not None else float(p.exit_trail_bps)
    )
    px_hi = float(high)
    px_lo = float(low)
    px_cl = float(close)
    if last is not None and np.isfinite(last):
        lx = float(last)
        px_hi = max(px_hi, lx) if np.isfinite(px_hi) else lx
        px_lo = min(px_lo, lx) if np.isfinite(px_lo) else lx
        px_cl = lx

    if not np.isfinite(book.peak_px):
        book.peak_px = float(fill_px)
    if np.isfinite(px_hi):
        book.peak_px = max(float(book.peak_px), px_hi)

    sl_frac = stop_loss_frac if stop_loss_frac is not None else p.stop_loss
    if sl_frac is not None and sl_frac > 0 and np.isfinite(px_lo):
        sl = float(fill_px) * (1.0 - float(sl_frac))
        if px_lo <= sl:
            return [ExitSlice(reason="sl", px=sl, size_frac=1.0)]

    if (
        mode == "timeout"
        and p.take_profit is not None
        and p.take_profit > 0
        and np.isfinite(px_hi)
    ):
        tp_fixed = float(fill_px) * (1.0 + float(p.take_profit))
        if px_hi >= tp_fixed:
            slc = _fee_gated_slice(
                p, fill_px, ExitSlice(reason="tp", px=tp_fixed, size_frac=1.0), long=True
            )
            return [slc] if slc is not None else []

    if mode in ("hvn_tp", "soft_hvn", "reclaim_mid", "fixed_tp"):
        if np.isfinite(book.tp_px) and np.isfinite(px_hi) and px_hi >= book.tp_px:
            if mode == "reclaim_mid":
                reason = "tp_reclaim"
            elif mode == "fixed_tp":
                reason = "tp_mid"
            else:
                reason = "tp_hvn"
            slc = _fee_gated_slice(
                p, fill_px, ExitSlice(reason=reason, px=float(book.tp_px), size_frac=1.0), long=True
            )
            return [slc] if slc is not None else []
        if timed_out:
            slc = _fee_gated_slice(
                p, fill_px, ExitSlice(reason="timeout", px=px_cl, size_frac=1.0), long=True
            )
            return [slc] if slc is not None else []
        return []

    if mode == "trail_from_tp":
        out_m: list[ExitSlice] = []
        just_armed = False
        if (
            trail_arm_eligible
            and not book.trail_armed
            and np.isfinite(book.tp_px)
            and np.isfinite(px_hi)
        ):
            if px_hi >= float(book.tp_px):
                _mark_trail_armed(book, now=now)
                just_armed = True
                book.peak_px = max(float(book.peak_px), float(book.tp_px), px_hi)
        if _trail_can_fire(
            book,
            just_armed=just_armed,
            block_trail_fire_same_eval=block_trail_fire_same_eval,
            now=now,
            trail_min_armed_s=trail_min_armed_s,
        ):
            trail = float(book.peak_px) * (1.0 - float(trail_bps) * 1e-4)
            book.trail_stop = trail
            if np.isfinite(px_lo) and px_lo <= trail:
                slc = _fee_gated_slice(
                    p, fill_px, ExitSlice(reason="trail", px=float(trail), size_frac=1.0), long=True
                )
                if slc is not None:
                    out_m.append(slc)
                    return out_m
        if timed_out:
            slc = _fee_gated_slice(
                p, fill_px, ExitSlice(reason="timeout", px=px_cl, size_frac=1.0), long=True
            )
            if slc is not None:
                out_m.append(slc)
            return out_m
        return out_m

    if mode == "scale_hvn":
        out: list[ExitSlice] = []
        if (
            not book.scaled_out
            and np.isfinite(book.tp_px)
            and np.isfinite(px_hi)
            and px_hi >= book.tp_px
        ):
            frac = float(p.exit_scale_frac)
            book.scaled_out = True
            if frac >= 1.0 - 1e-12:
                slc = _fee_gated_slice(
                    p,
                    fill_px,
                    ExitSlice(reason="tp_hvn", px=float(book.tp_px), size_frac=1.0),
                    long=True,
                )
                return [slc] if slc is not None else []
            slc = _fee_gated_slice(
                p,
                fill_px,
                ExitSlice(reason="scale_hvn", px=float(book.tp_px), size_frac=frac),
                long=True,
            )
            if slc is not None:
                out.append(slc)
        if timed_out:
            slc = _fee_gated_slice(
                p, fill_px, ExitSlice(reason="timeout", px=px_cl, size_frac=1.0), long=True
            )
            if slc is not None:
                out.append(slc)
        return out

    if mode == "trail":
        out_t: list[ExitSlice] = []
        act = float(fill_px) * (1.0 + float(trail_act_bps) * 1e-4)
        # Fixed partial TP (before / independent of trail arm).
        partial_bps = p.exit_partial_tp_bps
        if (
            not book.scaled_out
            and partial_bps is not None
            and float(partial_bps) > 0
            and np.isfinite(px_hi)
        ):
            tp_px = float(fill_px) * (1.0 + float(partial_bps) * 1e-4)
            if px_hi >= tp_px:
                frac = float(p.exit_scale_frac)
                book.scaled_out = True
                if frac >= 1.0 - 1e-12:
                    slc = _fee_gated_slice(
                        p, fill_px, ExitSlice(reason="tp_partial", px=tp_px, size_frac=1.0), long=True
                    )
                    return [slc] if slc is not None else []
                slc = _fee_gated_slice(
                    p, fill_px, ExitSlice(reason="tp_partial", px=tp_px, size_frac=frac), long=True
                )
                if slc is not None:
                    out_t.append(slc)
        just_armed = False
        if trail_arm_eligible and not book.trail_armed and book.peak_px >= act:
            _mark_trail_armed(book, now=now)
            just_armed = True
        if (
            just_armed
            and bool(p.exit_scale_on_activate)
            and not book.scaled_out
        ):
            frac = float(p.exit_scale_frac)
            book.scaled_out = True
            if frac >= 1.0 - 1e-12:
                slc = _fee_gated_slice(
                    p,
                    fill_px,
                    ExitSlice(reason="scale_activate", px=float(act), size_frac=1.0),
                    long=True,
                )
                return [slc] if slc is not None else []
            slc = _fee_gated_slice(
                p,
                fill_px,
                ExitSlice(reason="scale_activate", px=float(act), size_frac=frac),
                long=True,
            )
            if slc is not None:
                out_t.append(slc)
        if _trail_can_fire(
            book,
            just_armed=just_armed,
            block_trail_fire_same_eval=block_trail_fire_same_eval,
            now=now,
            trail_min_armed_s=trail_min_armed_s,
        ):
            trail = float(book.peak_px) * (1.0 - float(trail_bps) * 1e-4)
            book.trail_stop = trail
            if np.isfinite(px_lo) and px_lo <= trail:
                slc = _fee_gated_slice(
                    p, fill_px, ExitSlice(reason="trail", px=float(trail), size_frac=1.0), long=True
                )
                if slc is not None:
                    out_t.append(slc)
                    return out_t
        if early_flatten and not book.trail_armed:
            slc = _fee_gated_slice(
                p, fill_px, ExitSlice(reason="early_flatten", px=px_cl, size_frac=1.0), long=True
            )
            if slc is not None:
                out_t.append(slc)
            return out_t
        if timed_out:
            slc = _fee_gated_slice(
                p, fill_px, ExitSlice(reason="timeout", px=px_cl, size_frac=1.0), long=True
            )
            if slc is not None:
                out_t.append(slc)
            return out_t
        return out_t

    if timed_out:
        slc = _fee_gated_slice(
            p, fill_px, ExitSlice(reason="timeout", px=px_cl, size_frac=1.0), long=True
        )
        return [slc] if slc is not None else []
    return []


__all__ = [
    "EXIT_MODES",
    "ExitBook",
    "ExitSlice",
    "evaluate_exit_with_fill",
    "exit_gross_bps",
    "exit_gross_meets_min",
    "init_exit_book",
    "needs_hvn_levels",
    "normalize_exit_mode",
    "trail_gross_bps",
    "trail_gross_meets_min",
]
