"""Short-side structured exits (mirror of long trail / timeout)."""

from __future__ import annotations

import numpy as np

from stink_quoter.strategy.exit_logic import (
    ExitBook,
    ExitSlice,
    _fee_gated_slice,
    _mark_trail_armed,
    _trail_can_fire,
)
from stink_quoter.strategy.stink import StinkParams


def init_short_exit_book(
    p: StinkParams,
    *,
    fill_px: float,
    ref_low: float,
    tp_px: float | None = None,
) -> ExitBook:
    """Trail uses trough (stored in peak_px as best favorable extreme for shorts)."""
    book = ExitBook(
        peak_px=float(fill_px),  # trough for shorts
        ref_high_at_fill=float(ref_low) if np.isfinite(ref_low) else float("nan"),
    )
    if tp_px is not None and np.isfinite(tp_px):
        book.tp_px = float(tp_px)
    return book


def evaluate_short_exit(
    p: StinkParams,
    book: ExitBook,
    *,
    fill_px: float,
    high: float,
    low: float,
    close: float,
    timed_out: bool,
    early_flatten: bool = False,
    stop_loss_frac: float | None = None,
    exit_trail_activate_bps: float | None = None,
    exit_trail_bps: float | None = None,
    trail_arm_eligible: bool = True,
    block_trail_fire_same_eval: bool = True,
    now: float | None = None,
    trail_min_armed_s: float = 0.0,
) -> list[ExitSlice]:
    """Short inventory exit: profit when price falls; trail after −activate bps.

    ``exit_trail_activate_bps`` / ``exit_trail_bps`` override params when set
    (live freezes vol-scaled values per fill).
    """
    mode = p.exit_mode.lower().strip()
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

    if not np.isfinite(book.peak_px):
        book.peak_px = float(fill_px)
    # Favorable extreme for shorts = lowest low.
    if np.isfinite(px_lo):
        book.peak_px = min(float(book.peak_px), px_lo)

    # Hard stop: rally against short.
    sl_frac = stop_loss_frac if stop_loss_frac is not None else p.stop_loss
    if sl_frac is not None and sl_frac > 0 and np.isfinite(px_hi):
        sl = float(fill_px) * (1.0 + float(sl_frac))
        if px_hi >= sl:
            return [ExitSlice(reason="sl", px=sl, size_frac=1.0)]

    if mode == "fixed_tp":
        if np.isfinite(book.tp_px) and np.isfinite(px_lo) and px_lo <= book.tp_px:
            slc = _fee_gated_slice(
                p,
                fill_px,
                ExitSlice(reason="tp_mid", px=float(book.tp_px), size_frac=1.0),
                long=False,
            )
            return [slc] if slc is not None else []
        if timed_out:
            slc = _fee_gated_slice(
                p, fill_px, ExitSlice(reason="timeout", px=px_cl, size_frac=1.0), long=False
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
            and np.isfinite(px_lo)
        ):
            if px_lo <= float(book.tp_px):
                _mark_trail_armed(book, now=now)
                just_armed = True
                book.peak_px = min(float(book.peak_px), float(book.tp_px), px_lo)
        if _trail_can_fire(
            book,
            just_armed=just_armed,
            block_trail_fire_same_eval=block_trail_fire_same_eval,
            now=now,
            trail_min_armed_s=trail_min_armed_s,
        ):
            trail = float(book.peak_px) * (1.0 + float(trail_bps) * 1e-4)
            book.trail_stop = trail
            if np.isfinite(px_hi) and px_hi >= trail:
                slc = _fee_gated_slice(
                    p, fill_px, ExitSlice(reason="trail", px=float(trail), size_frac=1.0), long=False
                )
                if slc is not None:
                    out_m.append(slc)
                    return out_m
        if timed_out:
            slc = _fee_gated_slice(
                p, fill_px, ExitSlice(reason="timeout", px=px_cl, size_frac=1.0), long=False
            )
            if slc is not None:
                out_m.append(slc)
            return out_m
        return out_m

    if mode == "trail":
        out: list[ExitSlice] = []
        act = float(fill_px) * (1.0 - float(trail_act_bps) * 1e-4)
        partial_bps = p.exit_partial_tp_bps
        if (
            not book.scaled_out
            and partial_bps is not None
            and float(partial_bps) > 0
            and np.isfinite(px_lo)
        ):
            tp_px = float(fill_px) * (1.0 - float(partial_bps) * 1e-4)
            if px_lo <= tp_px:
                frac = float(p.exit_scale_frac)
                book.scaled_out = True
                if frac >= 1.0 - 1e-12:
                    slc = _fee_gated_slice(
                        p, fill_px, ExitSlice(reason="tp_partial", px=tp_px, size_frac=1.0), long=False
                    )
                    return [slc] if slc is not None else []
                slc = _fee_gated_slice(
                    p, fill_px, ExitSlice(reason="tp_partial", px=tp_px, size_frac=frac), long=False
                )
                if slc is not None:
                    out.append(slc)
        just_armed = False
        if trail_arm_eligible and not book.trail_armed and book.peak_px <= act:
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
                    long=False,
                )
                return [slc] if slc is not None else []
            slc = _fee_gated_slice(
                p,
                fill_px,
                ExitSlice(reason="scale_activate", px=float(act), size_frac=frac),
                long=False,
            )
            if slc is not None:
                out.append(slc)
        if _trail_can_fire(
            book,
            just_armed=just_armed,
            block_trail_fire_same_eval=block_trail_fire_same_eval,
            now=now,
            trail_min_armed_s=trail_min_armed_s,
        ):
            trail = float(book.peak_px) * (1.0 + float(trail_bps) * 1e-4)
            book.trail_stop = trail
            if np.isfinite(px_hi) and px_hi >= trail:
                slc = _fee_gated_slice(
                    p, fill_px, ExitSlice(reason="trail", px=float(trail), size_frac=1.0), long=False
                )
                if slc is not None:
                    out.append(slc)
                    return out
        if early_flatten and not book.trail_armed:
            slc = _fee_gated_slice(
                p, fill_px, ExitSlice(reason="early_flatten", px=px_cl, size_frac=1.0), long=False
            )
            if slc is not None:
                out.append(slc)
            return out
        if timed_out:
            slc = _fee_gated_slice(
                p, fill_px, ExitSlice(reason="timeout", px=px_cl, size_frac=1.0), long=False
            )
            if slc is not None:
                out.append(slc)
            return out
        return out

    if timed_out:
        slc = _fee_gated_slice(
            p, fill_px, ExitSlice(reason="timeout", px=px_cl, size_frac=1.0), long=False
        )
        return [slc] if slc is not None else []
    return []
