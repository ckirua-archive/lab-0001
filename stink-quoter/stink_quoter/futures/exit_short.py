"""Short-side structured exits (mirror of long trail / timeout)."""

from __future__ import annotations

import numpy as np

from stink_quoter.strategy.exit_logic import ExitBook, ExitSlice
from stink_quoter.strategy.stink import StinkParams


def init_short_exit_book(p: StinkParams, *, fill_px: float, ref_low: float) -> ExitBook:
    """Trail uses trough (stored in peak_px as best favorable extreme for shorts)."""
    return ExitBook(
        peak_px=float(fill_px),  # trough for shorts
        ref_high_at_fill=float(ref_low) if np.isfinite(ref_low) else float("nan"),
    )


def evaluate_short_exit(
    p: StinkParams,
    book: ExitBook,
    *,
    fill_px: float,
    high: float,
    low: float,
    close: float,
    timed_out: bool,
) -> list[ExitSlice]:
    """Short inventory exit: profit when price falls; trail after −activate bps."""
    mode = p.exit_mode.lower().strip()
    px_hi = float(high)
    px_lo = float(low)
    px_cl = float(close)

    if not np.isfinite(book.peak_px):
        book.peak_px = float(fill_px)
    # Favorable extreme for shorts = lowest low.
    if np.isfinite(px_lo):
        book.peak_px = min(float(book.peak_px), px_lo)

    # Hard stop: rally against short.
    if p.stop_loss is not None and p.stop_loss > 0 and np.isfinite(px_hi):
        sl = float(fill_px) * (1.0 + float(p.stop_loss))
        if px_hi >= sl:
            return [ExitSlice(reason="sl", px=sl, size_frac=1.0)]

    if mode == "trail":
        act = float(fill_px) * (1.0 - float(p.exit_trail_activate_bps) * 1e-4)
        if not book.trail_armed and book.peak_px <= act:
            book.trail_armed = True
        if book.trail_armed:
            trail = float(book.peak_px) * (1.0 + float(p.exit_trail_bps) * 1e-4)
            book.trail_stop = trail
            if np.isfinite(px_hi) and px_hi >= trail:
                return [ExitSlice(reason="trail", px=float(trail), size_frac=1.0)]
        if timed_out:
            return [ExitSlice(reason="timeout", px=px_cl, size_frac=1.0)]
        return []

    if timed_out:
        return [ExitSlice(reason="timeout", px=px_cl, size_frac=1.0)]
    return []
