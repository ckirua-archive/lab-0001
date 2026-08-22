"""Multi-level AS quote ladder: price depth + size growth, capacity-clipped.

Pure construction — no I/O. Layer ``i`` sits at
``reservation ∓ (half_spread + i · step)`` with
``size_i = qty0_btc · size_growth ** i``, clipped by remaining ``lim_btc``.
Outer layers may be omitted (empty) when capacity or min-notional is exhausted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from deribit_mm.strategy.engine import QuoteLayer, ticksize_ceil, ticksize_floor

BP = 1e-4
MAX_LAYERS = 5
DEFAULT_LAYER_STEP_BPS = 1.0
DEFAULT_SIZE_GROWTH = 1.5
DEFAULT_MIN_USD = 10.0
DEFAULT_CONTRACT_STEP = 10.0


@dataclass(frozen=True)
class LadderConfig:
    """Knobs for multi-level quote construction.

    ``max_layers`` is clamped to ``[1, 5]``. ``layer_step_bps`` converts to an
    absolute price step via ``reservation * layer_step_bps * 1e-4``.
    ``contract_step`` is the Deribit USD amount quantum (usually 10).
    """

    max_layers: int = 1
    layer_step_bps: float = DEFAULT_LAYER_STEP_BPS
    size_growth: float = DEFAULT_SIZE_GROWTH
    min_usd: float = DEFAULT_MIN_USD
    contract_step: float = DEFAULT_CONTRACT_STEP

    def __post_init__(self) -> None:
        layers = int(self.max_layers)
        if layers < 1:
            layers = 1
        elif layers > MAX_LAYERS:
            layers = MAX_LAYERS
        object.__setattr__(self, "max_layers", layers)
        object.__setattr__(self, "layer_step_bps", max(0.0, float(self.layer_step_bps)))
        growth = float(self.size_growth)
        if not math.isfinite(growth) or growth <= 0.0:
            growth = 1.0
        object.__setattr__(self, "size_growth", growth)
        object.__setattr__(self, "min_usd", max(0.0, float(self.min_usd)))
        step = float(self.contract_step)
        object.__setattr__(self, "contract_step", step if step > 0.0 else DEFAULT_CONTRACT_STEP)


def _normalize_side(side: str) -> str:
    s = str(side).strip().lower()
    if s in ("buy", "bid"):
        return "buy"
    if s in ("sell", "ask"):
        return "sell"
    raise ValueError(f"side must be buy/bid or sell/ask, got {side!r}")


def _usd_amount(price: float, qty_btc: float, contract_step: float, min_usd: float) -> float:
    """Deribit BTC futures ``amount`` is USD; step by ``contract_step``."""
    con = contract_step if contract_step > 0 else DEFAULT_CONTRACT_STEP
    raw = abs(float(price) * float(qty_btc))
    if raw <= 0.0 or not math.isfinite(raw):
        return 0.0
    n = max(1, int(round(raw / con)))
    amt = float(n * con)
    floor = float(min_usd) if min_usd > 0 else 0.0
    return max(floor, amt) if floor > 0 else amt


def _fit_amount(price: float, qty_btc: float, remaining_btc: float, cfg: LadderConfig) -> float:
    """USD amount for ``qty_btc``, capped so BTC notional ≤ ``remaining_btc``."""
    if price <= 0.0 or qty_btc <= 0.0 or remaining_btc <= 0.0:
        return 0.0
    con = cfg.contract_step
    min_usd = cfg.min_usd
    amount = _usd_amount(price, qty_btc, con, min_usd)
    used = amount / price
    if used <= remaining_btc + 1e-12:
        return amount
    # Round down to the largest contract multiple that still fits capacity.
    max_usd = remaining_btc * price
    n_con = int(math.floor(max_usd / con + 1e-12)) if con > 0 else 0
    if n_con < 1:
        return 0.0
    amount = float(n_con * con)
    if min_usd > 0.0 and amount + 1e-12 < min_usd:
        return 0.0
    return amount


def build_ladder(
    side: str,
    reservation: float,
    half_spread: float,
    tick: float,
    qty0_btc: float,
    n_layers: int,
    lim_btc: float,
    cfg: LadderConfig,
) -> list[QuoteLayer]:
    """Build tick-monotone quote layers for one side.

    Parameters
    ----------
    side:
        ``buy``/``bid`` or ``sell``/``ask``.
    reservation:
        AS reservation price ``r`` (absolute).
    half_spread:
        Absolute half-spread ``δ`` so layer 0 is at ``r ∓ δ``.
    tick:
        Instrument tick size (monotonicity ≥ 1 tick).
    qty0_btc:
        Base size at layer 0 (BTC); layer ``i`` uses ``qty0 · g**i``.
    n_layers:
        Requested depth; clamped to ``[0, cfg.max_layers]``.
    lim_btc:
        Remaining position capacity in BTC; sizes clip to this budget.
    cfg:
        Ladder knobs (step bps, growth, min USD, contract step).

    Returns
    -------
    list[QuoteLayer]
        Non-empty layers only. Outer levels are omitted when ``lim_btc``
        cannot fund another min clip after earlier layers.
    """
    direction = _normalize_side(side)
    r = float(reservation)
    delta = max(0.0, float(half_spread))
    tsz = float(tick) if tick and tick > 0 else 0.0
    qty0 = max(0.0, float(qty0_btc))
    lim = max(0.0, float(lim_btc))
    n = max(0, min(int(n_layers), int(cfg.max_layers)))

    if n <= 0 or qty0 <= 0.0 or lim <= 0.0 or not math.isfinite(r) or r <= 0.0:
        return []

    step_abs = abs(r) * float(cfg.layer_step_bps) * BP
    growth = float(cfg.size_growth)
    remaining = lim
    out: list[QuoteLayer] = []
    prev_px: float | None = None

    for i in range(n):
        offset = delta + float(i) * step_abs
        raw = r - offset if direction == "buy" else r + offset
        if not math.isfinite(raw) or raw <= 0.0:
            break

        if direction == "buy":
            prc = ticksize_floor(raw, tsz) if tsz > 0 else raw
            if prev_px is not None and tsz > 0:
                prc = ticksize_floor(min(prc, prev_px - tsz), tsz)
        else:
            prc = ticksize_ceil(raw, tsz) if tsz > 0 else raw
            if prev_px is not None and tsz > 0:
                prc = ticksize_ceil(max(prc, prev_px + tsz), tsz)

        if prc <= 0.0 or not math.isfinite(prc):
            break

        desired = qty0 * (growth**i)
        qty = min(desired, remaining)
        amount = _fit_amount(prc, qty, remaining, cfg)
        if amount <= 0.0:
            # Capacity / min-notional exhausted — outer layers stay empty.
            break

        used_btc = amount / prc
        out.append(QuoteLayer(direction, float(prc), float(amount), i))
        remaining = max(0.0, remaining - used_btc)
        prev_px = prc

    return out


def depth_notch_price(
    levels: list[tuple[float, float]] | tuple[tuple[float, float], ...],
    notch_usd: float,
) -> float | None:
    """Return price of the first level where cumulative size ≥ ``notch_usd``.

    ``levels`` are best-first ``(price, size_usd)`` on one book side.
    Returns ``None`` if the book is empty or never reaches the threshold.
    """
    need = max(0.0, float(notch_usd))
    if need <= 0.0 or not levels:
        return None
    cum = 0.0
    for px, sz in levels:
        p = float(px)
        s = float(sz)
        if not math.isfinite(p) or p <= 0.0 or not math.isfinite(s) or s <= 0.0:
            continue
        cum += s
        if cum + 1e-12 >= need:
            return p
    return None


def place_ob_ladder(
    side: str,
    reservation: float,
    half_spread: float,
    tick: float,
    qty0_btc: float,
    n_layers: int,
    lim_btc: float,
    cfg: LadderConfig,
    book_levels: list[tuple[float, float]] | tuple[tuple[float, float], ...],
    *,
    opposite_touch: float | None = None,
    l0_mode: str = "join",
    notch_multiples: tuple[float, ...] = (1.0, 3.0),
) -> list[QuoteLayer]:
    """Book-relative AS ladder: join/improve L0 + cum-size notches for L1+.

    Sim / research helper — does **not** change live ``build_ladder`` defaults.

    L0 joins the far touch (or improves 1 tick when ``l0_mode='improve'`` and
    touch size ≤ clip), then clamps so maker edge ≥ ``half_spread`` vs
    ``reservation`` and never crosses ``opposite_touch``.

    Layers ``i≥1`` peg to the first book level where cumulative size ≥
    ``notch_multiples[i-1] · clip_usd`` (clip = L0 USD amount), with ≥1-tick
    monotone separation from the previous layer.
    """
    direction = _normalize_side(side)
    r = float(reservation)
    delta = max(0.0, float(half_spread))
    tsz = float(tick) if tick and tick > 0 else 0.0
    qty0 = max(0.0, float(qty0_btc))
    lim = max(0.0, float(lim_btc))
    n = max(0, min(int(n_layers), int(cfg.max_layers)))
    mode = str(l0_mode).strip().lower()
    if mode not in ("join", "improve"):
        mode = "join"

    if n <= 0 or qty0 <= 0.0 or lim <= 0.0 or not math.isfinite(r) or r <= 0.0:
        return []

    levels = [(float(p), float(s)) for p, s in (book_levels or []) if float(p) > 0]
    growth = float(cfg.size_growth)
    remaining = lim
    out: list[QuoteLayer] = []
    prev_px: float | None = None
    clip_usd = 0.0

    def _snap(raw: float, *, deeper_than: float | None) -> float:
        if direction == "buy":
            prc = ticksize_floor(raw, tsz) if tsz > 0 else raw
            if deeper_than is not None and tsz > 0:
                prc = ticksize_floor(min(prc, deeper_than - tsz), tsz)
            if opposite_touch is not None and math.isfinite(float(opposite_touch)):
                cap = float(opposite_touch) - (tsz if tsz > 0 else 0.0)
                prc = min(prc, ticksize_floor(cap, tsz) if tsz > 0 else cap)
        else:
            prc = ticksize_ceil(raw, tsz) if tsz > 0 else raw
            if deeper_than is not None and tsz > 0:
                prc = ticksize_ceil(max(prc, deeper_than + tsz), tsz)
            if opposite_touch is not None and math.isfinite(float(opposite_touch)):
                floor_px = float(opposite_touch) + (tsz if tsz > 0 else 0.0)
                prc = max(prc, ticksize_ceil(floor_px, tsz) if tsz > 0 else floor_px)
        return prc

    for i in range(n):
        if i == 0:
            touch_px = levels[0][0] if levels else (r - delta if direction == "buy" else r + delta)
            touch_sz = levels[0][1] if levels else 0.0
            # Provisional clip for improve decision (min USD at touch).
            provisional = _usd_amount(touch_px, qty0, cfg.contract_step, cfg.min_usd)
            if mode == "improve" and touch_sz > 0.0 and touch_sz <= provisional + 1e-9 and tsz > 0:
                raw = touch_px + tsz if direction == "buy" else touch_px - tsz
            else:
                raw = touch_px
            # Fee-floor clamp vs reservation: never inside δ of r.
            if direction == "buy":
                fee_floor = r - delta
                raw = min(raw, fee_floor)
            else:
                fee_floor = r + delta
                raw = max(raw, fee_floor)
            prc = _snap(raw, deeper_than=None)
        else:
            mult_i = i - 1
            if notch_multiples:
                mult = float(notch_multiples[min(mult_i, len(notch_multiples) - 1)])
            else:
                mult = float(i)
            need = max(cfg.min_usd, clip_usd) * max(0.0, mult)
            notch = depth_notch_price(levels, need)
            if notch is None:
                # Exhausted book — step one tick deeper than previous.
                if prev_px is None:
                    break
                notch = prev_px - tsz if direction == "buy" else prev_px + tsz
            if direction == "buy":
                fee_floor = r - delta
                notch = min(notch, fee_floor)
            else:
                fee_floor = r + delta
                notch = max(notch, fee_floor)
            prc = _snap(notch, deeper_than=prev_px)

        if prc <= 0.0 or not math.isfinite(prc):
            break

        desired = qty0 * (growth**i)
        qty = min(desired, remaining)
        amount = _fit_amount(prc, qty, remaining, cfg)
        if amount <= 0.0:
            break

        used_btc = amount / prc
        out.append(QuoteLayer(direction, float(prc), float(amount), i))
        remaining = max(0.0, remaining - used_btc)
        prev_px = prc
        if i == 0:
            clip_usd = float(amount)

    return out
