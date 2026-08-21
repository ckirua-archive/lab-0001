"""Delta-neutral multi-name portfolio helpers (Deribit MM shape, linear Kraken).

Tracks per-name + portfolio coin delta for one underlying (XBT or ETH).
Soft/hard abs-net bands, hedge-side preference, reduce-only flatten targets,
and portfolio selection (perp + dated).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal, Mapping, Sequence

from kraken_mm.strategy.instruments import InstrumentSpec

HedgeSide = Literal["ask", "bid"]
BandMode = Literal["ok", "soft", "hard"]

DEFAULT_SOFT_NET_DELTA_FRAC = 0.6
ENV_PREFIX = "KRAKEN_MM"


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(float(raw))
    except ValueError:
        return default


def soft_hard_bands(
    *,
    hard_band: float | None = None,
    soft_band: float | None = None,
) -> tuple[float, float]:
    """Return ``(soft, hard)`` abs-net bands in coin units."""
    hard = (
        float(hard_band)
        if hard_band is not None
        else _env_float(f"{ENV_PREFIX}_MAX_NET_DELTA_COIN", 0.002)
    )
    if hard < 0.0:
        hard = 0.0
    if soft_band is not None:
        soft = max(0.0, float(soft_band))
        if hard > 0.0 and soft > hard:
            soft = hard
        return soft, hard
    return soft_band_coin(hard), hard


def soft_band_coin(hard_coin: float, *, frac: float | None = None) -> float:
    hard = max(0.0, float(hard_coin))
    if hard <= 0.0:
        return 0.0
    raw = os.environ.get(f"{ENV_PREFIX}_SOFT_NET_DELTA_COIN", "").strip()
    if raw and frac is None:
        try:
            soft = float(raw)
            return max(0.0, min(hard, soft))
        except ValueError:
            pass
    f = (
        float(frac)
        if frac is not None
        else _env_float(f"{ENV_PREFIX}_SOFT_NET_DELTA_FRAC", DEFAULT_SOFT_NET_DELTA_FRAC)
    )
    return max(0.0, min(hard, hard * f))


def hedge_side(net: float) -> HedgeSide | None:
    if net > 0.0:
        return "ask"
    if net < 0.0:
        return "bid"
    return None


def band_mode(abs_net: float, soft_band: float, hard_band: float) -> BandMode:
    a = abs(float(abs_net))
    hard = float(hard_band)
    soft = float(soft_band)
    if hard > 0.0 and a >= hard:
        return "hard"
    if soft > 0.0 and a >= soft:
        return "soft"
    return "ok"


@dataclass(frozen=True)
class DeltaState:
    sizes_coin: dict[str, float]
    net: float
    abs: float
    soft_band: float
    hard_band: float
    underlying: str = ""

    @property
    def band(self) -> BandMode:
        return band_mode(self.abs, self.soft_band, self.hard_band)

    @property
    def hedge(self) -> HedgeSide | None:
        return hedge_side(self.net)

    @property
    def mode(self) -> BandMode:
        return self.band

    def correcting_side(self) -> HedgeSide | None:
        return self.hedge


def build_delta_state(
    *,
    net: float,
    hard_coin: float,
    soft_coin: float | None = None,
    sizes_coin: Mapping[str, float] | None = None,
    underlying: str = "",
) -> DeltaState:
    n = float(net)
    hard = max(0.0, float(hard_coin))
    soft = max(0.0, float(soft_coin)) if soft_coin is not None else soft_band_coin(hard)
    if hard > 0.0 and soft > hard:
        soft = hard
    sizes = {str(k): float(v) for k, v in (sizes_coin or {}).items()}
    return DeltaState(
        sizes_coin=sizes,
        net=n,
        abs=abs(n),
        soft_band=soft,
        hard_band=hard,
        underlying=underlying,
    )


def position_size_coin(pos: Mapping[str, Any] | None) -> float:
    """Signed coin delta for one futures position.

    Kraken gateway rows expose both ``balance`` (signed) and ``size`` (often
    absolute) plus ``side``. Prefer signed ``balance``; otherwise apply ``side``
    to an absolute size so shorts do not look long.
    """
    if not pos:
        return 0.0

    bal = pos.get("balance")
    if bal is not None:
        try:
            return float(bal)
        except (TypeError, ValueError):
            pass

    mag: float | None = None
    for key in ("size", "quantity", "size_coin"):
        raw = pos.get(key)
        if raw is None:
            continue
        try:
            mag = abs(float(raw))
            break
        except (TypeError, ValueError):
            continue
    if mag is None:
        return 0.0

    side = str(pos.get("side") or pos.get("direction") or "").strip().lower()
    if side in ("short", "sell", "s"):
        return -mag
    if side in ("long", "buy", "b"):
        return mag
    # Already-signed size fallback (no side field).
    try:
        signed = float(pos.get("size"))  # type: ignore[arg-type]
        if signed < 0.0:
            return signed
    except (TypeError, ValueError):
        pass
    return mag


def futures_deltas(
    positions: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any] | float] | None,
    names: Sequence[str] | None = None,
) -> dict[str, float]:
    by_name: dict[str, float] = {}
    if positions is None:
        pass
    elif isinstance(positions, Mapping):
        for k, v in positions.items():
            if isinstance(v, Mapping):
                n = str(v.get("symbol") or v.get("instrument") or k)
                by_name[n] = position_size_coin(v)
            else:
                try:
                    by_name[str(k)] = float(v)
                except (TypeError, ValueError):
                    by_name[str(k)] = 0.0
    else:
        for p in positions:
            if not isinstance(p, Mapping):
                continue
            n = str(p.get("symbol") or p.get("instrument") or "")
            if n:
                by_name[n] = position_size_coin(p)
    keys = list(names) if names is not None else list(by_name.keys())
    return {n: float(by_name.get(n, 0.0)) for n in keys}


def target_flatten_sizes(
    names: Sequence[str],
    sizes: Mapping[str, float],
    *,
    target_abs_net: float = 0.0,
    min_clip: float = 1e-6,
) -> dict[str, float]:
    """Greedy reduce-only closes toward ``|net| <= target_abs_net``.

    Values are **signed position changes** (negative closes longs / asks).
    """
    dust = 1e-12
    sized = {str(n): float(sizes.get(n, 0.0)) for n in names}
    net = float(sum(sized.values()))
    target = max(0.0, float(target_abs_net))
    if abs(net) <= target + dust or abs(net) <= dust:
        return {}
    need = abs(net) - target
    sign = 1.0 if net > 0.0 else -1.0
    candidates = [(n, sz) for n, sz in sized.items() if sz * sign > dust]
    candidates.sort(key=lambda item: (-abs(item[1]), item[0]))
    out: dict[str, float] = {}
    remaining = need
    clip = max(0.0, float(min_clip))
    for i, (name, sz) in enumerate(candidates):
        if remaining <= dust:
            break
        take = min(abs(sz), remaining)
        if take <= dust:
            continue
        is_last = i == len(candidates) - 1
        if (
            not is_last
            and clip > 0.0
            and take + dust < clip
            and remaining > take + dust
        ):
            continue
        out[name] = -sign * take
        remaining -= take
    return out


def _expiration_ts(inst: InstrumentSpec | Mapping[str, Any]) -> float:
    if isinstance(inst, InstrumentSpec):
        if inst.expiration is None:
            return 0.0 if inst.is_perp else math.inf
        return inst.expiration.timestamp()
    raw = inst.get("expiration") or inst.get("expiration_timestamp")
    if isinstance(raw, datetime):
        dt = raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    if isinstance(raw, (int, float)):
        ts = float(raw)
        return ts / 1000.0 if ts > 1e12 else ts
    name = str(inst.get("symbol") or inst.get("instrument_name") or "")
    if name.upper().startswith("PF_"):
        return 0.0
    return math.inf


def select_portfolio(
    instruments: Sequence[InstrumentSpec | Mapping[str, Any]],
    *,
    positions: Mapping[str, float] | None = None,
    mode: str | None = None,
    max_n: int | None = None,
    min_names: int = 2,
    underlying: str | None = None,
) -> tuple[list[InstrumentSpec], str]:
    """Pick futures for one underlying book.

    Modes (``KRAKEN_MM_PORTFOLIO``): ``auto`` | ``all`` | comma list.
    """
    mode_raw = (mode if mode is not None else os.environ.get(f"{ENV_PREFIX}_PORTFOLIO", "auto")).strip()
    specs: list[InstrumentSpec] = []
    for i in instruments:
        if isinstance(i, InstrumentSpec):
            specs.append(i)
        else:
            from kraken_mm.strategy.instruments import catalog_from_symbols

            sym = str(i.get("symbol") or i.get("instrument_name") or "")
            if sym:
                specs.extend(catalog_from_symbols([sym]))
    if underlying:
        specs = [s for s in specs if s.underlying == underlying]
    specs = [s for s in specs if s.tradeable and s.symbol]
    if not specs:
        return [], "no_instruments"

    if mode_raw and mode_raw.lower() not in ("auto", "all", ""):
        want = {x.strip() for x in mode_raw.split(",") if x.strip()}
        picked = [s for s in specs if s.symbol in want]
        if len(picked) < min_names:
            return [], f"explicit_portfolio_too_small n={len(picked)} need>={min_names}"
        return picked, "explicit"

    if max_n is None:
        max_n = _env_int(f"{ENV_PREFIX}_PORTFOLIO_MAX_N", 4)
    max_n = max(1, int(max_n))

    if mode_raw.lower() == "all":
        return specs[:], "all"

    pos_map = {k: float(v) for k, v in (positions or {}).items()}
    scored: list[tuple[tuple, InstrumentSpec]] = []
    for s in specs:
        is_perp = 1 if s.is_perp else 0
        abs_pos = abs(pos_map.get(s.symbol, 0.0))
        exp = _expiration_ts(s)
        if abs_pos > 0:
            score_exp = exp
        else:
            score_exp = -exp if math.isfinite(exp) else 0.0
        scored.append(((-is_perp, -abs_pos, score_exp, s.symbol), s))
    scored.sort(key=lambda x: x[0])
    picked = [s for _, s in scored[:max_n]]
    if len(picked) >= min_names:
        return picked, f"auto_n={len(picked)}"
    if len(picked) >= 1 and min_names <= 1:
        return picked, f"auto_n={len(picked)}"
    return [], f"auto_pick_failed n={len(picked)}"
