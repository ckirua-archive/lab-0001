"""Delta-neutral BTC futures portfolio helpers (archival example.py model).

``example.py`` market-makes **all** BTC futures with equity capacity split
``/ len(futures)``, tracks per-name + portfolio delta, and lets inventory
limits skew each name toward flat. Net futures delta ≈ 0 emerges from the
multi-name book (not a single-instrument MM).

BTC linear / inverse futures use **Δ ≈ 1** per BTC of ``size_currency``
(no options β in this wave). Equal-weight capacity is ``equity / n_inst``
in the engine; this module owns cross-sectional net delta, soft/hard bands,
hedge-side preference, and reduce-only flatten targets.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal, Mapping, Sequence

from deribit_mm.strategy.risk import position_size_btc

HedgeSide = Literal["ask", "bid"]
BandMode = Literal["ok", "soft", "hard"]

# Soft band default: mid of the plan's 50–70% of hard max_net.
DEFAULT_SOFT_NET_DELTA_FRAC = 0.6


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


def min_clip_btc(spot: float, min_order_usd: float = 10.0) -> float:
    """Real BTC exposure of one Deribit BTC-future min clip (USD amount / spot)."""
    if spot <= 0:
        return math.inf
    return float(min_order_usd) / float(spot)


def soft_hard_bands(
    *,
    hard_band: float | None = None,
    soft_band: float | None = None,
) -> tuple[float, float]:
    """Return ``(soft, hard)`` BTC abs-net bands.

    Hard defaults to ``DERIBIT_MM_MAX_NET_DELTA_BTC``. Soft is
    ``DERIBIT_MM_SOFT_NET_DELTA_BTC`` if set, else
    ``hard * DERIBIT_MM_SOFT_NET_DELTA_FRAC`` (default 0.6).
    Soft is clamped to ``[0, hard]`` when hard > 0.
    """
    hard = (
        float(hard_band)
        if hard_band is not None
        else _env_float("DERIBIT_MM_MAX_NET_DELTA_BTC", 0.00035)
    )
    if hard < 0.0:
        hard = 0.0
    if soft_band is not None:
        soft = max(0.0, float(soft_band))
        if hard > 0.0 and soft > hard:
            soft = hard
        return soft, hard
    return soft_band_btc(hard), hard


def soft_band_btc(hard_btc: float, *, frac: float | None = None) -> float:
    """Soft abs-net band from hard fuse (default ≈ 60% of hard).

    Absolute override: ``DERIBIT_MM_SOFT_NET_DELTA_BTC``. Else
    ``hard * (frac or DERIBIT_MM_SOFT_NET_DELTA_FRAC)``.
    """
    hard = max(0.0, float(hard_btc))
    if hard <= 0.0:
        return 0.0
    raw = os.environ.get("DERIBIT_MM_SOFT_NET_DELTA_BTC", "").strip()
    if raw and frac is None:
        try:
            soft = float(raw)
            return max(0.0, min(hard, soft))
        except ValueError:
            pass
    f = (
        float(frac)
        if frac is not None
        else _env_float("DERIBIT_MM_SOFT_NET_DELTA_FRAC", DEFAULT_SOFT_NET_DELTA_FRAC)
    )
    return max(0.0, min(hard, hard * f))


def hedge_side(net: float) -> HedgeSide | None:
    """Correcting quote side for portfolio net delta.

    Net long → prefer asks (shorts); net short → prefer bids (longs);
    flat → ``None``.
    """
    if net > 0.0:
        return "ask"
    if net < 0.0:
        return "bid"
    return None


def band_mode(abs_net: float, soft_band: float, hard_band: float) -> BandMode:
    """Classify |net| vs soft/hard bands (hard wins when both breached)."""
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
    """Cross-sectional BTC futures delta state (Δ≈1; no options β).

    Attributes:
        sizes_btc: per-name BTC delta (empty when built from net-only)
        net: sum of sizes / portfolio net
        abs: ``|net|``
        pct_of_equity: ``net / equity`` when equity > 0
        soft_band / hard_band: abs-net thresholds (BTC)
    """

    sizes_btc: dict[str, float]
    net: float
    abs: float
    pct_of_equity: float | None
    soft_band: float
    hard_band: float

    @property
    def band(self) -> BandMode:
        return band_mode(self.abs, self.soft_band, self.hard_band)

    @property
    def hedge(self) -> HedgeSide | None:
        return hedge_side(self.net)

    # Aliases used by tests / older call sites
    @property
    def mode(self) -> BandMode:
        return self.band

    def correcting_side(self) -> HedgeSide | None:
        return self.hedge


def max_names_for_equity(
    equity_btc: float,
    spot: float,
    *,
    pct_lim_long: float,
    pct_lim_short: float,
    min_order_usd: float = 10.0,
) -> int:
    """Largest N such that empty-book capacity on the tighter side ≥ one min clip."""
    clip = min_clip_btc(spot, min_order_usd)
    if clip <= 0 or not math.isfinite(clip):
        return 0
    # Tighter side shares equity/N; need equity * lim / N >= clip
    lim = min(float(pct_lim_long), float(pct_lim_short))
    if lim <= 0 or equity_btc <= 0:
        return 0
    return max(0, int(math.floor(equity_btc * lim / clip)))


@dataclass(frozen=True)
class PortfolioSnapshot:
    names: tuple[str, ...]
    sizes_btc: dict[str, float]
    net_delta_btc: float
    abs_delta_btc: float
    equity_btc: float
    pct_delta: float | None  # net / equity (example.py get_pct_delta style)


def futures_deltas(
    positions: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]] | None,
    spot: float,
    names: Sequence[str] | None = None,
) -> dict[str, float]:
    """Per-instrument BTC delta (``size_currency`` preferred)."""
    by_name: dict[str, Mapping[str, Any]] = {}
    if positions is None:
        pass
    elif isinstance(positions, Mapping):
        # name -> row, or ambiguous mapping; detect row-shaped values
        sample = None
        for v in positions.values():
            sample = v
            break
        if isinstance(sample, Mapping) and (
            "size" in sample or "size_currency" in sample or "instrument_name" in sample
        ):
            for k, p in positions.items():
                if not isinstance(p, Mapping):
                    continue
                n = str(p.get("instrument_name") or p.get("instrument") or k)
                by_name[n] = p
        else:
            for k, p in positions.items():
                if isinstance(p, Mapping):
                    by_name[str(k)] = p
    else:
        for p in positions:
            if not isinstance(p, Mapping):
                continue
            n = str(p.get("instrument_name") or p.get("instrument") or "")
            if n:
                by_name[n] = p
    keys = list(names) if names is not None else list(by_name.keys())
    return {n: position_size_btc(by_name.get(n), spot) for n in keys}


def portfolio_snapshot(
    positions: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    *,
    names: Sequence[str],
    equity_btc: float,
    spot: float,
) -> PortfolioSnapshot:
    sizes = futures_deltas(positions, spot, names)
    net = float(sum(sizes.values()))
    eq = float(equity_btc)
    return PortfolioSnapshot(
        names=tuple(names),
        sizes_btc=sizes,
        net_delta_btc=net,
        abs_delta_btc=abs(net),
        equity_btc=eq,
        pct_delta=(net / eq) if eq > 0 else None,
    )


def delta_state(
    positions: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]] | None,
    *,
    names: Sequence[str],
    equity_btc: float,
    spot: float,
    soft_band: float | None = None,
    hard_band: float | None = None,
) -> DeltaState:
    """Build ``DeltaState`` from positions (BTC futures Δ≈1 via ``size_currency``)."""
    sizes = futures_deltas(positions, spot, names)
    net = float(sum(sizes.values()))
    eq = float(equity_btc)
    soft, hard = soft_hard_bands(soft_band=soft_band, hard_band=hard_band)
    return DeltaState(
        sizes_btc=sizes,
        net=net,
        abs=abs(net),
        pct_of_equity=(net / eq) if eq > 0 else None,
        soft_band=soft,
        hard_band=hard,
    )


def build_delta_state(
    *,
    net: float,
    equity_btc: float,
    hard_btc: float,
    soft_btc: float | None = None,
    sizes_btc: Mapping[str, float] | None = None,
) -> DeltaState:
    """Lightweight ``DeltaState`` from portfolio net (engine / runner path).

    Soft defaults to ``soft_band_btc(hard_btc)`` when ``soft_btc`` is omitted.
    """
    n = float(net)
    eq = float(equity_btc)
    hard = max(0.0, float(hard_btc))
    soft = (
        max(0.0, float(soft_btc))
        if soft_btc is not None
        else soft_band_btc(hard)
    )
    if hard > 0.0 and soft > hard:
        soft = hard
    sizes = {str(k): float(v) for k, v in (sizes_btc or {}).items()}
    return DeltaState(
        sizes_btc=sizes,
        net=n,
        abs=abs(n),
        pct_of_equity=(n / eq) if eq > 0 else None,
        soft_band=soft,
        hard_band=hard,
    )


def target_flatten_sizes(
    names: Sequence[str],
    sizes: Mapping[str, float],
    spot: float,
    *,
    target_abs_net: float = 0.0,
    min_order_usd: float = 10.0,
) -> dict[str, float]:
    """Greedy reduce-only BTC closes toward ``|net| <= target_abs_net``.

    Only same-sign-as-net legs, largest ``|size|`` first. Values are **signed
    position changes** (negative closes longs / asks; positive closes shorts /
    bids).

    When ``spot > 0``, mid-stream legs smaller than one min clip are skipped so
    the wire can stay clip-sized; any final residual needed to hit the target is
    still emitted (caller may aggregate or market-close dust).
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
    clip = min_clip_btc(spot, min_order_usd)
    out: dict[str, float] = {}
    remaining = need
    for i, (name, sz) in enumerate(candidates):
        if remaining <= dust:
            break
        take = min(abs(sz), remaining)
        if take <= dust:
            continue
        is_last = i == len(candidates) - 1
        if (
            not is_last
            and math.isfinite(clip)
            and clip > 0.0
            and take + dust < clip
            and remaining > take + dust
        ):
            continue
        out[name] = -sign * take
        remaining -= take
    return out


def _expiration_ts(inst: Mapping[str, Any]) -> float:
    raw = inst.get("expiration_timestamp") or inst.get("expiration")
    if isinstance(raw, datetime):
        dt = raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    if isinstance(raw, (int, float)):
        ts = float(raw)
        return ts / 1000.0 if ts > 1e12 else ts
    if isinstance(raw, str):
        try:
            return datetime.strptime(raw[:19], "%Y-%m-%d %H:%M:%S").replace(
                tzinfo=timezone.utc
            ).timestamp()
        except ValueError:
            return math.inf
    # perpetual / missing → sort last among dated? treat as far
    name = str(inst.get("instrument_name") or "")
    if "PERPETUAL" in name.upper():
        return 0.0  # prefer first
    return math.inf


def select_portfolio(
    instruments: Sequence[Mapping[str, Any]],
    *,
    positions: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]] | None = None,
    equity_btc: float,
    spot: float,
    pct_lim_long: float,
    pct_lim_short: float,
    min_order_usd: float = 10.0,
    mode: str | None = None,
    allowlist: set[str] | None = None,
    max_n: int | None = None,
    min_names: int = 2,
) -> tuple[list[dict[str, Any]], str]:
    """Pick futures for the MM book.

    Returns ``(instruments, reason)``. Empty list + reason means block quoting.

    Modes (``DERIBIT_MM_PORTFOLIO``):
    - ``all`` — every BTC future (example.py); may be empty of capacity on micro equity
    - ``auto`` — smallest viable multi-name set (≥``min_names``) that fits min clip
    - comma list — explicit allowlist (same as ``DERIBIT_MM_INSTRUMENTS``)
    """
    mode_raw = (mode if mode is not None else os.environ.get("DERIBIT_MM_PORTFOLIO", "auto")).strip()
    insts = [dict(i) for i in instruments if i.get("instrument_name")]
    if allowlist:
        insts = [i for i in insts if i["instrument_name"] in allowlist]

    if not insts:
        return [], "no_instruments"

    # Explicit CSV portfolio / instruments override
    if mode_raw and mode_raw.lower() not in ("auto", "all", ""):
        want = {x.strip() for x in mode_raw.split(",") if x.strip()}
        picked = [i for i in insts if i["instrument_name"] in want]
        if len(picked) < min_names:
            return [], f"explicit_portfolio_too_small n={len(picked)} need>={min_names}"
        return picked, "explicit"

    n_cap = max_names_for_equity(
        equity_btc,
        spot,
        pct_lim_long=pct_lim_long,
        pct_lim_short=pct_lim_short,
        min_order_usd=min_order_usd,
    )
    if max_n is None:
        max_n = _env_int("DERIBIT_MM_PORTFOLIO_MAX_N", 4)
    n_cap = min(n_cap, max(1, max_n)) if n_cap > 0 else 0

    if mode_raw.lower() == "all":
        if n_cap < len(insts):
            # Full book cannot support min clips — fall through to auto trim
            pass
        else:
            return insts, "all"

    if n_cap < min_names:
        return [], (
            f"equity_too_small_for_portfolio equity={equity_btc:.6g} "
            f"max_names={n_cap} need>={min_names} min_clip_btc={min_clip_btc(spot, min_order_usd):.6g}"
        )

    # Prefer: perpetual, then inventory names, then longer-dated empties
    # (avoid same-day/near weeklies on a micro-equity N-cap book).
    pos_map = futures_deltas(positions or [], spot)
    scored: list[tuple[tuple, dict[str, Any]]] = []
    for i in insts:
        name = str(i["instrument_name"])
        is_perp = 1 if "PERPETUAL" in name.upper() else 0
        abs_pos = abs(pos_map.get(name, 0.0))
        exp = _expiration_ts(i)
        if abs_pos > 0:
            score_exp = exp  # manage inventory; nearer first among held
        else:
            score_exp = -exp if math.isfinite(exp) else 0.0  # empty → farther first
        scored.append(((-is_perp, -abs_pos, score_exp, name), i))
    scored.sort(key=lambda x: x[0])
    picked = [i for _, i in scored[:n_cap]]
    names = {i["instrument_name"] for i in picked}
    if len(picked) >= min_names:
        return picked, f"auto_n={len(picked)}"
    return [], f"auto_pick_failed n={len(names)}"


def portfolio_config_from_env() -> dict[str, float]:
    soft, hard = soft_hard_bands()
    return {
        "max_net_delta_btc": hard,
        "soft_net_delta_btc": soft,
        "soft_net_delta_frac": _env_float(
            "DERIBIT_MM_SOFT_NET_DELTA_FRAC", DEFAULT_SOFT_NET_DELTA_FRAC
        ),
        "portfolio_skew_bps": _env_float("DERIBIT_MM_PORTFOLIO_SKEW_BPS", 8.0),
        "min_names": float(_env_int("DERIBIT_MM_PORTFOLIO_MIN_NAMES", 2)),
    }
