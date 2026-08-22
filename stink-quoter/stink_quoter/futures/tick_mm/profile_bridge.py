"""Hot-path profile state from Binance UM trades → mm_prof decision inputs."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from mm_prof.integration.state import HotPathProfileState, HotPathVWAPState, SessionProfileSnapshot
from mm_prof.profile.va import value_area
from mm_prof.strategy.params import SPEC_VERSION, StrategyParams

from stink_quoter.futures.shadow.binance_um_feed import pf_to_um


def _h11_from_toxicity(tox: dict[str, object]) -> tuple[float, float]:
    """Map live absorption / signed flow to H11 fade sign + strength."""
    if not tox.get("valid"):
        return 0.0, 0.0
    absorption = float(tox.get("absorption") or 0.0)
    signed = float(tox.get("signed_notional_60") or 0.0)
    if not np.isfinite(absorption) or abs(absorption) < 0.05:
        return 0.0, 0.0
    # Fade against absorbed aggression (STRATEGY_SPEC / H11 cell).
    fade_sign = -float(np.sign(signed)) if abs(signed) > 1e-9 else -float(np.sign(absorption))
    strength = float(np.clip(abs(absorption), 0.0, 1.0))
    return fade_sign, strength


def _h1b1_stability(mid: float, poc: float, vwap_std: float) -> float:
    if not (np.isfinite(mid) and np.isfinite(poc) and poc > 0):
        return 0.5
    z = abs(mid - poc) / poc
    base = float(np.clip(1.0 - z * 80.0, 0.35, 1.0))
    if np.isfinite(vwap_std) and vwap_std > 0:
        vz = abs(mid - poc) / vwap_std
        base = min(base, float(np.clip(1.0 - vz * 0.15, 0.35, 1.0)))
    return base


@dataclass(slots=True)
class PairProfileState:
    pair: str
    um: str
    vwap: HotPathVWAPState = field(default_factory=HotPathVWAPState)
    profile: HotPathProfileState = field(default_factory=HotPathProfileState)
    session: SessionProfileSnapshot | None = None
    trade_cursor: int = 0
    last_va_mono: float = 0.0
    h11_fade_sign: float = 0.0
    h11_strength: float = 0.0
    depth_imbalance: float = 0.0


@dataclass
class TickMmProfileBridge:
    """Per-pair Binance UM tape → mm_prof ``build_quote_decision`` inputs."""

    pairs: list[str]
    va_refresh_s: float = 60.0
    params: StrategyParams = field(default_factory=StrategyParams)
    _state: dict[str, PairProfileState] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.params.spec_version != SPEC_VERSION:
            raise ValueError(
                f"params.spec_version={self.params.spec_version!r} != {SPEC_VERSION!r}"
            )
        for pair in self.pairs:
            um = pf_to_um(pair)
            self._state[pair] = PairProfileState(pair=pair, um=um)

    def ingest_binance(self, binance: object, *, now_ms: int | None = None) -> None:
        """Drain new UM trades + depth into hot-path accumulators."""
        t_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        for st in self._state.values():
            self._ingest_pair(st, binance, t_ms)

    def _ingest_pair(self, st: PairProfileState, binance: object, now_ms: int) -> None:
        new_rows, st.trade_cursor = binance.drain_trades(st.um, since_index=st.trade_cursor)  # type: ignore[attr-defined]
        for ts_ms, px, qty, _is_buyer_maker in new_rows:
            ts_us = int(ts_ms) * 1000
            st.vwap.update(ts_us, px, qty)
            st.profile.update(ts_us, px, qty)
        snap = binance.toxicity_snapshot(st.um, now_ms)  # type: ignore[attr-defined]
        fade, strength = _h11_from_toxicity(snap)
        if fade != 0.0:
            st.h11_fade_sign = fade
            st.h11_strength = strength
        bands = binance.band_depths(st.um)  # type: ignore[attr-defined]
        if bands.get("valid"):
            bid = float(bands.get("bid_near") or 0.0)
            ask = float(bands.get("ask_near") or 0.0)
            tot = bid + ask
            if tot > 0:
                st.depth_imbalance = (bid - ask) / tot
        self._maybe_refresh_va(st)

    def _maybe_refresh_va(self, st: PairProfileState) -> None:
        now = time.monotonic()
        if now - st.last_va_mono < self.va_refresh_s:
            return
        prices, volumes = st.profile.as_level_arrays()
        if prices.size < 3:
            return
        poc, vah, val, total = value_area(prices, volumes)
        if poc is None:
            return
        vwap = st.vwap.vwap if st.vwap.sum_q > 0 else float(poc)
        vwap_std = st.vwap.vwap_std
        st.session = SessionProfileSnapshot(
            symbol=st.um,
            session_id=f"rolling_{st.pair}",
            session_name="rolling",
            session_start=int(st.vwap.last_ts or 0),
            session_end=int(time.time() * 1_000_000),
            poc=float(poc),
            vah=float(vah) if vah is not None else float(poc),
            val=float(val) if val is not None else float(poc),
            total_volume=float(total),
            vwap=float(vwap) if np.isfinite(vwap) else float(poc),
            vwap_std=float(vwap_std) if np.isfinite(vwap_std) else float("nan"),
        )
        st.last_va_mono = now

    def decision_inputs(self, pair: str, *, mid: float, inventory: float) -> dict[str, float]:
        st = self._state[pair]
        sess = st.session
        poc = float(sess.poc) if sess is not None else float("nan")
        vah = float(sess.vah) if sess is not None else float("nan")
        val = float(sess.val) if sess is not None else float("nan")
        vwap_session = float(sess.vwap) if sess is not None else float("nan")
        vwap_std = float(sess.vwap_std) if sess is not None else float("nan")
        vwap_hot = st.vwap.vwap
        stability = _h1b1_stability(mid, poc, vwap_std)
        max_pos = self.params.max_pos
        # Scale inventory to research unit notional (engine applies USD cap separately).
        inv_norm = inventory / max_pos if max_pos > 0 else 0.0
        return {
            "mid": mid,
            "inventory": inv_norm * max_pos,
            "vwap_hot": float(vwap_hot),
            "vwap_session": vwap_session,
            "vwap_std": vwap_std,
            "poc": poc,
            "vah": vah,
            "val": val,
            "h1b1_stability": stability,
            "h11_fade_sign": st.h11_fade_sign,
            "h11_strength": st.h11_strength,
            "depth_imbalance": st.depth_imbalance,
        }


__all__ = ["TickMmProfileBridge", "PairProfileState"]
