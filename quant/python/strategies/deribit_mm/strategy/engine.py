"""Pure market-making engine ported from archival example.py.

No network I/O. Consumes synthetic / cached book + account snapshots and emits
layered quote intents (≤5 per side) with vol/EWMA, TTE position limits,
inventory price skew (legacy), AS reservation (``DERIBIT_MM_QUOTE_MODEL=as``),
or join-as fee/book width + AS skew only (``join_as`` / ``as_skew_only``),
and Bollinger-band gate.

Defaults tuned for the event+SHM path using ClickHouse ``deribit_btc`` + local
tape evidence (see ``research/MM_RISK_SHM_TUNING.md``): DVOL ~36%, 1-tick books,
small adverse markout → slightly wider base spread, tighter inventory caps,
inventory mid skew. Quote model default remains **legacy** until paper soak.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from deribit_mm.strategy.basis_features import BasisFeatureConfig, compute_basis_snapshot
from deribit_mm.strategy.features import BollingerTracker
from deribit_mm.strategy.fees import FeeSchedule
from deribit_mm.strategy.portfolio import build_delta_state

BP = 1e-4
BTC_SYMBOL = "btc"
CONTRACT_SIZE = 10.0
COV_RETURN_CAP = 100.0
DECAY_POS_LIM = 0.1
FORECAST_RETURN_CAP = 20.0  # parity with example.py (unused in vol path)
MIN_ORDER_SIZE = 10.0
MAX_LAYERS = 5
# Evidence: CH book ~1 tick; mild adverse markout → 1.0 bp base (was 0.5).
# Fee floor (maker+buffer ≈ 2.0 bps @ standard tier) raises this via FeeSchedule.
MKT_IMPACT = 1.0 * BP
NLAGS = 2
PCT = 100 * BP
# archival: EWMA_WGT_COV = 4 (% points); then *= PCT → 0.04
EWMA_WGT_COV = 4 * PCT
# Defensive vs archival 100%/200% — paper→live readiness on multi-instrument book.
PCT_LIM_LONG = 50 * PCT
PCT_LIM_SHORT = 100 * PCT
PCT_QTY_BASE = 50 * BP
RISK_CHARGE_VOL = 0.35
SECONDS_IN_DAY = 3600 * 24
SECONDS_IN_YEAR = 365 * SECONDS_IN_DAY
# CH btc_usd DVOL ~35.9%; prior slightly above observed.
VOL_PRIOR = 40 * PCT
BB_CANCEL_WIDTH = 0.55
BB_NO_TRADE_WIDTH = 0.45
# Shift fair mid by this many bps at full long capacity (linear in inv frac).
INVENTORY_SKEW_BPS = 5.0
# Extra skew from portfolio net futures delta / equity (delta-neutral book).
PORTFOLIO_SKEW_BPS = 8.0
# Per-name hard stop in BTC (size_currency). Portfolio net capped separately.
MAX_POSITION_BTC = 0.0008
# Default layers: 1 for micro equity (override via DERIBIT_MM_MAX_LAYERS).
DEFAULT_MAX_LAYERS = 1
# Hard fuse: |net futures delta| ≥ this → flatten_required (runner closes).
MAX_NET_DELTA_BTC = 0.00035
# Quote path: ``legacy`` | ``as`` | ``join_as`` (alias ``as_skew_only``).
DEFAULT_QUOTE_MODEL = "legacy"
# Ladder knobs when QUOTE_MODEL=as|join_as (also used if MAX_LAYERS>1 on AS path).
DEFAULT_LAYER_STEP_BPS = 1.0
DEFAULT_SIZE_GROWTH = 1.5
# join_as: half := max(fee_floor, book_half + join_buffer). Mirror Kraken.
DEFAULT_BOOK_JOIN_BUFFER_BPS = 1.0
# |r−mid| ≥ this → reason as_skew (else as_join) under join_as.
SKEW_REASON_EPS_BPS = 0.25
QUOTE_MODELS = frozenset({"legacy", "as", "join_as", "as_skew_only"})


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


def _normalize_quote_model(raw: str, default: str = DEFAULT_QUOTE_MODEL) -> str:
    model = str(raw or "").strip().lower()
    if model == "as_skew_only":
        return "join_as"
    if model in ("as", "legacy", "join_as"):
        return model
    d = str(default or "").strip().lower()
    if d == "as_skew_only":
        return "join_as"
    return d if d in ("as", "legacy", "join_as") else DEFAULT_QUOTE_MODEL


def _env_quote_model(default: str = DEFAULT_QUOTE_MODEL) -> str:
    raw = os.environ.get("DERIBIT_MM_QUOTE_MODEL", "").strip().lower()
    return _normalize_quote_model(raw, default)


def ticksize_floor(price: float, tick: float) -> float:
    if tick <= 0:
        return price
    return math.floor(price / tick + 1e-12) * tick


def ticksize_ceil(price: float, tick: float) -> float:
    if tick <= 0:
        return price
    return math.ceil(price / tick - 1e-12) * tick


def _usd_amount(price: float, qty_btc: float, contract_size: float, min_order: float) -> float:
    """Deribit BTC futures ``amount`` is USD; step by ``contract_size`` (usually 10)."""
    con = contract_size if contract_size > 0 else 10.0
    raw = abs(float(price) * float(qty_btc))
    n = max(1, int(round(raw / con)))
    amt = float(n * con)
    return max(float(min_order), amt)


@dataclass(frozen=True)
class EngineConfig:
    max_layers: int = DEFAULT_MAX_LAYERS
    contract_size: float = CONTRACT_SIZE
    min_order_size: float = MIN_ORDER_SIZE
    mkt_impact: float = MKT_IMPACT
    pct_lim_long: float = PCT_LIM_LONG
    pct_lim_short: float = PCT_LIM_SHORT
    pct_qty_base: float = PCT_QTY_BASE
    risk_charge_vol: float = RISK_CHARGE_VOL
    decay_pos_lim: float = DECAY_POS_LIM
    vol_prior: float = VOL_PRIOR
    ewma_wgt_cov: float = EWMA_WGT_COV
    cov_return_cap: float = COV_RETURN_CAP
    bb_window: int = 20
    bb_cancel_width: float = BB_CANCEL_WIDTH
    bb_no_trade_width: float = BB_NO_TRADE_WIDTH
    n_lags: int = NLAGS
    inventory_skew_bps: float = INVENTORY_SKEW_BPS
    portfolio_skew_bps: float = PORTFOLIO_SKEW_BPS
    max_position_btc: float = MAX_POSITION_BTC
    max_net_delta_btc: float = MAX_NET_DELTA_BTC
    fees: FeeSchedule = FeeSchedule()
    # ``legacy`` | ``as`` | ``join_as`` — see DERIBIT_MM_QUOTE_MODEL.
    quote_model: str = DEFAULT_QUOTE_MODEL
    layer_step_bps: float = DEFAULT_LAYER_STEP_BPS
    size_growth: float = DEFAULT_SIZE_GROWTH
    # join_as only: added to book half before max with fee floor.
    book_join_buffer_bps: float = DEFAULT_BOOK_JOIN_BUFFER_BPS
    # Binance basis / microprice fair — OFF unless DERIBIT_MM_BASIS_FEATURES=1
    # and caller passes binance_* into compute_quotes (runner pulls from tape bus).
    basis: BasisFeatureConfig = BasisFeatureConfig()

    @classmethod
    def from_env(cls) -> EngineConfig:
        """Override knobs from ``DERIBIT_MM_*`` env (deploy keeps LIVE_ORDERS=0)."""
        fees = FeeSchedule.from_env()
        raw_impact = _env_float("DERIBIT_MM_MKT_IMPACT_BPS", MKT_IMPACT / BP) * BP
        return cls(
            max_layers=_env_int("DERIBIT_MM_MAX_LAYERS", DEFAULT_MAX_LAYERS),
            min_order_size=_env_float("DERIBIT_MM_MIN_ORDER_SIZE", MIN_ORDER_SIZE),
            mkt_impact=fees.effective_half_spread(raw_impact),
            pct_lim_long=_env_float("DERIBIT_MM_PCT_LIM_LONG", PCT_LIM_LONG / PCT) * PCT,
            pct_lim_short=_env_float("DERIBIT_MM_PCT_LIM_SHORT", PCT_LIM_SHORT / PCT)
            * PCT,
            pct_qty_base=_env_float("DERIBIT_MM_PCT_QTY_BASE_BPS", PCT_QTY_BASE / BP)
            * BP,
            risk_charge_vol=_env_float("DERIBIT_MM_RISK_CHARGE_VOL", RISK_CHARGE_VOL),
            vol_prior=_env_float("DERIBIT_MM_VOL_PRIOR", VOL_PRIOR / PCT) * PCT,
            bb_cancel_width=_env_float("DERIBIT_MM_BB_CANCEL", BB_CANCEL_WIDTH),
            bb_no_trade_width=_env_float("DERIBIT_MM_BB_NO_TRADE", BB_NO_TRADE_WIDTH),
            inventory_skew_bps=_env_float(
                "DERIBIT_MM_INVENTORY_SKEW_BPS", INVENTORY_SKEW_BPS
            ),
            portfolio_skew_bps=_env_float(
                "DERIBIT_MM_PORTFOLIO_SKEW_BPS", PORTFOLIO_SKEW_BPS
            ),
            max_position_btc=_env_float(
                "DERIBIT_MM_MAX_POSITION_BTC", MAX_POSITION_BTC
            ),
            max_net_delta_btc=_env_float(
                "DERIBIT_MM_MAX_NET_DELTA_BTC", MAX_NET_DELTA_BTC
            ),
            fees=fees,
            quote_model=_env_quote_model(DEFAULT_QUOTE_MODEL),
            layer_step_bps=_env_float(
                "DERIBIT_MM_LAYER_STEP_BPS", DEFAULT_LAYER_STEP_BPS
            ),
            size_growth=_env_float("DERIBIT_MM_SIZE_GROWTH", DEFAULT_SIZE_GROWTH),
            book_join_buffer_bps=_env_float(
                "DERIBIT_MM_BOOK_JOIN_BUFFER_BPS", DEFAULT_BOOK_JOIN_BUFFER_BPS
            ),
            basis=BasisFeatureConfig.from_env(),
        )

@dataclass(frozen=True)
class QuoteLayer:
    side: str  # buy | sell
    price: float
    amount: float  # contracts (Deribit amount)
    layer: int
    reduce_only: bool = False


@dataclass
class QuoteIntent:
    instrument_name: str
    bids: list[QuoteLayer] = field(default_factory=list)
    asks: list[QuoteLayer] = field(default_factory=list)
    # Book-wide hard fuse vs this name only — runner must not N× cancel_all on soft.
    cancel_all: bool = False
    cancel_instrument: bool = False
    no_trade: bool = False
    # Hard band: runner owns reduce-only flatten (Agent F).
    flatten_required: bool = False
    bb_width_pct: float | None = None
    mid: float | None = None
    reason: str = ""
    quote_model: str = ""
    half_bps: float | None = None
    skew_bps: float | None = None
    book_spread_bps: float | None = None
    fee_floor_bps: float | None = None
    # Cross-sectional delta hedge diagnostics (when DERIBIT_MM_XS_DELTA_HEDGE=1).
    xs_band: str = ""
    xs_reason: str = ""
    bid_reduce_only: bool = False
    ask_reduce_only: bool = False
    # Trend / fair regulator diagnostics (DERIBIT_MM_TREND_FAIR=1).
    trend_regime: str = ""
    trend_z: float | None = None
    trend_skew_bps: float | None = None
    trend_q_target: float | None = None
    trend_width_pad_bps: float | None = None
    trend_fair: float | None = None


@dataclass
class InstrumentMeta:
    instrument_name: str
    tick_size: float
    price_precision: int = 2
    expiration: datetime | None = None
    contract_size: float = CONTRACT_SIZE


@dataclass(frozen=True)
class BookLevel:
    price: float
    amount: float


@dataclass(frozen=True)
class OpenOrderView:
    """Minimal open-order view for BBO exclusion (v2 field names)."""

    order_id: str
    direction: str  # buy | sell
    price: float
    amount: float


def bbo_excluding_own(
    bids: Sequence[BookLevel | Mapping[str, Any]],
    asks: Sequence[BookLevel | Mapping[str, Any]],
    open_orders: Sequence[OpenOrderView | Mapping[str, Any]],
    tick_size: float,
) -> tuple[float | None, float | None]:
    """Best bid/ask excluding levels fully covered by our own orders."""

    def _lvl(x: BookLevel | Mapping[str, Any]) -> BookLevel:
        if isinstance(x, BookLevel):
            return x
        return BookLevel(float(x["price"]), float(x.get("amount", x.get("quantity", 0))))

    def _ord(x: OpenOrderView | Mapping[str, Any]) -> OpenOrderView:
        if isinstance(x, OpenOrderView):
            return x
        return OpenOrderView(
            order_id=str(x.get("order_id") or x.get("orderId") or ""),
            direction=str(x["direction"]),
            price=float(x["price"]),
            amount=float(x.get("amount", x.get("quantity", 0))),
        )

    err = tick_size * 0.1 if tick_size > 0 else 1e-8
    bid_ords = [_ord(o) for o in open_orders if _ord(o).direction == "buy"]
    ask_ords = [_ord(o) for o in open_orders if _ord(o).direction == "sell"]

    best_bid = None
    for raw in bids:
        lvl = _lvl(raw)
        match = sum(o.amount for o in bid_ords if abs(lvl.price - o.price) < err)
        if match < lvl.amount:
            best_bid = lvl.price
            break

    best_ask = None
    for raw in asks:
        lvl = _lvl(raw)
        match = sum(o.amount for o in ask_ords if abs(lvl.price - o.price) < err)
        if match < lvl.amount:
            best_ask = lvl.price
            break

    return best_bid, best_ask


class MarketMakerEngine:
    """Stateless-ish quote calculator with per-instrument BB + vol state."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        cfg = config or EngineConfig.from_env()
        if cfg.max_layers > MAX_LAYERS:
            cfg = replace(cfg, max_layers=MAX_LAYERS)
        if cfg.max_layers < 1:
            cfg = replace(cfg, max_layers=1)
        model = _normalize_quote_model(
            str(cfg.quote_model or DEFAULT_QUOTE_MODEL), DEFAULT_QUOTE_MODEL
        )
        if model != cfg.quote_model:
            cfg = replace(cfg, quote_model=model)
        self.config = cfg
        self.vols: dict[str, float] = {BTC_SYMBOL: self.config.vol_prior}
        self._bb: dict[str, BollingerTracker] = {}
        self._ts: list[dict[str, Any]] = [
            {} for _ in range(self.config.n_lags + 1)
        ]
        self.cancelled_streak = 0
        self.vol_stop_count = 0
        # Online EWMA of Deribit−Binance basis (only updated when basis feed present).
        from deribit_mm.strategy.basis_features import BasisEwma

        self._basis_ewma = BasisEwma(halflife_s=float(cfg.basis.ewma_halflife_s))
        self._last_basis_snap = None
        # Per-name Cartea α trackers (noop unless DERIBIT_MM_MO_ALPHA=1).
        self._mo_alpha: dict[str, Any] = {}
        # Dedup keys (trade_id or ts|side|price) so full-window tape pulls do not
        # re-shock α every quote cycle.
        self._mo_alpha_seen: dict[str, set[str]] = {}
        # Per-name VWAP/EMA/HMA trend regulator (noop unless TREND_FAIR=1).
        self._trend_fair: dict[str, Any] = {}
        self._last_trend_snap: dict[str, Any] = {}
        # Per-name fair_full / fair_full_ema (noop unless DERIBIT_MM_FAIR_MID=1).
        self._fair_mid: dict[str, Any] = {}
        self._fair_mid_seen: dict[str, set[str]] = {}
        self._last_fair_mid_snap: dict[str, Any] = {}

    def ensure_symbols(self, instrument_names: Sequence[str]) -> None:
        for name in instrument_names:
            self.vols.setdefault(name, self.config.vol_prior)
            self._bb.setdefault(name, BollingerTracker(window=self.config.bb_window))

    def update_vol_from_mids(
        self,
        spot: float,
        mids: Mapping[str, float],
        now: datetime | None = None,
    ) -> None:
        """EWMA variance update mirroring example.py update_timeseries/update_vols."""
        now = now or datetime.now(timezone.utc)
        # shift lags
        for t in range(self.config.n_lags, 0, -1):
            self._ts[t] = dict(self._ts[t - 1])
        row: dict[str, Any] = {"timestamp": now, BTC_SYMBOL: float(spot)}
        for k, mid in mids.items():
            if mid is not None and math.isfinite(mid):
                row[k] = float(mid)
                self.vols.setdefault(k, self.config.vol_prior)
        self._ts[0] = row

        t0 = self._ts[0].get("timestamp")
        t1 = self._ts[1].get("timestamp")
        if t0 is None or t1 is None:
            return
        dt = (t0 - t1).total_seconds()
        if dt <= 0:
            return
        nsecs = SECONDS_IN_YEAR
        cov_cap = self.config.cov_return_cap / nsecs
        w = self.config.ewma_wgt_cov
        symbols = {BTC_SYMBOL, *mids.keys()}
        for s in symbols:
            x0 = self._ts[0].get(s)
            x1 = self._ts[1].get(s)
            if x0 is None or x1 is None or x1 == 0:
                continue
            dx = x0 / x1 - 1.0
            v = min(dx**2 / dt, cov_cap) * nsecs
            prev = self.vols.get(s, self.config.vol_prior) ** 2
            self.vols[s] = math.sqrt(w * v + (1.0 - w) * prev)

    def compute_quotes(
        self,
        instrument: InstrumentMeta | Mapping[str, Any],
        *,
        bid: float | None,
        ask: float | None,
        spot: float,
        equity_btc: float,
        position_size: float,
        n_instruments: int,
        open_bid_count: int = 0,
        open_ask_count: int = 0,
        portfolio_net_delta_btc: float = 0.0,
        now: datetime | None = None,
        recent_prints: Sequence[Any] | None = None,
        recent_mids: Sequence[Any] | None = None,
        # Optional Binance USDM BBO — ignored unless DERIBIT_MM_BASIS_FEATURES=1.
        binance_mid: float | None = None,
        binance_bid: float | None = None,
        binance_ask: float | None = None,
        binance_bid_sz: float | None = None,
        binance_ask_sz: float | None = None,
        # Deribit L1 sizes (gateway BBO amounts) — overlays; ignored if None.
        bid_sz: float | None = None,
        ask_sz: float | None = None,
        ts_ms: int | None = None,
        # Carry target (DVOL−RV → target net Δ). Ignored unless CARRY_TARGET=1.
        carry_target_btc: float | None = None,
        carry_score: float | None = None,
        # Optional reservation mid override (research fair_mid / green line).
        # When set (>0), replaces local mid / basis fair for AS reservation only;
        # join_as width / BBO still use local book mid.
        fair_mid_px: float | None = None,
    ) -> QuoteIntent:
        meta = self._as_meta(instrument)
        name = meta.instrument_name
        self.ensure_symbols([name])
        now = now or datetime.now(timezone.utc)
        cfg = self.config

        intent = QuoteIntent(instrument_name=name)
        intent.quote_model = str(cfg.quote_model or DEFAULT_QUOTE_MODEL)

        if equity_btc <= 0 or spot <= 0:
            intent.reason = "no_equity_or_spot"
            intent.no_trade = True
            return intent

        # Soft / hard net-delta bands (hard = max_net fuse; soft ≈ 60% by default).
        # When CARRY_TARGET is on, bands apply to |net − target| (variance around
        # carry-implied portfolio), not flat zero.
        cfg_hard = float(cfg.max_net_delta_btc or 0.0)
        net_for_band = float(portfolio_net_delta_btc)
        carry_on = False
        carry_tgt = 0.0
        carry_sc = 0.0
        try:
            from deribit_mm.strategy.carry_target import (
                CarryTargetConfig,
                carry_target_enabled,
                gross_size_mult,
                target_error,
            )

            carry_cfg = CarryTargetConfig.from_env()
            if carry_cfg.enabled and carry_target_btc is not None:
                carry_on = True
                carry_tgt = float(carry_target_btc)
                carry_sc = float(carry_score or 0.0)
                net_for_band = target_error(float(portfolio_net_delta_btc), carry_tgt)
        except ImportError:
            carry_on = False

        trend_tgt_prior = 0.0
        delta = build_delta_state(
            net=float(net_for_band),
            equity_btc=float(equity_btc),
            hard_btc=cfg_hard if cfg_hard > 0 else 0.0,
        )
        soft_btc = float(delta.soft_band)
        hard_btc = float(delta.hard_band)
        mode = delta.band
        hs = delta.hedge

        # Re-center soft/hard bands on trend q* (additive with carry target).
        try:
            from deribit_mm.strategy.trend_fair import (
                q_target_btc as _trend_q_btc,
                trend_fair_enabled,
            )

            if trend_fair_enabled() and soft_btc > 0.0:
                prev = self._last_trend_snap.get(name)
                if prev is not None and str(getattr(prev, "regime", "")) == "reversion":
                    trend_tgt_prior = float(_trend_q_btc(prev, soft_btc))
                    if abs(trend_tgt_prior) > 1e-15:
                        center = (carry_tgt if carry_on else 0.0) + trend_tgt_prior
                        net_for_band = float(portfolio_net_delta_btc) - center
                        delta = build_delta_state(
                            net=float(net_for_band),
                            equity_btc=float(equity_btc),
                            hard_btc=cfg_hard if cfg_hard > 0 else 0.0,
                        )
                        soft_btc = float(delta.soft_band)
                        hard_btc = float(delta.hard_band)
                        mode = delta.band
                        hs = delta.hedge
        except Exception:
            trend_tgt_prior = 0.0

        # Absolute |net| fuse when carrying a non-zero target.
        if carry_on and hard_btc > 0:
            abs_cap = abs(carry_tgt) + hard_btc
            if abs(float(portfolio_net_delta_btc)) >= abs_cap - 1e-15:
                mode = "hard"

        if mode == "hard":
            # Hard fuse: cancel resting + signal flatten; runner owns reduce-only.
            intent.reason = "max_net_delta"
            intent.flatten_required = True
            intent.cancel_all = True
            intent.no_trade = True
            return intent

        if cfg.max_position_btc > 0 and abs(position_size) >= cfg.max_position_btc:
            intent.reason = "max_position"
            intent.cancel_instrument = True
            intent.no_trade = True
            return intent

        n_inst = max(1, int(n_instruments))
        # example.py: equity * pct_lim / len(futures) — shared book capacity
        pos_lim_long = equity_btc * cfg.pct_lim_long / n_inst
        pos_lim_short = equity_btc * cfg.pct_lim_short / n_inst
        if meta.expiration is not None:
            expi = meta.expiration
            if expi.tzinfo is None:
                expi = expi.replace(tzinfo=timezone.utc)
            tte = max(0.0, (expi - now).total_seconds() / SECONDS_IN_DAY)
            pos_decay = 1.0 - math.exp(-cfg.decay_pos_lim * tte)
            pos_lim_long *= pos_decay
            pos_lim_short *= pos_decay
        # Capacity before inventory adjustment (for skew scale).
        raw_lim_long = max(pos_lim_long, 1e-12)
        # Local inventory (example.py pos_lim_* += pos) plus equal-weight portfolio
        # share so a flat name still gets correcting-side capacity when the book
        # is skewed (long book → more asks / shorts).
        port_share = float(portfolio_net_delta_btc) / float(n_inst)
        inv_for_lim = float(position_size) + port_share
        pos_lim_long = max(0.0, pos_lim_long - inv_for_lim)
        pos_lim_short = max(0.0, pos_lim_short + inv_for_lim)

        # Real BTC exposure of min USD clip (limits use size_currency units).
        # Order amount stays USD stepped by contract_size (Deribit BTC futures).
        min_order_size_btc = cfg.min_order_size / spot
        # |position| that cannot form even one contract-step closing clip. Such
        # inventory must count as flat everywhere downstream, or the reduce-only
        # close side becomes unsizable and takes the add side with it.
        dust_btc = 0.0
        try:
            from deribit_mm.strategy.xs_delta_hedge import dust_threshold_btc

            dust_btc = dust_threshold_btc(
                spot=float(spot),
                min_order_usd=float(cfg.min_order_size),
                contract_size=float(meta.contract_size or cfg.contract_size),
            )
        except ImportError:
            dust_btc = 0.0
        qtybtc = max(cfg.pct_qty_base * equity_btc, min_order_size_btc)
        nbids = min(math.trunc(pos_lim_long / qtybtc) if qtybtc > 0 else 0, cfg.max_layers)
        nasks = min(math.trunc(pos_lim_short / qtybtc) if qtybtc > 0 else 0, cfg.max_layers)
        # Portfolio headroom: another min clip must not breach max_net_delta.
        # (Runner also budgets clips across names in one book cycle.)
        room_long = math.inf
        room_short = math.inf
        if hard_btc > 0 and min_order_size_btc > 0:
            if carry_on:
                upper = carry_tgt + hard_btc
                lower = carry_tgt - hard_btc
                room_long = upper - float(portfolio_net_delta_btc)
                room_short = float(portfolio_net_delta_btc) - lower
            else:
                room_long = hard_btc - float(portfolio_net_delta_btc)
                room_short = hard_btc + float(portfolio_net_delta_btc)
            if room_long < min_order_size_btc:
                nbids = 0
            if room_short < min_order_size_btc:
                nasks = 0

        # Soft band: hedge-only correcting side (no book-wide cancel_all).
        # Opposite side is omitted so runner reconcile cancels resting opposite.
        hedge_mode = mode == "soft" and hs is not None
        if hedge_mode:
            if hs == "ask":
                nbids = 0
                if nasks < 1 and room_short >= min_order_size_btc and qtybtc > 0:
                    nasks = 1
            elif hs == "bid":
                nasks = 0
                if nbids < 1 and room_long >= min_order_size_btc and qtybtc > 0:
                    nbids = 1

        # Cross-sectional delta hedge (default OFF). Prefer RO close-side on
        # names that shrink portfolio |net|; inventory_withdraw before hard fuse.
        xs_plan = None
        xs_cfg = None
        try:
            from deribit_mm.strategy.xs_delta_hedge import (
                XsDeltaConfig,
                apply_plan_to_clips,
                plan_instrument,
            )
            from deribit_mm.strategy.inventory_withdraw import (
                InventoryWithdrawConfig,
                evaluate_inventory_withdraw,
                inventory_withdraw_enabled,
            )

            xs_cfg = XsDeltaConfig.from_env()
            inv_dec = None
            if xs_cfg.enabled or inventory_withdraw_enabled():
                inv_cfg = InventoryWithdrawConfig.from_env()
                if xs_cfg.enabled and xs_cfg.inventory_withdraw:
                    inv_cfg = InventoryWithdrawConfig(
                        enabled=True,
                        soft_frac=inv_cfg.soft_frac,
                        hard_frac=inv_cfg.hard_frac,
                    )
                if inv_cfg.enabled and soft_btc > 0:
                    inv_net = (
                        float(net_for_band)
                        if carry_on
                        else float(portfolio_net_delta_btc)
                    )
                    inv_dec = evaluate_inventory_withdraw(
                        inv_net, soft_btc, config=inv_cfg
                    )
            if xs_cfg.enabled:
                xs_net = float(net_for_band) if carry_on else float(portfolio_net_delta_btc)
                xs_plan = plan_instrument(
                    instrument=name,
                    local_btc=float(position_size),
                    net_delta=xs_net,
                    band=mode,
                    hedge=hs,
                    soft_band=soft_btc,
                    hard_band=hard_btc,
                    config=xs_cfg,
                    inv_withdraw=inv_dec,
                    nbids=nbids,
                    nasks=nasks,
                    dust_btc=dust_btc,
                )
                nbids, nasks = apply_plan_to_clips(
                    plan=xs_plan,
                    nbids=nbids,
                    nasks=nasks,
                    net_delta=xs_net,
                    reserve_hedge=xs_cfg.reserve_hedge_clips,
                    dust_btc=dust_btc,
                )
                intent.xs_band = str(mode)
                intent.xs_reason = xs_plan.reason
                intent.bid_reduce_only = xs_plan.bid_reduce_only
                intent.ask_reduce_only = xs_plan.ask_reduce_only
                if xs_plan.size_mult > 0 and xs_plan.size_mult != 1.0:
                    qtybtc = max(min_order_size_btc, qtybtc * float(xs_plan.size_mult))
                if carry_on:
                    try:
                        sm = gross_size_mult(carry_sc)
                        if sm > 0 and sm != 1.0:
                            qtybtc = max(min_order_size_btc, qtybtc * float(sm))
                        intent.xs_reason = (
                            (intent.xs_reason + "+carry_tgt")
                            if intent.xs_reason
                            else "carry_tgt"
                        )
                    except Exception:
                        pass
                if mode == "soft":
                    hedge_mode = True
            elif inv_dec is not None:
                if inv_dec.no_trade_bid:
                    nbids = 0
                if inv_dec.no_trade_ask:
                    nasks = 0
                if inv_dec.size_mult > 0 and inv_dec.size_mult != 1.0:
                    qtybtc = max(min_order_size_btc, qtybtc * float(inv_dec.size_mult))
                if inv_dec.reason not in ("ok", "disabled", "bad_band", ""):
                    intent.xs_reason = inv_dec.reason
        except ImportError:
            xs_plan = None

        place_bids = nbids > 0
        place_asks = nasks > 0
        if not place_bids and not place_asks:
            intent.reason = "hedge_mode" if hedge_mode else "position_limits"
            if xs_plan is not None and xs_plan.reason not in ("ok", ""):
                intent.reason = xs_plan.reason
            # Soft: cancel this name's resting (both sides idle); never cancel_all.
            if hedge_mode or (xs_plan is not None and mode == "soft"):
                intent.cancel_instrument = True
            intent.no_trade = True
            return intent

        bid_mkt, ask_mkt = bid, ask
        if bid_mkt is None and ask_mkt is None:
            bid_mkt = ask_mkt = spot
        elif bid_mkt is None:
            bid_mkt = min(spot, ask_mkt)  # type: ignore[arg-type]
        elif ask_mkt is None:
            ask_mkt = max(spot, bid_mkt)
        mid_mkt = 0.5 * (float(bid_mkt) + float(ask_mkt))
        intent.mid = mid_mkt

        book_spread_bps = 0.0
        if (
            bid is not None
            and ask is not None
            and float(bid) > 0.0
            and float(ask) > float(bid)
            and mid_mkt > 0.0
        ):
            book_spread_bps = (float(ask) - float(bid)) / mid_mkt * 1e4
        intent.book_spread_bps = book_spread_bps

        # Optional Binance basis fair (OFF by default — runner passes tape bus mid).
        fair_mid = mid_mkt
        basis_reason = ""
        bn_mid = binance_mid
        if bn_mid is None and binance_bid is not None and binance_ask is not None:
            bn_mid = 0.5 * (float(binance_bid) + float(binance_ask))
        if cfg.basis.enabled and (
            bn_mid is not None or binance_bid is not None or binance_ask is not None
        ):
            basis_snap = compute_basis_snapshot(
                mid_mkt,
                binance_mid=bn_mid,
                binance_bid=binance_bid,
                binance_ask=binance_ask,
                binance_bid_sz=binance_bid_sz,
                binance_ask_sz=binance_ask_sz,
                ewma=self._basis_ewma,
                ts_ms=ts_ms,
                config=cfg.basis,
            )
            self._last_basis_snap = basis_snap
            fair_mid = float(basis_snap.fair_mid)
            if abs(float(basis_snap.skew_bps)) > 1e-9:
                basis_reason = "basis_skew"
            else:
                basis_reason = "basis_fair"

        # fair_full / fair_full_ema (DERIBIT_MM_FAIR_MID=1). Explicit fair_mid_px
        # (sim/research) wins; otherwise compose online from BBO + BN + prints.
        if fair_mid_px is None:
            fair_mid_px = self._fair_mid_compose(
                name,
                mid=mid_mkt,
                bid=float(bid_mkt) if bid_mkt is not None else None,
                ask=float(ask_mkt) if ask_mkt is not None else None,
                bid_sz=bid_sz,
                ask_sz=ask_sz,
                bn_mid=float(bn_mid) if bn_mid is not None else None,
                position_size=float(position_size),
                portfolio_net_delta_btc=float(portfolio_net_delta_btc),
                equity_btc=float(equity_btc),
                soft_btc=float(soft_btc),
                now=now,
                recent_prints=recent_prints,
                ts_ms=ts_ms,
            )
        if fair_mid_px is not None and float(fair_mid_px) > 0.0:
            fair_mid = float(fair_mid_px)
            basis_reason = "fair_mid" if not basis_reason else (basis_reason + "+fair_mid")

        # BB gate
        snap = self._bb[name].update(float(bid_mkt) if bid_mkt is not None else mid_mkt)
        if snap is not None:
            intent.bb_width_pct = snap.width_pct
            if snap.width_pct >= cfg.bb_cancel_width and snap.width_pct > 0:
                self.cancelled_streak = 0
                self.vol_stop_count += 1
                intent.cancel_instrument = True
                intent.no_trade = True
                intent.reason = "bb_cancel"
                return intent
            if snap.width_pct > cfg.bb_no_trade_width and snap.width_pct > 0:
                intent.no_trade = True
                intent.reason = "bb_no_trade"
                return intent

        vol = max(self.vols.get(BTC_SYMBOL, cfg.vol_prior), self.vols.get(name, cfg.vol_prior))
        tsz = meta.tick_size
        con_sz = meta.contract_size or cfg.contract_size

        # Optional toxicity widen / one-side pause (DERIBIT_MM_TOXICITY=1).
        # Cartea MO-alpha (DERIBIT_MM_MO_ALPHA=1): skew AS reservation / suppress
        # adverse side via apply_mo_alpha_reservation + no_trade_* (default off).
        tox_widen_bps, tox_no_bid, tox_no_ask = self._toxicity_adjust(
            mid_mkt,
            now=now,
            recent_prints=recent_prints,
            recent_mids=recent_mids,
        )
        mo_decision = self._mo_alpha_adjust(
            name,
            now=now,
            recent_prints=recent_prints,
        )
        mo_no_bid = bool(getattr(mo_decision, "no_trade_bid", False))
        mo_no_ask = bool(getattr(mo_decision, "no_trade_ask", False))
        if tox_no_bid or mo_no_bid:
            place_bids = False
            nbids = 0
        if tox_no_ask or mo_no_ask:
            place_asks = False
            nasks = 0
        if not place_bids and not place_asks:
            if mo_no_bid or mo_no_ask:
                intent.reason = str(getattr(mo_decision, "reason", "") or "mo_alpha_no_trade")
            else:
                intent.reason = "toxicity_no_trade"
            intent.no_trade = True
            return intent

        trend_snap = self._trend_fair_adjust(
            name,
            mid=mid_mkt,
            now=now,
            recent_prints=recent_prints,
            soft_btc=soft_btc,
        )
        trend_q_btc = 0.0
        if trend_snap is not None:
            try:
                from deribit_mm.strategy.trend_fair import q_target_btc as _tq

                if str(getattr(trend_snap, "regime", "")) == "reversion":
                    trend_q_btc = float(_tq(trend_snap, soft_btc))
            except Exception:
                trend_q_btc = 0.0
            intent.trend_regime = str(getattr(trend_snap, "regime", "") or "")
            intent.trend_z = float(getattr(trend_snap, "z", 0.0) or 0.0)
            intent.trend_skew_bps = float(getattr(trend_snap, "skew_bps", 0.0) or 0.0)
            intent.trend_q_target = float(trend_q_btc)
            intent.trend_width_pad_bps = float(
                getattr(trend_snap, "width_pad_bps", 0.0) or 0.0
            )
            intent.trend_fair = float(getattr(trend_snap, "fair_bayes", 0.0) or 0.0)

        if cfg.quote_model in ("as", "join_as"):
            self._fill_quotes_as(
                intent,
                mid=mid_mkt,
                fair_mid=fair_mid,
                vol=vol,
                tick=tsz,
                contract_size=con_sz,
                qtybtc=qtybtc,
                nbids=nbids,
                nasks=nasks,
                place_bids=place_bids,
                place_asks=place_asks,
                pos_lim_long=pos_lim_long,
                pos_lim_short=pos_lim_short,
                position_size=float(position_size),
                portfolio_net_delta_btc=float(portfolio_net_delta_btc),
                equity_btc=float(equity_btc),
                soft_btc=soft_btc,
                tox_widen_bps=tox_widen_bps,
                hedge_mode=hedge_mode,
                mo_alpha_decision=mo_decision,
                basis_reason=basis_reason,
                book_spread_bps=book_spread_bps,
                best_bid=float(bid) if bid is not None else None,
                best_ask=float(ask) if ask is not None else None,
                dust_btc=dust_btc,
                bid_sz=float(bid_sz) if bid_sz is not None else None,
                ask_sz=float(ask_sz) if ask_sz is not None else None,
                trend_snap=trend_snap,
                trend_q_target_btc=trend_q_btc,
            )
        else:
            self._fill_quotes_legacy(
                intent,
                mid=mid_mkt,
                fair_mid=fair_mid,
                vol=vol,
                tick=tsz,
                contract_size=con_sz,
                qtybtc=qtybtc,
                nbids=nbids,
                nasks=nasks,
                place_bids=place_bids,
                place_asks=place_asks,
                inv_for_lim=inv_for_lim,
                raw_lim_long=raw_lim_long,
                portfolio_net_delta_btc=float(portfolio_net_delta_btc),
                equity_btc=float(equity_btc),
                soft_btc=soft_btc,
                tox_widen_bps=tox_widen_bps,
                hedge_mode=hedge_mode,
                basis_reason=basis_reason,
                trend_snap=trend_snap,
            )

        # Optional stink / absorption outer layer (default OFF). Keeps L0;
        # replaces geometric L1+ when trusted structure+absorption exists.
        # Runs before XS RO tagging so outers inherit portfolio RO / net-Δ.
        try:
            from deribit_mm.strategy.stink_absorption import (
                StinkConfig,
                apply_stink_to_intent,
                compute_stink_levels,
                stink_absorption_enabled,
            )

            if (
                stink_absorption_enabled()
                and int(cfg.max_layers) >= 2
                and not intent.no_trade
            ):
                stink_cfg = StinkConfig.from_env()
                asof = float(now.timestamp())
                stink_res = compute_stink_levels(
                    recent_prints or (),
                    mid=float(mid_mkt),
                    asof_ts=asof,
                    tick_size=float(tsz),
                    config=stink_cfg,
                    l0_bid=intent.bids[0].price if intent.bids else None,
                    l0_ask=intent.asks[0].price if intent.asks else None,
                )
                apply_stink_to_intent(
                    intent,
                    mid=float(mid_mkt),
                    tick=float(tsz),
                    qty_btc=float(qtybtc),
                    result=stink_res,
                    cfg=stink_cfg,
                    min_usd=float(cfg.min_order_size),
                    contract_step=float(con_sz),
                    keep_l0_only=True,
                )
        except ImportError:
            pass

        # Inventory / XS reduce-only: closing-side maker clips get venue RO.
        # Join/add clips stay post_only without RO (two-sided MM intact).
        try:
            from deribit_mm.strategy.xs_delta_hedge import (
                inventory_reduce_only_enabled,
                is_dust_position,
                local_reduce_only_flags,
                tag_layers_reduce_only,
            )

            inv_ro_on = inventory_reduce_only_enabled()
            xs_ro_on = bool(
                xs_cfg is not None
                and xs_cfg.enabled
                and xs_cfg.reduce_only_on_close
            )
            dust = is_dust_position(
                float(position_size),
                spot=float(spot),
                min_order_usd=float(cfg.min_order_size),
                contract_size=float(con_sz),
            )
            # Inventory RO is the master switch — at 0 nothing is tagged, so the
            # documented disarm removes the path instead of being a no-op. Dust
            # cannot be closed with one contract step, so it counts as flat and
            # both sides quote normally.
            if not inv_ro_on or dust:
                intent.bid_reduce_only = False
                intent.ask_reduce_only = False
            else:
                bid_ro = bool(getattr(intent, "bid_reduce_only", False))
                ask_ro = bool(getattr(intent, "ask_reduce_only", False))
                # Prefer XS plan flags when the XS RO path armed them; otherwise
                # Kraken-style local close-side flags (inventory RO / fallback).
                if xs_plan is None or not (xs_ro_on and (bid_ro or ask_ro)):
                    bid_ro, ask_ro = local_reduce_only_flags(
                        float(position_size), dust_btc=dust_btc
                    )
                    intent.bid_reduce_only = bid_ro
                    intent.ask_reduce_only = ask_ro
                if bid_ro or ask_ro:
                    intent.bids = tag_layers_reduce_only(  # type: ignore[assignment]
                        intent.bids,
                        reduce_only=bid_ro,
                        local_btc=float(position_size),
                        spot=float(spot),
                        min_order_usd=float(cfg.min_order_size),
                        contract_size=float(con_sz),
                    )
                    intent.asks = tag_layers_reduce_only(  # type: ignore[assignment]
                        intent.asks,
                        reduce_only=ask_ro,
                        local_btc=float(position_size),
                        spot=float(spot),
                        min_order_usd=float(cfg.min_order_size),
                        contract_size=float(con_sz),
                    )
                    # Real inventory whose RO close clip still could not be
                    # sized: withdraw the add side rather than quote it naked.
                    if bid_ro and not intent.bids:
                        intent.asks = []
                    if ask_ro and not intent.asks:
                        intent.bids = []
                    if not intent.bids and not intent.asks:
                        intent.no_trade = True
                        intent.reason = intent.reason or "inv_ro_empty"
        except ImportError:
            pass

        # unused open counts reserved for runner edit/cancel logic
        _ = (open_bid_count, open_ask_count)
        return intent

    def _fair_mid_compose(
        self,
        name: str,
        *,
        mid: float,
        bid: float | None,
        ask: float | None,
        bid_sz: float | None,
        ask_sz: float | None,
        bn_mid: float | None,
        position_size: float,
        portfolio_net_delta_btc: float,
        equity_btc: float,
        soft_btc: float,
        now: datetime,
        recent_prints: Sequence[Any] | None,
        ts_ms: int | None,
    ) -> float | None:
        """Online fair_full / fair_full_ema reservation mid.

        No-op unless ``DERIBIT_MM_FAIR_MID=1``. Feeds aggressor prints into a
        shadow Cartea μ̂ (deduped) then returns composed ``f``.
        """
        try:
            from deribit_mm.strategy.fair_mid import FairMidState, fair_mid_enabled
            from deribit_mm.strategy.inventory import combined_inventory_q
        except ImportError:
            return None
        if not fair_mid_enabled():
            return None
        st = self._fair_mid.get(name)
        if st is None:
            st = FairMidState()
            self._fair_mid[name] = st
        seen = self._fair_mid_seen.setdefault(name, set())
        for p in list(recent_prints or ()):
            side = getattr(p, "side", None)
            if side is None and isinstance(p, Mapping):
                side = p.get("side") or p.get("direction") or p.get("aggressor")
            ts = getattr(p, "ts", None)
            if ts is None and isinstance(p, Mapping):
                ts = p.get("ts") or p.get("timestamp") or p.get("time")
            if side is None or ts is None:
                continue
            try:
                ts_f = float(ts)
            except (TypeError, ValueError):
                continue
            if ts_f > 1e12:
                ts_f /= 1000.0
            tid = getattr(p, "trade_id", None)
            if tid is None and isinstance(p, Mapping):
                tid = p.get("trade_id") or p.get("tradeId")
            px = getattr(p, "price", None)
            if px is None and isinstance(p, Mapping):
                px = p.get("price")
            key = str(tid).strip() if tid else f"{ts_f:.6f}|{side}|{px}"
            if key in seen:
                continue
            seen.add(key)
            if len(seen) > 4096:
                self._fair_mid_seen[name] = set(list(seen)[-2048:])
                seen = self._fair_mid_seen[name]
            w = getattr(p, "weight", None)
            if w is None:
                w = getattr(p, "count", None)
            if w is None and isinstance(p, Mapping):
                w = p.get("weight", p.get("count"))
            try:
                weight = abs(float(w)) if w is not None else 1.0
            except (TypeError, ValueError):
                weight = 1.0
            if weight <= 0.0 or not math.isfinite(weight):
                weight = 1.0
            try:
                st.push_trade(ts_f, str(side), weight=weight)
            except Exception:
                continue
        vol = max(
            self.vols.get(BTC_SYMBOL, self.config.vol_prior),
            self.vols.get(name, self.config.vol_prior),
        )
        try:
            q_inv = combined_inventory_q(
                local_btc=float(position_size),
                net_delta_btc=float(portfolio_net_delta_btc),
                equity_btc=float(equity_btc),
                soft_btc=float(soft_btc),
            )
        except Exception:
            q_inv = float(position_size)
        try:
            now_s = float(now.timestamp())
        except Exception:
            now_s = None
        try:
            fair = st.update(
                mid=float(mid),
                bid=bid,
                ask=ask,
                bid_sz=bid_sz,
                ask_sz=ask_sz,
                bn_mid=bn_mid,
                inv_q=float(q_inv),
                sigma=float(vol),
                ts_ms=ts_ms,
                now_s=now_s,
            )
        except Exception:
            return None
        self._last_fair_mid_snap[name] = st.last
        if fair is None or not math.isfinite(float(fair)) or float(fair) <= 0.0:
            return None
        return float(fair)

    def _trend_fair_adjust(
        self,
        name: str,
        *,
        mid: float,
        now: datetime,
        recent_prints: Sequence[Any] | None,
        soft_btc: float,
    ) -> Any | None:
        """Ingest tape + mid into per-name trend tracker; return snapshot or None.

        No-op unless ``DERIBIT_MM_TREND_FAIR=1``.
        """
        try:
            from deribit_mm.strategy.trend_fair import (
                TrendFairTracker,
                trend_fair_enabled,
            )
        except ImportError:
            return None
        if not trend_fair_enabled():
            return None
        tr = self._trend_fair.get(name)
        if tr is None:
            tr = TrendFairTracker.from_env()
            self._trend_fair[name] = tr
        if recent_prints:
            try:
                tr.ingest_prints(recent_prints)
            except Exception:
                pass
        try:
            ts = float(now.timestamp())
        except Exception:
            ts = 0.0
        try:
            snap = tr.evaluate(float(mid), now=ts, soft_btc=float(soft_btc))
        except Exception:
            return None
        self._last_trend_snap[name] = snap
        return snap

    def _toxicity_adjust(
        self,
        mid: float,
        *,
        now: datetime,
        recent_prints: Sequence[Any] | None,
        recent_mids: Sequence[Any] | None,
    ) -> tuple[float, bool, bool]:
        """Return ``(widen_bps, no_trade_bid, no_trade_ask)``.

        No-op unless ``DERIBIT_MM_TOXICITY=1`` and toxicity module is importable.
        Without tape kwargs the decision stays neutral (widen=0).
        """
        # TODO(toxicity): runner may later feed ToxicityTracker per name; kwargs
        # keep the hook testable without changing the hot path signature much.
        try:
            from deribit_mm.strategy.toxicity import (
                ToxicityConfig,
                evaluate_toxicity,
                toxicity_enabled,
            )
        except ImportError:
            return 0.0, False, False
        if not toxicity_enabled():
            return 0.0, False, False
        cfg_tox = ToxicityConfig.from_env()
        if not cfg_tox.enabled:
            return 0.0, False, False
        prints = list(recent_prints or ())
        mids = list(recent_mids or ())
        if not mids and mid > 0:
            # Single mid sample → jump=0; still allows print-only imbalance path.
            from deribit_mm.strategy.toxicity import MidSample

            mids = [MidSample(ts=now.timestamp(), mid=float(mid))]
        decision = evaluate_toxicity(
            prints,
            mids,
            now=now.timestamp(),
            config=cfg_tox,
        )
        return (
            float(decision.widen_half_spread_bps),
            bool(decision.no_trade_bid),
            bool(decision.no_trade_ask),
        )

    def _mo_alpha_adjust(
        self,
        name: str,
        *,
        now: datetime,
        recent_prints: Sequence[Any] | None,
    ) -> Any:
        """Return ``MoAlphaDecision`` (neutral when flag off / import fails).

        Ingests ``recent_prints`` into a per-name ``MoAlphaTracker`` when present;
        otherwise decays α to ``now`` so the reservation skew path stays warm.
        """
        try:
            from deribit_mm.strategy.mo_alpha import (
                MoAlphaConfig,
                MoAlphaTracker,
                mo_alpha_enabled,
            )
        except ImportError:
            return None
        if not mo_alpha_enabled():
            return None
        cfg_mo = MoAlphaConfig.from_env()
        if not cfg_mo.enabled:
            return None
        tr = self._mo_alpha.get(name)
        if tr is None:
            tr = MoAlphaTracker(cfg_mo)
            self._mo_alpha[name] = tr
        else:
            tr.config = cfg_mo
        ts_now = float(now.timestamp())
        seen = self._mo_alpha_seen.setdefault(name, set())
        for p in list(recent_prints or ()):
            side = getattr(p, "side", None)
            if side is None and isinstance(p, Mapping):
                side = p.get("side") or p.get("direction") or p.get("aggressor")
            ts = getattr(p, "ts", None)
            if ts is None and isinstance(p, Mapping):
                ts = p.get("ts") or p.get("timestamp") or p.get("time")
            if side is None or ts is None:
                continue
            try:
                ts_f = float(ts)
            except (TypeError, ValueError):
                continue
            # Accept ms epoch from venue payloads.
            if ts_f > 1e12:
                ts_f /= 1000.0
            tid = getattr(p, "trade_id", None)
            if tid is None and isinstance(p, Mapping):
                tid = p.get("trade_id") or p.get("tradeId")
            px = getattr(p, "price", None)
            if px is None and isinstance(p, Mapping):
                px = p.get("price")
            key = str(tid).strip() if tid else f"{ts_f:.6f}|{side}|{px}"
            if key in seen:
                continue
            seen.add(key)
            if len(seen) > 4096:
                # Bound memory; keep recent half by clearing (α state is separate).
                self._mo_alpha_seen[name] = set(list(seen)[-2048:])
                seen = self._mo_alpha_seen[name]
            # Cartea η is per MO *count*; size is for toxicity flow — do not use USD
            # amount as weight unless an explicit weight/count field is present.
            w = getattr(p, "weight", None)
            if w is None:
                w = getattr(p, "count", None)
            if w is None and isinstance(p, Mapping):
                w = p.get("weight", p.get("count"))
            try:
                weight = abs(float(w)) if w is not None else 1.0
            except (TypeError, ValueError):
                weight = 1.0
            if weight <= 0.0 or not math.isfinite(weight):
                weight = 1.0
            tr.push_aggressor(ts_f, str(side), weight=weight)
        return tr.evaluate(now=ts_now)

    def _fill_quotes_legacy(
        self,
        intent: QuoteIntent,
        *,
        mid: float,
        fair_mid: float | None = None,
        vol: float,
        tick: float,
        contract_size: float,
        qtybtc: float,
        nbids: int,
        nasks: int,
        place_bids: bool,
        place_asks: bool,
        inv_for_lim: float,
        raw_lim_long: float,
        portfolio_net_delta_btc: float,
        equity_btc: float,
        soft_btc: float,
        tox_widen_bps: float,
        hedge_mode: bool,
        basis_reason: str = "",
        trend_snap: Any | None = None,
    ) -> None:
        """Linear inv/port skew + geometric riskfac ladder (rollback path)."""
        cfg = self.config
        inv_frac = max(-2.0, min(2.0, inv_for_lim / raw_lim_long))
        port_frac = 0.0
        if equity_btc > 0:
            scale = soft_btc if soft_btc > 0 else equity_btc
            port_frac = max(-2.0, min(2.0, float(portfolio_net_delta_btc) / scale))
        skew = (cfg.inventory_skew_bps * inv_frac + cfg.portfolio_skew_bps * port_frac) * BP
        if trend_snap is not None:
            try:
                skew = skew + float(getattr(trend_snap, "skew_bps", 0.0) or 0.0) * BP
            except (TypeError, ValueError):
                pass
        # Start from optional basis fair (defaults to local mid when features OFF).
        base = float(fair_mid) if fair_mid is not None and float(fair_mid) > 0.0 else float(mid)
        skewed_mid = base * math.exp(-skew)

        eps = BP * vol * cfg.risk_charge_vol
        riskfac = math.exp(eps)
        impact = float(cfg.mkt_impact) + max(0.0, float(tox_widen_bps)) * BP

        bids: list[float] = []
        asks: list[float] = []
        if place_bids:
            bid0 = skewed_mid * math.exp(-impact)
            bids = [bid0 * riskfac ** -i for i in range(1, nbids + 1)]
            bids[0] = ticksize_floor(bids[0], tick)
        if place_asks:
            ask0 = skewed_mid * math.exp(impact)
            asks = [ask0 * riskfac**i for i in range(1, nasks + 1)]
            asks[0] = ticksize_ceil(asks[0], tick)

        for i in range(max(nbids, nasks)):
            if place_bids and i < nbids:
                if i > 0:
                    prc = ticksize_floor(min(bids[i], bids[i - 1] - tick), tick)
                else:
                    prc = bids[0]
                qty = _usd_amount(prc, qtybtc, contract_size, cfg.min_order_size)
                if qty > 0:
                    intent.bids.append(QuoteLayer("buy", prc, float(qty), i))
            if place_asks and i < nasks:
                if i > 0:
                    prc = ticksize_ceil(max(asks[i], asks[i - 1] + tick), tick)
                else:
                    prc = asks[0]
                qty = _usd_amount(prc, qtybtc, contract_size, cfg.min_order_size)
                if qty > 0:
                    intent.asks.append(QuoteLayer("sell", prc, float(qty), i))

        if hedge_mode:
            intent.reason = "hedge_mode"
        elif basis_reason:
            intent.reason = basis_reason
        else:
            intent.reason = "ok"

    def _fill_quotes_as(
        self,
        intent: QuoteIntent,
        *,
        mid: float,
        fair_mid: float | None = None,
        vol: float,
        tick: float,
        contract_size: float,
        qtybtc: float,
        nbids: int,
        nasks: int,
        place_bids: bool,
        place_asks: bool,
        pos_lim_long: float,
        pos_lim_short: float,
        position_size: float,
        portfolio_net_delta_btc: float,
        equity_btc: float,
        soft_btc: float,
        tox_widen_bps: float,
        hedge_mode: bool,
        mo_alpha_decision: Any | None = None,
        basis_reason: str = "",
        book_spread_bps: float = 0.0,
        best_bid: float | None = None,
        best_ask: float | None = None,
        bid_sz: float | None = None,
        ask_sz: float | None = None,
        trend_snap: Any | None = None,
        trend_q_target_btc: float = 0.0,
        dust_btc: float = 0.0,
    ) -> None:
        """AS reservation + half-spread + multi-level ``build_ladder``.

        ``QUOTE_MODEL=as``: width from ``optimal_half_spread`` (γ·σ²·T + intensity).
        ``QUOTE_MODEL=join_as``: width from ``join_half_spread_bps`` (fee/book);
        AS used for reservation / inventory skew only — γ must not set base width.
        L0 joins external BBO when book exists (fee floor steps *outside*).
        Optional Cont-φ / queue-ahead overlays (env default off) use L1 sizes.
        """
        # Deferred imports avoid engine↔ladder cycle at module load.
        from deribit_mm.strategy.inventory import (
            ReservationParams,
            as_halves_fee_floor_clamp,
            combined_inventory_q,
            join_half_spread_bps,
            optimal_half_spread,
            reservation_price,
        )
        from deribit_mm.strategy.ladder import LadderConfig, build_ladder

        cfg = self.config
        model = _normalize_quote_model(
            str(cfg.quote_model or "as"), "as"
        )
        as_params = ReservationParams.from_env()
        net_for_q = float(portfolio_net_delta_btc) - float(trend_q_target_btc or 0.0)
        q = combined_inventory_q(
            local_btc=position_size,
            net_delta_btc=net_for_q,
            equity_btc=equity_btc,
            soft_btc=soft_btc,
        )
        t_years = as_params.horizon_years()
        # Reservation around optional basis fair; half-spread still on local mid.
        ref = float(fair_mid) if fair_mid is not None and float(fair_mid) > 0.0 else float(mid)
        reservation = reservation_price(ref, q, vol, t_years, as_params)
        if mo_alpha_decision is not None:
            try:
                from deribit_mm.strategy.mo_alpha import apply_mo_alpha_reservation

                reservation = apply_mo_alpha_reservation(
                    reservation, float(mid), mo_alpha_decision
                )
            except Exception:
                pass
        if trend_snap is not None:
            try:
                from deribit_mm.strategy.trend_fair import (
                    apply_trend_fair_half_spread,
                    apply_trend_fair_reservation,
                )

                reservation = apply_trend_fair_reservation(
                    reservation, float(mid), trend_snap
                )
            except Exception:
                pass
        fee_floor_bps = max(float(cfg.fees.min_half_spread_bps), float(cfg.mkt_impact) / BP)
        intent.fee_floor_bps = fee_floor_bps
        if model == "join_as":
            half_bps = join_half_spread_bps(
                fee_floor_bps,
                float(book_spread_bps),
                float(cfg.book_join_buffer_bps or 0.0),
            )
        else:
            half_bps = optimal_half_spread(vol, t_years, fee_floor_bps, as_params)
        half_bps = float(half_bps) + max(0.0, float(tox_widen_bps))
        if trend_snap is not None:
            try:
                from deribit_mm.strategy.trend_fair import apply_trend_fair_half_spread

                half_bps = apply_trend_fair_half_spread(half_bps, trend_snap)
            except Exception:
                pass
        intent.half_bps = half_bps
        skew_bps = 0.0
        if float(mid) > 0.0 and math.isfinite(reservation):
            skew_bps = (float(mid) - float(reservation)) / float(mid) / BP
        intent.skew_bps = skew_bps
        # build_ladder expects absolute δ (price units), not bps.
        half_abs = float(mid) * half_bps * BP
        # Hard clamp vs mid: reservation skew must not punch either side under
        # the maker+buffer floor (optimal_half_spread only floors δ vs r).
        half_bid, half_ask = as_halves_fee_floor_clamp(
            float(mid), reservation, half_abs, fee_floor_bps
        )

        ladder_cfg = LadderConfig(
            max_layers=cfg.max_layers,
            layer_step_bps=cfg.layer_step_bps,
            size_growth=cfg.size_growth,
            min_usd=cfg.min_order_size,
            contract_step=contract_size,
        )
        if place_bids and nbids > 0:
            intent.bids = build_ladder(
                "buy",
                reservation,
                half_bid,
                tick,
                qtybtc,
                nbids,
                pos_lim_long,
                ladder_cfg,
            )
        if place_asks and nasks > 0:
            intent.asks = build_ladder(
                "sell",
                reservation,
                half_ask,
                tick,
                qtybtc,
                nasks,
                pos_lim_short,
                ladder_cfg,
            )

        # join_as L0: join external BBO / fee-floor (never mid-cut; never fat γ width).
        if model == "join_as" and best_bid is not None and best_ask is not None:
            have_bbo = (
                float(best_bid) > 0.0 and float(best_ask) > float(best_bid)
            )
            if have_bbo:
                if intent.bids:
                    jpx = _join_bbo_bid(
                        mid=float(mid),
                        best_bid=float(best_bid),
                        best_ask=float(best_ask),
                        fee_floor_bps=fee_floor_bps,
                        tick=float(tick),
                    )
                    ly0 = intent.bids[0]
                    intent.bids[0] = QuoteLayer(
                        ly0.side, jpx, ly0.amount, ly0.layer, ly0.reduce_only
                    )
                if intent.asks:
                    jpx = _join_bbo_ask(
                        mid=float(mid),
                        best_bid=float(best_bid),
                        best_ask=float(best_ask),
                        fee_floor_bps=fee_floor_bps,
                        tick=float(tick),
                    )
                    ly0 = intent.asks[0]
                    intent.asks[0] = QuoteLayer(
                        ly0.side, jpx, ly0.amount, ly0.layer, ly0.reduce_only
                    )
            else:
                intent.bids.clear()
                intent.asks.clear()
                intent.no_trade = True
                intent.reason = "no_bbo"
                return

        # Thin hedge-MM overlays (default OFF). Cont-φ soft size + queue-ahead
        # join-next need L1 sizes; skew_damp / impact_beta need sim trackers.
        try:
            from deribit_mm.strategy.hedge_mm_overlays import (
                OverlayConfig,
                apply_overlay_quotes,
                evaluate_overlays,
            )

            ov_cfg = OverlayConfig.from_env()
            if ov_cfg.any_enabled and (ov_cfg.cont_phi or ov_cfg.queue_ahead):
                # Only book-stateless overlays on LIVE/paper path for now.
                slim = OverlayConfig(
                    cont_phi=ov_cfg.cont_phi,
                    queue_ahead=ov_cfg.queue_ahead,
                    phi_size_floor=ov_cfg.phi_size_floor,
                    q_max=ov_cfg.q_max,
                    gap_ticks=ov_cfg.gap_ticks,
                )
                if slim.any_enabled:
                    clip_usd = max(float(cfg.min_order_size), 10.0)
                    dec = evaluate_overlays(
                        config=slim,
                        bid_sz=float(bid_sz or 0.0),
                        ask_sz=float(ask_sz or 0.0),
                        clip_usd=clip_usd,
                        local_btc=float(position_size),
                        net_delta=float(portfolio_net_delta_btc),
                    )
                    # Stamp closing-side RO before Cont-φ so soft-size cannot
                    # drop the only inventory-reducing clip below one lot.
                    bid_ro = bool(getattr(intent, "bid_reduce_only", False))
                    ask_ro = bool(getattr(intent, "ask_reduce_only", False))
                    try:
                        from deribit_mm.strategy.xs_delta_hedge import (
                            inventory_reduce_only_enabled,
                            local_reduce_only_flags,
                        )

                        if not inventory_reduce_only_enabled():
                            bid_ro = ask_ro = False
                        elif not (bid_ro or ask_ro):
                            bid_ro, ask_ro = local_reduce_only_flags(
                                float(position_size), dust_btc=dust_btc
                            )
                    except ImportError:
                        pass
                    qb = [
                        (ly.layer, float(ly.price), float(ly.amount), bid_ro)
                        for ly in intent.bids
                    ]
                    qa = [
                        (ly.layer, float(ly.price), float(ly.amount), ask_ro)
                        for ly in intent.asks
                    ]
                    qb, qa = apply_overlay_quotes(
                        qb,
                        qa,
                        decision=dec,
                        mid=float(mid),
                        tick=float(tick),
                        best_bid=float(best_bid or 0.0),
                        best_ask=float(best_ask or 0.0),
                        contract_step=float(contract_size or cfg.contract_size or 10.0),
                        min_order=float(cfg.min_order_size or 10.0),
                    )
                    intent.bids = [
                        QuoteLayer("buy", px, amt, int(li), ro) for li, px, amt, ro in qb
                    ]
                    intent.asks = [
                        QuoteLayer("sell", px, amt, int(li), ro) for li, px, amt, ro in qa
                    ]
                    if dec.reason not in ("ok", ""):
                        intent.reason = (
                            f"{intent.reason}+{dec.reason}"
                            if intent.reason and intent.reason not in ("ok", "")
                            else dec.reason
                        )
        except Exception:
            pass

        if not intent.bids and not intent.asks:
            intent.reason = "hedge_mode" if hedge_mode else "position_limits"
            intent.no_trade = True
            if hedge_mode:
                intent.cancel_instrument = True
            return
        mo_reason = ""
        if mo_alpha_decision is not None:
            mo_reason = str(getattr(mo_alpha_decision, "reason", "") or "")
        if hedge_mode:
            intent.reason = "hedge_mode"
        elif mo_reason and mo_reason not in ("ok", "disabled", "alpha_zero", ""):
            intent.reason = mo_reason
        elif basis_reason:
            intent.reason = basis_reason
        elif model == "join_as":
            if abs(skew_bps) >= SKEW_REASON_EPS_BPS:
                intent.reason = "as_skew"
            else:
                intent.reason = "as_join"
        else:
            intent.reason = "ok"

    @staticmethod
    def _as_meta(instrument: InstrumentMeta | Mapping[str, Any]) -> InstrumentMeta:
        if isinstance(instrument, InstrumentMeta):
            return instrument
        name = str(
            instrument.get("instrument_name")
            or instrument.get("instrumentName")
            or ""
        )
        tick = float(instrument.get("tick_size") or instrument.get("tickSize") or 0.5)
        prec = int(instrument.get("price_precision") or instrument.get("pricePrecision") or 2)
        expi_raw = instrument.get("expiration_timestamp") or instrument.get("expiration")
        expi: datetime | None = None
        if isinstance(expi_raw, datetime):
            expi = expi_raw
        elif isinstance(expi_raw, (int, float)):
            # Deribit v2 expiration_timestamp is ms
            ts = float(expi_raw)
            if ts > 1e12:
                ts /= 1000.0
            expi = datetime.fromtimestamp(ts, tz=timezone.utc)
        elif isinstance(expi_raw, str):
            try:
                expi = datetime.strptime(expi_raw[:19], "%Y-%m-%d %H:%M:%S").replace(
                    tzinfo=timezone.utc
                )
            except ValueError:
                expi = None
        con = float(instrument.get("contract_size") or instrument.get("contractSize") or CONTRACT_SIZE)
        return InstrumentMeta(
            instrument_name=name,
            tick_size=tick,
            price_precision=prec,
            expiration=expi,
            contract_size=con,
        )


def _join_bbo_bid(
    *,
    mid: float,
    best_bid: float,
    best_ask: float,
    fee_floor_bps: float,
    tick: float,
) -> float:
    """Join best bid; if fee floor vs mid is violated, step *outside* (down)."""
    px = ticksize_floor(float(best_bid), tick) if float(best_bid) > 0 else 0.0
    if mid > 0.0 and float(fee_floor_bps) > 0.0:
        floor_px = ticksize_floor(mid * (1.0 - float(fee_floor_bps) * BP), tick)
        if px > floor_px + 1e-12:
            px = floor_px
    if float(best_ask) > 0.0 and px >= float(best_ask):
        px = (
            ticksize_floor(float(best_ask) - max(tick, 0.0), tick)
            if tick > 0
            else float(best_ask)
        )
        if mid > 0.0 and float(fee_floor_bps) > 0.0:
            floor_px = ticksize_floor(mid * (1.0 - float(fee_floor_bps) * BP), tick)
            px = min(px, floor_px)
    return px


def _join_bbo_ask(
    *,
    mid: float,
    best_bid: float,
    best_ask: float,
    fee_floor_bps: float,
    tick: float,
) -> float:
    """Join best ask; if fee floor vs mid is violated, step *outside* (up)."""
    px = ticksize_ceil(float(best_ask), tick) if float(best_ask) > 0 else 0.0
    if mid > 0.0 and float(fee_floor_bps) > 0.0:
        floor_px = ticksize_ceil(mid * (1.0 + float(fee_floor_bps) * BP), tick)
        if px + 1e-12 < floor_px:
            px = floor_px
    if float(best_bid) > 0.0 and px <= float(best_bid):
        px = (
            ticksize_ceil(float(best_bid) + max(tick, 0.0), tick)
            if tick > 0
            else float(best_bid)
        )
        if mid > 0.0 and float(fee_floor_bps) > 0.0:
            floor_px = ticksize_ceil(mid * (1.0 + float(fee_floor_bps) * BP), tick)
            px = max(px, floor_px)
    return px
