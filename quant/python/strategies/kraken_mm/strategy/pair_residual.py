"""BTC–ETH pair residual epoch (paper MM consumer + shadow publisher).

Publishes worsen-only cross-symbol skew intents from Kalman β + OU κ.
Does **not** send orders. Dual Kraken MM instances may read the epoch and
add ``portfolio_skew_bps`` / soft asymmetry locally. ``backstop_clip`` is
log-only — never OE.

Env
---
``KRAKEN_MM_PAIR_RESIDUAL=1``     enable consumer path (worsen-only overlay)
``KRAKEN_MM_PAIR_EPOCH``          path (default ``~/.local/state/kraken-mm/pair_residual_epoch.json``)
``KRAKEN_MM_PAIR_POLICY``         default ``kalman_sleeve_ou``
``KRAKEN_MM_PAIR_BR_USD``         residual soft budget (default 70)
``KRAKEN_MM_PAIR_BACKSTOP_MULT``  clip log threshold vs Br (default 1.75)
``KRAKEN_MM_PAIR_SKEW_MAX_BPS``   cap worsen-only skew (default 12)
``KRAKEN_MM_PAIR_EPOCH_MAX_AGE_S`` stale epoch → no overlay (default 120)
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

SCHEMA = 1
DEFAULT_EPOCH_PATH = "~/.local/state/kraken-mm/pair_residual_epoch.json"
DEFAULT_POLICY = "kalman_sleeve_ou"
DEFAULT_BR_USD = 70.0
DEFAULT_BACKSTOP_MULT = 1.75
DEFAULT_SKEW_MAX_BPS = 12.0
DEFAULT_EPOCH_MAX_AGE_S = 120.0
STRESS_BETA_FLOOR = 1.25
BP = 1e-4


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def pair_residual_enabled() -> bool:
    """Consumer switch — publisher ignores this; MM runners honor it."""
    return _env_bool("KRAKEN_MM_PAIR_RESIDUAL", False)


def epoch_max_age_s() -> float:
    return max(5.0, _env_float("KRAKEN_MM_PAIR_EPOCH_MAX_AGE_S", DEFAULT_EPOCH_MAX_AGE_S))


def epoch_path() -> Path:
    return Path(
        os.path.expanduser(
            os.environ.get("KRAKEN_MM_PAIR_EPOCH", DEFAULT_EPOCH_PATH).strip()
            or DEFAULT_EPOCH_PATH
        )
    ).resolve()


@dataclass
class UnitSkewIntent:
    """Worsen-only instructions for one underlying (XBT or ETH)."""

    portfolio_skew_bps: float = 0.0  # signed: + → worsen bids (discourage buys)
    worsen_bid: bool = False
    worsen_ask: bool = False
    early_soft_frac_boost: float = 0.0  # add to local early_soft_frac on add side
    prefer_side: str = "flat"  # buy|sell|flat — inventory direction that reduces |r|


@dataclass
class PairResidualEpoch:
    schema: int = SCHEMA
    policy: str = DEFAULT_POLICY
    ts_unix: float = 0.0
    epoch: int = 0
    beta: float = 1.0
    kappa_ou: float = 0.0
    residual_usd: float = 0.0
    Br_usd: float = DEFAULT_BR_USD
    corr_delta_usd: float = 0.0
    backstop_clip: bool = False
    backstop_target_usd: float = 0.0
    units: dict[str, UnitSkewIntent] = field(default_factory=dict)
    shadow: bool = True
    notes: str = ""

    def to_json(self) -> dict[str, Any]:
        units = {
            k: asdict(v) if isinstance(v, UnitSkewIntent) else dict(v)
            for k, v in self.units.items()
        }
        d = asdict(self)
        d["units"] = units
        return d

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> "PairResidualEpoch":
        units_raw = raw.get("units") or {}
        units = {
            str(k): UnitSkewIntent(**{kk: vv for kk, vv in dict(v).items() if kk in UnitSkewIntent.__dataclass_fields__})
            for k, v in units_raw.items()
        }
        return cls(
            schema=int(raw.get("schema") or SCHEMA),
            policy=str(raw.get("policy") or DEFAULT_POLICY),
            ts_unix=float(raw.get("ts_unix") or 0.0),
            epoch=int(raw.get("epoch") or 0),
            beta=float(raw.get("beta") or 1.0),
            kappa_ou=float(raw.get("kappa_ou") or 0.0),
            residual_usd=float(raw.get("residual_usd") or 0.0),
            Br_usd=float(raw.get("Br_usd") or DEFAULT_BR_USD),
            corr_delta_usd=float(raw.get("corr_delta_usd") or 0.0),
            backstop_clip=bool(raw.get("backstop_clip")),
            backstop_target_usd=float(raw.get("backstop_target_usd") or 0.0),
            units=units,
            shadow=bool(raw.get("shadow", True)),
            notes=str(raw.get("notes") or ""),
        )


class KalmanBeta:
    """Causal scalar Kalman filter: r_eth ≈ β r_btc."""

    def __init__(self, *, q: float = 1e-5, r: float = 1e-4, x0: float = 1.0) -> None:
        self.q = float(q)
        self.r = float(r)
        self.x = float(x0)
        self.p = 1.0

    def update(self, r_btc: float, r_eth: float) -> float:
        if not (math.isfinite(r_btc) and math.isfinite(r_eth)):
            return self.x
        self.p = self.p + self.q
        h = float(r_btc)
        s = h * h * self.p + self.r
        k = (self.p * h) / s if s > 1e-18 else 0.0
        self.x = self.x + k * (float(r_eth) - h * self.x)
        self.p = (1.0 - k * h) * self.p
        self.x = max(0.3, min(2.5, self.x))
        return self.x


class ResidualOU:
    """Online residual OU κ̂ from lag-1 autocorrelation of residual samples."""

    def __init__(self, maxlen: int = 80) -> None:
        self.maxlen = int(maxlen)
        self._buf: list[float] = []

    def push(self, residual: float) -> float:
        self._buf.append(float(residual))
        if len(self._buf) > self.maxlen:
            self._buf = self._buf[-self.maxlen :]
        if len(self._buf) < 40:
            return 0.5
        xs = self._buf
        # corr(r_t, r_{t+1})
        n = len(xs) - 1
        m1 = sum(xs[:-1]) / n
        m2 = sum(xs[1:]) / n
        num = sum((xs[i] - m1) * (xs[i + 1] - m2) for i in range(n))
        d1 = sum((xs[i] - m1) ** 2 for i in range(n))
        d2 = sum((xs[i + 1] - m2) ** 2 for i in range(n))
        if d1 <= 1e-18 or d2 <= 1e-18:
            return 0.5
        c1 = num / math.sqrt(d1 * d2)
        return max(0.0, min(1.0, 1.0 - float(c1)))


def residual_usd(delta_btc: float, delta_eth: float, beta: float) -> float:
    return float(delta_eth) - float(beta) * float(delta_btc)


def corr_delta_usd(delta_btc: float, delta_eth: float, beta: float) -> float:
    stress = max(STRESS_BETA_FLOOR, abs(float(beta)))
    return float(delta_btc) + stress * float(delta_eth)


def compute_kalman_sleeve_ou_epoch(
    *,
    delta_btc_usd: float,
    delta_eth_usd: float,
    beta: float,
    kappa_ou: float,
    Br_usd: float | None = None,
    backstop_mult: float | None = None,
    skew_max_bps: float | None = None,
    ts_unix: float | None = None,
    epoch: int = 0,
    shadow: bool = True,
) -> PairResidualEpoch:
    """Map residual → worsen-only unit intents + optional backstop flag.

    Sign convention (matches engine portfolio_skew spirit):
    positive portfolio_skew_bps worsens bids (prices down → discourage buys).
    If residual r = eth − β btc > 0 (ETH-heavy long), we want more BTC long /
    less ETH long → worsen ETH bids, worsen BTC asks (encourage BTC buys via
    relatively better bids: skew BTC negative).
    """
    Br = float(
        Br_usd
        if Br_usd is not None
        else _env_float("KRAKEN_MM_PAIR_BR_USD", DEFAULT_BR_USD)
    )
    mult = float(
        backstop_mult
        if backstop_mult is not None
        else _env_float("KRAKEN_MM_PAIR_BACKSTOP_MULT", DEFAULT_BACKSTOP_MULT)
    )
    skew_max = float(
        skew_max_bps
        if skew_max_bps is not None
        else _env_float("KRAKEN_MM_PAIR_SKEW_MAX_BPS", DEFAULT_SKEW_MAX_BPS)
    )
    r = residual_usd(delta_btc_usd, delta_eth_usd, beta)
    # strength ∝ |r|/Br and OU κ (creative: 0.6 + 1.8 κ)
    pressure = min(1.5, abs(r) / max(Br, 1e-9))
    strength = (0.6 + 1.8 * float(kappa_ou)) * pressure
    skew_mag = min(skew_max, skew_max * strength / 1.5)

    xbt = UnitSkewIntent()
    eth = UnitSkewIntent()
    if abs(r) > 0.25 * Br:
        if r > 0:
            # ETH-heavy → park on BTC: encourage BTC buys (worsen asks), discourage ETH buys
            xbt.portfolio_skew_bps = -skew_mag
            xbt.worsen_ask = True
            xbt.prefer_side = "buy"
            xbt.early_soft_frac_boost = 0.0
            eth.portfolio_skew_bps = +skew_mag
            eth.worsen_bid = True
            eth.prefer_side = "sell"
            eth.early_soft_frac_boost = min(0.25, 0.1 * strength)
        else:
            xbt.portfolio_skew_bps = +skew_mag
            xbt.worsen_bid = True
            xbt.prefer_side = "sell"
            xbt.early_soft_frac_boost = min(0.25, 0.1 * strength)
            eth.portfolio_skew_bps = -skew_mag
            eth.worsen_ask = True
            eth.prefer_side = "buy"
            eth.early_soft_frac_boost = 0.0

    backstop = abs(r) >= Br * mult
    target = math.copysign(0.5 * Br, r) if backstop and abs(r) > 1e-12 else 0.0

    return PairResidualEpoch(
        schema=SCHEMA,
        policy=os.environ.get("KRAKEN_MM_PAIR_POLICY", DEFAULT_POLICY).strip()
        or DEFAULT_POLICY,
        ts_unix=float(ts_unix if ts_unix is not None else time.time()),
        epoch=int(epoch),
        beta=float(beta),
        kappa_ou=float(kappa_ou),
        residual_usd=float(r),
        Br_usd=Br,
        corr_delta_usd=corr_delta_usd(delta_btc_usd, delta_eth_usd, beta),
        backstop_clip=backstop,
        backstop_target_usd=float(target),
        units={"XBT": xbt, "ETH": eth},
        shadow=bool(shadow),
        notes="worsen-only; clips logged only when backstop_clip",
    )


def write_epoch(ep: PairResidualEpoch, path: Path | None = None) -> Path:
    """Atomic replace of epoch JSON (research shadow / future paper consumer)."""
    dest = path or epoch_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(json.dumps(ep.to_json(), indent=2, sort_keys=True))
    tmp.replace(dest)
    return dest


def read_epoch(path: Path | None = None) -> PairResidualEpoch | None:
    src = path or epoch_path()
    if not src.exists():
        return None
    try:
        return PairResidualEpoch.from_json(json.loads(src.read_text()))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None


def consumer_skew_bps(ep: PairResidualEpoch | None, underlying: str) -> float:
    """Signed lean bps for one underlying (+ worsens bids / discourages buys)."""
    unit = unit_intent(ep, underlying)
    if unit is None:
        return 0.0
    if isinstance(unit, UnitSkewIntent):
        return float(unit.portfolio_skew_bps)
    return float(unit.get("portfolio_skew_bps") or 0.0)


def unit_intent(
    ep: PairResidualEpoch | None, underlying: str
) -> UnitSkewIntent | Mapping[str, Any] | None:
    if ep is None:
        return None
    key = str(underlying or "").upper()
    if key in ("BTC", "BITCOIN"):
        key = "XBT"
    return ep.units.get(key) or ep.units.get(underlying)


def consumer_early_soft_boost(ep: PairResidualEpoch | None, underlying: str) -> float:
    unit = unit_intent(ep, underlying)
    if unit is None:
        return 0.0
    if isinstance(unit, UnitSkewIntent):
        return max(0.0, float(unit.early_soft_frac_boost))
    return max(0.0, float(unit.get("early_soft_frac_boost") or 0.0))


def epoch_is_fresh(
    ep: PairResidualEpoch | None, *, now: float | None = None, max_age_s: float | None = None
) -> bool:
    if ep is None or float(ep.ts_unix or 0.0) <= 0.0:
        return False
    age = float(now if now is not None else time.time()) - float(ep.ts_unix)
    limit = float(max_age_s if max_age_s is not None else epoch_max_age_s())
    return age <= limit


def worsen_only_shift(intent: Any, lean_bps: float) -> Any:
    """Shift quote prices by lean_bps without tightening (fee-floor safe).

    lean>0 → prices down: worsen bids, keep/asks outward.
    lean<0 → prices up: worsen asks, keep bids.
    """
    from kraken_mm.strategy.engine import QuoteLayer

    lean = float(lean_bps)
    if abs(lean) < 1e-9:
        return intent
    shifted: list[Any] = []
    for ly in list(getattr(intent, "bids", []) or []) + list(
        getattr(intent, "asks", []) or []
    ):
        raw = float(ly.price) * (1.0 - lean * BP)
        if ly.side == "buy":
            px = min(raw, float(ly.price))
        else:
            px = max(raw, float(ly.price))
        shifted.append(
            QuoteLayer(ly.side, px, float(ly.size), int(ly.layer), bool(ly.reduce_only))
        )
    intent.bids = [ly for ly in shifted if ly.side == "buy"]
    intent.asks = [ly for ly in shifted if ly.side == "sell"]
    prev = float(getattr(intent, "skew_bps", 0.0) or 0.0)
    intent.skew_bps = prev + lean
    reason = str(getattr(intent, "reason", "") or "")
    if "pair_resid" not in reason:
        intent.reason = f"{reason}+pair_resid" if reason else "pair_resid"
    return intent


def apply_pair_residual_intent(
    intent: Any,
    ep: PairResidualEpoch | None,
    underlying: str,
) -> tuple[Any, float]:
    """Apply worsen-only unit skew. Returns (intent, lean_bps applied)."""
    lean = consumer_skew_bps(ep, underlying)
    if abs(lean) < 1e-9:
        return intent, 0.0
    return worsen_only_shift(intent, lean), lean


def with_early_soft_boost(engine_cfg: Any, boost: float) -> Any:
    """Return EngineConfig with early_soft_frac bumped (frozen-safe)."""
    b = max(0.0, float(boost))
    if b <= 0.0 or engine_cfg is None:
        return engine_cfg
    base = float(getattr(engine_cfg, "early_soft_frac", 0.0) or 0.0)
    return replace(engine_cfg, early_soft_frac=min(0.95, base + b))
