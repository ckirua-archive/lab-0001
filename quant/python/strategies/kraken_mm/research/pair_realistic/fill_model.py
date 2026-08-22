"""Markout-conditioned fill model calibrated on kraken_mm CH tables."""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from kraken_mm.research.fill_intensity import (
    attribute_fills,
    build_intervals,
    fit_instrument_side,
    poisson_fit,
)

BP = 1e-4
DEFAULT_CALIB_PATH = (
    Path(__file__).resolve().parents[1]
    / "out"
    / "btc_eth_pair_inventory"
    / "realistic"
    / "fill_calibration.json"
)


@dataclass
class SideCalibration:
    A: float  # fills/sec at touch
    kappa: float  # per bp
    n_fills: int = 0
    exposure_s: float = 0.0
    converged: bool = False
    note: str = ""

    def rate_per_s(self, depth_bps: float) -> float:
        if not math.isfinite(self.A) or self.A <= 0 or not math.isfinite(self.kappa):
            return 0.0
        return self.A * math.exp(-self.kappa * max(0.0, float(depth_bps)))


@dataclass
class FillCalibration:
    instruments: dict[str, dict[str, SideCalibration]] = field(default_factory=dict)
    markout_toxicity: dict[str, float] = field(default_factory=dict)
    depth_hit_rate_bins: list[dict[str, Any]] = field(default_factory=list)
    generated_at: str = ""
    source: str = ""
    gaps: list[str] = field(default_factory=list)

    def side(self, instrument: str, side: str) -> SideCalibration | None:
        inst = self.instruments.get(instrument) or {}
        sc = inst.get(side)
        return sc if isinstance(sc, SideCalibration) else None

    def to_json(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "source": self.source,
            "gaps": self.gaps,
            "instruments": {
                inst: {
                    side: {
                        "A": sc.A,
                        "kappa": sc.kappa,
                        "n_fills": sc.n_fills,
                        "exposure_s": sc.exposure_s,
                        "converged": sc.converged,
                        "note": sc.note,
                    }
                    for side, sc in sides.items()
                }
                for inst, sides in self.instruments.items()
            },
            "markout_toxicity": self.markout_toxicity,
            "depth_hit_rate_bins": self.depth_hit_rate_bins,
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> "FillCalibration":
        cal = cls(
            generated_at=str(raw.get("generated_at") or ""),
            source=str(raw.get("source") or ""),
            gaps=list(raw.get("gaps") or []),
            markout_toxicity=dict(raw.get("markout_toxicity") or {}),
            depth_hit_rate_bins=list(raw.get("depth_hit_rate_bins") or []),
        )
        for inst, sides in (raw.get("instruments") or {}).items():
            cal.instruments[str(inst)] = {}
            for side, row in dict(sides).items():
                cal.instruments[str(inst)][str(side)] = SideCalibration(
                    A=float(row.get("A") or 0.0),
                    kappa=float(row.get("kappa") or 0.0),
                    n_fills=int(row.get("n_fills") or 0),
                    exposure_s=float(row.get("exposure_s") or 0.0),
                    converged=bool(row.get("converged")),
                    note=str(row.get("note") or ""),
                )
        return cal


def load_dotenv() -> None:
    path = Path.home() / ".env"
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'").strip('"'))


def ch_client() -> Any:
    from clickhouse_driver import Client

    load_dotenv()
    host = (os.environ.get("CLICKHOUSE_HOST") or "").strip()
    if not host:
        raise RuntimeError("CLICKHOUSE_HOST missing in ~/.env")
    return Client(
        host=host,
        port=int(os.environ.get("CLICKHOUSE_PORT") or 9000),
        user=(os.environ.get("CLICKHOUSE_USER") or "default").strip(),
        password=os.environ.get("CLICKHOUSE_PASSWORD") or "",
        database="kraken_mm",
        connect_timeout=10,
        send_receive_timeout=120,
    )


def _default_calibration() -> FillCalibration:
    """Fallback when CH sparse — fitted medians from fill_rate_vs_depth_kappa."""
    base = SideCalibration(A=0.002, kappa=0.17, converged=False, note="fallback prior")
    cal = FillCalibration(
        source="fallback_prior",
        markout_toxicity={"m5_neg_discount": 0.65, "m5_pos_boost": 1.15},
    )
    for sym in ("PF_XBTUSD", "PF_ETHUSD"):
        cal.instruments[sym] = {"bid": base, "ask": base}
    cal.gaps.append("CH calibration unavailable — using prior A=0.002 κ=0.17")
    return cal


def calibrate_from_clickhouse(
    *,
    instruments: Sequence[str] = ("PF_XBTUSD", "PF_ETHUSD"),
) -> FillCalibration:
    from datetime import datetime, timezone

    gaps: list[str] = []
    try:
        client = ch_client()
    except Exception as exc:  # noqa: BLE001
        cal = _default_calibration()
        cal.gaps.append(f"CH connect failed: {exc}")
        return cal

    syms = tuple(instruments)
    quotes_rows = client.execute(
        """
        SELECT ts, instrument, bid_dist_bps, ask_dist_bps, book_spread_bps, mid
        FROM kraken_mm.quote_snapshots
        WHERE instrument IN %(syms)s AND src = 'live'
        ORDER BY ts
        """,
        {"syms": list(syms)},
    )
    fills_rows = client.execute(
        """
        SELECT ts, instrument, side, price, amount
        FROM kraken_mm.fills FINAL
        WHERE instrument IN %(syms)s
        ORDER BY ts
        """,
        {"syms": list(syms)},
    )
    mo_rows = client.execute(
        """
        SELECT instrument, side, markout_5s_bps
        FROM kraken_mm.fills_markouts FINAL
        WHERE instrument IN %(syms)s
        """,
        {"syms": list(syms)},
    )

    if not quotes_rows:
        gaps.append("quote_snapshots empty for PF_XBTUSD/PF_ETHUSD")
    if not fills_rows:
        gaps.append("fills empty — intensity fit weak")

    quotes = pd.DataFrame(
        quotes_rows,
        columns=["ts", "instrument", "bid_dist_bps", "ask_dist_bps", "book_spread_bps", "mid"],
    )
    fills = pd.DataFrame(
        fills_rows,
        columns=["ts", "instrument", "side", "price", "amount"],
    )
    fills["side"] = fills["side"].str.lower()

    cal = FillCalibration(
        generated_at=datetime.now(timezone.utc).isoformat(),
        source="kraken_mm.quote_snapshots+fills+fills_markouts",
        gaps=gaps,
    )

    depth_bins: list[dict[str, Any]] = []
    for inst in syms:
        cal.instruments[inst] = {}
        for side in ("bid", "ask"):
            if quotes.empty:
                cal.instruments[inst][side] = SideCalibration(
                    A=0.002, kappa=0.17, note="no quotes"
                )
                continue
            iv = build_intervals(quotes, side=side)
            iv = iv[iv["instrument"] == inst]
            iv = attribute_fills(iv, fills, side=side)
            fit = fit_instrument_side(iv, instrument=inst, side=side, min_fills=5)
            cal.instruments[inst][side] = SideCalibration(
                A=float(fit.A) if math.isfinite(fit.A) else 0.002,
                kappa=float(fit.kappa) if math.isfinite(fit.kappa) else 0.17,
                n_fills=fit.n_fills,
                exposure_s=fit.exposure_s,
                converged=fit.converged,
                note=fit.note,
            )
            curve = iv.copy()
            if not curve.empty:
                bins = np.linspace(0, max(5.0, curve["depth_bps"].quantile(0.95)), 8)
                curve["bin"] = pd.cut(curve["depth_bps"], bins=bins, include_lowest=True)
                g = curve.groupby("bin", observed=True).agg(
                    depth_mid=("depth_bps", "mean"),
                    exposure_s=("exposure_s", "sum"),
                    n_fills=("n_fills", "sum"),
                )
                for _, row in g.iterrows():
                    exp = float(row["exposure_s"])
                    nf = float(row["n_fills"])
                    depth_bins.append(
                        {
                            "instrument": inst,
                            "side": side,
                            "depth_bps": float(row["depth_mid"]),
                            "fills_per_hour": 3600.0 * nf / exp if exp > 0 else 0.0,
                            "n_fills": int(nf),
                            "exposure_s": exp,
                        }
                    )

    # Markout toxicity: signed m5 for maker side
    m5_signed: list[float] = []
    for inst, side, m5 in mo_rows:
        if m5 is None or abs(float(m5)) > 500:
            continue
        sign = 1.0 if str(side).lower() in ("buy", "b", "bid") else -1.0
        m5_signed.append(float(m5) * sign)
    if len(m5_signed) >= 10:
        neg = [x for x in m5_signed if x < -1.0]
        pos = [x for x in m5_signed if x > 1.0]
        cal.markout_toxicity = {
            "m5_mean_signed": float(np.mean(m5_signed)),
            "m5_neg_discount": 0.55 if neg else 0.70,
            "m5_pos_boost": 1.10 if pos else 1.0,
            "n_markouts": len(m5_signed),
        }
    else:
        cal.markout_toxicity = {"m5_neg_discount": 0.65, "m5_pos_boost": 1.0, "n_markouts": len(m5_signed)}
        gaps.append("sparse fills_markouts — toxicity multipliers are priors")

    cal.depth_hit_rate_bins = depth_bins
    cal.gaps = gaps
    if not cal.instruments:
        return _default_calibration()
    return cal


def save_calibration(cal: FillCalibration, path: Path | None = None) -> Path:
    dest = path or DEFAULT_CALIB_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(cal.to_json(), indent=2, sort_keys=True))
    return dest


def load_calibration(path: Path | None = None) -> FillCalibration:
    dest = path or DEFAULT_CALIB_PATH
    if not dest.is_file():
        return _default_calibration()
    return FillCalibration.from_json(json.loads(dest.read_text()))


def fill_accept_prob(
    *,
    instrument: str,
    quote_side: str,
    depth_bps: float,
    dt_s: float,
    recent_m5_bps: float,
    cal: FillCalibration,
    rng: random.Random | None = None,
) -> float:
    """Poisson accept probability for one exposure interval."""
    side_key = "bid" if quote_side == "buy" else "ask"
    sc = cal.side(instrument, side_key)
    if sc is None:
        sc = SideCalibration(A=0.002, kappa=0.17)
    lam = sc.rate_per_s(depth_bps) * max(0.0, float(dt_s))
    p = 1.0 - math.exp(-lam) if lam > 0 else 0.0
    tox = cal.markout_toxicity or {}
    if recent_m5_bps < -2.0:
        p *= float(tox.get("m5_neg_discount") or 0.65)
    elif recent_m5_bps > 2.0:
        p *= float(tox.get("m5_pos_boost") or 1.0)
    return min(1.0, max(0.0, p))


def trade_through_fill(*, quote_side: str, quote_px: float, trade_px: float, trade_side: str) -> bool:
    """Aggressor trade-through (deterministic gate before stochastic accept)."""
    if quote_side == "buy" and trade_side == "sell" and trade_px <= quote_px + 1e-9:
        return True
    if quote_side == "sell" and trade_side == "buy" and trade_px + 1e-9 >= quote_px:
        return True
    return False


def signed_markout_bps(side: str, fill_px: float, future_mid: float) -> float:
    sign = 1.0 if side == "buy" else -1.0
    if fill_px <= 0 or future_mid <= 0:
        return 0.0
    return sign * (future_mid - fill_px) / fill_px * 1e4
