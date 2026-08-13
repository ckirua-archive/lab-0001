"""Fair-value blend: VWAP + POC with H1B.1 confidence (STRATEGY_SPEC §1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import StrategyParams


@dataclass(frozen=True, slots=True)
class FairValueResult:
    fv: float
    fv_confidence: float
    w_vwap: float
    w_poc: float
    vwap_ref: float


def compute_fair_value(
    *,
    vwap_hot: float,
    vwap_session: float,
    poc: float,
    mid: float,
    h1b1_stability: float,
    params: StrategyParams | None = None,
) -> FairValueResult:
    """Combine session/rolling VWAP and POC; H1B.1 scales confidence / VWAP weight."""
    p = params or StrategyParams()
    stab = float(np.clip(h1b1_stability, 0.0, 1.0))
    vwap_ref = vwap_hot if np.isfinite(vwap_hot) else vwap_session

    if not np.isfinite(vwap_ref) and not np.isfinite(poc):
        fv = float(mid) if np.isfinite(mid) else float("nan")
        return FairValueResult(
            fv=fv,
            fv_confidence=0.0,
            w_vwap=0.0,
            w_poc=0.0,
            vwap_ref=float(vwap_ref) if np.isfinite(vwap_ref) else float("nan"),
        )

    if not np.isfinite(poc):
        fv = float(vwap_ref)
        return FairValueResult(
            fv=fv,
            fv_confidence=float(np.clip(stab * p.conf_scale, 0.0, 1.0)),
            w_vwap=1.0,
            w_poc=0.0,
            vwap_ref=float(vwap_ref),
        )

    if not np.isfinite(vwap_ref):
        fv = float(poc)
        return FairValueResult(
            fv=fv,
            fv_confidence=float(np.clip(stab * p.conf_scale, 0.0, 1.0)),
            w_vwap=0.0,
            w_poc=1.0,
            vwap_ref=float("nan"),
        )

    w_vwap = float(np.clip(p.w_vwap0 * (0.5 + 0.5 * stab), p.w_min, p.w_max))
    w_poc = 1.0 - w_vwap
    fv = w_vwap * float(vwap_ref) + w_poc * float(poc)
    conf = float(np.clip(stab * p.conf_scale, 0.0, 1.0))
    return FairValueResult(
        fv=float(fv),
        fv_confidence=conf,
        w_vwap=w_vwap,
        w_poc=w_poc,
        vwap_ref=float(vwap_ref),
    )


__all__ = ["FairValueResult", "compute_fair_value"]
