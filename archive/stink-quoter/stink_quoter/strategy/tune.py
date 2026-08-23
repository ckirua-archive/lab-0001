"""Coarse parameter search for stink quoting (Q1-tractable)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator

import numpy as np

from .sim import BacktestResult, DenseBars, run_backtest
from .stink import StinkParams


@dataclass(slots=True)
class TuneResult:
    baseline: BacktestResult
    best: BacktestResult
    trials: list[BacktestResult] = field(default_factory=list)
    n_evaluated: int = 0


def _candidate_grid() -> list[dict[str, Any]]:
    """Small grid informed by stink_timing + diagnostic priors (~50 cells)."""
    depth_sets = [
        (0.01, 0.015, 0.02),  # prior ladder (often −EV at shallow)
        (0.015, 0.02),
        (0.02,),
        (0.018, 0.025),
        (0.015,),
        (0.005, 0.01, 0.015),  # shallow contrast
    ]
    size_for = {
        3: (0.40, 0.35, 0.25),
        2: (0.55, 0.45),
        1: (1.0,),
    }
    out: list[dict[str, Any]] = []

    # Core: deep single-lot configs (diagnostics: +EV region).
    # Prefer 2% / 1.5% early so capped max_trials still sees them.
    for depths in ((0.02,), (0.015,), (0.015, 0.02), (0.018, 0.025)):
        sf = size_for[len(depths)]
        for H in (15, 30, 60):
            for rq in (0.50, 0.66):
                for dd in (0.005, 0.008, 0.01):
                    out.append(
                        {
                            "depths": depths,
                            "size_fractions": sf,
                            "exit_horizon_m": H,
                            "rv_quantile": rq,
                            "us_size_mult": 1.0,
                            "sell_share_5m_min": 0.60,
                            "sell_vol_ratio_min": 2.0,
                            "sell_flow_arm": True,
                            "vol_gate": True,
                            "lookback_w": 15,
                            "take_profit": None,
                            "stop_loss": None,
                            "asia_deeper_only": False,
                            "max_positions": 1,
                            "min_dd_to_arm": dd,
                        }
                    )

    # Session size / sell-flow / lookback variants
    for um in (1.0, 1.5, 2.0):
        out.append(
            {
                "depths": (0.02,),
                "size_fractions": (1.0,),
                "exit_horizon_m": 30,
                "rv_quantile": 0.50,
                "us_size_mult": um,
                "sell_share_5m_min": 0.60,
                "sell_vol_ratio_min": 2.0,
                "sell_flow_arm": True,
                "sell_flow_deepest_only": False,
                "vol_gate": True,
                "lookback_w": 15,
                "max_positions": 1,
                "min_dd_to_arm": 0.008,
            }
        )
    for ss in (0.55, 0.60, 0.65):
        for W in (15, 30):
            out.append(
                {
                    "depths": (0.02,),
                    "size_fractions": (1.0,),
                    "exit_horizon_m": 30,
                    "rv_quantile": 0.50,
                    "us_size_mult": 1.0,
                    "sell_share_5m_min": ss,
                    "sell_vol_ratio_min": 2.0,
                    "sell_flow_arm": True,
                    "sell_flow_deepest_only": False,
                    "vol_gate": True,
                    "lookback_w": W,
                    "max_positions": 1,
                    "min_dd_to_arm": 0.008,
                }
            )

    # Full ladder (usually worse) + shallow contrast + ablations
    out.append(
        {
            "depths": depth_sets[0],
            "size_fractions": size_for[3],
            "exit_horizon_m": 60,
            "rv_quantile": 0.66,
            "us_size_mult": 1.5,
            "max_positions": 3,
            "min_dd_to_arm": 0.005,
        }
    )
    out.append(
        {
            "depths": depth_sets[5],
            "size_fractions": size_for[3],
            "exit_horizon_m": 30,
            "rv_quantile": 0.50,
            "us_size_mult": 1.0,
            "max_positions": 1,
            "min_dd_to_arm": 0.005,
        }
    )
    out.append(
        {
            "depths": (0.02,),
            "size_fractions": (1.0,),
            "exit_horizon_m": 30,
            "rv_quantile": 0.50,
            "us_size_mult": 1.0,
            "vol_gate": False,
            "sell_flow_arm": False,
            "max_positions": 1,
            "min_dd_to_arm": 0.0,
        }
    )
    # Light TP probe (often hurts on this tape)
    out.append(
        {
            "depths": (0.02,),
            "size_fractions": (1.0,),
            "exit_horizon_m": 60,
            "rv_quantile": 0.50,
            "us_size_mult": 1.0,
            "take_profit": 0.01,
            "stop_loss": 0.02,
            "max_positions": 1,
            "min_dd_to_arm": 0.008,
            "sell_flow_deepest_only": False,
        }
    )
    return _dedupe(out)


def _dedupe(cands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for c in cands:
        key = repr(sorted(c.items(), key=lambda kv: kv[0]))
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def iter_candidates(
    *,
    max_trials: int | None = 48,
    seed: int = 7,
    random_extra: int = 8,
) -> Iterator[dict[str, Any]]:
    """Yield grid cells then a few random perturbations (capped)."""
    grid = _candidate_grid()
    rng = np.random.default_rng(seed)
    extras: list[dict[str, Any]] = []
    for _ in range(random_extra):
        base = dict(grid[int(rng.integers(0, len(grid)))])
        base["exit_horizon_m"] = int(rng.choice([15, 20, 30, 45, 60]))
        base["us_size_mult"] = float(rng.choice([1.0, 1.25, 1.5, 2.0]))
        base["rv_quantile"] = float(rng.choice([0.50, 0.55, 0.66, 0.75]))
        base["sell_share_5m_min"] = float(rng.choice([0.55, 0.58, 0.60, 0.65, 0.70]))
        base["min_dd_to_arm"] = float(rng.choice([0.003, 0.005, 0.008, 0.01, 0.012]))
        if rng.random() < 0.4:
            base["depths"] = (0.02,)
            base["size_fractions"] = (1.0,)
            base["max_positions"] = 1
        extras.append(base)
    all_c = _dedupe(grid + extras)
    if max_trials is not None:
        all_c = all_c[:max_trials]
    yield from all_c


def tune_params(
    bars: DenseBars,
    *,
    baseline: StinkParams | None = None,
    max_trials: int = 48,
    seed: int = 7,
    verbose: bool = True,
) -> TuneResult:
    """Evaluate a capped grid/random search; return baseline + best by score."""
    base_p = baseline or StinkParams()
    base_res = run_backtest(bars, base_p)
    best = base_res
    trials: list[BacktestResult] = [base_res]
    n_eval = 1

    for upd in iter_candidates(max_trials=max_trials, seed=seed):
        p = base_p.with_updates(**upd)
        if len(p.size_fractions) != len(p.depths):
            n = len(p.depths)
            w = np.linspace(0.5, 0.2, n)
            w = w / w.sum()
            p = p.with_updates(size_fractions=tuple(float(x) for x in w))
        try:
            p.validate()
        except ValueError:
            continue
        res = run_backtest(bars, p)
        trials.append(res)
        n_eval += 1
        if res.score > best.score:
            best = res
            if verbose:
                print(
                    f"  new best score={res.score:.1f}  fills={res.fills}  "
                    f"net_usd={res.net_pnl_usd:.2f}  avg_bps={res.avg_pnl_bps:.1f}  "
                    f"H={p.exit_horizon_m} depths={p.depths} rv_q={p.rv_quantile} "
                    f"dd_arm={p.min_dd_to_arm} us_mult={p.us_size_mult}"
                )

    if verbose:
        print(f"evaluated={n_eval}  best_score={best.score:.1f}  baseline_score={base_res.score:.1f}")
    return TuneResult(baseline=base_res, best=best, trials=trials, n_evaluated=n_eval)
