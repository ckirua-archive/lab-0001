"""Shadow arm scorer: deployed + fee hurdle + UM toxicity + Option C mix.

``fee_tox_mix`` / ``mix_c`` is shadow-only. Toxicity is never a live hard filter.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from stink_quoter.futures.binance_toxicity import (
    TRADE_FEATURE_NAMES,
    side_aligned_toxicity,
)
from stink_quoter.futures.fee_hurdle import (
    FeeHurdlePolicy,
    FrozenGrossRidge,
    evaluate_fee_hurdle,
    frozen_entry_pack_gross_ridge,
    frozen_fee_hurdle_policy,
)
from stink_quoter.futures.fee_tox_mix import (
    MIX_MODEL,
    compose_option_c,
    discrete_action,
    mix_c_score_fields,
)
from stink_quoter.futures.live_engine import FutDesiredOrder


@dataclass(frozen=True, slots=True)
class ModelScore:
    name: str
    size_mult: float
    would_arm: bool
    skip_reason: str
    action: str = ""
    predicted_edge_bps: float | None = None
    toxicity_score: float | None = None
    features: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.action:
            object.__setattr__(self, "action", discrete_action(self.size_mult))


@dataclass(frozen=True, slots=True)
class ShadowScore:
    ts: float
    pair: str
    side: str
    depth: float
    limit: float
    size: float
    mid_kraken: float
    mid_binance: float
    basis_bps: float | None
    hour: int
    models: dict[str, ModelScore]
    feed: dict[str, Any]
    skip_reason: str = ""
    counterfactual: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "pair": self.pair,
            "side": self.side,
            "depth": self.depth,
            "limit": self.limit,
            "size": self.size,
            "mid_kraken": self.mid_kraken,
            "mid_binance": self.mid_binance,
            "basis_bps": self.basis_bps,
            "hour": self.hour,
            "skip_reason": self.skip_reason,
            "models": {
                k: {
                    "name": v.name,
                    "size_mult": v.size_mult,
                    "action": v.action or discrete_action(v.size_mult),
                    "would_arm": v.would_arm,
                    "skip_reason": v.skip_reason,
                    "predicted_edge_bps": v.predicted_edge_bps,
                    "toxicity_score": v.toxicity_score,
                    "features": v.features,
                }
                for k, v in self.models.items()
            },
            "feed": self.feed,
            "counterfactual": self.counterfactual,
        }


class ShadowScorer:
    """Score hypothetical / observed stink arms without placing orders.

    After 2026-08-13 live promote, ``deployed`` mirrors live = entry pack +
    frozen fee hurdle. ``fee_hurdle`` logs the same rule for CF bookkeeping;
    ``um_toxicity`` and ``fee_tox_mix`` (Option C) remain observe-only
    (not live hard filters).
    """

    def __init__(
        self,
        *,
        fee_hurdle: FeeHurdlePolicy | None = None,
        fee_model: FrozenGrossRidge | None = None,
        tox_skip: float = 0.75,
        tox_full: float = 0.25,
    ) -> None:
        self.fee_hurdle = fee_hurdle or frozen_fee_hurdle_policy()
        self.fee_model = fee_model or frozen_entry_pack_gross_ridge()
        self.tox_skip = float(tox_skip)
        self.tox_full = float(tox_full)
        self._pair_arm_counts: dict[str, int] = {}

    def note_pair(self, pair: str) -> None:
        self._pair_arm_counts[pair] = self._pair_arm_counts.get(pair, 0) + 1

    def concentration(self) -> dict[str, Any]:
        total = sum(self._pair_arm_counts.values()) or 1
        shares = {p: n / total for p, n in sorted(self._pair_arm_counts.items())}
        focus = {p: shares[p] for p in ("PF_XRPUSD", "PF_ADAUSD") if p in shares}
        return {
            "n": int(sum(self._pair_arm_counts.values())),
            "by_pair_share": shares,
            "xrp_ada_share": float(sum(focus.values())),
            "xrp_ada": focus,
        }

    def _arm_feats(
        self, order: FutDesiredOrder, *, side: str, hour: int
    ) -> dict[str, Any]:
        """Live-parity feature dict for the frozen ridge (no Binance)."""
        depth = float(order.depth)
        # Shadow decide() already applied entry pack; depth is quote depth.
        # Flow/RV defaults match the live vectorizer when feed context is thin.
        return {
            "pair": order.pair,
            "side": side,
            "depth": depth,
            "hour": hour,
            "us_hour": int(14 <= hour < 21),
            "rv_ratio": 1.0,
            "flow_share": 0.5,
            "flow_ratio": 0.0,
            "flow_vol": 0.0,
            "dd": 0.0,
        }

    def _toxicity_score(self, aligned: Mapping[str, float]) -> float:
        total = 0.0
        wsum = 0.0
        _TOX_WEIGHTS: dict[str, float] = {
            "signed_notional_60": 0.35,
            "cvd_acceleration": 0.20,
            "side_run": 0.15,
            "impact_per_flow": 0.10,
            "burstiness": 0.10,
            "jump_score": 0.10,
        }
        for name, w in _TOX_WEIGHTS.items():
            raw = float(aligned.get(name, 0.0))
            if not np.isfinite(raw):
                continue
            total += w * float(np.tanh(raw))
            wsum += w
        if wsum <= 0:
            return 0.0
        return float(total / wsum)

    def score_order(
        self,
        order: FutDesiredOrder,
        *,
        mid_binance: float,
        tox_row: Mapping[str, Any] | None,
        book_row: Mapping[str, Any] | None = None,
        hour: int | None = None,
        now: float | None = None,
        feed_meta: Mapping[str, Any] | None = None,
        arm_feats: Mapping[str, Any] | None = None,
    ) -> ShadowScore:
        now = float(now if now is not None else time.time())
        side = "long" if order.side == "buy" else "short"
        hour_i = int(hour if hour is not None else time.gmtime(now).tm_hour)
        mid_k = float(order.mid) if np.isfinite(order.mid) else float("nan")
        mid_b = float(mid_binance)
        basis = None
        if np.isfinite(mid_k) and mid_k > 0 and np.isfinite(mid_b) and mid_b > 0:
            basis = float((mid_b / mid_k - 1.0) * 1e4)

        feats = dict(arm_feats) if arm_feats is not None else self._arm_feats(
            order, side=side, hour=hour_i
        )
        feats.setdefault("pair", order.pair)
        feats.setdefault("side", side)
        feats.setdefault("depth", float(order.depth))
        feats.setdefault("hour", hour_i)

        fee_dec = evaluate_fee_hurdle(
            feats, model=self.fee_model, policy=self.fee_hurdle
        )
        fee_mult = float(fee_dec.size_mult)
        fee_action = discrete_action(fee_mult)
        fee = ModelScore(
            name="fee_hurdle",
            size_mult=fee_mult,
            action=fee_action,
            would_arm=fee_mult > 0.0,
            skip_reason=fee_dec.reason if fee_mult < 1.0 else "",
            predicted_edge_bps=(
                fee_dec.predicted_edge_bps
                if np.isfinite(fee_dec.predicted_edge_bps)
                else None
            ),
            features={
                "skip_below_bps": self.fee_hurdle.skip_below_bps,
                "full_above_bps": self.fee_hurdle.full_above_bps,
                "expected_fee_bps": self.fee_hurdle.expected_fee_bps,
                "reserve_bps": self.fee_hurdle.reserve_bps,
            },
        )
        # Deployed baseline = live (entry pack params + fee hurdle cleaner).
        deployed = ModelScore(
            name="deployed",
            size_mult=fee_mult,
            action=fee_action,
            would_arm=fee_mult > 0.0,
            skip_reason=fee.skip_reason,
            predicted_edge_bps=fee.predicted_edge_bps,
            features=dict(fee.features),
        )

        # --- UM toxicity (shadow-only; not a live hard filter) ---
        tox_features: dict[str, float] = {}
        tox_score = float("nan")
        # Mix pass-through when UM features missing/invalid (research parity).
        tox_gate_mult = 1.0
        tox_skip = "toxicity_unavailable"
        tox_valid = bool(tox_row and tox_row.get("valid", False))
        if tox_valid:
            assert tox_row is not None
            aligned = side_aligned_toxicity(tox_row, side)
            for name in TRADE_FEATURE_NAMES:
                if name in aligned:
                    tox_features[name] = float(aligned[name])
            if book_row and bool(book_row.get("valid", False)):
                imb = book_row.get("weighted_imbalance")
                if imb is None and book_row.get("bid_notional") and book_row.get("ask_notional"):
                    b = float(book_row["bid_notional"][0])
                    a = float(book_row["ask_notional"][0])
                    imb = (b - a) / max(b + a, 1e-9)
                if imb is not None and np.isfinite(float(imb)):
                    sign = -1.0 if side == "long" else 1.0
                    tox_features["weighted_imbalance"] = float(sign * float(imb))
            tox_score = self._toxicity_score(tox_features)
            if tox_score >= self.tox_skip:
                tox_gate_mult = 0.0
                tox_skip = f"toxicity_ge_{self.tox_skip}"
            elif tox_score >= self.tox_full:
                tox_gate_mult = 0.5
                tox_skip = "toxicity_half"
            else:
                tox_gate_mult = 1.0
                tox_skip = ""
        # Observe-only tox model: unavailable → size_mult 0 (would not arm alone).
        tox_obs_mult = tox_gate_mult if tox_valid else 0.0
        tox = ModelScore(
            name="um_toxicity",
            size_mult=tox_obs_mult,
            action=discrete_action(tox_obs_mult),
            would_arm=tox_obs_mult > 0.0 and tox_valid,
            skip_reason=tox_skip if tox_row else "toxicity_unavailable",
            toxicity_score=tox_score if np.isfinite(tox_score) else None,
            features=tox_features,
        )

        # --- Option C fee×tox mix (shadow-only live candidate) ---
        mix_fields = mix_c_score_fields(
            fee_mult=fee_mult,
            tox_mult=tox_gate_mult,
            fee_reason=fee.skip_reason,
            tox_reason=tox_skip,
            predicted_edge_bps=fee.predicted_edge_bps,
            toxicity_score=tox.toxicity_score,
        )
        mix = ModelScore(
            name=str(mix_fields["name"]),
            size_mult=float(mix_fields["size_mult"]),
            action=str(mix_fields["action"]),
            would_arm=bool(mix_fields["would_arm"]),
            skip_reason=str(mix_fields["skip_reason"]),
            predicted_edge_bps=mix_fields["predicted_edge_bps"],
            toxicity_score=mix_fields["toxicity_score"],
            features=dict(mix_fields["features"]),
        )
        # Sanity: composition helper matches score fields.
        assert mix.size_mult == compose_option_c(fee_mult, tox_gate_mult)

        self.note_pair(order.pair)
        return ShadowScore(
            ts=now,
            pair=order.pair,
            side=side,
            depth=float(order.depth),
            limit=float(order.limit),
            size=float(order.size),
            mid_kraken=mid_k,
            mid_binance=mid_b,
            basis_bps=basis,
            hour=hour_i,
            models={
                "deployed": deployed,
                "fee_hurdle": fee,
                "um_toxicity": tox,
                MIX_MODEL: mix,
            },
            feed=dict(feed_meta or {}),
            skip_reason="",
        )

    def annotate_fill_counterfactual(
        self,
        score: ShadowScore,
        *,
        realized_net_usd: float,
        fill_ts: float,
    ) -> ShadowScore:
        """Mark whether each model would have skipped a loser / kept a winner.

        Includes ``scaled_pnl_usd = realized_net_usd × size_mult`` so half-size
        arms get half the journal PnL in CF bookkeeping.
        """
        winner = float(realized_net_usd) > 0.0
        net = float(realized_net_usd)
        cf: dict[str, Any] = {
            "fill_ts": fill_ts,
            "realized_net_usd": net,
            "winner": winner,
            "by_model": {},
        }
        for name, m in score.models.items():
            skipped = m.size_mult <= 0.0
            action = m.action or discrete_action(m.size_mult)
            cf["by_model"][name] = {
                "skipped": skipped,
                "size_mult": m.size_mult,
                "action": action,
                "skip_reason": m.skip_reason,
                "scaled_pnl_usd": net * float(m.size_mult),
                "correct_skip_loser": bool(skipped and not winner),
                "missed_winner": bool(skipped and winner),
                "kept_loser": bool((not skipped) and not winner),
                "kept_winner": bool((not skipped) and winner),
            }
        return ShadowScore(
            ts=score.ts,
            pair=score.pair,
            side=score.side,
            depth=score.depth,
            limit=score.limit,
            size=score.size,
            mid_kraken=score.mid_kraken,
            mid_binance=score.mid_binance,
            basis_bps=score.basis_bps,
            hour=score.hour,
            models=score.models,
            feed=score.feed,
            skip_reason=score.skip_reason,
            counterfactual=cf,
        )
