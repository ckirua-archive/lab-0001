"""Fee hurdle × UM toxicity mix (shadow / research composition).

Option C (selected): tox hard-skip only when fee hurdle is marginal (half).
Toxicity never loosens a fee decision and is never a live hard filter.
"""

from __future__ import annotations

from typing import Any

# Shadow model label + research rule id.
MIX_MODEL = "fee_tox_mix"
MIX_ALIAS = "mix_c"
MIX_RULE = "C_tox_skip_if_fee_marginal"


def clamp_discrete(x: float) -> float:
    """Map to the discrete size set ``{0, 0.5, 1}``."""
    v = float(x)
    if v >= 1.0:
        return 1.0
    if v >= 0.5:
        return 0.5
    return 0.0


def discrete_action(size_mult: float) -> str:
    m = clamp_discrete(size_mult)
    if m <= 0.0:
        return "skip"
    if m < 1.0:
        return "half"
    return "full"


def compose_option_c(fee_mult: float, tox_mult: float) -> float:
    """Option C: keep fee size unless fee is half and tox votes skip → 0.

    - Fee skip stays 0 (tox cannot loosen).
    - Fee full keeps 1.0 (tox half/full ignored; tox never halves a full arm).
    - Fee half + tox skip → 0.
    - Fee half + tox half/full → 0.5.
    """
    f = clamp_discrete(fee_mult)
    t = clamp_discrete(tox_mult)
    if f <= 0.0:
        return 0.0
    if f < 1.0 and t <= 0.0:
        return 0.0
    return f


def mix_c_reason(
    *,
    fee_mult: float,
    tox_mult: float,
    mix_mult: float,
    fee_reason: str = "",
    tox_reason: str = "",
) -> str:
    """Human-readable reason for the Option C mix decision."""
    f = clamp_discrete(fee_mult)
    t = clamp_discrete(tox_mult)
    m = clamp_discrete(mix_mult)
    if f <= 0.0:
        return fee_reason or "mix_c_fee_skip"
    if f < 1.0 and t <= 0.0:
        return "mix_c_tox_skip_fee_marginal"
    if m < 1.0:
        return fee_reason or "mix_c_fee_half"
    if tox_reason and t < 1.0:
        # Fee full / half kept despite tox tighten attempt.
        return ""
    return ""


def mix_c_score_fields(
    *,
    fee_mult: float,
    tox_mult: float,
    fee_reason: str = "",
    tox_reason: str = "",
    predicted_edge_bps: float | None = None,
    toxicity_score: float | None = None,
) -> dict[str, Any]:
    """Build ModelScore-ready fields for the shadow ``fee_tox_mix`` arm."""
    mix_mult = compose_option_c(fee_mult, tox_mult)
    action = discrete_action(mix_mult)
    reason = mix_c_reason(
        fee_mult=fee_mult,
        tox_mult=tox_mult,
        mix_mult=mix_mult,
        fee_reason=fee_reason,
        tox_reason=tox_reason,
    )
    return {
        "name": MIX_MODEL,
        "size_mult": mix_mult,
        "action": action,
        "would_arm": mix_mult > 0.0,
        "skip_reason": reason if mix_mult < 1.0 else "",
        "predicted_edge_bps": predicted_edge_bps,
        "toxicity_score": toxicity_score,
        "features": {
            "alias": MIX_ALIAS,
            "rule": MIX_RULE,
            "fee_mult": clamp_discrete(fee_mult),
            "tox_mult": clamp_discrete(tox_mult),
            "fee_action": discrete_action(fee_mult),
            "tox_action": discrete_action(tox_mult),
        },
    }
