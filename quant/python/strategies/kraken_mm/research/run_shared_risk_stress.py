"""Generate deterministic BTC+ETH shared-risk stress matrix (offline only)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from kraken_mm.strategy.shared_risk import (
    OrderExposure,
    SharedRiskAggregator,
    SharedRiskConfig,
    estimate_soft_reservation_usd,
)

OUT = Path(__file__).resolve().parent / "out" / "shared_risk_stress_matrix.json"
MARKS = {
    "XBT": 100_000.0,
    "ETH": 4_000.0,
    "PF_XBTUSD": 100_000.0,
    "FF_XBTUSD_260925": 101_000.0,
    "FF_XBTUSD_261225": 102_000.0,
    "PF_ETHUSD": 4_000.0,
    "FF_ETHUSD_261225": 4_120.0,
}
# LIVE-ish reference mid for success-criteria soft band (~$90–130).
REF_BTC_MID = 77_000.0
FRESH = {"XBT": 1_000.0, "ETH": 1_000.0}
BTC_LIVE_EFFECTIVE_POSITION_CAP = 0.002
BTC_LIVE_HARD_NET = 0.001
BTC_LIVE_SOFT_NET = 0.0006  # hard × soft_net_delta_frac 0.6
BTC_LIVE_CLIP = 0.0001
BTC_LEGS = 3
BTC_LAYERS = 2
ETH_PAPER_POSITION_CAP = 0.021
ETH_PAPER_NET_CAP = 0.017
ETH_PAPER_CLIP = 0.004
ETH_LEGS = 2
UTILIZATION = 0.70
CORR_BUFFER = 1.5
EQUITY_LADDER = (100.0, 200.0, 500.0, 1_000.0)


def cfg(equity: float) -> SharedRiskConfig:
    if equity <= 100.0:
        return SharedRiskConfig(
            gross_cap_usd=60.0,
            correlated_delta_cap_usd=40.0,
            underlying_caps_usd={"XBT": 35.0, "ETH": 25.0},
            min_available_margin_usd=35.0,
            min_available_margin_frac=0.35,
            min_liquidation_headroom_usd=30.0,
            max_drawdown_frac=0.08,
        )
    scale = equity / 500.0
    return SharedRiskConfig(
        gross_cap_usd=250.0 * scale,
        correlated_delta_cap_usd=100.0 * scale,
        underlying_caps_usd={"XBT": 150.0 * scale, "ETH": 100.0 * scale},
        min_available_margin_usd=50.0 * scale,
        min_liquidation_headroom_usd=40.0 * scale,
    )


def evaluate(
    equity: float,
    positions: dict[str, float],
    *,
    orders: list[OrderExposure] | None = None,
    marks: dict[str, float] | None = None,
    available: float | None = None,
    market_ts: dict[str, float] | None = None,
    account_ts: float | None = 1_000.0,
    connected: bool = True,
    basis: float = 0.0,
    config: SharedRiskConfig | None = None,
):
    risk = SharedRiskAggregator(config or cfg(equity))
    return risk.evaluate(
        positions=positions,
        marks=marks or MARKS,
        equity_usd=equity,
        available_margin_usd=available,
        open_orders=orders or (),
        now=1_000.0,
        market_ts=FRESH if market_ts is None else market_ts,
        account_ts=account_ts,
        connected=connected,
        basis_blowout_frac=basis,
    )


def row(name: str, decision, expected: str, notes: str) -> dict[str, Any]:
    passed = (
        decision.mode == expected
        if expected != "not_normal"
        else decision.mode != "normal"
    )
    return {
        "scenario": name,
        "expected": expected,
        "observed": decision.mode,
        "pass": passed,
        "reasons": list(decision.reasons),
        "metrics": asdict(decision.metrics),
        "notes": notes,
    }


def max_eth_usd(equity: float, btc_usd: float) -> float:
    """Find the largest normal same-direction ETH risk on a fine grid."""
    config = cfg(equity)
    hi = float(config.underlying_caps_usd["ETH"]) * 1.5
    best = 0.0
    for step in range(10_001):
        mid = hi * step / 10_000.0
        d = evaluate(
            equity,
            {"PF_XBTUSD": btc_usd / MARKS["XBT"], "PF_ETHUSD": mid / MARKS["ETH"]},
            config=config,
        )
        if d.mode == "normal":
            best = mid
    return best


def current_btc_gross_orders() -> list[OrderExposure]:
    """Two layers aligned with each position: worst instrument gross."""
    return [
        OrderExposure(symbol, side, BTC_LIVE_CLIP)
        for symbol, side in (
            ("PF_XBTUSD", "buy"),
            ("FF_XBTUSD_260925", "buy"),
            ("FF_XBTUSD_261225", "sell"),
        )
        for _ in range(2)
    ]


def btc_reservation_soft() -> tuple[dict[str, float], list[OrderExposure]]:
    """Soft-band net on PF (perp tilt) plus fillable resting clips."""
    return {"PF_XBTUSD": BTC_LIVE_SOFT_NET}, current_btc_gross_orders()


def btc_reservation_hard() -> tuple[dict[str, float], list[OrderExposure]]:
    """Hard net on PF plus the same resting-clip book."""
    return {"PF_XBTUSD": BTC_LIVE_HARD_NET}, current_btc_gross_orders()


def current_btc_reservation() -> tuple[dict[str, float], list[OrderExposure]]:
    """Ceiling: effective 0.002/leg basis book plus all six two-layer add fills."""
    positions = {
        "PF_XBTUSD": BTC_LIVE_EFFECTIVE_POSITION_CAP,
        "FF_XBTUSD_260925": BTC_LIVE_EFFECTIVE_POSITION_CAP,
        "FF_XBTUSD_261225": -BTC_LIVE_EFFECTIVE_POSITION_CAP,
    }
    orders = [
        OrderExposure(symbol, "buy", BTC_LIVE_CLIP)
        for symbol in ("PF_XBTUSD", "FF_XBTUSD_260925", "FF_XBTUSD_261225")
        for _ in range(2)
    ]
    return positions, orders


def estimate_hard_reservation_usd(
    hard_net: float, clip: float, layers: int, n_legs: int, mid: float
) -> float:
    return max(0.0, float(hard_net)) * max(0.0, float(mid)) + float(
        max(0, int(n_legs))
    ) * float(max(0, int(layers))) * max(0.0, float(clip)) * max(0.0, float(mid))


def eth_room_usd(equity: float, btc_soft_reserve_usd: float) -> float:
    """Utilization budget minus BTC soft reserve with correlation buffer."""
    return max(0.0, float(equity) * UTILIZATION - float(btc_soft_reserve_usd) * CORR_BUFFER)


def current_eth_cap_positions() -> dict[str, float]:
    """Max gross ETH basis inventory while retaining +0.017 ETH net."""
    long_pf = ETH_PAPER_POSITION_CAP
    short_ff = (long_pf * MARKS["PF_ETHUSD"] - ETH_PAPER_NET_CAP * MARKS["ETH"]) / MARKS[
        "FF_ETHUSD_261225"
    ]
    return {"PF_ETHUSD": long_pf, "FF_ETHUSD_261225": -short_ff}


def eth_add_orders(layers: int, clip: float = ETH_PAPER_CLIP) -> list[OrderExposure]:
    return [
        OrderExposure(symbol, "buy", clip)
        for symbol in ("PF_ETHUSD", "FF_ETHUSD_261225")
        for _ in range(layers)
    ]


def eth_gross_orders(layers: int, clip: float = ETH_PAPER_CLIP) -> list[OrderExposure]:
    return [
        OrderExposure(symbol, side, clip)
        for symbol, side in (("PF_ETHUSD", "buy"), ("FF_ETHUSD_261225", "sell"))
        for _ in range(layers)
    ]


def max_eth_usd_with_btc_book(
    equity: float,
    btc_positions: dict[str, float],
    btc_orders: list[OrderExposure],
) -> float:
    """Largest same-direction ETH USD that keeps soft-gate stress cases normal."""
    config = cfg(equity)
    hi = float(config.underlying_caps_usd["ETH"]) * 1.5
    best = 0.0
    # Baseline BTC-only must already be normal for any ETH room.
    if not all(
        evaluate(equity, btc_positions, orders=btc_orders, basis=basis).mode == "normal"
        for basis in (0.0, 0.20)
    ):
        return 0.0
    for step in range(10_001):
        eth_usd = hi * step / 10_000.0
        eth_pos = {"PF_ETHUSD": eth_usd / MARKS["ETH"]}
        d_base = evaluate(
            equity,
            {**btc_positions, **eth_pos},
            orders=btc_orders,
            basis=0.20,
            config=config,
        )
        d_shock = evaluate(
            equity,
            {**btc_positions, **eth_pos},
            orders=btc_orders,
            basis=0.0,
            config=config,
        )
        if d_base.mode == "normal" and d_shock.mode == "normal":
            best = eth_usd
    return best


def min_equity_for_current_caps(*, eth_layers: int) -> float:
    btc_positions, btc_orders = current_btc_reservation()
    positions = dict(btc_positions)
    positions.update(current_eth_cap_positions())
    lo, hi = 100.0, 10_000.0
    for _ in range(64):
        mid = (lo + hi) / 2.0
        decisions = (
            evaluate(mid, positions, orders=btc_orders + eth_add_orders(eth_layers), basis=0.20),
            evaluate(
                mid,
                positions,
                orders=current_btc_gross_orders() + eth_gross_orders(eth_layers),
                basis=0.20,
            ),
        )
        if all(decision.mode == "normal" for decision in decisions):
            hi = mid
        else:
            lo = mid
    return hi


def propose_eth_book(room_usd: float, stress_cap_usd: float) -> dict[str, Any]:
    """Conservative soft-tier ETH clip/soft/hard that fits analytical room.

    Keeps soft_net well below current ETH paper soft (~0.0102) and prefers
    one layer on two legs. ``stress_cap_usd`` is informational only.
    """
    usable = max(0.0, float(room_usd))
    mid = MARKS["ETH"]
    soft_frac = 0.6
    # Soft inventory target below paper soft (~ETH_PAPER_NET_CAP * 0.6).
    max_soft_net = min(0.005, round(ETH_PAPER_NET_CAP * soft_frac * 0.5, 4))
    best: dict[str, Any] | None = None
    if usable <= 0.0:
        return {
            "clip_coin": 0.0,
            "layers": 0,
            "legs": ETH_LEGS,
            "soft_net_coin": 0.0,
            "hard_net_coin": 0.0,
            "soft_reservation_usd": 0.0,
            "fits_room_usd": 0.0,
            "stress_cap_usd": round(float(stress_cap_usd), 4),
            "note": "No positive ETH soft-tier book fits under the soft gate.",
        }
    for clip in (0.004, 0.003, 0.002, 0.001):
        for layers in (1,):
            soft_net = max_soft_net
            hard_net = round(soft_net / soft_frac, 4)
            reserve = estimate_soft_reservation_usd(
                "ETH", soft_net, clip, layers, ETH_LEGS, mid
            )
            if reserve > usable + 1e-9:
                continue
            candidate = {
                "clip_coin": clip,
                "layers": layers,
                "legs": ETH_LEGS,
                "soft_net_coin": round(soft_net, 4),
                "hard_net_coin": round(hard_net, 4),
                "soft_reservation_usd": round(reserve, 4),
                "fits_room_usd": round(usable, 4),
                "stress_cap_usd": round(float(stress_cap_usd), 4),
                "vs_paper_clip_coin": ETH_PAPER_CLIP,
                "vs_paper_soft_approx_coin": round(ETH_PAPER_NET_CAP * soft_frac, 4),
                "note": (
                    "Capital-fit proposal from soft-gate analytical room; "
                    "ETH LIVE remains blocked by paper evidence and missing "
                    "atomic dual-runner wiring. Soak ~$100 BTC LIVE before "
                    "funding toward $500."
                ),
            }
            if best is None or candidate["clip_coin"] > best["clip_coin"]:
                best = candidate
    if best is None:
        # Fall back: shrink soft_net to whatever still fits the smallest clip.
        clip = 0.001
        layers = 1
        resting = float(ETH_LEGS) * float(layers) * clip * mid
        soft_net = max(0.0, (usable - resting) / mid)
        soft_net = int(soft_net * 10_000) / 10_000.0
        if soft_net <= 0.0:
            return {
                "clip_coin": 0.0,
                "layers": 0,
                "legs": ETH_LEGS,
                "soft_net_coin": 0.0,
                "hard_net_coin": 0.0,
                "soft_reservation_usd": 0.0,
                "fits_room_usd": round(usable, 4),
                "stress_cap_usd": round(float(stress_cap_usd), 4),
                "note": "No positive ETH soft-tier book fits under the soft gate.",
            }
        hard_net = round(max(soft_net / soft_frac, soft_net), 4)
        reserve = estimate_soft_reservation_usd(
            "ETH", soft_net, clip, layers, ETH_LEGS, mid
        )
        best = {
            "clip_coin": clip,
            "layers": layers,
            "legs": ETH_LEGS,
            "soft_net_coin": round(soft_net, 4),
            "hard_net_coin": hard_net,
            "soft_reservation_usd": round(reserve, 4),
            "fits_room_usd": round(usable, 4),
            "stress_cap_usd": round(float(stress_cap_usd), 4),
            "note": (
                "Capital-fit proposal from soft-gate analytical room; "
                "ETH LIVE remains blocked by evidence. Soak ~$100 before $500."
            ),
        }
    return best


def ladder_row(
    equity: float,
    *,
    gate: str,
    btc_positions: dict[str, float],
    btc_orders: list[OrderExposure],
    btc_reserve_usd: float,
    ceiling_reserve_usd: float,
) -> dict[str, Any]:
    baseline = evaluate(equity, btc_positions, orders=btc_orders, basis=0.20)
    if gate == "ceiling":
        room = 0.0
        stress_cap = 0.0
        eth_cap = 0.0
    else:
        room = eth_room_usd(equity, btc_reserve_usd)
        stress_cap = max_eth_usd_with_btc_book(equity, btc_positions, btc_orders)
        # Soft/hard capacity gate is the util formula from the plan; stress
        # capacity under legacy research SharedRiskConfig caps is secondary.
        eth_cap = room
    return {
        "equity_usd": equity,
        "gate": gate,
        "btc_unchanged": True,
        "btc_soft_net_coin": BTC_LIVE_SOFT_NET,
        "btc_hard_net_coin": BTC_LIVE_HARD_NET,
        "btc_effective_position_cap_coin_per_leg": BTC_LIVE_EFFECTIVE_POSITION_CAP,
        "btc_clip_coin": BTC_LIVE_CLIP,
        "btc_legs": BTC_LEGS,
        "btc_layers": BTC_LAYERS,
        "btc_reserved_usd": round(btc_reserve_usd, 4),
        "btc_ceiling_reserved_usd": round(ceiling_reserve_usd, 4),
        "utilization": UTILIZATION,
        "corr_buffer": CORR_BUFFER,
        "analytical_eth_room_usd": round(room, 4),
        "stress_eth_capacity_usd_before_soft": round(stress_cap, 4),
        "eth_capacity_usd_before_soft": round(eth_cap, 4),
        "eth_capacity_coin_at_4000": round(eth_cap / MARKS["ETH"], 6) if eth_cap else 0.0,
        "baseline_mode": baseline.mode,
        "binding_reasons": list(baseline.reasons),
    }


def main() -> dict[str, Any]:
    drawdown_risk = SharedRiskAggregator(cfg(200.0))
    drawdown_risk.evaluate(
        positions={},
        marks=MARKS,
        equity_usd=200.0,
        now=1_000.0,
        market_ts=FRESH,
        account_ts=1_000.0,
    )
    drawdown_10pct = drawdown_risk.evaluate(
        positions={},
        marks=MARKS,
        equity_usd=180.0,
        now=1_001.0,
        market_ts={"XBT": 1_001.0, "ETH": 1_001.0},
        account_ts=1_001.0,
    )
    simultaneous = [
        OrderExposure("PF_XBTUSD", "buy", 0.0002),
        OrderExposure("FF_XBTUSD_261225", "buy", 0.0002),
        OrderExposure("PF_ETHUSD", "buy", 0.002),
        OrderExposure("FF_ETHUSD_261225", "buy", 0.002),
    ]
    scenarios = [
        row(
            "account_drawdown_10pct_200",
            drawdown_10pct,
            "close_only",
            "Fractional drawdown gate is capital-independent and hard at 10%.",
        ),
        row(
            "simultaneous_pf_ff_btc_eth_fills_100",
            evaluate(100.0, {}, orders=simultaneous),
            "not_normal",
            "All four resting add-side orders are treated as filled atomically.",
        ),
        row(
            "existing_runner_caps_100",
            evaluate(100.0, {"PF_XBTUSD": 0.002, "PF_ETHUSD": 0.025}, available=40.0),
            "close_only",
            "Current per-underlying defaults imply $300 gross at these marks.",
        ),
        row(
            "btc_down_30_eth_down_40_corr_one",
            evaluate(
                500.0,
                {"PF_XBTUSD": 0.001, "PF_ETHUSD": 0.025},
                available=300.0,
            ),
            "not_normal",
            "Stress loss uses absolute leg losses; no diversification credit.",
        ),
        row(
            "delta_flat_opposite_assets_corr_stress",
            evaluate(500.0, {"PF_XBTUSD": 0.001, "PF_ETHUSD": -0.025}),
            "not_normal",
            "USD net is zero but beta-adjusted delta and gross stress remain.",
        ),
        row(
            "dated_perp_basis_blowout_20pct",
            evaluate(
                500.0,
                {"PF_XBTUSD": 0.001, "FF_XBTUSD_261225": -0.001},
                basis=0.20,
            ),
            "soft",
            "Residual mark delta is small; basis reserve is conservative and concentration remains flagged.",
        ),
        row(
            "missing_eth_leg",
            evaluate(500.0, {"PF_ETHUSD": 0.005}, marks={"XBT": 100_000.0}),
            "emergency_cancel",
            "Unknown exposure value fails closed.",
        ),
        row(
            "stale_btc_mark",
            evaluate(
                500.0,
                {"PF_XBTUSD": 0.0005},
                market_ts={"XBT": 990.0, "ETH": 1_000.0},
            ),
            "emergency_cancel",
            "Cancel all resting orders; no taker action.",
        ),
        row(
            "gateway_disconnect",
            evaluate(500.0, {}, connected=False),
            "emergency_cancel",
            "Deadman is the external backstop; local response is cancel intent.",
        ),
        row(
            "larger_1000_balanced",
            evaluate(1_000.0, {"PF_XBTUSD": 0.001, "PF_ETHUSD": -0.0125}),
            "normal",
            "Small hedged inventory leaves ample conservative headroom.",
        ),
        row(
            "exchange_available_margin_lower_than_model",
            evaluate(
                1_000.0,
                {"PF_XBTUSD": 0.001, "PF_ETHUSD": 0.0125},
                available=10.0,
            ),
            "soft",
            "Use the lower of gateway available margin and internal estimate.",
        ),
    ]

    soft_reserve_study = estimate_soft_reservation_usd(
        "XBT", BTC_LIVE_SOFT_NET, BTC_LIVE_CLIP, BTC_LAYERS, BTC_LEGS, MARKS["XBT"]
    )
    hard_reserve_study = estimate_hard_reservation_usd(
        BTC_LIVE_HARD_NET, BTC_LIVE_CLIP, BTC_LAYERS, BTC_LEGS, MARKS["XBT"]
    )
    soft_reserve_ref = estimate_soft_reservation_usd(
        "XBT", BTC_LIVE_SOFT_NET, BTC_LIVE_CLIP, BTC_LAYERS, BTC_LEGS, REF_BTC_MID
    )
    hard_reserve_ref = estimate_hard_reservation_usd(
        BTC_LIVE_HARD_NET, BTC_LIVE_CLIP, BTC_LAYERS, BTC_LEGS, REF_BTC_MID
    )
    ceiling_positions, ceiling_orders = current_btc_reservation()
    ceiling_endpoint = evaluate(1_000.0, ceiling_positions, orders=current_btc_gross_orders())
    ceiling_reserve = float(ceiling_endpoint.metrics.gross_usd)

    soft_pos, soft_ord = btc_reservation_soft()
    hard_pos, hard_ord = btc_reservation_hard()

    capacities = []
    for equity, btc in ((100.0, 15.0), (200.0, 20.0), (500.0, 50.0), (1_000.0, 100.0)):
        eth = max_eth_usd(equity, btc)
        capacities.append(
            {
                "equity_usd": equity,
                "reserved_btc_delta_usd": btc,
                "max_same_direction_eth_delta_usd_before_soft": round(eth, 4),
                "max_eth_coin_at_4000": round(eth / 4_000.0, 6),
                "venue_min_eth_lots": int(eth / 4.0),
            }
        )

    equity_ladder_soft = [
        ladder_row(
            equity,
            gate="soft",
            btc_positions=soft_pos,
            btc_orders=soft_ord,
            btc_reserve_usd=soft_reserve_study,
            ceiling_reserve_usd=ceiling_reserve,
        )
        for equity in EQUITY_LADDER
    ]
    equity_ladder_hard = [
        ladder_row(
            equity,
            gate="hard",
            btc_positions=hard_pos,
            btc_orders=hard_ord,
            btc_reserve_usd=hard_reserve_study,
            ceiling_reserve_usd=ceiling_reserve,
        )
        for equity in EQUITY_LADDER
    ]
    equity_ladder_ceiling = [
        ladder_row(
            equity,
            gate="ceiling",
            btc_positions=ceiling_positions,
            btc_orders=ceiling_orders,
            btc_reserve_usd=ceiling_reserve,
            ceiling_reserve_usd=ceiling_reserve,
        )
        for equity in EQUITY_LADDER
    ]

    # Legacy alias: ceiling ladder under the old key for readers of schema v1 docs.
    equity_ladder_current_btc = []
    for equity in EQUITY_LADDER:
        baseline = evaluate(equity, ceiling_positions, orders=ceiling_orders, basis=0.20)
        gross_endpoint = evaluate(
            equity, ceiling_positions, orders=current_btc_gross_orders(), basis=0.20
        )
        equity_ladder_current_btc.append(
            {
                "equity_usd": equity,
                "btc_unchanged": True,
                "btc_effective_position_cap_coin_per_leg": BTC_LIVE_EFFECTIVE_POSITION_CAP,
                "btc_clip_coin": BTC_LIVE_CLIP,
                "btc_legs": BTC_LEGS,
                "btc_layers": BTC_LAYERS,
                "btc_reserved_gross_usd": round(gross_endpoint.metrics.gross_usd, 4),
                "btc_reserved_delta_usd": round(baseline.metrics.delta_usd["XBT"], 4),
                "eth_capacity_usd_before_soft": 0.0,
                "eth_capacity_coin_at_4000": 0.0,
                "baseline_mode": baseline.mode,
                "binding_reasons": list(baseline.reasons),
                "note": "Ceiling comparative only; capacity gate is soft-tier.",
            }
        )

    soft_500 = next(r for r in equity_ladder_soft if r["equity_usd"] == 500.0)
    room_500_ref = eth_room_usd(500.0, soft_reserve_ref)
    eth_proposal_500 = propose_eth_book(
        soft_500["analytical_eth_room_usd"],
        soft_500["stress_eth_capacity_usd_before_soft"],
    )
    eth_proposal_500_at_77k = propose_eth_book(
        room_500_ref,
        soft_500["stress_eth_capacity_usd_before_soft"],
    )
    eth_proposal_500["analytical_eth_room_usd_at_study_marks"] = soft_500[
        "analytical_eth_room_usd"
    ]
    eth_proposal_500["analytical_eth_room_usd_at_ref_77k"] = round(room_500_ref, 4)
    eth_proposal_500["proposal_at_ref_77k_room"] = {
        k: eth_proposal_500_at_77k[k]
        for k in (
            "clip_coin",
            "layers",
            "soft_net_coin",
            "hard_net_coin",
            "soft_reservation_usd",
            "fits_room_usd",
        )
    }

    min_current_one_layer = min_equity_for_current_caps(eth_layers=1)
    min_current_two_layer = min_equity_for_current_caps(eth_layers=2)

    output = {
        "schema_version": 2,
        "research_only": True,
        "live_integration": False,
        "all_pass": all(x["pass"] for x in scenarios),
        "assumptions": {
            "marks": MARKS,
            "ref_btc_mid_usd": REF_BTC_MID,
            "linear_contract": "one size unit equals one coin",
            "shocks": {"XBT": -0.30, "ETH": -0.40, "correlation": 1.0},
            "initial_margin_rate": 0.20,
            "maintenance_margin_rate": 0.10,
            "normal_basis_reserve": 0.05,
            "basis_blowout": 0.20,
            "speculative_taker": False,
            "capacity_gate": "soft",
            "utilization": UTILIZATION,
            "corr_buffer": CORR_BUFFER,
            "btc_soft_net_coin": BTC_LIVE_SOFT_NET,
            "btc_hard_net_coin": BTC_LIVE_HARD_NET,
        },
        "btc_reservations": {
            "soft_usd_at_study_marks": round(soft_reserve_study, 4),
            "hard_usd_at_study_marks": round(hard_reserve_study, 4),
            "ceiling_usd_at_study_marks": round(ceiling_reserve, 4),
            "soft_usd_at_ref_77k": round(soft_reserve_ref, 4),
            "hard_usd_at_ref_77k": round(hard_reserve_ref, 4),
            "formula": "net_coin × mid + n_legs × layers × clip × mid",
            "capacity_gate": "soft",
            "ceiling_comparative_only": True,
        },
        "scenarios": scenarios,
        "capacity": capacities,
        "equity_ladder_soft": equity_ladder_soft,
        "equity_ladder_hard": equity_ladder_hard,
        "equity_ladder_ceiling": equity_ladder_ceiling,
        "equity_ladder_current_btc": equity_ladder_current_btc,
        "eth_proposal_at_500": eth_proposal_500,
        "funding_gate": {
            "keep_btc_live_near_usd": 100.0,
            "do_not_top_up_to_500_until": (
                "LIVE soak on ~$100 shows stable fee-attributed economics"
            ),
            "reason": (
                "Capital capacity at $500 is necessary but not sufficient; "
                "evidence and soak come before funding."
            ),
        },
        "configured_caps": {
            "btc": {
                "effective_position_cap_coin_per_leg": BTC_LIVE_EFFECTIVE_POSITION_CAP,
                "literal_service_position_cap_coin": 0.001,
                "pct_limit_multiplier": 2.0,
                "net_delta_cap_coin": BTC_LIVE_HARD_NET,
                "soft_net_delta_coin": BTC_LIVE_SOFT_NET,
                "clip_coin": BTC_LIVE_CLIP,
                "legs": ["PF_XBTUSD", "FF_XBTUSD_260925", "FF_XBTUSD_261225"],
                "layers": BTC_LAYERS,
            },
            "eth_paper": {
                "position_cap_coin_per_leg": ETH_PAPER_POSITION_CAP,
                "net_delta_cap_coin": ETH_PAPER_NET_CAP,
                "clip_coin": ETH_PAPER_CLIP,
                "legs": ["PF_ETHUSD", "FF_ETHUSD_261225"],
                "configured_layers": 1,
                "meaningful_layers_requested": 2,
            },
        },
        "minimum_equity": {
            "ceiling_caps_current_eth_one_layer_usd": round(min_current_one_layer, 2),
            "ceiling_caps_eth_two_layers_usd": round(min_current_two_layer, 2),
            "current_caps_current_eth_one_layer_usd": round(min_current_one_layer, 2),
            "current_caps_eth_two_layers_usd": round(min_current_two_layer, 2),
        },
        "equity_200_tradeoff": {
            "btc_unchanged_eth_capacity_usd": equity_ladder_soft[1][
                "eth_capacity_usd_before_soft"
            ],
            "btc_unchanged_eth_capacity_coin": equity_ladder_soft[1][
                "eth_capacity_coin_at_4000"
            ],
            "two_layer_two_leg_eth_add_reservation_usd": round(
                sum(o.size * MARKS[o.symbol] for o in eth_add_orders(2)), 4
            ),
            "two_layer_possible_by_btc_reduction_alone": False,
            "reason": (
                "Ceiling BTC+full ETH paper still needs ~$2.5k+. Soft-tier capacity "
                "at $200 is gated by util×equity minus soft BTC×corr_buffer."
            ),
            "best_reduced_btc_venue_rounded_example": {
                "btc_reserved_usd": 10.0,
                "btc_coin": 0.0001,
                "eth_reserved_usd": 12.0,
                "eth_coin": 0.003,
                "note": "Legacy reduced-BTC comparison only; soft gate is preferred.",
                "btc_gross_given_up_vs_ceiling_reservation_usd": round(
                    ceiling_reserve - 10.0, 4
                ),
            },
        },
        "verdict": {
            "concurrent_live_ready": False,
            "capacity_gate": "soft",
            "btc_soft_reserve_usd_at_77k": round(soft_reserve_ref, 4),
            "eth_live_capacity_usd_at_500_soft_gate": soft_500[
                "eth_capacity_usd_before_soft"
            ],
            "eth_proposal_at_500": eth_proposal_500,
            "reason": (
                "Soft-tier model frees ETH room at $500 on paper, but SHARED_RISK "
                "stays default OFF, BTC LIVE stays on ~$100 until soak is stable, "
                "and ETH LIVE remains blocked by evidence plus missing atomic wiring."
            ),
            "funding_gate": "soak_$100_before_funding_$500",
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"path": str(OUT), "all_pass": output["all_pass"]}, sort_keys=True))
    return output


if __name__ == "__main__":
    main()
