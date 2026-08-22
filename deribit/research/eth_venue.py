"""ETH Deribit venue constants for research sims (fair_tox bakeoff).

Research / sim only — do not wire into LIVE deribit-mm / preflight.
ClickHouse: ``deribit_eth`` (native driver + ~/.env). Binance fair mid: ETHUSDT.
"""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# Venue / CH / index
# ---------------------------------------------------------------------------
CURRENCY = "ETH"
DATABASE = "deribit_eth"
INDEX_NAME = "eth_usd"
BINANCE_SYMBOL = "ETHUSDT"

# Instrument set mirrors current live BTC book shape (7 names).
INSTRUMENT_NAMES: tuple[str, ...] = (
    "ETH-PERPETUAL",
    "ETH-11SEP26",
    "ETH-25SEP26",
    "ETH-30OCT26",
    "ETH-25DEC26",
    "ETH-26MAR27",
    "ETH-25JUN27",
)
INSTRUMENTS: list[tuple[str, str]] = [
    (f"future:{n}", n) for n in INSTRUMENT_NAMES
]
VOL_SPOT_NAME = "ETH-PERPETUAL"

# Deribit ETH linear futures: amount is USD, stepped by contract_size.
MIN_ORDER_USD = 1.0
CONTRACT_SIZE = 1.0
TICK_SIZE_PERP = 0.05
TICK_SIZE_DATED = 0.25

# ~$70 BTC sleeve notionals → ETH coin equity at a round reference spot.
EQUITY_USD = 70.0
REF_ETH_USD = 2400.0
AS_EQUITY = EQUITY_USD / REF_ETH_USD  # ≈ 0.02917 ETH

# Soft/hard inventory bands: same fracs as BTC sims, applied in ETH Δ.
AS_HARD_FRAC_OF_EQUITY = 0.35
AS_SOFT_FRAC_OF_HARD = 0.6

# Engine pct_lim (matches deribit_mm defaults) for size-feasibility note.
PCT_LIM_LONG = 0.50  # 50%


def tick_size_for(instrument_name: str) -> float:
    """Perp tick 0.05; dated futures 0.25."""
    name = str(instrument_name)
    if name.endswith("-PERPETUAL") or name == VOL_SPOT_NAME:
        return float(TICK_SIZE_PERP)
    return float(TICK_SIZE_DATED)


def soft_hard_bands_eth(
    equity_eth: float | None = None,
) -> tuple[float, float]:
    """Return (soft, hard) inventory bands in ETH Δ."""
    eq = float(AS_EQUITY if equity_eth is None else equity_eth)
    hard = max(1e-9, eq * float(AS_HARD_FRAC_OF_EQUITY))
    soft = hard * float(AS_SOFT_FRAC_OF_HARD)
    return soft, hard


def size_feasibility(
    *,
    equity_usd: float = EQUITY_USD,
    n_names: int | None = None,
    pct_lim_long: float = PCT_LIM_LONG,
    min_order_usd: float = MIN_ORDER_USD,
    eth_usd: float = REF_ETH_USD,
) -> dict[str, Any]:
    """Document why ETH sizing works at ~$70 with $1 lots (vs BTC $10 lots).

    Per-name long capacity (USD) ≈ equity_usd * pct_lim_long / n_names.
    At $70 / 50% / 7 names → ~$5 ≫ $1 min lot.
    """
    n = int(n_names if n_names is not None else len(INSTRUMENT_NAMES))
    n = max(1, n)
    per_name_usd = float(equity_usd) * float(pct_lim_long) / float(n)
    equity_eth = float(equity_usd) / max(1e-12, float(eth_usd))
    soft, hard = soft_hard_bands_eth(equity_eth)
    ok = per_name_usd + 1e-12 >= float(min_order_usd)
    return {
        "equity_usd": float(equity_usd),
        "eth_usd_ref": float(eth_usd),
        "equity_eth": equity_eth,
        "n_names": n,
        "pct_lim_long": float(pct_lim_long),
        "min_order_usd": float(min_order_usd),
        "contract_size": float(CONTRACT_SIZE),
        "per_name_long_capacity_usd": per_name_usd,
        "feasible": ok,
        "soft_band_eth": soft,
        "hard_band_eth": hard,
        "note": (
            f"${equity_usd:g} equity × {pct_lim_long:.0%} / {n} names "
            f"→ ~${per_name_usd:.2f}/name long capacity vs ${min_order_usd:g} min lot"
            + (" (≫ min; ETH sizing OK)" if ok else " (INFEASIBLE vs min lot)")
        ),
    }


def size_feasibility_note(**kwargs: Any) -> str:
    return str(size_feasibility(**kwargs)["note"])
