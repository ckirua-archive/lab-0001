# Cross-sectional delta hedge (Deribit)

**Run:** 2026-08-21 13:28 UTC

**LIVE untouched — research/sim + paper dual unit only.**

## Architecture

- Portfolio net Δ in BTC across perp + dated futures (`xs_delta_hedge.py`)
- Soft/hard bands + inventory_withdraw adverse-side cancel before hard fuse
- Prefer reduce-only closing-side quotes on names that shrink |net|
- Cartea fixed MO-α overlay (tape prints); paper only
- Quote placement: `join_as` fee-aware BBO join (never fat γ=1 drought; never mid-cut)
- Optional antifarm reverse-fill guard (`antifarm.py`)

## Sim freeze

- Window 4.0h holdout frac=0.5
- Equity=0.05 BTC; fee floor slack ON; maker fees on equity
- Data: books=35477 trades=9115 2026-08-11 07:00:19.400000+00:00 → 2026-08-11 09:00:20.200000+00:00

## Verdict table

| arm | verdict | equity | markout-adj | fills | fees | max\|net\| | notes |
|-----|---------|-------:|------------:|------:|-----:|----------:|-------|
| `baseline_as_l3` | **REFERENCE** | -0.8403 | -2.1764 | 460 | 1.1520 | 0.0108099 | AS L3 γ=1 research freeze |
| `cartea_fixed` | **PASS** | 0.1848 | -0.9477 | 400 | 0.9855 | 0.00954527 | adj -0.9477 > baseline -2.1764 |
| `xs_delta_hedge` | **CONDITIONAL** | -0.6840 | -1.8925 | 458 | 1.1265 | 0.00720222 | adj -1.8925 << cartea -0.9477 (beats baseline) |

## Sim verdict vs cartea-only

- **XS arm:** `CONDITIONAL` — adj -1.8925 << cartea -0.9477 (beats baseline)
- Cartea adj=-0.9477 fills=400; XS adj=-1.8925 fills=458

## Paper unit

- `deribit-mm-paper-xs-delta` — LIVE_ORDERS=0, MO_ALPHA=1, XS_DELTA_HEDGE=1, INVENTORY_WITHDRAW=1, QUOTE_MODEL=join_as, ANTIFARM=1; mutate gate dry_run
- Dual soak vs existing `deribit-mm-paper-cartea` (do not fight that unit)

## Key paths

- `quant/python/strategies/deribit_mm/strategy/xs_delta_hedge.py`
- `quant/python/strategies/deribit_mm/strategy/antifarm.py`
- `quant/python/strategies/deribit_mm/strategy/engine.py` (XS + join BBO wire)
- `deribit/deploy/deribit-mm-paper-xs-delta.service`
- `deribit/research/run_xs_delta_hedge_sim.py`

## Bake-off pointer

- Prior winner `cartea_fixed` + PASS `inventory_withdraw`: see `DERIBIT_STRAT_BAKEOFF.md`
- This XS arm composes both with portfolio RO close-side selection

