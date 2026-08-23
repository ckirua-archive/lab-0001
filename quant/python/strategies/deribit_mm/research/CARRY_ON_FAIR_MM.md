# Carry on fair-mid + toxicity

**Run:** 2026-08-21 16:39 UTC

**LIVE untouched.** Paper/research only. Thin-carry PASS does **not** transfer automatically.

## Stack

- Mid: `fair_full` (micro + Binance blend α=0.5 + Cartea μ̂ ± inv skew)
- Toxicity: `DERIBIT_MM_TOXICITY=1` widen/pause on recent prints
- Base MM: join_as + Cartea MO-α + XS/RO + Cont-φ
- Carry overlay: target Δ* from DVOL−RV30d score; RV24 regime gate (paper convention)

## PASS rule

- `carry_on_fair_tox` markout-adj ≥ `fair_tox` (same stack, carry off)
- **and** ≥ thin-carry `xs_cont_phi` reference − 0.05
- Fade-sign control must not dominate (optional arm)

## Sim freeze

- Window 4.0h holdout frac=0.5
- Equity=0.05 BTC; fee floor slack ON; maker fees on equity
- Data: books=35477 trades=9115 2026-08-11 07:00:19.400000+00:00 → 2026-08-11 09:00:20.200000+00:00
- Carry panel: source=public score=rv30d gate=rv24 n_in_window=120 premium_last=7.537239862420105 gate_premium_last=13.682475702677603
- Thin `xs_cont_phi` ref adj: -1.4866876980853785

## Verdict table

| arm | verdict | equity | markout-adj | fills | fees | max\|net\| | max\|err\| | tib | notes |
|-----|---------|-------:|------------:|------:|-----:|----------:|----------:|----:|-------|
| `fair_tox` | **REFERENCE** | -0.5583 | -1.3159 | 393 | 0.6324 | 0.00605475 | 0.00605475 | 1.000 | fair_full+tox baseline (carry off) |
| `carry_on_fair_tox` | **PASS** | -0.0121 | -0.5725 | 291 | 0.4760 | 0.00127328 | 0.00608976 | 1.000 | adj=-0.5725 ≥ fair_tox=-1.3159 and ≥ xs_cont_phi_ref=-1.4867−0.05 |

### Current: `carry_on_fair_tox` = **PASS** — adj=-0.5725 ≥ fair_tox=-1.3159 and ≥ xs_cont_phi_ref=-1.4867−0.05

- `fair_tox` adj=-1.3159 (equity=-0.5583)

## Honesty

- Absolute MM equity on this stack is the fair/AS story; carry is an inventory overlay.
- A PASS on thin join_as+XS carry is **not** a claim of absolute alpha here.
- LIVE stays FAIR_MID=0 / TOXICITY=0 / CARRY off until soak + promote rules clear.

## Artifacts

- JSON: `research/out/carry_on_fair_mm_summary.json`
- Equity PNG: `research/out/carry_on_fair_mm_equity.png`
- Runner: `research/run_carry_target_mm_sim.py --carry-on-fair`

