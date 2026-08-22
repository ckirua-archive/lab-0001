# Hedge-MM literature steal map (Phase A)

**Date:** 2026-08-21  
**Corpora:** `auto-research/papers/MM Papers`, `auto-research/papers/vol-forecast`, `rnd/agent-mega-papers/.../01-core-markets`  
**Deduped against:** AR_MM_PAPERS_STEAL, MM_PAPERS_STEALS_SIM, bake-off FAILs, XS CONDITIONAL

## Ranked ≤6 (implementable quote knobs)

| # | Candidate | Paper path | Mechanism | Beat cartea+xs? | Sim | Kill |
|--:|-----------|------------|-----------|-----------------|-----|------|
| 1 | Cont φ soft size | `01-core-markets/market-making-microstructure/17-short-term-price-prediction-order-events.ipynb` | φ=qb/(qb+qa) → soft size | orthogonal to ρ FAIL | **PASS vs XS** | fill crush |
| 2 | Queue-ahead join-next | `.../14-fill-probabilities-lob.ipynb` + `QUOTE_PLACEMENT_OB` §D | whale touch → join next | queue position | CONDITIONAL | thrash |
| 3 | Impact β | `.../market-making/27-time-varying-trade-information-content.ipynb` | Kyle β → widen/soften | ≠ tox/Cartea | CONDITIONAL | RV rebrand |
| 4 | Skew damp (price-reading) | `.../adverse-selection-price-reading-2508.20225.ipynb` | damp inv-adding on adverse EWMA | ≠ ρ | **FAIL** | no lift |
| 5 | Jump-share gate | `vol-forecast/Stochastic_Vol_Drift_Jumps.ipynb` | RJ gate ≠ RV level | XS fuse help | deferred | =RV |
| 6 | Latency cancel | `.../13-optimal-market-making-latency.ipynb` | stale quote kill | 1-tick edge | deferred | spam |

## Explicit skips

MM Papers Cartea/Guéant/AS dups · Options/RL MM · HAR/KRR width · ρ/volume-clock/tox_ofi hard/RV/OB1b/stink FAILs.

## Follow-through

See `HEDGE_MM_OVERLAY_BAKEOFF.md` for fee-ON holdout results + paper unit.
