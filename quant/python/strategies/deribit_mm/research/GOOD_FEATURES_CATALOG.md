# Good features catalog (Deribit + Kraken)

**Date:** 2026-08-21  
**LIVE / overnight paper soaks not changed by this note.**  
Evidence from `*SIM*.md`, `APPLY_RESEARCH_ML.md`, `MM_PAPERS_STEALS_SIM.md`, Kraken equity/width notes.

Verdict key: **PASS** = cleared sim gate · **CONDITIONAL** = beats baseline but loses to better arm / data gap · **soaking** = paper unit running · **FAIL park** = do not reopen without new evidence.

## Master table

| Feature / arm | Venue | Verdict | Evidence (adj PnL or key metric) | Status | Next action |
|---------------|-------|---------|----------------------------------|--------|-------------|
| AS × layers (L3, κ=5000, γ=1, T=7d) | Deribit | **PASS** | Holdout adj **+0.065** vs legacy L1 **−0.077**; fuse 0 (`AS_MULTILEVEL_SIM.md`) | **LIVE ON** (`join_as` width + AS skew; was `QUOTE_MODEL=as`) | Watch inv_TW WARN; no further layer raise |
| Deribit join_as width | Deribit | **LIVE applied** | Half ≥ fee floor (~2.5 bps) + book join; AS skew only (`DERIBIT_JOIN_AS.md`) | **LIVE ON** (`QUOTE_MODEL=join_as`, γ=0.1) | Rollback `QUOTE_MODEL=as`; don’t bump γ |
| Discrete hedge Sepp/Carr + soft-PT | Deribit | **PASS** | Hard flattens 2 vs thrash 10; fee↓; multi-window 3/3 (`DISCRETE_HEDGE_SIM.md`) | **Paper soak ON** (`deribit-mm-paper-discrete-hedge`); LIVE OFF | Collect soak markout; no ML gate yet |
| Cartea MO-α (fixed η/κ) | Deribit | **PASS-ish / best equity** | Equity sim adj **+0.142** (best arm); fills 519 (`AS_FEATURES_EQUITY_SIM.md`) | **Paper soak ON** (`paper-cartea` + tape); LIVE OFF | Multi-day dry PnL / markout vs shadow baseline |
| Cartea η/κ rolling OLS | Deribit | **FAIL park** | Adj **−1.378** vs fixed **+0.142**; multi-window fail (`CARTEA_ETA_KAPPA_OLS.md`) | Code OFF (`MO_ALPHA_OLS=0`) | Keep parked; do not reopen |
| Binance fair α=0.5 (A1) | Deribit | **CONDITIONAL** | Better adj than A0 but fills ≈−85% vs A0 on earlier windows | Feed wired; subsumed by B1 paper | Prefer B1@0.05 |
| Basis B1 skew @0.05 | Deribit | **PASS** | Adj **−0.147** vs A1 **−1.831**; fills 819 ≥0.7×A1 (`BINANCE_B1_SIM.md`) | **Paper soak ON** (`paper-basis`, skew=0.05); LIVE OFF | Soak then consider LIVE fair mid |
| Basis B1 skew @0.1 | Deribit | **PASS** (2nd) | Adj **−0.212**; fills OK vs A1 | Research only | Prefer 0.05 |
| Fair mid trade model (micro+BN+Cartea±inv) | Deribit | **CONDITIONAL** (best adj) / **PASS** (`cartea_mu`,`microprice`) | 4h adj `fair_full_ema` **+1.092** vs mid **−1.449**; fills 243≪477; 8h same pattern (`FAIR_MID_TRADE_MODEL.md`) | Code OFF (`FAIR_MID=0`); sim+notebook | Paper soak fair_full* before LIVE; join_as width unchanged |
| Toxicity AR (fixed weights) | Deribit | **CONDITIONAL** | Adj **−0.845** > baseline **−1.371**, worse than Cartea/B1 | Paper scaffold / soak health; markout still thin | Calibrate logistic; promote only if ≥ Cartea |
| RV widen | Deribit | **FAIL park** | Adj **−1.521** < baseline (`AS_FEATURES_EQUITY_SIM.md`) | Code OFF; not in engine | Do not promote |
| OB1b depth placement | Deribit | **FAIL park** | Placement notches failed gate (`OB1b_RESULTS.md`) | Idle | Keep parked |
| Naked POC / HVN | Deribit | **FAIL park** | Not useful for quotes (`NAKED_POC_HVN.md`) | Shadow diagnostic only | Keep parked |
| Layer step 2.0 vs 1.0 | Deribit | **FAIL** (prefer 1.0) | 2.0 FAIL on layer-step sweep | LIVE uses 1.0 | Done |
| ρ side-filter | Deribit | **FAIL park** | Adj **−1.373** ≈ baseline; fills 218 (`MM_PAPERS_STEALS_SIM.md`) | Code OFF (`RHO_FILTER=0`) | Research only |
| Volume-clock Cartea | Deribit | **FAIL park** | Adj **−1.326** < cartea twin **+0.142** | Code OFF | Park |
| Volume-clock tox | Deribit | **FAIL park** | Adj **−1.286** < tox twin on gate | Code OFF | Park |
| Inventory withdraw | Deribit | **PASS** | Adj **−0.674** > baseline **−1.371**; max\|net\| **0.00580** < **0.01065**; fills 461 | Code OFF; **paper unit next** | Stand up `deribit-mm-paper-inv-withdraw` only |
| tox + OFI | Deribit | **FAIL park** | Adj **−0.251** > tox but fills **69** crushed | Code OFF | Soften OFI pause; re-sim first |
| Portfolio soft/hard bands | Deribit | baseline ops | LIVE thrash path | **LIVE ON** | Discrete-hedge paper aims to soften |
| Fill markout logger | Deribit | ops ship | `fills_markouts` path | Available | Accumulate rows for tox calibrate |
| Kraken tighter fee-floor (sim) | Kraken | **PASS (directional)** | Adj **0.0149** vs baseline **0.0129**; fills **12 vs 3** (`KRAKEN_FEATURES_EQUITY_SIM.md`) | Superseded by join_as LIVE | Historical evidence for width cut |
| Kraken width → join_as | Kraken | **LIVE applied** | Half ~3.1 bps (fee floor + join) vs prior ~10 bps flat (`KRAKEN_AS_QUOTE_MODEL.md`) | **LIVE ON** (`QUOTE_MODEL=join_as`) | Optional paper A/B; don’t fight sibling drop-ins |
| Kraken Cartea / tox / RV / basis | Kraken | **neutral / blocked** | Identical to baseline at 10 bps width; Binance CH stale (`bn=0`) | Not wired in kraken runner | Re-eval after width/join settles + fresh BN tape |
| Kraken discrete soft_frac=0.4 | Kraken | neutral | Same adj/fills as baseline on short PF window | Soft bands already in engine | No promote from that window |

| Cont φ soft size (XS overlay) | Deribit | **PASS** vs XS / loses to cartea | adj **-1.355** vs XS **-1.893**; fills 437 (`HEDGE_MM_OVERLAY_BAKEOFF.md`) | **Paper soak ON** (`paper-xs-cont-phi`) | Dual soak; no LIVE |
| Queue-ahead / impact β overlays | Deribit | **CONDITIONAL** | tiny lift vs XS | Research only | Park |
| Price-reading skew damp | Deribit | **FAIL park** | no lift vs XS | Code OFF | Park |

## Paste-ready short list (good / active)

- **Deribit LIVE:** join_as fee/book half + AS reservation skew (L3).
- **Deribit paper soaking:** discrete hedge · Cartea fixed MO-α · basis B1@0.05 · XS Δ · XS+Cont-φ.
- **Deribit sim PASS → paper next:** inventory withdraw.
- **Deribit equity best (research):** Cartea fixed (adj +0.142).
- **Deribit CONDITIONAL keep:** toxicity (beats baseline, loses to Cartea/B1).
- **Kraken LIVE:** join_as fee-floor + light AS skew (width fix).
- **Parked FAIL:** RV widen · OB1b · naked POC · Cartea OLS · ρ · volume-clock · tox_ofi (until retuned).

## Evidence pointers

| Doc | Path |
|-----|------|
| AS multilayers | `AS_MULTILEVEL_SIM.md` |
| AS feature equity | `AS_FEATURES_EQUITY_SIM.md` / `as_strategy_features_equity_summary.png` |
| Discrete hedge | `DISCRETE_HEDGE_SIM.md` |
| Binance B1 | `BINANCE_B1_SIM.md` |
| MM Papers steals | `MM_PAPERS_STEALS_SIM.md` / `mm_papers_steals_summary.png` |
| Cartea OLS | `CARTEA_ETA_KAPPA_OLS.md` |
| Apply / ML backlog | `APPLY_RESEARCH_ML.md` |
| Kraken equity | `../../quant/python/strategies/kraken_mm/research/KRAKEN_FEATURES_EQUITY_SIM.md` |
| Kraken join_as | `../../quant/python/strategies/kraken_mm/research/KRAKEN_AS_QUOTE_MODEL.md` |
| Deribit join_as | `DERIBIT_JOIN_AS.md` / `DERIBIT_WIDTH_FILLS.md` |

## Honesty notes

- Steals / AS feature equity sims use **real** `MarketMakerEngine` + CH tape + markout-adj — not toy smoke.
- Kraken feature ranking used a **short public REST** window with micro clips; ranking is directional.
- Kraken basis arm was **data-blocked** (stale Binance CH) — not faked.
- ρ / OFI arms require BBO sizes; on this Deribit window coverage was 100% so they ran full engine (and still FAILed gates).
