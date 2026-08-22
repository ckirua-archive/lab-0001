# Hedge-MM overlay bake-off (Deribit)

**Run:** 2026-08-21 15:24 UTC

**LIVE untouched.** Paper: `deribit-mm-paper-xs-cont-phi` only (Cont-φ). No LIVE flip.

## Stack

Overlays on `join_as` + `cartea_fixed` MO-α + `xs_delta_hedge` + `inventory_withdraw`.
Fee-ON equity + markout-adj; same 4h holdout as XS / strat bake-offs.

## Phase A literature shortlist (≤6, deduped)

| # | idea | source | mechanism | why vs cartea+xs | kill | sim |
|--:|------|--------|-----------|------------------|------|-----|
| 1 | Cont φ soft size | mega `17-short-term-price-prediction-order-events` | size↓ on side depleted first; never ρ hard-pause | ρ FAIL crushed fills; continuous φ keeps participation | fill crush or =ρ | **PASS vs XS** |
| 2 | Queue-ahead join-next | mega `14-fill-probabilities-lob` + `QUOTE_PLACEMENT_OB` §D | whale touch → join next tick | join_as last-in-queue | thrash / adj↓ | **CONDITIONAL** (tiny) |
| 3 | Impact β widen | mega `27-time-varying-trade-information-content` | Kyle β spike → +bps + soften | ≠ fixed tox / Cartea α | RV-rebrand / fills↓ | **CONDITIONAL** (tiny) |
| 4 | Price-reading skew damp | mega `adverse-selection-price-reading-2508.20225` | damp inv-adding size on adverse markout EWMA | ≠ ρ pause | no lift | **FAIL** |
| 5 | Jump-share gate | vol-forecast `Stochastic_Vol_Drift_Jumps` | RJ=max(RV−BPV,0) soften — not RV level widen | RV_WIDEN FAIL was level | trigger≈RV | deferred (1d cut) |
| 6 | Latency cancel urgency | mega `13-optimal-market-making-latency` | mid velocity × Δτ → cancel stale | stale on 1-tick books | cancel spam | deferred |

Skipped as dup/FAIL: Cartea/Guéant/AS, ρ pause, volume-clock, tox_ofi hard, RV widen, OB1b, stink, fat AS, HAR width.

## Data

- ClickHouse deribit_btc (3 names, last 4h, BBO sizes); window `2026-08-11 05:00 → 09:00` UTC
- Holdout books=35,477 trades=9,115; size coverage=100%

## Freeze

- Equity=0.05 BTC, join γ=0.1, cartea γ=1.0, κ=5000, T=7d, fee floor slack ON, maker fees ON

## Verdict table (holdout) — ruthless

| arm | verdict | equity | markout-adj | fills | fees | max\|net\| | notes |
|-----|---------|-------:|------------:|------:|-----:|----------:|-------|
| `cartea_fixed` | **REFERENCE** | 0.1848 | **-0.9477** | 400 | 0.9855 | 0.009545 | bake-off winner; still best adj |
| `xs_delta_hedge` | **CONDITIONAL** | -0.6840 | -1.8925 | 458 | 1.1265 | 0.007202 | better \|net\| than cartea; adj behind |
| `xs_cont_phi` | **PASS** | -0.5363 | **-1.3547** | 437 | 0.6914 | **0.006119** | +0.54 adj vs XS; fills 95%; best overlay |
| `xs_queue_ahead` | **CONDITIONAL** | -0.5906 | -1.8008 | 427 | 1.0560 | 0.006105 | +0.09 vs XS — vibes, not promote |
| `xs_impact_beta` | **CONDITIONAL** | -0.7045 | -1.8332 | 417 | 1.0305 | 0.006729 | +0.06 vs XS; fill drop — park |
| `xs_skew_damp` | **FAIL** | -0.6858 | -1.8968 | 458 | 1.1269 | 0.007137 | no lift |

**Honesty:** no overlay beats `cartea_fixed` alone on adj. Cont-φ is the only overlay that **materially** improves the XS hedge stack (adj + inventory). Thin lifts demoted from auto-PASS.

## Promote

| arm | action |
|-----|--------|
| `xs_cont_phi` | **Paper soak** dual vs `paper-xs-delta` + `paper-cartea` |
| others | no new paper units |

### Paper flags (`deribit-mm-paper-xs-cont-phi`)

```
DERIBIT_MM_QUOTE_MODEL=join_as
DERIBIT_MM_AS_GAMMA=0.1
DERIBIT_MM_MO_ALPHA=1
DERIBIT_MM_XS_DELTA_HEDGE=1
DERIBIT_MM_INVENTORY_WITHDRAW=1
DERIBIT_MM_CONT_PHI=1
DERIBIT_MM_LIVE_ORDERS=0
```

Engine/runner now pass gateway `bid_amount`/`ask_amount` into Cont-φ / queue-ahead when env on (default off).

## Artifacts

- JSON: `hedge_mm_overlay_bakeoff_summary.json`
- PNG: `hedge_mm_overlay_bakeoff_equity.png`
- Notebook: `notebooks/hedge_mm_overlay_bakeoff.ipynb`
- Module: `quant/.../deribit_mm/strategy/hedge_mm_overlays.py`
- Runner: `research/run_hedge_mm_overlay_bakeoff.py`
- Unit: `deploy/deribit-mm-paper-xs-cont-phi.service`

## Do not reopen

ρ hard-pause · RV widen · tox_ofi hard · stink · fat AS · slack=0 Kraken · skew_damp (this window)
