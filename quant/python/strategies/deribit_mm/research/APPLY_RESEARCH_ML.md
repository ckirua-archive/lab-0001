# Apply Deribit MM research → system (ML / regression path)

**Date:** 2026-08-21
**LIVE unchanged by this note.** Evidence from existing research md/json only.

## Folder inventory verdict (applied vs idle)

| Topic | Verdict (evidence) | Code | Engine/runner wire | Paper unit | LIVE | Gap |
|-------|-------------------|------|--------------------|------------|------|-----|
| AS × layers | **PASS** (`AS_MULTILEVEL_SIM.md`) | `inventory`/`ladder`/`engine` | Yes | LIVE **`join_as`** width + AS skew (`DERIBIT_JOIN_AS.md`); was `as`/`L3` | **ON** | inv_TW WARN |
| Discrete hedge Sepp/Carr | **PASS** (`DISCRETE_HEDGE_SIM.md`) | `discrete_hedge.py` | Runner soft-PT when flag | **`deribit-mm-paper-discrete-hedge` ON** | OFF | soak evidence; no ML gate yet |
| Cartea MO-α | Equity **best** markout-adj (`AS_FEATURES_EQUITY_SIM.md`); no formal promote PASS in `CARTEA_ALPHA.md` | `mo_alpha.py` | Engine + **tape bus → runner `recent_prints`** (`DISTRIBUTED_STACK.md`) | **`paper-cartea` ON** + `deribit-mm-tape` | OFF (`live-no-mo-alpha`) | **paper soak wired** (LIVE still off) |
| Toxicity AR | Stolen; equity improves vs baseline, worse than Cartea/blend | `toxicity.py` | Engine + tape `recent_window` when flag | **paper-toxicity scaffold** (markout still blocked) | OFF | markout logger + calibrate |
| RV widen | Equity **worse** than baseline | `vol_widen.py` | **Not in engine** (helpers only) | none | OFF | do not promote; optional shadow log |
| Binance fair α=0.5 + B1 skew | **B1 PASS** (`BINANCE_B1_SIM.md`; best skew=0.05) | `basis_features`/`sim_fair_mid` | Engine if flag+kwargs; **tape bus Binance mid wired** | **paper-basis enabled** (skew=0.05) | OFF | paper soak active; LIVE off |
| Fair mid green line (micro+BN+Cartea) | **CONDITIONAL** best adj (`FAIR_MID_TRADE_MODEL.md`; `fair_full_ema` +1.09 vs mid −1.45; fills≈half) / **PASS** `cartea_mu` | `fair_mid.py` | Sim only; default OFF | none | OFF | paper soak fair_full* next; don’t touch LIVE join_as |
| OB1b placement | **FAIL** (`OB1b_RESULTS.md`) | `ladder.place_ob_ladder` | sim only | none | OFF | idle |
| Naked POC / HVN | **Not useful** for quotes (`NAKED_POC_HVN.md`) | `naked_poc.py` | not in engine | none | OFF | shadow diagnostic only |
| Layer step 2.0 vs 1.0 | prefer **1.0** (2.0 FAIL) | sim | LIVE uses AS layers | — | — | done |
| Portfolio soft/hard | applied ops | `portfolio.py` | LIVE | — | ON | baseline thrash path |
| CH / Grafana | ops | `clickhouse.py` | fills/snapshots/HB | — | ON | `quote_snapshots` API exists, **runner does not emit**; no feature/markout table |
| AR delta-hedge steals | Sepp/Carr mapped; jump-RV bands still suggested | `DELTA_HEDGING_AR_STEAL.md` | paper discrete | paper | OFF | RV-adaptive bands unfinished |
| AR vol-forecast (`mm_information`) | tox + RV ideas stolen partially | toxicity/vol_widen | partial | — | — | ridge/GBM gate, depth features unused |

**Nothing else beyond discrete_hedge?** Yes — several modules sit idle or half-wired: toxicity, RV widen, basis blend, OB1b (FAIL), naked POC (reject), Cartea paper soak now has a public-trade tape bus (LIVE still off).

## Recommended ML / regression architecture

Keep decisions as **small calibrated models behind env flags**, not a monolithic net.

### 1. Features to log (supervised)

From runner + CH (extend `deribit_mm` ops DB; do not pollute `deribit_btc`):

| Source | Features |
|--------|----------|
| MD / BBO | mid, microprice, spread_bps, imbalance |
| Tape | signed aggressor counts/flow, ret_1 / ret_3, intensity |
| Toxicity / Cartea / RV | `pred`, `gate`, `α_t`, `risk_z`, `rv_bps`, decisions |
| Inventory | net Δ, soft/hard/tolerate, zone, hedge_urgency, soft_pt_intensity |
| Basis (when feed exists) | basis_bps, ewma_basis, fair_mid α |
| Actions | quote half-spread, one-side pause, soft-PT, hard flatten |
| Outcomes (join later) | fill yn, 1s/5s/30s markout, fee, flatten event |

Today: `fills` + `account_snapshots` exist; `quote_snapshots` schema ready but unused; **`fills_markouts` logger shipped**.

### 2. Targets (MM-native)

1. **Adverse fill** — maker fill → markout_bps < −fee threshold  
2. **Widen / pause** — P(toxic side | features) → logistic gate (replace fixed tox weights)  
3. **Soft-PT vs hard flatten** — already SHAP-ranked in discrete-hedge sim; calibrate intensity / cooldown  
4. **Quote aggressiveness** — half-spread offset / size_mult given risk_z + tox pred  
5. **Fill probability** (optional) — for OB placement only after a PASS sim

### 3. Model ladder (simple → ML)

1. **Rolling / EWMA OLS** — recalibrate Cartea `η±`, `κ` on aggressor→short-horizon mid move  
2. **Logistic / ridge** — toxic-side / adverse-fill (AR compact features already in `toxicity.py`)  
3. **Isotonic / Platt** — map score → widen_bps / no_trade threshold  
4. **Tree / GBM** — discrete-hedge zone / soft-PT gate (notebook already has Gini+SHAP)  
5. **Online EWMA risk_z** — RV widen only if re-gated (current equity arm failed)

**Do not:** SHAP-only without deploy path; offline GBM with no paper dual unit; LIVE flip from one notebook window; train on endpoint equity without fill markouts.

### 4. Integration points

| File | Role |
|------|------|
| `runner.py` | Pulls `recent_prints` from **tape bus** when `DERIBIT_MM_TAPE_URL` set; optional Binance BBO later |
| `tape/` + `deribit-mm-tape.service` | Public trades WS → PrintBuffer → Unix JSON-RPC (separable from strategy) |
| `strategy/engine.py` | Hooks tox + mo_alpha; trade_id dedupe; add `RvWidenTracker` beside tox if re-gated |
| `strategy/toxicity.py` / `mo_alpha.py` / `vol_widen.py` / `basis_features.py` / `discrete_hedge.py` | Pure decision modules; keep default OFF |
| `clickhouse.py` | Feature + markout tables; enable `insert_quotes` |
| `deploy/deribit-mm-paper-*.service` | Kraken-style dual units (already Cartea + discrete-hedge) |



## MM Papers steals (2026-08-20 sim)

Evidence from `research/MM_PAPERS_STEALS_SIM.md` / `run_mm_papers_steals_sim.py` (LIVE unchanged):

| Steal | Code | Env (default OFF) | Verdict | Paper unit? |
|-------|------|-------------------|---------|-------------|
| ρ side-filter | `book_imbalance.py` | `DERIBIT_MM_RHO_FILTER` | FAIL | No |
| Volume clock | `volume_clock.py` | `DERIBIT_MM_VOLUME_CLOCK` | FAIL (both arms) | No |
| Inventory withdraw | `inventory_withdraw.py` | `DERIBIT_MM_INVENTORY_WITHDRAW` | **PASS** | **Yes — folded into `paper-xs-delta`** |
| tox + OFI | `ofi_features.py` | `DERIBIT_MM_OFI` | FAIL (fills) | No (re-tune first) |
| Fodra / Risk-Alerts | — | — | SKIP (dup / RV risk) | No |

**Cross-sectional delta hedge (2026-08-21):** compose Cartea + inv_withdraw + portfolio RO close-side + join_as. Code `xs_delta_hedge.py` / `antifarm.py`; flag `DERIBIT_MM_XS_DELTA_HEDGE` (default OFF for LIVE). Paper dual unit `deribit-mm-paper-xs-delta`. Sim: `XS_DELTA_HEDGE.md` — **CONDITIONAL** vs cartea-only (better max\|net\|, adj behind fat AS+Cartea on this window).

**Ordered next experiments** (insert before older list):

0. **Paper soak inventory_withdraw** — **SHIPPED inside `paper-xs-delta`** (with Cartea + XS). Hypothesis: soft adverse-side cancel cuts max\|net\| and markout-adj vs baseline without raising fuse. Promote only after multi-day paper vs `paper-cartea`.
0b. **Paper soak XS delta hedge** — dual unit vs `paper-cartea`; gate: max\|net\| ↓, adj ≥ cartea − slack, fuse not worse. See `XS_DELTA_HEDGE.md` / bake-off pointer.
## Ordered next experiments (paper-first; do not touch LIVE)

1. **Unblock Cartea soak (wiring, not ML)** — **SHIPPED (paper)**  
   - Hypothesis: paper MO_ALPHA is inert without aggressor tape.  
   - Gate: journal shows `tape bus attached` + `mo_alpha name=… alpha=… n_new_prints=…`.  
   - Unit: `deribit-mm-tape` + `deribit-mm-paper-cartea` (`DISTRIBUTED_STACK.md`).  
   - Promote: multi-day dry PnL/markout vs LIVE shadow baseline; then consider LIVE.

2. **Feature + markout logger**  
   - Path shipped (`fills_markouts`); accumulate rows then calibrate.  
   - Gate: schema + ≥1 day of paper rows with non-null 5s markout join.  
   - Unit: any paper unit.  
   - Promote: N/A (infra).

3. **Calibrated toxicity logistic (replace fixed weights)**  
   - Hypothesis: ridge/logistic on `ret_1,count_imbalance,flow` beats fixed AR weights on adverse-fill rate.  
   - Sim gate: holdout adverse-fill ↓, fills ≥0.7× baseline, fuse unchanged (`AS_FEATURES` style).  
   - Paper: `deribit-mm-paper-toxicity` scaffolded; keep disabled until markout volume + calibrate.  
   - Promote: soak ≥ paper Cartea on markout-adj + participation.

4. **Cartea η/κ rolling OLS**  
   - Hypothesis: venue-calibrated α beats default η=1,κ=1.  
   - Sim: multi-window vs fixed defaults (require ≥2/3 windows).  
   - Paper: same Cartea unit with calibrated env.  
   - Promote: beats fixed-α paper soak.

5. **Binance basis B1 (skew) after tape+fair feed**  
   - Hypothesis: α=0.5 + small EWMA skew recovers fills vs blend-only.  
   - Sim gate: per `BINANCE_BASIS_HVN_FEATURES.md` B1 vs A1.  
   - Paper: `deribit-mm-paper-basis` enabled (skew=0.05) with tape Binance mid.  
   - Promote: soak then LIVE fair-mid — **not** before feed exists.

**Parked:** RV widen (equity FAIL), OB1b (FAIL), naked POC quotes (reject), SHAP-only discrete hedge without paper soak completion.

## Key paths

- Research: `/home/dev/dev/lab/deribit/research/`  
- Notebooks: `/home/dev/dev/lab/deribit/notebooks/`  
- Strategy: `/home/dev/dev/lab/quant/python/strategies/deribit_mm/`  
- Deploy: `/home/dev/dev/lab/deribit/deploy/`  
- AR sources: `/home/dev/auto-research/lab/vol-forecast/experiments/`, `/home/dev/auto-research/papers/delta-hedging/`, `/home/dev/auto-research/papers/MM Papers/`
