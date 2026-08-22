# auto-research `papers/MM Papers` → Deribit BTC futures MM steals

**Date:** 2026-08-21  
**Scope:** Resting futures MM (Deribit primary; Kraken ~10 bps half secondary).  
**LIVE:** unchanged. Research triage only.

## Verdict

**Yes — a few concrete steals.** Folder is large (~59 PDF + ~54 notebooks) but most is AS theory already live, options MM, RL, execution/arb, or duplicates of Cartea / toxicity / discrete hedge / Binance basis. **Do not reopen** RV widen, OB1b placement, naked POC, or Cartea rolling OLS.

## Inventory (tree)

```
MM Papers/
├── (root) Cartea alpha, OB signals, Guéant arXiv, Hellström LOB, MLOFI, Risk Alerts, …
├── Market Making Papers/
│   ├── Guéant inventory, Aït-Sahalia HF MM, Ellersgaard hedge-tracking, StochCtrl slides
│   ├── ML MM & ALPHA MM/   (Fodra, OBP+SVM, Kanagal, sync Hawkes+DNN)
│   ├── Options MM/         (SKIP for futures)
│   └── RL MM/              (SKIP near-term)
└── HFT/
    ├── Volume clock, UHFT lead-lag, Cont VOI, queue-reactive sim, Aldridge
    ├── StrategiesGeneral/  (latency arb, ETF, hidden liq — SKIP)
    ├── NN&ML/              (Deep OFI, Dixon flip MM — MAYBE features only)
    ├── OnlineLearning/     (EW — MAYBE Kraken)
    └── Simulation/
```

Index = colocated Focus+Extract notebooks (Vision `trades`/`bookDepth` proxies). No separate HTML index inside this folder (parent `papers/index.html`).

---

## Per-artifact triage (resting MM only)

### Root — **steal / maybe / skip**

| Artifact | Tag | Why |
|----------|-----|-----|
| `Market_Making_with_Alpha_Signals` (+ PDF) | **skip (dup)** | Already stolen → `mo_alpha.py` / `CARTEA_ALPHA.md`; fixed PASS-ish equity; **OLS FAIL** parked |
| `Enhancing_Trading_Strategies_with_Order_Book_Signals` | **steal** | ρ volume-imbalance regimes → adverse-side pause (book, not tape) |
| `Open_LOB_Info_About_Short_Term_Movements` | **skip** | Best levels dominate short horizon — validates *not* chasing deep OB1b |
| `1105.3115` / Guéant `Dealing_with_the_Inventory_Risk` | **skip (dup)** | AS + inventory caps already LIVE |
| `Market_Impact_…_MLOFI` / `2012.12555` | **maybe** | Multi-band OFI feature for toxicity — **not** placement (OB1b FAIL) |
| `Reading_the_Signs…` / `White-Paper-Risk-Alerts` | **maybe** | Resilience+range regime pause (≠ RV widen z) |
| `The_Relation_…_Depth_and_Spread` | **skip** | Descriptive depth–spread; no quote rule |
| `A_Stochastic_Model_for_Order_Book_Dynamics` | **skip** | Cont–Stoikov LOB model; sim infra |
| `Limit_Order_Book_Models_and_Optimal_Trading` | **skip** | Optimal *trading*/execution, not resting MM |
| `Optimal_High_Frequency_Market_Making` | **skip** | Generic AS reprise |
| `Online_Algorithms_in_High_Frequency_Trading` | **maybe** | EW mean/var for Kraken passive widen — tiny |
| `Improving_Prediction_…_Custom_Loss` / `ssrn-3973086` | **skip** | Directional ML loss; not maker quote |
| `Reducing_Transaction_Costs…` | **skip** | Latency/TCA; not quote policy |
| `A_Song_of_Assets_and_Traders` / `Challenges…hft` / `gr5` / `HighFrequencyTrading.pdf` | **skip** | Survey / contest / misc |

### `Market Making Papers/`

| Artifact | Tag | Why |
|----------|-----|-----|
| `High_Frequency_Market_Making` (Aït-Sahalia) | **steal** | Inventory-threshold **quote withdraw** + signal-gated cancel (before hard Δ fuse) |
| `Optimal_Hedge_Tracking…` | **skip (dup)** | LO-near / MO-far Δ band ≈ discrete hedge **PASS** |
| `Stochastic_Control…` / PPTX | **skip** | Pedagogy slides |
| Fodra `…Inventory_Constraints` | **maybe** | AS with drift \(E[S(T)]\); overlaps Binance blend + B1 |
| Intelligent MM / Kanagal ML MM | **skip** | OBP+SVM/RF — heavy; toxicity path already owns side-filter |
| Sync order arrivals DNN | **skip** | Hawkes+κ sync fights Cartea **OLS FAIL** calibration rabbit-hole |
| **Options MM/** (all) | **skip** | Options pricing / option MM |
| **RL MM/** (all) | **skip** | DRL frameworks; revisit only if sim MDP needed later |

### `HFT/`

| Artifact | Tag | Why |
|----------|-----|-----|
| `The_Volume_Clock` | **steal** | Equal-volume windows for toxicity / Cartea α (helps **uncalibrated** tox) |
| `UHFT_Lead_Lag…` | **skip (dup)** | BTC leads ETH / venue lead — already Binance mid + **B1@0.05 PASS** |
| `Order_Imbalance_Based_Strategy` (VOI) | **maybe** | Cont VOI OLS — overlaps tox tape features |
| `Queue_Reactive_LOB` | **skip** | Fill/sim model, not LIVE quote |
| Deep OFI / Dixon flip MM | **maybe** | OF ≫ raw LOB for short α — feature only after BBO sizes |
| Latency arb / ETF / hidden liq / VIX scalper / Almgren | **skip** | Not resting maker |
| Aldridge book (dup PDFs) | **skip** | Encyclopedia |
| OnlineLearning EW | **maybe** | Kraken secondary |

---

## Ranked steals (0 = highest)

### 0. ρ regime side-filter (Cartea–Donnelly–Jaimungal)

- **Hypothesis:** Best-book volume imbalance \(\rho=(V^b-V^a)/(V^b+V^a)\) in buy-heavy / sell-heavy buckets (\(\pm 1/3\)) predicts next MO / mid revision → pause adverse resting side (or +2 bps widen).
- **Module:** `strategy/book_imbalance.py` (or tox feature `rho` + gate); needs BBO sizes (gateway has amounts; SHM mid-only today → paper/sim from ClickHouse books first).
- **Sim gate:** holdout markout-adj ≥ `baseline` and ≥ `toxicity` arm; fill participation ≥70% of baseline; inv_TW / fuse no worse than 1.2×; **vs** `cartea_fixed` report-only (do not require beat).
- **Conflicts:** **≠ OB1b FAIL** (that was depth-*placement* notches). Complements **uncalibrated toxicity** (book vs tape). Do not stack with Cartea OLS.

### 1. Volume-clock windows (Easley–LdP–O'Hara)

- **Hypothesis:** Chrono 3s tox / Cartea bins over-fire in bursts; equal-volume (or equal-print) bars stabilize \(\alpha_t\) / tox `pred` → better adverse-fill AUC at same participation.
- **Module:** optional clock in `toxicity.py` / `mo_alpha.py` (`WINDOW_MODE=volume`, `V_STAR` from ADV/N).
- **Sim gate:** same equity harness; tox or cartea_fixed with volume clock beats chrono twin on markout-adj **or** adverse-fill rate @ matched fills.
- **Conflicts:** Helps tox calibration path; **≠ RV_WIDEN FAIL** (no risk_z widen). Keep Cartea **fixed** η/κ.

### 2. Inventory-threshold quote withdraw (Aït-Sahalia)

- **Hypothesis:** Discrete \(q\) thresholds → cancel/withdraw adverse side (and optionally stand off L0) *before* hard Δ fuse; reduces toxic inventory growth without extra taker hedges.
- **Module:** thin policy beside soft/hard discrete hedge — `quote_withdraw_q` / layer mask; default **off**.
- **Sim gate:** max\|net\| ↓ and markout-adj ≥ discrete-hedge / baseline; fuse count not ↑; no fight with `DISCRETE_HEDGE_SIM` PASS bands (urgency stays hedge; this is quote-side).
- **Conflicts:** Overlaps soft-band “hedge-only side” spirit — steal only if withdraw is *stricter / earlier* than soft PT and measured separately.

### 3. Cont/Kolm order-flow feature → toxicity (not placement)

- **Hypothesis:** Signed OF / multi-band MLOFI beats print-only ridge for short adverse selection (paper: OF ≫ raw LOB).
- **Module:** add `ofi` / `mlofi_proxy` to tox feature vector; keep fixed weights or one offline ridge — no DL.
- **Sim gate:** tox+OF vs tox-only on markout-adj + calibrate blockers clear.
- **Conflicts:** **Park OB1b / notch placement.** Depth unused noted in `TOXICITY_PAPER_READY` — this is that backlog item, not a new placement arm.

### 4. Fodra drift reservation (formalize Binance \(E[S(T)]\))

- **Hypothesis:** AS indifference mid \(r = E[S(T)] - 2\eta q\) with \(E[S(T)]\) from Binance blend / basis EWMA matches B1 economics under one formula.
- **Module:** document-only or thin wrapper on existing `sim_fair_mid` + inventory skew — **no new LIVE flag**.
- **Sim gate:** only if distinct from B1@0.05; else **skip implementation**.
- **Conflicts:** Near-dup of **B1 PASS** + inventory skew. Prefer “map note” over code.

### 5. Risk-Alerts resilience pause (maybe / low)

- **Hypothesis:** Joint spike in short range + thin resilience (depth to move N bps) → both-side pause / widen — different mechanism than RV z-score widen.
- **Module:** regime flag from bookDepth bands + mid range; paper only.
- **Sim gate:** must beat `rv_widen` **and** baseline on markout-adj; if it collapses to RV proxy → **kill**.
- **Conflicts:** High risk of rebranding **RV_WIDEN FAIL**. Default parked unless clearly orthogonal.

---

## Already stolen (do not re-steal)

| Paper theme | Where it lives |
|-------------|----------------|
| Cartea & Wang α / MO alpha | `mo_alpha.py`, `CARTEA_ALPHA.md`, `CARTEA_ETA_KAPPA_OLS.md` (**OLS FAIL**) |
| Toxicity / mm_information ridge | `toxicity.py`, `TOXICITY_AR_STEAL.md` (**uncalibrated**) |
| Sepp / Carr discrete hedge bands | `discrete_hedge.py`, `DELTA_HEDGING_AR_STEAL.md`, `DISCRETE_HEDGE_SIM.md` (**PASS**) |
| Binance mid / basis B1 | `basis_features.py`, `BINANCE_B1_SIM.md` (**B1@0.05 PASS**) |
| Guéant / classic AS inventory | LIVE AS multi-layer + inventory skew |

## Parked FAIL arms (do not reopen from this folder)

RV widen · OB1b depth notches · naked POC · Cartea rolling OLS.

## Kraken (~10 bps half) note

Prefer **tiny** transfers only: volume-clock tox window, optional EW vol for half-spread, ρ pause if BBO sizes exist. Do **not** push Cartea/feature sims that are in flight elsewhere; Deribit owns the heavy AS stack.

---

## Sim results (2026-08-20 holdout) — `run_mm_papers_steals_sim.py`

Same freeze as `AS_FEATURES_EQUITY_SIM` (4h CH, holdout 50%, AS layers=3, equity=0.05).
BBO size coverage **100%** → rho / OFI runnable. LIVE / overnight soaks untouched.

| arm | markout-adj | equity | fills | max\|net\| | verdict |
|-----|-------------|--------|-------|-----------|---------|
| baseline | -1.3711 | -0.4442 | 616 | 0.01065 | REFERENCE |
| cartea_fixed | **+0.1420** | +0.8370 | 519 | 0.00902 | REFERENCE |
| tox | -0.8453 | -0.2147 | 419 | 0.01064 | FAIL (fills &lt;70% base) |
| rho_side_filter | -1.3727 | -0.9874 | 218 | 0.01065 | FAIL |
| volume_clock_cartea | -1.3259 | -0.4029 | 687 | 0.01082 | FAIL (vs cartea twin) |
| volume_clock_tox | -1.2859 | -0.7250 | 342 | 0.01065 | FAIL (vs tox twin) |
| inventory_withdraw | **-0.6744** | +0.0966 | 461 | **0.00580** | **PASS** |
| tox_ofi | -0.2507 | -0.1214 | 69 | 0.00281 | FAIL (fills crushed) |

**Skipped (documented):** Fodra E[S(T)] (near-dup B1@0.50); Risk-Alerts (rebrand risk of RV_WIDEN FAIL).

**Artifacts:** `MM_PAPERS_STEALS_SIM.md`, `mm_papers_steals_summary.json`, `mm_papers_steals_summary.png`, `notebooks/mm_papers_steals_equity.ipynb`.

**Code hooks (default OFF):** `book_imbalance.py` / `volume_clock.py` / `inventory_withdraw.py` / `ofi_features.py`.

### Next paper unit recommendation

1. **`inventory_withdraw` only** — only PASS steal; paper soak unit name `deribit-mm-paper-inv-withdraw` (do **not** touch cartea/basis/discrete/tox overnight units).
2. Revisit `tox_ofi` only after softer OFI gate (raise pause abs / blend into tox pred without hard pause) — adj improved vs tox but participation collapsed.
3. Keep rho / volume-clock as research; do not promote on this window.


## Suggested next (paper / sim only)
1. Paper soak for **inventory_withdraw** (`DERIBIT_MM_INVENTORY_WITHDRAW=1` on paper unit only).
2. Soften OFI pause and re-sim `tox_ofi`.
3. Keep LIVE feature flags off until markout logger clears.
