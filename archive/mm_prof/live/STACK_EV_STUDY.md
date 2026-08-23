# STACK EV STUDY — Causal stack-close EV (Stages 0–5)

Falsifiable study: do hourly stacked-imbalance events on `BTCUSDT` carry
tradable EV at stack close (fade / continuation / skip) **net of 8 bps**
taker round-trip? Pre-registered kill criteria; a negative result is an
acceptable outcome.

**Stack note:** NumPy/Numba for kernels; Polars for Parquet I/O; **no pandas**.

**Verdict: not tradable at 8 bps RT.**

---

## Goal

Decide, with honest validation, whether causal stack-close fades clear cost.
Prior H11 “Sharpe 9–33” used look-ahead (`_events_h11` filtered on future bars
while entering at stack close). Causal H11 replay: Sharpe **−8.8** at 8 bps
(`data/research/h11_event_sweep.json`). This study rebuilds stacks from
`footprint_levels` and tests conditional EV on a tune window only.

---

## Protocol

| Item | Value |
|------|--------|
| Symbol | `BTCUSDT` |
| Bar | hourly footprint (`time:3600s`) |
| Tune | `[T0, T_hold)` ≈ 91d |
| Holdout | last 30 UTC days from `T_hold` = **2026-07-11** (`holdout_cut_us` = 1783728000000000) |
| Cost bar | **8 bps** round-trip (also report 2/4) |
| Primary label | 1h fade net of cost |
| CV | purged walk-forward, 3 folds, 2h embargo |
| Holdout use | **once**, only after Stage 3 pass; **no re-tune** |

**Pre-registered kill (Stage 4):** holdout net PnL @ 8 bps ≤ 0, **or**
`n_trades < 30`, **or** bootstrap 90% CI on mean trade PnL includes 0 →
**not tradable** (stop; no re-tune).

---

## Artifacts

| Artifact | Path |
|----------|------|
| Dataset | `data/research/stack_ev_dataset.parquet` |
| Stage 2a rules | `data/research/stack_ev_rules.json` |
| Stage 2b model | `data/research/stack_ev_model.json` |
| Stage 3 leakage memo | `data/research/STACK_EV_LEAKAGE_REVIEW.md` |
| Stage 4 holdout decision | `data/research/stack_ev_holdout.json` |
| Study notebook | `research/notebooks/stack_ev_study.ipynb` |
| Prior H11 causal sweep | `data/research/h11_event_sweep.json` |

Code: `mm_prof/research/stack_features.py`, `stack_ev_dataset.py`,
`stack_ev_rules.py`, `stack_ev_model.py`.

---

## Stage 0–1 — Kernel + dataset

- Stacks re-derived from `footprint_levels` at read time (not pre-thresholded
  `imbalance_levels`). Ratio threshold sweepable.
- One parquet row per stack at bar close; features ≤ `bar_end`; labels from
  first trade ≥ `bar_end`. Hard-rule tests enforce the boundary.
- Study filter used in Stage 2: `ratio_threshold=2.0`, `min_stack_length=3`,
  then strongest `ratio_max` per `(bar_index, direction)` → **4368** tune events.

**Unconditional tune (raw rows, same filter):** 1h fade gross ≈ **+0.75 bps**
— far below 8 bps. After aggregation used for EV studies, pooled gross ≈ 0
and unconditional net @ 8 bps ≈ **−8.0 bps** (90% CI entirely below 0).

---

## Stage 2a — Rule-based EV (tune only)

- Buckets: direction × ratio tercile × vol regime × session × trailing-trend sign.
- Clearing rule: pooled OOS mean of `fade_net_1h_8bps` with bootstrap 90% CI
  entirely above 0 and `n ≥ 50`.
- **Result:** `n_clearing_buckets = 0`.
- **Frozen candidate:** `status = no_trade` / `rule = kill`.

---

## Stage 2b — Model-based EV (tune only)

- Ridge (gross fade EV) + regularized logistic; trade when predicted EV >
  cost + margin (margins selected on tune folds only).
- **OOS mean net @ 8 bps:** ridge ≈ **−24.0 bps**, logistic ≈ **−6.2 bps**.
- **Frozen candidate:** `status = kill_no_trade` / `model_type = no_trade`.

---

## Stage 3 — Leakage referee

**Verdict: PASS_WITH_CAVEATS** (`data/research/STACK_EV_LEAKAGE_REVIEW.md`).

- No blocking future-in-features, fold/label leakage, or holdout peeking in
  Stage 2 artifacts.
- Caveat (non-blocking): Stage 2a tercile cuts frozen on full tune sample
  (mild OOS boundary peek); with 0 clearing buckets it does not threaten the kill.
- Stage 2 does **not** need re-run. Holdout remained untouched through Stage 3.

---

## Stage 4 — Holdout protocol

Both frozen candidates are **no_trade**. Correct protocol:

1. Do **not** peek holdout labels to hunt a better rule; do not re-tune.
2. Do **not** burn holdout on a null strategy / profitable event-sim hunt.
3. Decision recorded in `data/research/stack_ev_holdout.json`:
   - `decision`: **`not_tradable`**
   - `holdout_touched`: **`false`**
   - Mechanical no_trade record: `n_trades=0`, `pnl=0`, `skipped=true`

Tune OOS already failed the pre-registered bar; executing holdout would only
produce `n_trades=0` and fail `n < 30` anyway.

---

## Conclusion

**Hourly stack-close fade EV on this tape is not tradable at 8 bps round-trip.**
Unconditional gross (~0.75 bps) does not clear cost; no rule bucket cleared
with CI above zero; model OOS nets are negative. Holdout was reserved and
**not** used for selection. Consistent with prior causal H11 replay (Sharpe −8.8
at 8 bps).
