# Ridge fair-mid visibility bakeoff

**Run:** 2026-08-21 18:11 UTC (`research/run_carry_target_mm_sim.py --ridge-visibility`).

**LIVE unchanged** — research-only follow-up to ridge strategy FAIL (join_as + ≤0.5bps → no tick-level L0 quote change).

> **Artifact note (2026-08-21 21:xx):** the JSON/PNG sidecars for this track were
> overwritten by a single-arm diagnostic re-run while investigating the MM
> quoting regression documented in `SIGNAL_CONSUMER_BAKEOFF.md`. The tables below
> are the original 18:11 results and remain the reference of record; regenerate
> `visibility_bakeoff_summary.json` / `visibility_bakeoff_equity.png` with a full
> `--ridge-visibility` run once the shared-module regression is resolved.

## Hypothesis

`QUOTE_MODEL=join_as` overwrites L0 to external BBO after reservation. A ridge fair-mid offset therefore cannot change L0 prices regardless of prediction cap. Under `QUOTE_MODEL=as`, reservation sits on `fair_mid = mid·exp(pred_bps·1e-4)`, so larger caps can move quotes and (possibly) fee-on equity.

## Data

- books=673403 trades=53603 2026-08-10 00:00:22.400000+00:00 → 2026-08-11 09:00:20.200000+00:00
- Model: `/home/dev/dev/lab/deribit/research/out/ridge_signal_bakeoff/model.json`
- Window hours: 66.0

## L0 fingerprint / move vs BBO

| arm | quote | cap | n_l0 | frac L0≠BBO | L0 bidΣ | L0 askΣ | pred\|\| p50 | pred ticks p90 | frac ≥1 tick |
|-----|-------|-----|------|-------------|---------|---------|----------|----------------|--------------|
| `mid_raw_join` | join_as | None | 414612 | 0.0000 | 22413139497.0000 | 17526809693.5000 | — | — | — |
| `ridge_join_c0.5` | join_as | 0.5 | 414612 | 0.0000 | 22413139497.0000 | 17526809693.5000 | 0.06192 | 2.02 | 0.397 |
| `mid_raw_as` | as | None | 431927 | 0.6551 | 22526821270.5000 | 23700058959.5000 | — | — | — |
| `ridge_as_c0.5` | as | 0.5 | 436070 | 0.7420 | 22712807504.0000 | 23861152748.5000 | 0.06192 | 2.02 | 0.397 |
| `ridge_as_c2` | as | 2.0 | 436070 | 0.7420 | 22712807504.0000 | 23861152748.5000 | 0.06192 | 2.02 | 0.397 |
| `ridge_as_c5` | as | 5.0 | 436070 | 0.7420 | 22712807504.0000 | 23861152748.5000 | 0.06192 | 2.02 | 0.397 |
| `ridge_as_c10` | as | 10.0 | 436070 | 0.7420 | 22712807504.0000 | 23861152748.5000 | 0.06192 | 2.02 | 0.397 |

**join_as ridge≡twin L0+equity:** YES (confirms invisible fair)

## Fee-on equity (holdout)

| arm | fee-on equity | max DD | signed mo5 USD | fills | fill ratio | TW \|Δ\| | max \|Δ\| |
|-----|---------------|--------|----------------|-------|------------|---------|----------|
| `mid_raw_join` | 1.3874 | 3.5939 | 0.00121341 | 6516 | 0.0137 | 0.00531375 | 0.00625776 |
| `ridge_join_c0.5` | 1.3874 | 3.5939 | 0.00121341 | 6516 | 0.0137 | 0.00531375 | 0.00625776 |
| `mid_raw_as` | 0.1770 | 2.6851 | 0.00144082 | 6198 | 0.0130 | 0.00407017 | 0.0071293 |
| `ridge_as_c0.5` | 0.4858 | 2.5350 | 0.00150427 | 5977 | 0.0126 | 0.00406399 | 0.00703394 |
| `ridge_as_c2` | 0.4858 | 2.5350 | 0.00150427 | 5977 | 0.0126 | 0.00406399 | 0.00703394 |
| `ridge_as_c5` | 0.4858 | 2.5350 | 0.00150427 | 5977 | 0.0126 | 0.00406399 | 0.00703394 |
| `ridge_as_c10` | 0.4858 | 2.5350 | 0.00150427 | 5977 | 0.0126 | 0.00406399 | 0.00703394 |

## Verdict

- **join_as visibility:** ridge fair remains non-executable at L0 (confirmed). Identical L0 Σ and fee-on equity vs `mid_raw_join`.
- **Cap sweep:** dead — holdout `|pred|` p99 ≈ 0.257 bps < frozen 0.5 cap, so `c2/c5/c10` ≡ `c0.5` on AS.
- **Best AS ridge arm:** `ridge_as_c0.5` (Δequity=+0.3088, Δmo5=+6.34e-05 vs `mid_raw_as`; frac L0≠BBO 0.742 vs 0.655). Shows ridge *can* move reservation quotes when join overwrite is off.
- **vs production join baseline:** AS ridge fee-on 0.49 ≪ join `mid_raw` 1.39 — not a promote candidate.
- **Promote / paper:** **do-not-promote** (still). Research-only interest: design a join-compatible fair consumer (skew/size, not L0 BBO replace) if pursuing further; larger caps alone will not unlock edge.

## Artifacts

- Summary: `/home/dev/dev/lab/deribit/research/out/ridge_signal_bakeoff/visibility_bakeoff_summary.json`
- Equity PNG: `/home/dev/dev/lab/deribit/research/out/ridge_signal_bakeoff/visibility_bakeoff_equity.png`
- This memo: `/home/dev/dev/lab/deribit/research/RIDGE_VISIBILITY.md`

## Follow-on

1. Larger prediction caps alone are exhausted (p99 already under 0.5bps).
2. Next research slice (if any): a **join-compatible** ridge consumer — e.g. inventory/`q*` tilt or half-spread pad from `z_f`, not fair→reservation while L0 is BBO-joined.
3. Do not promote frozen join_as ridge overlay; it is mechanically mute.
4. Do not switch paper/LIVE to `QUOTE_MODEL=as` solely to make ridge visible without a full AS equity bakeoff vs join.
