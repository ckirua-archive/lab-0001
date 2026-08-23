# Carry horizon re-PASS (RV24 gate + RV30d score)

**Run:** 2026-08-21 16:21 UTC
**LIVE untouched.** Paper-only env candidate: `DERIBIT_MM_CARRY_HORIZON=rv30d`.

## Design choice

- **Regime gate:** always `premium_gate = DVOL − RV24`. Fail-closed when `< 0` (or below `MIN_PREMIUM_PP`).
- **Score / tilt map:** when `DERIBIT_MM_CARRY_HORIZON=rv30d`, `premium_slow = DVOL − RV≈30d` drives z → score → Δ*.
- **Why not gate on RV30d:** RV24 is the MM-speed spike detector; gating on the slow tenor would re-enable tilt during genuine 1d RV spikes while DVOL lags.
- **Sign:** unchanged (`CARRY_SIGN=+1` → rich IV vs score-RV → mild long).

## Holdout

- Same primary freeze as `CARRY_TARGET_MM.md` (4.0h, holdout frac=0.5).
- Books/trades from CH; carry panel from **public** Deribit 1m (CH indexes only ~5d deep — insufficient for RV30d).
- Panel last premiums: rv24=13.682475702677603 · rv30d=7.537239862420105 · gate(RV24)=13.682475702677628

## Results

| tenor | arm | markout-adj | equity | fills | max\|err\| | verdict |
|-------|-----|------------:|-------:|------:|----------:|---------|
| rv24 | `xs_cont_phi` | -1.4867 | -0.6385 | 441 | 0.00616309 | **REFERENCE** |
| rv24 | `carry_target_mm` | -1.4293 | -0.6029 | 431 | 0.00610733 | **CONDITIONAL** |
| rv30d | `xs_cont_phi` | -1.4867 | -0.6385 | 441 | 0.00616309 | **REFERENCE** |
| rv30d | `carry_target_mm` | -0.6591 | -0.0738 | 311 | 0.00616719 | **PASS** |

Prior PASS bars: carry adj=-0.9344, phi adj=-1.4867, slack=0.05.

## Verdict: **ENABLE paper HORIZON**

- rv30d carry adj=-0.6591 (PASS: adj=-0.6591 >= phi-slack (-1.5367) and >= prior-slack (-0.9844))
- vs rv24 arm adj=-1.4293 · not_worse=True
- JSON: `research/out/dvol_rv24_parity/carry_horizon_repass.json`

