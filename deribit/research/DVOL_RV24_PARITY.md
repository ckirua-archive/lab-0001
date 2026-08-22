# DVOL−RV24 parity (Wave 2 integrator)

**Run:** 2026-08-21 ~16:07–16:10 UTC · Wave-1 artifacts under `research/out/dvol_rv24_parity/`  
**LIVE untouched.** Paper-only regime gate.

## Verdict

The live premium ≈ **−33 pp** (DVOL ~42 vs RV24 ~75) is a **genuine trailing-RV spike** on public BTC-PERPETUAL, not a formula or underlier bug: QV/std ≈ **1.001**, PERP−index gap ≈ **+4.3 pp** (≪ sign flip), and CH mid noise ≈ **0.4 pp**. Sampling shows mild **microstructure inflate** (5m/MedRV nearer DVOL by ~1–1.5 pp) but **no sign flip**. Horizon match restores PASS-like **+premium** vs RV≈30d / HAR (~+10 / +15 pp); keep **RV24 for MM speed** and add a slow horizon feature later. Peak-day jump share ≈ **0.057 → continuous** elevation with DVOL lagging. Paper soak is **fail-closed**: `DERIBIT_MM_CARRY_REGIME_GATE=1` forces **target Δ\*=0** while premium is inverted.

## Comparison table

| Source | DVOL % | RV24 % | Premium pp | Notes |
|--------|-------:|-------:|-----------:|-------|
| Sim PASS freeze (CH index, 2026-08-11) | 35.8 | 17.8 | **+18.0** | Validated window |
| Live-like (public PERP QV, Wave-1 P) | 42.25 | 75.04 | **−32.79** | Matches soak |
| Live-like (public PERP std) | 42.25 | 74.98 | −32.73 | Formula parity |
| CH-like (stale CH last-72h std) | 35.83 | 17.78 | **+18.05** | CH ~247h stale vs now |
| Underlier gap PERP−index (same window) | — | — | **+4.34** | Not sign-driving |
| Mid−index QV gap | — | — | +0.36 | Low mid noise |

## Experiment results

| Agent | Status | Class / tag | Key metrics |
|-------|--------|-------------|-------------|
| **P** Parity | ok | `genuine_spike` | `rv_formula_ratio`=1.0009; `underlier_gap_pp`=+4.34; `premium_live_like`=−32.79; `premium_ch_like`=+18.05; blocker: CH indexes stale |
| **S** Sampling | ok | `microstructure_inflate` | RV 1m/5m/MedRV = 75.06 / 73.66 / 74.10; prem −32.9 / −31.5 / −31.9; **no** 5m/MedRV sign flip |
| **H** Horizon | ok | keep RV24 + slow later | prem vs RV24/RV30d/HAR = **−32.9 / +10.3 / +15.3**; PASS-sign match RV24 32% vs RV30d/HAR **100%**; `add_slow_horizon_feature_later` |
| **J** Jumps | ok | `continuous` | peak day 2026-08-21; `jump_fraction`≈**0.057**; RV24 focus≈75.0%; DVOL lagged spike |
| **G** Gate | ok | paper fail-closed | `REGIME_GATE=1`, `MIN_PREMIUM_PP=0`; **23** tests pass; journal `target=0` at prem≈−32.8, fresh=1; LIVE unmodified |

JSON: `out/dvol_rv24_parity/{parity,sampling,horizon,jumps,gate}.json`.

## Promote rules — when to disable the paper regime gate

Disable `DERIBIT_MM_CARRY_REGIME_GATE` on **paper-carry-target only** when **all** hold:

1. **Formula:** QV/std on the live underlier ≈ 1 (Wave-1 bar: ~1.001 — already met).
2. **Underlier:** PERP−index (or mid) gap ≪ the magnitude of any sign flip (Wave-1: +4 pp vs ~50 pp flip — already met).
3. **Regime:** live `premium_pp` is back in a **PASS-like positive** band for a documented soak window (not a single tick), so signed tilt economics match the validated freeze.
4. **Ops:** no new LIVE unit changes from this memo; re-verify journal shows non-zero target only when premium ≥ `MIN_PREMIUM_PP` and gate is intentionally off.

Until (3) holds, keep the gate **on**: score may stay live for observation, but **Δ\*=0** under negative / below-floor premium.

## Paper soak status (integrator verify)

- Unit: `deribit-mm-paper-carry-target.service` — **active**, `LIVE_ORDERS=0`
- Env: `DERIBIT_MM_CARRY_REGIME_GATE=1`, `DERIBIT_MM_CARRY_MIN_PREMIUM_PP=0`
- Journal (2026-08-21 ~18:11 CEST): `carry_target fresh=1 … target=0 … premium≈−32.95` with `rv24≈75.12`, `dvol≈42.17`
- Restart: **not required** (Agent G already restarted; integrator confirmed healthy)
- LIVE units: **not touched**

## Slow horizon (Wave-2 follow-on)

**Choice:** keep **RV24 for the regime gate** (fail-closed on inverted 1d premium); score/tilt from **`DERIBIT_MM_CARRY_HORIZON=rv30d`** (`premium_slow = DVOL − RV≈30d`) when the gate allows. Do not gate on RV30d — that would re-enable tilt during genuine RV24 spikes while DVOL lags.

**Re-PASS** (`research/CARRY_HORIZON_REPASS.md`, public panel + same CH freeze tape):

| tenor | carry markout-adj | vs prior (−0.9344) | verdict |
|-------|-------------------:|--------------------:|---------|
| rv24 (public) | −1.4293 | trails | CONDITIONAL |
| **rv30d** | **−0.6591** | **better** | **PASS** |

Paper unit: `CARRY_HORIZON=rv30d` + `REGIME_GATE=1` (LIVE untouched). Journal: `premium=` = gate (RV24); `premium_slow=` / `rv30d=` = score tenor; `target=0` while gate premium inverted.
