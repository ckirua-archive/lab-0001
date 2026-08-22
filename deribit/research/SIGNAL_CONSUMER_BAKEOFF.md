# Join-compatible signal consumer bakeoff -- IMPLEMENTATION LANDED, RESULTS BLOCKED

**Status:** 2026-08-21 22:20 UTC+2. Two arms + tests implemented and unit-green.
**No verdict is available**: the sim baseline is broken, so nothing was measured.

**LIVE unchanged. Paper unchanged. No commits. No systemd unit touched.**

> # THERE ARE NO RESULTS IN THIS MEMO
>
> The `fair_tox` reference arm does not currently reproduce its documented
> behaviour on the frozen holdout, so any arm-vs-reference number produced today
> would be measured against rubble. The comparative bakeoff was **not run** and
> **no PnL, markout or promote verdict is reported**. Numbers become measurable
> once the engine fix lands; the arms and the gate below are ready for it.

## Why there is no verdict

Measured today, same tape and same command as the pre-regression run
(`books=673403 trades=53603`, 2026-08-10 00:00 -> 2026-08-11 09:00 UTC):

| arm | documented (pre-regression) | measured now | delta |
|-----|---:|---:|---|
| `fair_tox` fee-on equity | +2.2685 | **-0.0935** | sign flip |
| `fair_tox` fills | 6174 | **49** | -99.2% |
| `mid_raw` fee-on equity | +1.3874 | **-0.1957** | sign flip |

Cause (independently reproduced here, and consistent with the parallel
investigation): uncommitted inventory reduce-only work in the shared strategy
engine blanks **both** quote sides when a dust-sized reduce-only clip cannot be
sized into whole contracts. On the 66h holdout this suppresses **93.7% of quote
cycles** (`NOQUOTE:mo_alpha_skew` 442050 / 475004). The reason label is
misleading -- `mo_alpha_skew` is just the last reason set on the intent -- which
is why the collapse was not obvious from the arm summary alone.

Observation that corroborates the dust-position story: severity scales with
window length. On a 3h slice suppression is 42% and `fill_ratio` still matches
the documented 0.0137; over 66h it reaches 94%. Consistent with a dust position
that, once acquired, never clears and permanently latches the guard.

Two consequences worth recording:

- **`research/out/ridge_signal_bakeoff/strategy_bakeoff_summary.json` is not a
  usable baseline source.** It was overwritten by a regressed subset. The verdict
  table in `RIDGE_SIGNAL_BAKEOFF.md` is the surviving record of the
  pre-regression run, and is what the sanity gate's references are transcribed
  from.
- Pinning the sim to committed (`HEAD`) strategy code does **not** restore the
  documented baseline either (`fair_tox` -> 0.7258 fee-on / 3752 fills). The
  documented reference came from an uncommitted intermediate working-tree state
  that no longer exists anywhere. So the fix has to come from the engine work
  itself; there is no snapshot to fall back to.

## What was implemented

Both arms consume the **frozen** model
(`research/out/ridge_signal_bakeoff/model.json`, not retrained) through channels
that survive `join_as` BBO joining. Neither touches the L0 price, which is the
established dead end: the engine overwrites L0 with the external BBO *after* the
AS reservation, so a <=0.5bps fair-mid offset never moves a tick and every ridge
arm came out byte-identical to its non-ridge twin (`RIDGE_VISIBILITY.md`).

CLI flag: `research/run_carry_target_mm_sim.py --signal-consumer-bakeoff`.

| channel | arm | mechanism |
|---------|-----|-----------|
| 1. Size/skew asymmetry | `sig_size` | keep joining BBO; scale per-side clip by predicted drift. Lean via size, not price. |
| 2a. Adverse-side no-quote | `sig_gate` | suppress the side the model says is about to be run over |
| 2b. Adverse-side width | `sig_pad` | step the adverse side off the join price by whole ticks |
| 1+2a composition | `sig_size_gate` | pre-registered, not chosen post-hoc |
| kill controls | `sig_size_inverted`, `sig_gate_inverted` | same channel, inverted signal sign |

Sign convention: `prediction_bps > 0` means the mid is forecast to rise, so a
maker who gets **lifted** (ask filled) is adversely selected. `z > 0` therefore
favours the bid and penalises the ask.

Design decisions worth flagging for review:

- **Reduce-only clips are protected from every channel** (`protect_reduce_only`).
  The promote bar caps inventory TW |delta| at 1.2x the reference, and starving
  the inventory-closing side is the classic way to fail it. (Ironically, the
  engine regression is a different flavour of exactly this mistake.)
- **The gate thresholds in bps, not in normalised `z`**, so it stays tied to the
  economics (expected adverse drift vs the maker half-spread) rather than to a
  normalisation constant.
- **Sizes round through the engine's contract stepping**, so a "resize" that is
  sub-contract is correctly counted as no change rather than as a live edit.
- Inventory-target skew (`q*`) and layer depth are **out of scope** for this
  wave, per the brief. The `q*` helper remains in the module but no arm enables
  it, and a test asserts no arm does.

### Anti-overfit discipline (pre-registered, unchanged)

- `scale_bps = 0.1285` and `gate_bps = 0.1285` are the **train+validation** p90
  of `|prediction|`. No holdout row touched the calibration.
- One parameter set. No sweep, no post-hoc arm selection.
- Sign-flipped kill controls run alongside the signed arms; a signed arm whose
  inverted twin does at least as well is noise whatever its absolute PnL.
- Each `sig_*` arm differs from `fair_tox` in nothing but the channel, enforced
  by a test, so a delta is attributable.

## The sanity gate (new, and the durable part of this work)

`research/baseline_sanity.py`, wired into the Track F driver.

The failure mode it closes: **every check in the pipeline was relative.**
Arm-vs-reference deltas stay internally consistent even when the reference is
rubble, so a collapsed baseline produced two confident, worthless readings --
the "ridge == twin" byte-identical result, and this wave's muted arms.

Mechanism:

1. The **reference arm runs first**. Before any candidate arm is run, `fair_tox`
   is checked against its documented numbers and against liveness floors.
2. On failure the run **aborts with exit 1 and writes no artifacts**, printing
   the failing checks and the top no-quote reasons.
3. Two independent check families, so a break is caught even without a
   documented reference to compare against:
   - **Reproduction:** fills within 25%, fee-on equity within 60%/$0.50, and
     **sign match** on fee-on equity. Loose on magnitude (unrelated engine work
     legitimately moves sim PnL), strict on structure.
   - **Liveness:** `noquote_frac <= 0.60`, `n_fills >= 500`,
     `fill_ratio >= 0.002`. This is what catches wholesale quote suppression.
4. A **window guard**: comparing against references measured on a different
   window/holdout is refused outright.
5. An advisory **degeneracy detector** flags arms that come out with identical
   fee-on equity and fills -- the exact signature that wasted the earlier ridge
   wave. Advisory, not fatal: a genuinely mute channel is allowed to tie, it just
   has to be noticed.
6. `--allow-broken-baseline` exists for deliberate diagnostics. It downgrades to
   a warning, keeps `ok=False` in the payload (it cannot fake a pass), and the
   generated memo then carries a `DO NOT TRUST THE NUMBERS IN THIS RUN` banner.

Supporting change: `run_arm` now emits `n_noquote_cycles` / `noquote_frac` as
first-class metrics. Suppression was previously only visible via a `reason_counts`
dict truncated to its top keys, which is not something a gate can rely on.

Verified end-to-end against the live regression: the gate fires on all six
checks, aborts after the single reference arm (82s instead of ~14 minutes of
candidate arms), and writes nothing.

## Test status

`68 passed, 1 skipped` (the skip is the engine-pin assertion, which only applies
when a run is pinned).

| file | tests | covers |
|------|------:|--------|
| `tests/test_signal_consumers.py` | 28 | consumer maths: z clipping, size multipliers, contract rounding, pad graduation, gate thresholds, reduce-only protection, channel ordering, diagnostics, promote bar |
| `tests/test_baseline_sanity.py` | 26 | gate fires on the real regressed metrics; tolerates honest drift; suppression detection; window guard; sign flip; fail-closed on missing metrics; degeneracy detector |
| `tests/test_signal_consumer_arms.py` | 14 + 1 skip | roster contract: no out-of-scope channel, no arm overrides fair mid, arms differ from reference only in the channel, controls invert exactly, one shared threshold set, reduce-only protected everywhere |

Run with:

```bash
cd /home/dev/dev/lab/deribit
PYTHONPATH=/home/dev/dev/lab/quant/python/strategies:/home/dev/dev/lab/deribit/research \
  /home/dev/.venvs/dev/bin/python -m pytest \
  tests/test_signal_consumers.py tests/test_baseline_sanity.py \
  tests/test_signal_consumer_arms.py -q
```

## To finish this once the engine fix lands

```bash
cd /home/dev/dev/lab/deribit
PYTHONPATH=/home/dev/dev/lab/quant/python/strategies:/home/dev/dev/lab/deribit/research \
  /home/dev/.venvs/dev/bin/python research/run_carry_target_mm_sim.py \
  --signal-consumer-bakeoff --window-hours 66
```

The gate passes or the run aborts; there is no path to a published number off a
broken baseline. On a pass it writes JSON + equity/channel PNGs under
`research/out/signal_consumer_bakeoff/` and regenerates this memo with the
verdict table, per-session split (Aug 10 and Aug 11 checked separately, both
required) and the full conventional decomposition.

Promote bar, applied strictly vs `fair_tox`, unchanged: beat it on fee-on equity
**and** signed 5s markout, fills >= 75%, inventory TW |delta| / max |delta| /
max DD <= 1.2x, not mute (`consumer_n_effective > 0`), and improve **both**
holdout UTC sessions. An honest FAIL is a valid result.

## Honest limitations (apply when numbers do arrive)

- One tape, one regime, 33h. A single-window result is a hypothesis.
- Queue position is a slack-based participation proxy, not real routing. The
  width channel (`sig_pad`) in particular would behave differently against a real
  queue where losing the touch costs more than one tick of price.
- The frozen model's cap is 0.5bps and holdout `|pred|` p99 is ~0.24bps, so every
  channel is driven by a sub-tick forecast. Channels needing only a binary
  decision (gate) are structurally advantaged over ones needing a price move
  (pad).
- Fee-on equity is dollars on a 0.05 BTC book; arm ordering matters, not the
  absolute magnitudes.

## Artifacts

- Consumer module: `research/signal_consumers.py`
- Sanity gate: `research/baseline_sanity.py`
- Single-arm diagnostic: `research/diag_one_arm.py` (prints fills + no-quote
  reason breakdown for one arm; this is what localised the regression)
- Engine snapshot helper: `research/sim_engine_snapshot.py` (pins the sim to
  committed strategy code via `DERIBIT_MM_SIM_ENGINE_ROOT`; useful for
  determinism, but as noted above it does **not** restore the documented
  baseline)
- Tests: `tests/test_signal_consumers.py`, `tests/test_baseline_sanity.py`,
  `tests/test_signal_consumer_arms.py`
- Results JSON/PNG: **none.** The earlier degenerate artifacts in
  `research/out/signal_consumer_bakeoff/` were deleted rather than left to be
  mistaken for results.
