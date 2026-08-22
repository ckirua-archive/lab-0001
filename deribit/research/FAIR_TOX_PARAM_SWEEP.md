# fair_tox own-knob sweep (Track F)

**Status: BLOCKED — NO_PROMOTE. No knob recommendation is made.**

**Run:** 2026-08-21 ~20:00 UTC. Research-only. **LIVE and paper systemd units untouched, no commits.**

**Headline:** the sweep runner is built, wired and unit-tested, but it cannot
answer the question it was built for. On the frozen holdout `fair_tox` no longer
reproduces its documented baseline — it takes **49 fills instead of 6,174** and
returns **−0.09 fee-on equity instead of +2.27** — on a byte-identical tape. The
cause is a dust-position reduce-only guard in uncommitted engine work that
suppresses ~88% of quote cycles. Sweeping knobs against a strategy that barely
quotes would produce a confident-looking table of pure noise, so no sweep result
is published.

Artifacts: `research/out/fair_tox_param_sweep/`
(`fair_tox_param_sweep.json`, `baseline_drift.png`, `quote_suppression.png`).

---

## 1. The baseline does not reproduce

Same tape, same command, same holdout, ~2.5 hours apart. The tape is not the
variable: books, trades **and quote attempts are byte-identical**.

| | documented (17:24 UTC) | reproduction (now) | ratio |
|---|---|---|---|
| tape | books 673,403 / trades 53,603 | books 673,403 / trades 53,603 | 1.00 |
| quote attempts | 475,004 | 475,004 | 1.00 |
| `fair_tox` fee-on equity | **+2.2685** | **−0.0935** | sign flip |
| `fair_tox` fills | **6,174** | **49** | 0.008 |
| `fair_tox` fill ratio | 0.0130 | 0.000103 | 0.008 |
| `fair_tox` signed 5s markout | 0.00124212 | 0.000246145 | 0.20 |
| `fair_tox` max \|Δ\| | 0.006287 | 0.00135891 | 0.22 |
| `mid_raw` fee-on equity | **+1.3874** | **−0.1957** | sign flip |
| `mid_raw` fills | 6,516 | 99 | 0.015 |
| `mid_raw` max drawdown | 3.5939 | 1.0331 | 0.29 |
| `mid_raw` inventory TW \|Δ\| | 0.005373 | 0.000561 | 0.10 |
| hard-fuse rate | 0.0000 | 0.0000 | — |

Documented row: `research/RIDGE_SIGNAL_BAKEOFF.md` verdict table.
Reproduction: `run_carry_target_mm_sim.py --ridge-bakeoff --arms fair_tox,mid_raw --window-hours 66`.

Both arms collapse by the same factor, so this is not a `fair_tox`-specific
effect — it is the shared `join_as` quoting path.

### Ruled out

- **Not my sweep plumbing.** The sweep's own base run reproduces the harness
  bakeoff to every printed digit (`fee_on=-0.0935 fees=0.0930 inv_mtm=-0.0064
  mo5=0.000246145 fills=49 max|net|=0.00135891`). The new `Arm` fields all fall
  back to the previous constants when unset, and the env keys the sweep clears
  are set nowhere else in `research/`.
- **Not the tape.** Identical book/trade counts, identical window bounds,
  identical Binance mid count (1,135,068), identical quote attempts.
- **Not stale data.** The holdout window is still Aug 10 00:00:22.4 → Aug 11
  09:00:20.2 UTC.

---

## 2. Where the quotes went

`mid_raw`, full holdout, engine reason counts:

| reason | count | share |
|---|---|---|
| `NOQUOTE:as_join` | 420,357 | 88.5% |
| `as_join` (quoted) | 29,497 | 6.2% |
| `as_skew` (quoted) | 13,866 | 2.9% |
| `NOQUOTE:as_skew` | 11,284 | 2.4% |

**91% of quote cycles place no quotes at all.** The engine is being asked for
quotes at the normal rate and declining.

### Mechanism, measured

A dust position disables two-sided quoting:

1. `local_reduce_only_flags()` treats any `|position| > 1e-15` BTC as
   "positioned" and tags the closing side reduce-only.
2. `tag_layers_reduce_only()` cannot size a reduce-only clip that small — it is
   below one contract — so it returns **zero layers**.
3. The engine's "never leave a naked add side" guard then clears the *opposite*
   side too.
4. Both ladders empty → `no_trade = True`, while `intent.reason` is still
   `as_join` — hence `NOQUOTE:as_join`.

Instrumenting the call confirms it exactly: on the 8h window
`tag_layers_reduce_only` was handed 1 layer and returned 0 layers **43,924
times**, and `NOQUOTE:as_join` fired **43,924 times**. The suppression is fully
accounted for.

The positions doing this are absurd — around **6e-8 BTC, about $0.007**:

| position at suppressed cycle | count |
|---|---|
| +0.00000006 BTC | 23,154 |
| +0.00000002 BTC | 11,162 |
| −0.00000006 BTC | 9,608 |

Site: `deribit_mm/strategy/engine.py` ~981–987 (naked-add-side guard) plus the
`1e-15` dust threshold in `xs_delta_hedge.local_reduce_only_flags`.

### The documented kill switch does not disarm it

`DERIBIT_MM_INVENTORY_REDUCE_ONLY=0` is documented as the off switch
("Default **on**… set `DERIBIT_MM_INVENTORY_REDUCE_ONLY=0` to disable"). Setting
it produces **byte-identical** output — 11 fills, same 43,924 suppressed cycles.
The flag reads through correctly (`inv_ro_enabled=False` observed in-process) yet
the reduce-only tagging still runs, so the switch is ineffective on this path.

### Confirming the cause

A shadow copy of the strategies package with the dust threshold raised from
`1e-15` to `1e-6` (working tree untouched, bound via `PYTHONPATH` pre-binding):

| 8h window, `mid_raw` | working tree | `INVENTORY_REDUCE_ONLY=0` | shadow (dust fixed) |
|---|---|---|---|
| L0 quotes placed | 6,639 | 6,639 | **28,682** |
| `NOQUOTE:as_join` | 43,924 | 43,924 | **21,881** |
| fills | 11 | 11 | **110** |
| fee-on equity | −0.0033 | −0.0033 | **+0.0977** |

Fills go up 10x and fee-on equity flips positive, which confirms the diagnosis.
But note it does **not** restore the documented baseline — 43% of cycles are
still suppressed, and scaling 110 fills over 8h to the 33h holdout lands nowhere
near 6,174. **The regression has more than one component**, so even the shadow
engine is not a valid baseline to sweep against.

### Ownership and LIVE relevance

This is uncommitted, actively-changing work in the shared strategies package
(the LIVE safety stack / inventory reduce-only feature) — `engine.py` alone has
382 uncommitted diff lines, and another workstream added a diagnostic script for
the same symptom while this investigation was running. I have **not** touched it.

Only **7 of 31** `deribit_mm` strategy modules are tracked by git, so the
pre-regression engine cannot be checked out and the documented baseline cannot be
reconstructed from history.

**This is LIVE-relevant, not just a sim artifact.** The same code path runs in
production: a live maker holding a dust position would stop quoting both sides.
Worth a look by whoever owns that change, independent of this sweep.

---

## 3. Why no sweep numbers are published

With `fair_tox` at 49 fills over 33 hours (fill ratio 0.0001), the strategy is
barely a market maker. A short validation scan made the consequence concrete:
**three different toxicity configurations returned byte-identical metrics.**
Every knob reads as "muted" — not because it has no effect, but because the
quote path is switched off before the knob can matter.

A 75-arm sweep on that baseline would still produce a winner, a heatmap and a
sensitivity table. All of it would be noise, and the promote bar — a strict
inequality — would happily pass a config on a rounding artifact. That is the
failure mode the bar exists to prevent, so the honest result is to report the
blocker rather than dress it up.

**Promote decision: NO_PROMOTE.** No configuration was evaluated. No knob change
is recommended. **LIVE and paper config are unchanged**, and per the standing
rule any future recommendation from this sweep would require a paper soak before
promotion is even proposed.

---

## 4. What was built (ready to run)

### Runner

`run_carry_target_mm_sim.py --fair-tox-sweep` (Track F), delegating to
`run_fair_tox_param_sweep.py`:

| flag | meaning |
|---|---|
| `--window-hours` | tape window (default 66, holdout frac 0.5) |
| `--stage {ofat,refine,both}` | one-factor-at-a-time, refinement grid, or both |
| `--knobs a,b,c` | knob subset |
| `--max-arms N` | cap arms (smoke aid) |
| `--out-json` / `--out-md` / `--no-md` | artifact redirection |

PNGs are written next to `--out-json`, so a redirected smoke run cannot clobber
published artifacts.

### Harness plumbing

- `Arm` gained `max_layers`, `layer_step_bps`, `size_growth`,
  `pct_qty_base_bps`, `mkt_impact_bps`, `hard_scale`, `env_overrides`. All
  default to the previously hardcoded constants when unset, so existing arms are
  unchanged.
- `_set_arm_env` clears `SWEEP_ENV_KEYS` before every arm, so an OFAT override
  cannot leak into the next arm, then applies `env_overrides` last.
- `run_arm(..., return_frames=True)` returns the path/fill frames so per-session
  metrics can be computed, and carries cumulative `n_quote_attempts` /
  `n_hard_fuse` for session deltas.

### Sweep logic (`fair_tox_sweep.py`)

Per-session split on UTC day boundaries (Aug 10 / Aug 11), with cumulative
metrics differenced within each session. Full conventional decomposition — never
`markout_adj_pnl` alone. Promote bar applied strictly to the full holdout **and
both sessions**: beat default on fee-on equity **and** signed 5s markout
everywhere, fills ≥ 75% of default, inventory TW \|Δ\| / max \|Δ\| / max drawdown
≤ 1.2x default. A config passing on one session only is labelled
`SINGLE_SESSION` (curve-fitting), and response curves are scored for flatness vs
peakiness.

A **noise-margin flag** was added after the validation scan surfaced a "winner"
whose margin was a fraction of a percent: any PASS whose relative improvement on
a primary metric is below 1% on any scope is flagged `noise_suspect`, and the
memo generator refuses to present it as a clean win. The verdict itself is
unchanged (the bar is a strict inequality) — the point is that a rounding
artifact cannot be quietly promoted.

### Knobs identified (24)

Read out of the code, not guessed. Confirmed against `toxicity.py`,
`fair_mid.py`, `engine.py`, `portfolio.py` and the `join_as` path.

| group | knobs | reaches L0 quotes? |
|---|---|---|
| toxicity gate | `tox_widen_score`, `tox_gate_abs`, `tox_gate_mode` | yes |
| toxicity features | `tox_window_s`, `tox_jump_bps`, `tox_imbalance`, `tox_min_prints` | yes |
| toxicity weights | `tox_ret_weight`, `tox_flow_weight` | yes |
| size / clip | `clip_pct_qty_base_bps`, `clip_scale` | yes |
| inventory | `soft_band_frac`, `hard_scale` | yes |
| width | `mkt_impact_bps` (fee-floor slack) | yes |
| structure | `max_layers`, `layer_step_bps` | `max_layers` yes; spacing only at ≥2 layers |
| controls (expected inert) | `fair_bn_alpha`, `fair_eta_bps`, `fair_inv_gamma`, `as_gamma`, `as_q_cap`, `tox_widen_bps`, `tox_no_trade_score`, `tox_gate_quantile` | no — see below |

Two findings worth keeping regardless of the sweep, both from reading the code:

- **`fair_tox` runs `join_as` with `max_layers=1`.** The L0 price is overwritten
  by `_join_bbo_bid` / `_join_bbo_ask` after the AS ladder is built, so the
  Avellaneda-Stoikov pricing knobs the brief asked about — **gamma / risk
  aversion, `as_q_cap`, layer spacing, `tox_widen_bps`** — cannot move the quote
  that reaches the tape. They are included as controls precisely so a
  flat response confirms the wiring rather than hiding it. The knobs that *do*
  bite are the fee-floor slack (`mkt_impact_bps`), the toxicity gate, clip size
  and the inventory band.
- **`tox_gate_quantile` is dead.** `_toxicity_adjust` never passes
  `abs_pred_history`, so the quantile gate has nothing to rank against and
  `tox_gate_abs` is the operative threshold. Worth fixing or deleting.
- **`vol_widen.py` / RV-widen is not wired into `join_as` at all.** The brief
  listed RV-widen sensitivity as a sweep candidate; it is an unwired helper, so
  sweeping it needs an engine change first and is out of scope for a
  research-only sweep.

### Tests

`tests/test_fair_tox_sweep.py` — **61 passing**. Covers knob-spec validity,
config application (env vs `Arm` field routing), OFAT and grid generation,
session-window detection, session metric differencing, promote-bar logic
(pass / fail / single-session / NaN handling) and the new noise-margin flag. A
`clean_env` fixture snapshots and restores `os.environ` so tests cannot leak env
state into the rest of the suite.

`fair_tox_sweep_evidence.py` regenerates the JSON and both PNGs from the recorded
measurements in one command.

**Pre-existing failures, not mine:** the full suite shows 4 failures in
`tests/test_strategy_engine.py` — `test_join_as_fee_floor_on_tight_book`,
`test_join_as_inventory_skew_reason`,
`test_join_as_widens_to_book_when_book_above_fee`,
`test_as_optimal_path_unaffected_by_join_helper` — all asserting
`intent.reason == "ok"` and getting `position_limits`. They pass in isolation and
fail under the full suite, so another test file is leaking env state. They
reproduce with `tests/test_fair_tox_sweep.py` excluded, and my tests run clean
alongside them (86 passed together). Same `join_as`-produces-no-quotes family as
the regression above, so plausibly the same underlying cause.

---

## 5. To unblock

1. Fix the dust-position reduce-only guard (owner: the workstream editing the
   engine). A position below one contract should not arm closing-side
   reduce-only, and an unsizable reduce-only clip should not cancel the adding
   side. Also make `DERIBIT_MM_INVENTORY_REDUCE_ONLY=0` actually disarm the path.
2. Re-run `--ridge-bakeoff --arms fair_tox,mid_raw --window-hours 66` and confirm
   `fair_tox` is back near +2.27 fee-on equity / ~6,174 fills.
3. Then `run_carry_target_mm_sim.py --fair-tox-sweep --stage both`. Roughly 82s
   per arm on the 33h holdout, 75 OFAT arms plus refinement.
4. Consider tracking the `deribit_mm` strategy package in git. Losing the ability
   to check out a known-good engine is what turned a one-line diff into this
   investigation.

## Caveats

- The knob inventory is from code reading and a short mechanics-validation scan.
  **No knob sensitivity is claimed** — the validation scan ran on the broken
  baseline and its flat responses are explained by quote suppression, not by the
  knobs being genuinely inert. The `max_layers=1` / `join_as` L0-overwrite
  argument is structural and holds independently.
- **Side effect to disclose:** re-running `--ridge-bakeoff` with `--arms
  fair_tox,mid_raw` to reproduce the baseline **overwrote**
  `research/out/ridge_signal_bakeoff/strategy_bakeoff_summary.json`,
  `strategy_bakeoff_equity.png` and `arm_equity_curves.parquet` with a two-arm
  subset carrying the regressed numbers. These files are untracked, so the
  originals are not recoverable. The verdict table in
  `RIDGE_SIGNAL_BAKEOFF.md` is now the only record of the pre-regression run —
  and regenerating those artifacts will not restore it until the engine is fixed.
