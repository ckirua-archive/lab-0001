# Market Profile Study v1 — Final Memo

Date: 2026-08-13  
Universe: Binance BTCUSDT UM futures  
Development window: 2026-07-11 through 2026-08-09  
Primary economics: 8 bps taker round trip  
Final verdict: **no demonstrated tradable Market Profile edge in v1**

## Decision

The v1 research run is closed after the independent referee returned `FAIL` and
authorized zero candidates. Downstream Market Profile automation is not
authorized. No candidate selection/tuning, event-book strategy replay, future
holdout evaluation, maker translation, inventory target, or shadow deployment
was run.

The valid future holdout after 2026-08-09 remains untouched and is not currently
available as the required fresh 30–45 day sample.

## Causal infrastructure delivered

The run produced reusable, timestamped research infrastructure under
`data/research/market_profile/`:

- 13,920 causal developing/final profile and Initial Balance snapshots.
- 665 immutable v1 zones: 120 naked POCs, 240 TPO tails, 240 volume tails, and
  65 value-area separations.
- 2,370,968 append-only zone lifecycle rows.
- 4,978 immutable events, split evenly between scalp and swing tracks, with
  zero duplicate event IDs and zero reported temporal violations.
- 4,978 strictly future labels with targets/stops, censoring, MFE/MAE, ordered
  first-hit handling, and net returns at 8 bps; zero reported temporal
  violations.
- Versioned manifests, hashes, QA artifacts, purged chronological folds,
  24-hour embargoes, cluster bootstrap intervals, placebo/baseline checks, and
  an independent leakage/semantics review.

HVN/LVN were deliberately excluded and remain deferred. Their detector geometry
was never frozen, so they are neither tested nor implicitly completed in v1.

## Hypotheses tested

The studies evaluated:

- Magnet/time-to-touch behavior for naked POC, TPO tail, volume tail,
  value-area separation, and Initial Balance references.
- First-touch fades and causally confirmed acceptance/continuation.
- Tail shaving/fill and purported rejection behavior.
- Value-area separation travel, fill, and continuation.
- Initial Balance breakout/return behavior.
- Naked POC rejection/acceptance by preregistered age bucket.
- Structural gaps and failed Initial Balance breakouts where the v1 schema
  offered valid support.

Scalp and swing tracks were kept separate. Models were not introduced; the run
used transparent rules and coarse preregistered buckets.

## Honest results at 8 bps

Magnet/time-to-touch tested ten track/family candidate gates. None passed.
Several means were negative after 8 bps, and the positive swing value-area
separation diagnostic had only 37 OOS rows, unstable folds, a CI crossing zero,
and no robust placebo advantage.

The reaction study selected zero candidates and ended `kill_no_trade`.
Causally confirmed acceptance variants were negative or statistically
insufficient at 8 bps. All 1,292 `rejection_candidate` rows were correctly
excluded from promotion because v1 has no causal rejection-confirmation
timestamp.

The specialized artifact contained 38 result rows. Apart from the two
historical volume-tail promotions, results were `no_trade`, insufficient, or
not applicable under support, EV, interval, and stability gates. The referee
overrode those two promotions, leaving zero valid candidates.

## Why the volume-tail +50 bps result was invalid

The historical specialized study reported `volume_tail.rejection` at
+53.7970 bps net OOS for scalp and +49.9959 bps for swing, with positive
bootstrap intervals. Those values are not evidence for a tradable
rejection-confirmation strategy.

`first_touch` and `rejection_candidate` were emitted at the same timestamp from
the same payload. The schema has no `rejection_known_ts`; whether price rejected
was determined only later from trades in the future label window. The study
therefore selected an unconfirmed first-touch row using a future rejection
outcome while naming it a rejection entry. This violates the causal-entry
semantics even though the arithmetic, purged folds, and bootstrap were
internally consistent.

The historical artifact remains unchanged for provenance. The authoritative
override is
`data/research/market_profile/profile_specialized_study_v1.referee_override.json`.

## Final gate state

- Fases 0–5: completed, including artifacts, causal tests, studies, and referee.
- Gate 4 candidate promotion: `FAIL`, zero valid candidates.
- Fase 6: `partial_killed_no_candidate`; purged CV/bootstrap/referee were
  performed within studies, but no aggregate candidate-selection artifact or
  valid selection was completed.
- Fases 7–10: `SKIPPED_BY_GATE`.
- Candidate count: 0.
- Holdout touched: false.
- Downstream automation authorized: false.

## What remains usable

The causal snapshots, zone definitions and lifecycle, event ontology, and
strictly future labels remain useful research infrastructure. They can support
new hypotheses without rebuilding the temporal contracts, provided their
semantics are causal and their use does not retroactively turn the observed
development window into a holdout.

## Rules for any next study

1. Any causal rejection-confirmation hypothesis must define and preregister an
   observable confirmation event, `known_ts`, entry rule, barriers, costs,
   support gates, and kill criteria before outcomes are inspected.
2. A new hypothesis should ideally wait for fresh data. Reusing the observed
   window for invention and selection only increases research overfitting.
3. The one-shot valid holdout must start after 2026-08-09, contain 30–45 fresh
   complete days, and remain untouched until a genuinely frozen candidate
   exists.
4. No historical diagnostic may be renamed into a causal strategy after seeing
   its outcome.
5. HVN/LVN remain a separate deferred v1 topic until detector geometry is
   preregistered.

Primary evidence:

- `data/research/market_profile/MARKET_PROFILE_LEAKAGE_REVIEW.md`
- `data/research/market_profile/magnet_time_to_touch_v1.json`
- `data/research/market_profile/profile_reaction_study_v1.json`
- `data/research/market_profile/profile_specialized_study_v1.json`
- `data/research/market_profile/profile_specialized_study_v1.referee_override.json`
- `data/research/market_profile/market_profile_study_verdict_v1.json`
