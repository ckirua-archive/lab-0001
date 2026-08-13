# Volume/Market Profile Edge Research — Roadmap

Goal: turn the concepts in those two chart types (footprint order flow + session-anchored
market profile) into quantifiable signals that can inform quoting/skew decisions in the
market-making system, not just discretionary chart reading.

This is scoped as a set of workstreams you can hand to separate coding agents in parallel,
with each phase producing an artifact the next phase consumes.

---

## Phase 0 — Data foundation (prerequisite for everything else)

Nothing below works without correctly reconstructed order flow and profile data at the
trade/tick level. This is the highest-leverage phase and should be done once, well.

**Agent tasks:**
1. **Trade-side classification (aggressor detection).** For each trade, determine whether
   it hit the bid or lifted the ask (Lee-Ready style, or exact if you have L2+trade feed
   with matching). Binance/Kraken both give `is_buyer_maker` flags — validate these are
   reliable at your granularity before trusting them.
2. **Footprint bar construction.** Build a table of per-price-level buy/sell volume,
   bucketed by bar type (time, volume, tick, or dollar bars) and bar size. Don't hardcode a
   single bar definition —
   tick/volume-based bars are activity-adaptive, so the effective time/volume span per bar
   varies a lot across sessions (thin Asia vs. busy CME open), and this interacts with signal
   quality. 300-tick and 9k-tick have both shown usable structure visually, so treat bar size
   as a parameter to sweep across a range (e.g. 500, 1k, 2.5k, 5k, 15k, 25k tick, plus volume
   and dollar bar equivalents) in Phase 2 rather than fixing it — stacked-imbalance signals in
   particular likely have a fairly narrow size band where they're clean before noise (too
   small) or dilution (too large) takes over, and that band may differ per signal type.
3. **Session segmentation.** Encode Asia/London/CME/NY session windows as a reusable
   calendar (with DST handling) so every downstream query can group by session.
4. **Volume profile computation.** For each session and each rolling/composite window:
   POC (point of control), VAH/VAL (value area high/low, standard 70% threshold —
   parameterize this), and the raw price-volume histogram.
5. **VWAP family.** Session VWAP (anchored at session open), rolling VWAP, and volume-weighted
   VWAP bands (stdev of price around VWAP, weighted by volume) — this is what the "cloud" in
   the Bybit chart likely is. Reproduce it precisely so you can validate against the chart.
6. **Delta reconstruction.** Cumulative and per-bar buy volume minus sell volume, at both
   the footprint-bar level and session level, matching the "Delta: -47.7k" style metric.
7. **Stacked-imbalance detector.** At the per-price-level granularity within each bar (bid
   vol | ask vol per price cell), flag imbalances where one side exceeds the other by a
   configurable ratio (e.g. 300%). Then detect *stacks* — N consecutive price levels flagged
   imbalanced in the same direction within the same bar or across adjacent bars. Store both
   the raw per-level flag and the derived stack length/direction as first-class fields — this
   is the "absorption cluster" pattern visible as red cell groupings in footprint charts, and
   it's precise enough to backtest directly rather than needing further definition in Phase 1.
   The imbalance ratio threshold and minimum stack length should both be left as parameters
   to sweep in Phase 2, not hardcoded.
8. **Open interest (and funding rate).** Pull OI at native exchange-reporting granularity
   (Binance/Kraken perp OI, plus funding rate since it's essentially free once OI is wired
   up) and treat it as a slower-moving conditioning variable, not something to resample down
   to tick/footprint-bar resolution. It doesn't replace delta as a directional signal — it
   disambiguates it: rising OI alongside directional delta implies new position-building,
   falling OI alongside the same delta implies covering/closing, and these two cases have
   different implications for how durable a move is. Also worth capturing purely as a
   inventory-risk input: OI extremes near value-area boundaries flag elevated squeeze/gap
   risk independent of any directional read. Cross-exchange OI aggregation is a scope call,
   not a Phase 0 requirement — start with your quoting venue's OI, extend later if warranted.
9. **Untested-zone tracker (nPOCs, gaps, tails).** These three are the same underlying
   pattern — an unfilled/unretested zone left behind by past price action that has a
   documented tendency to get revisited — so build one reusable framework rather than three
   ad hoc detectors:
   - **Naked POCs:** each session's POC gets added to a persistent list on session close;
     any later price action trading through that level marks it filled/removed. Track
     *only untested* POCs as live state, since the magnet effect is specifically about
     unretested levels, not POCs in general.
   - **Gaps:** detect price ranges between consecutive sessions/bars with no traded volume
     in between (a jump). Store as a zone with a fill/no-fill outcome once price returns.
   - **Tails / single prints:** the thin one-or-two-print edges at the top/bottom of a
     session's profile (visible as narrow spikes at the profile edges). Track separately
     from nPOCs even though the mechanism is related — tail fills ("shaving") are a distinct,
     documented behavior from POC magnet effects and should be evaluated on their own.
   For all three, store: zone creation time/price, session it originated from, and — once
   price revisits — time-to-fill and whether it was a full or partial fill. This turns "gaps
   tend to fill" from a chart-reading heuristic into a measurable base rate per zone type.

**Output:** a clean, queryable table set — profiles, VWAPs, delta, imbalance stacks,
OI/funding, untested zones (nPOC/gap/tail) — indexable by symbol, session, and time, that
all later phases read from. Store this spec as a short doc so agents in later phases don't
reinvent field names.

---

## Phase 1 — Hypothesis generation (research, not code first)

Before writing backtest code, write out the specific, falsifiable hypotheses this profile
data suggests. Have a research agent draft these, you prune/prioritize, then hand to Phase 2.
Candidates worth testing, roughly in order of relevance to market making specifically:

- **Value area as a liquidity/inventory-skew signal.** When price is near VAH/VAL of the
  prior session's composite profile, does realized volatility or adverse selection change?
  If quoting near VAL historically sees more one-sided (buy) aggressor flow, that's a skew
  signal, not just a directional one.
- **POC magnet / mean reversion.** Does price revert toward POC when it drifts away without
  volume confirmation (i.e., low participation moves away from POC tend to fail)? This
  matters for MM because it affects how aggressively you re-center quotes vs. lean into drift.
- **HVN/LVN as spread-width signals.** High-volume nodes (dense green clusters in your
  footprint chart) = historically absorbed liquidity = potentially safer to quote tight.
  Low-volume nodes = price moved through quickly = wider spreads / faster inventory turnover
  warranted when price transits these zones.
- **Session VWAP as an intraday fair-value anchor.** Does deviation from session VWAP predict
  short-horizon reversion better than a naive rolling mean? If so, it's a natural input to a
  fair-value/microprice model.
- **Untested-zone fill rates (nPOC / gap / tail).** For each zone type tracked in Phase 0,
  measure the actual base rate: what fraction get filled at all, over what horizon, and does
  fill probability decay with time/distance or stay roughly constant? Test the three zone
  types separately rather than pooling them — they're mechanistically different (POC magnet
  vs. a liquidity vacuum vs. edge-of-distribution rejection) and there's no reason to expect
  the same fill dynamics. This replaces "gaps tend to fill" as a chart heuristic with an
  actual measured probability and horizon, which is what a quoting decision needs.
- **Untested zones as skew/target inputs.** Conditional on an untested nPOC/gap/tail sitting
  within some distance of current price, does that meaningfully shift short-horizon drift
  toward it (beyond what session VWAP/POC proximity already explains)? This determines
  whether these zones add information on top of the more standard profile signals above, or
  are largely redundant with them.
- **Delta divergence.** Price makes a new high/low but cumulative delta doesn't confirm —
  does this precede reversals with enough reliability and lead time to act on, net of costs?
- **OI-conditioned delta/imbalance.** Does splitting the delta-divergence and stacked-imbalance
  hypotheses above by concurrent OI direction (rising = new positioning, falling = covering)
  improve their hit rate or reduce false positives? This is a conditioning layer on top of the
  two hypotheses above rather than a standalone signal, and should be tested as such — compare
  each signal's raw performance to its OI-conditioned subsets rather than treating OI as its
  own independent feature.
- **OI extremes near value-area boundaries as squeeze/gap risk.** When price sits at VAH/VAL
  with OI at a local extreme, does realized volatility or gap risk over the next N bars spike
  relative to the same price location with unremarkable OI? This is more of a spread-widening
  / inventory-risk input than a directional signal — evaluate it against tail risk, not mean edge.
- **Value area width as a volatility regime proxy.** Does VA range (the "VA Range: 340" style
  metric) forecast near-term realized vol better than a standard rolling-vol estimator? If
  so it's a direct input to spread sizing.
- **Stacked imbalance as an absorption/reversal signal.** When N consecutive price levels
  show one-sided imbalance (aggressive buying or selling hitting size at each level) without
  price continuing to move in that direction, this is a classic "absorption" read — passive
  size is soaking up aggression at that level. Test whether stacked-imbalance clusters predict
  short-horizon reversal or stall, conditioned on stack length and imbalance ratio. This is
  the most concretely defined hypothesis on this list — it graduates to backtesting with
  minimal further specification once Phase 0's detector is built.

Each hypothesis needs: the exact signal definition, the exact target (what you're predicting
— short-horizon return, adverse selection cost, fill probability, realized vol), and the
evaluation horizon. Vague chart-pattern intuition doesn't survive contact with a backtest —
force precision here.

---

## Phase 1B — Distributional / Bayesian fair-value modeling

This is a modeling framework rather than a single hypothesis, so it's worth scoping
separately. The idea: instead of treating POC/VAH/VAL as fixed point readings, treat each
session's volume profile as an empirical distribution over price and model it properly.

**Two distinct things this can mean — do both, in this order:**
1. **Distribution fitting (summarization).** Fit each session's profile to a small set of
   candidate shapes — normal, skew-normal, Student-t (for fat tails), and a Gaussian mixture
   — and pick empirically, per session/regime, rather than assuming normality because
   classical Market Profile theory does. The composite/merged profiles in your charts are
   visibly multimodal on trending days, so a mixture model (components naturally aligning
   with sessions or regime clusters you're already segmenting) is likely to outperform a
   single Gaussian, and forcing normality would average away the exact tail/multimodal
   structure the nPOC and tail work above is trying to capture. Use POC (or volume centroid)
   as the mean-analog and derive std dev from VA range under whichever shape wins — but
   validate that the classical "VA ≈ 70% ≈ ~1.04 std devs" relationship actually holds
   empirically for BTC rather than assuming it transfers from the equities context it
   originated in.
2. **Bayesian updating (the higher-value part).** Use the historical/composite distribution
   (or a distribution conditioned on similar past sessions — same weekday, similar vol
   regime) as a prior, then update it sequentially as today's session's volume prints arrive,
   producing a live posterior fair-value distribution. A Normal-Inverse-Gamma conjugate prior
   is a natural starting point if the per-session shape is close enough to normal; a mixture
   posterior otherwise. The posterior mean becomes a principled fair-value/microprice input;
   the posterior variance becomes a principled spread-width input that tightens as the
   session builds confidence and widens under thin/conflicting volume — a more defensible
   object than re-reading a static VAH/VAL band. Consider a hierarchical structure (shrink
   low-volume/holiday sessions toward a broader prior) so sparse sessions don't produce
   overconfident posteriors.

**Output:** a live-updating fair-value distribution (mean + credible interval) per session,
validated against the same Phase 2 backtesting discipline as everything else — this feeds
directly into the fair-value/microprice item under Phase 3 rather than replacing it.

---

## Phase 2 — Signal validation / backtesting

**Agent tasks:**
1. Build a lightweight, fast-iterating research harness (Python/Polars or DuckDB against the
   Phase 0 tables — don't reach for full C++ here, this is exploration, not production).
2. For each hypothesis: compute the signal historically, bucket/quantile it, and measure the
   actual forward relationship (not just correlation — look at the full conditional
   distribution, since MM cares about tail/adverse-selection risk as much as mean edge).
3. Explicitly test each signal against realistic transaction costs and against a naive
   baseline (e.g., does the VA-based skew beat a simple inventory-based skew you might
   already have?).
4. Treat bar type/size as a grid-search dimension alongside signal-specific parameters
   (imbalance ratio, stack length, etc.) rather than testing it once and fixing it — a
   signal's best parameters may shift depending on bar size, so sweep them jointly, and
   check whether the best bar size is stable across sessions/regimes or itself regime-dependent.
5. Kill anything that doesn't survive out-of-sample/walk-forward validation. Expect most of
   the Phase 1 list to die here — that's the point of doing this cheaply before touching the
   execution stack.

**Output:** a ranked shortlist of signals with measured effect size, decay horizon, and
computational cost — the only things that graduate to Phase 3.

---

## Phase 3 — Integration design (MM-specific)

Volume/market-profile signals in market making usually act on three levers, not on
directional bets directly:

- **Quote skew** — lean bid/ask based on where price sits relative to VA/POC/VWAP.
- **Spread width** — widen near LVNs / high VA-range regimes, tighten near HVNs / low VA-range.
- **Inventory management pace** — how aggressively to unwind inventory, informed by delta
  divergence or proximity to value-area boundaries (mean-reversion zones = safer to hold
  inventory briefly; trend-confirmed breakouts = flatten faster).

**Agent tasks:**
1. Define the exact interface these signals expose to the quoting logic (e.g., a skew
   multiplier and a spread multiplier, recomputed at whatever cadence the profile updates).
2. Decide compute placement: whatever supports the lowest latency for the hot-path parts
   of the signal (incremental profile/VWAP state updates), with anything needing a full
   lookback over session history precomputed and pushed down as a small state update rather
   than recomputed per tick.
3. Paper-trade / shadow-mode the signal against the live quoting engine before wiring it
   into actual skew decisions.

---

## Suggested agent split

If you're splitting this across parallel coding agents:
- **Agent A (data):** Phase 0 end-to-end — this blocks everyone else, prioritize it first.
- **Agent B (research):** Phase 1 hypothesis drafting + Phase 2 harness, once Phase 0's
  table spec is frozen (even before all data is backfilled, can start against a subset).
- **Agent C (infra):** Phase 3 interface + hot-path integration design, working from the
  Phase 2 shortlist once it exists — can start scaffolding the interface earlier in parallel.

Sequence strictly: don't let Phase 3 wiring start until at least one signal has cleared
Phase 2 validation — this is the step most likely to get skipped under time pressure, and
skipping it is how you end up trading noise dressed up as market structure.
