# HYPOTHESES (Phase 1 + 1B)

Falsifiable signal hypotheses for `mm_prof` Phase 2 validation. All field
names reference the frozen contract in [`PROFILE_DATA_SPEC.md`](PROFILE_DATA_SPEC.md).

**Stack note (later phases):** research transforms and signal kernels are
NumPy/Numba vectorized; Polars for Parquet I/O only; **no pandas**.

**Default research symbol:** `BTCUSDT`. Bar-type/size is a Phase 2 grid
dimension unless a hypothesis fixes it. Default imbalance params from the
spec (`ratio_threshold=3.0`, `min_stack_length=3`) are starting points,
sweepable in Phase 2.

**Convention:** “prior session” means the most recent closed row in
`session_metrics` with `session_end ≤ t0`. Forward returns use mid from
trade flow (`classified_trades.price` at the first trade with `ts ≥ t`)
unless noted. Costs = half-spread proxy from contemporaneous trade
dispersion or a fixed bps haircut documented in Phase 2.

---

## Phase 1 — Market-structure hypotheses

### H1 — Value-area location as inventory skew

**Claim:** Price location vs prior-session VAH/VAL predicts one-sided
aggressor flow (adverse selection), not just signed return.

| Field | Definition |
|-------|------------|
| **Signal** | At event time `t0` (session open or N-bar grid), take prior closed `session_metrics` row. Let `mid =` last `classified_trades.price` with `ts < t0`. Define normalized location \( z_{\mathrm{VA}} = (mid - val) / (vah - val) \) using that row’s `val`, `vah` (require `vah > val`). Bucket: `below_val` (\(z < 0\)), `lower_va` (\([0,0.25)\)), `mid_va` (\([0.25,0.75]\)), `upper_va` (\((0.75,1]\)), `above_vah` (\(z > 1\)). Optional continuous signal: \(z_{\mathrm{VA}}\). |
| **Target** | (a) Net aggressor imbalance over horizon: \(\sum\) `aggressor_side` × `quantity` / \(\sum\) `quantity` on `classified_trades` in \([t0, t0+H)\). (b) Realized abs return \(|r_H|\). (c) Adverse-selection proxy: signed mid move against the quote side implied by inventory lean toward VA center. |
| **Horizon** | \(H \in \{5\,\mathrm{min},\,15\,\mathrm{min},\,1\,\mathrm{h}\}\) wall-clock from `t0`; also one full following session (`session_metrics.session_end − session_start`). |
| **Falsify if** | Conditional mean of (a) in `below_val` vs `above_vah` is not opposite-signed (or effect size < cost), **and** |E[r_H \| bucket] − E[r_H]| fails walk-forward OOS vs naive inventory/no-VA skew baseline at the same horizons. |

---

### H2 — POC magnet under low participation

**Claim:** Drift away from prior-session POC without volume confirmation
mean-reverts toward POC more than high-participation drift.

| Field | Definition |
|-------|------------|
| **Signal** | Prior `session_metrics.poc`. At `t0`, \( d = (mid - poc) / poc \). Participation: volume in a lookback window \(L\) (e.g. 15 min) / same-length median session volume rate from `session_metrics.total_volume` / session duration. Flag `low_part` when participation ≤ bottom tercile; `high_part` top tercile. Signal strength: \(|d|\) × `low_part` indicator (or interact \(d\) with participation tercile). |
| **Target** | Signed reversion toward POC: \( r^{\mathrm{poc}}_H = -(mid_{t0+H} - mid_{t0}) \cdot \mathrm{sign}(mid_{t0} - poc) \) (positive = moved toward POC). Also hit rate of touching `poc` within \(H\). |
| **Horizon** | \(H \in \{15\,\mathrm{min},\,1\,\mathrm{h},\,\) remainder of current session\(\}\). |
| **Falsify if** | E[\(r^{\mathrm{poc}}_H\) \| large \(|d|\), `low_part`] ≤ E[\(r^{\mathrm{poc}}_H\) \| same \(|d|\), `high_part`] (no low-participation premium), or reversion edge ≤ cost + fails vs distance-to-session-VWAP control. |

---

### H3 — HVN / LVN as spread-width regime

**Claim:** Local histogram density predicts short-horizon transit risk;
HVN → tighter justified spread, LVN → wider.

| Field | Definition |
|-------|------------|
| **Signal** | From `profile_histogram` for prior (or rolling) `profile_id` (= `session_id` for session profiles): at price \(p\), node volume `volume`. Normalize \( v_n = volume / \mathrm{median}(volume) \) over the profile. **HVN:** \(v_n ≥ Q_{80}\); **LVN:** \(v_n ≤ Q_{20}\) (and optionally single-print tails). At `t0`, classify current mid’s nearest histogram bin. |
| **Target** | (a) Realized range over \(H\): \((\max price - \min price)/mid\) on `classified_trades` in \([t0,t0+H)\). (b) Absolute mid return \(|r_H|\). (c) Time spent in bin / transit speed (bars to leave ±1 tick cluster). |
| **Horizon** | \(H \in \{1\,\mathrm{min},\,5\,\mathrm{min},\,15\,\mathrm{min}\}\) and next \(K\) footprint bars (`bar_delta.bar_index`). |
| **Falsify if** | E[range_H \| LVN] ≤ E[range_H \| HVN] after controlling for prior-session `vwap_std` and VA width, or HVN/LVN spread-multiplier recommendation does not beat a flat-spread baseline on adverse-selection cost OOS. |

---

### H4 — Session VWAP deviation as fair-value anchor

**Claim:** Distance to live/prior session VWAP predicts short-horizon
reversion better than a naive rolling mean of the same length.

| Field | Definition |
|-------|------------|
| **Signal** | Use `session_metrics.vwap`, `vwap_std` for the **current** open session (as-of last completed update at `t0`), or prior session if testing post-close. \( z_{\mathrm{vwap}} = (mid - vwap) / vwap_std \) (require `vwap_std > 0`). Baseline control: \( z_{\mathrm{roll}} = (mid - \mu_L)/\sigma_L \) from equal-length trailing trade mid mean/std. |
| **Target** | Reversion return \( r^{\mathrm{vwap}}_H = -(mid_{t0+H}-mid_{t0})\cdot\mathrm{sign}(z_{\mathrm{vwap}}) \). Also P(touch `vwap` within \(H\)). |
| **Horizon** | \(H \in \{5\,\mathrm{min},\,15\,\mathrm{min},\,1\,\mathrm{h}\}\); band test vs `vwap_upper_1` / `vwap_lower_1` crossings. |
| **Falsify if** | Incremental R² / information coefficient of \(z_{\mathrm{vwap}}\) over \(z_{\mathrm{roll}}\) is ≤ 0 OOS, or mean \(r^{\mathrm{vwap}}_H\) ≤ cost at all listed horizons. |

---

### H5 — Untested-zone fill rates (nPOC / gap / tail)

**Claim:** Fill probability, time-to-fill, and decay differ by
`untested_zones.zone_type`; pool-all-zones heuristics are wrong.

| Field | Definition |
|-------|------------|
| **Signal** | Each row in `untested_zones` at `create_ts`. Features: `zone_type` ∈ {`npoc`,`gap`,`tail`}, zone mid \((price_low+price_high)/2\), width, `origin_session_name`, distance from create-time mid. Survival covariates: time since `create_ts`, min distance of subsequent trades to \([price_low, price_high]\). |
| **Target** | (a) P(`fill_status` ∈ {`partial`,`full`} within horizon). (b) P(`fill_status`=`full`). (c) Time-to-fill: `fill_ts - create_ts` conditional on `fill_ts ≥ 0`. (d) `fill_fraction` distribution. Estimate **separately per** `zone_type`. |
| **Horizon** | Calendar: 1h, 4h, 1 session, 1 trading day, 5 trading days from `create_ts`. Right-censor if still `untested` at horizon end. |
| **Falsify if** | Per-type fill rates are statistically indistinguishable (same Kaplan–Meier / logistic curve within CI) **and** none exceed a distance-matched random-level placebo fill rate at the same horizons. |

---

### H6 — Untested zones as skew / drift targets

**Claim:** A live untested zone near price adds short-horizon drift
toward the zone beyond what VA/POC/VWAP proximity already explains.

| Field | Definition |
|-------|------------|
| **Signal** | At `t0`, active zones: `untested_zones` with `fill_status`=`untested` (or `partial`) and `create_ts ≤ t0`. Let nearest zone center \(c\), signed distance \(d_z = (c - mid)/mid\). Require \(|d_z| ≤ D\) (sweep \(D \in \{10,25,50\}\) bps). Signal: \(d_z\) (or −sign toward zone). Controls: \(z_{\mathrm{VA}}\) (H1), distance to prior `poc`, \(z_{\mathrm{vwap}}\) (H4). |
| **Target** | Drift toward zone: \( r^{z}_H = (mid_{t0+H}-mid_{t0})\cdot\mathrm{sign}(c-mid_{t0}) \). Incremental: residual of \(r^{z}_H\) after regressing on H1/H2/H4 controls. |
| **Horizon** | \(H \in \{15\,\mathrm{min},\,1\,\mathrm{h},\,\) until zone `fill_ts` or session end\(\}\). |
| **Falsify if** | Partial residual effect of \(d_z\) is insignificant OOS (p / effect size after costs), or nested model with zone term does not improve log-likelihood / IC vs VA+POC+VWAP-only model. |

---

### H7 — Delta divergence vs price extremes

**Claim:** Price extremes unconfirmed by cumulative delta precede
reversals with usable lead time net of costs.

| Field | Definition |
|-------|------------|
| **Signal** | On `bar_delta` for chosen `bar_type`/`bar_size`: price extreme = mid (last trade in bar) makes N-bar high (low). Divergence long: new N-bar high **and** `cum_delta` < max(`cum_delta`) over the same N bars (failure to confirm). Divergence short: symmetric for lows. Strength: gap between price percentile and `cum_delta` percentile over the window. Default sweep: N ∈ {10,20,50} bars; tick sizes from spec defaults. |
| **Target** | Reversal return over next M bars: opposite to the extreme’s direction. Also stall: \|forward return\| below baseline. Primary: signed M-bar return favoring fade. |
| **Horizon** | Forward M ∈ {3,5,10,20} bars (bar clock); wall-clock twin: 5–30 min. |
| **Falsify if** | Fade edge ≤ 0 after costs vs (i) price-extreme-only and (ii) `bar_delta`-sign-only baselines, OOS across ≥2 bar sizes. |

---

### H8 — OI-conditioned delta / imbalance (conditioning layer)

**Claim:** Concurrent OI direction splits H7 and H11 into durable
(position-building) vs fragile (covering) regimes.

| Field | Definition |
|-------|------------|
| **Signal** | Join latest `open_interest` row with `ts ≤ t0` (native cadence; **do not** resample). OI change: \(\Delta\mathrm{OI} = \) `sum_open_interest` − prior print’s `sum_open_interest` (or over fixed lookback of native prints). Regime: `OI_up` (\(\Delta\mathrm{OI}>0\)), `OI_down` (\(\Delta\mathrm{OI}<0\)), `OI_flat` (else / small ε). Apply as partition on H7 divergence events and H11 stack events (same signal defs). Optional: condition also on `funding.funding_rate` sign. |
| **Target** | Same targets as H7 / H11, reported **within** each OI regime. Metric: lift = hit-rate or mean edge in `OI_up` vs `OI_down` vs unconditional. |
| **Horizon** | Identical to parent hypothesis (H7 / H11). |
| **Falsify if** | Stratified performance does not improve parent ROC/PR or mean edge vs unconditional (no significant interaction), after multiple-testing control across parent params. |

---

### H9 — OI extremes at VA boundaries → squeeze / gap risk

**Claim:** Price at VAH/VAL with extreme OI elevates short-horizon vol /
gap risk (spread/inventory input, not directional edge).

| Field | Definition |
|-------|------------|
| **Signal** | Prior or current `session_metrics`: price near boundary if mid within ε of `vah` or `val` (ε sweep: 5–20 bps of mid, or inside outer 10% of VA by \(z_{\mathrm{VA}}\)). OI extreme: `sum_open_interest` or `sum_open_interest_value` ≥ \(Q_{90}\) (or ≤ \(Q_{10}\)) of trailing R native prints in `open_interest`. Signal = `at_VA_bound` ∧ `OI_extreme`. |
| **Target** | Tail risk, not mean return: (a) realized range / \(|r_H|\) quantiles (P90/P95). (b) Gap proxy: abs open-to-open or max adverse excursion over \(H\). (c) Optional: liquidation notional from `liquidationSnapshot` in window. |
| **Horizon** | \(H \in \{15\,\mathrm{min},\,1\,\mathrm{h},\,\) remainder of session\(\}\). |
| **Falsify if** | Upper-tail range given signal ≤ upper-tail range given `at_VA_bound` alone (OI adds nothing), or ≤ `OI_extreme` alone away from VA, OOS. |

---

### H10 — Value-area width → near-term volatility

**Claim:** Prior-session VA width forecasts realized vol better than a
standard rolling-vol estimator of matched lookback.

| Field | Definition |
|-------|------------|
| **Signal** | From prior `session_metrics`: \( w = (vah - val) / poc \) (or `/ vwap`). Also raw `vah - val`. Baseline: rolling realized vol \(\sigma_L\) from returns over lookback equal to prior session duration (or fixed 1h/4h). |
| **Target** | Realized vol over next session or next \(H\): e.g. \(\sqrt{\sum r_i^2}\) on bar or trade returns; also next session’s own `(vah-val)/poc` as a slower target. |
| **Horizon** | Next full session; also \(H \in \{1\,\mathrm{h},\,4\,\mathrm{h}\}\) intraday. |
| **Falsify if** | Out-of-sample MSE / QLIKE of forecasting \(\sigma_{fwd}\) with \(w\) is not better than with \(\sigma_L\) alone, and a nested model (\(w + \sigma_L\)) shows insignificant coefficient on \(w\). |

---

### H11 — Stacked imbalance absorption / reversal

**Claim:** Stacked one-sided imbalances without continuation imply
absorption and short-horizon reversal or stall.

| Field | Definition |
|-------|------------|
| **Signal** | From `imbalance_levels`: event when `stack_length ≥ min_stack_length` and `stack_id` is set, with `stack_direction` ∈ {`buy`,`sell`}. Location: stack price band (min/max `price` in stack). **Absorption filter:** over the next J bars, price fails to make a new extreme in `stack_direction` (buy stack → no new high by ≥ δ ticks/bps), while aggression continues or stall in `bar_delta.bar_delta` sign. Params sweep: `imbalance_ratio` threshold, `min_stack_length`, J, δ; `bar_type`/`bar_size` grid. |
| **Target** | (a) Reversal: return over M bars opposite `stack_direction`. (b) Stall: \|return\| < baseline quantile. Primary MM-relevant: adverse-selection / inventory if leaning with stack vs fading. |
| **Horizon** | M ∈ {3,5,10} bars after stack completion (`bar_end` of last level in stack); wall-clock 1–15 min twin. |
| **Falsify if** | Mean fade edge ≤ 0 after costs for all param cells that pass in-sample multiplicity, or absorption-filtered stacks do not outperform raw `stack_length` events without the continuation-failure filter. |

---

## Phase 1B — Distributional / Bayesian fair value

Not a single edge bet: a modeling stack whose outputs (posterior mean /
variance) are validated with the same Phase 2 discipline as H1–H11
(targets: short-horizon residual return vs posterior mean; calibration of
credible intervals vs realized range).

### H1B.1 — Session profile distribution fit order

**Fit order (mandatory):** for each `profile_id` / session histogram
(`profile_histogram.price`, `profile_histogram.volume` as weights):

1. **Normal**
2. **Skew-normal**
3. **Student-t**
4. **Gaussian mixture (GMM)** (K swept, e.g. 2–4)

| Field | Definition |
|-------|------------|
| **Signal / model** | Weighted MLE or EM on the discrete price support. Select per session/regime by held-out weighted log-likelihood / BIC. Map classical anchors: location ↔ `session_metrics.poc` or volume centroid; scale ↔ function of `(vah−val)`. Empirically test whether VA 70% (`value_area_fraction=0.70`) ≈ 1.04σ under the winning family for BTC (do **not** assume equities Market Profile constants). |
| **Target** | In-session / next-horizon density calibration: PIT of future trade prices under fitted CDF; CRPS; VA coverage frequency (fraction of volume/time inside model-implied 70% HPD vs empirical `vah`/`val`). |
| **Horizon** | Fit on session so far or full prior session; score on remainder of session or next session. |
| **Falsify if** | Normal wins BIC/holdout on most sessions **and** GMM never improves CRPS on multimodal/trend days; or classical VA↔σ mapping errors are smaller under forced-normal than under selected model (selection adds no value). |

### H1B.2 — Bayesian session update

**After** shape selection (or mixture if GMM wins): treat historical /
composite / similar-session distribution as **prior**; update sequentially
as the current session’s `profile_histogram` (or trade volume at price)
arrives.

| Field | Definition |
|-------|------------|
| **Signal / model** | Prior: pooled histograms from similar sessions (same `session_name`, weekday, vol regime via prior `vwap_std` or VA width). If approximately normal: Normal-Inverse-Gamma conjugate update on (μ, σ²). If mixture: Dirichlet / online EM or collapsed Gibbs with hierarchical shrink of sparse sessions toward the grand prior. Emit posterior mean μ_t (fair value) and posterior variance / credible interval width σ²_t (spread input). |
| **Target** | (a) Residual return vs μ_t over short H (should be hard to predict if μ_t is good FV). (b) Interval calibration: fraction of mid path inside 50%/90% posterior bands. (c) Spread utility: using σ_t as width multiplier vs static `vwap_std` / H10 VA-width. |
| **Horizon** | Update cadence: each footprint bar or fixed clock (e.g. 1 min). Score H ∈ {5,15,60} min ahead within session. |
| **Falsify if** | Posterior mean does not beat prior-session `vwap` / `poc` as FV (IC / RMSE), **or** posterior intervals are miscalibrated worse than empirical VWAP±k·`vwap_std` bands, OOS. |

---

## Phase 2 evaluation contract (shared)

For every hypothesis above:

1. Bucket or quantile the signal; report **full conditional forward
   distribution**, not only the mean.
2. Net of explicit costs; compare to the named naive baseline.
3. Walk-forward OOS; kill failures.
4. Jointly sweep `bar_type` / `bar_size` where the signal uses
   `footprint_levels`, `bar_delta`, or `imbalance_levels`.
5. Survivors only → `RESULTS.md` shortlist (effect size, decay horizon,
   compute cost).

---

## Index

| ID | Theme | Primary tables |
|----|--------|----------------|
| H1 | VA skew | `session_metrics`, `classified_trades` |
| H2 | POC magnet | `session_metrics`, `classified_trades` |
| H3 | HVN/LVN spreads | `profile_histogram` |
| H4 | Session VWAP | `session_metrics` |
| H5 | Untested-zone fill rates | `untested_zones` |
| H6 | Zones as skew | `untested_zones`, `session_metrics` |
| H7 | Delta divergence | `bar_delta` |
| H8 | OI-conditioned delta/imbalance | `open_interest`, H7/H11 |
| H9 | OI@VA squeeze risk | `open_interest`, `session_metrics` |
| H10 | VA width → vol | `session_metrics` |
| H11 | Stacked imbalance absorption | `imbalance_levels`, `bar_delta` |
| H1B.1 | Dist. fit order | `profile_histogram`, `session_metrics` |
| H1B.2 | Bayesian session update | `profile_histogram`, priors from `session_metrics` |

**Count:** 11 Phase-1 hypotheses + 2 Phase-1B modeling hypotheses = **13**.
