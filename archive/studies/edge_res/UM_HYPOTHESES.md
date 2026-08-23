# UM May 2025 executable hypothesis pre-registration

This document is a pre-registration, not a performance claim.  It applies **only** to the materialized `data/um/runs/may-2025` run: `BTCUSDT`, `[2025-05-01T00:00:00Z, 2025-05-28T00:00:00Z)`.  The manifest records 35,104,434 rows each in `normalized_trades` and `classified_trades`, 1,832,083 `profile_histogram` rows, 108 `session_metrics` rows, 765,660 relative-depth rows, and 14,219,031 `footprint_levels` rows.  `best_bid` and `best_ask` are null for every row in both trade tables.  `liquidation_coverage` records `availability=missing` and zero liquidation rows.  Nothing below asserts a result.

## Common data and test protocol

All times are UTC.  Decision times are whole-minute `t` for which all required inputs are strictly earlier than `t`; no input is forward-filled.  Let `P(t)` be `normalized_trades.price` from the unique greatest-`ts` trade in `[t-60s,t)`; exclude a tied greatest timestamp, non-finite/non-positive prices, and any observation lacking every required minute close.  Define

```
RV900(t) = sqrt(sum(j=1..15, log(P(t+60j)/P(t+60(j-1)))^2)).
I60(t)   = (B-S)/(B+S),
```

where `B` and `S` are respectively buy and sell `classified_trades.quantity` in `[t,t+60s)`; exclude `B+S <= 0`.  `RV900` requires all 16 closes.  The volatility control is

```
sigma300(t) = sqrt(sum(j=1..5, log(P(t-60j)/P(t-60(j-1)))^2)).
```

and likewise requires six valid closes.

Split the 27 complete UTC days into chronological blocks `B1=May 1--5`, `B2=May 6--10`, `B3=May 11--15`, `B4=May 16--21`, and `B5=May 22--27`.  Use folds 3--5: `B1..B(k-2)` train, `B(k-1)` validation (only for eligibility/missingness checks), and `Bk` untouched test.  Remove train/validation observations whose target interval overlaps the next block and impose a 900-second embargo.  Score cut points and controls are fitted from train only; validation never selects a feature, sign, or threshold.

For an `RV900` candidate, fit `RV900 ~ 1 + sigma300` on eligible train rows and use the test residual as the controlled target.  For `I60`, fit `I60 ~ 1 + sigma300` identically.  In each fold, form score deciles using train-only nearest-rank cut points; the controlled contrast is `Delta = mean(residual | top decile) - mean(residual | bottom decile)`.

The null has 1,000 deterministic permutations (seed `20260810`, with candidate/fold/replicate used as the stream key): split each test day into non-overlapping 30-minute blocks, retain observations within each block, and permute whole score blocks within that day.  The confidence interval is the percentile 95% moving-block bootstrap (1,000 resamples, same block definition and stream key).  A fold is evaluable only when each tail contains observations from at least 20 distinct 30-minute blocks.  A candidate is **promoted** only when all three folds are evaluable, the concatenated-test `Delta > 0`, its 95% bootstrap lower bound is positive, `Delta` exceeds the null 95th percentile, and at least two fold contrasts are positive.  Failure of an evaluable gate rejects it; an unevaluable candidate is **inconclusive and not promotable**, not a negative result.  Report sample counts, tail block counts, fold contrasts, and the unadjusted target distributions.

## Original seven families

### 1. Prior/composite value-area location — unavailable

The original feature and its marketable forward-return target require a contemporaneous valid BBO/midpoint and `G_60`.  `normalized_trades.best_bid` and `.best_ask` are entirely null in this run.  Do not substitute the last trade price or infer a fill.  **Missing dependency:** valid BBO snapshots at decision and horizon times (plus fee schedule if gross execution is later assessed).

### 2. POC magnet with participation confirmation — unavailable

The prior `session_metrics.poc` and trade volume exist, but the specified passive adverse-selection target requires BBO and passive-fill pricing.  **Missing dependency:** valid BBO snapshots and a predeclared passive-fill/fee model.  Trade price is not a replacement.

### 3. HVN/LVN location to forward RV — executable, priority 3

**Sources:** `profile_histogram(symbol, profile_id, profile_start, profile_end, price, volume)` and `normalized_trades(symbol, ts, price)`.

At `t`, select the unique latest `(profile_id, profile_start, profile_end)` group with `profile_end < t`; exclude a tie.  Retain positive finite-volume rows.  With their volumes sorted ascending as `v_1,...,v_n`, set `Q_p=v_ceiling(p*n)`.  Prices whose volume is at least `Q_.75` are HVNs and those at most `Q_.25` are LVNs.  Let `h` and `l` be the respective node prices nearest `P(t)` (distance ties choose the lower price), and let `A=max(price)-min(price)` over retained rows.  Exclude missing nodes or `A<=0`; define

```
x_HL(t) = (abs(P(t)-h) - abs(P(t)-l)) / A.
```

Higher scores mean nearer an LVN.  Target `RV900(t)` and apply the common fold, control, null, bootstrap, and promotion rule.

### 4. Session VWAP deviation — unavailable

The trade-derived session VWAP can be calculated, but the original mean-reversion feature is tested on `G_60` and needs a valid BBO/midpoint.  **Missing dependency:** valid BBO snapshots at both endpoints and taker-fee configuration.  No directional PnL may be inferred from trade prices.

### 5. Cross-session profile gap/overlap — unavailable

`session_metrics.val/vah` and early-session trades exist, but the stated opening-gap, direction, and `G_1500` target require BBO/midpoint at the session opening and horizon.  **Missing dependency:** valid BBO snapshots at those times and taker fees.  Do not replace the opening midpoint with a trade.

### 6. Cumulative-delta divergence to future imbalance — executable, priority 2

**Sources:** `classified_trades(symbol, ts, quantity, aggressor_side, classification_source)` and `normalized_trades(symbol, ts, price)`; the former is produced from UM aggregate trades and includes the exchange-flag classification.

For each minute ending at `u`, use classified trades in `[u-60s,u)`: `f(u)=(buy_volume-sell_volume)/(buy_volume+sell_volume)` and `r(u)=log(P(u)/P(u-60s))`.  Exclude a nonpositive denominator or invalid price.  `mean_20` and `sd_20` use the preceding 20 complete eligible minutes, exclude the current minute, and require 20 finite values and positive population standard deviation.  Define

```
x_CD(t) = (f(t)-mean_20(f))/sd_20(f) - (r(t)-mean_20(r))/sd_20(r).
```

The target is `I60(t)`.  The classification-quality diagnostic, reported but not selected on, is `e60=exchange_flag_quantity/(buy_volume+sell_volume)` in `[t-60s,t)`.  Apply the common protocol; positive `Delta` is the predeclared direction.

### 7. Value-area-width regime to forward RV — executable but low-information, priority 4

**Sources:** `session_metrics(symbol, session_name, session_start, session_end, val, vah, vwap, total_volume)` and `normalized_trades(symbol, ts, price)`.

For a current session `S`, let `S-` be the immediately preceding completed session with the same `session_name`, and retain only the first 30 minutes of `S`.  Set `w=(S-.vah-S-.val)/S-.vwap`.  Let `w_j` be the analogous width for the 20 immediately preceding same-name completed sessions before `S-`; require all 20 and require every numerator, denominator, and width finite and positive.  Define `x_VAW=log(w/median(w_1,...,w_20))`; target `RV900(t)`.

The common protocol applies.  This run has only 27 occurrences of each session name, so the 20-session history makes `B3` and normally `B4` unable to provide train-fitted score tails; it may be computed where history exists but cannot be promoted unless all common fold/sample gates are actually met.  This is an availability/sample limitation, not a performance inference.

## Additional UM-only candidate: relative depth shock/imbalance to forward RV — executable, priority 1

**Source:** `depth(symbol, ts, percentage, depth, notional)`, whose manifest declares `relative_percentage_levels`; use only `depth`, not an implied quoted price.  At `t`, take the unique latest complete snapshot with `ts<t` and age at most 60 seconds: it must contain exactly one finite nonnegative `depth` for every percentage in `{-5,-4,-3,-2,-1,1,2,3,4,5}`.  Define

```
Dminus = sum(depth at -5..-1);  Dplus = sum(depth at +1..+5)
D = Dminus + Dplus;             b = (Dplus-Dminus)/D.
```

Exclude `D<=0`.  From the 20 preceding eligible minute snapshots, require finite `abs(b)` and `log(D)` values and positive population standard deviations.  Let `z_b` standardize `abs(b)` by that preceding window and let `z_D` standardize `log(D)` likewise; define the one predeclared score

```
x_depth(t) = (z_b(t) + abs(z_D(t))) / 2.
```

Target `RV900(t)`.  Apply the common protocol and its positive-contrast gate.  This tests volatility association only; relative levels are not BBO, cannot establish liquidity, and cannot justify an execution/PnL claim.

## Liquidation reversion — unavailable

No liquidation hypothesis may be tested from this run: `liquidation_coverage.parquet` explicitly says `missing` with zero rows for the entire range.  **Missing dependency:** timestamped UM liquidation events (side, quantity/notional, and complete coverage) spanning both the feature and target windows.  It must not be proxied by classified trades or depth.

No BBO-dependent, directional-PnL, liquidity, or liquidation result is authorized by this document.
