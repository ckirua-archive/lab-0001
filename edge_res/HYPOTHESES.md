# Market-profile signal research specification

This is a **pre-registration**, not a claim of performance. All timestamps and splits are UTC. An observation is eligible only when every stated input exists strictly before its decision time `t`; a session-derived input is eligible only when `session_end < t`. Do not forward-fill a missing level, quote, or trade.

## Common definitions

Use a 60-second UTC bar ending at `t` (the half-open interval `[t-60s,t)`). `P(t)` is the `trades.price` from the unique trade with greatest `ts` in that bar; exclude tied latest timestamps. When a quote is required, select `Q(t)` as the unique trade with greatest `ts < t` and `best_bid < best_ask`; exclude tied latest timestamps and retain the observation only if `Q(t).ts` is no older than 2 seconds. Define `M(t)=(Q(t).best_bid+Q(t).best_ask)/2`. Every price used as a denominator or logarithm argument must be finite and positive. Let `R_h(t)=log(M(t+h)/M(t))`, where `M(t+h)` is obtained by the same rule. The current session state `J(t)=(session_name,session_start)` is derived by applying a predeclared UTC session calendar fixed before splitting; it is not read from a current `session_metrics` row. A prior session is the unique completed `session_metrics` row for the same `symbol` and `J(t).session_name` with greatest `session_end < t`; call it `S-`.

For completed sessions `S-1,...,S-K` (`K=min(5, available)`), ordered from most to least recent before `t` and each with positive, finite `total_volume`, `val`, `vah`, and `poc`, define the volume-weighted composite:

```
VALc = sum(total_volume * val) / sum(total_volume)
VAHc = sum(total_volume * vah) / sum(total_volume)
POCc = sum(total_volume * poc) / sum(total_volume)
```

Set `W=VAHc-VALc`; exclude a computation with a non-positive denominator or `W <= 0`. `mean_20(x)`, `median_20(x)`, and `sd_20(x)` use the preceding 20 completed 60-second bars, excluding the current bar, and require 20 finite observations; `mean_20` is their arithmetic mean and `sd_20` their population standard deviation, which must be positive.

The 60-second future aggressor imbalance is `I60(t)=(B-S)/(B+S)`, where `B` and `S` are respectively sums of `classified_trades.quantity` with `aggressor_side=buy` and `sell` in `[t,t+60s)`; exclude `B+S <= 0`. The 15-minute realized volatility is

```
RV900(t) = sqrt(sum_{j=1..15} log(P(t+60j)/P(t+60(j-1)))^2),
```

requiring all 16 minute-end prices.

### Quote, cost, and comparator rules

`M`, `R_h`, and adverse selection require non-null `best_bid` and `best_ask`, which are nullable fields **inside the frozen `trades` schema**; no separate quote feed or provided `mid` field is assumed. They cannot be evaluated where those fields are absent or stale. Actual fills and the market maker's signed inventory are **outside** the frozen schema.

For every directional forward-return result, report both the gross midpoint return `d*R_h(t)` and its exact marketable round-trip counterpart:

```
G_h(t,+1) = Q(t+h).best_bid*(1-f_t) / (Q(t).best_ask*(1+f_t)) - 1
G_h(t,-1) = Q(t).best_bid*(1-f_t) / (Q(t+h).best_ask*(1+f_t)) - 1
```

`d=+1` is long, `d=-1` short, and `f_t` is a predeclared venue/symbol one-way taker fee as a fraction of each leg's notional, with `0 <= f_t < 1`. For a hypothetical passive fill, use `AS_h(t,d)=-d*(M(t+h)-M(t))/M(t)+f_m`, with predeclared net passive fee `f_m` (negative for a rebate). `RV900` and `I60` are predictive targets rather than executions; show their conditional distributions without deducted costs, and use `G` if turning them into a directional rule.

Every signal is compared with (1) a null made by permuting its score `x` (and its paired direction `d`, when directional) in contiguous non-overlapping 30-minute blocks within each `symbol` and `session_name` in training data (fixed seed 20260810), and (2) a target-specific naive control. For `G_h` and `AS_h`, use `target ~ 1 + I_norm + sigma_300`; for `RV900` and `I60`, use `target ~ 1 + sigma_300`, where `I_norm` is signed strategy inventory divided by configured maximum inventory and `sigma_300=sqrt(sum_{j=1..5} log(P(t-60j)/P(t-60(j-1)))^2)`. `I_norm` requires the maker's external ledger; if unavailable, use the rolling-vol-only version of the directional control and label the inventory comparison unavailable. All controls require the stated finite, positive prices and are fit on training data only.

For each test fold, derive decile and tertile cut points from preceding training data only. Report count, mean, median, and 10th/25th/75th/90th percentiles of the named target in each nonempty decile. Bucket additionally by `symbol`, `session_name`, and tertiles of `sigma_300`; never pool symbols before computing returns or quantiles.

## Seven candidate signals

### 1. Prior/composite value-area location

**Inputs:** `session_metrics.symbol`, `session_name`, `session_end`, `val`, `vah`, `poc`, `total_volume`; `trades.ts`, `best_bid`, `best_ask`.

With `C=(VALc+VAHc)/2`, define location `x1=(M(t)-C)/(W/2)`, score `abs(x1)`, and direction `d1=-sign(x1)` (exclude `x1=0`). This tests edge-of-composite mean reversion. Target: `G_60(t,d1)`, conditioned on `M(t)` being below, inside, or above `[VALc,VAHc]`. Apply the common null, inventory/rolling-vol control, and costs. **Falsify:** top-score-decile mean `G_60` is less than or equal to the bottom decile, or its controlled 95% moving-block-bootstrap interval (30-minute blocks, seed 20260810) includes zero.

### 2. POC magnet with participation confirmation

**Inputs:** prior `session_metrics.poc`, `session_end`, `symbol`, `session_name`; `trades.ts`, `quantity`, `best_bid`, `best_ask`.

Let `q60=sum(quantity)` in `[t-60s,t)`, `Qmed=median_20(q60)`, and `z=abs(M(t)-S-.poc)/M(t)`. Define `x2=1[z<=0.0025]*min(q60/Qmed,2)*(1-z/0.0025)` and `d2=sign(S-.poc-M(t))`; exclude zero direction and zero `Qmed`. The target is `AS_30(t,d2)`: the cost of a passive quote on the POC side. Bucket by `x2` decile and `q60/Qmed` in `[0,1)`, `[1,1.5)`, `[1.5,infinity)`. Apply common null, controls, and passive-fee treatment. **Falsify:** top-decile mean `AS_30` is not lower than bottom-decile mean, or its controlled interval includes zero reduction.

### 3. HVN/LVN location

**Inputs:** `profile_histogram.symbol`, `profile_id`, `profile_start`, `profile_end`, `price`, `volume`; `trades.ts`, `price`.

Group `profile_histogram` rows by `(profile_id,profile_start,profile_end)` for the symbol and select the unique group with greatest `profile_end < t`; exclude ties for greatest `profile_end`. Among its positive-volume rows, sort `volume` ascending as `v_1,...,v_n` and define the nearest-rank percentile `Q_p=v_{ceil(p*n)}`. Prices with `volume >= Q_.75` are HVNs and those with `volume <= Q_.25` are LVNs. Let `h` and `l` be the nearest HVN and LVN prices to `P(t)` (ties choose the lower price), and let `A=max(price)-min(price)` over those positive-volume rows; exclude `A <= 0`. Define `x3=(abs(P(t)-h)-abs(P(t)-l))/A`; higher values are nearer an LVN. Target: `RV900(t)`. Bucket by `x3` decile. There is no execution cost on this volatility target; a directional conversion must use `G`. **Falsify:** top-decile mean `RV900` is not greater than bottom-decile mean, or its controlled block-bootstrap interval includes zero difference.

### 4. Session VWAP deviation

**Inputs:** derived current-session state `J(t)`; `trades.symbol`, `ts`, `price`, `quantity`, `best_bid`, `best_ask`.

Let `T=[J(t).session_start,t)` and, over trades in `T`, define `V=sum(quantity)`, `vwap_t=sum(quantity*price)/V`, and `vwap_std_t=sqrt(sum(quantity*(price-vwap_t)^2)/V)`. Exclude `V <= 0` or `vwap_std_t <= 0`; define `zv=(M(t)-vwap_t)/vwap_std_t`, `x4=abs(zv)`, and `d4=-sign(zv)`, excluding zero direction. Target: `G_60(t,d4)`. Bucket by signed VWAP-deviation bands `[-infinity,-1)`, `[-1,0)`, `(0,1]`, `(1,infinity)` and by `x4` decile. All current-session inputs are in `T`, strictly before `t`; no final-session row is used. Apply common null, controls, and marketable costs. **Falsify:** top-decile mean `G_60` is not higher than bottom-decile mean, or its controlled interval includes zero.

### 5. Cross-session profile gap/overlap

**Inputs:** prior `session_metrics.val`, `vah`, `session_end`, `symbol`, `session_name`; derived current-session state `J(t)`; `trades.ts`, `price`, `best_bid`, `best_ask`.

Evaluate once per new session at `t0=J(t).session_start+300s`. Let `H5` and `L5` be the max/min `trades.price` over `[J(t0).session_start,t0)`, `g=(M(J(t0).session_start)-clamp(M(J(t0).session_start),S-.val,S-.vah))/(S-.vah-S-.val)`, and `o=max(0,min(H5,S-.vah)-max(L5,S-.val))/(H5-L5)`; exclude `S-.vah-S-.val <= 0`, `H5-L5 <= 0`, or `g=0`. Define `x5=abs(g)*(1-o)` and `d5=-sign(g)`. Target: `G_1500(t0,d5)`. Bucket by `o` in `[0,.25)`, `[.25,.75)`, `[.75,1]`, then `x5` decile. Apply common null, controls, and costs. **Falsify:** top-decile mean `G_1500` is not higher than bottom-decile mean, or its controlled interval includes zero.

### 6. Cumulative-delta divergence

**Inputs:** `classified_trades.symbol`, `ts`, `quantity`, `aggressor_side`, `price`, `classification_source`; `trades.ts`, `price`.

For each 60-second bar define `buy_volume=sum(classified_trades.quantity where aggressor_side=buy)`, `sell_volume=sum(classified_trades.quantity where aggressor_side=sell)`, `f=(buy_volume-sell_volume)/(buy_volume+sell_volume)`, and `r=log(P(t)/P(t-60s))`; exclude `buy_volume+sell_volume <= 0`. Define `x6=(f-mean_20(f))/sd_20(f) - (r-mean_20(r))/sd_20(r)` and `e60=sum(quantity where classification_source=exchange_flag)/(buy_volume+sell_volume)`. Target: `I60(t)`. Bucket by `x6` decile and `e60 < 0.5` versus `e60 >= 0.5`. Apply the common null and `I60` rolling-vol control; no cost is subtracted from `I60` itself. **Falsify:** `mean(I60 | top decile)-mean(I60 | bottom decile)` is not positive, or its controlled interval includes zero.

### 7. Value-area width regime

**Inputs:** prior completed `session_metrics.val`, `vah`, `vwap`, `total_volume`, `session_end`, `symbol`, `session_name`; derived current-session state `J(t)`; `trades.ts`, `price`.

For `S-`, define `w=(S-.vah-S-.val)/S-.vwap`. Let `S^(1),...,S^(20)` be the 20 completed `session_metrics` rows immediately preceding `S-` for the same `symbol` and `session_name`, ordered by decreasing `session_end`, and define each `w_j=(S^(j).vah-S^(j).val)/S^(j).vwap`. Exclude non-finite or non-positive `w` or `w_j` and require all 20 historical sessions; set `x7=log(w/median(w_1,...,w_20))`. Target: `RV900(t)` for eligible 60-second decision times in the first 30 minutes of the `J(t)` session for which `S-` is the immediately preceding completed same-name session. Bucket by `x7` decile and prior-session-volume tertile. Apply common null and `RV900` rolling-vol control; volatility has no direct transaction cost, and any response must be evaluated with `G` before quoting or trading. **Falsify:** top-decile mean `RV900` is not greater than bottom-decile mean, or its controlled interval includes zero difference.

## Decision order and walk-forward protocol

Priority before observing results: **1** session VWAP deviation; **2** prior/composite value-area location; **3** cumulative-delta divergence; **4** value-area width regime; **5** cross-session gap/overlap; **6** POC magnet with participation; **7** HVN/LVN location. This ranks research capacity, not expected performance.

Sort complete UTC sessions by `session_start` separately for each `symbol`/`session_name`, then form five contiguous equal-count chronological blocks without splitting sessions. Run folds 3--5: blocks `1..k-2` train, block `k-1` selects only predeclared implementation details such as missingness handling, and block `k` is untouched test. Fit or freeze decile boundaries, null permutations, control coefficients, fee configuration, and exclusion decisions on train/validation only. Purge any training or validation observation whose target interval intersects the next block; use a 1,800-second embargo, the longest stated horizon. Concatenate the three untouched test blocks for the final decision while retaining fold-level distributions.

A signal proceeds only if it avoids its stated falsification rule in concatenated out-of-sample data, has the same contrast sign in at least two of three test folds, and is not weaker than both its permuted null and applicable naive control. Otherwise reject it. This specification asserts no performance.
