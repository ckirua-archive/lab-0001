# Portfolio and Raw-Trade Research Program

## Status

**No configuration is accepted and none is a deployable strategy.** The completed fixed-rule, chronological-fold studies are negative after their stated costs. A few train/holdout splits contain a positive segment, but they reverse sign in the companion segment or were selected on a different segment; they are leads requiring new evidence, not candidates.

## Evidence base and data windows

| Evidence set | Instruments and window | Sampling / split |
|---|---|---|
| Raw-trade portfolio, beta-neutral, flow-toxicity, and neutral-factor studies | BTC, ETH, SOL, HYPE from local Kraken raw trades; 17,036 common five-minute bars. The raw-trade timestamps and dated studies align to **2026-01-28 15:05 UTC through 2026-03-31 23:55 UTC**. | Three chronological, contiguous/disjoint folds where specified; folds are independently started flat in the flow-toxicity and neutral-factor studies. |
| Raw-VWAP latent and regime outputs | BTC, ETH, SOL, HYPE; 17,036 bars. | Train/holdout split at bar 11,357 (two-thirds / one-third). |
| Vision latent replay | BTCUSDT, ETHUSDT, SOLUSDT, HYPEUSDT; 720 bars across **2026-03-02 through 2026-03-31**. | Split index 480; daily next-bar-close rebalance. |

The five-minute Kraken studies use price VWAP bars. The raw-trade directional sweep rebalances every two hours, holds the highest positive score or cash, and charges 10 bps per unit of turnover. The beta-pair sweep uses 24-hour or 48-hour lookbacks, entry z-scores of 1.5 or 2.0, and states 10 bps per leg on entry/exit. These are cost proxies, not fill evidence.

The strongest timing controls are in the later studies:

- **Flow toxicity:** each hourly decision uses the just-closed bar and causal history, then receives the following five-minute VWAP return. It charges 15 bps per unit of one-way turnover as an all-in fee/spread/slippage proxy; market impact is explicitly not modeled.
- **Market-neutral factor:** completed-bar $t$ features set a target executed at raw VWAP of $t+1$, which earns the $t+1$ to $t+2$ return. It is dollar neutral with gross exposure 1.0 and charges 5 bps per leg on every absolute target-weight change, including opening and liquidation. The source explicitly does not claim that next-bar VWAP captures queue position, spread, impact, or fill risk.
- **Vision replay:** charges 5 bps per turnover and uses daily next-bar close. The raw-VWAP latent and regime JSON outputs report returns, turnover, and rebalance counts, but do not themselves state a complete execution/fill model.

## Model families and pre-specified decision rules

| Family | Fixed models/configurations | Decision criterion recorded in the evidence |
|---|---|---|
| Directional raw-trade portfolio | Flow momentum/reversion, VWAP momentum/reversion, and one-hour momentum/reversion. | The report says a candidate needs stable returns and sign across all three chronological folds; rules were fixed before scoring. |
| Beta-neutral pairs | ETH/BTC, SOL/BTC, and HYPE/BTC; 288/576-bar lookbacks; 1.5/2.0 entry z-scores. | Fold sign is reported. No separate acceptance threshold is recorded; a one-fold gain is not stable evidence. |
| Flow-toxicity directional portfolio | `moderate_confirmation`, `high_volume_confirmation`, `low_toxicity_only`, `small_toxicity_aware`. Eligibility combines positive VWAP displacement, signed aggressor flow, volume surprise, and a maximum toxicity gate; at most one long asset or cash. | **Accept only if all three net-of-cost folds are positive and no fold drawdown is below -20%.** |
| Cross-sectional market-neutral factors | `short_horizon_reversal`, `trend_and_flow`, `multi_timeframe_momentum`, using standardized 1h/4h returns and VWAP displacement plus 1h signed-flow imbalance. | **Accept only if all three net-return folds are positive.** Models were fixed without fitted parameters or fold-outcome selection. |
| Latent/raw-VWAP and regime explorations | PCA component counts 2/3/4/6; a two-regime volatility model; vision replay varies components and ridge. | Raw-VWAP selects the largest train return; vision selects the largest train return. The regime JSON records no acceptance rule. These train/holdout procedures are not equivalent to the three-fold stability gates above. |

## Observed results

### Stable negative evidence: directional and pair sweeps

All six raw-trade directional models lost money in every fold:

| Model | Fold 1 | Fold 2 | Fold 3 | Mean | Positive folds | Finding |
|---|---:|---:|---:|---:|---:|---|
| `flow_momentum` | -40.52% | -20.02% | -31.08% | -30.54% | 0/3 | Reject |
| `flow_reversion` | -54.23% | -23.79% | -12.66% | -30.23% | 0/3 | Reject |
| `vwap_reversion` | -52.90% | -21.81% | -4.75% | -26.49% | 0/3 | Reject |
| `vwap_momentum` | -47.52% | -16.86% | -36.10% | -33.49% | 0/3 | Reject |
| `one_hour_momentum` | -26.52% | -11.37% | -33.31% | -23.73% | 0/3 | Reject |
| `one_hour_reversion` | -50.73% | -23.54% | -8.07% | -27.45% | 0/3 | Reject |

All 12 beta-neutral parameterizations also have a negative mean and no more than one positive fold. The closest-to-flat result, **HYPE/BTC, 576 bars, z=2.0**, is still -2.25% on average with only 1/3 positive folds (6.66%, -8.32%, -5.10%). The other HYPE/BTC 576-bar setting is -5.79% with 1/3 positive; every ETH/BTC and SOL/BTC setting has 0/3 positive folds. Therefore none is accepted as stable.

### Stable negative evidence: causal flow and market-neutral factors

| Configuration / model | Fold net returns | Worst fold drawdown | Positive folds | Result |
|---|---|---:|---:|---|
| `moderate_confirmation` | -11.90%, -7.68%, -7.56% | -11.98% | 0/3 | Reject |
| `high_volume_confirmation` | -7.37%, -3.45%, -4.17% | -7.55% | 0/3 | Reject |
| `low_toxicity_only` | -1.72%, -1.05%, -1.12% | -2.03% | 0/3 | Reject |
| `small_toxicity_aware` | -1.64%, -1.53%, -1.75% | -2.29% | 0/3 | Reject |
| `short_horizon_reversal` | -68.46%, -71.16%, -70.63% | -71.18% | 0/3 | Reject |
| `trend_and_flow` | -48.02%, -61.29%, -58.57% | -61.34% | 0/3 | Reject |
| `multi_timeframe_momentum` | -65.82%, -72.49%, -71.60% | -72.63% | 0/3 | Reject |

The lower-turnover flow-toxicity variants reduce the magnitude of the losses and estimated costs, but none has a positive fold. That is negative evidence against treating the toxicity gate as a sufficient repair. The neutral-factor losses coincide with very high turnover (1,441x–2,717x per fold) and stated costs of 4,988.9–7,951.4 bps per fold; this is evidence against these fixed high-frequency cross-sectional specifications under the modeled costs, not proof about all market-neutral portfolios.

### Non-stable positive outcomes: not accepted

| Experiment | Positive observation | Contradictory evidence | Interpretation |
|---|---|---|---|
| Raw-VWAP latent | The selected 2-component row has a +16.67% holdout return and -5.55% holdout drawdown. Other holdouts are also positive: +13.71% (3 components), +15.67% (4), +2.65% (6). | Their corresponding train returns are -38.35%, -46.53%, -52.52%, and -38.46%, respectively. The selected row itself is selected by the largest train return, which is still negative. | Sign reversal across the split; no stable positive result. |
| Regime study | Holdout: +13.21%, -4.91% drawdown. | Train: -20.07%, -27.07% drawdown. | One positive segment, not a validated regime effect. |
| Vision latent replay | The train-selected 4-component, ridge 0.01 model returns +22.20% in train with -6.87% drawdown. | Its holdout returns -9.22% with -12.86% drawdown. It was selected by train performance. | Selection-segment gain fails in holdout; reject as a lead. |

## Reproduction commands

Run the following from the repository root. They reproduce the existing artifact-generating scripts and will overwrite their corresponding existing outputs; they are listed for reproducibility, not as a recommendation to rerun this completed evidence set.

```sh
cd /home/dev/dev/lab/momentum_portfolio && python3 model_sweep.py
cd /home/dev/dev/lab/momentum_portfolio && python3 beta_neutral_sweep.py
cd /home/dev/dev/lab/momentum_portfolio && python3 flow_toxicity_study.py
cd /home/dev/dev/lab/momentum_portfolio && python3 neutral_factor_study.py
cd /home/dev/dev/lab/momentum_portfolio && python3 raw_vwap_model.py
cd /home/dev/dev/lab/momentum_portfolio && python3 regime_study.py
cd /home/dev/dev/lab/momentum_portfolio && python3 vision_latent_replay.py
```

## Next evidence-required experiment

Do **not** optimize another threshold on these folds. Pre-register one independent, non-overlapping raw-trade window before inspecting its outcomes. Freeze a small set of hypotheses **before** the replay: (1) the current cash-or-one-long `low_toxicity_only` baseline as a loss-minimizing control, (2) the best reported beta-pair setting only as a rejected comparator, and (3) no train-selected latent or vision specification unless its selection procedure is fixed using data strictly before the new window.

For every hypothesis, retain causal completed-bar-to-next-bar timing, reset positions at three chronological fold boundaries, report gross return, net return, turnover, trade count, maximum drawdown, and costs separately. Replace or bound the current proxy with observable execution evidence available for the new window (at minimum, a stated spread/slippage measurement); if that evidence is unavailable, label the result as a cost-proxy backtest. Require every net-of-cost fold to be positive; for the directional/toxicity sleeve also require no fold drawdown below -20%. A failure of any fold rejects that fixed hypothesis. Only this independent, pre-stated replay can turn a tentative lead into evidence; it would still not by itself establish deployability.

## 2026-08-09 addendum: multi-timeframe trend-flow family

### Methodology and scope

The HMA pullback, EWMA flow-trend, and HMA/EWMA ensemble studies add a fixed-rule **trend permission and entry** family to this program. They are not moving-average crossover studies: the HMA model uses price relative to two HMA levels and their positive slopes; the EWMA model requires positive slopes at three horizons; and the ensemble requires a fixed number of positive HMA/EWMA slope votes. No HMA-to-HMA or EMA-to-EMA crossover determines an entry.

All three use the same four-asset local-Kraken raw-trade universe (BTC, ETH, SOL, HYPE), aggregated to 17,036 five-minute price-VWAP bars from 2026-01-28 15:05 UTC through 2026-03-31 23:55 UTC. Decisions are causal and scheduled every two hours: features use the completed decision bar and history, targets earn only following-bar returns, and each of three contiguous, disjoint chronological folds starts from cash after its study-specific indicator warmup. Each study charges 10 bps per unit of one-way turnover, including the required fold liquidation, as a fee/spread/slippage proxy; market impact is not modeled.

- **HMA pullback (nine configurations):** the two-HMA state must persist for three decision points. A permitted asset then needs either a recovered one-hour VWAP pullback or the specified short-horizon signed-flow confirmation; the portfolio equally weights permitted assets or remains in cash. HMA values are neither ranks nor timing scores.
- **EWMA flow trend (three configurations):** 12/48/144-bar EWMA slopes must be positive, with the fixed weighted slope defining strength. Prior-24-bar VWAP displacement and 12-bar signed aggressor-flow imbalance gate entry; completed-return volatility controls eligibility and weight. The portfolio selects at most one volatility-adjusted trend-strength leader or cash.
- **Trend ensemble (four configurations):** HMA and EWMA fast/slow slopes supply four trend votes. Positive 24-bar VWAP displacement and 12-bar signed flow gate a bounded, volatility-normalized score (75% trend slopes, 15% VWAP displacement, 10% flow); a fixed switch buffer limits changes between the one permitted long asset and cash.

All 16 configurations and their acceptance rule were fixed before their respective evaluations; no fold was used to fit, tune, or select a configuration.

### Fold-level net outcomes

Each entry below is **net return / maximum drawdown** after the stated turnover cost. Fold labels are chronological within the named study; their exact boundaries differ because the studies have different indicator warmups.

| Study | Configuration | Fold 1 | Fold 2 | Fold 3 | Mean net return | Positive folds | Worst MDD | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---|
| HMA pullback | `hma_2h_8h_pullback_25bps` | -2.03% / -2.03% | 0.00% / 0.00% | -1.96% / -1.96% | -1.33% | 0/3 | -2.03% | Reject |
| HMA pullback | `hma_2h_8h_pullback_50bps` | -2.03% / -2.03% | 0.00% / 0.00% | -1.96% / -1.96% | -1.33% | 0/3 | -2.03% | Reject |
| HMA pullback | `hma_2h_8h_pullback_100bps` | -2.03% / -2.03% | 0.00% / 0.00% | -1.96% / -1.96% | -1.33% | 0/3 | -2.03% | Reject |
| HMA pullback | `hma_4h_16h_pullback_25bps` | 0.00% / 0.00% | -1.19% / -3.53% | -1.10% / -1.10% | -0.77% | 0/3 | -3.53% | Reject |
| HMA pullback | `hma_4h_16h_pullback_50bps` | 0.00% / 0.00% | -1.19% / -3.53% | -1.10% / -1.10% | -0.77% | 0/3 | -3.53% | Reject |
| HMA pullback | `hma_4h_16h_pullback_100bps` | 0.00% / 0.00% | -1.19% / -3.53% | -1.10% / -1.10% | -0.77% | 0/3 | -3.53% | Reject |
| HMA pullback | `hma_6h_24h_pullback_25bps` | -0.75% / -0.75% | -2.43% / -2.57% | -1.63% / -1.63% | -1.60% | 0/3 | -2.57% | Reject |
| HMA pullback | `hma_6h_24h_pullback_50bps` | 0.00% / 0.00% | -2.43% / -2.57% | -1.63% / -1.63% | -1.35% | 0/3 | -2.57% | Reject |
| HMA pullback | `hma_6h_24h_pullback_100bps` | 0.00% / 0.00% | -2.43% / -2.57% | -1.63% / -1.63% | -1.35% | 0/3 | -2.57% | Reject |
| EWMA flow trend | `broad_trend_confirmation` | 2.32% / -9.21% | -8.21% / -12.15% | -5.56% / -8.40% | -3.82% | 1/3 | -12.15% | Reject |
| EWMA flow trend | `moderate_trend_confirmation` | -0.00% / -10.60% | -7.54% / -11.51% | -3.68% / -6.58% | -3.74% | 0/3 | -11.51% | Reject |
| EWMA flow trend | `selective_low_volatility_trend` | 1.95% / -6.57% | -5.75% / -8.68% | -4.17% / -5.85% | -2.66% | 1/3 | -8.68% | Reject |
| Trend ensemble | `balanced_3_of_4` | -2.98% / -20.61% | -13.05% / -18.64% | -23.23% / -25.40% | -13.08% | 0/3 | -25.40% | Reject |
| Trend ensemble | `slow_trend_3_of_4` | 1.64% / -17.12% | -16.84% / -20.78% | -23.56% / -25.36% | -12.92% | 1/3 | -25.36% | Reject |
| Trend ensemble | `strict_4_of_4` | 3.91% / -13.39% | -5.55% / -9.21% | -14.87% / -16.87% | -5.50% | 1/3 | -16.87% | Reject |
| Trend ensemble | `fast_slow_consensus` | -2.78% / -21.09% | -17.47% / -21.41% | -20.47% / -27.77% | -13.58% | 0/3 | -27.77% | Reject |

### Acceptance decision and next experiment

The pre-specified rule is unchanged: accept only a fixed configuration with positive net return in **all three** chronological folds and no fold maximum drawdown below -20%. None of the 16 configurations meets the return requirement. The ensemble `balanced_3_of_4`, `slow_trend_3_of_4`, and `fast_slow_consensus` also breach the drawdown limit. Therefore the entire fixed trend-flow family is **rejected** for these historical folds and cost proxy; the isolated positive first folds in the EWMA and ensemble studies are not accepted leads.

The next independent, pre-registered raw-trade replay must not optimize HMA/EWMA windows, slope/vote gates, pullback or flow thresholds, scores, or switch buffers on these completed folds. It adds no trend-flow candidate to the existing control set. If a later replay includes a trend-flow specification, it must name one unchanged configuration in advance as a rejected comparator, use a non-overlapping window and the existing causal timing, fold resets, reporting, and all-fold acceptance gate, and provide the required observable execution evidence or retain the explicit cost-proxy label.


## 2026-08-10 addendum: 300-tick profile-momentum, sessions, sizing, and risk

### Common decision rule and corrected evidence base

Seven completed study families extend the trend-flow work with causal 300-trade volume profiles, fixed UTC sessions, causal EV sizing, inventory controls, and portfolio risk overlays. They use the same local-Kraken BTC/ETH/SOL/HYPE universe and 17,036 common five-minute raw-trade VWAP bars from 2026-01-28 15:05 UTC through 2026-03-31 23:55 UTC. Profiles use only fully completed 300-trade bars available at the decision time; signals from a completed five-minute bar execute no earlier than the next bar's VWAP; each scored fold starts from cash and pays for terminal liquidation.

The program-wide gate for this addendum is strict: **all three chronological fold returns must be positive after costs, worst-fold maximum drawdown must be no deeper than -20%, and every stated exposure constraint must hold.** Zero-return cash folds are not positive. Matched-control improvements, lower losses, positive compound return, or a favorable session average are descriptive findings only and cannot substitute for the gate.

### Profile and momentum model families

| Family | Fixed models tested | Key corrected net fold evidence | Decision |
|---|---|---|---|
| LVN recovery trend | Eight combinations of 48/96 completed 300-trade-bar profiles, tight/wide recovery, and optional positive-flow confirmation, all behind persistent HMA(48)/EWMA(192) upward permission. | The highest mean was `lvn_96tickbars_tight_noflow`: +0.05%, +5.64%, -0.20% (mean +1.83%, worst MDD -2.38%). `lvn_48tickbars_wide_strong_noflow` was +3.40%, +5.19%, -3.13% (mean +1.82%, worst MDD -4.46%). The tight 48-bar variants ended with a 0.00% inactive third fold, which is not positive. Every configuration had at least one non-positive fold. | Reject all 8. |
| 300-tick profile-trend ensemble | Four profile variants and four individually matched no-profile controls. HMA/EWMA slope votes contribute 60% of score, VWAP displacement 12%, flow 8%, and HVN/LVN/profile state 20%; the portfolio holds one asset or cash. | `lvn_fill_support` improved on its matched control in every fold by +8.39, +8.36, and +7.38 percentage points, but its own returns were only +1.89%, -3.91%, -18.83%, with worst MDD -21.14%. `strict_profile_consensus` limited MDD to -8.27% but returned -4.92%, -1.83%, -3.53%. No profile variant had three positive folds. | Reject all profile variants and controls. The all-fold relative improvement of `lvn_fill_support` is a descriptive lead, not an accepted strategy. |
| HVN breakout acceptance/rejection | Four causal HVN-acceptance/risk-off variants and four matched trend controls across 2h/8h and 4h/16h HMA/EWMA horizons, with and without flow/VWAP confirmation. | Every HVN variant beat its control in all folds and cut turnover. The best absolute row, `hvn_accept_hma4h_ewma16h_flow_vwap`, improved by +32.00, +29.59, and +31.22 percentage points, yet still returned -19.58%, -18.09%, -22.26%, with worst MDD -22.69%. The other HVN rows were also negative in all three folds. | Reject all 4 HVN variants and controls. Consistent relative loss reduction is descriptive, not evidence of positive edge. |

These profile results narrow the research interpretation. LVN timing can materially improve a matched momentum control and low-turnover LVN recovery produced two positive folds, while HVN acceptance consistently reduced losses and turnover. Neither observation is a pass: the former lacks third-fold stability, and the latter never produced a positive fold. Profile structure is therefore a promising **conditioning hypothesis**, not a validated return source.

### Fixed UTC session effects

The fixed profile-session study evaluates Asia (00:00–08:00), Europe (08:00–13:00), US (13:00–21:00), and overnight (21:00–24:00), with completed UTC-hour decisions, a fixed momentum/flow signal, and either HVN/LVN proximity permission. Its five principal profile-conditioned variants all failed:

| Variant | Net fold returns | Compound | Worst MDD | Decision |
|---|---:|---:|---:|---|
| `all_sessions` | -2.84%, +1.37%, -1.00% | -2.49% | -4.89% | Reject |
| `asia_only` | -1.32%, -1.44%, -1.57% | -4.27% | -3.29% | Reject |
| `europe_only` | -1.07%, -0.48%, -0.66% | -2.19% | -2.17% | Reject |
| `us_only` | +0.75%, +4.79%, -0.51% | +5.04% | -2.52% | Reject |
| `overnight_only` | -1.28%, -1.38%, +1.67% | -1.02% | -1.93% | Reject |

The US interaction is the strongest descriptive session lead, but it is not stable. US HVN returned -0.40%, +2.40%, +1.96% with estimated net interval EV +40.67 bps ± 29.39 bps on only 13 intervals; US LVN returned +0.90%, +1.67%, -0.54% with +17.48 bps ± 15.76 bps on 21 intervals. Asia HVN was -42.87 bps, Europe -2.34 bps, and overnight -19.44 bps. These sparse, serially dependent interval summaries do not license selecting the US session after observing the folds.

The separate causal session-EV family also rejected all three fixed variants. `no_session_scaling` returned -2.83%, -12.88%, -18.80% (worst MDD -19.18%); `shrinkage_session_scaling` reduced exposure and losses to -0.73%, -5.44%, -5.53% (worst MDD -7.05%); and `session_risk_off` remained entirely in cash at 0.00%, 0.00%, 0.00%. Frozen prior estimates had negative one-sided 80% lower bounds for every session in every fold. Shrinkage is useful risk attenuation, but neither smaller losses nor a zero-return cash policy establishes positive session EV.

### EV sizing and inventory conclusions

The corrected EV/inventory study compares equal weight, inverse volatility, volatility targeting, and causal shrinkage-EV/risk sizing for a profile-conditioned long/short trend signal. It enforces nominal rails of gross exposure <=80%, absolute net <=60%, and per-asset exposure <=35%, with weights allowed to drift between scheduled eight-hour trades.

| Sizing method | Net fold returns | Worst MDD | Peak gross | Recorded exposure violations | Fold-return standard deviation | Decision |
|---|---:|---:|---:|---:|---:|---|
| `equal_weight` | -5.27%, -7.69%, -3.99% | -8.68% | 72.87% | 4,154 | 1.53% | Reject |
| `inverse_volatility` | -4.73%, -7.69%, -3.76% | -8.68% | 70.56% | 4,110 | 1.67% | Reject |
| `volatility_targeted` | -4.17%, -7.69%, -3.76% | -8.68% | 70.56% | 3,800 | 1.76% | Reject |
| `shrinkage_ev_risk` | -0.81%, -0.79%, -2.04% | -4.02% | 36.16% | 635 | 0.59% | Reject |

`shrinkage_ev_risk` is the only method stable versus equal weight under the study's diagnostic definition: it lowered fold-return dispersion without worsening worst-fold drawdown, and it sharply reduced turnover and violations. It still lost money in every fold and did not maintain the stated rails. The causal EV forecasts were not demonstrated to be predictive: across the shared 94 observations, mean forecast was -0.0315%, mean realized signed outcome was -0.4184%, and mean fold correlation was only +0.105. The sizing conclusion is therefore limited to **loss and exposure attenuation**; there is no accepted sizing policy and no evidence that sizing repaired the upstream signal.

### Independent accounting audit and invalidated preliminary risk-overlay ACCEPT

A preliminary result had labeled `overlay_defensive` **ACCEPT**. That label is invalid. An independent audit identified execution-accounting defects, and the corrected replay now marks old holdings through the move into the next-bar execution VWAP, lets asset notionals and weights drift between actual trades, charges costs directly to equity and drawdown, includes terminal liquidation, and records rather than silently repairs exposure breaches.

The current corrected risk-overlay artifact is the only operative evidence:

| Configuration | Corrected net folds | Worst MDD | Fold exposure violations | Corrected decision |
|---|---:|---:|---:|---|
| `unscaled_baseline` | +11.24%, +8.78%, -3.46% | -15.48% | 1,615 / 1,569 / 1,987 | Reject |
| `overlay_defensive` | +4.35%, +5.12%, +0.57% | -3.93% | 840 / 821 / 1,444 | **Reject; preliminary ACCEPT invalidated** |
| `overlay_balanced` | +7.30%, +6.75%, -0.51% | -5.31% | 218 / 821 / 1,310 | Reject |
| `overlay_tight_concentration` | -2.94%, +3.00%, +2.06% | -3.73% | 346 / 822 / 1,254 | Reject |

Although corrected `overlay_defensive` has three positive net folds and acceptable drawdown, it fails the third mandatory condition because exposure violations are nonzero in every fold. The other configurations fail fold sign as well as exposure compliance. The audit therefore changes the program record from a preliminary overlay pass to **no accepted overlay**. No result from the superseded accounting may support research prioritization or a deployable claim.

### Program decision and evidence required next

The consolidated program decision remains: **no profile-momentum, session, sizing, inventory, or risk-overlay configuration is accepted, and none is deployable.** The new studies do not overturn the earlier negative directional and trend-flow evidence. They identify only three research leads: LVN conditioning improved its matched ensemble control in all folds, HVN acceptance consistently reduced matched-control losses and turnover, and the fixed US profile interaction was descriptively strongest. Each lead failed the absolute all-fold gate or lacks sufficient independent observations.

Any continuation must use a new, non-overlapping raw-trade window whose hypotheses are registered before outcomes are inspected. It must:

1. Freeze any carried profile rule, UTC permission, sizing formula, and risk-overlay parameters in advance; do not optimize profile lookbacks/bin widths, node proximity, session boundaries, EV shrinkage, caps, or inventory steps on these completed folds.
2. Treat an unchanged LVN/HVN/profile configuration only as a rejected comparator unless it independently produces three positive net folds. A US-session hypothesis must be named before replay and must report enough session-conditioned opportunities to assess its uncertainty; it may not be chosen after comparing sessions.
3. Preserve audited accounting: completed-profile and completed-bar inputs only, next-bar VWAP execution, old holdings owning the return into the execution mark, asset-level notional drift between trades, immediate cost effects in equity/MDD, independent cash fold starts, and charged terminal liquidation.
4. Report each fold's gross and net return, costs, turnover, trades, exposure time, maximum drawdown, session-conditioned sample counts/EV uncertainty, and every gross/net/single-asset limit breach. An overlay or sizing rule must record **zero** exposure violations; quieter loss or lower MDD is insufficient.
5. Require all three net folds to be strictly positive, worst MDD to be at least -20%, and all exposure constraints to hold. Measure observable spread/slippage for the new window or retain the explicit cost-proxy label. Passing this replay would justify further validation, not deployment.

## 2026-08-10 program update: buffered rails and sealed independent window

### Audited buffered-rail decision

The one predeclared buffered `overlay_defensive` replay used scheduled targets of 28.5% single asset, 66.5% gross, and 28.5% absolute net against unchanged 30%/70%/30% acceptance rails. Its corrected net fold returns were **+4.50%, +5.04%, and +0.42%**, and its worst fold drawdown was **-3.88%**. Those positive folds do not pass the complete rule: fold 3 recorded **16 single-asset rail violations** and 10 queued reductions. The audited decision is therefore **REJECT**; no alternative buffer was selected after observing the result.

The remaining operational issue is precise: the reduction control is reactive rather than preventive. Dollar holdings drift with market moves between fills, so a market-mark breach persists until the next-close VWAP response; a reduction aimed exactly at the 30% rail can also remain marginally above it after cost reduces equity. Scheduled buffers reduced intended exposure but did not make every market-mark and post-cost state rail-compliant. Any later rule must be frozen before replay and maintain the unchanged rails with zero violations, not merely repair a breach after it occurs.

### Verified untouched external window

An independent availability assessment verified a complete four-symbol Binance Vision **USD-M futures daily `aggTrades`** set for BTCUSDT, ETHUSDT, SOLUSDT, and HYPEUSDT. April 2026 is acquisition/warmup only. The scored window is frozen at **2026-05-01 00:00:00 UTC through 2026-08-01 00:00:00 UTC, end exclusive**, with calendar-month folds for May, June, and July. All 368 scored daily ZIPs are present (92 per symbol; 4,237,774,696 compressed bytes), and common four-symbol availability extends from 2026-04-01 through 2026-08-08. This is an external futures replay with venue, instrument, basis, and flow-population differences from the prior Kraken spot evidence, not a source-identical extension.

### Frozen protocol status

The reusable loader manifest now pins every required warmup and scored object key, byte size, ETag, seven-column schema, timestamp/side semantics, and fold boundary; full acquisition must verify each adjacent Binance checksum before parsing. Five-minute construction is Unix-aligned, while profile construction is stable-sorted by `(transact_time, agg_trade_id)` and uses only complete sequential groups of 300, exposed after the final timestamp. It is therefore explicitly a **300-aggTrade profile**, not a 300-Kraken-print replication.

The outcome seal is intact: only metadata, headers, and first-record timestamps outside the scored window were inspected; no scored bars, returns, signals, positions, trade counts, or P&L were constructed. The source, manifest, May/June/July folds, and construction rules are frozen, and the independent replay remains pending with outcome status **UNSEEN**. No configuration becomes accepted unless that sealed replay is executed under the previously frozen causal accounting, reporting, and all-fold exposure requirements.

## 2026-08-10 external validation update: frozen Binance replay

The single unchanged `buffered_overlay_defensive` configuration produced net returns of **+0.89%, -8.15%, and -1.89%** in the independent May, June, and July folds. Only one fold was positive; worst maximum drawdown was **-10.68%**, and the replay recorded **148 exposure-limit violations**. The drawdown condition passed, but the all-positive-fold and zero-violation conditions failed, so the final external decision is **REJECT**. No alternative was evaluated, and this result provides no acceptance, deployment, or deployment-viability claim.

Independent causality, external-data provenance/integrity, and execution-accounting audits are complete and passed. The data-integrity mechanism pinned the assessment SHA-256 and canonical manifest fingerprint, verified all **488 / 488** published archive checksums before parsing, and retained complete per-object checksum provenance in `frozen_external_replay.json`.

The chronology limitation remains material: the pre-run assessment/process chronology exists in the research session, but it had neither an immutable external timestamp nor a committed hash before outcome generation. The replay is outcome-sealed by documented process, not cryptographically timestamp-proven; the exact original completion time was not recorded in-result, and no retroactive trusted timestamp is asserted.

For the research queue, close this configuration as a rejected comparator. May through July is now an exposed outcome window and must not be used for parameter or threshold search. Any successor hypothesis must be frozen before evaluation on a new, non-overlapping window and must satisfy the complete return, drawdown, and zero-violation gate; even a pass would justify further validation, not deployment.