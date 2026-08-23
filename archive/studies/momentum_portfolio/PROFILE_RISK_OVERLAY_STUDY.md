# Profile-Momentum Portfolio Risk Overlay Study

## Causal design

- **Data and timing:** local BTC/ETH/SOL/HYPE raw trades. A completed-bar-$t$ target executes no earlier than bar $t+1$ VWAP; old holdings own the move into that execution mark, and the new target earns only subsequent returns. Scheduled target decisions stay 576 bars (two days) apart.
- **Completed profile only:** the profile center $P_i$ and dispersion use the latest 48 fully completed 300-trade bars. A tick bar is admitted only when its final print time is no later than the five-minute decision close.
- **Direction is upstream:** $s_i=0.30\tanh(z_{48})+0.50\tanh(z_{288})+0.20\tanh(\log(p_i/P_i)/\sigma_{P,i})$. When the cross-sectional spread is at least 0.25, the top asset is long and the bottom asset short. The overlay can shrink or zero these signed weights, never reverse them.
- **Estimated edge/EV:** $e_i$ is the clipped t-like ratio of the prior 288 bars of signal-direction times realized next-bar return. A fixed edge gate may zero magnitude; multiplier $\operatorname{clip}(1+\lambda e_i,0.35,1.35)$ is nonnegative.
- **Volatility target:** $a=\min[1,(\sigma_{ann}^*/\sqrt{105120})/\sqrt{w^T\Sigma w}]$ from trailing completed returns; leverage-up is prohibited.
- **Correlation/concentration:** absolute trailing correlation with other held assets reduces each magnitude before explicit single-asset, gross, and absolute-net caps. This conservative control never changes signal direction.
- **Inventory, exposure, and costs:** only scheduled orders or hard-risk-off liquidation trade. Between them each asset notional is marked by its own return, so weights drift rather than being restored to target for free. A drifted limit breach is recorded, not silently repaired. Turnover pays 10 bps per unit; each fold liquidates at its final VWAP and charges that exit.
- **Drawdown/risk-off:** every market mark and immediate post-cost equity point enters MDD and the hard-kill check. A hard breach queues liquidation for the next bar VWAP and the fold then remains in cash. Each fold starts from $100 cash.

## Fixed family

| Configuration | Ann. vol target | Asset cap | Gross cap | Abs. net cap | Soft / hard DD | Corr. strength | Edge gate / tilt | Inventory step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| unscaled_baseline | none | 60% | 100% | 60% | none | 0.00 | none | 100% |
| overlay_defensive | 24% | 30% | 70% | 30% | -6% / -12% | 1.00 | -0.25 / 0.35 | 12% |
| overlay_balanced | 32% | 38% | 90% | 38% | -8% / -15% | 0.75 | 0.00 / 0.45 | 16% |
| overlay_tight_concentration | 28% | 25% | 75% | 25% | -7% / -13% | 1.35 | 0.50 / 0.30 | 10% |

## Three-fold results after costs

| Configuration | Fold | Period UTC | Return | MDD | Turnover | Terminal liq. | Trades | Cost USD | Peak gross | Peak abs net | Peak asset | Limit violations | Decision |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| unscaled_baseline | 1 | 2026-01-30 to 2026-02-19 | 11.24% | -15.48% | 10.55 | 1.02 | 11 | $1.19 | 1.18 | 0.62 | 0.74 | 1615 | FAIL |
| unscaled_baseline | 2 | 2026-02-19 to 2026-03-12 | 8.78% | -4.09% | 10.22 | 1.01 | 10 | $1.08 | 1.10 | 0.52 | 0.63 | 1569 | FAIL |
| unscaled_baseline | 3 | 2026-03-12 to 2026-03-31 | -3.46% | -6.41% | 10.25 | 0.99 | 9 | $0.99 | 1.10 | 0.61 | 0.65 | 1987 | FAIL |
| overlay_defensive | 1 | 2026-01-30 to 2026-02-19 | 4.35% | -3.93% | 4.94 | 0.29 | 11 | $0.51 | 0.57 | 0.31 | 0.31 | 840 | FAIL |
| overlay_defensive | 2 | 2026-02-19 to 2026-03-12 | 5.12% | -1.91% | 2.69 | 0.22 | 9 | $0.28 | 0.31 | 0.31 | 0.31 | 821 | FAIL |
| overlay_defensive | 3 | 2026-03-12 to 2026-03-31 | 0.57% | -2.41% | 4.52 | 0.60 | 9 | $0.45 | 0.61 | 0.31 | 0.32 | 1444 | FAIL |
| overlay_balanced | 1 | 2026-01-30 to 2026-02-19 | 7.30% | -5.31% | 5.40 | 0.00 | 10 | $0.57 | 0.70 | 0.38 | 0.39 | 218 | FAIL |
| overlay_balanced | 2 | 2026-02-19 to 2026-03-12 | 6.75% | -2.52% | 3.46 | 0.29 | 9 | $0.36 | 0.39 | 0.39 | 0.39 | 821 | FAIL |
| overlay_balanced | 3 | 2026-03-12 to 2026-03-31 | -0.51% | -3.12% | 4.92 | 0.37 | 9 | $0.49 | 0.72 | 0.39 | 0.41 | 1310 | FAIL |
| overlay_tight_concentration | 1 | 2026-01-30 to 2026-02-19 | -2.94% | -3.73% | 1.27 | 0.00 | 6 | $0.12 | 0.25 | 0.25 | 0.25 | 346 | FAIL |
| overlay_tight_concentration | 2 | 2026-02-19 to 2026-03-12 | 3.00% | -2.14% | 1.51 | 0.00 | 5 | $0.15 | 0.28 | 0.28 | 0.28 | 822 | FAIL |
| overlay_tight_concentration | 3 | 2026-03-12 to 2026-03-31 | 2.06% | -1.66% | 2.48 | 0.25 | 9 | $0.25 | 0.26 | 0.26 | 0.26 | 1254 | FAIL |

## Cap and kill events

### unscaled_baseline

| Fold | Vol target | Asset cap | Gross cap | Net cap | DD de-risk | Correlation | Inventory step | Sign liquidations | Hard kill |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 5 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| 2 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| 3 | 0 | 5 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |

### overlay_defensive

| Fold | Vol target | Asset cap | Gross cap | Net cap | DD de-risk | Correlation | Inventory step | Sign liquidations | Hard kill |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9 | 2 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| 2 | 5 | 3 | 0 | 0 | 0 | 6 | 0 | 0 | 0 |
| 3 | 7 | 6 | 0 | 0 | 0 | 7 | 0 | 3 | 0 |

### overlay_balanced

| Fold | Vol target | Asset cap | Gross cap | Net cap | DD de-risk | Correlation | Inventory step | Sign liquidations | Hard kill |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7 | 2 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| 2 | 4 | 3 | 0 | 0 | 0 | 6 | 0 | 0 | 0 |
| 3 | 6 | 6 | 0 | 0 | 0 | 7 | 0 | 3 | 0 |

### overlay_tight_concentration

| Fold | Vol target | Asset cap | Gross cap | Net cap | DD de-risk | Correlation | Inventory step | Sign liquidations | Hard kill |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 2 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| 2 | 3 | 3 | 0 | 0 | 0 | 6 | 0 | 0 | 0 |
| 3 | 6 | 7 | 0 | 0 | 0 | 7 | 0 | 1 | 0 |

## Acceptance decision

A fixed configuration is accepted only when all three folds are positive after costs, worst-fold drawdown is at least -20%, and every explicit exposure check records zero violations.

REJECT: no fixed risk overlay passed all three net-positive folds, the -20% drawdown floor, and exposure checks.

The former overlay_defensive ACCEPT does not survive the corrected execution accounting.
