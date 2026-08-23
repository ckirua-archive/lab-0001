# EV and Inventory Portfolio Sizing Study

## Fixed Causal Protocol
- **Capital and rails:** $100 starting equity; gross <= 80%, |net| <= 60%, and |asset| <= 35%. There is no hidden leverage.
- **Signal:** longs require 8h+24h positive momentum; shorts require persistent 24h+72h negative momentum. Price must be within 50 bps of the POC from the latest 48 fully completed 300-print bars; the strongest long and strongest short are retained every eight hours. Sizing can suppress a direction to cash but never reverse it.
- **Execution/accounting:** a completed five-minute bar decides and executes only at the next bar VWAP, so there is no same-bar fill. Target weights trade only on the eight-hour schedule. Between trades, dollar holdings compound asset by asset and portfolio weights drift without free rebalancing. Equity and exposure are sampled on every five-minute bar and again immediately after each cost, so drawdown includes every rebalance cost. Terminal holdings are liquidated at the fold-end VWAP, charged 10 bps per unit of one-way turnover, and each fold therefore begins and ends in cash.
- **Inventory behavior:** reductions and direction flips pass; same-direction risk-increasing orders taper only inside the last 10% of the per-asset rail.

## Sizing Formulae
Let fixed signal $s_i\in\{-1,0,1\}$ and trailing five-minute volatility be $\sigma_i$. Equal weight uses $|w_i|\propto1$; inverse volatility uses $|w_i|\propto1/\sigma_i$. Volatility targeting scales the inverse-volatility mix to $\hat\sigma_p\le0.12\%$ per five minutes, subject to all rails.

The causal EV forecast uses prior fixed-signal outcomes (including untraded observations): $\hat e_i=\operatorname{clip}(\operatorname{EWMA}(s_i r_i),\pm100\text{ bps})\,n_{eff}/(n_{eff}+20)$. EV/risk magnitude is $|w_i|\propto\max(\hat e_i,0)\,q_i/\sigma_i^2$, where $q_i$ is bounded trend strength. Negative EV may set size to zero; it cannot flip $s_i$.

## Net Fold Results
| sizing | fold returns | worst MDD | turnover | peak gross | violations | fold return std | stable vs equal | decision |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| equal_weight | -5.27% / -7.69% / -3.99% | -8.68% | 56.86 | 72.87% | 4154 | 1.53% | no | REJECT |
| inverse_volatility | -4.73% / -7.69% / -3.76% | -8.68% | 56.57 | 70.56% | 4110 | 1.67% | no | REJECT |
| volatility_targeted | -4.17% / -7.69% / -3.76% | -8.68% | 55.67 | 70.56% | 3800 | 1.76% | no | REJECT |
| shrinkage_ev_risk | -0.81% / -0.79% / -2.04% | -4.02% | 22.46 | 36.16% | 635 | 0.59% | yes | REJECT |

## EV Calibration
| sizing | observations | mean forecast | mean realized signal outcome | mean fold correlation |
|---|---:|---:|---:|---:|
| equal_weight | 94 | -0.0315% | -0.4184% | +0.105 |
| inverse_volatility | 94 | -0.0315% | -0.4184% | +0.105 |
| volatility_targeted | 94 | -0.0315% | -0.4184% | +0.105 |
| shrinkage_ev_risk | 94 | -0.0315% | -0.4184% | +0.105 |

## Decision
**REJECT: no sizing method passed every net chronological fold, drawdown, and exposure rail.**

Net fold stability (lower fold-return standard deviation without a worse worst-fold drawdown) improves versus equal weight for: shrinkage_ev_risk.

Calibration is diagnostic rather than a claim of predictive significance: forecasts are clipped, strongly shrunk toward zero, and updated strictly after the corresponding outcome becomes observable.
