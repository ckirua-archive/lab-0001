# Raw-Trade Portfolio Model Sweep

## Protocol
- BTC, ETH, SOL, HYPE raw Kraken trades aggregated to five-minute VWAP bars.
- Two-hour rebalance, long top positive score or cash, 10 bps turnover cost.
- Three chronological folds; all models fixed before scoring.

## Results

| Model | Fold 1 | Fold 2 | Fold 3 | Mean | Positive folds |
|---|---:|---:|---:|---:|---:|
| flow_momentum | -40.52% | -20.02% | -31.08% | -30.54% | 0/3 |
| flow_reversion | -54.23% | -23.79% | -12.66% | -30.23% | 0/3 |
| vwap_reversion | -52.90% | -21.81% | -4.75% | -26.49% | 0/3 |
| vwap_momentum | -47.52% | -16.86% | -36.10% | -33.49% | 0/3 |
| one_hour_momentum | -26.52% | -11.37% | -33.31% | -23.73% | 0/3 |
| one_hour_reversion | -50.73% | -23.54% | -8.07% | -27.45% | 0/3 |

## Interpretation
A model is not a candidate unless its returns and sign are stable across folds. Raw flow/VWAP are used directly; this report does not treat in-sample PCA fits as evidence.
