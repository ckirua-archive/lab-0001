# BTC/HYPE Fixed Statistical-Arbitrage Comparison

## Scope and data status

- **Venue/source:** Binance; Verified Binance Vision aggTrades archives rebuilt as aligned five-minute VWAP bars.
- **Instruments:** BTCUSDT and HYPEUSDT only; no portfolio construction or market making is evaluated.
- **Exploratory-data caveat:** April--July data had already been accessed in earlier work; this is exploratory analysis, not an untouched out-of-sample claim.
- **Funding limitation:** The aggTrades source supplies no funding observations. Funding is not assumed, estimated, or included in any return.

## Fixed protocol

All models use a 14-day lookback, $|z| \ge 2.0$ entry, $|z| \le 0.5$ convergence exit, $|z| \ge 4.0$ stop, and a seven-day maximum hold. Beta, residual, and z-score at signal bar $i$ are calculated only from bars before $i$. The order fills at the following aligned five-minute VWAP. A long residual is +HYPE and -beta BTC; a short residual is the inverse. Absolute leg weights sum to one gross dollar. Two entry and two exit legs at 20 bps each make a 40 bps completed-round-trip cost. Open positions are liquidated at the final fold VWAP.

April is chronological warmup only. May is a selection-free diagnostic; June and July are independent, flat-to-flat holdout folds. A fold is rejected rather than using a partial lookback.

## Model and fold metrics

### ols_mean_reversion

14-day rolling OLS log-price residual mean reversion. Direction: mean_reversion; beta: ols_log_price.

| Fold | Role | Gross return | Net return | Costs | Gross-notional turnover | Trades | Net MDD | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| April | warmup_only | n/a | n/a | n/a | n/a | n/a | n/a | not_traded |
| May | selection_free_diagnostic | -8.61% | -12.93% | 4.80% | 24.0 | 12 | -19.32% | ok |
| June | independent_holdout | 0.90% | -0.70% | 1.60% | 8.0 | 4 | -11.64% | ok |
| July | independent_holdout | 5.15% | 3.08% | 2.00% | 10.0 | 5 | -7.42% | ok |

### clipped_return_mean_reversion

14-day clipped-return hedge residual mean reversion. Direction: mean_reversion; beta: clipped_return.

| Fold | Role | Gross return | Net return | Costs | Gross-notional turnover | Trades | Net MDD | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| April | warmup_only | n/a | n/a | n/a | n/a | n/a | n/a | not_traded |
| May | selection_free_diagnostic | -17.66% | -19.36% | 2.00% | 10.0 | 5 | -22.98% | ok |
| June | independent_holdout | 1.54% | 0.34% | 1.20% | 6.0 | 3 | -9.50% | ok |
| July | independent_holdout | -1.18% | -2.76% | 1.60% | 8.0 | 4 | -7.04% | ok |

### ols_momentum_control

14-day rolling OLS log-price residual momentum-direction control. Direction: momentum; beta: ols_log_price.

| Fold | Role | Gross return | Net return | Costs | Gross-notional turnover | Trades | Net MDD | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| April | warmup_only | n/a | n/a | n/a | n/a | n/a | n/a | not_traded |
| May | selection_free_diagnostic | 6.83% | 1.83% | 4.80% | 24.0 | 12 | -6.92% | ok |
| June | independent_holdout | -1.24% | -2.82% | 1.60% | 8.0 | 4 | -9.00% | ok |
| July | independent_holdout | -5.03% | -6.93% | 2.00% | 10.0 | 5 | -10.49% | ok |

## Descriptive June+July comparison

Ranking uses **only** compounded June+July net return. May is not an input. This is descriptive only, **not** a selection, promotion, or deployment decision.

| Rank | Model | June+July net return |
|---:|---|---:|
| 1 | ols_mean_reversion | 2.36% |
| 2 | clipped_return_mean_reversion | -2.43% |
| 3 | ols_momentum_control | -9.55% |
