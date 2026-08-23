# Deribit BTC basis research

## Scope and evidence

Research date: 2026-08-10. Source: ClickHouse database `deribit_btc`, exclusively.

Observed tables:

| Table | Purpose | Rows at inspection |
|---|---|---:|
| `book_snapshots` | executable best bid/ask | 4,596,684 |
| `trades` | prints / later fill calibration | 140,197 |
| `asset_contexts` | mark, oracle, funding fields | 3,974,202 |
| `instruments` / `instrument_states` | contract universe and lifecycle | 56 / 1,552 |

The book interval was 2026-08-06 12:32:28 UTC through 2026-08-10 13:42:31 UTC. BTC observations include USD and USDC futures, `BTC_USDC`, `BTC_USDT`, and `BTC_USDE` spot. The executable strategy universe is deliberately narrower: **dated `BTC_USDC-*` futures against `BTC_USDC` spot**. It is the only in-database quote-matched, cash-settled pair whose cash leg is unambiguous from this data.

USD futures are not silently treated as USDC futures: their contract multiplier/collateral mechanics are not present in the table schema. USDT/USDE futures are likewise excluded until their matching cash/inventory and conversion assumptions are modeled. Perpetuals are observed but excluded: their carry is funding-dependent rather than a terminal convergence payoff.

## Research method

`deribit_btc_basis_research.py` is a read-only reproducible study:

1. Reads the best bid and ask from every BTC book snapshot.
2. Uses the last update in each 10-second bucket for each instrument. A signal requires both legs in the same bucket; no mid-price fills or future book values are used.
3. Enters a cash-and-carry only when buying `BTC_USDC` at its **ask** and shorting the dated future at its **bid** produces an annualized basis of at least 12% and a raw basis wider than modeled crossing costs.
4. Exits by selling spot at its **bid** and buying the future at its **ask** when annualized basis compresses to 4%, or after 24 hours. Position size is one BTC-equivalent notionally; return is normalized by entry spot notional.
5. Charges conservative input assumptions, not a claimed Deribit fee schedule: 5 bps taker fee per spot/future leg and 1 bp slippage per executed leg. Entry and exit therefore cost **24 bps** total.

Run from the repository root:

```bash
python3 -m pytest basis/test_deribit_btc_basis_research.py -q
python3 basis/deribit_btc_basis_research.py
```

The generated artifact is `basis/out/deribit_btc_basis_study.json`. It retains coverage, universe, executable-basis diagnostics, and every simulated trade so results can be audited without a live database query.

## Initial result

The run over the above window produced **0 entries, 0 trades, and 0 bps simulated PnL** under the stated all-taker model. This is a useful negative result, not a missing fill assumption: the observed USDC dated-future executable bases did not clear the 24 bps round-trip hurdle. Representative medians:

| Future | Median executable entry basis | Median annualized basis |
|---|---:|---:|
| `BTC_USDC-14AUG26` | -0.92 bps | -0.54% |
| `BTC_USDC-21AUG26` | 6.02 bps | 1.79% |
| `BTC_USDC-28AUG26` | 14.21 bps | 2.62% |
| `BTC_USDC-25SEP26` | 51.03 bps | 3.90% |
| `BTC_USDC-25DEC26` | 159.99 bps | 4.22% |

Several expired or newly delivered short-dated contracts show extreme negative bases or annualization. They are retained in the diagnostics as data-quality/lifecycle evidence, but **must never be an entry target**. The simulator stops at scheduled expiry; a production signal must also require an active state and fresh quotes for both legs.

**Decision: do not promote this all-taker cash-and-carry configuration.** Its historical executable opportunity set is empty at conservative costs. It would be misleading to lower costs or use mids merely to create trades.

## Strategy specification for the next experiment

A promotable dated-future strategy has these invariants:

- Buy and hold the quote-matched spot cash asset; short exactly the future BTC notional.
- Signal on a locked executable basis, after depth/VWAP and fees, not mark or midpoint basis.
- Reject an instrument unless lifecycle state is active, both legs are fresh, expiry is in the future, and position/collateral constraints are satisfied.
- Prefer a maker entry only after a queue/fill model is calibrated from `trades` and book changes. Hedge immediately after a maker fill; never assume both maker legs fill together.
- Value the open position with executable unwind prices; separately track spot inventory, future margin, liquidation distance, and quote inventory.
- Close at expiry/settlement, or earlier only after executable basis compression pays the complete unwind cost.

## Required next research gates

1. Persist instrument specification snapshots: contract multiplier, settlement currency, fee tier, tick, minimum size, and expiry. This makes USD and USDT/USDE variants modelable rather than guessed.
2. Calculate top-of-book **and depth-VWAP** capacity at candidate sizes. The current result is one-level only; it is not capacity evidence.
3. Add quote freshness at each leg and active-state intervals, removing post-delivery/stale books before any percentile or backtest result.
4. Calibrate maker fill probability and adverse selection from book updates plus `trades`; re-run taker/maker combinations with observed fees.
5. For `BTC_USDC-PERPETUAL` and USD perpetuals, join the `asset_contexts.funding` series, accrue funding at its actual cadence, and test basis-minus-expected-funding rather than terminal carry.
6. Require several expiry cycles and an out-of-sample holdout. The current four-day window is adequate to reject the current all-taker threshold, not to estimate a production Sharpe ratio.

## Deribit BTC_USDC profile-MM calibration sensitivity

`basis/out/deribit_profile_mm_calibration.json` is a completed Deribit-only `BTC_USDC` passive-MM sensitivity replay, not fill or PnL evidence. It covers 273,877 BBO snapshots (`1786012348653`–`1786381987700`) and 9,252 prints (`1786012348654`–`1786381986595`), using one chronological 60/40 split, four train candidate scenarios, and one frozen OOS scenario. Its fixed sensitivity grid is queue-ahead 0/0.5, quote latency 0 ms, and cancel latency 1,000/2,000 ms; those values are not calibrated execution parameters.

The policy uses 300 non-overlapping prints at $0.50 ticks, 60-print VWAP, L1 microprice, naked POC, a two-tick inventory skew, up to three L2 intents, and a 0.003 BTC hard cap. All completeness flags except chronological inputs are false: calibrated latency, L2 queue/cancel calibration, observed inventory liquidation, complete own-order lifecycle, partial fills, reconciled ledger, and verified fees. Actual-fill PnL is unavailable; modeled fills and markouts are sensitivities, not actual fills, realized losses, or PnL. Zero hard-cap, unknown-terminal-state, and sequence-gap counters refer only to modeled paths or gate inputs. The promotion gate is `promotion_status=no_promotion`, `promotion_eligible=false` because own-order lifecycle, queue, timing, partial-fill, fee, and reconciliation evidence is unavailable. This does not change the negative-markout passive-MM baseline or any broader strategy decision.

## Binance fair-price and flow features

The executable notebook also ingests public [Binance Vision](https://data.binance.vision/) `BTCUSDC` daily trade archives. It derives a backward-looking five-second trade-VWAP and buyer-initiated flow imbalance, then joins them to Deribit decisions only when the fair price is at most two seconds old.


For the current overlapping window, the feature build loaded 722,965 Binance trades across 2026-08-06 through 2026-08-10, produced 234,599 one-second VWAP observations, and covered 67.35% of 10-second Deribit `BTC_USDC` decision buckets at the two-second freshness limit. Median Deribit-minus-Binance edge was -0.13 bps; the 99th percentile was 3.59 bps. These descriptive values are **not** a trading threshold or a predictive result.
These are **reference features**, not Binance executable quotes: a public trade tape has no current Binance bid/ask and cannot establish execution latency or fill quality. A candidate **Deribit-only** market-maker reference is the Binance VWAP, with quote skew conditioned on the cross-venue edge and signed-flow imbalance. The quote must still pay Deribit spread, expected adverse selection, quote/cancel latency, and inventory risk; no Binance hedge is assumed or modeled.

The review of [ckirua/auto-paper](https://github.com/ckirua/auto-paper) reinforces the appropriate gates: use historical trade archives for sub-minute features; use depth data for capacity; treat queue/fill and latency as modeled quantities; and validate order-flow features out of sample. The repo is primarily a paper/notebook catalogue, not deployable evidence for this venue pair.

## Final research closure

**Program decision: NO PROMOTION.** Each audited research line is **not deployable**. This closure does not convert unavailable PnL into zero; actual PnL remains unavailable for every line below.

| Research line | Binary status | Blocking audit result |
|---|---|---|
| Dated `BTC_USDC` cash carry | **NOT DEPLOYABLE** | The eight active dated contracts in the current snapshot do not establish historical economics. Decision-time multiplier, fees, minimum/quantity tick, lifecycle-active interval, and delivery-cashflow linkage are absent; 228 aligned-depth observations and 96 sensitivity fills yield zero defensible realized trades. |
| Calendar curve / maker-first | **NOT DEPLOYABLE** | The purged walk-forward replay has 2,052 signal buckets, fewer than the 3,601 needed for one fold, so it has zero valid OOS folds and endpoints. Its 193 modeled maker fills and 53 modeled complete hedges have no own-order events. |
| Passive profile-MM | **NOT DEPLOYABLE** | The frozen OOS sensitivity has 27 modeled fills, 8 executable markouts, and 19 unavailable endpoints; mean executable markout is -1.2487 bps. It has no own-order or reconciled account evidence, so PnL is unavailable. |
| Perpetual funding basis | **NOT DEPLOYABLE** | Its 5,945 funding observations are not cash-interpretable: rate/accrual/payment semantics and cash linkage are missing. It therefore supplies no funding-carry PnL. |

The narrow re-open condition is **extended immutable capture plus point-in-time historical specifications and own-order/reconciled account evidence, followed by frozen OOS evaluation**. Until that sequence is complete, no line may be deployed, presented as live-equivalent, allocated capital, or described with realized PnL.
