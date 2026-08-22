# Kraken ETH feature-arms equity bake-off

**Run:** 2026-08-21 13:40 UTC  
**Command:** `PYTHONPATH=. /home/dev/.venvs/dev/bin/python kraken_mm/research/run_features_equity_sim.py --underlying ETH`  
**Mode:** full bake-off (`smoke=false`), fees on, research only. LIVE configuration and services were untouched.

## Data and methodology

- Products: `PF_ETHUSD`, `FF_ETHUSD_260925`.
- Public Kraken Futures REST trades: 314 total (`PF_ETHUSD` 182, `FF_ETHUSD_260925` 132).
- Full window: `2026-08-21T09:17:29.246Z` to `2026-08-21T13:40:29.646Z` (263.0 minutes).
- Split: chronological 50% train / 50% holdout, matching the BTC bake-off methodology. Only holdout is scored.
- Holdout: 26,272 dense book rows and 208 trades.
- Books: public ticker polls plus last-trade-mid synthetic BBO at one tick when historical polls were unavailable.
- Fee model: 2 bps maker fee on every fill; mark-to-mid equity and 5-second markout-adjusted PnL.
- USD-equivalent freeze: $100 equity; spot mid $2,384.15; clip 0.00419437 ETH; hard net delta 0.0167775 ETH; max position 0.0209718 ETH.
- Live poll context: PF spread mean 0.485 bps / median 0.419 bps (69 polls); Sep future mean 14.995 bps / median 8.346 bps (69 polls).

This is the same engine, chronological split, fee treatment, markout horizon, equity freeze, and arm definitions used for BTC. The ETH port changes symbols, tick/size metadata, `ETHUSDT` basis symbol, and converts the BTC research USD notionals into ETH coin sizes at the observed ETH mid.

## Holdout metrics and ranking

Ranking uses 5-second markout-adjusted PnL as the primary score, then final equity, drawdown, and participation. PASS/FAIL/CONDITIONAL is relative to the ETH baseline on this single holdout window.

| rank | arm | verdict vs baseline | final equity USD | max DD USD | markout-adj USD | fills | mean quote spread bps | max abs net ETH |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `toxicity` | **PASS** | 0.0114 | 0.1306 | 0.1378 | 11 | 6.74 | 0.012 |
| 2 | `discrete_soft_0.4` | **PASS** | -0.0080 | 0.0943 | 0.1250 | 12 | 6.71 | 0.008 |
| 3 | `cartea_alpha` | **CONDITIONAL** | -0.0313 | 0.1430 | 0.1115 | 14 | 6.85 | 0.012 |
| 4 | `baseline` | reference | -0.0261 | 0.1461 | 0.1069 | 13 | 6.72 | 0.012 |
| 4= | `tighter_fee_floor` | **FAIL** | -0.0261 | 0.1461 | 0.1069 | 13 | 6.72 | 0.012 |
| 4= | `tighter_quote_5` | **FAIL** | -0.0261 | 0.1461 | 0.1069 | 13 | 6.72 | 0.012 |
| 7 | `rv_widen` | **FAIL** | -0.0383 | 0.1590 | 0.0897 | 7 | 7.26 | 0.012 |
| — | `basis_binance_0.5` | **CONDITIONAL — unavailable** | — | — | — | — | — | — |

### Arm verdicts

- **PASS — toxicity:** best primary score, +0.0309 USD (+28.9%) versus baseline, positive final equity, and lower drawdown, though fills fell from 13 to 11.
- **PASS — discrete soft:** +0.0181 USD (+16.9%) markout-adjusted, materially lower drawdown, and lower peak net delta; one fewer fill.
- **CONDITIONAL — Cartea:** +0.0046 USD (+4.3%) and one more fill, but final equity was 0.0052 USD worse. The improvement is too small and internally mixed for PASS.
- **FAIL — tighter fee floor / quote 5:** no demonstrated behavioral or economic difference from baseline; all reported outcomes were identical on this tape.
- **FAIL — RV widen:** -0.0172 USD (-16.1%) versus baseline, worse equity/drawdown, and participation fell from 13 to 7 fills.
- **CONDITIONAL / not evaluated — ETHUSDT basis:** ClickHouse returned an empty `ETHUSDT` overlap for this Kraken window. The runner's fallback row is mechanically baseline-equivalent with `bn=0`; it is excluded from the ranking and is not evidence for or against basis blending.

## Comparison with BTC bake-off

BTC used the same 50% chronological holdout and fee/markout scoring on a 201.5-minute public tape (22,330 holdout books, 496 holdout trades). Its winner was `tighter_fee_floor` at 0.0149 USD markout-adjusted versus baseline 0.0129, with 12 versus 3 fills. Cartea, toxicity, RV widen, and discrete soft were effectively neutral at the much wider BTC baseline; BTC basis was also unavailable because Binance history did not overlap.

ETH differs materially:

- ETH baseline quotes realized about 6.72 bps spread, versus about 20.07 bps for BTC.
- Tightening width helped BTC but was a no-op on ETH in this run.
- ETH toxicity and discrete-soft controls improved the primary score; BTC showed no such separation.
- ETH RV widening created a fill drought and ranked last, consistent with the BTC caution against widening already sparse participation.
- Neither market produced a valid Binance basis comparison, so no cross-market basis conclusion is possible.

## Verdict

**Window verdict: PASS for toxicity and discrete-soft; CONDITIONAL for Cartea; FAIL for tighter width and RV widen; basis unavailable.** Toxicity wins this holdout, but the sample has only 208 holdout trades and 11 winning-arm fills. Treat the ranking as a tuning input, not a promotion or LIVE mandate; require additional non-overlapping ETH windows before adopting an overlay.

## Artifacts

- Raw JSON: `research/out/eth_features_equity_summary.json`
- Equity/diagnostics PNG: `research/out/eth_features_equity_summary.png`
- Generated runner summary: `research/out/eth_features_equity_summary.md`
- Notebook: `notebooks/kraken_eth_features_equity.ipynb`
