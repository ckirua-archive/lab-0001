# Deribit options arb — signal scan
**Scope:** signal / research only. No LIVE. No options order entry. Futures MM paper/LIVE units untouched.
## Data coverage
- ClickHouse `deribit_btc` options books: **0** (gap documented — public REST used for options).
- CH futures instruments with books: **31**.
- CH DVOL rows: **469893** (2026-08-06T10:32:25.252000+00:00 → 2026-08-11T09:00:33.341000+00:00).
- Live / snapshot windows: **12** (splits=['train', 'train', 'train', 'train', 'validate', 'validate', 'validate', 'validate', 'holdout', 'holdout', 'holdout', 'holdout']).
- Option signals emitted: **66176**.
- Public option trades pulled: **29577**; paired C/P residuals n=566 (span_days≈0.9972222222222222).

## Fee assumptions (standard tier, Aug 2026)
- Futures/perp: maker **1.5** bps / taker **3.5** bps of underlying.
- Options: maker **3.0** / taker **3.0** bps of underlying, capped at **12.5%** of premium.
- Economics: **mid** vs **touch (taker)** vs optimistic **maker join**; size capped by displayed L1 (or 0.1 BTC proxy on summaries).

## Per-structure verdicts (holdout when available)
| structure | verdict | n | surv taker | med after-taker bps | mean | capacity $ |
|---|---|---:|---:|---:|---:|---:|
| `iv_rv_vol_premium` | **CONDITIONAL** | 4321 | n/a | **+18.0 vol pp** (not bps) | +18.0 pp | n/a |
| `implied_forward_term` | **FAIL** | 48 | 2.1% | -10.26 | -10.64 | 7770 |
| `pcp_perp` | **FAIL** | 635 | 35.9% | -14.91 | 27.70 | 7767 |
| `pcp_future` | **FAIL** | 632 | 6.8% | -25.64 | -25.87 | 7772 |
| `synthetic_vs_f` | **FAIL** | 632 | 6.8% | -25.64 | -25.87 | 7772 |
| `eagle` | **FAIL** | 956 | 9.9% | -41.02 | -56.95 | 7770 |
| `butterfly` | **FAIL** | 1347 | 0.0% | -51.62 | -65.11 | 7772 |
| `box` | **FAIL** | 2672 | 0.0% | -59.74 | -64.34 | 7770 |
| `jelly_roll_calendar` | **FAIL** | 852 | 0.9% | -68.99 | -73.25 | 7770 |

## Ranked opportunities
1. `iv_rv_vol_premium` — CONDITIONAL (**+18.0 vol pp** DVOL−RV24 — NOT hard arb)
2. `implied_forward_term` — FAIL (med after-taker -10.26 bps, surv 2.1%)
3. `pcp_perp` — FAIL (med after-taker -14.91 bps, surv 35.9%)
4. `pcp_future` — FAIL (med after-taker -25.64 bps, surv 6.8%)
5. `synthetic_vs_f` — FAIL (med after-taker -25.64 bps, surv 6.8%)
6. `eagle` — FAIL (med after-taker -41.02 bps, surv 9.9%)
7. `butterfly` — FAIL (med after-taker -51.62 bps, surv 0.0%)
8. `box` — FAIL (med after-taker -59.74 bps, surv 0.0%)
9. `jelly_roll_calendar` — FAIL (med after-taker -68.99 bps, surv 0.9%)

## Fade proxy (multi-window)
- h1: n=141, still_pos=135, fade_rate=4.3%, mean_delta_bps=-1.16
- h2: n=141, still_pos=137, fade_rate=2.8%, mean_delta_bps=2.33
- h3: n=141, still_pos=136, fade_rate=3.5%, mean_delta_bps=-1.66
- h5: n=141, still_pos=135, fade_rate=4.3%, mean_delta_bps=-1.34

## IV vs RV (vol premium — NOT hard arb)
- DVOL latest: **35.82%**; RV24: **17.78%**; premium: **18.04** pp; verdict **CONDITIONAL**.

## CH futures calendar (no options)
- n=15115, median adjacent calendar 3.29 bps (std 164.24).

## Promote criteria (future paper scanner unit)
- Holdout survival_taker >= 15% after standard fees + touch economics
- Holdout median_edge_after_taker_bps >= 5 bps of forward notional
- Capacity median >= $5k notional with displayed-size caps
- Fade: >50% of positive signals still positive at horizon h=2 windows
- Multi-session: >= 3 distinct UTC days of option books (upgrade CH ingest)
- No LIVE / no options OE until paper unit PASS on fresh holdout

### Current CONDITIONAL/PASS
- `iv_rv_vol_premium`: CONDITIONAL (holdout med=n/a, surv=n/a)

## Paths
- `summary_json`: `/home/dev/dev/lab/deribit/research/out/options_arb_summary.json`
- `signals_csv`: `/home/dev/dev/lab/deribit/research/out/options_arb_signals.csv`
- `plots`: `/home/dev/dev/lab/deribit/research/out/options_arb_*.png`
- Markdown: `research/OPTIONS_ARB_SIGNAL_SCAN.md`
- Notebook: `notebooks/options_arb_signal_scan.ipynb`

## Ruthless read
Kill weak ideas: if after-cost touch median is ≤0 or survival ≪ promote bar, structure is FAIL regardless of mid-only mirages. Mid edges without touch+fees are vanity. IV−RV is carry, not arb.

## Train vs holdout (ATM / best-direction where applicable)

| structure | train n | train med bps | holdout n | holdout med bps | holdout surv |
|---|---:|---:|---:|---:|---:|
| `box` | 2660 | -62.16 | 2672 | -59.74 | 0.0% |
| `butterfly` | 1344 | -50.82 | 1347 | -51.62 | 0.0% |
| `eagle` | 956 | -41.04 | 956 | -41.02 | 9.9% |
| `implied_forward_term` | 48 | -8.70 | 48 | -10.26 | 2.1% |
| `jelly_roll_calendar` | 852 | -67.99 | 852 | -68.99 | 0.9% |
| `pcp_future` | 632 | -25.02 | 632 | -25.64 | 6.8% |
| `pcp_perp` | 652 | -14.43 | 635 | -14.91 | 35.9% |
| `synthetic_vs_f` | 632 | -25.02 | 632 | -25.64 | 6.8% |

## Multi-day option trades (public REST)

- Pulled **29577** BTC option prints
- Paired same-minute C/P residuals: **n=566**, span ≈ **1.00** days
- median C−P=0.0085, std=0.10198231040051402
- Trade-paired C-P without synced F — coverage/health check, not hard arb.

## Ruthless read

All hard-arb structures FAIL after touch+fees. pcp_perp shows ~36% taker survival with NEGATIVE median (-15 bps): right-tail mirages from sticky wide quotes, not a tradable edge. Low fade_rate among those positives is persistence of junk, not alpha. Only IV-RV vol premium is CONDITIONAL and explicitly not hard arb.

## What (if anything) deserves a paper scanner unit

**Nothing for hard arb.** Do not promote PCP/box/fly/jelly-roll to a paper OE unit.

**Optional research-only follow-up (still no OE):** a **DVOL−RV carry monitor** (vol premium), clearly labeled non-arb, only after:
1. Ingest Deribit option books into `deribit_btc` (or a new `deribit_opt`) for ≥5 UTC days
2. Recompute ATM PCP with L2 sizes + latency sync vs dated futures
3. Holdout still shows FAIL on hard structures (confirm kill) and CONDITIONAL on vol premium with a hedge plan

## Reproduce

```bash
cd /home/dev/dev/lab/deribit
PYTHONPATH=research /home/dev/.venvs/dev/bin/python research/run_options_arb_signal_scan.py \
  --use-existing-snaps --windows 6 --interval-s 30 --book-top 40
```
