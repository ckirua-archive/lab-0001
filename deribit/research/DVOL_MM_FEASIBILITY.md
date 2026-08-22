# DVOL market-making feasibility

**Run:** 2026-08-21 16:58 UTC · background research only · **no orders placed**, private endpoints read-only.
**Kraken LIVE, Deribit paper units, and carry-feed files untouched.** All code here is in new modules (`research/dvol_mm/`).

---

## Verdict: **FAIL**

**DVOL *is* tradable on Deribit for this account.** Two linear USDC-settled futures exist and margin is
technically sufficient to quote them. The failure is not fees, not tick size, and not margin.

**It fails because the instrument does not trade.** `BTCDVOL_USDC-26AUG26` has printed **8 times in 30.4
days of listing** — all 8 within a single UTC session — for **$4,401 of lifetime notional**.
`BTCDVOL_USDC-30SEP26` has **never traded**. 29 of 30 listed days saw zero prints.

Ranked failure reasons:

| # | Reason | Evidence |
|---|--------|----------|
| 1 | **No order flow** | 8 lifetime prints on front, 0 on back; 1 of 30 days had any trade |
| 2 | **No forecast edge** | walk-forward OU on DVOL is *worse* than a random walk at every horizon (skill −1.2% to −4.6%) |
| 3 | **Unhedgeable inventory** | only offset is an option strip; account cannot reach minimum straddle size |
| 4 | **Risk/reward inverted** | achievable ≈ **$0.08–0.15/day**; 1σ settlement risk at max size = **$11.18 = 54% of equity** |

Fees and tick are actively *favourable*: one tick (0.1 pt ≈ 25 bps of price) is ~17× the 1.5 bps maker
fee. That is the one encouraging fact, and it is irrelevant without flow.

**No paper unit proposed. Nothing to enable.**

---

## Phase 1 — feasibility

### 1.1 Instruments found (exact names)

DVOL futures are **easy to miss**: they do not appear under `get_instruments?currency=BTC` or `ETH`.
They are `USDC`-quoted, so only `currency=any` or `currency=USDC` returns them.

| instrument | kind | type | settle | tick | contract | min amt | maker | taker | max lev | listed | expires |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `BTCDVOL_USDC-26AUG26` | future | linear | USDC | 0.1 | 0.1 | 0.1 | 1.5 bps | 3.5 bps | 10 (5 non-default) | 2026-07-22 (30.4d) | 2026-08-26 (4.63d) |
| `BTCDVOL_USDC-30SEP26` | future | linear | USDC | 0.1 | 0.1 | 0.1 | 1.5 bps | 3.5 bps | 10 (5 non-default) | 2026-08-19 (2.4d) | 2026-09-30 (39.6d) |

- Both reference `price_index = btcdvol_usdc`, monthly settlement, `product_group TIER_3`.
- Verified absent from `BTC/future`(13), `BTC/option`(1066), `ETH/future`(13), `ETH/option`(924), all
  `*_combo`, `spot`, and from `expired=true` — DVOL futures have **never** existed under BTC/ETH.
- `ethdvol_usdc` exists as an **index** (`get_index_price_names`) but **no ETH DVOL future is listed**.
- Notional convention confirmed empirically: `notional = amount × price` (103.4 × 42.56 = $4,401 = reported `volume_usd`).
- Block trades require `block_trade_min_trade_amount = 200,000` — ~$8.5M notional, irrelevant here.

**So: DVOL is not index-only. It is genuinely tradable. It is simply dormant.**

### 1.2 Real book depth and spread (640 snapshots, 55-minute window, 5s interval)

| instrument | spread | as % of mid | ticks | L1 bid / ask | distinct L1 pairs in 55 min | mid | index | mark |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BTCDVOL_USDC-26AUG26` | **8.70 pts** | **22.0%** | 87 | 78.8 / 17.0 | **4** | 39.55 | 41.82 | 39.70 |
| `BTCDVOL_USDC-30SEP26` | **313.9 pts** | **161%** | 3139 | 20.0 / 1.0 | 3 | 195.05 | 41.82 | 39.50 |

Quantifying "how thin/wide":

- The front book is **effectively frozen** — 4 top-of-book changes in 55 minutes (spread range 7.8–8.8 pts).
- Front mid sits **2.27 pts below the index**; a resting bid wall of ~79 contracts sits ~6.6 pts under index.
- The back contract's only ask is at **352.0 against an index of 41.82** — 8.4× fair. Not a market.
- During the sampled hour the index traded 39.4 → 47.1 → 41.8 while the book did not move at all.

### 1.3 ClickHouse: index history vs tradable-instrument history

The ~470k rows are the **index tape only**. This is the decisive distinction:

| source | rows | detail |
|---|---:|---|
| `deribit_btc.volatility_indexes` | **469,893** | `index_name='btc_usd'`, 2026-08-06 12:32 → 2026-08-11 11:00, range 33.83–36.37, **255 distinct values** |
| `deribit_btc.book_snapshots` where DVOL | **0** | no DVOL instrument books |
| `deribit_btc.trades` where DVOL | **0** | no DVOL instrument trades |
| `deribit_btc.instruments` where DVOL | **0** | DVOL never ingested (34 instruments, all BTC futures/spot) |

Consequences: (a) there is **no replayable DVOL instrument history**, so a fill-level MM backtest is
impossible and any sim is hypothetical; (b) the index tape is stale (ends Aug 11) and its whole range
(33.83–36.37) sits *below* today's 41.8; (c) 255 distinct values over 5 days means the index is
2-decimal quantised and barely moves — it is not a high-frequency signal.

Long history was therefore taken from the public API: 401 daily bars (range 33.81–82.62, mean 43.03),
1000 hourly bars, and ~1-second bars for the traded session.

### 1.4 Account / margin feasibility (read-only — no orders)

| currency | equity | available | margin model | cross-collateral |
|---|---:|---:|---|---|
| BTC | 0.00091021 (≈$70.5) | 0.00091021 | `segregated_pm` | **false** |
| USDC | **20.5075** | 20.5075 | `segregated_pm` | **false** |

- Cross-collateral is **off** and the model is segregated, so the **BTC balance cannot margin a
  USDC-settled DVOL future**. Usable collateral for DVOL is **$20.51**.
- Min lot = 0.1 contracts ≈ **$4.26 notional**; initial margin ≈ **$0.85** at 5× non-default leverage.
- Affordable: ~**24 minimum lots** / max **2.41 contracts** ($102.54 notional).
- Rate limits are ample (500 quotes/s burst; 5/s trading).

**Margin is feasible. It is not the blocker.** Two-sided min-size quoting is within reach.

---

## Phase 2 — model

Fair value of a DVOL future is `E[DVOL_index at expiry]`, not spot DVOL. All fits are expanding-window
walk-forward; a forecast at *t* uses only data ≤ *t* (enforced by tests that perturb the future and
assert earlier forecasts are bit-identical).

### 2.1 OU / mean reversion on DVOL — fits in-sample, **no out-of-sample skill**

In-sample (401 daily bars): `kappa=0.0689`, `theta=43.12`, `sigma=2.51`, **half-life 10.1 days**, R²=0.872.

Walk-forward against benchmarks:

| horizon | n | RMSE | RMSE random-walk | **skill vs RW** | dir. hit rate |
|---|---:|---:|---:|---:|---:|
| 1d | 277 | 2.436 | 2.409 | **−1.2%** | 0.516 |
| 3d | 275 | 3.676 | 3.584 | **−2.6%** | 0.493 |
| 5d | 273 | 4.435 | 4.240 | **−4.6%** | 0.538 |
| 10d | 268 | 5.874 | 5.666 | **−3.7%** | 0.599 |

**The OU forecast is worse than "tomorrow equals today" at every horizon.** A 10-day half-life is too
slow relative to daily noise to be exploitable. There is no forecast-anchored mid better than spot, which
removes the intended core of the quote model.

### 2.2 HAR-RV — genuinely forecastable, but it is the wrong variable

| horizon | n | RMSE | RMSE RW | skill vs RW | hit rate |
|---|---:|---:|---:|---:|---:|
| 1d | 337 | 17.98 | 20.40 | **+11.9%** | 0.635 |
| 5d | 329 | 20.81 | 26.31 | **+20.9%** | 0.702 |

Realized vol *is* predictable; the DVOL index is not. HAR skill does not transfer to a DVOL futures quote.

### 2.3 IV−RV premium — large sign flip worth flagging

`DVOL = 41.81` vs `RV24 = 101.1%` → premium **−59.3 pp**. Verified real: BTC moved **6.15% in 24h**
(largest hourly 3.86%, spot ≈ $77.4k).

This is a hard flip from the **+18.0 pp** recorded in `CARRY_TARGET_MM.md`. Caveat honestly: DVOL is a
30-day forward-looking implied measure and RV24 is a 1-day backward realized measure, so a one-day spike
is a **horizon mismatch, not proof of mispricing**. Still relevant to the live paper carry-target unit,
whose tilt sign is driven by this quantity — flagged, not acted on.

### 2.4 Fair value of the front contract, and why both sides are unquotable

| quantity | value |
|---|---:|
| spot index | 41.81 |
| **OU fair value at expiry (4.63d)** | **42.17** |
| forecast sd to expiry | **4.638 pts** |
| exchange mark | 39.70 |
| lifting the ask at 43.9 | **−1.72 pts vs fair value** |
| hitting the bid at 35.2 | **−6.98 pts vs fair value** |

Both sides of the real book are negative-EV against the model. And the forecast sd (4.638 pts) is
**9.3× the 0.5 pt half-spread** a competitive quote would earn — before noting that the OU model has
no walk-forward skill, so even that sd is optimistic.

---

## Phase 3 — sim

### 3.1 Flow-capacity ceiling (**not** hypothetical — bounded by volume that actually printed)

Capture some fraction of every real print at some half-spread, assuming **zero adverse selection**:

| half-spread | capture 25% | capture 50% | capture 100% |
|---|---:|---:|---:|
| 0.1 pt | $0.080/day | $0.160/day | $0.319/day |
| 0.5 pt | $0.421/day | **$0.842/day** | $1.684/day |
| 1.0 pt | $0.848/day | $1.695/day | $3.391/day |
| 4.4 pt (half the current absurd spread) | $3.748/day | $7.497/day | $14.99/day |

The only rows that are even physically meaningful are the tight ones — you cannot win flow quoting 4.4
pts wide when the whole point is to be inside a 22% spread. **Realistic ceiling: $0.16–0.84/day, with
adverse selection assumed away.**

### 3.2 Real-tape markout — MM as passive counterparty to all 8 prints (n=8, one session)

Timestamp-resolved against the real DVOL index (horizons are wall-clock; the `resolution="1"` endpoint
returns ~1-second bars with multi-hour gaps, so bar-offset horizons would be wrong):

| horizon | n | total | mean |
|---|---:|---:|---:|
| +5m | 8 | +$9.24 | +$1.15 |
| +30m | 8 | +$59.79 | +$7.47 |
| +60m | 8 | +$90.27 | +$11.28 |
| +240m | 3 | +$7.43 | +$2.48 |
| final | 8 | **+$91.94** | +$11.49 |

Per-print, the honest reading:

| time (UTC) | MM side | px | size | mk +60m | mk final |
|---|---|---:|---:|---:|---:|
| 08:17:59 | sell | 42.0 | 1.0 | −5.13 | +0.19 |
| 11:20:30 | buy | 35.4 | 1.0 | +7.46 | +6.41 |
| 11:20:30 | buy | 35.0 | 0.1 | +0.79 | +0.68 |
| 15:30:22 | sell | 39.9 | 1.0 | −1.85 | −1.91 |
| 15:30:22 | sell | 40.0 | 1.0 | −1.75 | −1.81 |
| 15:39:19 | sell | 42.7 | **20.0** | +18.00 | +17.80 |
| 15:40:01 | sell | 42.7 | **20.0** | +18.20 | +17.80 |
| 15:41:10 | sell | 42.7 | **59.3** | +54.56 | +52.78 |

This is **not** evidence of a tradable edge, for three reasons:

1. **n = 8, one session.** Zero statistical power.
2. **96% of the value comes from 3 prints** (99.3 contracts sold at 42.7 into an index that then fell to
   41.8) that look like a single participant.
3. **The account cannot hold that size** — see 3.3. Of the five small prints, three were losers.

Note the 11:20 prints: someone sold at 35.0–35.4 while the index was **44.4** — a ~9 point concession
into the stale bid wall. That is what passes for price discovery here.

### 3.3 Equity-constrained reality — the honest bottom line

| quantity | value |
|---|---:|
| usable equity (USDC) | $20.51 |
| max notional at 5× | $102.54 |
| **max position** | **2.41 contracts** |
| share of lifetime volume reachable | **2.33%** |
| share of the largest single print | **4.06%** |
| achievable net / 30d @ 0.1 pt | **$2.37** ($0.078/day, 0.38%/day) |
| achievable net / 30d @ 0.5 pt | **$3.33** ($0.110/day, 0.54%/day) |
| achievable net / 30d @ 1.0 pt | **$4.54** ($0.150/day, 0.73%/day) |
| 1σ settlement risk on one min lot | $0.464 vs $0.050 earned — **reward:risk 1 : 9.3** |
| **1σ settlement risk at max size** | **$11.18 = 54.5% of equity** |

Holding max size to expiry risks **over half the account** on a one-sigma move, to earn **$3.33 a month**.
That is the whole case in two numbers.

### 3.4 Hypothetical MM sim (clearly labelled — weaker evidence)

Synthetic Poisson flow on the gap-free hourly index path, fees on, queue-aware (must quote *inside* the
resting 35.2/43.9 book to receive any flow), inventory cap 1.0 contract with skew, 12 seeds per arm,
train/validate/holdout split.

| split | flow scenario | width | fills | mean net | worst | frac seeds +ve | max\|inv\| | time-in-band |
|---|---|---|---:|---:|---:|---:|---:|---:|
| train | real 8/day | 0.5 pt | 3.4 | **−0.404** | −1.158 | 0.08 | 0.31 | 1.00 |
| train | optimistic 50/day | 0.5 pt | 12.0 | **−1.808** | −2.316 | 0.00 | 1.00 | 1.00 |
| train | fantasy 500/day | 0.5 pt | 23.8 | **−2.171** | −2.464 | 0.00 | 1.00 | 1.00 |
| validate | real 8/day | 0.5 pt | 0.3 | +0.012 | −0.011 | 0.17 | 0.03 | 1.00 |
| validate | fantasy 500/day | 0.5 pt | 8.6 | **−0.155** | −0.742 | 0.33 | 0.46 | 1.00 |
| holdout | real 8/day | 0.5 pt | 1.1 | +0.125 | +0.000 | 0.75 | 0.10 | 1.00 |
| holdout | optimistic 50/day | 0.5 pt | 5.8 | +0.598 | +0.113 | 1.00 | 0.45 | 1.00 |
| holdout | fantasy 500/day | 0.5 pt | 18.7 | +2.102 | +1.851 | 1.00 | 1.00 | 1.00 |
| — | **do nothing** | — | 0 | **0.000** | 0.000 | — | 0.00 | 1.00 |

**Read this as a negative result, not a positive one.** The sign **flips across windows** — every train
and most validate arms lose money, every holdout arm makes money. With 96% one-sided aggressor flow the
MM is forced short and PnL is decided by which way DVOL happened to go, not by spread capture. It is a
directional bet wearing a market-maker costume. Magnitudes are ±$0.1–2.5 in every case, and even the
**fantasy 500 prints/day** arm (1,800× real flow) yields ~$2/day because the inventory cap — set by
equity — binds first.

**Against baselines:** it does not beat doing nothing on any risk-adjusted basis, and it cannot be
distinguished from noise at these magnitudes.

### 3.5 Versus the existing carry-target futures book

`CARRY_TARGET_MM.md` holdout: `carry_target_mm` markout-adj −0.9344, equity −0.2531, 360 fills on
0.05 BTC. Units differ (BTC vs USDC), so no arithmetic comparison is honest. Structurally, though:

- DVOL MM would add an **unhedgeable** vol-index position with **no demonstrated forecast edge**.
- It **concentrates rather than diversifies**: DVOL is already the *input signal* to carry-target's
  tilt. Taking a DVOL futures position stacks exposure on the same variable the existing book uses as a
  predictor.
- It would consume the entire $20.51 USDC balance as margin for ~$3/month of upside.

**Answer to "does DVOL MM add or just add risk?": it just adds risk.**

### 3.6 Index-only fallback — option strip / delta-hedged straddle

Real ATM straddle `BTC-25AUG26-77500-C/P` (3.63d to expiry), underlying $77,451, using
`OPTIONS_ARB_SIGNAL_SCAN.md` fee reality (3 bps of underlying per leg, capped at 12.5% of premium):

| hedges | premium (1 BTC) | fee/leg | round-trip | hedge fees | total cost | % of premium | **vol pp to break even** |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | $2,555.89 | $23.24 | $92.94 | $0.00 | $92.94 | 3.6% | **1.50** |
| 6 | $2,555.89 | $23.24 | $92.94 | $8.11 | $101.07 | 4.0% | **1.64** |
| 24 | $2,555.89 | $23.24 | $92.94 | $32.44 | $125.47 | 4.9% | **2.03** |

The 3 bps-of-underlying leg binds (the 12.5% premium cap would be $160/leg). ATM vega ≈ $61.79 per vol pp.

**Honest answer: fees do *not* kill it — position size does.** A 1.50–2.03 vol pp break-even on a 43.5 IV
straddle is expensive but survivable for a funded account. The blocker is that minimum size is 0.1 BTC
contracts = **$255.59 premium**, against **$70.5 of BTC equity** with cross-collateral off. The account
needs **~3.6× more BTC** to buy one minimum straddle. So the fallback is unreachable before fees matter.

This is also why DVOL inventory is unhedgeable here: the only instrument that offsets vol exposure costs
more than 3× the entire BTC balance to enter once.

---

## What would have to change to revisit

Not worth re-testing until **all** of these hold:

1. Front-month DVOL prints on **≥ 5 distinct UTC days** with **≥ $250k** cumulative notional.
2. Median top-of-book spread **≤ 2.0 pts** (≤ 5% of mid) with **≥ 2 quote updates/minute**.
3. USDC equity **≥ $2,000**, so max size is not 2.4 contracts and a hedge is reachable.
4. A DVOL forecast with **positive** walk-forward skill vs random walk at the relevant horizon.
5. DVOL instrument books ingested into ClickHouse for ≥ 5 days so a real replay sim is possible.

A cheap standing check is `research/dvol_mm/sample_book.py`, which logs spread/depth to JSONL and would
show condition 2 flipping.

## Paper unit

**None proposed.** Criteria 1–4 all fail; there is nothing to soak. `LIVE_ORDERS` is not touched anywhere
by this work, and no unit files were created or edited.

## Artifacts

| what | path |
|---|---|
| Markdown (this) | `research/DVOL_MM_FEASIBILITY.md` |
| Runner | `research/run_dvol_mm_research.py` |
| Data / API module | `research/dvol_mm/dvol_data.py` |
| Models (OU, HAR, walk-forward) | `research/dvol_mm/dvol_model.py` |
| Sim / capacity / straddle fees | `research/dvol_mm/dvol_sim.py` |
| Book sampler | `research/dvol_mm/sample_book.py` |
| Summary JSON | `research/out/dvol_mm_summary.json` |
| Book snapshots (640 × 55 min) | `research/out/dvol_mm_book_samples.jsonl` |
| Plots | `research/out/dvol_mm_market_reality.png`, `research/out/dvol_mm_sim_summary.png` |
| Notebook | `notebooks/dvol_mm_feasibility.ipynb` |
| Tests (25) | `tests/test_dvol_mm.py` |

## Reproduce

```bash
cd /home/dev/dev/lab/deribit

# optional: refresh the live book window (55 min)
python3 research/dvol_mm/sample_book.py \
  --out research/out/dvol_mm_book_samples.jsonl --minutes 55 --interval 5

python3 research/run_dvol_mm_research.py
python3 -m pytest tests/test_dvol_mm.py -q
```

## Honesty notes

- The fill-level sim is **hypothetical**: no DVOL instrument book/trade history exists anywhere (CH or
  public), so order flow is synthetic. Its sign is window-dependent and it is not evidence of edge.
- The real-tape markout is **real but n=8 in a single session**, dominated by three prints, and mostly
  unreachable at this account size. It is descriptive, not inferential.
- The flow-capacity ceiling assumes **zero adverse selection** and is therefore an upper bound only.
- The OU forecast sd (4.638 pts) is used as a risk scale even though the same model has no walk-forward
  skill — that makes the stated risk/reward *optimistic*, not conservative.
- Index-sensitive figures (fair value, markouts, achievable net) shift slightly between runs because DVOL is live; all numbers here are from the single run stamped at the top and are regenerated from `research/out/dvol_mm_summary.json`. The verdict is not sensitive to that drift.
- Nothing here was tuned to produce a negative result: fees, tick, and margin all came out favourable,
  and are reported as such. The instrument's dormancy is the finding.
