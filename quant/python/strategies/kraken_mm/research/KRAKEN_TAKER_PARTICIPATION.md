# Kraken BTC taker exit and participation research

**Status:** research/shadow only; LIVE unchanged. No services were restarted and
no orders were placed, edited, or cancelled by this work.

## Verdict

| Use case | Verdict | Reason |
|---|---|---|
| Hard-delta / margin emergency exit | **CONDITIONAL PASS** | Crossing is normally economically worse, but is justified as a capped reduce-only risk fuse when waiting can violate the portfolio hard limit or margin reserve. |
| Momentum/toxicity-only exit | **FAIL** | The no-lookahead expected-wait gate did not improve the maker baseline on any instrument. |
| Stale pinned reduce-only exit at hard delta | **CONDITIONAL PASS** | Only after the instrument timeout and only while still at/above hard delta; normal antifarm reversals remain unchanged. |
| Perp/Sep basis participation | **FAIL** | 3 qualifying events on 1 day; mean 30m result **-4.90 bps** after conservative two-leg taker round-trip costs. |
| Perp/Dec basis participation | **FAIL** | 3 qualifying events on 2 days; mean 30m result **-70.89 bps**, 0% positive. |
| “Wide spread makes taker attractive” | **FAIL** | A wide spread directly raises crossing cost. Only a larger independently measured mispricing or urgent inventory loss can outweigh it. |

The narrow conclusion is: retain maker-first behavior. Permit taker only as a
hard risk fuse, default OFF behind a new flag if this is reworked. Do not enable
taker participation.

## Evidence and assumptions

### Windows

- Replay: **2026-08-06 10:33 UTC through 2026-08-13 07:00 UTC**
- **9,849 aligned one-minute observations across 8 UTC dates**
- BBO: `kraken_eu.book_snapshots`, minute-end `argMax` from second snapshots
- OHLC/trades: Kraken public Charts API, 1m `trade` candles
- Current operations telemetry: `kraken_mm` account, fill, leg, and quote tables,
  **2026-08-20/21**
- No lookahead: all momentum, volatility, fill-probability, basis-fair, and
  latency estimates use only observations available before the decision.

Historical full-spread distributions:

| Instrument | n | median | p90 | mean |
|---|---:|---:|---:|---:|
| Sep `FF_XBTUSD_260925` | 9,850 | 20.89 bps | 115.40 bps | 37.95 bps |
| Dec `FF_XBTUSD_261225` | 9,850 | 44.80 bps | 238.09 bps | 92.62 bps |

Current LIVE quote telemetry is even wider for Sep: median **137.58 bps**,
p90 **499.91 bps**. Dec median is **44.85 bps**. PF is tight: p90
**0.14 bps**, with a conservative **1 bp** floor used in the replay.

### Fees and execution

- Maker: **2 bps**
- Taker: **5 bps**
- Source: current Kraken Tier-1 futures schedule
  ([Kraken fee schedule](https://www.kraken.com/features/fee-schedule)); the
  account telemetry confirms 2 bps maker but does not populate taker fee.
- Exit taker slippage: 1 bp beyond BBO
- Participation dated-leg slippage: `max(1 bp, 5% × full spread)`, capped 5 bps
- Hedge latency: trailing p90 absolute PF 1m return divided by `sqrt(60)`
- Maker fill: future candle must trade 0.5 bp *through* the resting touch
- Participation charges both legs, both entry and exit, with taker fees on.

Book quantities in the recorder are not usable for depth replay, so results are
valid only for the existing **0.0001 BTC** clip. This is a reason not to scale.

## Policy replay

Emergency events were sampled when absolute trailing 5m momentum exceeded
8 bps on PF or 12 bps on dated futures, with a 30m event cooldown. This creates
repeatable adverse-selection stress; it does not pretend that inventory was
actually at the hard band on every event.

| Instrument | Events / days | Maker fill in 5m | B immediate taker minus A | C gate minus A |
|---|---:|---:|---:|---:|
| PF | 190 / 8 | 81.6% | **-3.06 bps** mean | **-2.00 bps** mean |
| Sep | 118 / 8 | 52.5% | **-16.50 bps** mean | **-2.60 bps** mean |
| Dec | 143 / 8 | 39.2% | **-32.74 bps** mean | **-1.81 bps** mean |

- **A — maker-only/current:** correcting reduce-only order at touch; measure
  maker fill within 5m, otherwise conservatively liquidate at terminal BBO.
- **B — hard/emergency taker:** immediate BBO cross, 5 bps fee + 1 bp slippage.
- **C — expected adverse move gate:** take when
  `0.5×|ret_5m| + q90(|ret_1m|, trailing 60m)×sqrt(5)×(1-p_fill)`
  exceeds `half_spread + 5bp fee + 1bp slippage`.
- **D — basis threshold:** lagged 6h median future/PF basis; enter only when
  absolute residual exceeds conservative two-leg taker round-trip cost plus
  8 bps (Sep) or 6 bps (Dec), then evaluate fixed 30m convergence.

B was worse than A on all 8 PF dates and all 8 Sep dates. Dec was better on only
1 of 8 dates. C also lost versus A and therefore must not be used as an
independent momentum/toxicity trigger.

### Basis participation

| Pair | Events / days | Entry cost | Round-trip cost | Gross 30m | Net 30m | Positive |
|---|---:|---:|---:|---:|---:|---:|
| PF/Sep | 3 / 1 | 13.43 bps mean | 26.87 bps | +21.97 bps | **-4.90 bps** | 33.3% |
| PF/Dec | 3 / 2 | 35.85 bps mean | 71.70 bps | +0.81 bps | **-70.89 bps** | 0% |

The PF/Sep mean is driven by one event; its median net is **-26.49 bps**.
Neither pair has enough events or positive net evidence to pass.

## Operational evidence

The LIVE implementation already sends `mkt` + `reduceOnly=true` on its current
hard-band auto-flatten path. Four ClickHouse `flatten:max_net_delta` markers
were recorded from 2026-08-21 10:47 through 14:04 UTC; a later journal event
also occurred at 16:04 UTC.

The journal contains a relevant failure mode: 184 repeated Dec flatten attempts
returned `invalidSize` before corrected-lot attempts were accepted. Across the
captured flatten-result lines there were 21 `placed`, 184 `invalidSize`, and 4
`wouldNotReducePosition` results (the count includes a separate ETH unit).
Therefore “request sent” must never be treated as “risk reduced”; verify the
position delta and stop retry storms on terminal rejects.

## Exact proposed exit rule

This is a proposal for shadow/paper validation, not a LIVE change.

### Eligibility

1. `KRAKEN_MM_TAKER_EXIT_ENABLED=0` by default.
2. A taker exit is eligible only when:
   - `abs(portfolio_net) >= hard_delta` (**0.001 BTC** currently), or
   - `available_margin / portfolio_value <= 20%`, or
   - an operator emergency/kill state requests flatten.
3. It must close an existing position that contributes to the net breach.
   `reduceOnly=true` is mandatory and quantity is:
   `min(abs(contributing_position), abs(net)-0.5*soft, 0.0001 BTC)`.
4. Never create an opposite position, never use taker for an inventory add, and
   never increase the configured clip.

### Instrument thresholds

| Instrument | Passive wait at hard | Normal max full spread to cross | Clip / attempt | Cooldown |
|---|---:|---:|---:|---:|
| PF | 2s | 5 bps | 0.0001 BTC | 5s |
| Sep | 8s | 40 bps | 0.0001 BTC | 5s |
| Dec | 10s | 60 bps | 0.0001 BTC | 5s |

At a normal hard breach: cancel non-RO adds, keep/place the correcting RO maker
at touch, and cross only if it remains unfilled for the table timeout and the
breach still exists. Choose the cheapest *contributing* position by
`half_spread + 5bp + slippage`; usually this is PF. Do not open a hedge on PF to
avoid closing an expensive dated leg because that would violate reduce-only.

Immediate crossing, regardless of the table spread cap, is allowed only if
`abs(net) >= 1.25×hard`, margin ratio is at most **10%**, expiry is under 24h
with no reliable touch, or the operator requests emergency flatten. Even then,
one attempt is capped at 0.0001 BTC and the position must be re-read afterward.

### Toxicity, expiry, and antifarm

- Momentum/toxicity alone cannot trigger taker; policy C failed.
- It may shorten the remaining passive timer only inside an existing hard or
  margin breach, using the tested C formula.
- No new participation in a dated contract inside **7 calendar days** of
  expiry. Prefer closing contributing PF inventory first; close the dated leg
  only if it is the exposure that must be reduced.
- A stale/pinned RO maker order may be cancelled and crossed only after the
  instrument timeout while hard eligibility remains true.
- Antifarm is unchanged for normal maker reversals. A taker exit does not clear,
  shorten, or bypass antifarm memory for subsequent non-RO quotes.

### Kill switches

Block taker and cancel the taker workflow when any of these holds:

- position/account snapshot older than 2s, unknown signed position, or missing
  two-sided BBO;
- PF BBO older than 1s or dated BBO older than 3s;
- `reduceOnly` unavailable, omitted, rejected, or response is
  `invalidSize`/`wouldNotReducePosition`;
- two non-terminal send failures, or no observed position reduction within 2s;
- gateway disconnected, deadman unhealthy, kill flag active, or margin values
  are non-finite;
- six taker clips in 10 minutes globally, until operator review;
- after net falls below soft, impose a 30s global taker-exit cooldown.

## Participation rule (shadow only; execution remains FAIL/OFF)

If more data are collected, log but do not send when:

1. Fair basis is the lagged 6h median and has at least 360 observations.
2. Both books are fresh and the residual persists for two snapshots at least
   500ms apart.
3. Two-leg conservative round-trip cost includes four taker fees, both entry
   and exit half-spreads, slippage, and hedge latency.
4. Sep threshold:
   `abs(residual) > max(180 bps, roundtrip_cost + 8 bps)`.
5. Dec threshold:
   `abs(residual) > max(80 bps, roundtrip_cost + 6 bps)`.
6. Shadow clip is 0.0001 BTC per leg, cooldown 30m, no averaging down, and
   hedge-latency kill at 500ms.

Promotion requires at least 200 non-overlapping shadow events on at least 20
dates, positive mean and median after-fee 30m result, positive lower 95%
bootstrap confidence bound, and no single date contributing over 20% of PnL.
The present sample is far below every promotion requirement.

## Reproduction and outputs

Run from `kraken_mm/`:

```bash
python3 research/run_taker_participation.py
```

Outputs:

- `research/run_taker_participation.py`
- `research/out/kraken_taker_participation_summary.json`
- `research/out/kraken_taker_participation_events.json`
- `research/out/kraken_taker_participation.png`

Limitations: minute candles cannot resolve sub-minute trade ordering; PF
historical BBO was unavailable in the dated-book recorder, so the replay uses a
conservative 1 bp PF full-spread floor derived from current LIVE telemetry;
depth is unavailable; actual hard-band incidence is sparse. These limitations
favor continued shadowing, not LIVE enablement.
