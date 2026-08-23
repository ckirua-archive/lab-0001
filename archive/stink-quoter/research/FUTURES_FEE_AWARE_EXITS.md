# Futures fee-aware exits

**Generated:** 2026-08-11T17:41:47.645948+00:00

## Verdict

**KEEP IMMEDIATE TAKER EXITS. NO PASSIVE-EXIT PAPER/PROMOTE.**

Current live behavior is reduce-only **market** for every trail/timeout exit; the sim baseline likewise charges maker entry (unless crossed) plus 5 bps taker exit.
The train-selected passive variants failed holdout net and DD in both fill profiles. Thus the best policy in this campaign is the unchanged immediate reduce-only taker exit.

## Broker capability and current behavior

- Kraken Futures REST is generic enough to submit `orderType="lmt"` with `postOnly="true"` (already used for entries), and `reduceOnly="true"` (already used for exits); cancel-by-order/client ID is available. A passive reduce-only exit and cancel/reprice/fallback state machine is therefore technically feasible.
- Current `execute_exits` always sends `orderType="mkt"` + `reduceOnly="true"`. It does not attempt a passive limit. All 15 recorded live exits are taker.
- Live fees and sim defaults are tier-0 maker **2 bps**, taker **5 bps**. Recorded entry mix is 9 maker, 5 taker, 1 unknown.
- No live broker state machine was added because the research gate failed. A safe future implementation must reconcile partial fills, atomically cancel before fallback, retain reduce-only, reject marketable post-only prices, and cap total exit latency.

## Honest resolution limit

Research bars are 1 minute. Passive orders start on the next bar, require strict trade-through, and use a queue probability. 1/2/5/15/30/60-second chase/timeout settings cannot be distinguished: each becomes one next-bar attempt then fallback. No sub-minute result is claimed.

## Canonical baseline

- live10 `DEFAULT_LIVE_PF`, $100, max_pos=1, trail +8/−4, timeout 30m
- depth [0.01,0.03], flow on; fees maker/taker = 2/5 bps
- train 2026-01-01→2026-02-15; holdout 2026-02-15→2026-04-01

| profile | net / maxDD | gross | entry fees | exit fees | fills |
|---|---:|---:|---:|---:|---:|
| calibrated | 33.09 / -1.90 | 57.99 | 9.25 | 15.65 | 803 |
| live_like | -10.82 / -11.80 | 17.14 | 13.97 | 13.98 | 714 |

The exact baseline matches the current canonical harness (`FUTURES_EXEC_TUNING.md`): calibrated **$33.09 / −$1.90**, live_like **−$10.82 / −$11.80**.

## Train-selected policies

### baseline

`passive_to120_rp60_adv8_inside1`: `{"adverse_bps": 8.0, "maker_timeout_s": 120.0, "near_touch_bps": 1.0, "reprice_s": 60.0}`

| profile | baseline net/DD | policy net/DD | Δnet | maker share | fallback | exit fees |
|---|---:|---:|---:|---:|---:|---:|
| calibrated | 33.09 / -1.90 | 6.87 / -2.49 | -26.22 | 48.3% | 51.7% | 9.18 |
| live_like | -10.82 / -11.80 | -30.39 / -30.88 | -19.57 | 35.5% | 64.5% | 9.59 |
### entry_pack

`passive_to300_rp60_adv12_inside0`: `{"adverse_bps": 12.0, "maker_timeout_s": 300.0, "near_touch_bps": 0.0, "reprice_s": 60.0}`

| profile | baseline net/DD | policy net/DD | Δnet | maker share | fallback | exit fees |
|---|---:|---:|---:|---:|---:|---:|
| calibrated | 40.59 / -1.69 | 7.58 / -2.57 | -33.01 | 57.4% | 42.6% | 7.37 |
| live_like | -8.27 / -9.61 | -24.63 / -24.97 | -16.37 | 51.1% | 48.9% | 7.68 |

## Fee saving versus delay cost

- On baseline entries, calibrated passive execution saved **$7.96 total fees** (**$6.47 exit fees**) but lost **$34.18 gross**, for **−$26.22 net**; live_like saved **$6.18 fees** but lost **$25.75 gross**, for **−$19.57 net**.
- On the entry pack, calibrated saved **$9.06 total fees** (**$7.18 exit fees**) but lost **$42.08 gross**, for **−$33.01 net**; live_like saved **$8.25 fees** (**$5.83 exit fees**) but lost **$24.62 gross**, for **−$16.37 net**.
- Entry-pack passive exits delayed all 578/569 completed trades (calibrated/live_like), averaged 87/114s, and fell back taker 246/278 times. No exit was abandoned because fallback is mandatory, but position occupancy reduced completed fills by 171/122 versus baseline.

## Robustness

Maker-fill sensitivity p=[0.3, 0.5, 0.7, 0.9] all clears net+DD gates: **no**. Taker fallback fees were stressed at [5.0, 7.5, 10.0] bps.

## Live 15-trade counterfactual

- actual gross/net: $0.113 / $-0.373
- actual exit fees: $0.287
- maximum conditional maker-exit saving: $0.172
- all-maker upper-bound net: about **−$0.201** (still negative)
- exit-arm telemetry: 9/15; post-exit path sufficient to price delay: 0
- Therefore no honest claim is made about how often delay would cost more than fees saved.

## Promotion

**KEEP IMMEDIATE TAKER; NO PASSIVE-EXIT PAPER/PROMOTE.** Best passive-on-entry-pack was train-selected `passive_to300_rp60_adv12_inside0`, but holdout collapsed to calibrated 7.58 / -2.57 and live_like -24.63 / -24.97. Fill-probability sensitivity does not clear any promotion case. One-minute data cannot validate second-level chasing; a future attempt requires tick/L2 paper instrumentation before any live code.

Research only. No live parameters, services, or deployment were changed.
