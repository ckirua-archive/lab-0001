# Fixed UTC Session × 300-Tick Profile Trend Study

**Profile-conditioned decision: REJECT.** No fixed profile-conditioned session-permission variant passed the predeclared fold-stability screen.

## Exact fixed protocol

| UTC session | Inclusive start | Exclusive end |
|---|---:|---:|
| Asia | 00:00 | 08:00 |
| Europe | 08:00 | 13:00 |
| Us | 13:00 | 21:00 |
| Overnight | 21:00 | 24:00 |

A decision belongs to the fixed UTC session containing its completed five-minute decision time. Boundaries were fixed before evaluation.

**Signal:** Long permission requires log VWAP > HMA(24) > HMA(96), both HMAs above their values 24 bars earlier, EWMA(12) > EWMA(48) > EWMA(144), each EWMA above its value 6/24/72 bars earlier respectively, and mean signed-volume imbalance over the 12 completed bars preceding the decision >= 0.

**Profile:** For each asset, group consecutive raw prints into non-overlapping 300-trade bars and drop the incomplete tail. At each completed five-minute decision use only 300-trade bars whose final print timestamp is <= decision time. The preceding 48 complete tick bars form a typical-price-by-volume histogram with bin width 0.25 times their mean high-low range. The strongest three local volume maxima are HVNs; local minima plus the thinnest bins between HVNs are LVNs. Profile permission is within 30 bps of any HVN or LVN.

**Portfolio/execution:** Long-only, equal weight across eligible assets, unit maximum gross exposure; otherwise cash. Decisions occur at completed UTC hours, so the fixed session boundaries are always decision points. A decision on completed bar t executes at raw-trade VWAP of t+1. Positions earn only later bar-to-bar returns. Each fold starts from cash and any terminal holding is force-closed. Cost is 10.0 bps per unit of one-way turnover.

**Evaluation:** All signal thresholds, UTC boundaries, and all/one-session permission variants were predeclared. No fold estimates parameters or selects sessions for the fold it scores. Accept only if all three fold net returns are strictly positive after costs and worst fold drawdown is no deeper than -20%.

## Fixed profile-conditioned session variants

| Variant | Fold returns | Compound | Worst fold DD | Turnover | Entry legs | EV bps/interval ± SE (n) | Result |
|---|---|---:|---:|---:|---:|---:|---|
| all_sessions | -2.84%, +1.37%, -1.00% | -2.49% | -4.89% | 123.67 | 75 | +3.99 ± +10.14 (68) | reject |
| asia_only | -1.32%, -1.44%, -1.57% | -4.27% | -3.29% | 39.33 | 25 | -12.31 ± +18.95 (21) | reject |
| europe_only | -1.07%, -0.48%, -0.66% | -2.19% | -2.17% | 25.00 | 14 | -7.22 ± +18.09 (15) | reject |
| us_only | +0.75%, +4.79%, -0.51% | +5.04% | -2.52% | 44.00 | 28 | +29.65 ± +19.52 (23) | reject |
| overnight_only | -1.28%, -1.38%, +1.67% | -1.02% | -1.93% | 17.00 | 10 | -3.40 ± +21.11 (9) | reject |

## Session coverage

Coverage is measured only at the common hourly decision grid inside the three scored folds. Each asset at each decision is one observation.

| Session | Decisions | Asset obs. | Near HVN | Near LVN | Either | Core trend | Profile trend | Profile/core |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Asia | 434 | 1736 | 911 (52.5%) | 1335 (76.9%) | 1449 (83.5%) | 45 | 28 | 62.2% |
| Europe | 272 | 1088 | 541 (49.7%) | 807 (74.2%) | 872 (80.1%) | 36 | 17 | 47.2% |
| Us | 469 | 1876 | 920 (49.0%) | 1411 (75.2%) | 1560 (83.2%) | 52 | 30 | 57.7% |
| Overnight | 176 | 704 | 369 (52.4%) | 532 (75.6%) | 581 (82.5%) | 21 | 11 | 52.4% |

## HVN/LVN interactions by session

Each cell is a separately run, fixed session-only strategy. `Core` has no profile gate; HVN, LVN, and Either apply the named fixed location gate to the identical trend signal.

| Session | Interaction | Fold returns | Compound | Worst DD | Turnover | Trades | EV bps ± SE (n) | Stable? |
|---|---|---|---:|---:|---:|---:|---:|---|
| Asia | Core | -2.20%, -3.92%, -2.20% | -8.10% | -6.49% | 66.00 | 42 | -15.36 ± +19.92 (34) | no |
| Asia | HVN | -3.41%, -1.24%, -1.57% | -6.11% | -3.41% | 24.00 | 13 | -42.87 ± +26.68 (12) | no |
| Asia | LVN | -1.32%, +0.88%, -1.70% | -2.14% | -3.29% | 34.33 | 22 | -3.91 ± +20.22 (18) | no |
| Asia | Either | -1.32%, -1.44%, -1.57% | -4.27% | -3.29% | 39.33 | 25 | -12.31 ± +18.95 (21) | no |
| Europe | Core | -1.86%, +1.81%, +0.18% | +0.09% | -3.59% | 42.33 | 29 | +7.26 ± +13.75 (27) | no |
| Europe | HVN | +0.00%, -0.04%, -0.71% | -0.75% | -1.59% | 12.00 | 7 | -2.34 ± +31.31 (6) | no |
| Europe | LVN | -1.07%, -0.48%, -0.66% | -2.19% | -2.17% | 25.00 | 14 | -7.22 ± +18.09 (15) | no |
| Europe | Either | -1.07%, -0.48%, -0.66% | -2.19% | -2.17% | 25.00 | 14 | -7.22 ± +18.09 (15) | no |
| Us | Core | -2.32%, +0.33%, +0.81% | -1.20% | -4.23% | 62.67 | 47 | +4.48 ± +16.87 (35) | no |
| Us | HVN | -0.40%, +2.40%, +1.96% | +3.99% | -2.21% | 26.00 | 13 | +40.67 ± +29.39 (13) | no |
| Us | LVN | +0.90%, +1.67%, -0.54% | +2.03% | -2.55% | 40.00 | 25 | +17.48 ± +15.76 (21) | no |
| Us | Either | +0.75%, +4.79%, -0.51% | +5.04% | -2.52% | 44.00 | 28 | +29.65 ± +19.52 (23) | no |
| Overnight | Core | -1.55%, -1.18%, +3.91% | +1.09% | -1.96% | 27.00 | 17 | +14.54 ± +18.66 (16) | no |
| Overnight | HVN | -0.82%, -1.40%, +0.75% | -1.47% | -1.44% | 10.00 | 5 | -19.44 ± +29.69 (5) | no |
| Overnight | LVN | -1.28%, -1.38%, +1.67% | -1.02% | -1.93% | 17.00 | 10 | -3.40 ± +21.11 (9) | no |
| Overnight | Either | -1.28%, -1.38%, +1.67% | -1.02% | -1.93% | 17.00 | 10 | -3.40 ± +21.11 (9) | no |

## Interpretation

The combined profile interaction was strongest descriptively in **us** (+5.04%) and weakest in **asia** (-4.27%). This is a comparison of predeclared conditions, not a rule for selecting a session after seeing a fold.

HVN mean net interval EV by session: asia -42.87 bps; europe -2.34 bps; us +40.67 bps; overnight -19.44 bps.

LVN mean net interval EV by session: asia -3.91 bps; europe -7.22 bps; us +17.48 bps; overnight -3.40 bps.

The uncertainty estimates are descriptive: hourly intervals overlap persistent regimes and are not IID. Sparse profile-conditioned samples should not be interpreted as proof of a session-specific edge.

## Data and causality audit

- Common five-minute bars: 17,036; evaluated bars: 16,481; evaluation begins 2026-01-30T16:50:00Z.
- Completed 300-trade bars: BTC 19,188, ETH 8,005, SOL 7,075, HYPE 1,247.
- A profile includes only tick bars completed by the five-minute decision time; the incomplete tick-bar tail is dropped.
- Trend and flow use completed bars only; the flow window excludes the just-completed decision bar.
- Every fold starts from cash, targets execute one bar later, and terminal inventory is charged to close.
- No session boundary, profile threshold, signal parameter, or permission variant is selected using a scored fold.
