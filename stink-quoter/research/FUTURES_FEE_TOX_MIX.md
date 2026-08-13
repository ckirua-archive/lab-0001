# Fee hurdle × UM toxicity mix

**Generated:** 2026-08-13T09:49:52.528673+00:00
**Verdict: SHADOW CANDIDATE**

## Decision

Train-robust rule `C_tox_skip_if_fee_marginal` is worth shadow promotion as a live candidate cleaner stack. Keep fee hurdle as the live control; toxicity stays shadow-only.

**Selected mix rule (train-robust):** `C_tox_skip_if_fee_marginal` — Option C — tox hard-skip only if fee marginal.

Research / shadow simulation only. Toxicity was **not** enabled in live and no services were restarted.

## Composition rules

### Option A — sequential tighten (`A_sequential_tighten`)

Fee hurdle decides first (skip=0 / half=0.5 / full=1). Toxicity may only tighten via min(fee, tox); a fee skip stays skip and toxicity never loosens size.

### Option B — multiply then clamp (`B_multiply_clamp`)

size_mult = clamp_{0,0.5,1}(fee_mult × tox_mult) with product≥1→1, ≥0.5→0.5, else→0. Distinct from A when both are half (0.5×0.5=0.25→0).

### Option C — tox hard-skip only if fee marginal (`C_tox_skip_if_fee_marginal`) **← selected**

Keep the fee-hurdle size unless fee is half (marginal) AND toxicity votes skip; then hard-skip. Toxicity never halves a fee-full arm and never overrides a fee skip.

Invalid/missing UM toxicity features pass through at tox_mult=1.0 (no invented skip). Discrete size set remains `{0, 0.5, 1}`.

## Windows

- Primary: rolling 6w train / 4w validation (recency harness), refresh 2w.
- Canonical holdout: 2026-01-01→2026-02-15 train / 2026-02-15→2026-04-01 OOS.
- Substrate: entry_pack (`flow_off`, `min_depth=0.012`).
- Profiles: always `calibrated` and `live_like`.

## Train screen (A/B/C)

| rule | train LL min | train LL sum | cal retention vs fee |
|---|---:|---:|---:|
| C_tox_skip_if_fee_marginal | 6.89 | 14.47 | 97.93% |
| A_sequential_tighten | 5.72 | 11.58 | 74.95% |
| B_multiply_clamp | 5.38 | 12.58 | 72.85% |

## Rolling OOS aggregate

| candidate | profile | net | DD | fills | fee/gross | avg/trade |
|---|---|---:|---:|---:|---:|---:|
| baseline | calibrated | 68.03 | -2.03 | 1459 | 40.1% | 0.0466 |
| baseline | live_like | -21.07 | -22.95 | 1256 | 174.7% | -0.0168 |
| entry_pack | calibrated | 55.13 | -1.61 | 944 | 34.8% | 0.0584 |
| entry_pack | live_like | -8.38 | -10.70 | 880 | 132.2% | -0.0095 |
| fee_hurdle | calibrated | 33.62 | -1.15 | 559 | 29.3% | 0.0601 |
| fee_hurdle | live_like | 3.80 | -2.77 | 551 | 82.0% | 0.0069 |
| tox_only | calibrated | 34.72 | -1.42 | 751 | 35.4% | 0.0462 |
| tox_only | live_like | -6.04 | -7.43 | 753 | 134.6% | -0.0080 |
| A_sequential_tighten | calibrated | 21.68 | -0.65 | 445 | 30.3% | 0.0487 |
| A_sequential_tighten | live_like | 4.00 | -2.06 | 478 | 76.6% | 0.0084 |
| B_multiply_clamp | calibrated | 20.65 | -0.65 | 406 | 30.2% | 0.0509 |
| B_multiply_clamp | live_like | 2.89 | -1.94 | 428 | 80.8% | 0.0068 |
| C_tox_skip_if_fee_marginal | calibrated | 32.02 | -1.13 | 507 | 29.3% | 0.0632 |
| C_tox_skip_if_fee_marginal | live_like | 6.67 | -2.03 | 537 | 72.4% | 0.0124 |

## Canonical holdout

| candidate | profile | net | DD | fills | fee/gross |
|---|---|---:|---:|---:|---:|
| baseline | calibrated | 51.74 | -1.54 | 1168 | 41.1% |
| baseline | live_like | -19.09 | -19.91 | 995 | 195.8% |
| entry_pack | calibrated | 40.59 | -1.60 | 749 | 36.4% |
| entry_pack | live_like | -8.27 | -9.30 | 691 | 144.0% |
| fee_hurdle | calibrated | 27.07 | -1.30 | 499 | 31.9% |
| fee_hurdle | live_like | -0.47 | -3.17 | 476 | 103.1% |
| tox_only | calibrated | 26.11 | -1.43 | 606 | 37.1% |
| tox_only | live_like | -6.60 | -7.21 | 588 | 154.2% |
| A_sequential_tighten | calibrated | 17.85 | -1.30 | 401 | 33.1% |
| A_sequential_tighten | live_like | 1.29 | -2.67 | 401 | 89.8% |
| B_multiply_clamp | calibrated | 16.70 | -1.31 | 365 | 33.4% |
| B_multiply_clamp | live_like | 0.16 | -2.96 | 356 | 98.5% |
| C_tox_skip_if_fee_marginal | calibrated | 25.89 | -1.30 | 456 | 31.8% |
| C_tox_skip_if_fee_marginal | live_like | 1.64 | -3.07 | 449 | 90.0% |

## Mix vs fee-hurdle-only

- Rolling live_like: mix 6.67/-2.03/537 (fee/gross 72.4%) vs fee 3.80/-2.77/551 (fee/gross 82.0%) (Δnet=+2.87).
- Rolling calibrated: mix 32.02/-1.13/507 (fee/gross 29.3%) vs fee 33.62/-1.15/559 (fee/gross 29.3%) (Δnet=-1.60).
- Holdout live_like: mix 1.64/-3.07/449 (fee/gross 90.0%) vs fee -0.47/-3.17/476 (fee/gross 103.1%) (Δnet=+2.12).
- Holdout calibrated: mix 25.89/-1.30/456 (fee/gross 31.8%) vs fee 27.07/-1.30/499 (fee/gross 31.9%) (Δnet=-1.18).

## +25% fee stress (live_like, rolling OOS)

`{"fee_mult": {"1.0": {"C_tox_skip_if_fee_marginal": {"avg_net_per_trade": 0.012419668887696227, "fee_to_gross": 0.7235341985228355, "fees_usd": 17.472591092304647, "fills": 537, "funding_usd": -0.0069965890742468275, "gross_pnl_usd": 24.148949874071768, "max_dd_usd": -2.0343726389780294, "net_pnl_usd": 6.669362192692874, "turnover_usd": 34945.18218460929, "win_rate": 0.7225325884543762}, "fee_hurdle": {"avg_net_per_trade": 0.0069025040280496115, "fee_to_gross": 0.8197737796400111, "fees_usd": 17.32618204688364, "fills": 551, "funding_usd": -0.005859315157580207, "gross_pnl_usd": 21.13532108149656, "max_dd_usd": -2.7652778560984936, "net_pnl_usd": 3.803279719455336, "turnover_usd": 34652.36409376728, "win_rate": 0.7005444646098004}, "tox_only": {"avg_net_per_trade": -0.008017393469788062, "fee_to_gross": 1.3464227761278353, "fees_usd": 23.49810440893073, "fills": 753, "funding_usd": 0.008758972365875153, "gross_pnl_usd": 17.45224815381444, "max_dd_usd": -7.4250337052936, "net_pnl_usd": -6.037097282750411, "turnover_usd": 46996.20881786146, "win_rate": 0.6852589641434262}}, "1.25": {"C_tox_skip_if_fee_marginal": {"avg_net_per_trade": 0.004285315492768552, "fee_to_gross": 0.9044177481535445, "fees_usd": 21.84073886538081, "fills": 537, "funding_usd": -0.0069965890742468275, "gross_pnl_usd": 24.148949874071768, "max_dd_usd": -2.6236529537694513, "net_pnl_usd": 2.3012144196167124, "turnover_usd": 34945.18218460929, "win_rate": 0.6517690875232774}, "fee_hurdle": {"avg_net_per_trade": -0.0009587400948558511, "fee_to_gross": 1.0247172245500138, "fees_usd": 21.657727558604552, "fills": 551, "funding_usd": -0.005859315157580207, "gross_pnl_usd": 21.13532108149656, "max_dd_usd": -3.713319528573494, "net_pnl_usd": -0.5282657922655739, "turnover_usd": 34652.36409376728, "win_rate": 0.6297640653357531}, "tox_only": {"avg_net_per_trade": -0.01581888895748087, "fee_to_gross": 1.6830284701597937, "fees_usd": 29.37263051116341, "fills": 753, "funding_usd": 0.008758972365875153, "gross_pnl_usd": 17.452248153814445, "max_dd_usd": -12.682792423202537, "net_pnl_usd": -11.911623384983093, "turnover_usd": 46996.20881786146, "win_rate": 0.5883134130146083}}}, "note": "live_like rolling OOS with FuturesCostModel\u00d7mult"}`

## Pair leave-one-out (selected mix, rolling live_like)

`{"by_pair_net": {"PF_ADAUSD": 1.2411910063838558, "PF_ETHUSD": -0.900151528863338, "PF_HYPEUSD": -1.7703286257963915, "PF_LINKUSD": -0.05693960838670453, "PF_SOLUSD": -0.29328924053860306, "PF_SUIUSD": 1.4455398422575714, "PF_TAOUSD": 6.3874780580980275, "PF_XBTUSD": 0.1427383375077154, "PF_XRPUSD": -0.4772796317341626, "PF_ZECUSD": 0.9504035837649076}, "leave_one_pair_out_net": {"PF_ADAUSD": 5.428171186309018, "PF_ETHUSD": 7.569513721556212, "PF_HYPEUSD": 8.439690818489265, "PF_LINKUSD": 6.726301801079578, "PF_SOLUSD": 6.962651433231477, "PF_SUIUSD": 5.223822350435302, "PF_TAOUSD": 0.2818841345948462, "PF_XBTUSD": 6.526623855185158, "PF_XRPUSD": 7.146641824427037, "PF_ZECUSD": 5.7189586089279665}, "min_leave_one_pair_out": 0.2818841345948462}`

## Promotion

Mix beats fee-hurdle-only on live_like (rolling + holdout) without crushing calibrated and without collapsing under +25% fees. Promote only to shadow-as-live-candidate (log size_mult); do NOT enable toxicity in live orders.

### Shadow wiring (2026-08-13)

- Shadow model label: `fee_tox_mix` (alias `mix_c`, rule `C_tox_skip_if_fee_marginal`).
- Implemented in `stink_quoter/futures/fee_tox_mix.py` + `shadow/scorer.py`; scores log `size_mult` / `action` / reasons; fill CFs use scaled PnL.
- Metrics: `size_action_by_model` / `size_action_rates_by_model` include mix skip/half/full.
- **Live unchanged:** fee hurdle only; toxicity remains observe-only. Restarted `stink-quoter-shadow` only.

## Notes

- Fee hurdle: fold-fit ridge on causal arm features + explicit fee/reserve thresholds.
- Tox-only: fold-fit UM aggTrade ridge (TRADE_NAMES) with train quantiles; Vision bookDepth is not required for the tox leg used here.
- Prior OOS: fee hurdle stronger; tox alone fragile under +25% fees — this campaign tests whether a disciplined mix recovers fee strength without calibrated crush.
