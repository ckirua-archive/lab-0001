# Soft-hedge passive add (BTC wick catch)

**Date:** 2026-08-21T14:22:24.257214+00:00
**Scope:** Kraken BTC LIVE soft-hedge only (`PF_XBTUSD` logs). Research-only; LIVE feature off.
**Data:** kraken_futures:PF_XBTUSD, 2000 1m bars; journal since `2026-08-20 00:00:00`.

## Soft-hedge episodes

- Soft log lines (PF live): **1014**
- Episodes (gap<=90.0s): **21** (long=9, short=9)
- Duration s mean/median/p90/max: 277.6 / 60.0 / 746.0 / 2505.0
- Total soft time: **1.619 h**
- Span: 2026-08-20T23:46:13+02:00 → 2026-08-21T16:17:31+02:00
- Nearby hard/flatten events: 61 (flatten_done near soft; flatten_done=208 / max_net_delta_logs=982)

## Arms (fees on, conservative through-fill)

| Arm | Hits | Hit/eligible bar | m1 mean | m1 med | m1 %pos | crossed_hard | continuation |
|-----|-----:|-----------------:|--------:|-------:|--------:|-------------:|-------------:|
| A blank | 0 | 0 | — | — | — | — | — |
| wick_anchored | 28 | 0.248 | -3.05 | -7.64 | 32% | 0% | 57% |
| fixed_12_bps | 42 | 0.372 | -4.81 | -5.16 | 33% | 0% | 50% |
| fixed_20_bps | 19 | 0.168 | -3.45 | -7.18 | 37% | 0% | 68% |
| fixed_30_bps | 9 | 0.080 | 5.98 | 2.85 | 67% | 0% | 33% |
| fixed_40_bps | 6 | 0.053 | 19.65 | 17.33 | 67% | 0% | 50% |
| wick_anchored_oneshot | 10 | 0.088 | -13.93 | -10.05 | 10% | 0% | 80% |
| fixed_30_bps_oneshot | 6 | 0.053 | -4.59 | -3.13 | 50% | 0% | 50% |
| fixed_40_bps_oneshot | 4 | 0.035 | 4.69 | 3.26 | 50% | 0% | 75% |

Maker fee in markouts: **2.0 bps**. Fill model: candle must trade **through** resting px (not equality).

## Risks

- Antifarm: A prior maker fill on the add side arms antifarm (cooldown 60s LIVE, min_edge 6bps, ban_ticks 2). A soft-hedge far add fill would itself arm antifarm on that side, stepping the next add away — but RO close is unaffected. Risk: if antifarm already banned the add side from a pre-soft fill, the far add may be suppressed or stepped beyond wick tips (no fill).
- Margin/inventory: Clip 0.0001 on top of soft (>=0.0006) moves toward hard (0.001). With headroom soft->hard of ~0.0004, four adverse add clips max out.
- Informed vs wick: Same-bar close through fill ~= rejection (good); close continuing through inventory direction ~= informed continuation (bad).

## Verdict: **FAIL**

- sample thin: 1.62 soft-hours / 28 wick-arm hits (want >=8.0h / >=30 hits)
- wick-arm m1 median fee-adj markout -7.64 bps < 0
- wick-arm m1 mean fee-adj markout -3.05 bps < 0
- informed continuation rate 57.14% suggests adverse selection
- ETH-stink-like negative fee-adj markouts on wick arm
- curiosity only: fixed_40_bps m1 median 17.33 bps on n=6 — not promote-ready

### Promote criteria

- `min_soft_hours`: 8.0
- `min_hits`: 30
- `require_m1_median_fee_adj_bps`: 0.0
- `require_m1_mean_fee_adj_bps`: 0.0
- `max_crossed_hard_rate`: 0.15
- `max_informed_continuation_same_bar_rate`: 0.55
- `paper_soak_hours`: 24

### Revisit only (not promote)

- `idea`: deep fixed one-shot only (30-40 bps), never wick/shallow
- `best_fixed_arm`: fixed_40_bps
- `hits`: 6
- `m1_median`: 17.32842577527729
- `m1_mean`: 19.646499948278432
- `note`: too few hits to promote; keep LIVE blank-add
- `shadow_knobs_if_revisited`: {'KRAKEN_MM_SOFT_PASSIVE_ADD': '0', 'KRAKEN_MM_SOFT_PASSIVE_ADD_MODE': 'fixed', 'KRAKEN_MM_SOFT_PASSIVE_ADD_FIXED_BPS': '40', 'KRAKEN_MM_SOFT_PASSIVE_ADD_ONE_SHOT': '1', 'KRAKEN_MM_SOFT_PASSIVE_ADD_MIN_SEP_BPS': '12'}

## Note

Do not confuse with ETH paper wick-stink FAIL or Deribit absorption FAIL — this study is Kraken soft-hedge passive add on BTC only.
