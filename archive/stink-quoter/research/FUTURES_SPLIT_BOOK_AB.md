# Futures split-book A/B (disjoint instruments)

**Scope:** offline sim of two sleeves on disjoint PF_ books under shared account capital constraints. Live deploy untouched (no systemd).

**Train / holdout:** 2026-01-01 → 2026-02-15 / 2026-02-15 → 2026-04-01
**Fill profile:** `calibrated` (maker_touch_p prior 0.7)
**Exit:** trail +8/−4 bps else timeout; mode=both; shared LVN depth [0.01, 0.03]
**Generated:** unix 1786366812 (72.5s)

## Capital choice

- **Account equity:** $100
- **Per sleeve:** equity $50 / max_notional $20 / max_positions=1
- **Combined:** open positions ≤2; concurrent notional ≤$40 (matches live single-slot risk budget, not 2×$40)
- Account-level maxDD = max drawdown of **summed** sleeve MTM equity curves
- Rejected alternative: shared $100 with each sleeve max_notional=$40 (would allow ~$80 concurrent exposure)

## Book partitions

### 1. Majors vs alts (liquidity)

- **A (majors):** PF_XBTUSD, PF_ETHUSD, PF_SOLUSD, PF_XRPUSD, PF_LINKUSD
- **B (alts):** PF_ADAUSD, PF_ZECUSD, PF_TAOUSD, PF_SUIUSD, PF_HYPEUSD

### 2. Snake draft from prior solo `live_like` train nets

- **A:** PF_ETHUSD, PF_ZECUSD, PF_LINKUSD, PF_TAOUSD, PF_HYPEUSD
- **B:** PF_SUIUSD, PF_XBTUSD, PF_ADAUSD, PF_XRPUSD, PF_SOLUSD
- Draft order: snake A-B-B-A-A-B-B-A-A-B by [`FUTURES_PER_SYMBOL_TUNING.md`](FUTURES_PER_SYMBOL_TUNING.md) solo train net

## Strategy sleeves

| sleeve | trail | timeout | fill_profile |
|--------|------:|--------:|--------------|
| A (current) | +8/−4 | **15m** | calibrated |
| B (candidate) | +8/−4 | **30m** | calibrated |

Swap cells flip timeouts across the same books to separate book-effect from timeout-effect.

## Controls (single full-book)

Cells: `net / maxDD / sharpe / fills`.

| label | train | holdout |
|-------|------:|--------:|
| single_full_15m_mp1 | 75.62 / -1.23 / 16.39 / 1154 | 37.88 / -2.14 / 11.94 / 876 |
| single_full_30m_mp1 | 76.22 / -1.28 / 17.05 / 1133 | 39.89 / -1.61 / 13.89 / 853 |
| single_full_15m_mp2 | 84.61 / -1.17 / 18.48 / 1380 | 41.69 / -2.61 / 12.95 / 1020 |

## Split A/B (combined account)

| label | partition | A timeout | B timeout | train | holdout |
|-------|-----------|----------:|----------:|------:|--------:|
| majors15_alts30 | majors_alts | 15m | 30m | 43.11 / -0.58 / 18.42 / 1256 | 19.95 / -1.15 / 12.28 / 918 |
| majors30_alts15 | majors_alts_swap | 30m | 15m | 40.81 / -0.65 / 16.48 / 1254 | 19.59 / -1.27 / 11.91 / 911 |
| snake15_30 | snake_solo_nets | 15m | 30m | 43.11 / -0.63 / 17.30 / 1268 | 20.27 / -1.12 / 12.31 / 933 |
| snake30_15 | snake_solo_nets_swap | 30m | 15m | 44.93 / -0.58 / 18.55 / 1273 | 20.70 / -1.00 / 12.71 / 927 |

## Per-sleeve attribution (holdout)

| label | sleeve | book | timeout | net | maxDD | sharpe | fills |
|-------|--------|------|--------:|----:|------:|-------:|------:|
| majors15_alts30 | A | XBT, ETH, SOL, XRP, LINK | 15m | 6.33 | -1.03 | 5.66 | 434 |
| majors15_alts30 | B | ADA, ZEC, TAO, SUI, HYPE | 30m | 13.62 | -0.57 | 11.87 | 484 |
| majors30_alts15 | A | XBT, ETH, SOL, XRP, LINK | 30m | 6.70 | -0.87 | 6.16 | 424 |
| majors30_alts15 | B | ADA, ZEC, TAO, SUI, HYPE | 15m | 12.89 | -0.52 | 10.59 | 487 |
| snake15_30 | A | ETH, ZEC, LINK, TAO, HYPE | 15m | 14.01 | -0.65 | 11.08 | 553 |
| snake15_30 | B | SUI, XBT, ADA, XRP, SOL | 30m | 6.27 | -0.80 | 6.00 | 380 |
| snake30_15 | A | ETH, ZEC, LINK, TAO, HYPE | 30m | 14.69 | -0.64 | 12.12 | 545 |
| snake30_15 | B | SUI, XBT, ADA, XRP, SOL | 15m | 6.01 | -0.74 | 5.63 | 382 |

## Holdout deltas vs controls

Baseline refs — single 15m mp1: net $37.88 / DD -2.14; single 30m mp1: $39.89 / -1.61; single 15m mp2: $41.69 / -2.61.

| label | Δnet vs 15m | ΔDD vs 15m | Δnet vs 30m | ΔDD vs 30m | beats 15m? | beats 30m? |
|-------|------------:|-----------:|------------:|-----------:|:---------:|:----------:|
| majors15_alts30 | -17.93 | +0.99 | -19.94 | +0.46 | N | N |
| majors30_alts15 | -18.28 | +0.86 | -20.29 | +0.34 | N | N |
| snake15_30 | -17.60 | +1.01 | -19.61 | +0.49 | N | N |
| snake30_15 | -17.18 | +1.13 | -19.19 | +0.61 | N | N |

## Verdict

Split A/B does not beat single full-book 15m or 30m on holdout (best=snake30_15: $20.70 / -1.00; 15m $37.88 / -2.14; 30m $39.89 / -1.61).

Primary majors15/alts30 holdout 19.95 / -1.15. Snake15/30 holdout 20.27 / -1.12. Single 15m mp2 control holdout 41.69 / -2.61. Half-notional context: 2× best split net ≈ $41.39 (above single 15m $37.88 and 30m $39.89 on a scaled-$ basis), but absolute account $ under the $20/sleeve cap still loses; DD improves on all split cells.

### Book vs timeout (swap read)

Swap gap small (Δnet $0.36): book composition dominates timeout assignment on this partition (primary 19.95 / -1.15; swap 19.59 / -1.27).

## Notes

- Dual sleeves are **independent sims** on disjoint symbols (no cross-sleeve slot steal); combined ≤2 positions is structural.
- Each sleeve max_notional=$20 vs singles at $40 — absolute $ net is half-scale by design. 2× best split net can look competitive on a scaled basis, but the stated capital rails still underperform singles on account $.
- Split cells **do** improve account maxDD vs singles (smaller concurrent size).
- Full-size 2-slot control (`single_full_15m_mp2`) lifts holdout net but worsens DD — opposite tradeoff from half-sized split books.
- Gate language here is informational vs research baseline; live promotion still follows [`FUTURES_RESEARCH_PROCESS.md`](FUTURES_RESEARCH_PROCESS.md).

Related: [`FUTURES_TIMEOUT_FLOW_FOLLOWUP.md`](FUTURES_TIMEOUT_FLOW_FOLLOWUP.md), [`FUTURES_PROMOTION_DECISION.md`](FUTURES_PROMOTION_DECISION.md).
