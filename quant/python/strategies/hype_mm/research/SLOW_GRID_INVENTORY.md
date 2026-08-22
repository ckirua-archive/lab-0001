# HYPE slow grid + inventory (research)

Bar-based multi-level grid around a slow HMA fair -- not a live/paper flip.

## Tape

- Source: `cached_parquet` coin `HYPE`
- Window: `2026-08-18T08:27:00+00:00` -> `2026-08-21T21:30:00+00:00` (5104 x 1m bars, 85.0 h)
- Close: `59.51` -> `76.74`

## Design

Fair mid = **HMA(21)** (winner family from `SLOW_TREND_ATR.md`). Causal: quotes on bar i use indicators from completed bars `0..i-1`.

```
step = max( s * ATR_14 , fee_floor )
bids = fair - i * step     i = 1..N
asks = fair + i * step
```

Default N=**3**, s=**1.0**. s sweep: 0.5, 1.0, 1.5. Fee floor is the same maker+taker+buffer / join_as half used by the single-band sim (L1 is never inside maker cost).

Size: default **equal clip** per level (0.5 coin, same clip as the single-band study). Ablation `invdist`: size ∝ level index (deeper slightly larger), same total `N * clip`.

**Qmax = 20 coin** — same HYPE research / paper inventory cap (`SlowParams.max_position_coin`, live `inventory.py`). Soft = 50% × Qmax = 10 coin.

Inventory model (on for all grid arms except `grid_n3_s1_noinv`):

1. Hard band: never add past ±Qmax (flatten-only at the rail).
2. Soft fade: add-side clip × `(1 − |q|/soft)`; blank add-side at/above soft.
3. Reduce-only / close-first when |q| > soft (flatten side only; no reverse through 0).
4. No-chase: after an add fill at level i, skip closer same-side add levels until flatten.

Fill model: bar high/low touch at the resting quote, HYPE maker 1.5 bp. A wide bar can fill several levels (closest first). Flatten-first if two-sided. Fee-on = cash + pos × close.

## Arms

| arm | fee-on $ | fees $ | inv MTM $ | leftover | fills | max |Δ| | max DD $ | t@hard |
|-----|----------|--------|-----------|----------|-------|---------|----------|--------|
| `join_1` | -59.34 | 20.48 | -1362.15 | -17.750 | 6406 | 20.000 | 175.93 | 2.6% |
| `hma_k15` | -39.15 | 9.11 | -1534.82 | -20.000 | 2142 | 20.000 | 89.94 | 0.1% |
| `grid_n3_s1` | -49.90 | 8.85 | -89.83 | -1.171 | 1791 | 1.846 | 50.06 | 0.0% |
| `grid_n3_s05` | -60.61 | 14.06 | 16.40 | 0.214 | 2843 | 1.853 | 60.78 | 0.0% |
| `grid_n3_s15` | -27.67 | 5.24 | -54.74 | -0.713 | 1061 | 1.747 | 28.15 | 0.0% |
| `grid_n5_s1` | -59.02 | 9.28 | -89.71 | -1.169 | 1886 | 2.601 | 59.83 | 0.0% |
| `grid_n3_s1_noinv` | -307.14 | 24.59 | -1534.82 | -20.000 | 4896 | 20.000 | 329.32 | 4.0% |
| `grid_n3_s1_invdist` | -34.93 | 6.63 | -94.61 | -1.233 | 1974 | 2.073 | 35.17 | 0.0% |

## Promote vs `join_1` and `hma_k15`

- `join_1` fee-on `-59.34`, DD `175.93`, leftover `-17.750`, t@hard `2.6%`
- `hma_k15` fee-on `-39.15`, leftover `-20.000`, t@hard `0.1%`
- Best grid: `grid_n3_s15` -- **PASS**
- Reason: fee-on beats join_1 and hma_k15; DD ≤ 1.5× join; not hard-pinned

| arm | vs join $ | vs hma $ | DD ok | hard-pinned | PASS |
|-----|-----------|----------|-------|-------------|------|
| `grid_n3_s1` | Y | n | Y | n | FAIL |
| `grid_n3_s05` | n | n | Y | n | FAIL |
| `grid_n3_s15` | Y | Y | Y | n | PASS |
| `grid_n5_s1` | Y | n | Y | n | FAIL |
| `grid_n3_s1_noinv` | n | n | n | Y | FAIL |
| `grid_n3_s1_invdist` | Y | Y | Y | n | PASS |

## Did the inventory model stop the −20 pin?

- `grid_n3_s1` leftover `-1.171`, max |Δ| `1.846`, t@hard `0.0%`
- `grid_n3_s1_noinv` leftover `-20.000`, max |Δ| `20.000`, t@hard `4.0%`
- `hma_k15` leftover `-20.000`, t@hard `0.1%`
- Verdict: YES — fade+RO+no-chase kept leftover off Qmax; the no-inventory grid pinned the rail.

## Robustness (blend fair, not a promote arm)

- `grid_n3_s1_blend` fee-on `-22.61`, leftover `-1.339`, t@hard `0.0%`

## Caveats

This tape is a large HYPE up-move (~+$17). PASS arms are still negative fee-on (less-bad, not an edge). Default `grid_n3_s1` beats join but not `hma_k15`. Tight step (s=0.5) harvests more adverse fills. Inventory arms never approached the soft band (max |q| ~2 vs soft=10) because fade + no-chase + rally flatten-side fills kept the book small. `hma_k15` leftover is -20 but time-at-rail is only a few bars (dumped late); the no-inv grid sat on Qmax longer. Bar high/low touch is optimistic vs queue.

## Artifacts

- `/home/dev/dev/lab/quant/python/strategies/hype_mm/research/out/slow_grid_inventory/slow_grid_inventory.json`
- `/home/dev/dev/lab/quant/python/strategies/hype_mm/research/out/slow_grid_inventory/slow_grid_inventory_equity.png`

No LIVE / paper systemd changes. No commits from this runner.
