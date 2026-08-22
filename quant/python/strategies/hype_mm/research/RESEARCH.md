# HYPE MM research notes

## Autopsy (read first)

The 7-arm multi-model bakeoff is **demoted**. See `out/HYPE_MULTI_MODEL_AUTOPSY.md`.

Short version: synthetic fills, mid regime ~$55 vs live ~$75, all arms deep-red fee-on equity, relative promote gates crowned a loser. Papers that matter = inventory + careful fills + light OLS/ridge — not Guéant/OFI theater.

## Data windows (caveats)

| Source | Window | Notes |
|--------|--------|-------|
| CH `hyperliquid` `perp:HYPE` trades/books | 2026-08-06 → 2026-08-13 | Mid ≈ 53–59; κ + offline diag only |
| Public HL 1m candles | ~2026-08-18 → now | Mid ~75 |
| `hype-mm-paper` journal | from 2026-08-21 | Sober stack soak; LIVE=0 |

CH tick tape does **not** overlap the live paper soak. Offline equity on Aug 6–13 is expected red under aggressive trade-throughs — **not** a promote signal.

## κ

- Public synthetic fit: **κ ≈ 0.32–0.34 /bp** (intensity half ≈ 2.6–2.7 bps).
- Not BTC κ=0.17. Re-fit from own paper exposures once fills exist.

## Paper stack (sober — what runs now)

Mirrors deribit **live-fair-tox** + inventory (and Kraken join_as discipline):

| Layer | Flag | Primary | Arm-B |
|-------|------|---------|-------|
| join_as + κ width | `AS_KAPPA_WIDTH` + `KAPPA=0.32` | ON | ON |
| Soft/hard inventory + skew + withdraw | `SOFT/HARD` + `INVENTORY_WITHDRAW` | ON | ON |
| Toxicity widen + one-side pause | `TOXICITY` + `TOXICITY_ONE_SIDE` | ON | ON |
| fair_cross (Kraken+BN) | `FAIR_CROSS` | ON | ON |
| Light OLS fair offset | `SIGNAL_OLS` | off | ON |
| Guéant / AS-reservation / OFI | — | **OFF** | **OFF** |

Drop-in: `deploy/research-tune.conf` + `fair-cross.conf`. `HL_LIVE_ORDERS=0`. No xyz.

## Diagnostics (not bakeoff)

```bash
cd /home/dev/dev/lab/quant/python/strategies
PYTHONPATH=. python hype_mm/research/run_sober_stack_diag.py
```

Artifacts: `out/HYPE_SOBER_STACK_DIAG.md`, notebook `notebooks/hype_mm_sober_stack.ipynb`.

Measures inventory halts, fill markouts, tox widen events. `promote_paper=False`.

## Demoted

- `run_multi_model_bakeoff.py` / `hype_mm_multi_model_bakeoff.ipynb` — historical only
- `deploy/arm-gueant.conf`, `arm-as-reservation.conf` — forced off
