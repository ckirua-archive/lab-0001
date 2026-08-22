# Paper clip pace — `B_clip_schedule`

Research promote from micro-range tox bakeoff. **Paper units only.**

## User intent (binding)

> Enter slower. Don't push the same price level until max size — if we do, we get adversed for long.

## What it does

Leaner entry clips + **per price-band / same-level size cap** so we do not reload full size in a micro-range.

| Knob | Env | Paper default | Meaning |
|------|-----|---------------|---------|
| Master | `KRAKEN_MM_CLIP_PACE` | `1` on paper unit | Off everywhere else |
| Lean entry | `KRAKEN_MM_CLIP_PACE_CLIP_MULT` | `0.5` | `eff_clip = CLIP_COIN × mult` |
| Band cap | `KRAKEN_MM_CLIP_PACE_BAND_CAP` | `1` | Cap same-side notional in band |
| Band width | `KRAKEN_MM_CLIP_PACE_BAND_BPS` | `5` | Price band (bps) |
| Window | `KRAKEN_MM_CLIP_PACE_WINDOW_S` | `15` | Rolling fill window |
| Cap mult | `KRAKEN_MM_CLIP_PACE_BAND_MAX_MULT` | `1.5` | Max notional ≈ `clip×mid×mult` |
| Trail | `KRAKEN_MM_CLIP_PACE_FLOW_TRAIL` | `0` | Optional post-fill trail |
| Trail bps | `KRAKEN_MM_CLIP_PACE_TRAIL_BPS` | `4` | Shift away from fill |
| Trail TTL | `KRAKEN_MM_CLIP_PACE_TRAIL_TTL_S` | `8` | How long trail applies |

Code: `strategy/clip_pace.py` → applied in `sim/runner.py` (paper) and gated in live `runner.py` (default off).

## Paper unit

**`kraken-mm-paper-clip-pace.service`**

- `LIVE_ORDERS=0`, `LIVE=0`, public MD + paper fills only
- ETH: `PF_ETHUSD,FF_ETHUSD_260925`
- Baseline `CLIP_COIN=0.004` × `CLIP_MULT=0.5` → **0.002** lean clip
- Band: **5 bps / 15 s / 1.5×** notional cap
- `PAIR_RESIDUAL=0`

Journal cues:

- `clip_pace ON (B_clip_schedule) …`
- `clip_pace symbol=… shrink|drop …` (anti-stack)
- `clip_pace fill …` after paper fills

## Production (must stay untouched)

- `kraken-mm` / `kraken-mm-eth`: **`LIVE_ORDERS=1`**, **`pair_residual=0`**
- Do **not** add `KRAKEN_MM_CLIP_PACE*` to LIVE drop-ins

## Promote to LIVE later (explicit ask only)

1. Paper soak ≥ clean window with smaller clips + fewer same-band reloads vs baseline paper.
2. Explicit operator ask to enable on one LIVE unit.
3. Drop-in only that unit with `KRAKEN_MM_CLIP_PACE=1` + knobs above; never flip via this doc alone.
4. Keep `PAIR_RESIDUAL` off on production unless separately asked.

## Related

- Bakeoff: `research/out/micro_range_tox/MICRO_RANGE_TOX.md`
- Arm: `B_clip_schedule` in `research/run_micro_range_tox_bakeoff.py`
