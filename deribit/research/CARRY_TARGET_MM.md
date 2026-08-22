# Carry-target MM (DVOL−RV → portfolio → MM execution)

**Run:** 2026-08-21 19:46 UTC

**LIVE untouched.** Futures-only. No options OE. Carry is vol premium, not arb.

## Architecture

1. **Carry / vol-premium signal** sets a **target portfolio** (net Δ tilt)
2. **Market making** (join_as + Cartea + XS/RO + Cont-φ) **executes** toward target
3. Soft/hard bands on **|net − target|** (variance around target, not flat zero)

## Target mapping formula

```
premium_pp(t) = DVOL(t) − RV_24h(t)          # annualized vol pp
z(t) = clip( (premium − μ_L) / σ_L , ±Z_cap) # L=48h lookback
persist(t) = frac{ z>0 over last P minutes } # P=6h
score(t) = z(t) * (w + (1−w)*persist(t))     # w=0.5
Δ*(t) = sign * (tilt_frac * equity) * tanh(κ * score)
error(t) = net(t) − Δ*(t)
band = soft/hard on |error|; hedge side = sign(error)
```

- Defaults: tilt_frac=0.15, κ=0.75, Z_cap=2.5, sign=+1 (rich IV → mild long)
- Legs: target allocated to **perp** (dated help RO/XS close error)
- Absolute fuse: `|net| ≥ |Δ*| + hard_dev`

## Futures-only economic read

- Positive carry (IV rich vs RV) → mild **long** futures tilt (vol-crush / risk-on hypothesis)
- Negative carry → mild **short**
- `carry_fade_mm` is the sign−1 control — if fade wins, kill the tilt direction
- Later options path: same score → short/long vol tilt once CH options books exist

## Sim freeze

- Window 4.0h holdout frac=0.5
- Equity=0.05 BTC; fee floor slack ON; maker fees on equity
- Data: books=35477 trades=9115 2026-08-11 07:00:19.400000+00:00 → 2026-08-11 09:00:20.200000+00:00
- Carry panel: n_in_window=120 premium_last=18.041976670996966 dvol=35.821428571428584 rv24=17.779451900431617

## Verdict table (primary holdout)

| arm | verdict | equity | markout-adj | fills | fees | max\|net\| | max\|err\| | time-in-band | notes |
|-----|---------|-------:|------------:|------:|-----:|----------:|----------:|-------------:|-------|
| `cartea_fixed` | **REFERENCE** | 0.1848 | -0.9477 | 400 | 0.9855 | 0.00954532 | 0.00954532 | 1.000 | quote-alpha baseline (fees ON) |
| `xs_delta_hedge` | **REFERENCE** | -0.5381 | -1.6366 | 399 | 0.9915 | 0.00641325 | 0.00641325 | 1.000 | flat-zero inventory baseline |
| `xs_cont_phi` | **PASS** | -0.4018 | -1.1622 | 354 | 0.6885 | 0.00625434 | 0.00625434 | 1.000 | adj -1.1622 > xs -1.6366 |
| `carry_target_mm` | **CONDITIONAL** | 0.0000 | 0.0000 | 0 | 0.0000 | 0 | 0.00407179 | 1.000 | fills < 0.5× cartea (still ≥ xs adj) |
| `carry_fade_mm` | **FAIL** | 0.0000 | 0.0000 | 0 | 0.0000 | 0 | 0.00407179 | 1.000 | fills < 0.5× cartea |

## Multi-window (8.0h holdout)

| arm | markout-adj | equity | fills | max|err| | tib | verdict |
|-----|------------:|-------:|------:|---------:|----:|---------|
| `cartea_fixed` | -0.1543 | 0.0209 | 69 | 0.00281374 | 1.000 | **REFERENCE** |
| `xs_delta_hedge` | -0.3180 | 0.1655 | 170 | 0.00593921 | 1.000 | **REFERENCE** |
| `xs_cont_phi` | -0.2064 | -0.0275 | 80 | 0.00375114 | 1.000 | **PASS** |
| `carry_target_mm` | 0.0000 | 0.0000 | 0 | 0.00338925 | 1.000 | **CONDITIONAL** |
| `carry_fade_mm` | 0.0000 | 0.0000 | 0 | 0.00338925 | 1.000 | **FAIL** |

## Promote rules (paper unit)

- Holdout adj ≥ `xs_cont_phi` − 0.05 **and** ≥ `xs_delta_hedge`
- time_in_band ≥ 0.55; max|err| ≤ ~hard_dev
- fills ≥ 0.5× cartea; hard-fuse rate not materially worse than XS
- Multi-window: no FAIL on secondary window
- `carry_fade_mm` must **not** dominate signed tilt
- LIVE_ORDERS=0 only; never flip LIVE from this doc

### Current: `CONDITIONAL` — fills < 0.5× cartea (still ≥ xs adj)

## Paper unit (proposed)

- `deribit-mm-paper-carry-target` — LIVE_ORDERS=0
- Flags: QUOTE_MODEL=join_as, MO_ALPHA=1, XS_DELTA_HEDGE=1, INVENTORY_WITHDRAW=1, CONT_PHI=1, CARRY_TARGET=1, CARRY_SIGN=+1
- Dual soak vs paper-cartea / paper-xs-delta / paper-xs-cont-phi

## Path to options carry

1. Ingest option books into CH (`deribit_btc` / `deribit_opt`) ≥5 UTC days
2. Extend target map: score → net Δ **and** target vol-tilt / short-gamma proxy
3. Keep MM futures as delta execution; options OE only after signal-only PASS
4. See `OPTIONS_ARB_SIGNAL_SCAN.md` — hard arb FAIL; IV−RV CONDITIONAL carry

## Artifacts

- JSON: `research/out/carry_target_mm_summary.json`
- Equity PNG: `research/out/carry_target_mm_equity.png`
- Bands PNG: `research/out/carry_target_mm_bands.png`
- Module: `quant/.../deribit_mm/strategy/carry_target.py`
- Runner: `research/run_carry_target_mm_sim.py`
- Notebook: `notebooks/carry_target_mm.ipynb`

## Honesty

- Queue slack is a research participation proxy, not LIVE routing.
- Carry tilt is a hypothesis; fade control exists to kill fragile sign.
- If carry only adds |net| without adj lift → FAIL regardless of narrative.
- The freeze covers one vol regime. A PASS on positive premium says
  nothing about the negative-premium/short-tilt quadrant; check the sign of
  `premium_last` above before reading the live tilt as in-sample.
- The live feed is public-API only and never reads this CH panel. Verify
  live RV24 against public 1m closes (and a second venue) before calling a
  premium sign flip a bug — see the live signal audit section.

