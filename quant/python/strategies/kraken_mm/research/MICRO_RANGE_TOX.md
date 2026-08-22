# Micro-range toxicity — empirics + bakeoff

Empirics: `2026-08-21T23:05:37.023655+00:00` · Bakeoff: `2026-08-21T23:06:17.117377+00:00`

## Thesis (user)

Bad markouts come from **loading/unloading too much size in a tiny price band** (same-side bursts / full-size micro-join), not only from generic AS widen.

**Empirics verdict:** `WEAK_SUPPORT` — Thesis directionally supported; bakeoff still warranted.
**Bakeoff verdict:** `PROMOTE_CANDIDATES` — ETH tape (power): B_clip_schedule beats baseline on m5 (+0.41bps), conc (0.085 vs 0.119), and fee-adj eq (-0.88 vs -2.65). G_combo cuts conc hardest (0.067) and eq (-0.33) with fewer fills; F_tox_gated_size wins eq with more fills but does not cut concentration. BTC sparse fills: G_combo best m5/eq. Do NOT apply to LIVE without explicit ask.

- LIVE untouched (`LIVE_ORDERS` / knobs not modified).
- Native ClickHouse driver only (no MCP). No Deribit.

## Empirics evidence

- Maker fills since cutoff: **669** (with m5: **580**)

### XBT

- maker m5=-2.241 m30=-4.051 win5=0.138
- high-conc vs low-conc Δm5=-0.34368298104763095
- dump(≥3 same-side ≤3bps/8s) vs singleton Δm5=0.5994589833931019; dump_share_fills=0.045351473922902494
- micro-burst episodes m5=-1.1600030165097102 vs spread=-2.0793763490118504 (Δ=0.9193733325021403)
- frac adverse proxy from micro bursts=0.01645484434558459

| side | fills | notional | range_bps | mean_m5 | m5_proxy |
|------|------:|---------:|----------:|--------:|---------:|
| sell | 4 | 30.96 | 3.231 | -2.714 | -0.0042 |

### ETH

- maker m5=-3.240 m30=-6.227 win5=0.058
- high-conc vs low-conc Δm5=0.2936294741070591
- dump(≥3 same-side ≤3bps/8s) vs singleton Δm5=-0.5915092932255233; dump_share_fills=0.04316546762589928
- micro-burst episodes m5=-3.8062136877343025 vs spread=0.0 (Δ=-3.8062136877343025)
- frac adverse proxy from micro bursts=0.04826575189452068

| side | fills | notional | range_bps | mean_m5 | m5_proxy |
|------|------:|---------:|----------:|--------:|---------:|
| sell | 3 | 14.75 | 0.814 | -6.109 | -0.009 |

### Empirics read

- **ETH supports** the micro-range burst story: micro-burst episode mean m5 is ~3.8 bps worse than spread-out bursts; dumps worse than singletons.
- **XBT is mixed**: high-concentration quartile is slightly worse m5 (−0.34 bps), but dumps are not worse than singletons on this sample; adverse fills are not more concentrated than non-adverse.
- Overall: **weak/partial support** — enough to run anti-concentration sims; not a slam-dunk that concentration alone explains all adverse PnL.

## Bakeoff arms

| Arm | Idea |
|-----|------|
| A_baseline_join_as | LIVE-like join_as full micro-join |
| B_clip_schedule | lean clip + max notional / 5bps / 15s |
| C_flow_trail | after fill, requote away from filled price |
| D_enter_ne_exit | blank exit quotes in entry micro-band |
| E_passive_ladder | dense multi-level size across prices |
| F_tox_gated_size | shrink clip when rolling m5 bad / intensity up |
| G_combo_trail_band | ladder + band + trail + enter≠exit + tox size |

### PF_XBTUSD

| Arm | eq | m5 | m30 | win5 | fills | conc | Δm5 | Δeq |
|-----|---:|---:|----:|-----:|------:|-----:|----:|----:|
| G_combo_trail_band | -0.126 | -1.036 | -0.493 | 0.471 | 51 | 0.000 | +0.566 | +0.308 |
| A_baseline_join_as | -0.434 | -1.602 | -1.490 | 0.333 | 87 | 0.000 | +0.000 | +0.000 |
| D_enter_ne_exit | -0.133 | -1.790 | -0.411 | 0.343 | 67 | 0.000 | -0.188 | +0.301 |
| C_flow_trail | -0.096 | -1.801 | -1.204 | 0.357 | 84 | 0.000 | -0.199 | +0.338 |
| E_passive_ladder | -0.207 | -1.821 | -1.476 | 0.326 | 92 | 0.000 | -0.219 | +0.227 |
| B_clip_schedule | -0.234 | -1.829 | -1.588 | 0.333 | 90 | 0.000 | -0.227 | +0.200 |
| F_tox_gated_size | -0.225 | -1.846 | -1.551 | 0.323 | 93 | 0.000 | -0.245 | +0.209 |

### PF_ETHUSD

| Arm | eq | m5 | m30 | win5 | fills | conc | Δm5 | Δeq |
|-----|---:|---:|----:|-----:|------:|-----:|----:|----:|
| B_clip_schedule | -0.881 | -2.048 | -1.494 | 0.311 | 492 | 0.085 | +0.408 | +1.769 |
| E_passive_ladder | -1.347 | -2.431 | -1.459 | 0.303 | 664 | 0.137 | +0.026 | +1.303 |
| C_flow_trail | -1.079 | -2.455 | -1.173 | 0.315 | 584 | 0.108 | +0.002 | +1.571 |
| A_baseline_join_as | -2.651 | -2.457 | -1.576 | 0.297 | 616 | 0.119 | +0.000 | +0.000 |
| F_tox_gated_size | -0.666 | -2.468 | -1.212 | 0.310 | 687 | 0.138 | -0.011 | +1.985 |
| G_combo_trail_band | -0.328 | -2.480 | -1.303 | 0.325 | 394 | 0.067 | -0.023 | +2.322 |
| D_enter_ne_exit | -1.027 | -2.655 | -1.281 | 0.293 | 512 | 0.119 | -0.198 | +1.624 |

## Promote / Kill (future only — no LIVE apply)

- **PROMOTE:** `['B_clip_schedule']` — first paper candidate: **B_clip_schedule** (smaller clips + per-band size cap).
- **CONDITIONAL:** `['G_combo_trail_band', 'F_tox_gated_size', 'C_flow_trail']` — G_combo for max conc cut; F_tox for fee-adj; C_trail as add-on.
- **KILL (for this thesis):** `['D_enter_ne_exit', 'E_passive_ladder']` — D did not improve m5; E ladder alone raised conc on ETH.
- **LIVE apply: False.** Do not change `LIVE_ORDERS` or production drop-ins without an explicit ask.

## Artifacts

- `empirics_summary.json`, `empirics_XBT.png`, `empirics_ETH.png`
- `bakeoff_summary.json`, `bakeoff_equity.png`, `bakeoff_run.log`
- Scripts: `research/run_micro_range_tox_empirics.py`, `research/run_micro_range_tox_bakeoff.py`

