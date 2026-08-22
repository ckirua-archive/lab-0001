# TV research → stink-quoter bench

Generated: `2026-08-19T10:30:06.996890+00:00` · elapsed 120.6s

## Source: tv_research

Repo: `/home/dev/dev/tv_research` — OFIF + KCBands on **Binance USDM 1m klines**.
Two modes: **directional** (zone touch + VP gates) and **inventory MM** (HTF OFIF
magnets + MTF flow gates). Best OOS inventory: sharpe ~28, HTF OFIF-only quotes.

### What maps to stink-quoter

| tv_research idea | Stink-quoter analog | Bench |
|------------------|---------------------|-------|
| MTF flow align (15m+60m) | Resampled spot-flow EMA gate | **Yes** |
| VP: below POC + in VA + buy imb | `compute_market_profile` gate | **Yes** |
| flow quotes / flow_off | Live entry pack (`flow_off`) | Reference |
| OFIF magnets / KCBands | LVN camps (different) | Skip |
| Inventory MM | max_pos=1 stink ladder | Skip |

Closest existing stink research: `futures_entry_gates`, `futures_tickbar_profile`,
`futures_um_toxicity`.

## Evaluation

- **Train:** 2026-01-01 → 2026-02-15
- **Holdout:** 2026-02-15 → 2026-04-01
- **Fill profiles:** calibrated, live_like
- **Baseline:** live entry pack (`flow_off`, `min_depth=0.012`, trail +8/−4)

Baseline holdout: calibrated 40.59 / -1.69, live_like -8.27 / -9.61

## Results

| label | family | holdout cal | holdout ll | dual | verdict |
|-------|--------|-------------|------------|------|---------|
| `baseline_live_entry_pack` | baseline | 40.59 / -1.69 | -8.27 / -9.61 | — | **BASELINE** |
| `tv_mtf_flow_align_0.005` | mtf_flow | 14.93 / -1.84 | -4.94 / -6.70 | N | **SHADOW** |
| `tv_mtf_flow_align_0.01` | mtf_flow | 14.81 / -1.84 | -4.96 / -6.73 | N | **SHADOW** |
| `tv_mtf_flow_align_0.02` | mtf_flow | 12.94 / -2.11 | -4.61 / -5.92 | N | **SHADOW** |
| `tv_vp_stack_buy0.52` | vp_stack | 3.62 / -0.83 | -3.23 / -4.00 | N | **SHADOW** |
| `tv_vp_stack_buy0.55` | vp_stack | 3.36 / -0.83 | -3.27 / -4.01 | N | **SHADOW** |
| `tv_vp_stack_buy0.6` | vp_stack | 3.14 / -0.83 | -3.17 / -3.91 | N | **SHADOW** |
| `tv_combo_mtf_vp` | combo | 1.29 / -0.83 | -0.54 / -1.20 | N | **SHADOW** |
| `ref_flow_on_live_depth` | reference | 26.92 / -1.99 | -3.05 / -5.52 | N | **SHADOW** |

**Summary:** No candidate clears dual-pass vs live baseline. MTF flow alignment
improves holdout **live_like** (less negative net, better DD) but cuts calibrated
net ~60% — over-filters fills. VP stack is too sparse. Combo worse.

## Recommendations

- **`tv_mtf_flow_align_0.005`** → **SHADOW** — holdout cal 14.93 / -1.84, ll -4.94 / -6.70; Δcal net=-25.657301586348606; lift: negative vs baseline. Bar: Dual-pass holdout net+maxDD vs baseline under calibrated AND live_like; then maker_touch_p sensitivity + paper soak.
- **`tv_mtf_flow_align_0.01`** → **SHADOW** — holdout cal 14.81 / -1.84, ll -4.96 / -6.73; Δcal net=-25.7797763771685; lift: negative vs baseline. Bar: Dual-pass holdout net+maxDD vs baseline under calibrated AND live_like; then maker_touch_p sensitivity + paper soak.
- **`tv_mtf_flow_align_0.02`** → **SHADOW** — holdout cal 12.94 / -2.11, ll -4.61 / -5.92; Δcal net=-27.65165603517582; lift: negative vs baseline. Bar: Dual-pass holdout net+maxDD vs baseline under calibrated AND live_like; then maker_touch_p sensitivity + paper soak.
- **`tv_vp_stack_buy0.52`** → **SHADOW** — holdout cal 3.62 / -0.83, ll -3.23 / -4.00; Δcal net=-36.968000132236355; lift: negative vs baseline. Bar: Dual-pass holdout net+maxDD vs baseline under calibrated AND live_like; then maker_touch_p sensitivity + paper soak.
- **`tv_vp_stack_buy0.55`** → **SHADOW** — holdout cal 3.36 / -0.83, ll -3.27 / -4.01; Δcal net=-37.22504147863733; lift: negative vs baseline. Bar: Dual-pass holdout net+maxDD vs baseline under calibrated AND live_like; then maker_touch_p sensitivity + paper soak.
- **`tv_vp_stack_buy0.6`** → **SHADOW** — holdout cal 3.14 / -0.83, ll -3.17 / -3.91; Δcal net=-37.448206553734295; lift: negative vs baseline. Bar: Dual-pass holdout net+maxDD vs baseline under calibrated AND live_like; then maker_touch_p sensitivity + paper soak.
- **`tv_combo_mtf_vp`** → **SHADOW** — holdout cal 1.29 / -0.83, ll -0.54 / -1.20; Δcal net=-39.30340931767996; lift: negative vs baseline. Bar: Dual-pass holdout net+maxDD vs baseline under calibrated AND live_like; then maker_touch_p sensitivity + paper soak.
- **`ref_flow_on_live_depth`** → **SHADOW** — holdout cal 26.92 / -1.99, ll -3.05 / -5.52; Δcal net=-13.665141959856363; lift: negative vs baseline. Bar: Dual-pass holdout net+maxDD vs baseline under calibrated AND live_like; then maker_touch_p sensitivity + paper soak.

## Run

```bash
cd /home/dev/dev/lab/stink-quoter
PYTHONPATH=. /home/dev/.venvs/dev/bin/python research/tv_research_bench.py
PYTHONPATH=. /home/dev/.venvs/dev/bin/python research/tv_research_bench.py --quick
```

Outputs: `research/out/tv_research_bench.json`, `research/TV_RESEARCH_BENCH.md`.

**NO LIVE PROMOTE** from this bench alone.
