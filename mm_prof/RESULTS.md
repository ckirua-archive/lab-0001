# RESULTS (Phase 2) — v2

**Symbol:** `BTCUSDT`  
**Data root:** `data`  
**Cost model:** 2.0 bps round-trip haircut on signed edge (stress also at 4 / 8 bps)  
**Harness runtime:** 591.3s  
**Calendar days in trades:** 121  
**Results version:** `v2`  

## Window / OOS

Trades span 121 UTC calendar days (2026-04-11 → 2026-08-09; session_metrics n=484; depth_features n=336310; window_metrics n=14478). Protocol: tune/param grids only on `[T0, T_hold)` (≈91d); last 30 UTC calendar days held-out (T_hold day=2026-07-11). Large-tick (5k/15k/25k) and time-bar cells remain in H7/H11 sweeps.

Graduation: a hypothesis may be promoted to `survive` only when in-sample (tune window `[T0, T_hold)`) edge clears cost/baseline **and** the last-30d held-out fold agrees. Param grids select cells on the tune window only. After graduation, ablation (cost stress 2/4/8 bps + LOO/correlation) may demote redundant survivors. Empty shortlist is an honest outcome.

**Shortlist nonempty (survive)?** **yes**

## Ranked shortlist

| rank | ID | effect | decay horizon | compute | note |
|-----:|----|--------|---------------|---------|------|
| 1 | H1B.1 | 1.0000 | session | high (per-session MLE/GMM) | in-sample + held-out fold clear |
| 2 | H11 | 5.31e-03 | time:3600s|min_stack=3 | high (imbalance stack scan) | in-sample + held-out fold clear |

## Killed

| ID | effect | rationale |
|----|--------|-----------|
| H1 | 9.48e-05 | VA location imbalance/reversion; in-sample edge did not hold on held-out days |
| H2 | -3.19e-05 | failed in-sample edge vs cost/baseline |
| H3 | 1.23e-04 | failed in-sample edge vs cost/baseline |
| H4 | 0.00e+00 | failed in-sample edge vs cost/baseline |
| H5 | 0.7448 | redundant per LOO/correlation ablation |
| H6 | -1.94e-03 | failed in-sample edge vs cost/baseline |
| H7 | 4.38e-04 | in-sample edge did not hold on held-out days; best=time:300s/N50_M10 |
| H8 | 6.95e-05 | failed in-sample edge vs cost/baseline |
| H9 | 3.66e-04 | failed in-sample edge vs cost/baseline |
| H10 | 0.4489 | redundant per LOO/correlation ablation |
| H1B.2 | 0.00e+00 | failed in-sample edge vs cost/baseline |
| DEPTH | 2.32e-04 | failed cost stress (2/4/8 bps); redundant per LOO/correlation ablation |

## Ablation / LOO / cost stress

Summary artifact: `data/research/ablation_summary.json`. Pre-ablation survivors: `H1B.1, H5, H10, H11, DEPTH`; post: `H11, H1B.1`.

| demoted ID | rationale |
|------------|-----------|
| H5 | redundant per LOO/correlation ablation |
| H10 | redundant per LOO/correlation ablation |
| DEPTH | failed cost stress (2/4/8 bps); redundant per LOO/correlation ablation |

### Cost stress (net edge)

| ID | 2 bps ok | 4 bps ok | 8 bps ok | survive stress |
|----|----------|----------|----------|----------------|
| H1B.1 | True | True | True | True |
| H5 | True | True | True | True |
| H10 | True | True | True | True |
| H11 | True | True | True | True |
| DEPTH | False | False | False | False |

### Leave-one-out paper sim (ann. Sharpe)

Full stack Sharpe≈4.576, PnL≈0.176778.

| dropped | sharpe_ann | sharpe_drop_frac | redundant |
|--------:|-----------:|-----------------:|:---------:|
| H1B.1 | 8.583 | -0.876 | True |
| H5 | 5.112 | -0.117 | True |
| H10 | 6.146 | -0.343 | True |
| H11 | -4.518 | 1.987 | False |
| DEPTH | 13.148 | -1.873 | True |

## Per-hypothesis summary

### H1 — `kill`

- **Effect size:** 9.48e-05
- **Decay horizon:** 1h
- **Compute cost:** low (session join + 5m grid)
- **OOS fold ok:** False
- **Rationale:** VA location imbalance/reversion; in-sample edge did not hold on held-out days
- **Highlights:** horizons evaluated: ['5m', '15m', '1h']

### H2 — `kill`

- **Effect size:** -3.19e-05
- **Decay horizon:** 15m
- **Compute cost:** low (session + participation)
- **OOS fold ok:** False
- **Rationale:** failed in-sample edge vs cost/baseline
- **Highlights:** horizons evaluated: ['15m', '1h']

### H3 — `kill`

- **Effect size:** 1.23e-04
- **Decay horizon:** 15m
- **Compute cost:** medium (histogram nearest-bin)
- **OOS fold ok:** True
- **Rationale:** failed in-sample edge vs cost/baseline
- **Highlights:** horizons evaluated: ['1m', '5m', '15m']

### H4 — `kill`

- **Effect size:** 0.00e+00
- **Decay horizon:** 15m
- **Compute cost:** low (session VWAP z)
- **OOS fold ok:** None
- **Rationale:** failed in-sample edge vs cost/baseline
- **Highlights:** horizons evaluated: ['5m', '15m', '1h']

### H5 — `kill`

- **Effect size:** 0.7448
- **Decay horizon:** 1h–1d
- **Compute cost:** low (zone table)
- **OOS fold ok:** True
- **Rationale:** redundant per LOO/correlation ablation
- **Highlights:** zone types: ['npoc', 'gap', 'tail']; fill-rate type spread: 0.7448347107438016

### H6 — `kill`

- **Effect size:** -1.94e-03
- **Decay horizon:** 1h
- **Compute cost:** medium (nearest zone scan)
- **OOS fold ok:** False
- **Rationale:** failed in-sample edge vs cost/baseline

### H7 — `kill`

- **Effect size:** 4.38e-04
- **Decay horizon:** time:300s/N50_M10
- **Compute cost:** medium (bar scan N×M×specs)
- **OOS fold ok:** False
- **Rationale:** in-sample edge did not hold on held-out days; best=time:300s/N50_M10
- **Highlights:** bar specs: ['dollar:1000000.0', 'dollar:15000000.0', 'dollar:2500000.0', 'dollar:25000000.0', 'dollar:500000.0', 'dollar:5000000.0', 'tick:1000', 'tick:15000', 'tick:2500', 'tick:25000', 'tick:500', 'tick:5000', 'time:300s', 'time:3600s', 'time:60s', 'time:900s', 'volume:100.0', 'volume:1000.0', 'volume:200.0', 'volume:25.0', 'volume:50.0', 'volume:500.0']

### H8 — `kill`

- **Effect size:** 6.95e-05
- **Decay horizon:** tick:500/N20_M5
- **Compute cost:** medium (OI as-of + divergence)
- **OOS fold ok:** False
- **Rationale:** failed in-sample edge vs cost/baseline

### H9 — `kill`

- **Effect size:** 3.66e-04
- **Decay horizon:** 1h
- **Compute cost:** low (OI + VA bound)
- **OOS fold ok:** True
- **Rationale:** failed in-sample edge vs cost/baseline

### H10 — `kill`

- **Effect size:** 0.4489
- **Decay horizon:** next_session
- **Compute cost:** low (session width)
- **OOS fold ok:** True
- **Rationale:** redundant per LOO/correlation ablation
- **Highlights:** IC(width→fwd vol)=0.47002718113795056

### H11 — `survive`

- **Effect size:** 5.31e-03
- **Decay horizon:** time:3600s|min_stack=3
- **Compute cost:** high (imbalance stack scan)
- **OOS fold ok:** True
- **Rationale:** in-sample + held-out fold clear
- **Highlights:** bar specs: ['dollar:1000000.0|min_stack=3', 'dollar:1000000.0|min_stack=5', 'dollar:15000000.0|min_stack=3', 'dollar:15000000.0|min_stack=5', 'dollar:2500000.0|min_stack=3', 'dollar:2500000.0|min_stack=5', 'dollar:25000000.0|min_stack=3', 'dollar:25000000.0|min_stack=5', 'dollar:500000.0|min_stack=3', 'dollar:500000.0|min_stack=5', 'dollar:5000000.0|min_stack=3', 'dollar:5000000.0|min_stack=5', 'tick:1000|min_stack=3', 'tick:1000|min_stack=5', 'tick:15000|min_stack=3', 'tick:15000|min_stack=5', 'tick:2500|min_stack=3', 'tick:2500|min_stack=5', 'tick:25000|min_stack=3', 'tick:25000|min_stack=5', 'tick:500|min_stack=3', 'tick:500|min_stack=5', 'tick:5000|min_stack=3', 'tick:5000|min_stack=5', 'time:300s|min_stack=3', 'time:300s|min_stack=5', 'time:3600s|min_stack=3', 'time:3600s|min_stack=5', 'time:60s|min_stack=3', 'time:60s|min_stack=5', 'time:900s|min_stack=3', 'time:900s|min_stack=5', 'volume:100.0|min_stack=3', 'volume:100.0|min_stack=5', 'volume:1000.0|min_stack=3', 'volume:1000.0|min_stack=5', 'volume:200.0|min_stack=3', 'volume:200.0|min_stack=5', 'volume:25.0|min_stack=3', 'volume:25.0|min_stack=5', 'volume:50.0|min_stack=3', 'volume:50.0|min_stack=5', 'volume:500.0|min_stack=3', 'volume:500.0|min_stack=5']

### H1B.1 — `survive`

- **Effect size:** 1.0000
- **Decay horizon:** session
- **Compute cost:** high (per-session MLE/GMM)
- **OOS fold ok:** True
- **Rationale:** in-sample + held-out fold clear
- **Highlights:** fit winners: {'gmm': 483, 'skewnorm': 1}

### H1B.2 — `kill`

- **Effect size:** 0.00e+00
- **Decay horizon:** 15m within session
- **Compute cost:** medium (conjugate update)
- **OOS fold ok:** False
- **Rationale:** failed in-sample edge vs cost/baseline
- **Highlights:** FV abs err: {'posterior_mu': 0.003290124533494673, 'vwap': 0.0032823383829486082, 'poc': 0.004374652675013506}

### DEPTH — `kill`

- **Effect size:** 2.32e-04
- **Decay horizon:** 1h
- **Compute cost:** low (bookDepth as-of join)
- **OOS fold ok:** True
- **Rationale:** failed cost stress (2/4/8 bps); redundant per LOO/correlation ablation
- **Highlights:** horizons evaluated: ['5m', '15m', '1h']; depth conditioning: {'n_snapshots': 336310, 'n_events': 34847, 'imbalance_near_summary': {'n': 34847, 'mean': -0.0024596626368378442, 'std': 0.19075023775608327, 'q10': -0.2416263461937686, 'q25': -0.12695156613440434, 'q50': -0.003860751926286963, 'q75': 0.11866179027492124, 'q90': 0.23327360914419867}}

## How to run

```bash
cd /home/dev/dev/lab/mm_prof
# 1) Vision backfill (UM→CM), ≥120 available UTC days
python3 -m mm_prof.vision.ingest --symbol BTCUSDT --start YYYY-MM-DD --end YYYY-MM-DD --output data --min-available-days 120
# 2) Rematerialize full footprint grid (incl. tick 5k/15k/25k + time bars)
python3 -m mm_prof.materialize --symbol BTCUSDT --data-root data
# 3) Harness → RESULTS.md v2 + metrics + ablation
python3 -m mm_prof.research --data-root data --symbol BTCUSDT
```

Outputs: `RESULTS.md` (this file), `data/research/phase2_metrics.json`, `data/research/ablation_summary.json`.

## Phase C (strategy tune) pointer

Walk-forward tune + held-out SCORECARD on event `mm_sim` (strategy mode) uses this
v2 shortlist only (`H1B.1` confidence, `H11` skew/fade). See
[`TUNING_REPORT.md`](TUNING_REPORT.md), [`STRATEGY_SPEC.md`](STRATEGY_SPEC.md)
`1.1.0`, and [`NEXT_PHASES.md`](NEXT_PHASES.md). Artifact:
`data/research/phase_c_tune.json`.
