# mm_prof

Volume / market-profile edge research for market making (NumPy/Numba compute; Polars for Parquet I/O only).

See [`HYPOTHESES.md`](HYPOTHESES.md), [`RESULTS.md`](RESULTS.md) (v2), [`PROFILE_DATA_SPEC.md`](PROFILE_DATA_SPEC.md), [`INTEGRATION.md`](INTEGRATION.md), [`STRATEGY_SPEC.md`](STRATEGY_SPEC.md) (`spec_version` 1.1.0), [`SCORECARD.md`](SCORECARD.md), [`TUNING_REPORT.md`](TUNING_REPORT.md), and [`NEXT_PHASES.md`](NEXT_PHASES.md).

**RESULTS v2 survivors:** `H1B.1`, `H11` (`time:3600s|min_stack=3`).

## Visualization

Phase 0 feature overview (BTCUSDT window + hypothesis callouts):
[`research/notebooks/volume_profile_mm_overview.ipynb`](research/notebooks/volume_profile_mm_overview.ipynb).

Event-driven maker sim (Phase B primary; queue/latency/adverse/funding):
[`mm_prof/research/mm_sim.py`](mm_prof/research/mm_sim.py) — see [`STATIC_SPREAD_SANITY.md`](STATIC_SPREAD_SANITY.md).

Phase C walk-forward tune + held-out scorecard:

```bash
python -m mm_prof.research.tune --data-root data --symbol BTCUSDT \
  --write-report TUNING_REPORT.md --write-json data/research/phase_c_tune.json
```

```bash
python -m mm_prof.research.mm_sim --mode static_spread --data-root data --max-calendar-days 7
python -m mm_prof.research.mm_sim --mode strategy --data-root data --max-calendar-days 3
# or: mm-prof-sim --mode static_spread --data-root data
```

Mid-grid paper sim (ablation only): [`mm_prof/research/sim.py`](mm_prof/research/sim.py) /
[`research/notebooks/volume_profile_mm_simulation.ipynb`](research/notebooks/volume_profile_mm_simulation.ipynb).

```bash
cd /path/to/mm_prof
pip install -e ".[research]"   # polars + matplotlib, etc.
jupyter notebook research/notebooks/volume_profile_mm_overview.ipynb
jupyter notebook research/notebooks/volume_profile_mm_simulation.ipynb
# or: jupyter lab research/notebooks/...
```
