# Futures research process

Offline-only contract for futures strategy experiments. **Do not change live
deploy / systemd / pairs / depth until a candidate clears the promotion gate
below** (and paper/tiny-size soak — see Phase 7 in the pipeline plan).

## Fixed evaluation windows

| Split | Start | End | Role |
|-------|-------|-----|------|
| **Train** | 2026-01-01 | 2026-02-15 | Select knobs / books / thresholds |
| **Holdout** | 2026-02-15 | 2026-04-01 | Score only — no peeking, no re-tuning |
| Full Q1 (context) | 2026-01-01 | 2026-04-01 | Optional reporting; never the promotion window |

Rules:

- Select on **train** only.
- Report and gate on **holdout** only.
- Do not refit thresholds after seeing holdout.

## Baseline

**Baseline = current live futures config**, not a research-best subset.

| Knob | Value | Source |
|------|-------|--------|
| pairs | `DEFAULT_LIVE_PF` (10 names) | `live_engine.DEFAULT_LIVE_PF` |
| params | `futures_live_params(equity_usd=100)` | max_notional≈40, max_pos=1, max_loss=$1 |
| strategy | `vol5_lb48_lvn` | LVN depth `[0.01, 0.03]` |
| exit | trail +8/−4 bps else 15m | live |
| mode | both | live |
| equity | $100 | live |

Canonical live-config scorecard (when present):

- Doc: [`FUTURES_LIVE_CONFIG_LIVE_LIKE.md`](FUTURES_LIVE_CONFIG_LIVE_LIKE.md)
- JSON: [`out/futures_live_config_live_like.json`](out/futures_live_config_live_like.json)
- Ledger: [`FUTURES_RESEARCH_LEDGER.md`](FUTURES_RESEARCH_LEDGER.md) row `baseline_live`

## Fill profiles (always side-by-side)

Every experiment **must** report these three under the same knobs/windows:

| Profile | Role |
|---------|------|
| `optimistic` | Upper-bound / historical research default — **never** used alone to promote |
| `live_like` | Harsh stress (arm delay, post-only reject, taker-on-cross) |
| `calibrated` | Mid-harshness fit from live fills (when available in `sim.FillProfile`) |

If `calibrated` is not registered in sim yet, record `pending` / N/A for that
column — do not invent numbers, and do not promote as if it passed.

## Primary metrics

Rank and gate in this order on **holdout**:

1. `net_usd` (`net_pnl_usd`) — primary
2. `maxDD` (`max_dd_usd`) — must not worsen (algebraically higher = better when DD is negative)
3. `fees_usd`, `fills` — secondary (fee drag / activity)

Also log train metrics for diagnostics; they do not clear the gate.

## Promotion gate

Promote a candidate **only if all** of the following hold:

1. Candidate and baseline are scored under the **same** fill profile.
2. That profile is **`calibrated`** when available; otherwise **`live_like`**
   (never `optimistic`).
3. Holdout **net** beats baseline holdout net under that profile.
4. Holdout **maxDD** beats baseline holdout maxDD under that profile
   (smaller drawdown magnitude / better algebraic `max_dd_usd`).
5. Optimistic-only wins are **ignored** for promotion (may be reported for
   context).
6. After the sim gate: sensitivity (e.g. maker_touch_p ±0.2) + paper/tiny live
   soak before editing deploy.

Fail any of the above → iterate; leave live unchanged.

## How to run / add an experiment

Harness: [`futures_research_loop.py`](futures_research_loop.py)

```bash
# From repo root (venv with package installed / PYTHONPATH=. as usual)
python research/futures_research_loop.py --list
python research/futures_research_loop.py --exp baseline_live
python research/futures_research_loop.py --exp book_depth_rescore  # Phase 2 trim pack
python research/futures_research_loop.py --exp depth_vol_exit_flow  # Phase 4–6 sweeps
python research/futures_research_loop.py --exp entry_gates         # depth/flow/vol entry gates
python research/futures_research_loop.py --seed-ledger   # header + baseline pointer only
```

Each run:

1. Writes `research/out/<exp>.json`
2. Appends one scorecard row to `research/FUTURES_RESEARCH_LEDGER.md`

### Adding a named experiment

1. Register a function in `EXPERIMENTS` inside `futures_research_loop.py`
   (name → callable returning a result dict with train/holdout × fill profiles).
2. Keep live-exact baseline params as the default; pass **overlays**
   (`param_updates`, book subset, depth, etc.) only for the candidate.
3. Select any free knobs on **train** only; freeze them before holdout scoring.
4. Always call `score_splits(...)` (or equivalent) so optimistic / live_like /
   calibrated are filled side-by-side.
5. Call `append_ledger_row(...)` / let `run_experiment` do it — do not hand-edit
   numbers into the ledger without a matching `out/<exp>.json`.
6. Gate with `promotion_decision(...)` against the baseline row under the
   gate fill profile.

## Ledger columns

See header in [`FUTURES_RESEARCH_LEDGER.md`](FUTURES_RESEARCH_LEDGER.md).
Holdout net/maxDD under `live_like` (and `calibrated` when present) are the
columns used for gate checks; optimistic is context only.
