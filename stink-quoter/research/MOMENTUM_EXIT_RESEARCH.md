# Momentum-aware exits vs fixed timeout

**Generated:** 2026-08-19  
**Scope:** Research only — **no live service changes**, no commits.  
**User thesis:** *"Time-based exit is dumb — we exit when good; momentum ain't eating us."*

---

## Executive summary

| Area | Fixed timeout today? | Momentum signals at exit? | Verdict |
|------|---------------------|---------------------------|---------|
| **Futures stink live** | Yes — 30m hard clock + trail +8/−4 | Partial — spot-flow on bars (`buy_share5` / `sell_share5`), trail state; **no** `flow_ema`, OFIF, or toxicity in exit loop | **Drop timeout cautiously; do not add flow-reversal exit yet** |
| **Spot stink live** | Yes — 15m hard clock + trail +8/−4 | Same as futures (OHLC + flow shares on rolling market) | Same recommendation |
| **Inventory MM** | **No** time exit — band/target rebalance | **Yes** — `flow_ema`, OFIF MTF, toxicity at quote time | Already momentum-native; tune band/quote, not timeout |

**Holdout sim (2026-02-15 → 2026-04-01, live10 book, `futures_live_params`):**

| Variant | Calibrated net | Δ vs baseline | Live_like net | Δ vs baseline |
|---------|---------------:|--------------:|--------------:|--------------:|
| Baseline (live twin, timeout 30m) | $43.42 | — | −$4.16 | — |
| Counterfactual: trail only (no timeout) | $52.85 | **+$9.42** | $24.51* | +$28.67* |
| Counterfactual: flow reversal (|flow_ema|>0.05) | $42.16 | −$1.27 | −$7.59 | −$3.43 |
| Counterfactual: trail + mom fade | $52.84 | +$9.41 | $24.51* | +$28.67* |
| **Full sim** horizon 240m (no practical timeout) | $42.38 | −$1.04 | **−$0.09** | **+$4.07** |

\*Counterfactual replay holds entries fixed; live_like “trail only” inflates hold time (avg **275m**, 3 EOD force-flats) — treat as upper bound, not deployable as-is.

**Recommendation:** Keep **trail + hard stop** as primary exits. **Remove or greatly extend fixed timeout** only after paper soak — full sim live_like improves to ≈ breakeven (−$0.09 vs −$4.16) but calibrated net slips. **Do not** ship flow-reversal or toxicity spike as stink exit triggers (sim shows churn/fees dominate). For inventory MM, momentum already drives targets; optional **toxicity-gated flatten** at band is a separate, lower-priority experiment.

---

## 1. Where time-based exits live

### Core exit engine (shared spot + futures stink)

| Location | Mechanism |
|----------|-----------|
| `stink_quoter/strategy/stink.py` | `exit_horizon_m` (default 60m research; live overrides), `exit_horizon_maker_m`, `exit_early_flatten_m`, `exit_underwater_flatten_bps` |
| `stink_quoter/strategy/exit_logic.py` | All structured modes fall through to `reason=timeout` when `timed_out=True` and no TP/trail fired |
| `stink_quoter/futures/exit_short.py` | Mirror trail/timeout for shorts |

Timeout is implemented as a **wall-clock deadline**, not bar count:

```python
# fill registration sets deadline
exit_ts = now + params.exit_horizon_m * 60.0

# each cycle
timed_out = now >= pos.exit_ts
slices = evaluate_exit_with_fill(..., timed_out=timed_out)
```

### Spot live

| File | Value / behavior |
|------|------------------|
| `stink_quoter/live/engine.py` | `vol5_lb48_lvn_params()` → `exit_horizon_m=15`, trail +8/−4 |
| `stink_quoter/live/engine.py` | `check_timeouts_and_stops()` — passes `timed_out=(now >= pos.exit_ts)` |
| `stink_quoter/live/broker.py` | Default pending exit reason `"timeout"` |

### Futures live

| File | Value / behavior |
|------|------------------|
| `stink_quoter/futures/live_engine.py` | `futures_live_params()` → `exit_horizon_m=30` (promoted 2026-08-10), trail +8/−4 |
| `stink_quoter/futures/live_engine.py` | `check_exits()` — same `timed_out` pattern; **no** `exit_early_flatten` wired |
| `stink_quoter/futures/live_broker.py` | `approx_timeout` fee resolve path (exchange fee wait, not exit logic) |

### Futures / spot sim (research)

| File | Mechanism |
|------|-----------|
| `stink_quoter/futures/sim.py` | `timed_out=(tsi >= pos.exit_ts)`; optional `exit_early_flatten_m` / `exit_underwater_flatten_bps` when trail unarmed |
| `stink_quoter/futures/sim.py` | Passive exit `maker_timeout_s` (execution chase, distinct from position horizon) |
| `stink_quoter/strategy/multipair.py` / `strategy/sim.py` | Same horizon for spot multipair backtest |

### `exit_early_flatten` (sim-only today)

Research knob in `StinkParams.exit_early_flatten_m`: if trail **never arms** within N minutes, flatten at close (`reason=early_flatten`). Wired in **sim** (`futures/sim.py` lines ~1127–1157), **not** in live engines. Prior probe (`research/FUTURES_EXIT_MICRO.md`): early flatten ≈ shorter timeout; no live_like dual-pass.

### Inventory MM — **no fixed hold timeout**

| File | Exit style |
|------|------------|
| `stink_quoter/futures/inventory_mm/engine.py` | Target-driven quotes; flatten at **hard inventory band** |
| `stink_quoter/futures/inventory_mm/broker.py` | `exit_mode` ∈ `{maker_only, hard_band_limit, hard_band_market}` |
| `stink_quoter/futures/inventory_mm/runner.py` | Env: `STINK_MM_EXIT_MODE`, `STINK_MM_HARD_BAND_FRAC` — **no** `exit_horizon_m` |

MM exits inventory when target/sign disagrees with position at band — continuous rebalance, not “hold 30m then flat.”

---

## 2. Momentum signals available at exit time

### Stink (spot + futures) — what the live loop sees

On each exit poll (`check_exits` / `check_timeouts_and_stops`):

| Signal | Available? | Source | Used in exit today? |
|--------|:----------:|--------|---------------------|
| **Trail state** | Yes | `ExitBook.trail_armed`, `peak_px`, `trail_stop` | Yes — primary profit take |
| **OHLC / bid-ask** | Yes | `live_exit_ohlc(ticker)` | Yes — trail + SL |
| **Flow (5m share)** | Yes (sim + rolling market) | `buy_share5` / `sell_share5` on bar features | **Entry only** (`sell_flow_arm`) |
| **`flow_ema`** | No in stink exit path | Computed in inventory MM (`EMA((buy−sell)/vol, 20)`) | No |
| **OFIF** | No in stink exit path | Inventory MM + tick research | No |
| **Toxicity** | No in stink exit path | Binance UM composite in MM runner | No |

Futures sim builds flow from spot proxy bars (`_compute_features` / `_compute_short_features`). Live autopsy scripts aggregate buy/sell imbalance over hold windows (`research/futures_execution_autopsy.py`) but **exit decisions do not read them**.

### Inventory MM — at bar close (quote cycle)

| Signal | Source | Role |
|--------|--------|------|
| **`flow_ema`** | `build_features_from_ohlcv` | Target generator (`generate_inventory_targets`, thresh 0.05) |
| **OFIF MTF** | `inventory_mm/signals.py`, tick research | Optional quote-side gates (`ofif_touch`, `combo`) |
| **Toxicity** | `composite_toxicity_score(tox_snap)` | Skip quotes when `tox ≥ 0.75` |
| **Trail** | N/A | MM does not use stink trail — band flatten instead |

Logged each cycle: `flow=%.4f tox=%.4f` in `inventory_mm/runner.py`.

---

## 3. Proposed momentum-aware exit rules (stink)

Design principle: **keep protective exits (trail, SL); replace clock with “momentum stopped helping.”**

### Rule A — Flow reversal against position

**Long:** exit when `flow_ema < −θ` (or `buy_share5 < 0.5 − ε`).  
**Short:** exit when `flow_ema > +θ` (or `buy_share5 > 0.5 + ε`).

- Suggested θ: 0.03–0.05 (match entry flow scale).
- Requires plumbing `flow_ema` (or bar `buy_share5`) into `check_exits` — **new work**.

### Rule B — Toxicity spike

**Exit** when `composite_toxicity ≥ 0.75` (same gate as MM entry skip).

- Rationale: toxic flow → reduce risk even if trail not hit.
- Stink live lacks Binance UM feed today; would need shadow feed or Kraken-only proxy.

### Rule C — Trail armed + momentum fade

When `trail_armed` and `|flow_ema| < φ` (e.g. 0.03), exit at close (`reason=trail_mom_fade`).

- Captures “took profit, flow went flat” without waiting for trail stop or 30m clock.
- Holdout: only **2 / 726** calibrated trades triggered fade at φ=0.03 — low leverage.

### Rule D — Drop fixed timeout

Set `exit_horizon_m` very large (or `None` = off) and rely on A/B/C + trail + SL.

- Aligns with user thesis.
- Prior research: `horizon_45m` / `horizon_60m` improved live_like vs 30m on **live-twin substrate** but failed dual-pass vs calibrated (`FUTURES_EXIT_MICRO.md`).

### Suggested staged stack (paper only)

1. **Phase 1:** `exit_horizon_m → 120–240` (or off) + unchanged trail — validate in paper/shadow.
2. **Phase 2:** Add **Rule C** (trail + fade) — cheap, only fires when already in profit.
3. **Phase 3:** Add **Rule B** if UM feed shared with MM.
4. **Defer Rule A** until sim shows live_like win; current bench **hurts** both fill profiles.

**Do not enable `exit_early_flatten_m` live** — it is a time substitute, not momentum-aware.

---

## 4. Sim / backtest results

Script: `research/momentum_exit_bench.py`  
Output: `research/out/momentum_exit_bench.json`  
Window: holdout **2026-02-15 → 2026-04-01**, symbols = `DEFAULT_LIVE_PF` (10 names).

Method:

1. Run baseline `run_futures_backtest` with `futures_live_params()` (trail +8/−4, timeout 30m).
2. **Counterfactual replay** on same entries: re-walk bar path with alternate exit policies (fees approximated; funding omitted in replay → small level mismatch vs baseline).
3. **Full sim** with `exit_horizon_m=240` (entries/re-arms endogenous).

### Counterfactual exit breakdown (calibrated, n=726)

| Policy | Net USD | Avg hold | Top exit reasons |
|--------|--------:|---------:|------------------|
| baseline replay | 46.16 | 2.1m | trail 711, timeout 15 |
| trail only | 52.85 | 9.0m | trail 726 |
| flow_rev 0.05 | 42.16 | 1.2m | trail 653, flow_rev 73 |
| trail_mom_fade 0.03 | 52.84 | 9.0m | trail 724, fade 2 |

### Counterfactual (live_like, n=633)

| Policy | Net USD | Avg hold | Notes |
|--------|--------:|---------:|-------|
| baseline replay | 3.31 | 6.3m | timeout 67, trail 566 |
| trail only | 24.51 | **275m** | 3 positions held to EOD — optimistic |
| flow_rev 0.05 | −7.59 | 1.9m | flow_rev 237 — too aggressive |

### Full sim (`exit_horizon_m=240`)

| Fill profile | Net USD | Max DD | Fills | Avg hold |
|--------------|--------:|-------:|------:|---------:|
| calibrated | 42.38 | −2.08 | 685 | 4.1m |
| live_like | **−0.09** | −5.76 | 532 | 19.3m |

Compare to baseline full sim in same run: calibrated $43.42, live_like −$4.16.

### Spot

Not re-run in this pass; prior `research/SPOT_STRATEGY_SIM.md` shows timeout 15 vs 30 is a minor knob vs entry pack / fee hurdle. Spot live still uses **15m** (`vol5_lb48_lvn_params`). Momentum exit plumbing would mirror futures.

### Inventory MM

No timeout to remove. Relevant prior work: `INVENTORY_MM_EXIT_GRID.md` (band/quote modes), `INVENTORY_MM_SIGNAL_RESEARCH.md` (flow_ema variants). Momentum **entry** dominates; exit is band-limited maker flatten.

---

## 5. Recommendation

### Stink (spot + futures)

1. **Agree directionally** with dropping blind timeout — most timeout exits in live autopsy are losers (`FUTURES_BUG_OR_TRAIL.md`: 3 timeouts, 0% win rate, −$0.34 net on 15 trades), while trail handles winners.
2. **Do not promote flow-reversal exit** — holdout counterfactual loses −$1.3 (cal) / −$3.4 (live_like) vs baseline; cuts winners early when flow mean-reverts inside profitable holds.
3. **Best near-term experiment:** paper **`exit_horizon_m=120–240`** with trail unchanged; full sim live_like ≈ breakeven vs −$4 baseline — worth shadow, not prod.
4. **Optional add:** trail armed + `|flow_ema| < 0.03` fade — negligible fill count in sim but logically aligned; implement only with Rule 3 horizon extension.
5. **Wire `flow_ema` into exit path** before any momentum rule (today exit loop is price-only).

### Inventory MM

- Already exits via **target + band**, not clock. Improve via signal research (OFIF/tox-gated momentum), not timeout removal.
- Consider **toxicity-triggered band flatten** (flatten when tox ≥ 0.75 **and** inventory against target) as a separate sim — not stink scope.

### Live deploy gate

**NO LIVE PROMOTE** from this doc alone. Required before changing `futures_live_params` / spot `vol5_lb48_lvn_params`:

- Shadow soak with extended horizon (no timeout or 240m).
- live_like holdout **≥ 0** on full sim with re-arms (not replay-only).
- N ≥ 30 live fills post-change comparison.

---

## 6. Reproduce

```bash
cd /home/dev/dev/lab/stink-quoter
PYTHONPATH=. /home/dev/.venvs/dev/bin/python research/momentum_exit_bench.py
```

Related prior probes (no code changes):

- `research/futures_exit_micro.py` — timeout × trail, early_flatten, underwater
- `research/FUTURES_EXIT_MICRO.md`
- `research/futures_execution_autopsy.py` — live trade path + flow imbalance windows
- `research/INVENTORY_MM_EXIT_GRID.md`

---

## 7. Implementation sketch (future, not done)

```python
# futures/live_engine.py check_exits — conceptual
flow = current_flow_ema(pair)  # new: bar feature at last close
if pos.side == "long" and book.trail_armed and abs(flow) < FADE_THRESH:
    slices = [ExitSlice("trail_mom_fade", close, 1.0)]
elif pos.side == "long" and flow < -FLOW_REV_THRESH:
    slices = [ExitSlice("flow_rev", close, 1.0)]
else:
    timed_out = EXTENDED_HORIZON and (now >= pos.exit_ts)  # or never
    slices = evaluate_exit_with_fill(..., timed_out=timed_out)
```

Add metrics: exit reason histogram, hold time vs flow at exit, ΔPnL vs counterfactual 30m timeout (`futures_trail_autopsy.py` pattern).
