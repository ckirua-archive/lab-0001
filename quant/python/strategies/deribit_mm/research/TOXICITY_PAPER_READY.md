> **2026-08-21:** Markout logger **shipped** (`deribit_mm.fills_markouts` via runner). Tape bus + prints exist. **Do not enable** `deribit-mm-paper-toxicity` until `run_toxicity_calibrate.py` clears usable-fill + markout-row gates. LIVE stays TOXICITY=0.

# Toxicity — paper readiness (2026-08-20)

**LIVE unchanged.** `DERIBIT_MM_TOXICITY` stays **OFF**. Do not install a paper unit until tape + markout logger exist.

**Verdict: markout path shipped; paper-toxicity still OFF until calibrate clears.** Tape bus exists → unit files shipped. Equity sim: toxicity beats baseline, loses to Cartea/blend. Without fill→markout labels, a soak only proves the gate fires — not maker-markout improvement. Calibration probe: `toxicity_calibrate_blockers.json` (9 usable priced fills).

---

## 1. Feature contract (what toxicity expects)

Module: `lab/quant/python/strategies/deribit_mm/strategy/toxicity.py`.

### Inputs (per instrument, same clock)

| Object | Fields | Semantics |
|--------|--------|-----------|
| `TradePrint` | `ts` (s), `price`, `size` (>0), `side` | **Aggressor** side: `buy` = lift ask, `sell` = hit bid |
| `MidSample` | `ts` (s), `mid` (>0) | Book mid on the **same clock** as prints |

Window: `DERIBIT_MM_TOXICITY_WINDOW_S` (default **3.0**). Need ≥ `MIN_PRINTS` (default **3**) unless mid jump is large.

### Derived features (`ToxicityFeatures`)

| Feature | Formula | AR analogue |
|---------|---------|-------------|
| `ret_1_bps` | `(last_mid/first_mid − 1) / 1e−4` over window | `ret_1` |
| `count_imbalance` | `(buy_n − sell_n) / n` ∈ [−1,1] | `count_imbalance` |
| `signed_flow` | `Σ signed_size / Σ \|size\|` (buy +, sell −) | `flow_1` |

### Score / decision

- `pred = ridge_style_pred` — **fixed** weights (default 0.40 / 0.30 / 0.30 on tanh(ret/jump_bps), count, flow). **Not** fitted RidgeCV.
- Online gate: rolling `|pred|` quantile (`GATE_QUANTILE` default 0.50) with `GATE_ABS` floor.
- Outputs: `widen_half_spread_bps`, `no_trade_bid` / `no_trade_ask` (`ToxicityDecision`).

### Engine hook today

`engine._toxicity_adjust(mid, now, recent_prints, recent_mids)` — only active if `DERIBIT_MM_TOXICITY=1`.

**Runner does not pass `recent_prints` / `recent_mids`** (`runner.py` `compute_quotes(...)` omits both). So even with the flag on, live path stays effectively neutral unless kwargs are wired.

---

## 2. What tape + markout logger must provide

### Tape bus (blocking for honest paper)

| Need | Why | Suggested shape |
|------|-----|-----------------|
| Public aggressor trades | Build `TradePrint` | `instrument`, `ts_ms`, `price`, `size`, `aggressor_side` |
| Mid samples @ ≥5–10 Hz | `ret_1_bps` | `instrument`, `ts_ms`, `mid` (or bid/ask) |
| Clock alignment | Window features | Prefer exchange_ts; document offset if received_at |
| Per-name ring buffer | `ToxicityTracker` | ≥ `MAX_PRINTS` (256) / `MAX_MID_SAMPLES` (64) covering 2× window |

**Align to tape agent:** if `DISTRIBUTED_STACK.md` / trade-print service lands, toxicity should **subscribe** to that bus — do not open a second Deribit public WS in the MM runner. Leave a runner TODO:

```
# TODO(tape): pass recent_prints/recent_mids from tape feed into compute_quotes
#             when DERIBIT_MM_TOXICITY=1 (paper only). Do not enable on LIVE.
```

### Markout logger (blocking for calibration + promote)

| Need | Why |
|------|-----|
| Our fill events with **valid** `price`, `side`, `amount`, `instrument`, `ts` | Join to features |
| Mid (or mark) at fill + **t+1s / t+5s / t+30s** | Label adverse selection |
| Optional: which quote side was paused / widen_bps at fill | Attribution |
| Feature snapshot at decision time | Train logistic/ridge offline |

**CH today (`deribit_mm.fills`):** ~2k rows but many `size_delta`/`notify` rows have `price=0`, empty `instrument`/`side`. **No markout columns.** `quote_snapshots` count = **0**. Public tape lives in `deribit_btc.trades` (venue prints, not *our* fills).

**Blocker:** cannot fit calibrated logistic/ridge on "real Deribit fills + markouts" until ops sink emits clean maker fills **and** a markout join table (or offline join to `deribit_btc.book_snapshots` / `mids`).

---

## 3. Gap analysis vs AR steal (`mm_information.py`)

| Piece | AR (`quote_filter_scan` / panel) | Deribit MM today | Gap |
|-------|----------------------------------|------------------|-----|
| Compact features | `ret_1`, `count_imbalance`, `flow_1` (+ richer sets) | Same three in window | OK for v0 |
| Model | **RidgeCV** day-ahead on returns; optional **HistGBM** | Fixed linear weights | No calibration |
| Gate | Train-day `|pred|` quantile | Rolling buffer / abs floor | Approx only |
| Depth | `depth_imbalance_1..5`, `log_depth_1`, `depth_slope`, `flow_x_depth_1` | **Unused** | Large |
| Multi-horizon ret/flow | `ret_3/12`, `flow_3/12`, `rv_12`, intensity z | Single window | Medium |
| Labels | Next-bar touch + mid markout − fee | Sim equity only; no CH labels | Blocking |
| Venue | Binance Vision BTCUSDT bars | Deribit BTC futures prints | Domain shift |

**Equity evidence** (`AS_FEATURES_EQUITY_SIM.md`, holdout 4h):

| Arm | markout-adj | fills | vs baseline |
|-----|-------------|-------|-------------|
| baseline | −1.37 | 616 | — |
| toxicity | −0.85 | 419 | better adj, −32% fills |
| cartea_alpha | +0.14 | 519 | **best** |
| binance_blend_0.5 | +0.11 | 232 | strong adj, −62% fills |

Toxicity is **second-tier**: useful as a side filter candidate after Cartea, not a promote winner.

---

## 4. Paper unit design — `deribit-mm-paper-toxicity`

**Tape path now exists** (`deribit_mm/tape/`, `deploy/deribit-mm-tape.service`). Unit files scaffolded under `deploy/` — **do not enable on LIVE**; install paper unit only after tape service is healthy. Markout logger still blocking for honest promote.

| File (when unblocked) | Role |
|-----------------------|------|
| `deploy/deribit-mm-paper-toxicity.service` | **Written** — paper unit; `LIVE_ORDERS=0`; wants tape |
| `deploy/paper-toxicity.conf` | **Written** — `TOXICITY=1` + `TAPE=1` |

### Conf sketch (parked)

```ini
# paper-toxicity.conf — DO NOT install until tape+markout logger exist
Environment=DERIBIT_MM_LIVE_ORDERS=0
Environment=DERIBIT_MM_TOXICITY=1
Environment=DERIBIT_MM_TOXICITY_GATE_MODE=ar
Environment=DERIBIT_MM_TOXICITY_GATE_QUANTILE=0.5
Environment=DERIBIT_MM_TOXICITY_GATE_ABS=0.35
Environment=DERIBIT_MM_TOXICITY_WIDEN_BPS=2
Environment=DERIBIT_MM_MO_ALPHA=0
# AS layers same as paper-cartea / live-as-layers
Environment=DERIBIT_MM_QUOTE_MODEL=as
Environment=DERIBIT_MM_MAX_LAYERS=3
```

**Shadow/dry without LIVE break:** keep flag OFF on `deribit-mm.service`. Optional later: shadow-log `ToxicityDecision` to CH without mutating quotes (`DERIBIT_MM_TOXICITY_SHADOW=1` — **not implemented**; leave for tape agent / follow-up).

---

## 5. Promote criteria vs Cartea paper

Paper-toxicity may promote **only if all** hold on a multi-day soak with tape + markouts:

1. **Markout-adj maker PnL** ≥ paper-Cartea on the same window (primary).
2. **Fill participation** ≥ 0.70 × Cartea (don't starve the book worse than toxicity sim's −32%).
3. **Adverse 5s markout** on paused side improves vs Cartea baseline (or vs tox-off shadow).
4. **Double-pause rate** (bid and ask both cleared) < 5% of quote cycles.
5. Fuse / hard-flat rate unchanged vs Cartea paper.

If tox beats baseline but loses to Cartea on (1)–(2): keep **research / shadow only**. Prefer Cartea OLS recalibration (APPLY_RESEARCH_ML §4) before paper-toxicity.

---

## 6. Calibration path (blocked)

Script scaffold: `research/run_toxicity_calibrate.py` (documents blockers; exits non-zero without labels).

**When unblocked:**

1. Train / holdout split on joined rows: features @ t → signed 5s markout.
2. Fit logistic (toxic side) or Ridge (signed mid return) with time-series CV.
3. Export weights → env `DERIBIT_MM_TOXICITY_{RET,COUNT,FLOW}_WEIGHT` or a small JSON consumed by `ToxicityConfig`.
4. Re-run equity sim arm vs fixed weights; require holdout adj uplift ≥ +X vs fixed before paper.

**Current blockers:** usable priced fills still thin; wait for `fills_markouts` row volume; quote_snapshots attribution optional. Runner wires tape + markout logger.

---

## Key paths

- Code: `strategy/toxicity.py`, `engine._toxicity_adjust`
- Docs: `TOXICITY_AR_STEAL.md`, this file
- Sim: `run_as_features_equity_sim.py`, `AS_FEATURES_EQUITY_SIM.md`
- Notebook: `notebooks/toxicity_ar_filter.ipynb`
- AR source: `auto-research/lab/vol-forecast/experiments/mm_information.py`
