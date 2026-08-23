# Binance basis + HVN features (sim / research)

**Date:** 2026-08-20  
**LIVE unchanged** — `DERIBIT_MM_BASIS_FEATURES` defaults **OFF**; runner does not pass a Binance feed yet.

**Notebooks:**

| Notebook | Role |
|----------|------|
| `notebooks/binance_basis_hvn_features.ipynb` | Basis / fair-mid explainers, A1 holdout, **legacy** 500-trade HVN near/far |
| `notebooks/naked_poc_hvn.ipynb` | **Tick-based naked POC / HVN must-hit** (correct magnet framing) |

Default paths need no ClickHouse; set `RERUN_*` / `LOAD_CH_FEATURES` on the basis notebook for native re-runs. Naked-POC notebook is offline-first (synthetic + `research/naked_poc_*.json` when present).

Prior context: AS layer-step + Binance fair-mid blend (`research/LAYER_STEP_SWEEP.md`) —
α=0.5 improved holdout markout-adj PnL but cut fills ~85%.

---

## Feature vector

| Feature | Definition | Notes |
|---------|------------|--------|
| `binance_mid` | USDM BTCUSDT `(bid+ask)/2` | From `binance.book_snapshots` (native CH) or live WS |
| `basis_bps` | `(deribit_mid − binance_mid) / binance_mid × 1e4` | Deribit rich → positive |
| `ewma_basis_bps` | EWMA of `basis_bps` (half-life `DERIBIT_MM_BASIS_EWMA_HALFLIFE_S`, default 30s) | Online in `BasisEwma` |
| `microprice` | `(ask·bid_sz + bid·ask_sz) / (bid_sz+ask_sz)` | Optional Binance L1 sizes |
| `imbalance` | `(bid_sz − ask_sz) / (bid_sz+ask_sz)` ∈ [−1,1] | Optional |
| `fair_mid` | `α·ref + (1−α)·deribit`, then `× exp(−skew_bps·bp)` | `ref` = mid blended with microprice |
| `skew_bps` | `basis_skew_scale · ewma_basis − imbalance_skew_scale · imbalance` | Additive mid skew |

Code: `lab/quant/python/strategies/deribit_mm/strategy/basis_features.py`  
Re-export / thin blend: `sim_fair_mid.py` (`blend_fair_mid`, `asof_mid`).

---

## Wire plan (env flags, LIVE default OFF)

| Env | Default | Effect |
|-----|---------|--------|
| `DERIBIT_MM_BASIS_FEATURES` | `0` | Master switch; without it, `compute_quotes` ignores Binance kwargs |
| `DERIBIT_MM_BASIS_FAIR_ALPHA` | `0` | α for fair mid (sim prior winner ≈ `0.5`) |
| `DERIBIT_MM_BASIS_SKEW_SCALE` | `0` | Scale on EWMA basis → skew bps |
| `DERIBIT_MM_BASIS_EWMA_HALFLIFE_S` | `30` | Basis EWMA half-life |
| `DERIBIT_MM_BASIS_MICROPRICE_ALPHA` | `0` | Blend microprice into Binance ref |
| `DERIBIT_MM_BASIS_IMBALANCE_SKEW_SCALE` | `0` | Scale on L1 imbalance → skew bps |

**Engine hook** (`engine.py`):

- `EngineConfig.basis: BasisFeatureConfig` from env.
- `compute_quotes(..., binance_mid=…, binance_bid/ask/sz=…)` — optional.
- When enabled + feed present: AS reservation uses `fair_mid`; legacy ladder starts from `fair_mid` then inventory/portfolio skew. Local Deribit mid still used for BB / toxicity / half-spread width.
- **Runner does not pass Binance yet** → LIVE path identical to today even if someone flips the flag without a feed.

**Sim path:** reuse `research/run_layer_step_binance_mid.py` + `compute_basis_snapshot` / `fair_mid_from_basis` for the next A/B (below).

---

## HVN / volume profile

### Correct framing (tick naked POC / must-hit)

User intent for HVN magnets: **tick-size (or tick-bar) volume profile** → **POC / HVN nodes** that stay **naked (unmitigated)** until price **tags/hits** them, then measure time-to-touch and post-tag markout.

| Piece | Path |
|-------|------|
| Explainer notebook | `notebooks/naked_poc_hvn.ipynb` (+ optional `research/naked_poc_hvn_summary.png`) |
| Engine module | `deribit_mm.strategy.naked_poc` |
| Empirics | `research/NAKED_POC_HVN.md` + `research/run_naked_poc_empiric.py` → `research/naked_poc_*.json` |

Do **not** treat the legacy near/far table below as a magnet verdict.

### Existing code to reuse

| Source | What |
|--------|------|
| `tv_research.indicators.volume_profile` | Cython POC / VAH / VAL / `hvn_strength`; journal: `below_poc + buy_imbalance` helped directional, HTF OFIF magnets won inventory MM |
| `stink_quoter.strategy.profile` | HVN/LVN placement (`below_hvn`, `lvn`, `poc`) on tick/volume bars |
| `basis_features.volume_profile_hvn` | Lightweight NumPy histogram (no Cython dep) — used only by the **legacy** empiric |
| `deribit_mm.strategy.naked_poc` | Tick-bin naked POC/HVN tracker (preferred) |

### Legacy empiric (wrong method for magnets) — kept for audit

Script: `research/run_hvn_empiric.py` → `research/hvn_empiric_summary.json`

- Window: last **6h** `future:BTC-PERPETUAL` trades  
- Rolling **500-trade** equal-width hist (`n_bins=40`), top-3 HVN; near = dist ≤ **5 bps**  
- Metric: signed 5s markout (aggressor-signed) — **contemporaneous near/far**, not naked lifecycle

| Cohort | n | mean signed “adverse” bps |
|--------|---|---------------------------|
| Near HVN | 1030 | −0.22 |
| Far HVN | 82 | −0.28 |

**Caveat (corrected):** the earlier “HVN not useful for resting magnets” line was **method-invalid** for must-hit liquidity nodes. Most prints sit “near” a rolling hist because price *is* the profile; that does not test unmitigated POC/HVN tagging. Prefer Binance basis for the next **sim gate**; defer any Deribit HVN **quote** gate until tick naked-POC empirics land.

---

## Next A/B sim gate (not LIVE)

Freeze from layer-step winner: `QUOTE_MODEL=as`, layers=3, step=1.0, equity=0.05, γ=1, κ=5000, T=7d, fee_floor slack.

| Arm | Fair mid | Basis skew |
|-----|----------|------------|
| **A0** baseline | Deribit mid | off |
| **A1** | `α=0.5` blend (prior) | off |
| **B1** | `α=0.5` + EWMA basis skew `scale∈{0.05,0.1}` | on |
| **B2** (optional) | `α=0.5` + microprice α=0.3 | imbalance scale 0 |

**PASS B1 vs A1** iff holdout:

1. `markout_adj_pnl` ≥ A1  
2. fills ≥ 0.7 × A1 (don’t re-collapse volume)  
3. `inv_TW` ≤ 1.2 × A1  
4. fuse rate unchanged (0)

If B1 fails but A1 still beats A0 on adj PnL: keep **sim-only α=0.5** as research prior; no LIVE.  
HVN / naked-POC arm deferred until `notebooks/naked_poc_hvn.ipynb` + `research/naked_poc_*.json` show a clearer must-hit markout split (not the legacy 500-trade near/far test).

---

## Explicit non-goals

- LIVE `DERIBIT_MM_BASIS_FEATURES=1` / systemd / feed wiring  
- ClickHouse MCP (uninstalled; use `clickhouse-driver` + `~/.env`)  
- Commits unless requested
