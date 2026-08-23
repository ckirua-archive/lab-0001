# auto-research `papers/delta-hedging` → deribit_mm steals

**Date:** 2026-08-20  
**Scope:** futures-only multi-name AS MM (portfolio net-Δ, soft/hard bands, auto flatten, inventory skew).  
**LIVE:** unchanged. No commits beyond this note.

## Useful?

**Yes — conditionally.** Folder is mostly *options* delta-hedging (BS/smile/SV/gamma/vega/RL replication). For Deribit BTC **futures** MM, only a few discrete-hedge / band / rule-design ideas transfer. Ignore pure options MM.

## Inventory (`/home/dev/auto-research/papers/delta-hedging`)

| Notebook / PDF | Transfer? |
|----------------|-----------|
| `When_You_Hedge_Discretely_Sharpe_Ratio_Optimization` (Sepp 2013) | **Yes** — bands, \(N^\star\), costs |
| `Determining_Optimal_Trading_Rules_Without_Backtesting` (Carr–LdP) | **Yes** — soft/hard asymmetry for MM |
| `Delta_Hedge_Overview` (Carr–Wu 2015) | **Weak yes** — discrete rehedge enough |
| `Which_Free_Lunch…`, smile, SV, Optimal MV, nearby triangles, RL, robust vol products, static options | **No** — options / γ / ν |

Also present: Intraday FX RV, Leverage/vol-feedback (signal research, not delta-fuse design).

## Current deribit_mm baseline

- Soft ≈ `0.6 * hard` (`DERIBIT_MM_SOFT_NET_DELTA_FRAC`); soft → hedge-only correcting side.
- Hard = `DERIBIT_MM_MAX_NET_DELTA_BTC` → `flatten_required` + cancel_all; runner `DERIBIT_MM_AUTO_FLATTEN` reduce-only + cooldown.
- Inventory / portfolio skew in AS reservation; futures Δ ≈ 1 (no options β).
- `mo_alpha` (Cartea): default **off**, engine stub, **not** LIVE-wired.

## Top steals (ranked: integration cost ↓ vs payoff)

### 1. Sepp: don’t over-rehedge — costs ∝√N, variance ∝ 1/N + f
**Map:** treat soft band as tolerated residual Δ; hard fuse / flatten burst as rare N events. Wider soft or longer `FLATTEN_COOLDOWN` when taker-fee friction dominates.  
**Cost:** low (env retune + offline N* from RV + bps k).  
**Payoff:** fewer fuse thrash events (already visible in live journals).

### 2. Carr–LdP OTR: MM ⇒ small “PT” + wide “SL”
**Map:** soft = early one-sided inventory correction (already); hard = rare stop/flatten (already). Do **not** tune soft/hard by cherry-picking live days — fit a simple law of net-Δ MtM (e.g. OU half-life) offline, then pick frac.  
**Cost:** low conceptual; medium if OU calibrator on sim net-Δ.  
**Payoff:** principled soft_frac vs today’s fixed 0.6.

### 3. Explicit: ignore γ / ν / smile / option deltas
Futures book has no option gamma/vega to hedge. Free-lunch / smile / Gatheral–Søren / Wu–Zhu triangles stay on the shelf.  
**Cost:** zero.  
**Payoff:** avoids wrong abstractions in `portfolio.py` / flatten.

### 4. Carr–Wu: discrete dynamic ≫ continuous ideal
Daily (or band) rebalance removes most variance; continuous flatten is unnecessary. Soft one-sided quotes ≈ “dynamic”; hard ≈ safety.  
**Cost:** zero (validates status quo).  
**Payoff:** confidence not to add continuous hedge loops.

### 5. Sepp jumps/SV → lower N* (hedge less often, accept irreducible f)
Crypto jumpiness → don’t thrash-flatten on every soft breach; couple hard fuse / cooldown to existing `rv_widen` / toxicity regimes offline first.  
**Cost:** medium (feature × risk policy).  
**Payoff:** fewer adverse taker hedges in high-RV bursts.

## Skip (not transferrable)

RL ensemble delta, smile-adjusted / ν option deltas, nearby-option triangles, variance-product robust hedges, free-lunch hedge-vol choice for Δ≠1.

## Cartea α / `mo_alpha` (separate from this folder)

Recent equity-feature sim (`AS_FEATURES_EQUITY_SIM.md`): **`cartea_alpha` best marked-out-add** (0.1249 on that window).  
**Recommend:** paper / sim first, not LIVE. Keep `DERIBIT_MM_MO_ALPHA=0`; runner not fully wired. Promote only after multi-window sim + dry-run wiring, never as a live fuse substitute.

## Module: `strategy/discrete_hedge.py` (2026-08-20)

Pure helpers behind **`DERIBIT_MM_DISCRETE_HEDGE=0`** (default **off**). Not LIVE-wired (runner stub comment only). Unit tests: `lab/deribit/tests/test_discrete_hedge.py`.

### Mapping (futures, no option Γ)

| Paper object | Futures MM proxy |
|--------------|------------------|
| Sepp \(S(N)=(u-c\sqrt{N})/\sqrt{p/N+f}\) | Same cubic \(N^\star\); \((u,c,p,f)\) scaled by equity capacity \(G\) |
| Cost \(c \propto k\,\sigma\sqrt{T}\,\Gamma\) | \(\Gamma \mapsto G=\texttt{equity_btc}\); \(k=\) cost bps (default taker) |
| Premium \(u\) | MM edge proxy `edge_frac * k * G` (keeps interior \(N^\star\)) |
| Irreducible \(f\) | `irreducible_frac * p` (jump/SV → lower \(N^\star\)) |
| Price band \(\alpha_S=\sigma_r\sqrt{T/N^\star}\) | Soft BTC = `equity * α_S * soft_pt_sigma * band_scale` |
| Carr small PT + wide SL | `soft_pt_sigma` / `hard_sl_sigma` (default 1.5 / 2.5 ⇒ soft/hard ≈ 0.6) |
| Residual “don’t thrash” | `tolerate_band = soft * tolerate_frac` |
| Soft PT intensity / urgency | Ramp 0→1 from tolerate→hard; `should_flatten` at hard |

### API

```python
from deribit_mm.strategy.discrete_hedge import (
    DiscreteHedgeConfig,
    evaluate_discrete_hedge,
    recommend_bands,
    hedge_urgency,
    should_flatten,
)

cfg = DiscreteHedgeConfig.from_env()  # enabled only if DERIBIT_MM_DISCRETE_HEDGE=1
rec = recommend_bands(equity_btc, sigma_r=rv, k=fee_bps * 1e-4, config=cfg)
d = evaluate_discrete_hedge(net_delta_btc, equity_btc, rv=rv, fee_bps=3.5, config=cfg)
# d.soft_band_btc, d.hard_band_btc, d.tolerate_band_btc
# d.zone in {ok, tolerate, soft, hard}
# d.soft_pt_intensity, d.hedge_urgency in [0, 1]
# d.should_flatten, d.n_star, d.alpha_s, d.reason
```

Core pure functions: `futures_sharpe_proxy_coeffs`, `optimal_n_star`, `alpha_s`, `sharpe_ratio`, `band_zone`, `soft_pt_intensity`.

### Env knobs

| Env | Default | Role |
|-----|---------|------|
| `DERIBIT_MM_DISCRETE_HEDGE` | `0` | Master enable (logging/sim only until wired) |
| `DERIBIT_MM_DISCRETE_HEDGE_HORIZON_S` | `3600` | Design horizon → \(T\) years |
| `DERIBIT_MM_DISCRETE_HEDGE_RV` | `0.40` | Prior σ when caller omits RV |
| `DERIBIT_MM_DISCRETE_HEDGE_COST_BPS` | taker fee | Proportional \(k\) (flatten cost) |
| `DERIBIT_MM_DISCRETE_HEDGE_EDGE_FRAC` | `0.5` | \(u = \texttt{edge}·k·G\) |
| `DERIBIT_MM_DISCRETE_HEDGE_IRREDUCIBLE_FRAC` | `0.05` | \(f\) floor vs \(p\) |
| `DERIBIT_MM_DISCRETE_HEDGE_SOFT_PT_SIGMA` | `1.65` | Carr soft PT width (× α_S) |
| `DERIBIT_MM_DISCRETE_HEDGE_HARD_SL_SIGMA` | `3.0` | Carr wide SL / hard fuse |
| `DERIBIT_MM_DISCRETE_HEDGE_TOLERATE_FRAC` | `0.65` | Residual Δ zone as frac of soft |
| `DERIBIT_MM_DISCRETE_HEDGE_BAND_SCALE` | `1.0` | Scale soft BTC band |
| `DERIBIT_MM_DISCRETE_HEDGE_MIN_BAND_BTC` | `0` | Floor soft |
| `DERIBIT_MM_DISCRETE_HEDGE_MAX_HARD_BTC` | `0` | Cap hard (`0` = none) |
| `DERIBIT_MM_DISCRETE_HEDGE_N_STAR_FLOOR` / `_CAP` | `2` / `5000` | Clamp \(N^\star\) |

Also reuses `DERIBIT_MM_MAKER_FEE_BPS` / `DERIBIT_MM_TAKER_FEE_BPS` when cost bps unset.

### Sanity checks (tests)

- Sepp Table-2 DF: Case II \(N^\star\)≈129; Case I analytic ≈245 vs paper 239 (Sharpe matched).
- Default soft/hard ratio = `soft_pt / hard_sl` (= 0.55 with retuned defaults). See `DISCRETE_HEDGE_SIM.md` (PASS + soft-PT).
- Higher \(k\) or RV → wider soft band (less thrash / more room).
- `should_flatten` only at hard; tolerate zone has urgency ∈ (0, 0.5) and no flatten.

## Suggested next (paper only)

1. Offline: Sepp-style N* / band from Deribit fill costs + BTC RV → propose `SOFT_NET_DELTA_FRAC` / cooldown.  
2. Offline: OU half-life of portfolio net-Δ → OTR-style soft/hard.  
3. Shadow-log `evaluate_discrete_hedge` beside live soft/hard (flag still off for action).  
4. Keep Cartea on sim notebooks; do not flip LIVE flags.
