# Naked POC / HVN must-hit empiric (Deribit)

**Date:** 2026-08-20  
**LIVE unchanged.** No commits.

Correct framing for “HVN as liquidity that must be hit”: track **unmitigated (naked) tick-bin POC/HVN nodes** until first trade tag — not contemporaneous near/far distance to a rolling histogram.

---

## Why the old near/far study was wrong

Script: `research/run_hvn_empiric.py` → `research/hvn_empiric_summary.json`  
Also summarized in `research/BINANCE_BASIS_HVN_FEATURES.md`.

| Old method | Problem |
|------------|---------|
| Rolling **500 trades**, **40 equal-width bins**, top-3 local maxima | Not venue **tick** bins; not lifecycle |
| Cohort = price **near (≤5 bps) vs far** from HVN | Price almost always sits on its own profile → “near” dominates (1030 vs 82) |
| Metric = 5s aggressor-signed markout | Never asks “does an unmitigated node get tagged?” |

Prior numbers (BTC-PERPETUAL, 6h): near −0.22 bps vs far −0.28 bps adverse → “don’t prefer HVN.”  
That conclusion rejected a **bad test**, not a proper naked-POC must-hit claim.

---

## Method (this note)

| Item | Choice |
|------|--------|
| Data | `deribit_btc.trades` via **ClickHouse HTTP** (`~/.env`) — **no MCP**; native/parquet fallback |
| Instrument | `future:BTC-PERPETUAL`, last **12h** (~16.5k prints) |
| Tracker | `deribit_mm.strategy.naked_poc.NakedPocTracker` |
| Profile | Tick size **0.5**, lookback **2000** trades, snapshot every **100** |
| Nodes | POC + top-3 HVNs (≥25% of POC vol), born only if not currently tagged |
| Touch | Trade print on node tick (`TouchMode.TRADE`) |
| Control | Equal tick-distance **mirror** about creation mid |
| Markout | After first touch: signed so **+ = rejection** (bounce opposite approach) |

Script: `research/run_naked_poc_empiric.py`  
Results: `research/naked_poc_empiric_summary.json`

---

## Results (12h, n=68 naked nodes)

### Touch / tag rates

| Horizon | Naked touch | Mirror touch | Matched Δ (naked − mirror) |
|---------|-------------|--------------|----------------------------|
| 30s | 4.4% | 4.4% | +1.8 pp |
| 1m | 5.9% | 10.3% | −1.8 pp |
| **5m** | **27.9%** | **25.0%** | **+10.7 pp** |
| 15m | 40.3% | 29.9% | +16.4 pp |
| 1h | 54.7% | 48.5% | +15.1 pp |

- Uncensored eventual touch: naked **72%** (49/68), mirror **60%** (41/68).  
- Time-to-touch (touched only): median **~9.6 min**, p90 **~3.3 h**.  
- Quoting at the naked node would be tagged: **4% @30s**, **28% @5m**, **40% @15m**.

### Post-touch markout (naked, n=49)

| Horizon | Mean “rejection” bps | Rejection rate |
|---------|----------------------|----------------|
| 1s | −0.35 | 12% |
| 5s | −0.46 | 14% |
| 30s | −0.79 | 31% |

Negative = **continuation through the node** (adverse if you were resting there hoping for a fade).

Mean distance at birth ≈ **4.3 bps** (nodes are close — tight 12h range ~63819–64134).

---

## Verdict for Deribit MM quotes

**Not useful for quote placement.**

1. **Must-hit is weak and slow.** Matched touch edges show up at 5–15m, not at MM refresh (~seconds). Tag@30s ≈ 4%.  
2. **When tagged, markout continues** — resting at naked POC/HVN gets run over more often than it fades.  
3. Old near/far “HVN not useful” was the **right product decision** for a **wrong framing**; this redo does **not** rehabilitate HVN as a resting magnet on Deribit perp.

Keep naked POC/HVN as a **shadow diagnostic** only (optional widen / inventory note). Prefer Binance basis / toxicity for quote gates. Do **not** turn on LIVE quote preference at naked nodes from this sample.

---

## Artifacts

| Path | Role |
|------|------|
| `research/run_naked_poc_empiric.py` | Empiric runner (CH HTTP) |
| `research/naked_poc_empiric_summary.json` | Numbers |
| `lab/quant/.../deribit_mm/strategy/naked_poc.py` | Tick-bin tracker (engine sibling) |
| `research/hvn_empiric_summary.json` | Old near/far (superseded framing) |
| `notebooks/naked_poc_hvn.ipynb` | Explainer / charts (notebook sibling) |
