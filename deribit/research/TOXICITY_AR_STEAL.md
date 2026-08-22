# Toxicity side-filter (AR steal)

**Date:** 2026-08-20  
**LIVE unchanged** — `DERIBIT_MM_TOXICITY` defaults **OFF**. Do not enable on LIVE without a paper soak.

**Source:** `auto-research/lab/vol-forecast/experiments/mm_information.py`
(`quote_filter_scan`, compact features) + summary findings at 5s horizon.

---

## What was stolen

AR showed short-horizon continuation: rising mid + buy imbalance → **asks** toxic
(and the reverse for bids). The practical MM experiment was a Day-1 ridge score
gated by `|pred|` quantile that suppressed the predicted-toxic quote side on Day 2
(~+0.2–0.4 bp mean markout at 5s/30s with ~70–77% fill participation; still
negative after fees at 5 bp half-spread).

| AR feature | Live Deribit MM analogue |
|------------|--------------------------|
| `ret_1` | Window mid return (`mid_jump_bps` / `ret_1_bps`) |
| `count_imbalance` | `(buy_n − sell_n) / n` on aggressor prints |
| `flow_1` | Size-weighted signed flow (`signed_imbalance`) |
| `ridge_gate_q50` | Fixed-weight linear `pred` + `|pred|` quantile / `gate_abs` |

No sklearn in the hot path: `ridge_style_pred` is a fixed-weight linear proxy of
the AR compact set. `ToxicityTracker` keeps a rolling `|pred|` buffer for the
quantile gate; batch evaluate falls back to `DERIBIT_MM_TOXICITY_GATE_ABS`.

---

## API (unchanged surface)

```text
evaluate_toxicity(prints, mids, now=…) → ToxicityDecision
  .widen_half_spread_bps   → add via apply_toxicity_widen / engine tox_widen
  .no_trade_bid / no_trade_ask
  .pred / .gate_threshold / .ret_1_bps / .count_imbalance  (diagnostics)
```

Engine hook already wires this behind the env flag (`engine._toxicity_adjust`).

---

## How to enable (paper / sim only)

```bash
export DERIBIT_MM_TOXICITY=1
# optional knobs
export DERIBIT_MM_TOXICITY_WINDOW_S=3
export DERIBIT_MM_TOXICITY_GATE_QUANTILE=0.5   # AR q50 analogue
export DERIBIT_MM_TOXICITY_GATE_ABS=0.35       # floor when history thin
export DERIBIT_MM_TOXICITY_WIDEN_BPS=2
export DERIBIT_MM_TOXICITY_GATE_MODE=ar        # or legacy
```

Leave unset / `0` for LIVE. Code: `lab/quant/python/strategies/deribit_mm/strategy/toxicity.py`.
Tests: `tests/test_toxicity.py` (synthetic prints).
