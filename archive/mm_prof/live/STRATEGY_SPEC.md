# STRATEGY_SPEC (Phase A)

Versioned quoting contract for volume/profile market making inside `mm_prof`.
Pure formulas only — no event engine, no live orders. Simulator and shadow
paths **must pin** `spec_version` from this document.

**`spec_version`:** `1.1.0`

**Compute:** NumPy (+ Numba where hot); no pandas. Aligns with
[`INTEGRATION.md`](INTEGRATION.md) levers (`skew_mult` / `skew_side`,
`spread_mult`, `inventory_pace_mult`) and [`PROFILE_DATA_SPEC.md`](PROFILE_DATA_SPEC.md)
field names.

**Signal set (RESULTS v2 survivors):** `H1B.1`, `H11`
(`time:3600s|min_stack=3`). Demoted / killed IDs (`H3`, `H4`, `H5`, `H8`,
`H10`, `DEPTH`, …) have **κ = 0** and are not in the active set.

---

## 1. Fair value

Fair value is an **interpretable blend** of session/rolling VWAP and POC.
H1B.1 contributes **confidence** (fit stability), not a second opaque mid.

### Inputs

| Symbol | Source | Notes |
|--------|--------|-------|
| `vwap_hot` | `HotPathVWAPState.vwap` | O(1) on trade updates |
| `vwap_session` | `session_metrics.vwap` | snapshot at session push |
| `poc` | session / throttled `HotPathProfileState` | POC after VA refresh |
| `mid` | last trade / microprice proxy | research: trade mid |
| `h1b1_stability` | ∈ `[0, 1]` | H1B.1 fit stability (e.g. 1 if GMM/winner LL gap clear; else lower) |

### Formula

```
w_vwap = clip(w_vwap0 * (0.5 + 0.5 * h1b1_stability), w_min, w_max)
w_poc  = 1 - w_vwap
vwap_ref = vwap_hot if finite(vwap_hot) else vwap_session
fv = w_vwap * vwap_ref + w_poc * poc
fv_confidence = clip(h1b1_stability * conf_scale, 0, 1)
```

Defaults (`StrategyParams`): `w_vwap0 = 0.65`, `w_min = 0.35`, `w_max = 0.85`,
`conf_scale = 1.0`.

If `poc` is non-finite → `fv = vwap_ref`, `w_poc = 0`.
If both VWAP refs non-finite → `fv = mid` (passthrough), `fv_confidence = 0`.

### Cadence

| Path | Trigger |
|------|---------|
| Hot | every trade → update VWAP; FV recompute when publishing quotes |
| Slow | session / rolling snapshot refresh → replace `vwap_session`, `poc` |

---

## 2. Skew

Signed quote lean in **mid-relative units** (fraction of mid), then mapped to
INTEGRATION multipliers.

```
skew_raw = κ_inv * inventory_norm
         + κ_h11 * signal_h11

skew = clip(skew_raw, -skew_cap, +skew_cap)
```

`inventory_norm = inventory / max_pos` (signed; long inventory > 0).
Inventory term **reduces** bid lean when long (`κ_inv ≤ 0` convention:
default `κ_inv = -0.35` so long inventory skews quotes to sell).

H11 is the sole directional / inventory-fade signal in v1.1.0:
`signal_h11 = fade_sign × strength` with fade **against** absorbed aggression
(RESULTS cell `time:3600s|min_stack=3`).

Demoted terms (`κ_h4`, `κ_h5`, `κ_h8`, `κ_depth`) default to **0** and are
ignored unless explicitly re-enabled via `signal_ids` + nonzero κ (spec bump
required for graduation claims).

### Caps & INTEGRATION mapping

```
skew_side = sign(skew)          # +1 bid lean, -1 ask lean, 0 flat
skew_mult = 1 + |skew| / skew_cap * (skew_mult_max - 1)   # ∈ [1, skew_mult_max]
```

Defaults: `skew_cap = 0.002` (20 bps of mid), `skew_mult_max = 1.5`,
`κ_h11 = 0.0012` (Phase C frozen neighborhood; see `TUNING_REPORT.md`).

Bid/ask offsets from mid (research/sim helper):

```
half = 0.5 * spread
bid = fv - half + skew * mid
ask = fv + half + skew * mid
```

---

## 3. Spread

```
spread = s0 * spread_mult
spread_mult = clip(m_conf, spread_mult_min, spread_mult_max)
```

`s0` is baseline width as a fraction of mid (default `8e-4` = 8 bps full spread).

| Factor | Survivor | Rule |
|--------|----------|------|
| `m_conf` | H1B.1 / FV | `clip(1 + conf_widen * (1 - fv_confidence), 1, conf_widen_max)` — low confidence widens. |

H3 / H10 / DEPTH width factors are **inactive** in v1.1.0 (treated as `1.0`).
Defaults retained on `StrategyParams` for ablation-only experiments.

Defaults: `conf_widen = 0.5`, `conf_widen_max = 1.5`,
`spread_mult_min = 0.5`, `spread_mult_max = 3.0`.

---

## 4. Inventory / unwind

| Zone | Condition on `|inventory|` | Action |
|------|------------------------------|--------|
| Soft | `soft_inv * max_pos ≤ \|inv\| < inv_cross * max_pos` | Amplify inventory skew (`κ_inv` effective × `soft_boost`); raise `inventory_pace_mult` |
| Hard cross | `\|inv\| ≥ inv_cross * max_pos` | Stop passive lean with inventory; **cross** (taker) flatten toward 0 at size `cross_frac * \|inv\|` |
| Cap | `\|inv\| ≥ max_pos` | Reject further inventory-increasing fills; pace → max |

```
inventory_pace_mult = clip(
    1 + pace_k * max(0, |inventory_norm| - soft_inv) / max(1e-12, 1 - soft_inv),
    1,
    pace_max,
)
```

Defaults: `max_pos = 1.0` (unit research notional), `soft_inv = 0.50`,
`inv_cross = 0.85`, `soft_boost = 1.5`, `cross_frac = 0.5`,
`pace_k = 1.0`, `pace_max = 2.5`.

**Kill-switch hooks** (criteria owned by [`SCORECARD.md`](SCORECARD.md)): when
kill latch is set, force `skew = 0`, `spread_mult = spread_mult_max`,
`inventory_pace_mult = pace_max`, and prefer flatten. Strategy code exposes
`apply_kill_latch(...)`; thresholds live in the scorecard, not here.

---

## 5. Quote decision object

Pure function `build_quote_decision(...)` returns:

| Field | Type | Meaning |
|-------|------|---------|
| `spec_version` | `str` | pinned `1.1.0` |
| `fv` | `float64` | fair value |
| `fv_confidence` | `float64` | `[0, 1]` |
| `skew` | `float64` | signed, capped |
| `spread` | `float64` | absolute price width (`spread_mult * s0 * mid`) |
| `bid` / `ask` | `float64` | quote prices |
| `skew_mult` / `skew_side` | INTEGRATION | |
| `spread_mult` | INTEGRATION | |
| `inventory_pace_mult` | INTEGRATION | |
| `cross_unwind` | `float64` | signed taker size (≥0 means buy to cover short); 0 if no hard cross |
| `signal_ids` | `tuple[str, ...]` | survivors that contributed nonzero / active factors |
| `kill_latched` | `bool` | |

---

## 6. Python module map

| Module | Role |
|--------|------|
| `mm_prof.strategy.params` | `SPEC_VERSION`, `StrategyParams` |
| `mm_prof.strategy.fair_value` | `compute_fair_value` |
| `mm_prof.strategy.skew` | `compute_skew`, signal helpers |
| `mm_prof.strategy.spread` | `compute_spread_mult`, `compute_spread` |
| `mm_prof.strategy.inventory` | soft/hard zones, pace, kill latch apply |
| `mm_prof.strategy.decision` | `QuoteDecision`, `build_quote_decision` |

No engine hooks in this package. Phase B `mm_sim` and Phase E shadow bind these
functions and **assert** `decision.spec_version == SPEC_VERSION`.

---

## 7. Versioning

- Bump `spec_version` (semver) when formulas, default κ, survivor→lever map, or
  inventory zone semantics change.
- Parameter **tuning within** existing knobs (Phase C) does not require a bump
  if the formula text is unchanged; record tuned values in run metadata pinned
  to this `spec_version`.
- **1.1.0** = RESULTS v2 remap (active set `H1B.1` + `H11`; demoted κ → 0).
