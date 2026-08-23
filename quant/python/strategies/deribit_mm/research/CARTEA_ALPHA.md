# Cartea α_t (MO alpha) — AS reservation skew / adverse-side pause

**Date:** 2026-08-20  
**LIVE policy (2026-08-21):** Cartea is prohibited on primary `deribit-mm`.
The former `deploy/live-cartea.conf` caused an unsafe restart-precedence
regression and was removed. `deploy/zzz-live-profile.conf` pins
`MO_ALPHA=0`, `QUOTE_MODEL=join_as`, and γ=0.1 with a fail-closed pre-start
check. Cartea remains on dry-run `deribit-mm-paper-cartea`
(`DISTRIBUTED_STACK.md`).

**Source:** Cartea & Wang (2019) *Market Making with Alpha Signals* ([SSRN 3439440](https://ssrn.com/abstract=3439440)), Focus+Extract in  
`/home/dev/auto-research/papers/MM Papers/Market_Making_with_Alpha_Signals.ipynb`.

---

## Signal

Latent momentum α_t driven by signed market-order (aggressor) arrivals. With Brownian noise off (paper ξ=0), eq. (14) / discrete AR(1):

```text
α_{t+Δ} = e^{-κ Δ} α_t + η⁺ n^{buy}_t − η⁻ n^{sell}_t
```

| Symbol | Meaning |
|--------|---------|
| κ | Mean-reversion speed (1/s); half-life `ln(2)/κ` |
| η⁺, η⁻ | Jump size per buy / sell MO count |
| n^{buy}, n^{sell} | Aggressor counts in Δ (or weighted prints) |

Positive α → higher upward mid-jump intensity → **adverse for resting asks**.

---

## Map → Avellaneda–Stoikov

| Cartea policy (paper heuristic) | Deribit AS hook |
|---------------------------------|-----------------|
| Moderate \|α\|: favour LO on the α side | `skew_bps = clip(scale · α)` → `r' = r + mid · skew_bps · BP` |
| Large \|α\|: drop adverse LO | `no_trade_ask` if α ≥ thresh; `no_trade_bid` if α ≤ −thresh |
| Speculative MO past critical \|α\| | **Not** implemented (maker-only path) |
| Inventory-tilted regions | Left to existing AS `q` / inventory module |

Sign check: buy-aggressor burst → α↑ → **raise** reservation → bids more aggressive / asks less → optionally clear asks.

Code: `lab/quant/python/strategies/deribit_mm/strategy/mo_alpha.py`  
Tests: `tests/test_mo_alpha.py`

---

## Env (all default safe)

| Env | Default | Effect |
|-----|---------|--------|
| `DERIBIT_MM_MO_ALPHA` | `0` | Master switch |
| `DERIBIT_MM_MO_ALPHA_KAPPA` | `1.0` | κ (1/s); ≈0.69 s half-life |
| `DERIBIT_MM_MO_ALPHA_ETA_POS` / `_ETA_NEG` | `1.0` | Shock per buy / sell count |
| `DERIBIT_MM_MO_ALPHA_SKEW_SCALE` | `0.5` | bps of reservation skew per unit α |
| `DERIBIT_MM_MO_ALPHA_MAX_SKEW_BPS` | `8` | Clip \|skew\| |
| `DERIBIT_MM_MO_ALPHA_NO_TRADE_ABS` | `3` | \|α\| for one-side pause |
| `DERIBIT_MM_MO_ALPHA_MIN_EVENTS` | `1` | Min last-bin events for no_trade |

---

## API (engine-facing)

```python
from deribit_mm.strategy.mo_alpha import (
    MoAlphaConfig,
    MoAlphaTracker,
    apply_mo_alpha_reservation,
    evaluate_mo_alpha,
    mo_alpha_enabled,
)

cfg = MoAlphaConfig.from_env()          # enabled=False unless env=1
tr = MoAlphaTracker(cfg)
tr.push_aggressor(ts, side="buy")     # or update_counts(n_buy=…, n_sell=…, ts=…)
d = tr.evaluate(now=ts)
r = apply_mo_alpha_reservation(reservation, mid, d)
# if d.no_trade_ask: clear asks; if d.no_trade_bid: clear bids
```

Batch research: `alpha_path(n_buy, n_sell, kappa=…, eta_pos=…, eta_neg=…, dt_s=…)`.

---

## Wire status

- **Module + unit tests:** done.
- **Engine:** ingests `recent_prints` into `MoAlphaTracker` (trade_id dedupe; count weight).
- **Tape bus:** `deribit_mm.tape` + `deribit-mm-tape.service` publishes public aggressor prints.
- **Paper runner / systemd:** `paper-cartea` sets `MO_ALPHA=1` + `TAPE_URL`.
- **LIVE:** prohibited. The canonical LIVE profile enforces `MO_ALPHA=0`,
  no tape attach, `join_as`, and γ=0.1; startup fails if those values conflict.

Suggested sim gate: markout-adj maker PnL and fill count vs `DERIBIT_MM_MO_ALPHA=0` on the same Binance/Deribit tape used for OB1b / layer-step; require adverse-side pause rate < toxicity double-pause rate when both off-by-default modules are shadow-logged.

## Follow-up: eta/kappa rolling OLS

See [`CARTEA_ETA_KAPPA_OLS.md`](CARTEA_ETA_KAPPA_OLS.md) — fixed defaults vs causal rolling OLS on the same CH holdout as the equity feature ranking. Module `mo_alpha_ols.py` defaults **OFF**; LIVE / paper unchanged by the research script.

