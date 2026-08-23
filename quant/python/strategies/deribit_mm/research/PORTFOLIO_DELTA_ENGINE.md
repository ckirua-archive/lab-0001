# Portfolio delta engine (soft / hard / hedge / flatten)

Wave-1 behaviour for multi-future BTC MM: **net futures Δ → 0** via inventory
skew + soft hedge-only quoting, with **`max_net_delta` as a hard fuse** that
triggers reduce-only flatten — not a permanent two-sided pause.

## Bands

| Zone | Condition | Quote policy |
|------|-----------|--------------|
| ok | `\|net\| < soft` | Two-sided MM + inventory / portfolio skew |
| soft | `soft ≤ \|net\| < hard` | **Hedge-only** correcting side; cancel opposite on that name; **no** book-wide `cancel_all` |
| hard | `\|net\| ≥ hard` | `reason=max_net_delta`, `flatten_required=True`, cancel resting; runner flattens |

- **Hard** = `DERIBIT_MM_MAX_NET_DELTA_BTC` (default `0.00035`)
- **Soft** = `DERIBIT_MM_SOFT_NET_DELTA_BTC` if set, else
  `hard * DERIBIT_MM_SOFT_NET_DELTA_FRAC` (default **0.6**)

Helpers: `soft_hard_bands` / `soft_band_btc`, `band_mode`, `hedge_side`,
`DeltaState` / `delta_state` / `build_delta_state`, `target_flatten_sizes`
in `deribit_mm/strategy/portfolio.py`.

## Hedge side

```
net long  → hedge_side = "ask"  (prefer shorts / offers)
net short → hedge_side = "bid"  (prefer longs / bids)
flat      → None
```

BTC futures use **Δ ≈ 1** per BTC of `size_currency` (no options β in this wave).
Equal-weight capacity remains `equity / n_inst` in the engine.

## Engine (`compute_quotes`)

- Soft: omit opposite side; `reason=hedge_mode`; `cancel_instrument` only when
  neither side can quote; **never** `cancel_all` on soft breach.
- Hard: `flatten_required` + `cancel_all` + `no_trade` — runner owns closes.
- Portfolio share on local limits (`position + net/n_inst`) so a **flat name**
  still gets correcting-side capacity when the book is skewed (example.py-style).

## Runner flatten

- `DERIBIT_MM_AUTO_FLATTEN=1` (default on); cooldown / timeout / poll via
  `DERIBIT_MM_FLATTEN_*`.
- On hard / `flatten_required`: coalesce cancel, then reduce-only markets from
  `target_flatten_sizes` until `|net| < soft` or timeout; log `flatten …`.
- Clip budgets call `reserve_hedge_side_clips` so the correcting side keeps ≥1
  clip when `|net| > 0`.

## Tests / sim

- Unit: `tests/test_delta_engine_policy.py` (+ portfolio helpers in
  `tests/test_portfolio.py`).
- Notebook: `notebooks/mm_sim_trades.ipynb` — multi-name CH load
  (`clickhouse-driver` + `~/.env` only; **no** ClickHouse MCP), charts
  `portfolio_net_delta` and hedge fills.

## Env knobs

| Env | Role |
|-----|------|
| `DERIBIT_MM_MAX_NET_DELTA_BTC` | Hard fuse |
| `DERIBIT_MM_SOFT_NET_DELTA_BTC` | Absolute soft (optional) |
| `DERIBIT_MM_SOFT_NET_DELTA_FRAC` | Soft as fraction of hard (default 0.6) |
| `DERIBIT_MM_AUTO_FLATTEN` | Enable auto reduce-only flatten (default on) |
| `DERIBIT_MM_FLATTEN_COOLDOWN_S` / `_TIMEOUT_S` / `_POLL_S` | Flatten burst pacing |
| `DERIBIT_MM_PORTFOLIO_SKEW_BPS` | Mid skew from net / soft scale |

Do **not** “fix” a long book by raising `max_net_delta` — use soft hedge +
flatten; keep the hard limit as a fuse.
