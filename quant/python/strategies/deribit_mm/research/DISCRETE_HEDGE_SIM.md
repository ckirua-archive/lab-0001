# Discrete hedge bands — Sepp/Carr vs thrash-flatten

**Run:** 2026-08-20 21:49 UTC (script `research/run_discrete_hedge_sim.py`).

**LIVE unchanged** — no live systemd / order fuse changes. Paper unit only if verdict PASS. No ClickHouse MCP (native `~/.env` client).

## Verdict

**PASS** — Sepp/Carr+soft-PT cuts hard flattens/fees, keeps max|Δ|≤hard×1.05, and confirms on multi-window — paper soak OK; LIVE fuse unchanged.

### Gate (promote only if all pass)

- Fewer hard flatten events vs thrash: `True` (thrash=10, sepp_hard=2, sepp_soft_pt=15)
- Fee proxy ≤ thrash: `True`
- max|net Δ| ≤ `hard_sepp` × 1.05: `True`
- PnL proxy not worse: `True`
- Holdout / multi-window confirm: `True` (3/3 windows, need≥3)
- Prefer max|Δ| ≤ thrash max|Δ|: `False` (soft preference)

## Retuned knobs (best grid / defaults)

- `soft_pt_sigma` / `hard_sl_sigma` → soft_frac=`0.55`
- `tolerate_frac`=`0.65`
- `band_scale`=`1.0`
- `hard_widen`=`1.75`
- hard `cooldown_s`=`8.0`
- soft-PT=`True` soft_cooldown_s=`15.0`

## Grid search

- Evaluated `1500` combos; `60` passed 4 aggregate gates.
- Axes: `{'hard_widen': [1.25, 1.45, 1.55, 1.65, 1.75], 'soft_frac': [0.5, 0.55, 0.6, 0.65], 'tolerate_frac': [0.35, 0.5, 0.65], 'hard_cooldown_s': [8.0, 12.0, 15.0, 20.0, 30.0], 'soft_pt': [False, True], 'soft_cooldown_s': [8.0, 12.0, 15.0, 20.0]}`
- Best score row: `{'hard_widen': 1.75, 'soft_frac': 0.55, 'tolerate_frac': 0.65, 'hard_cooldown_s': 8.0, 'soft_pt': True, 'soft_cooldown_s': 15.0, 'soft_btc': 0.0006545, 'hard_btc': 0.0011899999999999999, 'tolerate_btc': 0.00042542500000000005, 'n_flatten_events': 2, 'n_soft_events': 15, 'fee_proxy_btc': 1.1464858999999998e-06, 'max_abs_net': 0.0012363089999999999, 'pnl_proxy_btc': -1.1976956596972722e-06, 'pass4': True, 'max_le_thrash': False, 'score': 20.867205100000003}`

## Policies

| policy | soft | hard | tolerate | cd_s | soft_pt | flattens | soft_pt_n | fee_proxy_btc | max\|Δ\| | TW\|Δ\| | pnl_proxy |
|--------|------|------|----------|------|---------|----------|-----------|---------------|---------|-------|-----------|
| `thrash_hard_fuse` | 0.00048 | 0.0008 | 0 | 5.0 | False | 10 | 0 | 3.3785e-06 | 0.0012183 | 0.000138208 | -3.40061e-06 |
| `sepp_carr_bands` | 0.0006545 | 0.00119 | 0.000425425 | 8.0 | True | 2 | 15 | 1.14649e-06 | 0.00123631 | 0.000320061 | -1.1977e-06 |

## Data

- CH: `{'status': 'ok', 'source': 'clickhouse-driver deribit_mm', 'n_snapshots': 367, 'n_fills': 886, 't0': '2026-08-20 18:33:46.929000+00:00', 't1': '2026-08-20 21:49:42.159000+00:00', 'max_abs_net_snap': 0.0008153720000000001, 'median_equity': 0.00095187}`
- AS equity artifact: `ok`
- Module: `discrete_hedge.py` import ok=True (imported deribit_mm.strategy.discrete_hedge)

## Feature importance

- Method: `shap_TreeExplainer` | sklearn=True | SHAP=True (TreeExplainer)
- Top: `[('hedge_urgency', 0.12288375526031663), ('abs_net', 0.10464895558726622), ('hard_breach', 0.09109571961972286), ('soft_pt_intensity', 0.05957818318020594), ('abs_net_over_hard', 0.05708848348646107)]`
- SHAP top: `[('hedge_urgency', 0.12288375526031663), ('abs_net', 0.10464895558726622), ('hard_breach', 0.09109571961972286), ('soft_pt_intensity', 0.05957818318020594), ('abs_net_over_hard', 0.05708848348646107)]`

## Artifacts

- JSON: `research/discrete_hedge_sim_summary.json`
- Summary PNG: `research/discrete_hedge_bands_summary.png`
- Notebook: `notebooks/discrete_hedge_bands.ipynb`
- Paper unit (PASS only): `deploy/deribit-mm-paper-discrete-hedge.service` + `deploy/paper-discrete-hedge.conf`

## Notes

- Thrash = current hard fuse (flatten toward 0, cooldown 5s).
- Sepp/Carr = operational bands on live hard (×1.75 widen + N* adj), tolerate residual, Carr **soft-PT** pull-to-soft, hard flatten to tolerate.
- Absolute Sepp α_S×equity bands are ≪ live fuse at ~1e-3 BTC equity — sim anchors to live hard for a fair thrash comparison.
- Fee proxy = taker_bps × |Δ closed|; PnL proxy = −fees − TW|Δ|·σ²·1e-3.
- Live `deribit-mm` stays `DERIBIT_MM_DISCRETE_HEDGE=0`. Paper unit enables flag + retuned MAX_NET/soft frac (LIVE_ORDERS=0).

## Next experiment (if not PASS)

- Soft-PT target=tolerate vs soft; RV-adaptive widen; joint AS+discrete replay on longer CH windows.
