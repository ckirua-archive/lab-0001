# TV OFIF MTF — trades + book (not candle flow)

Generated: `2026-08-19T10:50:00.334624+00:00` · elapsed 150.4s

## Answer: candles vs trades/book

**Prior bench (`tv_research_bench.py`) used candles / spot-flow EMA — not OFIF.**
It resampled PF 1m `buy_vol`/`sell_vol` into 15m+60m taker-buy EMA gates.

**tv_research OFIF itself is also OHLC-gap geometry**, not L2:
- Cite: `tv_research/indicators/_ofif.pyx::compute_ofif_arrays`
- Notebook: Turk Shariq 3-bar FVG magnets on Binance USDM **1m klines**
- `flow_vol.py` uses kline `taker_buy_ratio`; tick/book is Phase 4 only

**This bench:** magnets from **UM aggTrades** (via 300-tick bars → 1m/15m/60m
trade time bars) + OFIF port on those bars + stacked tape-imbalance nodes +
Vision **bookDepth** weighted imbalance → implied `fill_p` → skip/half/full.
MTF is on the **imbalance / magnet series**, not resampled candle flow EMA.

## Liquidations

**Direct answer:** **CM = YES** (public Vision historically through ~2024-10-14); **UM = NO** (404 everywhere probed). Neither is usable for this dual-pass window (2026-01-01→04-01).

| market | dataset | mercat S3 | public Vision | usable 2026-01→04 |
|--------|---------|-----------|---------------|-------------------|
| **UM** | `liquidationSnapshot` | **no** (0 objects) | **no** (404 on sampled days 2024+2026) | **no** |
| **UM** | `forceOrder` | no | no (404) | no |
| **CM** | `liquidationSnapshot` | **no** (0 objects) | **yes historically** (~2024-01 → 2024-10-14) | **no** — 404 for 2025–2026 |
| **CM** | `forceOrder` | no | no (404) | no |

Example present file (historical): `BTCUSD_PERP-liquidationSnapshot-2024-01-15.zip` (206 rows). Example missing (this window): `…/2026-01-15.zip` → HTTP 404 (UM and CM).

### CM details (yes historically)

- Path: `https://data.binance.vision/data/futures/cm/daily/liquidationSnapshot/{SYM}/{SYM}-liquidationSnapshot-YYYY-MM-DD.zip`
- Symbols OK on 2024-01-15: `BTCUSD_PERP, ETHUSD_PERP, SOLUSD_PERP, XRPUSD_PERP, ADAUSD_PERP, LINKUSD_PERP, BNBUSD_PERP`
- BTC coverage: `{"2024_H1": "available (sampled weekly OK)", "last_observed": "2024-10-14", "2025": "404", "2026_train_holdout": "404 \u2014 cannot join stink arms for this bench window"}`
- Schema: `time, side, order_type, time_in_force, original_quantity, price, average_price, order_status, last_fill_quantity, accumulated_fill_quantity`
- Join: `BTCUSD_PERP`↔`PF_XBTUSD` etc. via `PF_TO_CM_PERP` — **blocked for this window**

### UM details (no)

- Warehouse daily datasets present: `aggTrades`, `bookDepth`, `klines`, `trades` only
- Public Vision `futures/um/daily/liquidationSnapshot/{SYM}/…zip` → 404 in all probes

### Accel / reversal proxy in this bench

Because CM/UM liq archives do not cover train/holdout, the bench uses
**tickbar volume intensity** (aggTrade burst) as an acceleration proxy:
with-us burst raises `fill_p`; optional toxic-burst skip when intensity is high
and magnet is against the quote. This is **not** a liquidation cascade.

**Cheapest ingest:** 1) Mirror CM daily liquidationSnapshot while Vision still hosts historical 2024 files into mercat-binance-vision/data/futures/cm/daily/liquidationSnapshot/. 2) For live/2026+: collect Binance UM !forceOrder@arr WebSocket into ClickHouse (ms events) — Vision UM liquidationSnapshot is not published. 3) Optional: Binance UM metrics (OI) monthly from data.binance.vision — not in mercat.

## Evaluation

- **Train:** 2026-01-01 → 2026-02-15
- **Holdout:** 2026-02-15 → 2026-04-01
- **Fill profiles:** calibrated, live_like
- **Symbols:** PF_XBTUSD, PF_ETHUSD, PF_SOLUSD, PF_XRPUSD, PF_ADAUSD, PF_LINKUSD, PF_ZECUSD, PF_TAOUSD, PF_SUIUSD, PF_HYPEUSD
- **Baseline:** live entry pack + trail +8/−4

Baseline holdout: cal `40.59 / -1.69`, ll `-8.27 / -9.61`

## Results

| label | family | holdout cal | holdout ll | dual | verdict |
|-------|--------|-------------|------------|------|---------|
| `baseline_live_entry_pack` | baseline | 40.59 / -1.69 | -8.27 / -9.61 | — | **BASELINE** |
| `ofif_fillp_strict` | ofif_mtf | 2.72 / -0.37 | 0.46 / -1.06 | N | **SHADOW** |
| `ofif_fillp_loose` | ofif_mtf | 3.33 / -0.36 | 0.14 / -1.18 | N | **SHADOW** |
| `ofif_htf_swing_only` | ofif_mtf | 2.33 / -0.20 | 0.34 / -1.10 | N | **SHADOW** |
| `ofif_plus_toxic_burst_skip` | ofif_mtf_accel | 2.39 / -0.37 | 1.08 / -0.57 | N | **SHADOW** |
| `ofif_x_fee_hurdle` | combo | 2.20 / -0.19 | -0.35 / -0.98 | N | **SHADOW** |
| `ofif_scalp_trail_4_2` | ofif_trail | 3.87 / -0.16 | 1.15 / -0.99 | N | **SHADOW** |

## Verdict

**Promotion bar:** dual-pass holdout net+maxDD vs baseline under calibrated AND live_like.
**Best candidate:** `ofif_scalp_trail_4_2` → **SHADOW**

No candidate clears dual-pass. Best holdout cal net=3.87 / -0.16 verdict=SHADOW.

## Run

```bash
cd /home/dev/dev/lab/stink-quoter
PYTHONPATH=. /home/dev/.venvs/dev/bin/python research/tv_ofif_mtf.py
PYTHONPATH=. /home/dev/.venvs/dev/bin/python research/tv_ofif_mtf.py --quick
```

Outputs: `research/out/tv_ofif_mtf.json`, `research/TV_OFIF_MTF.md`.

**NO LIVE PROMOTE** from this bench alone.

