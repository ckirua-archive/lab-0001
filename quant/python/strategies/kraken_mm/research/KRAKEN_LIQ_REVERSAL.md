# Kraken MM liquidation-cluster reversal

**ETH paper apply (soak):** `kraken-mm-paper-eth` drop-in
`liq-reversal-paper.conf` sets `KRAKEN_MM_LIQ_REVERSAL_APPLY_PAPER=1` + sparse
`q90_episode` + `BINANCE_MD_JSONL_TAIL=1`. Sim runner applies `E_fade_join`
(withdraw other side + 1.5× fade clip). Research-grade — not a LIVE promotion.

**Live XBT:** `kraken-mm.service` drop-in `liq-reversal-shm.conf` tracks SHM
(`KRAKEN_MM_LIQ_REVERSAL=1`, `BINANCE_MD_SHM=1`) with
`KRAKEN_MM_LIQ_REVERSAL_APPLY_LIVE=0`. Overlay does **not** mutate LIVE quotes.
`live-orders.conf` is untouched. Deribit untouched.

**Shadow:** may keep collecting on public UM WSS (`BINANCE_MD_SHM=0`) because
the forceOrder ring is **SPSC** (single consumer). Live owns SHM; paper tails JSONL.

Use Binance UM `!forceOrder@arr` as the leading tape, aggregate notional over
the last `window_s` (default 15s), and treat a one-sided cluster as:

| Regime | Condition | Overlay |
|--------|-----------|---------|
| cascade | armed, rate still near peak | withdraw swept side |
| fade | armed, quiet after last print | keep fade-side join + optional L1 VWAP; pull the other side |
| two_way | both sides ≥ `two_way_frac` of notional | no overlay |

L0 is **not** tightened below the maker fee floor. Kraken public trades with
`type=liquidation` only refine the local magnet; they are too sparse to drive
the regime on their own. CM `forceOrder` is optional (`KRAKEN_MM_LIQ_CM=0`).

## Side convention

UM `S=SELL` / Kraken taker `sell` = longs blown → bids are swept → fade by
**buying** the cluster VWAP. `BUY` is the short squeeze / sell-the-rip case.

`cluster_score = -(buy_notional - sell_notional) / total` in `[-1, 1]`.

## Run (no OE)

```bash
cd /home/dev/dev/lab/quant/python/strategies
KRAKEN_MM_LIVE_ORDERS=0 python3 -m kraken_mm.shadow_liq_reversal \
  --output kraken_mm/research/out/kraken_liq_reversal_shadow.jsonl
```

Optional systemd: `kraken_mm/deploy/kraken-mm-shadow-liq-reversal.service`.

### C++ UM forceOrder feed (MD-only; unit default-off)

```bash
cd /home/dev/dev/lab/quant/cpp/venues/binance/md
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure
BINANCE_MD_JSONL=off timeout 25 ./build/binance-md-cpp
# expected: subscribed !forceOrder@arr; 0 events OK when quiet
# leave unit disabled unless intentionally soaking
```

| Contract | Detail |
|----------|--------|
| SHM | ring `binance_force_order` (schema 10); `kraken_mm.binance_force_order_shm` |
| JSONL | default `research/out/binance_md_force_orders.jsonl`; `BINANCE_MD_JSONL=off` disables |
| Symbols | `BINANCE_MD_SYMBOLS` default `BTCUSDT,ETHUSDT` |
| Shadow JSONL | `BINANCE_MD_JSONL_TAIL=1` tails C++ JSONL (event_id dedupe vs SHM/WSS) |

Full feed docs: [`cpp/venues/binance/md/README.md`](../../../../cpp/venues/binance/md/README.md).

## Knobs

| Env | Default | Meaning |
|-----|---------|---------|
| `KRAKEN_MM_LIQ_WINDOW_S` | 15 | rolling aggregation |
| `KRAKEN_MM_LIQ_MIN_COUNT` | 3 | prints in window |
| `KRAKEN_MM_LIQ_MIN_NOTIONAL_BTC_USD` | 75000 | arm threshold |
| `KRAKEN_MM_LIQ_MIN_NOTIONAL_ETH_USD` | 40000 | arm threshold |
| `KRAKEN_MM_LIQ_TTL_S` | 30 | disarm after last print |
| `KRAKEN_MM_LIQ_EXHAUSTION_RATIO` | 0.55 | intensity vs episode peak |
| `KRAKEN_MM_LIQ_UM_SYMBOLS` | BTCUSDT,ETHUSDT | UM filter |
| `KRAKEN_MM_LIQ_CM` | 0 | also subscribe dstream |
| `KRAKEN_MM_LIQ_REVERSAL` / `LIQ_REVERSAL` | 0 (1 on live/paper units) | track forceOrder (does **not** apply alone) |
| `KRAKEN_MM_LIQ_REVERSAL_APPLY_PAPER` | 0 (1 on paper-eth) | mutate paper/sim quotes (`E_fade_join`) |
| `KRAKEN_MM_LIQ_REVERSAL_APPLY_LIVE` | 0 | mutate LIVE quotes (keep off) |
| `KRAKEN_MM_LIQ_REVERSAL_LOG_ONLY` | 0 | track+log, never mutate |
| `BINANCE_MD_SHM` | 1 on live; 0 on paper-eth | C++ ring (exclusive SPSC) |
| `BINANCE_MD_SHM_LIB` | build path | `libbinance_md_shm.so` |
| `BINANCE_MD_JSONL` | C++ default path | C++ append path (`off` disables) |
| `BINANCE_MD_JSONL_TAIL` | 0 (1 on paper-eth) | runner/shadow tails C++ JSONL |
| `BINANCE_MD_SYMBOLS` | BTCUSDT,ETHUSDT | C++ publish allowlist |
| `KRAKEN_MM_LIQ_QUIET_LOG_S` | 60 | idle journal cadence |

`KRAKEN_MM_LIVE_ORDERS=1` alone never enables apply.

### ETH paper soak

```bash
# C++ feed (optional start; leave unit disabled — do not enable --now permanently)
systemctl --user start binance-md-cpp.service
journalctl --user -u binance-md-cpp -f
# expect: subscribed !forceOrder@arr

# Paper ETH apply (drop-in: deploy/kraken-mm-paper-eth.service.d/liq-reversal-paper.conf)
systemctl --user daemon-reload
systemctl --user restart kraken-mm-paper-eth.service
journalctl --user -u kraken-mm-paper-eth -f | rg 'liq_reversal'
# expect: JSONL tail … apply=1 … quiet und=ETH … / apply symbol=PF_ETHUSD …

# Kill switch (paper apply off; leave MD running or stop it)
systemctl --user stop kraken-mm-paper-eth.service
# or: unset APPLY_PAPER in drop-in → daemon-reload → restart paper-eth
systemctl --user stop binance-md-cpp.service   # optional; unit stays disabled
```

### Live XBT (track only; apply off)

```bash
systemctl --user restart kraken-mm.service
journalctl --user -u kraken-mm -f | rg 'liq_reversal'
# expect: SHM attached … apply=0 … quiet und=XBT (no "liq_reversal apply" lines)
```


## Research path: tick-first (not 1m klines)

**Why klines were temporary:** Binance UM `allForceOrders` REST is retired; only
`!forceOrder@arr` WS remains. With no multi-day forceOrder JSONL cache, the first
equity bake-off used UM **1m klines + candle wick-proxy**. That caused the
markout≠equity mess (next-close vs next-bar OHLC wick-through) and is the wrong
resolution for join_as MM.

**Current research harness:** `research/run_liq_reversal_tick_equity.py`
(default target of `run_liq_reversal_equity.py` unless `--legacy-klines`).

| Piece | Tick path | Old 1m path |
|-------|-----------|-------------|
| Tape | Kraken PF public history (`PF_XBTUSD` / `PF_ETHUSD`) | Binance UM 1m klines |
| Clock | 1s trade OHLC bars | 1m candles |
| Liquidations | UM forceOrder JSONL if non-empty; else Kraken `liquidation` / `partial liquidation`; **tick-window wick-proxy (5s)** if UM sparse | 1m candle wick-proxy |
| Fills | aggressor trade-through of resting quote | next-bar high/low wick-through |
| Markouts | fill-conditional **+1s / +5s / +30s** from subsequent trades | 1m close / open / midbar proxies |

### Inventory (this machine)

| Source | Status |
|--------|--------|
| Kraken PF `/derivatives/api/v3/history` | **used** (primary) |
| ClickHouse `kraken_eu.trades` | FF_* + spot only — **no PF_XBTUSD/PF_ETHUSD** |
| ClickHouse `binance.trades` / forceOrder in `feed_events` | empty / none |
| `research/out/um_force_orders_sample.jsonl` | exists, **0 bytes** (quiet soak) |
| Liquidity-anchors / orderflow shadow JSONL | no replayable PF trade tape for this bake-off |

### Latest tick bake-off (`q90_episode`, ~80k PF trades/symbol)

| Symbol | span | source | fades | E vs A | F vs A | G vs A | H vs A | fill-cond 1s/5s/30s (E) |
|--------|------|--------|-------|--------|--------|--------|--------|-------------------------|
| BTC (PF_XBTUSD) | ~4.9h | kraken_liq(303)+tick_wick(6) | 2 | −$0.01 | −$0.01 | −$0.01 | ≈0 | ≈ +2.7 / +2.3 / +1.9 |
| ETH (PF_ETHUSD) | ~10.3h | kraken_liq(347)+tick_wick(193) | 9 | −$2.33 | +$5.45 | +$8.07 | +$8.99 | ≈ +3.0 / +3.1 / +1.3 |

Honest read: **E_fade_join does not beat A on this short PF window.** ETH H/G beat F here, but that is a ~10h tick sample with tick-wick-proxy — **do not promote G/H** until a multi-day UM forceOrder archive exists. Research prior remains **filter=`q90_episode`, policy=`E_fade_join`**. Absolute equity $ are not 1:1 comparable to the old 7d 1m bake-off.

Kraken PF liquidation prints are **real** but tiny notionals (often <$100–$1k) vs UM-tuned cluster floors — they refine the tape; the signal still needs UM forceOrder or labeled tick-wick-proxy to arm.

### Run (tick-first)

```bash
cd /home/dev/dev/lab/quant/python/strategies
PYTHONPATH=. /home/dev/.venvs/dev/bin/python kraken_mm/research/run_liq_reversal_tick_equity.py \
  --trade-pages 800 --filter q90_episode
# or (forwards to tick harness):
PYTHONPATH=. /home/dev/.venvs/dev/bin/python kraken_mm/research/run_liq_reversal_equity.py \
  --trade-pages 800 --filter q90_episode
# legacy 1m comparison only:
PYTHONPATH=. /home/dev/.venvs/dev/bin/python kraken_mm/research/run_liq_reversal_equity.py \
  --legacy-klines --bars 10080 --filter q90_episode
```

## Why the wick-proxy tape looked too busy

On a 12h UM 1m window the raw overlay armed on **~25% of bars**. That is not a
real liquidation tape:

1. Wick-proxy fires on any 1m wick ≥ 8 bps (3–5 prints/bar) — ordinary noise.
2. Research thresholds are loose vs LIVE defaults (window 45s, TTL 90s, notional $20k/$12k).
3. Evaluate-at-bar+25s is past the last proxy print (~+17s), so `exhaustion_lag_s=8` classifies almost every wick as **fade**.
4. Overlapping 1m wicks were counted as many fades instead of one cascade→fade episode.

Do **not** fix this by tightening L0 below the maker fee floor. Filter the cluster, then overlay.

## Sparse high-variance filter (research / shadow)

Reusable helper: `SparseLiqFilter` in `strategy/liq_reversal.py` (tracker + shadow share it). **Default off.** Causal: baseline samples and range bars with `ts >= asof` are ignored.

Recommended research filter: **`q90_episode`**

| Gate | Rule |
|------|------|
| tail | window notional ≥ p90 of the past 1h of printed windows (warmup 20 samples, fail-closed) |
| one-sided | dominance ≥ 0.72 (two-way clusters dropped) |
| quiet | fade only if last print ≥ 5s old; else keep cascade |
| episode | one cascade→fade cycle per same-side cluster; overlap until `episode_gap_s` quiet |

Optional:

- `q90_episode_wick` — also require cluster VWAP at prior 30m range extreme.
- `q90_cascade_fade` — force cascade→fade (no fade-from-cold); cold fade becomes cascade first.

## Why +8.9 bps markout ≠ equity (the real reason)

Next-close markout and the paper equity sim measure **different things**:

1. **Markout** = signed `(next_close − signal_close)` on fade bars, as if filled at signal close.
2. **Paper fill** = next-bar wick-through at join/stink. Maker only fills if price *revisits* the quote.
3. Strong positive markout usually means price moved *away* from the maker quote → **fill and markout are anti-correlated**.
4. With ~3 fades vs ~450 continuous MM fills on a $15 clip, expected fade edge is ~$0.04 — drowned in baseline equity variance.

BTC `q90_episode` per-fade (24h wick-proxy, 1440 bars):

| ep | time (UTC) | side | mo bps | C fill | D stink | E join | F hold |
|----|------------|------|--------|--------|---------|--------|--------|
| 2 | 08:48 | sell | +7.6 | Y | Y | Y | Y |
| 3 | 14:02 | buy | −1.3 | n | n | Y | Y |
| 4 | 14:22 | sell | +20.3 | n | n | n | n |

The +20.3 bps print never fills under any maker policy. Leave-one-out means: **3.2 / 8.9 / 14.0** bps (min/mean/max) — survives dropping any one episode, but dropping the +20.3 print collapses to ~3 bps. Train half had **zero** BTC fades; all three sit in the holdout half.

## Harvest arms (research paper sim only)

| Policy | Behavior |
|--------|----------|
| A_baseline_join | always mid±3 bps |
| B_cascade_pull | pull swept side on cascade |
| C_fade_onesided | cascade pull + fade-side join (stink if closer) |
| D_fade_stink_only | fade-side **only** at cluster VWAP/stink; 1.5× clip |
| E_fade_join | fade-side **join L0 only** (no stink park); 1.5× clip |
| F_episode_hold | E + hold fade quote for 2 bars after arm |
| G_late_cascade_join | join fade side when cascade is *late* (intensity ≤ peak×frac **or** quiet/age gate); then F-style hold |
| H_cascade_inventory | half-size fade-side join for the whole cascade + F-style hold |

### Fill-conditional markout (vs signal)

**Tick path (current):** paper fills require aggressor trade-through; markouts are
`fill_conditional_markout_{1,5,30}s_bps` from subsequent PF trades. Summary JSON
keeps aliases `open_proxy→1s`, `midbar→5s`, `1m→30s` for notebook compatibility.

**Legacy 1m path:** next-bar close / open / midbar proxies only — do not confuse
with true tick horizons.

### Historical 1m bake-off (deprecated; wick-proxy on candles)

| Symbol | signal fade mo | fill-cond 1m (E) | winner | vs A | F vs A | G vs A | H vs A |
|--------|----------------|------------------|--------|------|--------|--------|--------|
| BTC | +8.9 | ≈ −2.9 | **E_fade_join** | +1.17 | +0.78 | −0.45 | −0.52 |
| ETH | +3.9 | ≈ −3.3 | **E_fade_join** | +5.05 | +4.20 | +0.42 | −0.64 |

Kept only as the prior research result that selected `q90_episode` + `E_fade_join`.
**Do not treat 1m wick-through equity as tick reality** — see tick bake-off above.

## Recommended tuned config (research / shadow only)

| Knob | Value |
|------|-------|
| filter | `q90_episode` (quantile 0.90, dominance 0.72, episode TTL 60s, cooldown 90s) |
| quote policy | **E_fade_join** (research prior; tick re-check does not yet clear a better arm) |
| late-cascade | keep G/H **off** until multi-day UM forceOrder archive clears them |
| LIVE apply | **off** (`KRAKEN_MM_LIQ_REVERSAL_APPLY_LIVE=0`) |
| ETH paper apply | **on** via paper-eth drop-in (`APPLY_PAPER=1`, sparse on) |

### Next shadow soak

```bash
cd /home/dev/dev/lab/quant/python/strategies
KRAKEN_MM_LIVE_ORDERS=0 \
KRAKEN_MM_LIQ_REVERSAL_SHADOW=1 \
KRAKEN_MM_LIQ_SPARSE=1 \
KRAKEN_MM_LIQ_SPARSE_QUANTILE=0.90 \
KRAKEN_MM_LIQ_SPARSE_MIN_DOMINANCE=0.72 \
KRAKEN_MM_LIQ_SPARSE_EPISODE_TTL_S=60 \
KRAKEN_MM_LIQ_SPARSE_COOLDOWN_S=90 \
/home/dev/.venvs/dev/bin/python -m kraken_mm.shadow_liq_reversal \
  --output kraken_mm/research/out/kraken_liq_reversal_shadow.jsonl \
  --duration-s 86400
```

Collect raw UM forceOrder in parallel (file empty after 90s quiet soak — path works when prints arrive):

```bash
/home/dev/.venvs/dev/bin/python kraken_mm/research/collect_um_force_orders.py \
  --seconds 3600 --out kraken_mm/research/out/um_force_orders_sample.jsonl
```

Then re-bake on the tick harness (JSONL used when non-empty):

```bash
PYTHONPATH=. /home/dev/.venvs/dev/bin/python kraken_mm/research/run_liq_reversal_tick_equity.py \
  --trade-pages 800 --filter q90_episode \
  --jsonl kraken_mm/research/out/um_force_orders_sample.jsonl
```

## Sparse knobs (all default-off for LIVE)

| Env | Research default | Meaning |
|-----|------------------|---------|
| `KRAKEN_MM_LIQ_SPARSE` | 0 | enable tail+episode gate |
| `KRAKEN_MM_LIQ_SPARSE_QUANTILE` | 0.90 | keep tail of rolling window notional |
| `KRAKEN_MM_LIQ_SPARSE_Z` | 0 | optional z-score floor (0 = off) |
| `KRAKEN_MM_LIQ_SPARSE_MIN_DOMINANCE` | 0.72 | \|signed\|/total |
| `KRAKEN_MM_LIQ_SPARSE_MIN_QUIET_S` | 5 | extra fade quiet-lag |
| `KRAKEN_MM_LIQ_SPARSE_EPISODE_GAP_S` | 120 | new episode after this silence |
| `KRAKEN_MM_LIQ_SPARSE_EPISODE_TTL_S` | 60 | max overlay duration per episode |
| `KRAKEN_MM_LIQ_SPARSE_COOLDOWN_S` | 90 | reject after fade until cooldown |
| `KRAKEN_MM_LIQ_SPARSE_WICK_BPS` | 0 (rec) / 15 (strict) | rolling-range extreme |
| `KRAKEN_MM_LIQ_SPARSE_REQUIRE_CASCADE` | 0 | cascade before fade (`q90_cascade_fade`) |
| `KRAKEN_MM_LIQ_SPARSE_BASELINE_S` | 3600 | notional baseline lookback |
| `KRAKEN_MM_LIQ_SPARSE_MIN_BASELINE` | 20 | fail-closed warmup |

Regenerate tick bake-off + PNGs:

```bash
cd /home/dev/dev/lab/quant/python/strategies
PYTHONPATH=. /home/dev/.venvs/dev/bin/python kraken_mm/research/run_liq_reversal_tick_equity.py \
  --trade-pages 800 --filter q90_episode
```

Legacy 1m comparison: add `--legacy-klines --bars 10080` to `run_liq_reversal_equity.py`.

**Paper ETH apply wired** (`APPLY_PAPER` + JSONL tail + sparse). Live XBT tracks SHM with `APPLY_LIVE=0`. L0 never pulled inside the fee floor. Shadow uses WSS when live owns SHM. Research equity path is tick-first.

## Notebook

Charts (liquidations + cascade/fade signal + policy equity):

[`notebooks/kraken_liq_reversal_equity.ipynb`](../notebooks/kraken_liq_reversal_equity.ipynb)

Regenerate PNGs with `research/run_liq_reversal_tick_equity.py`.
