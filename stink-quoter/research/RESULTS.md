# Stink-quoter — live path, online learning, timeframe results

**Live 24/7** is enabled via systemd user unit `stink-quoter-live.service`
(profile multipair `vol5_lb48_lvn`, $100 risk, global max1). Paper remains
available with `--paper`. Ops: [README.md](README.md).

**Pair / window (research):** XBTUSD, 2026-01-01 → 2026-04-01 (local `2026Q1` trades)  
**Fixed prior:** `tuned_params()` — single **2%** depth, **15m** exit, vol gate (rv q50), sell-flow, `min_dd_to_arm=0.8%`  
**Fill model (research):** bar low ≤ limit → fill at limit (**no L2 / queue** — optimistic)

**Strategy diagram:** [STRATEGY.md](STRATEGY.md) (mermaid) · Cursor canvas  
[`stink-quoter-strategy.canvas.tsx`](/home/dev/.cursor/projects/home-dev/canvases/stink-quoter-strategy.canvas.tsx)

---

## 24/7 live ops

```bash
systemctl --user enable --now stink-quoter-live.service
systemctl --user status stink-quoter-live.service
journalctl --user -u stink-quoter-live.service -f
# file log:
tail -f /home/dev/dev/lab/stink-quoter/logs/stink-live.log
systemctl --user stop stink-quoter-live.service
```

**Mode:** LIVE — post-only GTC buys + market-sell exits.  
**Config:** `--profile vol5_lb48_lvn --quote USDC --equity 100`, trail **+8/−4**, pairs
`XBTUSDC,ETHUSDC,SOLUSDC,XRPUSDC,ADAUSDC,LINKUSDC,XDGUSDC,BCHUSDC,AVAXUSDC`
(**HYPE forever off spot** — held outside bot). See [SPOT_EXPAND_TRAIL.md](SPOT_EXPAND_TRAIL.md).  
**Credentials:** `KRAKEN_SPOT_*` from `~/.env`.  
**Safety:** `STINK_KILL=1`, `STINK_MAX_DAILY_LOSS_USD=15`, `STINK_MAX_OPEN_ORDERS=10`.

Ordermin check (@ ~current mids): graduated USDC pairs clear `$40` max_notional
(min notional ~$1.7–$5.4). No min-size blocker for $100 / $40 caps.

**Live graduated 2026-08-08:** prior-6 + XDG/BCH/AVAX (only research add-ons with online USDC books). Skipped: TAO/ZEC/SUI/UNI/NEAR (no USDC). Trail 8/4 shared with futures via `vol5_lb48_lvn_params`.

### Paper / manual runner

```bash
cd /home/dev/dev/lab/stink-quoter
/home/dev/.venvs/dev/bin/python -m stink_quoter.live.runner --paper --cycles 3
STINK_LIVE=1 STINK_LIVE_ORDERS=1 /home/dev/.venvs/dev/bin/python -m stink_quoter.live.runner --live --validate-only --cycles 2
```

### Live path (gated)

Real order placement requires **all** of:

1. CLI `--live`
2. Env `STINK_LIVE=1`
3. Env `STINK_LIVE_ORDERS=1`

Uses signed spot REST (`AddOrder` post-only / `CancelOrder` / market exits).
`--validate-only` exercises auth without placing.

### Live hardening

Three production layers shipped on the live path (no CancelAll spam while idle;
idle poll ~45s when unarmed / flat):

1. **Partial fills / portfolio** — `stink_quoter/live/portfolio.py` +
   `logs/stink_live_state.json` inventory; cancel remainder on partial fill.
2. **Kraken REST retries / reconcile** — `kraken_rest.py` + `retry.py`
   (bounded attempts, OpenOrders reconcile).
3. **Quote policy / poll pacing** — `quote_policy.py` + runner/broker hooks
   (`poll_idle≈45s`, `poll_active≈15s`, `poll_holding≈10s`, amend / post-only
   cooldown).

---

## Timeframe / frequency (fixed tuned params)

| bar | fills | win% | net_usd | avg_bps | sharpe-like | maxDD |
|-----|------:|-----:|--------:|--------:|------------:|------:|
| 1m  | 30 | 66.7 | 3826.23 | 17.6 | 0.96 | -3065.18 |
| 5m  | 22 | 68.2 | 5359.82 | 34.1 | 1.66 | -1507.96 |
| 15m | 18 | 66.7 | 4763.72 | 33.9 | 1.18 | -3524.92 |

**Takeaway:** On this optimistic touch model, **5m is “good enough”** (and currently looks better than 1m: fewer fills, higher avg bps / Sharpe-like, milder DD). Coarser bars reduce live compute ~5–15× vs 1m. Treat the 5m win as a research signal, not proof of executable edge — touch fills get *more* optimistic as bars widen.

Re-run:

```bash
/home/dev/.venvs/dev/bin/python -m stink_quoter.strategy.experiments
```

---

## Online vs fixed (walk-forward)

**Split:** Jan 2026 warm-up / adapt → Feb–Mar OOS (`train_end=2026-02-01`).  
**Adapter:** EWMA of closed-trade bps by (depth arm ∈ {1.8%, 2%, 2.2%, 2.5%}, hour bucket), ε-greedy with prior favoring 2%; gates not loosened.

| slice | fills | win% | net_usd | avg_bps | sharpe-like | maxDD |
|-------|------:|-----:|--------:|--------:|------------:|------:|
| fixed_oos | 26 | 61.5 | 2136.20 | 12.3 | 0.59 | -3065.18 |
| online_oos | 19 | 52.6 | -983.28 | -8.2 | -0.34 | -3387.53 |
| fixed_full | 30 | 66.7 | 3826.23 | 17.6 | 0.96 | -3065.18 |
| online_full | 23 | 60.9 | 706.75 | 2.3 | 0.11 | -3387.53 |

**Takeaway:** Fixed tuned params **beat** the simple online adapter on OOS. Exploration away from 2% (even within deep arms) hurt markouts in Feb/Mar. Prefer fixed prior for paper; keep online as an experiment harness, not a promotion candidate.

---

## HVN / LVN profile placement (tick & volume bars)

**Idea:** Build information bars from local trades, roll a volume profile, and rest buy stinks at **LVN** (thin air below market) or **just below HVN** (support break), still gated by the tuned vol / sell-flow / min-dd rules.

**How it works**
1. **Tick bars** — new bar every `N` trades; **volume bars** — every `V` BTC volume (“salad”).
2. Rolling histogram of typical price × volume over the last `L` info bars (`bin_size=$50` here).
3. **HVN** = strongest local maxima; **LVN** = local minima / thinnest bins between HVNs.
4. Placement modes: `lvn` (nearest LVN in the 1–3% depth band vs `ref_high`) or `below_hvn` (limit just under HVN support, −5 bps).
5. Decision / fill clock remains **1m dense bars** (same optimistic **bar-low ≤ limit** fill as baseline).

**Pair / window:** same Q1 2026 XBTUSD. Baseline = `tuned_params()` fixed **2%** depth.

| label | fills | win% | net_usd | avg_bps | sharpe-like | maxDD |
|-------|------:|-----:|--------:|--------:|------------:|------:|
| baseline_2pct | 30 | 66.7 | 3826.23 | 17.6 | 0.96 | -3065.18 |
| tick200_lb48_below_hvn | 26 | 69.2 | 5484.27 | 29.0 | 2.75 | -1712.26 |
| tick200_lb24_below_hvn | 33 | 63.6 | 4977.91 | 21.7 | 2.30 | -1527.10 |
| vol5_lb48_lvn | 41 | 65.9 | 7206.90 | 24.4 | 2.01 | -1935.20 |
| vol25_lb48_lvn | 53 | 60.4 | 6920.20 | 16.9 | 1.77 | -2942.30 |
| vol5_lb48_below_hvn | 33 | 63.6 | 5999.76 | 25.8 | 1.65 | -1995.16 |
| vol25_lb24_lvn | 53 | 58.5 | 6293.00 | 16.5 | 1.62 | -2579.40 |

**Best (Sharpe-like, fills≥5):** `tick200` + lookback **48** + **below_hvn** — fewer fills than baseline, higher avg bps / Sharpe-like, milder DD.  
**Best net_usd on this grid:** `vol5` + lb **48** + **lvn** (more fills; still optimistic touch model).

**Takeaway:** Coarser info bars (tick200 / vol5–25) + profile anchors beat fixed 2% on this research fill model; `below_hvn` wins on risk-adjusted metrics, `lvn` can print higher raw PnL. Same caveat as all sims — **no L2/queue**.

Re-run:

```bash
/home/dev/.venvs/dev/bin/python -m stink_quoter.strategy.profile_experiments
```

---

## Flat vs risk-scaled sizing (Q1 2026, 1m)

Same `tuned_params()` gates/depth; only `sizing_mode` changes. Risk path (`paper_params` / `risk_scaled_params`): equity **`$100`**, `risk_bps=100` (~$1/fill), `max_loss_usd=$2`, soft vol/depth/inventory/session scales, caps `max_notional=$40`, `max_base_qty=0.0015`, `max_open_risk=$50`. Shared `compute_size` in sim + paper. Env: `STINK_EQUITY_USD` / CLI `--equity`.

| label | fills | win% | net_usd | maxDD | avg_risk | avg_sz | avg_notional | avg_bps |
|-------|------:|-----:|--------:|------:|---------:|-------:|-------------:|--------:|
| flat_1btc | 30 | 66.7 | 3826.23 | -3065.18 | 691.28 | 1.000000 | 69127.95 | 17.6 |
| risk_$100 | 30 | 66.7 | 1.89 | -1.58 | 0.36 | 0.000527 | 36.13 | 17.6 |

**Takeaway:** Fill count / win% / bps unchanged (sizing is post-gate). Risk mode sizes to **~0.0005 BTC / ~$36 notional / ~$0.36 risk** on a $100 bankroll — viable paper sizing, not 1 BTC research units. Still optimistic fills; **paper first, live gated**.

Re-run:

```bash
/home/dev/.venvs/dev/bin/python -m stink_quoter.strategy.sizing_experiments
```

Sizing rules: [STRATEGY.md](STRATEGY.md).

---

## Multipair ($100 shared, Q1 2026)

**Goal:** more fills via **pairs**, not shallower depth. Same tuned gates (2% / 15m / vol + sell-flow) + risk sizing.

**Pairs loaded:** XBTUSD, ETHUSD, SOLUSD, XRPUSD, **HYPEUSD**, ADAUSD, LINKUSD  
**HYPE:** present in local `2026Q1` zip as `HYPEUSD.csv`; history starts **2026-01-28** (not full Jan 1). Alias: `HYPE` → `HYPEUSD`.

**Capital assumption (preferred):** equity **$100** risk sizing per fill, **`max_positions=1` global** across pairs (one open lot total). `max_base_qty` cleared (BTC-unit cap); `max_notional=$40` / risk caps kept.

**Also reported:** independent $100/pair (overstates capital ×N); equal-risk `$100/N` with concurrent fills allowed.

### Fixed 2% depth — independent + combined

| label | fills | win% | net_usd | avg_bps | maxDD | avg_not |
|-------|------:|-----:|--------:|--------:|------:|--------:|
| XBTUSD | 30 | 66.7 | 1.89 | 17.6 | -1.58 | 36.13 |
| ETHUSD | 77 | 55.8 | 0.34 | -0.1 | -3.54 | 37.13 |
| SOLUSD | 82 | 56.1 | -1.38 | -6.2 | -8.26 | 37.33 |
| XRPUSD | 65 | 47.7 | -2.50 | -11.6 | -5.75 | 36.95 |
| HYPEUSD | 168 | 51.8 | -0.38 | -0.3 | -5.48 | 38.28 |
| ADAUSD | 56 | 48.2 | -7.34 | -35.9 | -10.11 | 38.04 |
| LINKUSD | 53 | 58.5 | -0.36 | -3.0 | -5.44 | 37.31 |
| **COMBINED_global1** | **264** | **51.9** | **-10.26** | **-10.5** | **-15.18** | 37.78 |
| COMBINED_eqrisk ($100/N) | 531 | 53.7 | -1.39 | -5.6 | -4.16 | 5.33 |
| BTC_only (same params) | 30 | 66.7 | **1.89** | 17.6 | -1.58 | 36.13 |

Global1 attribution (slots stolen by noisier pairs): HYPE 137 fills / −$8.00; ADA 14 / −$3.01; BTC only 6 fills / +$1.06 under shared inventory.

### Profile placement — multipair (scaled bins / vol thresholds)

| config | scope | fills | win% | net_usd | avg_bps | maxDD |
|--------|-------|------:|-----:|--------:|--------:|------:|
| tick200_lb48_below_hvn | COMBINED_global1 | 194 | 58.2 | **7.33** | 10.7 | -2.56 |
| vol5_lb48_lvn (USD-scaled V) | COMBINED_global1 | 291 | 61.5 | **14.82** | 13.8 | -4.51 |
| tick200 … | HYPEUSD alone | 27 | — | 3.35 | 35.8 | — |
| vol5 … | HYPEUSD alone | 29 | — | 2.16 | 23.3 | — |

(Per-pair profile rows in `out/multipair_experiments_out.json`.)

**Takeaway:** Fixed **2% multipair is not worth it** on $100 vs BTC-only ~$1.89 — alts (esp. HYPE dump frequency) consume the single inventory slot and drag PnL to **−$10**. **Profile multipair** (same global max1) flips the story: more fills **and** better net (~$7–$15) on this optimistic touch model. Deeper validation (attribution, ablations, WF, fees, stricter fills) is in **Profile multipair deep dive** below — `vol5_lb48_lvn` remains the research promote candidate.

Re-run:

```bash
/home/dev/.venvs/dev/bin/python -m stink_quoter.strategy.multipair_experiments
```

---

## Profile multipair deep dive

Deeper checks on the two profile winners under **$100 shared + global max_positions=1**. Artifact: `out/profile_multipair_deep_out.json`.

```bash
/home/dev/.venvs/dev/bin/python -m stink_quoter.strategy.profile_multipair_deep
```

**Fill models:** `bar_low` (default optimistic); `sell_aggression` = bar-low **and** sell_vol > buy_vol; `close_le_limit` = close ≤ limit (stricter “ended through”). Fees charged both sides via `fee_bps` (2 ≈ ~4 bps round-trip haircut on notional).

### 1) PnL by pair (global max1)

| config | pair | fills | win% | net_usd | avg_bps |
|--------|------|------:|-----:|--------:|--------:|
| tick200_lb48_below_hvn | XBTUSD | 22 | 68.2 | **+2.21** | 29.6 |
| | HYPEUSD | 23 | 56.5 | **+2.08** | 24.6 |
| | SOLUSD | 38 | 57.9 | **+1.98** | 17.7 |
| | ADAUSD | 16 | 68.8 | +1.45 | 22.2 |
| | LINKUSD | 16 | 56.2 | +0.94 | 14.8 |
| | XRPUSD | 37 | 59.5 | +0.93 | 5.3 |
| | ETHUSD | 42 | 50.0 | **−2.26** | −14.1 |
| | **COMBINED** | **194** | **58.2** | **+7.33** | 10.7 |
| vol5_lb48_lvn | SOLUSD | 86 | 60.5 | **+5.83** | 19.8 |
| | XBTUSD | 26 | 76.9 | **+4.17** | 44.1 |
| | ETHUSD | 85 | 63.5 | **+2.16** | 5.5 |
| | HYPEUSD | 24 | 45.8 | **+1.47** | 21.0 |
| | ADAUSD | 8 | 62.5 | +0.57 | 14.9 |
| | LINKUSD | 3 | 100 | +0.37 | 31.1 |
| | XRPUSD | 59 | 57.6 | +0.25 | −0.4 |
| | **COMBINED** | **291** | **61.5** | **+14.82** | 13.8 |

**HYPE:** helps under profile+global1 (unlike fixed-2% where it stole slots and dragged). Tick config: +$2.08 / 23 fills; vol config: +$1.47 / 24 fills (win% only 45.8% but positive USD). **ETH** is the only clear drag on `below_hvn` (−$2.26); on `vol5_lvn` ETH flips positive.

### 2) Ablations (pair sets)

| config | all7 | btc_only | no_HYPE | no ADA/LINK | majors4 |
|--------|-----:|---------:|--------:|------------:|--------:|
| tick200_lb48_below_hvn | +7.33 / 194f | +2.51 / 26f | +5.40 / 174f | +5.02 / 167f | +3.48 / 145f |
| vol5_lb48_lvn | **+14.82 / 291f** | +3.48 / 41f | +13.30 / 273f | +13.48 / 282f | +11.96 / 264f |

HYPE effect (all7 − no_HYPE): **+$1.93** (tick) / **+$1.52** (vol) → helping. Dropping ADA/LINK costs little on vol (~$1.3). Multipair still >> BTC-only profile on net and fills.

### 3) Walk-forward (causal profile; slice fills by fill_ts)

| config | full Q1 | Jan (IS) | Feb–Mar OOS | Feb | Mar |
|--------|--------:|---------:|------------:|----:|----:|
| tick200_lb48_below_hvn | +7.33 / 194f | +0.86 / 40f | **+6.47 / 154f** | +3.57 | +2.89 |
| vol5_lb48_lvn | +14.82 / 291f | +3.09 / 59f | **+11.73 / 232f** | +3.86 | +7.87 |

OOS carries most of the PnL (not a Jan-only mirage). Mar is strong on vol; Feb weaker but still green. Same-season OOS only — not a new regime test.

### 4) Sensitivity (16-point neighborhood, all7 global1)

All 16 configs: **net > 0 and sharpe-like > 0.5** (100% on this grid).

| neighborhood | stable? | notes |
|--------------|---------|-------|
| tick N ∈ {100,200,400}, lb48, below_hvn | yes | peak at N=200 ($7.33); N=100/400 still +$5–6 |
| tick lb ∈ {24,48,96} | yes | lb24 slightly higher net ($9.11); lb96 softer ($4.92) |
| tick mode lvn vs below_hvn | yes | lvn more fills (333) but lower sharpe (1.17 vs 1.79) |
| tick bin 0.5× / 2× | yes | both ~+$5 (winner bin=1× best in tick family) |
| vol V ∈ {2.5,5,10}, lb48, lvn | yes | V=5 best net ($14.82); V=10 best sharpe (2.79) |
| vol lb ∈ {24,48,96} | yes | lb48 wins net; neighbors +$11–12 |
| vol mode below_hvn | weaker | +$2.99 / sharpe 0.56 — LVN matters for vol bars |
| vol bin 0.5× / 2× | **hot** | bin2× prints **+$24.05** / sharpe 5.08 — treat as post-hoc peak, not pre-registered |

### 5) Stress (fees + fill strictness)

| config | bar_low fee0 | bar_low fee2 | sell_agg fee0 | sell_agg fee2 | close≤limit |
|--------|-------------:|-------------:|--------------:|--------------:|------------:|
| tick200_lb48_below_hvn | +7.33 / 194f | +4.40 / 194f | +5.25 / 132f | +3.25 / 132f | **0 fills** |
| vol5_lb48_lvn | +14.82 / 291f | **+10.43 / 291f** | +10.89 / 204f | **+7.82 / 204f** | **0 fills** |

`close_le_limit` → **zero fills**: deep stinks wick-touch and bounce; requiring the 1m close ≤ limit kills the strategy. Edge (if any) is rebound-after-touch, which the optimistic model assumes you capture. Sell-aggression still profitable after 2 bps fee on vol config.

### 6) Combined recommendation ($100 paper)

| knob | choice |
|------|--------|
| **Config** | `vol5_lb48_lvn` (info bars = volume, base V=5 BTC-notional-scaled; lookback **48**; mode **lvn**; bin scale 1× USD-scaled from BTC $50) |
| **Pairs** | all 7: XBTUSD, ETHUSD, SOLUSD, XRPUSD, HYPEUSD, ADAUSD, LINKUSD |
| **Gates** | tuned: vol rv q50, sell-flow, `min_dd_to_arm=0.8%` |
| **Exit** | **trail** +12/−6 bps, else 15m timeout (see Exit strategies) |
| **Sizing** | `multipair_paper_params`: equity **$100**, risk_bps=100, max_notional=$40, **max_positions=1 global**, `max_base_qty=None` |
| **Expected (research bar_low, fee0)** | ~**291 fills**, net ~**+$14.80**, avg ~14 bps, maxDD ~−$4.50 |
| **Haircut (fee 2 bps)** | same fills, net ~**+$10.40** |
| **Stricter (sell_agg + fee2)** | ~**204 fills**, net ~**+$7.80** |
| **OOS Feb–Mar (bar_low fee0)** | ~**232 fills**, net ~**+$11.70** |

This block is the **promote candidate** now wired into the live runner /
`stink-quoter-live.service` (USDC pairs; HYPE skipped without ZUSD).

**Verdict:** After attribution / ablations / WF / sensitivity / stress, **profile multipair (`vol5_lb48_lvn`, all7, global max1) remains the best $100 path among configs checked** — clearly above BTC-only profile (~+$3.50) and fixed-2% multipair (−$10). **Caveats:** no L2/queue; `close_le_limit` proves fills are wick-dependent; bin2× sensitivity peak is not pre-registered; HYPE series starts 2026-01-28; single Q1 window. Live uses real post-only fills — expect fewer fills than bar_low research.

---

## Exit strategies (vol5_lb48_lvn, Q1 2026, $100)

**Idea:** Replace blind 15m market exits with structure-aware / trail exits. Same placement (`vol5_lb48_lvn`), same gates, risk sizing. Artifact: `out/exit_experiments_out.json`.

```bash
/home/dev/.venvs/dev/bin/python -m stink_quoter.strategy.exit_experiments
```

| variant | rule |
|---------|------|
| `timeout_15m` | baseline: hold 15m → close |
| `hvn_tp_15m` | TP at nearest HVN above fill (5–80 bps band); else 15m |
| `reclaim_mid_15m` | TP at fill + 50%×(ref_high−fill); else 15m |
| `trail_12_6` | after +12 bps, trail 6 bps; else 15m |
| `scale_hvn_50` | 50% at HVN, remainder at 15m |
| `soft_hvn_30m` | HVN TP with 30m timeout |

### BTC-only ($100 risk)

| label | fills | win% | net_usd | avg_bps | hold_m | maxDD |
|-------|------:|-----:|--------:|--------:|-------:|------:|
| timeout_15m | 41 | 65.9 | 3.48 | 24.4 | 15.0 | -0.88 |
| hvn_tp_15m | 47 | 93.6 | 3.17 | 19.7 | 4.7 | -0.68 |
| reclaim_mid_15m | 41 | 73.2 | **3.52** | 24.6 | 10.4 | -0.88 |
| trail_12_6 | 49 | 93.9 | 3.42 | 20.8 | 2.0 | -0.68 |
| scale_hvn_50 | 41 | 68.3 | 3.14 | 22.3 | 15.0 | -0.68 |
| soft_hvn_30m | 47 | 91.5 | 2.62 | 16.5 | 6.8 | -0.99 |

### Multipair global max1 (fee0)

| label | fills | win% | net_usd | avg_bps | hold_m | maxDD | sharpe |
|-------|------:|-----:|--------:|--------:|-------:|------:|-------:|
| timeout_15m | 280 | 60.7 | 12.28 | 12.3 | 15.0 | -4.01 | 2.45 |
| hvn_tp_15m | 323 | 71.5 | 16.06 | 14.0 | 10.6 | -3.22 | 3.16 |
| reclaim_mid_15m | 305 | 67.5 | 17.04 | 15.4 | 11.2 | -3.80 | 3.89 |
| **trail_12_6** | **467** | **92.7** | **35.88** | **21.4** | **2.9** | **-1.57** | **11.92** |
| scale_hvn_50 | 280 | 62.9 | 13.56 | 13.6 | 15.0 | -3.08 | 3.02 |
| soft_hvn_30m | 275 | 72.0 | 13.92 | 14.2 | 20.5 | -3.73 | 2.19 |

### Fee stress (`fee_bps=2`, ~4 bps RT notional haircut, multipair)

| label | fills | net_usd | avg_bps | maxDD |
|-------|------:|--------:|--------:|------:|
| timeout_15m | 280 | 8.05 | 8.3 | -4.18 |
| hvn_tp_15m | 323 | 11.22 | 10.0 | -3.35 |
| reclaim_mid_15m | 305 | 12.46 | 11.4 | -3.88 |
| **trail_12_6** | **467** | **28.94** | **17.4** | **-1.89** |
| scale_hvn_50 | 280 | 9.34 | 9.6 | -3.16 |
| soft_hvn_30m | 275 | 9.77 | 10.2 | -4.12 |

**Recommendation (live):** **`trail_12_6`** — activate after +12 bps, trail 6 bps, 15m hard timeout. Dominates multipair on net / win% / maxDD / fee stress; shorter holds recycle the global max1 slot (fills ↑ 280→467). BTC-only is roughly flat vs timeout (reclaim_mid slightly ahead on BTC alone).

**Runner-up (structure-aware, less churn):** `reclaim_mid_15m` (+$17 fee0 / +$12.5 fee2) or `hvn_tp_15m` if you prefer HVN acceptance targets without trail path-dependence.

**Caveats:** trail uses bar high/low (same optimistic OHLC model as TP); live uses ticker last for trail updates — expect fewer trail hits than research. Entry gates unchanged.

Wired into `vol5_lb48_lvn_params()` → live systemd profile.

---

## Futures research (PF_ / EU) — offline only

Parallel study on Kraken **linear** `PF_*` perps (Spain/EU path; not inverse `PI_*`).
Does **not** place futures orders; spot live service unchanged.

See **[FUTURES_RESULTS.md](FUTURES_RESULTS.md)** for markets, data gaps, and
long / short / both metrics (Q1 2026, same `vol5_lb48_lvn` + trail gates).

Quick takeaway (optimistic touch model, maker 2 / taker 5 bps + funding @1x):
**both** best (~$57 / 1161 fills); **short_only** > **long_only**; funding ≈ $0
at ~3m trail holds; no liq hits at 1–3× with $40 notional. Re-run:
`python -m stink_quoter.futures.experiments`.

---

## Runner smoke (live + paper)

| check | status |
|-------|--------|
| Public seed OHLC + trades (multipair USDC) | OK |
| Defaults `sizing=risk` `equity=100` profile `lvn` | OK |
| `KRAKEN_SPOT_*` Balance + validate AddOrder | OK |
| HYPEUSD without ZUSD | Skipped (expected) |
| Ordermin vs $40 max_notional | All 6 USDC pairs OK |
| `--live` without `STINK_LIVE=1` | Exit code 2 |
| systemd `stink-quoter-live.service` | enabled / running LIVE |
| Real post-only placement | Implemented (`live/broker.py`) |

Tests: `pytest tests/ -q`

---

## Limitations (honest)

- **No historical L2** — sim and paper fills are trade/price-touch or bar-low; overstate fill probability and ignore queue.
- **Paper ≠ live** — latency, partials, maker fees, cancels, post-only rejects, and self-trading differ.
- **Research `tuned_params` stays flat** — `sizing_mode="flat"` / `base_size=1.0` BTC for historical tables; **live / paper use risk sizing** at equity `$100`.
- **Online adapter** is deliberately light (EWMA bandit); it did **not** improve Q1 walk-forward vs fixed.
- **5m “better than 1m”** may partly be fill-model bias on wider bars.
- **Live** posts real orders when gated; day-loss kill is best-effort after exits mark PnL.

---

## Key file paths

| path | role |
|------|------|
| `README.md` | 24/7 ops + safety |
| `research/STRATEGY.md` | Flow diagram (mermaid) + sizing / live rules |
| `stink_quoter/live/runner.py` | CLI multipair paper/live loop |
| `stink_quoter/live/engine.py` | Shared-inventory multipair + profile |
| `stink_quoter/live/broker.py` | Kraken place/cancel/exit |
| `stink_quoter/live/kraken_private.py` | Signed REST |
| `stink_quoter/live/exchange.py` | USDC map + ordermin clamp |
| `stink_quoter/live/market.py` | Kraken public REST + rolling buffer |
| `stink_quoter/live/paper.py` | Legacy single-pair virtual book |
| `stink_quoter/strategy/online.py` | EWMA depth adapter + walk-forward |
| `stink_quoter/strategy/experiments.py` | Timeframe + online tables → `research/out/experiments_out.json` |
| `stink_quoter/strategy/sizing.py` | `compute_size` (flat / risk) |
| `stink_quoter/strategy/sizing_experiments.py` | Flat vs risk → `research/out/sizing_experiments_out.json` |
| `stink_quoter/strategy/bars.py` | Tick / volume info bars |
| `stink_quoter/strategy/profile.py` | Volume profile + HVN/LVN limit picks |
| `stink_quoter/strategy/profile_experiments.py` | Profile grid vs 2% → `research/out/profile_experiments_out.json` |
| `stink_quoter/strategy/multipair.py` | Shared-inventory multipair backtest (`max_positions` global) |
| `stink_quoter/strategy/multipair_experiments.py` | Multipair Q1 tables → `research/out/multipair_experiments_out.json` |
| `stink_quoter/strategy/profile_multipair_deep.py` | Profile multipair deep dive → `research/out/profile_multipair_deep_out.json` |
| `stink_quoter/strategy/exit_logic.py` | Structured exits (trail / HVN / reclaim / scale) |
| `stink_quoter/strategy/exit_experiments.py` | Exit grid → `research/out/exit_experiments_out.json` |
| `stink_quoter/strategy/stink.py` | `tuned_params()` / `paper_params()` / `StinkParams` (+ placement / sizing) |
| `stink_quoter/strategy/sim.py` | Multi-interval dense bars + backtest (`fill_touches` modes) |
| `~/.config/systemd/user/stink-quoter-live.service` | 24/7 live unit |
| `tests/` | Gates, sizing, online, paper, live exchange, timeframe, bars/profile, multipair |
| `research/RESULTS.md` | This summary |
| `research/out/experiments_out.json` | Raw experiment metrics |
| `research/out/profile_experiments_out.json` | HVN/LVN grid metrics |
| `research/out/sizing_experiments_out.json` | Flat vs risk sizing metrics |
| `research/out/multipair_experiments_out.json` | Multipair + HYPE metrics |
| `research/out/profile_multipair_deep_out.json` | Attribution / ablations / WF / sensitivity / stress |
| `research/out/exit_experiments_out.json` | Exit variant comparison (trail / HVN / reclaim) |
| `research/FUTURES_RESULTS.md` | PF_ futures research (long/short/both) — offline only |
| `research/out/futures_experiments_out.json` | Futures experiment metrics |
| `stink_quoter/futures/` | PF_ data + sim (does not touch live spot) |
