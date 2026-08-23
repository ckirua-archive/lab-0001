# Deribit LIVE width → fill drought

**When:** 2026-08-21 ~01:00 CEST  
**Unit:** `deribit-mm` (LIVE via oe-router). Paper cartea/basis/discrete/toxicity untouched.

> **Superseded for LIVE width:** `DERIBIT_JOIN_AS.md` — LIVE now runs
> `QUOTE_MODEL=join_as` (fee/book half + AS skew only). γ=0.1 + fee-floor clamp
> remain as safety net. Rollback to `QUOTE_MODEL=as` still keeps the clamp.

## Verdict

Quotes were **far behind the book** because AS optimal half-spread used **γ=1.0 × T=7d** vol term (`γ·σ²·T/2`), not the fee floor. Same class as Kraken "10 bps vs fee-floor": competitive maker needs ~2–3 bps half; we were quoting **~15–18 bps** half on BTC-PERPETUAL.

CH `deribit_mm.fills`: **0 rows today**; last meaningful LIVE activity was flatten/taker + size_delta noise (~22:05 UTC prior day), not resting maker fills.

## Before (journal + gateway BBO)

Startup (post oe-router cutover):

```
fees maker_bps=1.50 taker_bps=3.50 buffer_bps=1.00 half_spread_floor_bps=2.50
quote_model=as max_layers=3
AS_GAMMA=1.0 AS_KAPPA=5000 AS_HORIZON_S=604800
```

| instrument | BBO spread | our half vs mid (typical) | behind touch |
|------------|------------|----------------------------|--------------|
| BTC-PERPETUAL | **0.069 bps** (0.5 tick) | bid ~18.3 / ask ~16–17 bps | ~16–18 bps |
| BTC-25SEP26 | 0.34 bps | bid ~18.3 bps | ~18 bps |
| BTC-30OCT26 | ~2.7 bps | bid ~15–16 / ask ~20 bps | ~14–18 bps |
| BTC-25DEC26 | ~3.0 bps | ask ~13 bps | ~12 bps |

Journal proof (sample requote):

```
buy BTC-PERPETUAL amt=10 px=72674.5
sell BTC-PERPETUAL amt=10 px=72927.5
requote BTC-PERPETUAL bids=1 asks=2 mid=72799.75 reason=ok live=True
```

→ half ≈ **17.2 / 17.5 bps** (full quote ~35 bps) while exchange BBO ≈ **0.07 bps**.

AS math at σ≈0.4, γ=1, T=7d: `optimal_half_spread` ≈ **17 bps** (floor only 2.5). Intensity term at κ=5000 is ~2 bps; **vol term dominates**.

Secondary: portfolio side caps often leave names one-sided (`bids=0` / `asks=0`) — reduces two-sided fill chance but was not the primary drought.

## Change (LIVE only)

Drop-in `deribit-mm.service.d/live-as-layers.conf` (+ `deploy/live-as-layers.conf`):

| knob | before | after |
|------|--------|-------|
| `DERIBIT_MM_AS_GAMMA` | **1.0** | **0.1** |
| `DERIBIT_MM_AS_KAPPA` | 5000 | 5000 (unchanged) |
| `DERIBIT_MM_AS_HORIZON_S` | 604800 | 604800 (keep inventory horizon) |
| `DERIBIT_MM_FEE_BUFFER_BPS` | 1.0 | 1.0 (floor **2.5** bps; prior bleed cushion) |
| fuses / equity / layers | — | unchanged |

Expected half at σ≈0.35–0.55: **~3–5 bps** (near floor), reservation skew ~10× milder but still non-zero at T=7d.

Did **not** disable AS; did **not** restart paper units or gateway.

```bash
systemctl --user daemon-reload
systemctl --user restart deribit-mm
```


## After (measured 2026-08-21 01:02 CEST)

Env: `DERIBIT_MM_AS_GAMMA=0.1` confirmed in process environ. Journal:

```
fees maker_bps=1.50 ... buffer_bps=1.00 half_spread_floor_bps=2.50
sell BTC-PERPETUAL amt=10 px=72704.0
sell BTC-PERPETUAL amt=10 px=72711.0
requote BTC-PERPETUAL bids=1 asks=2 mid=72677.75 reason=ok live=True
```

Open orders vs BBO (gateway `bbo`):

| instrument | BBO spread | our half (L1) | behind touch |
|------------|------------|---------------|--------------|
| BTC-PERPETUAL | 0.069 bps | bid **2.10** / ask ~5.1 (L2 ~6.0) | bid **2.1** / ask ~5 |
| BTC-25SEP26 | 1.37 bps | bid **1.71** | ~1.0 |
| BTC-30OCT26 | 2.4 bps | bid **1.2–2.2** / ask 6.3 | bid at/near touch |
| BTC-26MAR27 | 4.7 bps | bid **2.34** | **0** (at touch) |

Perp bid half **18.3 → 2.1 bps**. Paper units left active; AS kept on.

## Fee-floor hard clamp (2026-08-21 ~01:05 CEST)

**Problem after γ=0.1:** `optimal_half_spread` floors δ vs **reservation**, but inventory skew moves `r` off mid. Aggressive side mid-distance punched under maker+buffer (**2.5 bps**): perp bid **~2.1 bps**, SEP bid **~1.7 bps**.

**Fix (code, LIVE path):** `as_halves_fee_floor_clamp` in `inventory.py`, wired in `engine._fill_quotes_as` after AS δ + tox widen, before `build_ladder`. Each side gets its own half so `r ∓ half` stays ≥ fee floor **vs mid**. Floor = existing `min_half_spread_bps` (maker 1.5 + buffer 1.0) / mkt_impact — no new fee. γ remains **0.1**.

| | before clamp (γ=0.1) | after clamp |
|--|----------------------|-------------|
| AS γ | 0.1 | 0.1 (unchanged) |
| fee floor | 2.5 bps | 2.5 bps |
| aggressive half vs mid | **~1.7–2.1 bps** (under floor) | **≥ ~2.5 bps** (tick-rounded OK) |
| passive / wide side | asymmetric, often 5+ bps | still asymmetric, ≥ floor |
| vs old γ=1.0 | — | still ≪ **15–18 bps** |

**LIVE proof** (restart `deribit-mm` only @ 01:07 CEST; γ=0.1 confirmed in proc environ; paper cartea PID unchanged since 00:50):

```
fees ... buffer_bps=1.00 half_spread_floor_bps=2.50
buy  BTC-PERPETUAL px=72761.5  sell px=72821.5  mid=72779.75  → bid 2.51 / ask 5.74 bps
buy  BTC-25SEP26   px=73072.5  sell px=73135.0  mid=73092.5   → bid 2.74 / ask 5.81 bps
sell BTC-PERPETUAL (earlier one-sided) mid=72740.75 px=72759.0 → ask 2.51 bps
```

Tightest quoted half post-clamp: **2.51 bps** (all sides ≥ floor; tick-rounded). Still ≪ old **15–18 bps** at γ=1.0. Pre-clamp under-floor (~2.1 / ~1.7) gone.

## Change 2 — join_as (2026-08-21)

Explicit width model so γ·σ²·T cannot set base half again. See **`DERIBIT_JOIN_AS.md`**.

- `DERIBIT_MM_QUOTE_MODEL=join_as`
- `DERIBIT_MM_BOOK_JOIN_BUFFER_BPS=1.0`
- γ stays **0.1**; clamp stays on

**Rollback:** prefer `DERIBIT_MM_QUOTE_MODEL=as` (fee-floor clamp still on). Or revert `as_halves_fee_floor_clamp` call in `engine._fill_quotes_as`. Do **not** set `DERIBIT_MM_AS_GAMMA=1.0`. Paper soaks untouched.

```bash
systemctl --user restart deribit-mm   # LIVE only
```
