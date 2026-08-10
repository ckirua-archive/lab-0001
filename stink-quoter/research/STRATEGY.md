# Stink-quoter strategy

**Live multipair** on Kraken spot (systemd `stink-quoter-live.service`) using
research winner **`vol5_lb48_lvn`**. Paper remains available via `--paper`.
Real orders require `--live` + `STINK_LIVE=1` + `STINK_LIVE_ORDERS=1`.

**Interactive diagram:** open the Cursor canvas  
[`stink-quoter-strategy.canvas.tsx`](/home/dev/.cursor/projects/home-dev/canvases/stink-quoter-strategy.canvas.tsx)  
beside chat (DAG pipeline + sizing rules + Q1 metrics).

---

## Flow (mermaid fallback)

```mermaid
flowchart LR
  MD[Market data<br/>trades / OHLC] --> BB[Bar builder<br/>time / tick / vol]
  BB --> FE[Features<br/>rv · sell-flow · dd]
  FE --> G[Gates<br/>vol · flow · session · dd]
  BB --> PR[Profile HVN/LVN<br/>optional]
  G --> PL[Limit placement<br/>fixed % or profile]
  PR --> PL
  PL --> SZ[Sizing<br/>flat or risk]
  SZ --> FX[Fill / exit<br/>touch · trail/HVN · timeout]
  FX --> PN[PnL / equity]
  PN -.->|optional| OL[Online adapt<br/>EWMA depth]
  OL -.-> PL
```

---

## Gates

| Gate | Rule (tuned prior) |
|------|--------------------|
| Vol | `rv60 ≥` in-sample quantile (`rv_quantile=0.50`) |
| Sell-flow | 5m sell share ≥ 0.60 **or** sell vol ratio ≥ 2.0 |
| `min_dd_to_arm` | Spot already ≥ 0.8% below lookback high |
| Session | Optional US hours (14–21 UTC) size multiplier |

## Placement

- **Fixed depth:** `limit = ref_high × (1 − depth)` — tuned: single **2%**.
- **Profile (live default):** volume info bars V=5 (USD-notional-scaled across pairs), lookback **48**, mode **`lvn`** inside 1–3% band. Decision clock remains dense 1m bars.
- **Exit (live default):** `exit_mode=trail` — after +12 bps markout, trail by 6 bps; else market at **15m**. Alternatives: `hvn_tp`, `reclaim_mid`, `scale_hvn`, `soft_hvn` (see RESULTS.md).

## Position sizing (prod path)

Shared function: `stink_quoter.strategy.sizing.compute_size` (sim + paper + live).

| Mode | Behavior |
|------|----------|
| `flat` (research only) | `base_size × size_fraction × session_mult` — often 1 BTC units |
| `risk` (paper / prod) | Bankroll budget → soft scales → hard caps |

**Risk budget (USD per fill):**

```text
budget = min(equity_usd × risk_bps / 1e4, max_loss_usd)
qty0   = budget / (limit_px × stop_frac) × size_fraction × scales
```

`stop_frac` = `stop_loss` if set, else `risk_stop_frac` (default 1%).

Live additionally bumps size up to Kraken `ordermin` / `costmin` when needed;
if that notional exceeds `max_notional` ($40) the pair is **skipped** for the cycle.

**$100 USDC paper / prod defaults** (`paper_params()` / `multipair_paper_params()` / `vol5_lb48_lvn_params()`):

| knob | value | note |
|------|------:|------|
| `equity_usd` | `100` | or env `STINK_EQUITY_USD` / CLI `--equity` |
| `risk_bps` | `100` | ~$1 risk per fill |
| `max_loss_usd` | `2` | hard per-fill risk cap |
| `max_notional` | `40` | well below bankroll |
| `max_base_qty` | `None` (multipair) | BTC-unit cap cleared for alts |
| `max_open_risk` | `50` | ≤ equity |
| `max_positions` | `1` | **global** across pairs |

---

## Live execution

| Item | Behavior |
|------|----------|
| Orders | Post-only (`post`) GTC **buys** at profile/fixed limits |
| Exit | Structured `exit_mode` (default **trail** +12/−6 bps, else 15m); market sell. Day-loss kill unchanged. |
| Quote | Default **USDC** pairs (`XBTUSDC` …); HYPEUSD needs ZUSD |
| Kill | `STINK_KILL=1` → CancelAll + idle |
| Day loss | `STINK_MAX_DAILY_LOSS_USD` (default 15) |
| Open orders | `STINK_MAX_OPEN_ORDERS` (default 7) |

Ops: [README.md](../README.md). Research tables: [RESULTS.md](RESULTS.md).

---

## Key modules

| Path | Role |
|------|------|
| `stink_quoter/strategy/stink.py` | `StinkParams`, `tuned_params()`, `paper_params()` |
| `stink_quoter/strategy/sizing.py` | `compute_size` |
| `stink_quoter/strategy/sim.py` | Dense bars + backtest |
| `stink_quoter/strategy/bars.py` / `profile.py` | Info bars + HVN/LVN |
| `stink_quoter/strategy/exit_logic.py` | Structured exits (trail / HVN TP / reclaim / scale) |
| `stink_quoter/live/engine.py` | Multipair engine + `vol5_lb48_lvn_params` |
| `stink_quoter/live/broker.py` | Kraken order reconcile / exits |
| `stink_quoter/live/kraken_private.py` | Signed REST |
| `stink_quoter/live/runner.py` | CLI + 24/7 loop |
| `research/RESULTS.md` | Experiment tables |
