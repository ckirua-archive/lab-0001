# Futures forward shadow validation

**Status:** `market_only` collector is the default safe mode while live trading is STOPPED.  
**Hard rule:** shadow never places orders and must not restart `stink-quoter-futures-live`, `stink-quoter-live`, or `stink-quoter-gateway` without explicit user authorization.

## What it does

1. **Synchronized collectors** (shared wall timestamps + receive latency)
   - Binance UM: `@trade` (aggressor flag `m`; `@aggTrade` silent on fstream here), `@bookTicker`, `@depth@100ms` with REST snapshot / update-id L2 reconciliation (not Vision 30s bands)
   - Kraken PF: public ticker + trade WS (same feed as live bars)
   - Basis Binance↔Kraken, clock offset vs Binance `/time`, feed latency histograms
2. **Shadow scorer** — runs the *same* `FuturesLiveEngine.decide()` as live, then scores each hypothetical arm with:
   - **deployed** (current live = entry pack + fee hurdle)
   - **fee_hurdle** (same frozen rule; CF bookkeeping)
   - **um_toxicity** (live `LiveTradeToxicity` + optional L2 band imbalance; observe-only)
   - **fee_tox_mix** / **mix_c** (Option C: tox hard-skip only when fee is half/marginal; shadow-only — toxicity is **not** a live filter)
3. Logs `would_arm` / `size_mult` / `action` / `skip_reason` / predicted edge / toxicity / features to `logs/shadow/`.
4. **full_shadow**: tails `logs/futures_trades.jsonl` for fill counterfactuals (scaled PnL = journal net × model `size_mult`) when futures-live is running.

## Modes

| mode | feeds | private | when |
|------|-------|---------|------|
| `market_only` | Binance UM + Kraken public | none | **default now** (gateway/live stopped) |
| `full_shadow` | + read-only fill/arm journals | journals only; still no sendorder | after user authorizes gateway + futures-live restart |

## How to run

```bash
# one-shot Kraken readiness (no trading, no unit starts)
PYTHONPATH=. /home/dev/.venvs/dev/bin/python -m stink_quoter.futures.shadow.kraken_probe

# foreground market_only
PYTHONPATH=. /home/dev/.venvs/dev/bin/python -m stink_quoter.futures.shadow \
  --mode market_only --poll 3 \
  --log-dir logs/shadow --log-file logs/stink-shadow.log

# systemd (independent of live units)
cp deploy/stink-quoter-shadow.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now stink-quoter-shadow.service
journalctl --user -u stink-quoter-shadow.service -f
```

Kill-switch: `STINK_SHADOW_KILL=1` (process exits; nothing to cancel on exchange).

## Storage / dashboard metrics

```
logs/shadow/
  metrics.json              # arms_scored, skips_by_model, latency, feed_health, concentration
  scores/scores_YYYYMMDD.jsonl
  scores/scores_YYYYMMDD.parquet   # rolled periodically
  market/market_YYYYMMDD.jsonl     # basis + latency snapshots ~30s
  fills/fills_YYYYMMDD.jsonl       # full_shadow counterfactuals
  kraken_probe.json
logs/stink-shadow.log
```

Key metric fields: `arms_scored`, `skips_by_model`, `would_arm_by_model`, `size_action_by_model` / `size_action_rates_by_model` (skip/half/full per model incl. `fee_tox_mix`), `arms_by_pair` (watch XRP/ADA share), `latency.binance_hist`, `feed_health`.

## Readiness gates (Kraken recovery)

Probe only — do **not** start trading units from the probe.

| gate | meaning |
|------|---------|
| `public_rest_ok` | tickers/instruments reachable |
| `public_ws_ok` | PF ticker subscribe works |
| `private_rest_ok` | accounts/openpositions/openorders read-only OK |
| `shadow_safe_to_run_market_only` | public REST+WS OK → start/keep shadow |
| `full_shadow_needs_user_auth_restart` | always true until user authorizes restarts |

## Paper / deploy gates (downstream)

Do **not** paper a fee-hurdle or toxicity cleaner until:

- ≥ **100** scored shadow arms across live10
- Feed health stable (Kraken + Binance WS healthy; L2 synced; latency p95 sane)
- Feature parity checks green (online toxicity vs batch helper)
- Then paper soak aiming for **30–50** fills before any live cleaner promote
- Deploy still requires research dual-gate + explicit user authorization (current research: fee hurdle / UM toxicity = **NO DEPLOY**)

## Enabling `full_shadow` after recovery (user action required)

1. Confirm probe: `kraken_api_recovery=healthy` (`logs/shadow/kraken_probe.json`).
2. **User authorizes** restart of gateway + futures-live (shadow must not do this alone).
3. Start/restart in order: `stink-quoter-gateway` → `stink-quoter-futures-live` (live orders only if latches intentionally set).
4. Switch shadow mode:

```bash
systemctl --user stop stink-quoter-shadow.service
# edit unit ExecStart --mode full_shadow  OR:
/home/dev/.venvs/dev/bin/python -m stink_quoter.futures.shadow --mode full_shadow ...
systemctl --user start stink-quoter-shadow.service
```

5. Verify `logs/shadow/fills/` begins annotating counterfactuals when closed trades appear in `logs/futures_trades.jsonl`.

## Ops notes

- Observe-only re-scores the same resting opportunity each cycle until mids/gates change (no exchange resting order). Treat unique arms by `(pair, side, limit, minute)` when counting toward the 100-arm paper gate.
- Binance L2 sync is best-effort with automatic resync; toxicity scoring uses the trade tape even when a book is momentarily unsynced.
- `STINK_SHADOW_KILL=1` stops the shadow unit only. Live kill switches are separate and unused here.


```
stink_quoter/futures/shadow/
  runner.py           # observe loop
  scorer.py           # deployed / fee_hurdle / um_toxicity / fee_tox_mix
  binance_um_feed.py  # UM combined WS
  l2_book.py          # snapshot + depth diff book
  storage.py          # jsonl + parquet + metrics
  kraken_probe.py     # recovery probe
stink_quoter/futures/fee_tox_mix.py  # Option C compose (shadow)
deploy/stink-quoter-shadow.service
```

## Shadow promote note (2026-08-13)

Option C (`C_tox_skip_if_fee_marginal` → shadow label `fee_tox_mix` / `mix_c`) is wired as a **shadow scorer only**. Live orders still use fee hurdle alone; do not enable toxicity as a live filter. Restart `stink-quoter-shadow` after deploy; leave futures-live/gateway untouched unless required.
