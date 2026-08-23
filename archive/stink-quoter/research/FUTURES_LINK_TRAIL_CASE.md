# PF_LINKUSD trail case — 2026-08-11

**Scope:** reconstruct last LINK live episode (trail exits + stacking). Research only; **no live param change**.

**Sources:** `logs/futures_trades.jsonl`, `logs/stink-futures-live.log` (md=ws runner), Kraken trade 1m OHLC.

**Live exit knobs:** trail activate **+8 bps** / trail **−4 bps**, timeout **30m**, `max_pos=1`.

---

## Verdict

1. **Trail killed a continuing short winner on the back half** — after the last trail exit (~09:27Z @ 8.686), LINK kept falling (~+64 bps by +5m, ~+90 bps by ~+12m). Early L1 trail was *not* a pure kill (price spiked against first).
2. **“3 orders” ≠ intentional scale-in.** Journal has **4 closed short legs**. User-facing three ≈ L1 + L2 + wave-2 entry; L4 is leftover inventory from a **double-stack bug**. Accidental oversize/fragmentation under `max_pos=1`.

**Combined realized net: −$0.0536** (gross +$0.074).

---

## Timeline (CEST = UTC+2; times below UTC)

| t (UTC) | event | detail |
|---------|--------|--------|
| 09:21:17 | arm/place | sell limit **8.666** size **4.6**, mid_at_arm 8.5755, depth 0.020 |
| 09:22:15 | **FILL L1** | maker @ **8.666** sz 4.6, oid `a279cc9f…`, ttf 58s |
| 09:22:27 | **EXIT L1 trail** | buy @ **8.646**, net **+$0.0641**, hold 12s |
| 09:22:28 | re-arm | sell 8.666 size **4.4** (immediate; signal still armed) |
| 09:22:51 | **FILL L2** | maker @ 8.666 sz 4.4, oid `a279cd0b…`, ttf 24s |
| 09:23:06 | **EXIT L2 trail** | @ **8.691**, net **−$0.1367**, hold 15s |
| 09:25:01 | arm/place | sell limit **8.697** size **4.0**, mid 8.68 |
| 09:25:51 | **FILL L3a** | maker @ 8.697 sz 4, oid `a279cdf5…` |
| 09:25:51 | **BUG** | `clearing stale local pos PF_LINKUSD (not on exchange)` → engine drops fill → **re-arms same limit** |
| 09:25:51 | place stack | sell 8.697 sz 4, oid `a279ce41…` |
| 09:25:53 | **FILL L3b** | maker @ 8.697 sz 4 (exchange now ~**8** short; engine tracks **1**) |
| 09:26:30 | **EXIT L3 trail** | @ **8.685**, net **+$0.0237** (closes engine’s 4) |
| 09:26:32 | orphan sync | `FILL oid=-` sz 4 @ 8.697 (leftover exchange size) |
| 09:27:02 | **EXIT L4 trail** | @ **8.686**, net **−$0.0047** |

### Per-leg PnL

| leg | side | entry → exit | sz | hold | reason | net |
|----:|------|--------------|---:|-----:|--------|----:|
| 1 | short | 8.666 → 8.646 | 4.6 | 12s | trail | +0.0641 |
| 2 | short | 8.666 → 8.691 | 4.4 | 15s | trail | −0.1367 |
| 3 | short | 8.697 → 8.685 | 4.0 | 38s | trail | +0.0237 |
| 4 | short | 8.697 → 8.686 | 4.0 | 30s | trail | −0.0047 |
| **Σ** | | | **17.0** | | | **−0.0536** |

Wave A (L1+L2): **−$0.0726**. Wave B (L3+L4): **+$0.0190**.

---

## Why 3 / 4 orders?

| hypothesis | evidence |
|------------|----------|
| Intentional scale-in | **No** — `max_positions=1`; `decide()` returns at most one resting entry |
| Partial fills | **No** — each ENTRY_FILL size matches placed size |
| Normal re-arms | **Partly** — after each trail exit, signal still armed → **immediate re-place** (L1→L2, L3→attempt). Churn, not scale-in |
| Bug / oversize | **Yes** — at 09:25:51 WS fill registered, then book poll lagged → **phantom clear** wiped local pos → second entry stacked. Engine `open_pos` stayed 1 while exchange held ~8. L4 is the orphan half |

Smoking gun log line:

```text
11:25:51 FILL ... oid=a279cdf5...
11:25:51 WARNING clearing stale local pos PF_LINKUSD (not on exchange)
11:25:51 ARM/ENTRY ... oid=a279ce41...   # second same-limit short
```

---

## Price after last trail exit (09:27:02Z @ 8.686)

1m trade OHLC closes (short-favorable = down):

| horizon | close | short move vs 8.686 |
|---------|------:|--------------------:|
| +1m | 8.699 | −15 bps (adverse) |
| +5m | 8.631 | **+63 bps** |
| +10m | 8.612 | **+85 bps** |
| ~+12m (last bar 09:39Z) | 8.608 | **+90 bps** |
| +15m / +30m / +60m / +2h | — | **incomplete** at write time |

### Counterfactual $ (approx, same RT fees)

| scenario | approx net | vs actual −0.054 | $ left on table |
|----------|-----------:|-----------------:|----------------:|
| Live trails (actual) | −0.054 | — | — |
| Hold all 4 legs to **+5m after each exit** (indep. sum) | ~+0.17 | — | ~**+$0.22** |
| Hold **wave-B size 8** @8.697 to **8.608** (~+12m) | ~**+0.66** | vs wave-B +0.019 | ~**+$0.64** |
| Timeout-only 30m / looser trail | — | — | **pending** full +30m bars |

Independent sum overstates what `max_pos=1` allows sequentially; the **size-8 wave-B hold** is the right “trail killed the winner” dollar for the stacked episode.

Bar path note: 09:22–09:23 spiked **up** to 8.713 (hurts shorts) — L1 trail clipped a winner that would have given back; L2 re-arm bought that spike. Continuation lower starts mainly after ~09:29.

---

## Plain answers

| question | answer |
|----------|--------|
| Trail killed a winner here? | **Yes on the back half** (post-09:27 continuation lower). **Mixed early** (L1 trail helped vs spike; L2 re-arm lost). |
| 3-order entry correct? | **No** — not intentional scale-in. Rapid re-arms + **phantom-clear double-stack** → accidental fragmentation / oversize. |
| Combined PnL | **−$0.0536** |
| $ left on table | **~$0.2** at +5m (all-leg CF); **~$0.65** if stacked wave-B held ~12m; 30m/2h still open |

---

## Optional notebook table

```text
leg | entry_ts_utc | entry | exit | sz | net | note
1   | 09:22:15     | 8.666 | 8.646 | 4.6 | +0.064 | trail ok vs spike
2   | 09:22:51     | 8.666 | 8.691 | 4.4 | -0.137 | instant re-arm
3   | 09:25:53     | 8.697 | 8.685 | 4.0 | +0.024 | stack half
4   | 09:26:32     | 8.697 | 8.686 | 4.0 | -0.005 | orphan from stack
```

**Artifacts:** this note; OHLC via `fetch_ohlc('PF_LINKUSD', ...)`; related `FUTURES_TRAIL_AUTOPSY.md` rows #10–13 (forward was incomplete at autopsy time).

---

## FIX (2026-08-11) — phantom clear / double-stack

**Root cause:** `stink_quoter/futures/live_broker.py` `detect_fills()` cleared a just-registered local position when the exchange `open_positions` snapshot lagged empty (`clearing stale local pos … not on exchange`), then `reconcile_entries` re-armed the same limit under `max_pos=1` against an empty local book.

**Change:**
- Grace + consecutive-miss gate before stale-clear (`pos_confirm_grace_s`, `stale_clear_miss_cycles`).
- Inventory / place path uses conservative union of **local + exchange** occupancy; post-exit **flat-confirm** blocks immediate re-arm until exchange is flat.
- Regression: `tests/test_futures_pos_reconcile.py`.

Strategy knobs (trail/depth/timeout) unchanged.
