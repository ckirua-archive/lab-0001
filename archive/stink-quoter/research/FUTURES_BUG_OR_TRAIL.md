# Bug or trail? — live futures autopsy

**Date:** 2026-08-11  
**Scope:** all closed PF_ live trades in `logs/futures_trades.jsonl` + live/gateway journals. Research only; **no live param change**.  
**Python:** `/home/dev/.venvs/dev/bin/python`

---

## Verdict

| question | answer |
|----------|--------|
| **Bugged right now?** | **No.** Phantom-clear fix is holding. |
| **What hurt PnL?** | **Rekt on +8/−4 trail chop** (rapid re-arms into adverse fills) + **timeout losers** + **fee drag**. |
| **Any active critical bug?** | **None found** → no restart / no param change. |

**Plain English:** We are not currently leaking inventory or double-stacking. The red ink is mostly normal trail behavior on thin alts (fill → micro MFE → trail stop → signal still armed → immediate re-place → get chopped again), plus a few timeout bleed-outs. One **historical** engine bug (LINK phantom clear) is already fixed and has **not** recurred.

---

## Ledger summary (N=15)

| metric | value |
|--------|------:|
| Closes | **15** |
| **Net PnL** | **−$0.373** |
| Gross PnL | +$0.113 |
| Fee drag (gross−net) | ≈ **−$0.486** |
| Win rate | 6/15 = **40%** |

### By exit reason (resolved via live log when jsonl says `exchange_backfill`)

| reason | n | net | win rate |
|--------|--:|----:|---------:|
| **trail** | 12 | **−0.037** | 5/12 (42%) |
| **timeout** | 3 | **−0.336** | 0/3 |
| other | 0 | — | — |

### By pair

| pair | n | net | notes |
|------|--:|----:|-------|
| PF_TAOUSD | 4 | **−0.394** | 1 timeout blowup + 2 post-fix trail chops |
| PF_ZECUSD | 1 | +0.142 | trail clipped a continuing winner |
| PF_LINKUSD | 4 | −0.054 | trail episode; includes fixed phantom stack |
| PF_ADAUSD | 5 | −0.045 | mixed trail / timeout |
| PF_SOLUSD | 1 | −0.023 | trail saved vs further dump |

---

## Trail clip vs save (1m OHLC forward after exit)

Definition: **saved** = actual trail net better than holding to +N; **clipped** = holding would have been better (killed winner / stopped into bounce).

### @5m (10 trail exits with complete bars; 2 TAO still short-forward)

| | n | Σ actual | Σ CF@5m |
|--|--:|--------:|--------:|
| **saved** | **5** | +0.091 | −0.405 |
| **clipped** | **5** | +0.069 | +0.976 |
| incomplete | 2 | −0.197 | — |

### @30m (10 complete)

| | n | Σ actual | Σ CF@30m | ΣΔ (trail−hold) |
|--|--:|--------:|---------:|----------------:|
| **saved** | **3** | +0.061 | −0.607 | **+0.67** |
| **clipped** | **5** | +0.069 | +0.885 | **−0.82** |
| neutral | 2 | +0.030 | +0.026 | ≈0 |

**Headline:** clip/save counts are ~even at +5m; dollar-wise **clips of winners dominate saves of losers** on the complete-@30m sample (LINK wave-B orphans + early TAO/ZEC winners). Trail is **not** uniformly protective — it both saves dumps and chops winners, as designed for +8/−4.

### Recent episodes

| # | pair | net | fwd read |
|--:|------|----:|----------|
| 10 | LINK short | +0.064 | early spike against → trail **saved** short-term; later continuation mixed |
| 11 | LINK short | −0.137 | re-arm into spike → **chop loss**; later path would have recovered |
| 12–13 | LINK short | +0.019 | **phantom double-stack** (fixed); trail then **clipped** a continuing short winner (~+$0.2–0.3 left on table @5m on stacked size) |
| 14–15 | TAO long | −0.197 | **not a stack** — sequential fill→trail→re-arm→trail under `open_pos=1`; falling-knife + trail stop; @1–2m bounce would have cut loss ~in half |

---

## Bug hunt (since phantom-clear fix)

**Fix landed / service restart:** `stink-quoter-futures-live` active since **2026-08-11 11:51:23 CEST** (grace + miss-gate + inventory union + flat-confirm).

| check | result |
|-------|--------|
| `clearing stale local pos` after restart | **0** (only pre-fix hit: LINK 11:25:51) |
| `FILL oid=-` orphans after restart | **0** (only LINK orphan during bug) |
| Double-stack / `max_pos` violation after restart | **None** — TAO 17:37 kept `open_pos≤1` |
| Wrong side | **None** |
| Fee/PnL anomalies | #13 used `approx_maker_taker` (orphan path); otherwise `exchange_fees` |
| journalctl futures-live / gateway | WS stale reconnects / bar-skip warnings only; **no crash loop, no reconcile exceptions** post-fix |

### LINK phantom clear (historical, fixed)

Documented in `FUTURES_LINK_TRAIL_CASE.md`. Root cause: WS fill registered → lagging empty `open_positions` → stale-clear → re-arm same limit → exchange ~2× size. **Fix holding.**

### TAO “looks like 2 fills” (not a bug)

```
17:37:17 FILL long TAO @197.44
17:37:21 EXIT trail @197.08   (net −0.100)
17:37:28 ENTRY buy TAO @197.44 again   ← signal still armed; exchange flat → flat-confirm cleared
17:37:38 FILL
17:37:53 EXIT trail @197.09   (net −0.098)
```

This is **strategy re-entry after trail**, not phantom inventory. Flat-confirm intentionally drops once exchange confirms flat (blocks only the lag-empty false clear path).

---

## Loss attribution

|loss| on losing closes ≈ **$0.735**.

| bucket | ≈ \|loss\| | share | comment |
|--------|----------:|------:|---------|
| Normal trail losers (ADA trail, LINK L2, TAO×2, …) | ~0.39 | **~53%** | +8/−4 chop / adverse fill |
| Timeout losers | ~0.34 | **~46%** | TAO #3 alone −0.24 |
| Bug orphan (#13) | ~0.005 | **≪1%** | fixed; stack episode net was even +0.019 |

**Fraction of losses explained by normal trail/timeout vs anomalous engine:** **≈99% normal / ≪1% bug.**  
(Bug episode’s *opportunity cost* was mainly **clipped continuation** on oversize — not the tiny orphan realized loss.)

---

## Verdict table (for the timeline)

| claim | status |
|-------|--------|
| Active double-stack / orphan / max_pos bug | **No** |
| Stale-clear firing wrongly post-fix | **No** |
| Weird 3-order / phantom inventory recurring | **No** (LINK was one-shot, fixed) |
| Wrong side / fee accounting systematically broken | **No** |
| Getting rekt on +8/−4 trail (+ re-arms) | **Yes** |
| Timeout also bleeding | **Yes** (−0.34 on 3 trades) |
| Change live params / restart? | **No** — research only |

---

## Artifacts

- `logs/futures_trades.jsonl` (N=15)
- `logs/stink-futures-live.log` / `logs/stink-gateway.log`
- `research/FUTURES_TRAIL_AUTOPSY.md` + `research/out/futures_trail_autopsy.json`
- `research/FUTURES_LINK_TRAIL_CASE.md` (phantom clear postmortem)
- This note: `research/FUTURES_BUG_OR_TRAIL.md`
