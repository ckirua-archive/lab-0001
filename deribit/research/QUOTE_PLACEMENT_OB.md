# OB-aware quote placement (design memo)

**Date:** 2026-08-20  
**Scope:** Better resting prices for Deribit BTC futures MM than `reservation ± (half_spread + i·layer_step)`.  
**LIVE unchanged** — sim / research only. Do **not** flip `QUOTE_MODEL`, layers, systemd, or SHM schema from this memo.

---

## Status quo (why mid±δ fails)

| Piece | Behavior |
|-------|----------|
| Ladder | `build_ladder`: layer `i` at `r ∓ (δ + i·step_abs)`, `step_abs = r · layer_step_bps · 1e-4` |
| Live knobs | AS reservation, `layers=3`, `layer_step≈1bp`, fee floor ~2.5bp half-spread |
| Pain | On 1-tick books, L2 lands on/next to L1 → “stuck” stack; geometric step ignores queue / depth shape |
| MD hot path | SHM `MdTick` = `{bid, ask, mid}` only — **no sizes, no depth** |
| Gateway | Full `book.*` JSON cached (`MarketCache::upsert_book`); BBO also has `bid_amount`/`ask_amount` via UDS `handle_bbo` — **strategy does not use depth for placement** |
| Prior sim | Wider `layer_step` **failed** adj-PnL gate (weak fill model); Binance blend mid **helped** adj PnL / cut fills; naked POC HVN **not** useful for resting |

Code anchors: `quant/.../deribit_mm/strategy/ladder.py`, `engine.py` (`_quote_as` + `bbo_excluding_own`), `ull/md_shm_ring.hpp`, `deribit_gateway/market_cache.hpp`.

---

## 1. Candidate placement rules (OB)

Keep AS **reservation `r`** and fee-floor **δ_min** as the economic core. Replace geometric offsets with book-relative anchors. All prices tick-rounded; never cross the opposite touch; clamp so maker edge ≥ fee floor vs `r` (or vs local mid — pick one and freeze in the experiment).

### A. Join far touch

- Bid L0 = current best bid (ex-own); ask L0 = best ask (ex-own).
- Use when `far_touch` is already ≥ `δ_min` from `r` on that side; else fall through to fee-floor peg.
- **Pros:** real queue; natural L0. **Cons:** last in queue; adverse when touch is toxic.

### B. Improve 1 tick

- Bid L0 = `min(best_bid + tick, best_ask − tick)`; ask symmetric.
- Only if improve still clears fee floor vs `r`; else join or stand off.
- **Pros:** queue priority on thin books. **Cons:** easy to get picked off; burns edge when spread = 1 tick.

### C. Peg to depth notch (recommended shape for L1+)

- Build cumulative size on each side; pick price of first level where cum size ≥ `notch_usd` (or ≥ `k × our_clip`).
- L0 near touch (A or B); L1/L2 at notch₁ / notch₂ — **guarantees layer separation in price space**, unlike 1bp steps.
- **Pros:** addresses L2-stuck-to-L1; rests where liquidity already sits. **Cons:** needs L2+ book; notches move → more requotes.

### D. Avoid queue ahead (thin-touch filter)

- If best-bid size ≫ our clip (e.g. `touch_sz / clip ≥ Q_max`) **and** next level is within `gap_ticks`, prefer join **next** level (or improve only if touch is tiny).
- Proxy for “don’t sit behind a whale at the same price.”
- **Pros:** cheap without true queue position. **Cons:** heuristic; wrong when whale is fleeting.

### E. Size-weighted microprice (anchor, not ladder)

- `μ = (ask·bid_sz + bid·ask_sz) / (bid_sz+ask_sz)`; optionally blend into reservation: `r' = (1−α_μ)·r + α_μ·μ` (or into fair mid with Binance blend).
- Ladder still OB-pegged; microprice only shifts **where** fee-floor / join decisions sit.
- **Pros:** already coded for Binance in `basis_features.microprice`; Deribit L1 sizes exist on gateway BBO. **Cons:** L1-only; noisy on 100ms books.

**Suggested stack (design target, not live):**

1. Fair / reservation: AS `r` (+ optional Binance blend / Deribit microprice skew).  
2. L0: join far touch **or** improve-1 if touch thin and fee floor OK.  
3. L1+: depth notches (C), with min 1-tick monotone separation.  
4. Overlay (D) when touch queue looks hopeless.  
5. Never place inside fee floor vs `r`.

---

## 2. MD we have vs need

| Signal | Have today | Gap for OB placement |
|--------|------------|----------------------|
| Bid/ask/mid | SHM `MdTick` + runner cache | Enough for join/improve **prices** only |
| L1 sizes | Gateway `Bbo.bid_amount/ask_amount`; UDS `handle_bbo` | **Not** on SHM ring → microprice / thin-touch need UDS poll or SHM schema bump |
| L2+ depth | Gateway `books_` full JSON; UDS `handle_book` | Unused on quote path; 100ms book channel already subscribed |
| Ex-own BBO | `bbo_excluding_own` in engine | Needs bid/ask **level lists**, not SHM mid alone |
| Own resting | Open orders in gateway cache | Needed for ex-own + queue-ahead |
| Binance mid / micro | Sim helpers + CH; LIVE feed not wired | Optional fair-mid; keep OFF live |
| True queue position | None | Do not block on it; use (D) proxy |
| Archival L2 for sim | CH book snapshots (check depth columns per table) | Confirm L2+ in replay tape; if L1-only, synthesize notches from trade clustering **or** dump gateway books to research parquet first |

**Minimal enablement (sim first, no LIVE):**

1. Replay path: pass top-N bids/asks into a pure `place_ob_ladder(...)` (no SHM change).  
2. Optional later: UDS `book` snapshot each quote cycle (paper only) **or** extend `MdTick` with L1 sizes + 2–3 levels — **not** in this experiment.

---

## 3. Recommended next experiment (sim-only)

### Name: **OB-L0 join/improve + notch L1/L2** vs geometric AS ladder

**Freeze (match prior sweeps):** `QUOTE_MODEL=as`, layers=3, equity=0.05, γ=1.0, κ=5000, T=7d, `FILL_SLACK_MODE=fee_floor`, same CH window + 50% holdout as `LAYER_STEP_SWEEP.md`.

**Arms:**

| ID | Placement | Fair mid |
|----|-----------|----------|
| G1 | Baseline geometric `layer_step=1.0` | Deribit mid |
| G1b | Same geometric | Binance blend α=0.5 (prior adj-PnL helper) |
| OB1 | L0 = join far touch; L1/L2 = cum-size notches `{1×, 3×}` clip; fee-floor clamp vs `r` | Deribit mid |
| OB1b | Same OB1 | Blend α=0.5 |
| OB2 | L0 = improve 1 tick if `touch_sz ≤ clip` else join; notches as OB1 | Blend α=0.5 |

**Implementation sketch (sim only):** new helper next to `ladder.py` / research runner; do **not** change live `build_ladder` defaults. Reuse `run_layer_step_binance_mid.py` fill/PnL harness; add book-level inputs where the tape provides them.

**Success criteria (holdout, all must hold for “interesting”):**

1. **Adj PnL:** best OB arm ≥ G1 (and ideally ≥ G1b) on markout-adjusted maker PnL.  
2. **Layer separation:** median `|px_L1 − px_L0| ≥ 1 tick` on ≥95% of quote events (fixes L2-stuck).  
3. **Depth fill share:** L≥1 fill share ≥ G1’s share **or**, if lower, L≥1 mean 5s markout **better** (less adverse) than G1.  
4. **Inventory:** inv_TW ≤ 1.5× G1 (looser than layer-step gate; blend mid inflated TW before).  
5. **Fuse:** hard-fuse rate no worse than G1 + 10% relative.

**Fail →** tune notch multiples / join vs improve; do **not** widen geometric `layer_step` as the fix (already failed under weak fills).  
**Pass →** paper-only discussion; still **no LIVE**.

---

## 4. Explicit non-goals

- No LIVE env / systemd / `MAX_LAYERS` / `QUOTE_MODEL` changes.  
- No SHM schema deploy from this memo.  
- No ClickHouse MCP in the agent path; native research scripts only if re-run.  
- No HVN / naked POC as resting anchors (already rejected).  
- No claim that sim fills model queue priority — treat OB arms as **placement geometry** tests first; markout-adj PnL is the gate, not raw fill count.

---

## One-line recommendation

**OB1b done (FAIL):** sep 100% but adj −1.849 < G1b −1.831. Next: tune notch multiples / try OB2 improve-L0 — **do not flip LIVE**. See `OB1b_RESULTS.md`.
