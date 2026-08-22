# Model quoting vs blunt gates (antifarm + fee floor)

**Status:** design + empirical tick bakeoffs (`FAIL` on constant E[MO] and conditional E[MO|x] — blunt wins equity/Sharpe). **No LIVE changes.**
**Context:** BTC fill analysis pushback — antifarm + fee floor are the real fill
throttle; replace them with a quoting / inventory model that knows when *not*
to join, instead of sticky TTL memory and a half-spread floor.

Related: `KRAKEN_ANTIFARM.md`, `KRAKEN_ANTIFARM_INCIDENT.md`,
`KRAKEN_AS_QUOTE_MODEL.md`, `LEAN_CLIP_SURF.md`, `INVENTORY_HYGIENE_SURF.md`,
`KRAKEN_LIQ_REVERSAL.md`, `EARLY_SOFT_LEAN_TICK.md`; Deribit Cartea / trend_fair
mirrors under `deribit/`.

---

## 1. Why the blunt rules exist

### Fee floor (`FEE_BUFFER` → `fee_floor = maker + buffer`)

**What it does today.** Under `join_as`, L0 half-spread is
`max(fee_floor, book½ + join_buffer[, κ intensity])` (`strategy/as_quote.py`,
`engine.py`). LIVE drop-in: maker 2 + buffer 3 → **5.0 half-bps** floor so
tight-book joins never sit inside round-trip maker economics.

**Economic problem it approximates.** Maker edge vs microprice must clear
**fees + adverse selection**. On PF, book half is often ≪ 1 bp; joining BBO
without a floor is fee-negative *even with zero markout*. Buffer is a crude
stand-in for E[markout | fill] when n is tiny (drop-in comment: leave floor;
do not tighten on n≪30).

**What it gets wrong.** Constant half-bps ignore state: quiet tape with
favorable microprice / fade signal can join tighter; toxic OF / post-fill
regime needs *more* than 5. Floor also conflates **width** with **quote
decision** — it forces a price instead of allowing join / behind / skip.

### Antifarm (`ANTIFARM_*` memory + required edge)

**What it does today.** After fills, remember prices (TTL ~900s, multi-fill)
and block opposite-side quotes that fail
`required_edge = max(min_edge, 2·maker + buffer)` (LIVE ≥ 6 bps) plus
`ban_ticks` (`strategy/__init__.py` `AntifarmConfig`, runner final gate).
Born from same-level flip farms: reverse within ~0.5–1.5 bps in seconds, then
longer fee-negative L0 reversals when single-fill overwrite / 60s TTL failed
(`KRAKEN_ANTIFARM_INCIDENT.md`).

**Economic problem it approximates.**

1. **Post-fill adverse selection** — being filled often means informed flow;
   immediate reverse at the same level is toxic round-trip.
2. **Farm / latency loops** — counterparties (or our own rejoin) ping-pong
   maker↔maker inside fee round-trip.
3. **Inventory without edge** — two-sided join after a hit is not inventory
   management; it is optional adverse selection with a fee tax.

**What it gets wrong.** Hard TTL + fixed bps are not calibrated to markout
decay. Memory is price-absolute, not "edge vs predicted toxicity." It throttles
fills *regardless* of whether microprice / OF / liq-reversal say the reverse
is now +EV. It also interacts badly with blunt inventory blanks
(`early_soft` L0 suppress) — another rule approximating the same "don't add."

### Early soft / micro-clip (related blunt inventory)

Blanking add-side L0 at `|net|/soft ≥ early_soft_frac` and fixed lean clips
are **inventory / size** hacks, not edge models. Lean-clip surf showed clip
scale-down first-order, dense geometry second-order, but fee-adj still losing
(`LEAN_CLIP_SURF.md`). Hygiene surf prefers mid-follow + toxic withdraw over
"prefer flat" blanks. These should yield to reservation + optimal clip, not
stack beside antifarm forever.

---

## 2. Model-based replacement (tick sim first)

Three coupled decisions. Inventory enters **reservation / size**, not a hard
early_soft blank. Antifarm becomes **stateful predicted-edge**, not TTL ban.

### A. Quote decision: join / behind / skip

Define maker-perspective predicted edge at candidate price `p` on side `s`:

```
edge_hat_s(p) = sign_s * (fair - p) / mid   # micro / fair
              - maker_fee_bps               # fee
              - MO_hat_s(x)                 # E[adverse markout | features]
```

- **fair / microprice:** existing mid + optional trend_fair / Cartea-style drift
  (`strategy/trend_fair.py`; Deribit MO-α / fair_mid recipes). Sign matches
  inventory skew: positive skew pushes reservation down.
- **fee:** always in the inequality (see §3) — not only as a half-spread clamp.
- **MO_hat:** ensemble of causal signals already in-repo:
  - orderflow toxicity score (`strategy/orderflow_toxicity.py`)
  - inventory toxicity latch features (`strategy/inventory_toxicity.py`) —
    use as *inputs* to MO_hat, not as blank-add binaries
  - liq-reversal fade/cascade regime (`strategy/liq_reversal.py`) —
    fade can *lower* expected adverse MO on the fade side
  - short-horizon AS intensity / depth κ (`as_quote.intensity_half_spread_bps`)

**Policy (L0):**

| Decision | Rule (sketch) |
|----------|----------------|
| **join** | `edge_hat ≥ τ_join` at BBO (± tick) |
| **behind** | `τ_behind ≤ edge_hat < τ_join` → step outside by ticks or pad half until edge clears |
| **skip** | `edge_hat < τ_behind` → no quote that side |

Inventory shifts **fair → reservation** via existing `light_reservation` /
Avellaneda–Cartea-style `q·γ·σ²T` term (`as_quote.py`), optionally +
trend_fair reservation overlay. Soft/hard flatten remain hard risk fuses;
**do not** reintroduce early_soft L0 blank as the primary control.

Thresholds `τ` calibrated on fill-conditional m1/m5 (not signal markout —
see `KRAKEN_LIQ_REVERSAL.md` anti-correlation note).

### B. Size: inventory-optimal clip

Replace fixed micro-clip + antifarm step-back with a **clip surface**:

```
clip(q, edge_hat, κ) = c0 * g(|q|/q_soft) * h(edge_hat)
```

- `g`: shrink add-side size as inventory pressure rises (lean-clip surf:
  lean beat fat baseline; dense near-touch geometry when quoting).
- `h`: size up only when predicted edge clears fee + MO with margin; size
  down / zero when near `τ_behind`.
- Soft hedge / hard flatten stay portfolio-level; outer-first layer thinning
  is optional geometry, not a substitute for `g`.

Sim first: reuse `run_lean_clip_surf_sim.py` / hygiene surf harness with
edge-gated clip instead of env clip constants.

### C. Antifarm → post-fill edge gate (model-driven)

Replace TTL price memory with **fill-conditional suppress state**:

1. On fill at `(s, p, t)`, store side + features `x_t` (not only px).
2. Opposite side may re-join only when
   `edge_hat_opp(p') ≥ τ_rejoin(t)`,
   where `τ_rejoin` tracks the **empirical post-fill markout distribution**
   (e.g. require predicted edge ≥ p50 or p75 of historical adverse MO over
   1s/5s for that side/regime), decaying as features cool — not as a fixed
   60s/900s clock.
3. Multi-fill hazard: keep a bag of recent fills, but each constraint is
   "edge vs that fill's residual toxicity," not "absolute px + 6 bps forever."
4. Immediate cancel of resting unsafe opposite orders stays (incident lesson);
   the *proposal* gate becomes edge-based.

This stays stateful and farm-resistant without constant bans.

---

## 3. Modeling antifarm + fee properly in tick replay

Sims lie when they omit the economics these gates encode, or invent fills.

### Fee in required edge (mandatory)

- Charge maker fee on every paper fill (already in fee-adj equity paths).
- **Quote gate:** candidate must satisfy
  `micro_edge_bps - maker_fee_bps - E[MO] >= τ` — same formula as LIVE intent.
- Do **not** only widen half to `fee_floor` and then score equity; that
  confounds "never joined" with "joined at floor." Report separately:
  join rate, skip rate, behind rate, fee-adj PnL, fill-conditional m1/m5.

### Post-fill opposite suppress calibrated to empirical m1/m5

- From tick tape + paper fills (or logged LIVE fills when available): estimate
  fill-conditional MO_1s / MO_5s distributions by side and optionally OF /
  liq regime.
- Sim antifarm-replacement: after a sim fill, suppress opposite join until
  model edge ≥ calibrated quantile (start: **p50 of adverse m5** on that
  symbol; bakeoff vs p75 and vs legacy 6 bps / 900s TTL).
- Score with the **same** fill-conditional m1/m5 the gate was fit on
  (train/holdout split by time). Signal next-close markout is not the target.

### No sticky-last paper bug

- Paper fills: BBO cross and **new** trade-through prints only.
- Never use sticky `book.last` / ticker last to refill the same join every
  poll (`sim/gateway.py`, `tests/test_paper_fills.py`).
- Sticky resting quotes in research runners must drop filled layers and
  requote on mid-follow; do not leave a phantom join that re-arms from a
  stale last.

### Honest baseline arms

Any bakeoff that claims "remove antifarm/fee floor" must include:

| Arm | Behavior |
|-----|----------|
| `blunt_live` | fee floor + TTL antifarm (current semantics) |
| `fee_in_edge` | no half floor; fee inside `edge_hat`; no antifarm |
| `model_gate` | §2 A+C with calibrated MO |
| `model_gate_size` | + lean/optimal clip (§2 B) |

If `fee_in_edge` explodes fill count with worse m5, the floor was load-bearing —
replace it with model_gate, don't delete economics.

---

## 4. Concrete next build steps (sim only)

### Files to touch (no LIVE / drop-in)

| Path | Work |
|------|------|
| `strategy/edge_gate.py` (**new**) | `predicted_edge_bps`, join/behind/skip, post-fill rejoin state |
| `strategy/as_quote.py` | expose reservation + fee as edge inputs; optional disable half floor under sim flag |
| `strategy/__init__.py` | keep `AntifarmConfig` for blunt arm; add thin wrapper calling edge_gate |
| `strategy/orderflow_toxicity.py`, `inventory_toxicity.py`, `liq_reversal.py`, `trend_fair.py` | feature → MO_hat adapters (shadow scores → bps) |
| `sim/gateway.py` | assert no sticky-last; fee on fills |
| `research/run_model_quoting_bakeoff.py` (**new**) | tick replay bakeoff (§ below) |
| `research/calibrate_postfill_markout.py` (**new**) | empirical m1/m5 quantiles → τ |
| `tests/test_edge_gate.py` (**new**) | unit: fee in edge; rejoin; sticky-last regression stays in `test_paper_fills.py` |
| `research/MODEL_QUOTING_VS_BLUNT_GATES.md` | this note; update verdict after bakeoff |

**Do not touch:** `deploy/live-orders.drop-in.conf`, runner LIVE path defaults,
antifarm state file behavior in production.

### One sim bakeoff plan

1. **Calibrate** on PF_XBTUSD tick window (same family as
   `run_early_soft_lean_tick_sim.py` / 25k trades): fill-conditional m1/m5
   under blunt_live paper policy → τ table.
2. **Arms:** `blunt_live` | `fee_in_edge` | `model_gate` | `model_gate_size`
   (lean clip from surf freeze as size prior).
3. **Primary metrics:** fee-adj equity, fill-conditional m1/m5, max|net|,
   hard events, join/skip rates, same-px reverse rate (farm proxy).
4. **Pass bar (sim):** `model_gate` or `model_gate_size` ≥ blunt on fee-adj
   **and** m5 not worse **and** same-px reverse rate ≤ blunt; else keep blunt
   in sim recipes and iterate MO_hat.
5. **Promote:** paper dual only after PASS; LIVE remains gated by
   `KRAKEN_ANTIFARM_INCIDENT.md` (no restart without operator sign-off).

### Build order (what first)

1. **Edge gate + fee-in-edge** in tick sim (honest economics).
2. **Calibrate post-fill τ** from empirical m1/m5; replace TTL in sim arm only.
3. **Wire OF / tox / liq-reversal / trend_fair** into MO_hat.
4. **Inventory-optimal clip** on top of gate (lean surf priors).
5. Only then consider paper soak — still **not LIVE**.

---

## What we stop trusting

- Fee floor half-bps and antifarm TTL/min_edge as *research* levers for fill
  quality (they remain LIVE safety until model_gate PASSes and incident gate
  lifts).
- Early_soft L0 blank as a substitute for reservation / size.
- Signal markout (liq-reversal next-close) as a fill-quality KPI.
- Any tick sim that omits maker fee in the quote inequality or refills from
  sticky last.
- Lean-clip / hygiene "least-bad fee-adj" rankings as edge proof without a
  model_gate bakeoff that beats blunt on m5 + farm proxy.

## What we trust instead

- Fill-conditional m1/m5 and same-px reverse rate under fee-honest tick replay.
- Predicted edge = fair − fee − E[MO|x] for join/behind/skip.
- Reservation skew for inventory; soft/hard as hard risk only.
- Calibrated post-fill rejoin thresholds over wall-clock memory TTL.

---

## Empirical bakeoff (tick tape)

**FAIL** — edge_gate NOT better on this tape: eq -0.1148->-0.4658, Sharpe -21.5->-424.5

- Script: `research/run_model_quoting_bakeoff.py`
- Artifacts: `research/out/model_quoting_bakeoff_summary.json`, `research/out/MODEL_QUOTING_BAKEOFF.md`
- Tape: `PF_XBTUSD` n=20000 2026-08-21T16:54:36.976000+00:00 → 2026-08-21T18:45:27.313000+00:00
- E[MO] v0: 1.128 bps fill-conditional adverse m5 (calib n=4; OF/tox not wired on prints-only)

| Arm | n_fills | notional | max|net| | m1 | m5 | final eq | Sharpe |
|-----|--------:|---------:|--------:|---:|---:|---------:|-------:|
| `blunt_live` | 13 | 201.03 | 0.0006 | -1.79 | -1.81 | -0.1148 | -21.5 |
| `fee_in_edge` | 185 | 2863.87 | 0.0006 | -1.02 | -1.45 | -0.9654 | -533.2 |
| `model_gate` | 91 | 1408.82 | 0.0006 | -1.01 | -1.46 | -0.4658 | -424.5 |


---

---

---

## Empirical bakeoff — conditional E[MO|x] (tick tape)

**FAIL** — conditional edge_gate NOT better on this tape: eq +0.0427->-0.5088, Sharpe +14.68->-279.67

- Script: `research/run_model_quoting_cond_bakeoff.py`
- Artifacts: `research/out/model_quoting_cond_bakeoff_summary.json`, `research/out/MODEL_QUOTING_COND_BAKEOFF.md`
- Tape: `PF_XBTUSD` n=20000 (Kraken futures public prints)
- Const E[MO]: 0.902 bps (blunt calib n=4)
- Cond E[MO|x]: bucket lookup + ridge on fill-conditional m5; train n=84, buckets=24 (OF/tox/liq/trend features)
- LIVE unchanged.

| Arm | n_fills | notional | max|net| | m1 | m5 | final eq | Sharpe |
|-----|--------:|---------:|--------:|---:|---:|---------:|-------:|
| `blunt_live` | 15 | 231.47 | 0.0008 | -1.80 | -1.58 | +0.0427 | +14.68 |
| `model_gate` | 120 | 1851.54 | 0.0008 | -1.10 | -1.65 | -0.6663 | -469.51 |
| `model_gate_cond` | 60 | 925.84 | 0.0008 | -1.17 | -1.87 | -0.5088 | -279.67 |

Notes: `model_gate_cond` beats constant `model_gate` on equity and Sharpe on this tape, but still loses to blunt on both. Do not loosen LIVE BTC.

