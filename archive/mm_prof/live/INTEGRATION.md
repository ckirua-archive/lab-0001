# INTEGRATION (Phase 3 scaffold)

Interface contract between validated volume/profile signals and a quoting engine.
**Scaffold only** — no live publisher, no order placement, no consumption of
`RESULTS.md`. Wire-up is gated on Wave 4 (Agent C1) after a nonempty Phase 2
shortlist.

**Source of truth for field names:** [`PROFILE_DATA_SPEC.md`](PROFILE_DATA_SPEC.md)
(frozen). Timestamps are UTC microseconds (`int64`). Compute stack for hot-path
notes: **NumPy + Numba**; Polars only at Parquet boundaries. No pandas.

---

## Design intent

Profile signals act on three MM levers, not directional bets:

| Lever | Multiplier | Effect when > 1 | Effect when < 1 |
|-------|------------|-----------------|-----------------|
| Quote skew | `skew_mult` | Lean quotes toward the indicated side | Lean opposite / flatten lean |
| Spread width | `spread_mult` | Widen | Tighten |
| Inventory pace | `inventory_pace_mult` | Unwind / flatten faster | Hold inventory longer |

All multipliers are dimensionless and **neutral at `1.0`**. Sign convention for
skew is encoded separately via `skew_side` (see below) so the magnitude stays
positive and engine-agnostic.

---

## `ProfileSignalState`

Published snapshot consumed by quoting logic (paper/shadow or live, later).

| field | type | notes |
|-------|------|-------|
| `symbol` | `str` | e.g. `BTCUSDT` |
| `ts` | `int64` | publish time, us UTC |
| `skew_mult` | `float64` | ≥ 0; `1.0` = no lean |
| `skew_side` | `int8` | `+1` lean bid (favor buying), `-1` lean ask, `0` neutral |
| `spread_mult` | `float64` | ≥ 0; `1.0` = baseline width |
| `inventory_pace_mult` | `float64` | ≥ 0; `1.0` = baseline unwind pace |
| `confidence` | `float64` | `[0, 1]`; soft weight for blending / gating |
| `signal_ids` | `tuple[str, ...]` | Phase 2 shortlist ids that contributed (empty in scaffold) |
| `session_id` | `str \| None` | from `session_metrics.session_id` when attached |
| `ref_poc` | `float64 \| nan` | nearest/active POC reference |
| `ref_vah` | `float64 \| nan` | |
| `ref_val` | `float64 \| nan` | |
| `ref_vwap` | `float64 \| nan` | session or hot-path VWAP |
| `mid` | `float64 \| nan` | last mid used when forming multipliers |

**Composition rule (scaffold):** when multiple validated signals contribute,
multipliers multiply and `skew_side` is the sign of the summed signed leans
(magnitude of the sum maps into `skew_mult`). Exact blend policy is deferred to
C1 once `RESULTS.md` survivors exist.

**Cadence:** recompute / republish when either (a) hot-path VWAP/profile state
updates, or (b) a precomputed session snapshot is swapped in at session
boundaries. Not every trade need republish if multipliers are unchanged within
a small epsilon (implementation detail for C1).

---

## Supporting snapshots

### `SessionProfileSnapshot` (precomputed / slow path)

Cold state derived from Phase 0 tables, pushed into the hot path as a small
immutable blob — **not** recomputed per tick.

Maps primarily to `session_metrics` (+ optional histogram / zones):

| field | source |
|-------|--------|
| `session_id`, `session_name`, `session_start`, `session_end` | `session_metrics` |
| `poc`, `vah`, `val`, `value_area_fraction` | `session_metrics` |
| `vwap`, `vwap_std`, `vwap_upper_1`, `vwap_lower_1` | `session_metrics` |
| `session_delta`, `total_volume` | `session_metrics` |
| `untested_zone_ids` | `untested_zones.zone_id` near price (optional filter) |

Rolling/composite profiles (`profile_histogram` with non-session `profile_id`)
follow the same snapshot shape when Phase 2 promotes them.

### `HotPathVWAPState` (incremental / hot path)

Maintains session-anchored (or rolling) VWAP with O(1) updates per trade:

| field | type | notes |
|-------|------|-------|
| `sum_pq` | `float64` | Σ price × quantity |
| `sum_q` | `float64` | Σ quantity |
| `sum_pq2` | `float64` | Σ quantity × (price − vwap)² accumulator variant, or Welford-style moments |
| `n` | `int64` | trade count in window |
| `vwap` | `float64` | `sum_pq / sum_q` when `sum_q > 0` |
| `vwap_std` | `float64` | volume-weighted σ |
| `last_ts` | `int64` | last applied trade ts |

Numba kernel assumption: `update(price, qty) -> void` mutates in place; no
allocations on the trade path.

### `HotPathProfileState` (incremental histogram)

Sparse price→volume map for the active window (session or rolling). Full VA
expand (`poc`/`vah`/`val`) is **not** required every tick:

- Per trade: accumulate volume at price (Numba dict or sorted parallel arrays).
- Periodic / on-demand: recompute POC→VA expand using the same algorithm as
  Phase 0 (`value_area`, contiguous POC-anchored, lower-price tie-break).
- Publish cadence for VA fields can be coarser than VWAP (e.g. every N trades
  or every M ms) — exact schedule is a C1 tuning knob.

---

## Compute placement

```
┌─────────────────────────────┐     push snapshot      ┌──────────────────────┐
│  Offline / session worker   │ ─────────────────────► │  Quoting process     │
│  (Polars Parquet → NumPy)   │   SessionProfileSnapshot│  hot path            │
│  prior session_metrics,     │                        │  NumPy/Numba only    │
│  untested_zones, OI/funding │                        │                      │
└─────────────────────────────┘                        │  HotPathVWAPState    │
                                                       │  HotPathProfileState │
┌─────────────────────────────┐   asof join (slow)     │         │            │
│  OI + funding (native)      │ ─────────────────────► │         ▼            │
│  never tick-resampled       │   conditioning only    │  ProfileSignalState  │
└─────────────────────────────┘                        └──────────────────────┘
```

| Work | Where | Why |
|------|-------|-----|
| Incremental VWAP / σ | Hot path (Numba) | Lowest latency fair-value lean |
| Incremental volume histogram | Hot path | Feeds POC/VA refresh |
| Full VA expand | Hot path but throttled, or worker | O(levels), not O(1) |
| Prior-session POC/VA/VWAP | Precompute → snapshot push | Stable until session rollover |
| Untested zone list | Precompute; hot path only checks distance | Fill tracking can be async |
| OI / funding | Native cadence join into publisher | Conditioning, never tick-resample |
| Phase 2 grid / distributions | Research harness only | Not on MM hot path |

**Hard rule:** do not pull Polars/pandas into the quoting process. Materialize
arrays once when loading a snapshot.

---

## Publisher stub (not wired)

`ProfileSignalPublisher` is a protocol with:

- `on_trade(ts, price, qty, aggressor_side)` — update hot-path state
- `on_session_snapshot(snapshot)` — replace slow-path references
- `on_conditioning(oi_row | funding_row)` — optional slow updates
- `publish() -> ProfileSignalState | None` — emit if multipliers changed

C0 provides types and no-op methods only. C1 binds validated signal formulas
from `RESULTS.md` into `publish()`.

---

## Paper / shadow-mode hook points

Documented seams for a future live engine. **Not connected** in this scaffold.

| Hook | Location | Behavior when connected |
|------|----------|-------------------------|
| `ShadowSink.emit(state)` | After every successful `publish()` | Log / Parquet / IPC the full `ProfileSignalState` alongside engine mid/inventory |
| `PaperQuoteOverlay.apply(state, quote)` | Quote construction | Multiply engine baseline skew/spread/pace by state multipliers; do not send orders |
| `CompareToBaseline.diff(state, engine_skew)` | Research sidecar | Record counterfactual quote vs live engine quote for Phase 2→3 promotion metrics |
| `KillSwitch.enabled` | Before `PaperQuoteOverlay` | Force multipliers to `1.0` / `skew_side=0` if shadow health checks fail |

Recommended shadow loop (future):

1. Engine produces baseline quotes (unchanged).
2. Publisher emits `ProfileSignalState` from Vision-derived or live tape.
3. `ShadowSink` records `(engine_quote, overlay_quote, state)`.
4. No `order_place` path reads overlay output until explicitly promoted.

---

## Agent C1 — paper / shadow publisher

When `RESULTS.md` has ≥1 `survive` ID, use `PaperShadowPublisher`:

```python
from mm_prof.integration import PaperShadowPublisher

pub = PaperShadowPublisher.from_results("BTCUSDT", "RESULTS.md")
pub.on_session_snapshot(snapshot)
pub.on_trade(ts, price, qty, aggressor_side)
state = pub.publish()  # ProfileSignalState | None
```

- Binds survivor IDs into conservative skew / spread / inventory levers.
- Emits to `ShadowSink` / `PaperQuoteOverlay` only — **no live order routing**.
- If the shortlist is empty, keep `NoOpProfileSignalPublisher` (C0 stubs).

---

## Out of scope

- Live Vision websocket / order gateway
- Production inventory or risk limits
- Feeding overlay quotes into a live `order_place` path

---

## Python module map

| Module | Role |
|--------|------|
| `mm_prof.integration.state` | `ProfileSignalState`, snapshots, hot-path state dataclasses |
| `mm_prof.integration.publisher` | `ProfileSignalPublisher` protocol + no-op stub |
| `mm_prof.integration.paper` | C1 `PaperShadowPublisher` from RESULTS survivors |
| `mm_prof.integration.shadow` | `ShadowSink`, `PaperQuoteOverlay`, `KillSwitch` stubs |
| `mm_prof.integration` | Re-exports public types |

**Status:** C0 scaffold + C1 paper publisher (gated on nonempty RESULTS shortlist).
