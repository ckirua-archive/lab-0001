# Shared Kraken BTC+ETH portfolio risk

## Verdict

**OE-wired (Aug 21).** `SharedRiskAggregator` is on the live BTC+ETH OE path
behind `KRAKEN_MM_SHARED_RISK=1`. Both runners share a flock-backed budget epoch
(`~/.local/state/kraken-mm/shared_risk_{state,epoch,lock}`) so permit decisions
serialize on one gateway snapshot. Caps auto-size from soft-tier reservation +
ETH room. **Residual:** fills between snapshot and venue ack remain racy.

Default for fresh installs stays off in `SharedRiskConfig.from_env`; LIVE
drop-ins set `KRAKEN_MM_SHARED_RISK=1`.


## LIVE equity consumption (Aug 21)

BTC LIVE (`kraken-mm`) sizes clip/net/pos from gateway
`futures.flex_margin.portfolio_value` (full flex equity), not a hardcoded
$100/$500 target. Env `KRAKEN_MM_EQUITY_USD` + clip/net/pos remain the
**reference shape / bootstrap fallback** only. Cross-strategy allocation
belongs in a future shared risk allocator — do not bake portfolio policy
into the MM client. ETH LIVE still blocked.

**Lean clip (research):** `KRAKEN_MM_CLIP_FOLLOWS_EQUITY=0` keeps clip at
bootstrap `CLIP_COIN` (0.0001) while soft/hard/max_pos still scale with
`portfolio_value` (room for more layers, not fatter clips). Default remains
**on** (clip scales) until `research/INVENTORY_HYGIENE_SURF.md` PASSes (not HYGIENE-ONLY). See that
note for surf-grid / outer-first inventory flags (`INV_OUTER_FIRST`, default off).


**Funding note:** BTC LIVE now consumes live flex `portfolio_value` (see above).
Soft-tier ETH room math still assumes a shared allocator; ETH LIVE stays blocked.

BTC LIVE `MAX_POSITION` / `PCT_LIM` are unchanged. Soft-tier reservation replaces
the old $666 ceiling as the **capacity gate**; ceiling remains comparative only.

## Soft vs ceiling reservation

The old stress harness reserved **instrument gross at effective max**:

- 3 legs × **0.002** coin (`MAX_POSITION=0.001` × `PCT_LIM=2`) × ~$100k marks
  plus 3×2×`0.0001` clips → **$666.60** ceiling

LIVE inventory policy blanks the add side near soft, so concurrent exposure
stays near soft — not 3×0.002. Soft/hard reservations:

| Tier | Formula | @ $77k | @ $100k (study) |
|------|---------|-------:|----------------:|
| Soft (capacity gate) | `0.0006×mid + 3×2×0.0001×mid` | **$92.40** | $120.00 |
| Hard (stress) | `0.001×mid + same resting` | $123.20 | $160.00 |
| Ceiling (report only) | 0.002×3 legs + add fills | — | **$666.60** |

Helper: `estimate_soft_reservation_usd(underlying, soft_net, clip, layers, n_legs, mid)`
in `strategy/shared_risk.py`. Account USD caps should be sized from soft-tier
expected exposure, not the PCT_LIM ceiling.

Capacity at equity \(E\):

\[
\text{ETH\_room} = \max\bigl(0,\; E \cdot 0.70 - \text{BTC\_soft\_reserve} \cdot 1.5\bigr)
\]

## Equity ladder (BTC caps unchanged)

Study marks $100k/$4k. Soft reserve $120; hard $160; ceiling $666.60.

| Equity | Soft BTC reserve | Soft ETH room | Hard ETH room | Ceiling ETH |
|-------:|-----------------:|--------------:|--------------:|------------:|
| $100 | $120 | **$0** | $0 | $0 |
| $200 | $120 | **$0** | $0 | $0 |
| $500 | $120 | **$170** | $110 | $0 |
| $1,000 | $120 | **$520** | $460 | $0 |

At the ~$77k LIVE reference mid, soft reserve is **$92.40** and $500 soft ETH
room is **$211.40** (matches the plan worked example ≈ $212).

Under the legacy research `SharedRiskConfig` envelopes, soft BTC alone is already
`soft` at $500 (correlated-delta soft). That secondary stress capacity is $0 at
$500 / ~$56 at $1,000; it does not override the soft-gate analytical room above.
Re-size shared USD caps from soft-tier exposure before treating aggregator
“normal” as the capacity gate.

Ceiling + full ETH paper still first becomes normal near **$2,561 / $2,832**
equity (one-/two-layer paper). That remains a worst-case warning only.

## $500 ETH clip proposal (soft gate, room > 0)

Capital-fit only (not an enable decision):

| Knob | Proposal | vs ETH paper |
|------|----------|--------------|
| Clip | **0.004 ETH** | same as paper clip |
| Layers | **1** | paper configured 1 |
| Soft net | **0.005 ETH** | ≪ paper soft ≈ 0.0102 |
| Hard net | **≈ 0.0085 ETH** | ≪ paper net 0.017 |
| Soft reservation | **~$52** | fits in $170 study / $211 @77k room |

ETH LIVE stays blocked until paper evidence clears and shared risk is wired
atomically. Soak ~$100 BTC LIVE before any funding toward $500.

## Existing surface and gap

- `GatewayClient.flex_margin()` exposes shared futures `portfolio_value` and
  `available_margin`.
- `open_positions()`, `open_orders()`, `tickers()`, health/private-WS status, and the
  exchange deadman provide the required state and disconnect backstop.
- The runner currently fetches flex margin for ClickHouse/PnL telemetry only. Risk
  bands are grouped by underlying in coin units; two concurrent runners can each pass
  locally while jointly exhausting one Kraken account.
- The gateway response currently used by this repository does not expose a verified
  liquidation-price or maintenance-margin field. The evaluator therefore uses the
  lower of gateway available margin and a conservative internal estimate. Production
  integration must validate the exact `flex_margin` schema and fail closed when fields
  disappear or timestamps are stale.

## Architecture

`strategy/shared_risk.py` is a pure shadow evaluator:

1. Normalize signed PF/FF positions and all resting orders.
2. Assume every add-side resting order across BTC and ETH fills simultaneously.
3. Compute per-instrument absolute gross, per-underlying USD delta, USD net, stressed
   BTC-equivalent correlated delta, concentration, drawdown, and margin headroom.
4. Estimate rolling BTC/ETH correlation and beta from log returns. Offset credit is
   constrained by a correlation-to-one volatility-ratio beta stress (floor 1.25,
   cap 2.5).
5. Reserve 20% initial margin, 10% maintenance margin, and at least 5% of instrument
   gross for basis. The basis-blowout case raises that reserve to 20%.
6. Persist peak equity, rolling returns, marks, and the recovery latch atomically.

Enable with `KRAKEN_MM_SHARED_RISK=1`. Live wiring lives in
`strategy/shared_risk_runtime.py` (`SharedRiskGate`) and is called from
`runner._send` / `_edit` / `_poll_and_requote`. Coordinator: flock + shared
epoch file (not a separate process). Independent snapshots alone are not used
for OE permits — the flock serializes decisions. Residual fill race between
snapshot and venue ack remains.

## Implemented kill / flatten ladder

Wired in `runner._apply_shared_risk_book_actions` / `_observe_gap_kill` (reuses
`_auto_flatten` / `_cancel_book_once`; no parallel risk engine):

| Trigger | Cancel resting | Flatten inventory | Stop quoting |
|---------|----------------|-------------------|--------------|
| **soft** | Add-sides only (`withdraw_add_sides`; buy if long, sell if short) | No | No — RO-friendly quotes continue |
| **hard / close_only** (caps, margin_hard, **drawdown_hard**, latch) | Add-sides, then **cancel-own / symbol-scoped** once (not account-wide `cancel_all`) | Yes — `_auto_flatten` **maker/post-only**, **clip-sized** per cooldown (not soft×0.5 taker) | Quote only RO / degraded until under caps |
| **emergency_cancel** (stale/disconnect/missing mark) | **cancel-own / symbol-scoped** | Yes if local net ≠ 0 (maker/clip) | Yes until healthy samples |
| **mid jump / gap** (`KRAKEN_MM_GAP_KILL`, default 150 bps / 5s) | **cancel-own / symbol-scoped** | Yes (maker/clip) | Latch (~30s) skips speculative quotes |
| **KILL** | **cancel-own / symbol-scoped** (account-wide only if `KRAKEN_MM_CANCEL_ALL_ACCOUNT=1`) | No (operator may flatten manually) | Yes until cleared |

**Operator panic (no restart):** `touch ~/.local/state/kraken-mm/KILL` → both units
cancel and stop quoting on the next poll; `rm` the file to clear. Env
`KRAKEN_MM_KILL=1` still works. Leave default **off** (no file, `KILL=0`).

Optional (defaults on): `KRAKEN_MM_SHARED_HARD_FLATTEN=1`,
`KRAKEN_MM_SHARED_DD_FLATTEN=1`, `KRAKEN_MM_GAP_KILL=1`.


**Flatten / cancel knobs (Sept ETH incident):**
- `KRAKEN_MM_FLATTEN_MKT=0` (default) — maker/post-only flatten; set `1` only for emergency taker.
- `KRAKEN_MM_FLATTEN_CLIP_MULT=1` — max coins per cooldown = `clip_coin * mult` (never half soft-band of full net).
- Hard/emergency/gap cancel is **unit symbol-scoped** by default; `KRAKEN_MM_CANCEL_ALL_ACCOUNT=1` opts into account-wide wipe.

Soft stays admission + add-side pull only. Flatten is reserved for
hard/DD/emergency/gap so soft latches do not churn flatten.

**Takers:** speculative takers remain forbidden.


## Candidate research caps

These are stress-study envelopes, not live configuration. Prefer sizing from
soft-tier reservation (`estimate_soft_reservation_usd`) when revising them:

- $100 equity: gross $60, correlated delta $40, XBT $35, ETH $25; minimum available
  $35 and liquidation headroom $30; max drawdown 8%.
- $500 equity: gross $250, correlated delta $100, XBT $150, ETH $100; minimum
  available $50 and liquidation headroom $40.
- $1,000 equity: gross $500, correlated delta $200, XBT $300, ETH $200; minimum
  available $100 and liquidation headroom $80.

All caps include positions plus worst-case simultaneous fills. Cap equality is hard;
75% starts soft behavior.

## Remaining non-capital blockers

- Shared risk is not atomically wired across both runners; independent snapshots
  cannot prevent the simultaneous-fill race.
- ETH evidence remains conditional: thin fills in feature study windows, negative
  fee-adjusted tuning holdout, wick/stink failed, and PF historical L2/basis
  identification gaps.
- Toxicity, basis, and Cartea overlays are research-only and not runtime-wired.
- Shared fill/PnL/fee attribution by strategy and underlying is not implemented.
- The exact live `flex_margin` maintenance/liquidation schema still needs validation,
  followed by gateway-dry soak and restart/recovery drills.
- **Funding:** do not move from ~$100 BTC LIVE to $500 until soak economics are stable.

## Stress outcome

The deterministic matrix passes all scenarios: simultaneous PF/FF fills on both
assets, 30% BTC/40% ETH correlation-one stress, beta-offset traps, 20% basis blowout,
missing leg, stale mark/account, gateway disconnect, low exchange available margin,
$100 failure, and larger-account balanced inventory. State restart preserves drawdown
and close-only latching. Schema v2 adds soft/hard/ceiling ladders and the $500 ETH
proposal under `eth_proposal_at_500`.

Run from `python/strategies`:

```bash
python3 -m pytest kraken_mm/tests/test_shared_portfolio_risk.py -q
python3 -m kraken_mm.research.run_shared_risk_stress
```
