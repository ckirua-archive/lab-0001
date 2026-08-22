# Kraken LIVE anti-farm incidents — 2026-08-21

## Status: strict no-restart gate

`kraken-mm` was manually stopped at approximately 02:09:42 CEST after a
second opposite-direction same-price/fee-negative farming incident. It must
remain stopped and masked. Do not restore the LIVE drop-in, unmask, restart,
or re-enable without a separately approved live proof and operator sign-off.
Positions were deliberately not flattened.

## Second incident evidence

LIVE used `join_as` with L0/L1/L2 offsets 0/50/150 bps. Gateway history
confirms these fee-negative or sub-6-bps L0 reversals:

| Instrument | First fill | Reverse fill | Delay | Gross edge |
|---|---:|---:|---:|---:|
| Sep | buy 73266 | sell 73259 | 67.6s | -0.96 bps |
| Sep | buy 73287 | sell 73265 | 231.5s | -3.00 bps |
| Sep | sell 73323 | buy 73364 | 61.6s | -5.59 bps |
| Sep | buy 73330 | sell 73361 | 77.3s | +4.23 bps |
| Sep | sell 73355 | buy 73456 | 75.1s | -13.77 bps |
| Sep | sell 73516 | buy 73548 | 63.8s | -4.35 bps |
| Sep | buy 73502 | sell 73422 | 97.9s | -10.88 bps |
| PF | buy 73022 | sell 72995 | 136.1s | -3.70 bps |
| PF | buy 73081 | sell 73106 | 65.5s | +3.42 bps |
| PF | sell 73277 | buy 73277 | 68.3s | 0.00 bps |

PF buy 73277 was followed by buy 73174 and sell 73225. The sell clears 6 bps
against only the newest buy but loses against the remembered 73277 level,
proving the single-last-fill overwrite defect.

## Root causes

1. Only one fill per contract was retained and it expired after 60 seconds.
2. A newer same-side fill overwrote an older hazardous price.
3. Confirmed fills did not cancel already-resting unsafe opposite orders.
4. Reconcile cancelled a count of closest orders instead of evaluating each
   resting order independently.
5. Edit fallback replacements lacked their own final fee-edge gate.
6. Fixed 50/150-bps LIVE layers multiplied mutation paths despite being
   research-conditional.

No contract-key, fill-side, or fill-price mismatch was found. Gateway history
and journal `antifarm arm` records agree.

## Shutdown race

Systemd began stopping at 02:09:42, but `ExecStop` ran CancelAll before SIGTERM
reached the runner. First CancelAll completed around 02:09:46. After
`stop requested`, the runner continued PF/Sep placements and edits through
02:09:54; its final CancelAll completed around 02:09:57.

`ExecStop` cancellation is removed. SIGTERM now sets stop first, disables and
drains wakes, blocks every place/edit/replacement, and the quiesced runner
performs one final CancelAll.

## Safety implementation

- Per-contract multi-fill price memory persists for 900 seconds by default.
- Every opposite proposal is checked against every remembered fill.
- After sell `P`, buy edge is `(P-buy_px)/P`; after buy `P`, sell edge is
  `(sell_px-P)/P`.
- Required edge is `max(min_edge, 2*maker_fee+safety_buffer)`; installed LIVE
  settings require at least 6 bps.
- The final mutation gate logs layer/source/proposed/fill/edge/required/bound.
- Confirmed fills immediately cancel unsafe resting `kmm*` orders.
- Generic layer code remains for sim/shadow; fixed 50/150 LIVE is retired.

## Recovery gate

No rollback-to-live procedure is authorized. Any future LIVE attempt requires
reviewed incident regressions, proof of zero post-stop mutations, zero strategy
orders before/after shutdown, position review, and explicit operator approval.
