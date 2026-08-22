# Kraken liquidity-anchored outer quotes

**Research-only; default OFF. LIVE was not changed or restarted.** No Deribit units were touched.

## Exact recommendation

**CONDITIONAL: `no_stink` wins this gate.** No adaptive arm produced three independent conservative fill events; multiple rungs in one wick and touches alone are not promotion evidence.

Keep outer layers disabled. The best research candidate is
`composite (gap-edge tied in this sample)`; gap-edge and composite produced the same two fills in one wick,
while standalone HVN produced none. If a future shadow/paper service is approved, use
L0 `join_as` near fair and source L1/L2 from side-specific `composite` anchors only when
`trusted=True`; otherwise omit that rung. Apply anti-farm after merging L0 and outer
intents, allowing it to suppress an unsafe opposite level but never pull an outer inward.

## Data and replay contract

- PF_XBTUSD exact public fills: 27,693, sampled
  `2026-08-20T19:26:10.263000+00:00` to `2026-08-20T23:40:20.224000+00:00`.
- Public 1m PF candles: 2,000
  (`2026-08-19T14:21:00+00:00` to `2026-08-20T23:40:00+00:00`).
- Public current L2 has price/size snapshots but no historical book endpoint. Snapshot:
  `{'server_time': '2026-08-20T23:40:50.305Z', 'bid': 73103.0, 'ask': 73104.0, 'mark': 73100.3316553201, 'book_bid_levels': 1608, 'book_ask_levels': 843, 'book_history_available': False}`.
- Quotes refresh every 30s after 30m warmup. Every
  profile uses trades with `trade.ts < quote.ts` only.
- Conservative post-only fill proxy: correct aggressor side and at least one tick of
  price-through. Equality counts as a touch only. Maker fee=2.0bps.
- Equity is `cash + inventory * last_trade`; max absolute inventory is
  0.0005 BTC. No invented taker exit is imposed; 1s/5s/30s markouts
  report immediate fill quality.

## Verdict table

| arm | touches | fills | events | 1s mo bps | 5s mo bps | 30s mo bps | 30s gross-fees $ | final equity $ | max DD $ | max inv BTC | meaningful quotes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `no_stink` | 0 | 0 | 0 | nan | nan | nan | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0% |
| `fixed_bps` | 2 | 2 | 2 | 19.67 | 26.75 | 40.63 | 0.0568 | 0.0640 | 0.0406 | 0.0002 | 9.6% |
| `hvn` | 0 | 0 | 0 | nan | nan | nan | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 100.0% |
| `gap_edge` | 2 | 2 | 1 | 44.65 | 51.98 | 70.84 | 0.1015 | 0.1115 | 0.0406 | 0.0002 | 100.0% |
| `composite` | 2 | 2 | 1 | 44.65 | 51.98 | 70.84 | 0.1015 | 0.1115 | 0.0406 | 0.0002 | 100.0% |

`no_stink` is the zero-risk comparator. A PASS requires at least three independent
conservative fill events, positive after-fee 30s edge, no worse drawdown than fixed-bps,
and a higher fraction of quotes in meaningful traded-volume regions. Multiple levels
filled by one wick count as one event; touches alone cannot pass.

## Placement definitions

- **Fixed baseline:** 50/150bps from the latest pre-decision trade.
- **HVN:** local high-volume nodes from the rolling profile; bids sit one tick inside
  a lower node's upper edge and asks one tick inside an upper node's lower edge.
- **Gap-edge:** detect bounded low-volume runs, then quote the nearest occupied liquid
  bin *beyond* the gap. Trade-jump candidates include pre-gap close, far gap edge, and
  post-gap consolidation volume-weighted node.
- **Composite:** ranks HVN edges and gap candidates by traded-volume percentile,
  distance, recency, and matching down-wick/up-wick direction.
- Empty-space bins are never quote targets. Stale/insufficient data returns no rung;
  fixed fallback exists only as an explicit config option and defaults empty.

## Data limitations

Kraken's exact trade history supports sub-second markouts and causal volume profiles,
but it does not reconstruct historical queue position or L2. The trade-through rule is
deliberately stricter than candle-low/high fills, yet remains a fill proxy. The public
chart endpoint supplies 2,000 one-minute candles (~33h); current L2 is snapshot-only.
Sparse results are therefore `CONDITIONAL`, not silently promoted.

## Future service/config plan (not a LIVE drop-in)

1. Add a separate read-only trade/profile cache with freshness telemetry.
2. Leave `AnchorConfig.enabled=False` and `fallback_bps=()`.
3. In an approved shadow/paper integration, compute L0 through existing `join_as`;
   request L1/L2 from `compute_liquidity_anchors` and omit missing sides.
4. Merge layers, then run portfolio limits and anti-farm over the complete intent.
   Anti-farm may remove unsafe opposite-side outers; it must not translate them inward.
5. Promote only after multi-day shadow replay with actual order acknowledgements,
   queue-aware fills, and enough conservative fills to clear the same gate.

## Artifacts

- `kraken_liquidity_stink_summary.json`
- `kraken_liquidity_stink_equity.png`
- `kraken_liquidity_stink_event.png`
- `notebooks/kraken_liquidity_stink.ipynb`
- `strategy/liquidity_anchors.py` and `tests/test_liquidity_anchors.py`

## Enabled read-only shadow

`kraken-mm-shadow-liquidity-anchors.service` is a standalone public-market-data
worker. It is safety-locked to `PF_XBTUSD`, sets `KRAKEN_MM_LIVE=0` and
`KRAKEN_MM_LIVE_ORDERS=0`, imports no gateway/order client, and has no send,
edit, cancel, private-account, or deadman capability. It consumes Kraken public
trades, BBO/order book, ticker, and 1m OHLC. It neither depends on nor modifies
`kraken-mm.service`.

The worker runs `composite-side-v1`: causal, side-specific HVN/gap evidence with
`fallback_bps=()`. Every side with no trusted level emits `no_anchor`; it never
invents a fixed-distance candidate. JSONL is appended at:

```
/home/dev/dev/lab/quant/python/strategies/kraken_mm/research/kraken_liquidity_anchors_shadow.jsonl
```

Candidate telemetry includes anchor source/detail, composite score, confidence,
distance, source-data age and current BBO. Outcome telemetry records touches
within 1m/5m/30m, a conservative hypothetical post-only fill only after a
correct-aggressor trade passes one tick through, and signed 1s/5s/30s markouts.
The 2bps maker fee is deducted in `post_fee_markout_bps`. Fills separated by
more than 60 seconds increment `independent_fill_events`; review the raw event
windows rather than treating this counter as a complete wick classifier.

### Morning commands

```bash
systemctl --user status kraken-mm-shadow-liquidity-anchors --no-pager
journalctl --user -u kraken-mm-shadow-liquidity-anchors --since today --no-pager
/home/dev/.venvs/dev/bin/python research/summarize_liquidity_anchor_shadow.py
python3 -c 'import json; [print(line.strip()) for line in open("research/kraken_liquidity_anchors_shadow.jsonl") if json.loads(line).get("event") in {"anchor","no_anchor"}]'
```

Run tests without touching any service:

```bash
cd /home/dev/dev/lab/quant/python/strategies
/home/dev/.venvs/dev/bin/python -m pytest kraken_mm/tests/test_liquidity_anchors.py kraken_mm/tests/test_shadow_liquidity_anchors.py -q
```

### Promotion gate (documentation only)

Do not enable actual outer orders until there are enough **independent wick
events**, not merely many candidates or correlated rungs; positive 30s
post-fee markout; inventory-safe replay after L0/outer merge and anti-farm; and
alignment with meaningful traded-volume regions. L0 remains independently
computed by `join_as`. Missing or stale outer anchors remain omitted. Shadow
results do not authorize promotion.
