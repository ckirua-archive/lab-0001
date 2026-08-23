# Inventory-Aware Passive Ping-Pong Study

## Scope and interpretation

This is fixed, exploratory BTC/HYPE research on 300-aggTrade footprints. It is an **aggressor-touch proxy, not a queue simulation or deployable strategy**. The source had already been accessed. May, June, and July 2026 are reported independently; prior footprints (including April) only warm causal features and active naked-POC state.
- Rail status: **cap_violation**; rejected folds: 8. A rejected fold remains in this report, while its strategy cannot pass the inventory-cap rail.

## Fixed protocol

- Strategies: symmetric_value, linear_inventory, magnet_toxicity_inventory (exactly these three; no tuning or sweep).
- `symmetric_value`: Quote completed-footprint VAL and VAH with equal 10% marked-equity dollar clips, limited only by the common 30% cap.
- `linear_inventory`: Start from VAL/VAH, then apply the fixed linear increasing-side suppression, flat-limited unwind sizing, and reservation shift.
- `magnet_toxicity_inventory`: Apply linear_inventory, use causal nearest active naked-POC levels only as inventory-unwind quote targets, and disable a fixed toxic side.
- Independent reset: $100.00 per asset/strategy/month.
- Quote clip: 10.0% of marked equity; absolute inventory cap: 30.0%.
- Maker fee: 1.0 bp per fill; terminal close cost: 5.0 bp.
- Toxicity: |delta/volume| > 0.35 with aligned 8-bar POC migration disables the aligned toxic quote side.
- Range regime: 48-bar mean range compared with up to 300 prior observations; low < 0.75x and high > 1.25x prior median.
- Markouts: 1, 3, 10 footprint bars after each fill.
- Causality: Decision after footprint i is live only during i+1. Bid: finite sell_low[i+1] <= bid; ask: finite buy_high[i+1] >= ask. A dual touch is ambiguous and fills neither side; otherwise at most one full quote fills at its posted price.
- Inventory: The inventory-increasing side scales by max(0, 1-|inventory fraction|/30%); the reducing side cannot quote through flat. Exact post-fee side capacity enforces the cap.
- Reservation price: For either inventory strategy, both VAL/VAH quotes shift opposite signed inventory by (inventory fraction / 30%) times half the current value-area width, at least one tick, then round outward.
- Active magnets: After i, older POCs touched by i retire and i's exact tick POC activates. Long inventory may place its ask at the nearest active level at/above the mark; short inventory may place its bid at the nearest level at/below the mark. No future touch information enters a quote.
- Cap breach handling: The first post-fill or marked breach terminates and rejects only that fold. Its exact breach state and all metrics through that event remain reported; no later fill, markout, PnL, or terminal liquidation is claimed.

## Strategy aggregate

| strategy | status | folds | rejected | completed fills | completed cycles | completed PnL $ | completed mean return | completed worst MDD | completed turnover $ | completed fees $ | terminal cost $ | completed ambiguous | cap violations |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| symmetric_value | cap_violation | 6 | 6 | 0 | 0 | NA | NA% | NA% | 0.0000 | 0.0000 | 0.0000 | 0 | 6 |
| linear_inventory | cap_violation | 6 | 2 | 245445 | 113764 | -362.9212 | -90.7303% | 98.8114% | 652152.1048 | 65.2149 | 0.0013 | 91595 | 2 |
| magnet_toxicity_inventory | completed | 6 | 0 | 356286 | 142178 | -426.3669 | -71.0612% | 86.2348% | 1380054.8682 | 138.0032 | 0.0115 | 71416 | 0 |

## Independent folds

| strategy | asset | month | status | fills | decisions | return through stop | PnL through stop $ | MDD | turnover | fees $ | inv max $ | ambiguous | breach phase | breach index | breach excess | m1 bps | m3 bps | m10 bps |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| symmetric_value | BTC | 2026-05 | cap_violation | 3 | 5/112202 | -0.0184% | -0.0184 | 0.0184% | 29.9895 | 0.0030 | 30.0048 | 2 | marked | 138485 | 0.0103% | -5.0782 | -8.4674 | NA |
| symmetric_value | BTC | 2026-06 | cap_violation | 9 | 10/193831 | -0.0190% | -0.0190 | 0.0190% | 89.9961 | 0.0090 | 30.0072 | 1 | marked | 250693 | 0.0129% | -1.9593 | -1.5042 | NA |
| symmetric_value | BTC | 2026-07 | cap_violation | 3 | 3/113523 | -0.0183% | -0.0183 | 0.0183% | 29.9832 | 0.0030 | 29.9985 | 0 | marked | 444518 | 0.0040% | -6.8734 | NA | NA |
| symmetric_value | HYPE | 2026-05 | cap_violation | 5 | 11/77398 | -0.0465% | -0.0465 | 0.0465% | 49.9508 | 0.0050 | 29.9958 | 6 | marked | 30618 | 0.0098% | -3.3993 | -1.8460 | -36.2784 |
| symmetric_value | HYPE | 2026-06 | cap_violation | 9 | 13/105023 | -0.0388% | -0.0388 | 0.0493% | 89.9504 | 0.0090 | 29.9948 | 4 | marked | 108019 | 0.0065% | 0.3957 | -8.5710 | -19.4142 |
| symmetric_value | HYPE | 2026-07 | cap_violation | 24 | 33/45602 | -0.3194% | -0.3194 | 0.3457% | 170.2156 | 0.0170 | 29.9414 | 9 | marked | 213063 | 0.0052% | -7.0611 | -14.2250 | -20.5255 |
| linear_inventory | BTC | 2026-05 | cap_violation | 41337 | 52123/112202 | -60.3787% | -60.3787 | 60.3787% | 201078.4508 | 20.1078 | 29.5078 | 9959 | marked | 190603 | 0.0082% | -1.9425 | -1.9644 | -1.9283 |
| linear_inventory | BTC | 2026-06 | cap_violation | 84357 | 109067/193831 | -89.3048% | -89.3048 | 89.3048% | 254179.3421 | 25.4179 | 28.7487 | 23312 | marked | 359750 | 0.0086% | -2.4823 | -2.4812 | -2.4888 |
| linear_inventory | BTC | 2026-07 | completed | 89178 | 113523/113523 | -87.8641% | -87.8641 | 87.8641% | 276544.0148 | 27.6544 | 29.5603 | 22493 | NA | NA | NA% | -2.1295 | -2.0943 | -2.1277 |
| linear_inventory | HYPE | 2026-05 | completed | 52620 | 77398/77398 | -95.1187% | -95.1187 | 95.1188% | 128750.3813 | 12.8750 | 28.3226 | 23877 | NA | NA | NA% | -6.4240 | -6.3975 | -6.0640 |
| linear_inventory | HYPE | 2026-06 | completed | 72109 | 105023/105023 | -98.8114% | -98.8114 | 98.8114% | 125507.9052 | 12.5508 | 28.5016 | 31764 | NA | NA | NA% | -6.7653 | -6.7351 | -6.8066 |
| linear_inventory | HYPE | 2026-07 | completed | 31538 | 45602/45602 | -81.1270% | -81.1270 | 81.1276% | 121349.8035 | 12.1348 | 28.7437 | 13461 | NA | NA | NA% | -5.7714 | -5.6091 | -5.6180 |
| magnet_toxicity_inventory | BTC | 2026-05 | completed | 62168 | 112202/112202 | -64.5542% | -64.5542 | 64.5542% | 282522.3372 | 28.2519 | 29.0629 | 9340 | NA | NA | NA% | -1.3559 | -1.3563 | -1.3497 |
| magnet_toxicity_inventory | BTC | 2026-06 | completed | 107927 | 193831/193831 | -86.2348% | -86.2348 | 86.2348% | 334936.3290 | 33.4933 | 29.1255 | 18158 | NA | NA | NA% | -1.5690 | -1.5641 | -1.5986 |
| magnet_toxicity_inventory | BTC | 2026-07 | completed | 63098 | 113523/113523 | -66.1673% | -66.1673 | 66.1676% | 280354.4762 | 28.0347 | 28.8124 | 9858 | NA | NA | NA% | -1.4580 | -1.4373 | -1.4383 |
| magnet_toxicity_inventory | HYPE | 2026-05 | completed | 41706 | 77398/77398 | -71.0091% | -71.0091 | 71.0703% | 175698.5398 | 17.5698 | 29.3691 | 12080 | NA | NA | NA% | -3.4371 | -3.3276 | -3.1955 |
| magnet_toxicity_inventory | HYPE | 2026-06 | completed | 56545 | 105023/105023 | -84.5274% | -84.5274 | 84.5275% | 181007.2768 | 18.1006 | 29.6489 | 15210 | NA | NA | NA% | -3.6555 | -3.6505 | -3.7043 |
| magnet_toxicity_inventory | HYPE | 2026-07 | completed | 24842 | 45602/45602 | -53.8742% | -53.8742 | 54.0381% | 125535.9093 | 12.5528 | 29.1567 | 6770 | NA | NA | NA% | -3.2895 | -3.3015 | -3.4540 |

## Session and range-regime breakdown

Each fold's JSON record contains session and causal range-regime tables with bar counts, marked PnL/return, fills by side, ambiguous bars, turnover, maker fees, quote-edge-after-fee proxy, and 1/3/10-bar markouts. These are descriptive slices, not parameter-selection results.

## Limitations

- This is an aggressor-touch proxy, not L2, L3, queue, latency, cancellation, partial-fill, or deployable execution simulation.
- Footprint extrema establish only that aggressor prices reached a posted level; they do not establish queue priority or executable size.
- The source has already been accessed, so all conclusions are exploratory. No strategy or parameter is selected from May-July outcomes.
