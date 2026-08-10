# Market-Making Replay: Data Requirement

## Correction: Binance USD-M Futures Has `bookDepth`

The earlier conclusion was wrong because it checked the empty Spot prefix.
Binance Vision has daily USD-M Futures `bookDepth` archives for both
`BTCUSDT` and `HYPEUSDT`.

Confirmed files:

```text
data/futures/um/daily/bookDepth/BTCUSDT/BTCUSDT-bookDepth-2026-03-31.zip
data/futures/um/daily/bookDepth/HYPEUSDT/HYPEUSDT-bookDepth-2026-03-31.zip
```

Both returned HTTP 200. The HYPE archive contains this schema:

```text
timestamp,percentage,depth,notional
2026-03-31 00:00:08,-0.20,14479.83000000,532991.06551000
2026-03-31 00:00:08, 0.20,14432.91000000,532358.69170000
```

For that day it contains 2,617 depth snapshots and 12 percentage bands per
snapshot: bid-side `-5,-4,-3,-2,-1,-0.2%` and ask-side
`+0.2,+1,+2,+3,+4,+5%`.

## What This Supports

It supports a **low-frequency futures market-making approximation**:

- fair value inferred from the symmetric ±0.2% notional/depth bands;
- inventory-skewed bid and ask quotes at supported percentage bands;
- quote sizing capped by contemporaneous aggregate band depth;
- adverse-selection and markout measurements against later snapshots/trades;
- risk, inventory, PnL, and fee simulation at snapshot cadence.

## What It Does Not Support

`bookDepth` is aggregated depth-by-percentage, not L2/L3 incremental order-book
updates. It does not provide exact price levels, individual order queue,
sequence IDs, or cancellation events. A replay must therefore label fill
results as a **band-depth approximation**, not queue-accurate HFT execution.

## Next Replay Contract

1. Replay each snapshot and merge contemporaneous futures trades.
2. Quote both sides at the ±0.2% band, skewed by inventory and short-horizon
   fair value.
3. Infer a conservative fill only when subsequent aggressor trade flow reaches
   the quote band, with a configurable fraction of displayed aggregate depth
   assumed ahead in queue.
4. Reprice/cancel only at the following depth snapshot; charge latency and fees.
5. Report inventory, spread capture, realized/unrealized PnL, maker fills,
   markouts, drawdown, and band-depth utilization.

For a queue-accurate HFT replay, incremental L2/L3 data is still required.
