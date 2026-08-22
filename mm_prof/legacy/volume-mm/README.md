# volume-mm

`volume-mm` is a Python research system for turning futures order-flow and market-profile data into measurable market-making inputs. It uses UTC epoch milliseconds internally and retains each venue's native quantity units.

## Data policy

Historical raw data is accepted from **Binance Vision** only. The initial, primary market is Binance USDⓈ-M futures (**UM**); Binance COIN-M futures (**CM**) is a compatible extension after UM coverage is complete. Every retained record preserves its venue, market type, symbol, event time, source file, source SHA-256, and ingest version so UM and CM data cannot be mixed accidentally.

Accepted Binance Vision raw datasets are:

- `aggTrades` for trade prints and aggressor reconstruction;
- `bookDepth` for sampled aggregate depth;
- `forceOrder` for liquidation events;
- `openInterest` for open-interest observations; and
- `fundingRate` for funding observations.

`bookDepth` is sampled aggregate depth. It is not reconstructable L2 or BBO data and must not be represented as either.

UM Vision `trades` archives use the source-verified header
`id,price,qty,quote_qty,time,is_buyer_maker`.  The ingestion boundary also accepts the
complete canonical alias `id,price,qty,quoteQty,time,isBuyerMaker`; aliases are normalized
deliberately as one whole header mapping, never guessed per field.  Mixed, unknown, or
incomplete headers are rejected.

## Runtime design

The package requires Python 3.14 or later. NumPy is the primary columnar and numeric representation, Numba is the primary acceleration mechanism, and DuckDB is the durable/queryable store. The project intentionally does not depend on pandas.
