# ETH public-paper soak

## Verdict and evidence

Overall ETH verdict is **CONDITIONAL / paper execution only; do not promote to
LIVE**.

- Feature bake-off: toxicity **PASS**, but on sparse evidence (11 fills over
  263 minutes) with only +$0.0114 final equity. Discrete soft is a **soft PASS**
  on risk/markout but final equity is negative. Cartea remains conditional.
- Tuning: **CONDITIONAL**. The selected parameters tie baseline on the negative
  holdout: -$0.186165 fee-adjusted equity and -$0.119165 markout-adjusted PnL,
  with 6 fills in each arm. This is not positive tuning evidence.
- Wick/stink: **FAIL** (mean fee-net close markout -1.42 bps); disabled.

Sources:

- `research/out/eth_features_equity_summary.md`
- `research/out/eth_tune_best.json`
- `research/out/ETH_TUNING_REPORT.md`
- `research/out/eth_stink_wick_summary.md`

## Paper unit

`deploy/kraken-mm-paper-eth.service` runs:

- symbols: `PF_ETHUSD,FF_ETHUSD_260925`
- path: `python -m kraken_mm --sim --public --loop -v`
- market data: unauthenticated Kraken Futures public REST
- execution: local `SimAccount` paper orders/fills
- safety: `KRAKEN_MM_LIVE=0`, `KRAKEN_MM_LIVE_ORDERS=0`; no gateway dependency
  or order-entry client

Both symbols were confirmed tradeable and returned public BBOs before the unit
was installed. The service must remain disabled if either dated or perpetual
public data becomes unavailable; it must never fall back to the LIVE gateway.

## Parameter mapping

The stable selection in `eth_tune_best.json` uses $100 equity and a $2,396.80
ETH reference:

- fee buffer 1.0 bps; book join buffer 0.5 bps
- soft net fraction 0.6
- hard net: 40% of equity = $40 / $2,396.80 = 0.016689 ETH, rounded to
  `KRAKEN_MM_MAX_NET_DELTA_COIN=0.017`
- clip: 10% of equity = $10 / $2,396.80 = 0.004172 ETH, rounded down to
  `KRAKEN_MM_CLIP_COIN=0.004`
- max per-symbol position: baseline 50% equity = $50 / $2,396.80 =
  0.020861 ETH, rounded to `KRAKEN_MM_MAX_POSITION_COIN=0.021`
- max book spread: PF 5 bps; FF 15 bps

All ETH amounts use the instrument's 3-decimal lot precision; no XBT coin-size
literal is reused.

## Feature limitations

The Kraken runtime does not wire the research toxicity tracker into
`MmConfig`, `EngineConfig`, or the public-paper runner. Therefore the unit uses
baseline `join_as` quoting and validates only public-feed selection, quote
generation, local paper fills, and risk-band behavior. Toxicity remains
research-only; no inert environment variable is invented.

Wick/stink is explicitly off (`KRAKEN_MM_WICK_STINK=0`, one layer, empty layer
offsets). Basis and Cartea research overlays are also not runtime-wired and are
not enabled. The baseline `join_as` model retains its existing light
inventory/portfolio skew behavior.

The unit is independent of XBT LIVE, its drop-in and gateway subscriptions, and
all Deribit services/research.
