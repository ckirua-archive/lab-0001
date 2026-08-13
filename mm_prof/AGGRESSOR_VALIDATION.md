# Aggressor validation report

- **n_trades:** 2017229
- **flag vs tick agree:** 0.7296656600047193
- **n_comparable (flag vs tick):** 2017228.0
- **quote rule available:** False
- **trust exchange flag for production:** False
- **production_classification_source:** `tick_rule_recommended`

## Recommendation

Exchange flag agreement with tick rule is 0.7297 < 0.85; prefer tick_rule for research sensitivity checks; do not blindly trust the flag.

## Methods

- **exchange_flag:** is_buyer_maker → buy when False (Vision default)
- **tick_rule:** uptick=buy, downtick=sell, zero-tick inherits prior
- **quote_rule:** above mid=buy, below mid=sell (requires bid/ask)

## Quote rule

Vision aggTrades have no bid/ask; quote rule skipped. bookDepth is relative-% bands, not top-of-book quotes.

