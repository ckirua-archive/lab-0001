# Contract identity checklist (HIP-3 × Kraken TradFi)

Generated: `2026-08-21T16:56:48.653837+00:00`  
Pairs audited: **13** · overall verified: **0**  
LIVE OE: **off**

## Operating rule

Same ticker ≠ fungible identity. Treat as a **hedge candidate** until
index methodology, corporate actions, trading hours, halts, and
funding period/units are verified for both legs.

## Status table

| Und | Both venues | Tick/size | ISIN | Funding norm | Hours | Halts | Corp | Overall |
|-----|:-----------:|:---------:|:----:|:------------:|:-----:|:-----:|:----:|:-------:|
| AAPL | yes | verified | mismatch | observed_raw_not_normalized | unknown | unknown | unknown | unverified |
| AMZN | yes | verified | mismatch | observed_raw_not_normalized | unknown | unknown | unknown | unverified |
| COIN | yes | verified | mismatch | observed_raw_not_normalized | unknown | unknown | unknown | unverified |
| CRCL | yes | verified | observed | observed_raw_not_normalized | unknown | unknown | unknown | unverified |
| EUR | yes | verified | unknown | observed_raw_not_normalized | unknown | unknown | unknown | unverified |
| GBP | yes | verified | unknown | observed_raw_not_normalized | unknown | unknown | unknown | unverified |
| GOOGL | yes | verified | mismatch | observed_raw_not_normalized | unknown | unknown | unknown | unverified |
| HOOD | yes | verified | mismatch | observed_raw_not_normalized | unknown | unknown | unknown | unverified |
| META | yes | verified | mismatch | observed_raw_not_normalized | unknown | unknown | unknown | unverified |
| MSTR | yes | verified | mismatch | observed_raw_not_normalized | unknown | unknown | unknown | unverified |
| NVDA | yes | verified | mismatch | observed_raw_not_normalized | unknown | unknown | unknown | unverified |
| SPCX | yes | verified | observed | observed_raw_not_normalized | unknown | unknown | unknown | unverified |
| TSLA | yes | verified | mismatch | observed_raw_not_normalized | unknown | unknown | unknown | unverified |

## Field notes

- **Tick/size:** live from Kraken instruments + HIP-3 meta (`szDecimals`).
- **ISIN:** Kraken MTF product ISIN vs listed equity ISIN — mismatch is
  expected for wrappers and blocks “same legal instrument” claims.
- **Funding:** raw rates captured; **not** period/unit-normalized.
- **Hours / halts / corp actions:** not on public endpoints → `unknown`.

## Conclusion

Shared tickers remain hedge candidates. No pair is fully verified: funding periods/units are not normalized; corp actions / hours / halts are unknown from public APIs; Kraken ISINs are MTF wrappers and typically mismatch listed equity ISINs.

## Refresh

```bash
cd /home/dev/dev/lab/quant/python/strategies
python3 hip3_kraken_arb/research/audit_contract_identity.py
```
