# HIP-3 × Kraken TradFi — portfolio MM + risk-free crosses only

**Operating frame (post-investigation):** prefer a **long-timeframe portfolio
MM** across exchanges (passive fills at better prices). Take **arb / cross
legs only when risk-free / locked** — displayed cross clears conservative
round-trip costs with **fresh quotes** and **verified contract identity**.
Statistical basis hunting stays **research-only**, not a live book.

**Not locked arb by default.** Same ticker is a hedge candidate until
identity gates pass. Prior Tardis bakeoff: neither Cross nor CarryMM clears
costs on first-of-month samples — see OOS table below.

**LIVE default off. No gateway OE. No strategy systemd unit.** Do not enable
`hip3_mm` or raise `HIP3_KRAKEN_ARB_LIVE_ORDERS`. MD-only collector unit is
separate and has no order path.

This is the quant-lab counterpart of `lab/rwa` (Tardis studies + WAL
collector). Pre-OE gates status: [`research/PRE_OE_GATES.md`](research/PRE_OE_GATES.md).

## OOS verdict (public first-of-month samples)

Bakeoff on AAPL / NVDA / TSLA × Tardis `2026-04-01`…`2026-07-01`, $10k
equity, conservative tier-0 fees, Cross vs CarryMM
(`research/out/oos_bakeoff_latest.json`):

| Mode | Days | Fills | Fees | Mean equity | Mean PnL |
|------|-----:|------:|-----:|------------:|---------:|
| Cross | 12 | 4262 | ~$661 | $9906.56 | −$93.44 |
| CarryMM | 12 | 4358 | ~$672 | $9905.17 | −$94.83 |

- **AAPL:** Cross **0** fills; CarryMM thin (~−$0.4…−$1.9).
- **Outlier:** NVDA `2026-06-01` dominates aggregate PnL (~−$1100).
- **Neither mode clears costs OOS** on these samples. Negative equity is
  fees + thin/no locked edge, not an accounting bug.

## What runs in research vs what would go live

| Book | Role | Live? |
|------|------|-------|
| Portfolio MM | Passive quotes / inventory across venues for better fills | Research / paper only until gates |
| Risk-free cross | Two-leg taker only when displayed gross ≥ RT cost + fresh quotes + identity | Research until gates; then only this arb path |
| Statistical basis / CarryMM fade | Lagged-median z×persist → target | **Research-only** — not the live book |

## Research artifacts

| Artifact | Role |
|----------|------|
| `research/PRE_OE_GATES.md` | Gate status: done / blocked / next command |
| `research/attribution.py` | Fill-level gross edge, fees, markouts |
| `research/run_oos_bakeoff.py` | Tardis Cross vs CarryMM harness |
| `research/run_wal_bakeoff.py` | Consume `/var/rwa` derived BBO when present (no fake fills) |
| `research/fetch_account_fees.py` | Cache `userFees` / Kraken tier (or label defaults) |
| `research/audit_contract_identity.py` | 13-pair identity checklist → `contract_identity.md` |
| `scripts/smoke_collect.sh` | Bounded MD-only WAL smoke collect |
| `notebooks/*` | Taxonomy, fills equity, OOS bakeoff |

## Run

```bash
cd /home/dev/dev/lab/quant/python/strategies
python3 -m hip3_kraken_arb --sim --underlying AAPL --json
python3 -m pytest hip3_kraken_arb/tests -q
python3 hip3_kraken_arb/research/run_oos_bakeoff.py
python3 hip3_kraken_arb/research/fetch_account_fees.py
python3 hip3_kraken_arb/research/audit_contract_identity.py
python3 hip3_kraken_arb/research/run_wal_bakeoff.py
./hip3_kraken_arb/scripts/smoke_collect.sh AAPL 30
```

## Pre-OE gates (must clear before OE)

1. **Continuous paired tape** with local receive timestamps (`/var/rwa` WAL).
2. **Account fee tiers** captured (Kraken volumes + HL `userFees`); no assumed growth discounts in OOS tables.
3. **Verified contract identity** (index, corp actions, hours, halts, funding period/units).
4. **Hundreds of OOS fills** under pessimistic queue/latency/fees (WAL path, not one Tardis day).

Until those clear: research package only. LIVE off.

## Fees (conservative research defaults — labeled)

| Venue | Maker | Taker |
|-------|------:|------:|
| Kraken Futures tier 0 | 2 bps | 5 bps |
| HIP-3 non-growth tier 0 | 3 bps | 9 bps |

Plus 1 bp residual buffer → Cross needs ~15 bps displayed gross.
Account-captured rates live in `research/out/account_fees_latest.json`;
bakeoff keeps conservative defaults unless explicitly applied.
