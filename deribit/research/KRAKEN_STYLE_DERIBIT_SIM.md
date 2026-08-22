# Kraken-style Deribit sim

> **Superseded for strategy selection:** see `DERIBIT_STRAT_BAKEOFF.md` + `notebooks/deribit_strat_bakeoff.ipynb` (fee-ON bake-off; explains why slack=0 looked wrong).


Research/sim only — **does not** start Deribit LIVE or change Kraken LIVE.

## Method

Port of Kraken LIVE `join_as` (`kraken_mm` + `deploy/live-orders.drop-in.conf`) onto
Deribit BTC-PERPETUAL + dated futures using ClickHouse `deribit_btc` via native
`clickhouse-driver` + `~/.env` (no ClickHouse MCP).

### Behavior ported

1. **L0 join external BBO** — peel own size at touch; never cut inside; fee floor
   only steps *outside* on tight books (`_join_bbo_bid/ask`).
2. **Ultra-wide books still quoted** — per-name caps (perp 55 / Dec 200 / Sep 600 bps);
   reason `wide_book_join` above 55 bps opportunistic tag.
3. **Reduce-only** closing side when positioned; suppress add at `max_pos`;
   RO size ≤ `|pos|`.
4. **Antifarm** — multi-fill memory TTL 900s, `required_edge ≥ 6 bps`
   (`min_edge=6` and `2·maker+buffer`), step-to-bound / drop unsafe reverse.
5. **Wick L1** — last N completed 1m candles from Deribit trades (perp), tens of bps
   from real wicks (min 8 / max 80); dated names scale PF wick bps.
6. **Portfolio / inventory skew** across perp + dated (PF→BTC-PERPETUAL,
   FF dated→Deribit dated).
7. **Mid-freshness analog** — skip quote if book age > 2s.

### Fill model

- **Conservative post-only (primary)**: fill iff public aggressor trade crosses our
  resting join/fee-floor price (`aggressor_hits_quote`, `slack_ticks=0`).
- On this holdout Deribit books are ~1 tick wide, so fee floor (~4 bps) steps
  *outside* touch → **0 fills** under slack=0 (honest; not a mid-fill model).
- **Sensitivity arms** `*_qslack` use fee-floor queue slack (~56 ticks) like other
  Deribit sims — not LIVE routing.
- No mid fills.
- Maker fee charged: 2.0 bps per fill notional.
- Fee floor half: maker+buffer = 4.0 bps.

### Data granularity (honest)

- book BBO @ 200ms argMax (not full depth); trades tick-level; peel-own uses L1 size or 1-tick step-out
- size coverage: 100.0% of BBO rows have L1 size
- peel-own: if we own displayed touch and size ≥ L1 (or size unknown→own),
  step one tick outside (no L2+ depth in dump).

- Window: `2026-08-11 07:00:19.400000+00:00 → 2026-08-11 09:00:20.200000+00:00` (2.0h), holdout frac=0.5
- Holdout books=35,477 trades=9,115
- Source: ClickHouse deribit_btc native HTTP/driver (~/.env); BBO stride=200ms + trades; L1 sizes when present

## Arms (holdout)

| arm | final equity | markout-adj | fills | RO fills | maxDD | inv_TW |
|-----|-------------:|------------:|------:|---------:|------:|-------:|
| `kraken_style` | 0.0000 | 0.0000 | 0 | 0 | 0.0000 | 0.000000 |
| `join_touch` | 0.0000 | 0.0000 | 0 | 0 | 0.0000 | 0.000000 |
| `mid_pm_half` | 0.0000 | 0.0000 | 0 | 0 | 0.0000 | 0.000000 |
| `kraken_style_qslack` | 0.1234 | -0.2799 | 182 | 88 | 0.1373 | 0.000533 |
| `mid_pm_half_qslack` | 0.2237 | -0.6412 | 383 | 184 | 0.2331 | 0.001027 |

## Verdict

**Primary (slack=0):** **CONDITIONAL** vs `mid_pm_half`.

- too few fills (0) under strict post-only slack=0 for a hard PASS
- adj directionally ≥ baseline

**Sensitivity (fee-floor queue slack):** **CONDITIONAL** vs `mid_pm_half_qslack` (kraken_adj=-0.2798646599999934, base_adj=-0.6411588199999338, fills 182 vs 383).

- adj ≥ baseline but fill participation crushed

Vs thin `join_touch` (L0 join, no antifarm/wick/skew): kraken adj=0.0000 vs join_touch adj=0.0000.

## Artifacts

- JSON: `kraken_style_deribit_sim_summary.json`
- Equity PNG: `kraken_style_deribit_sim_equity.png`
- Quotes/fills PNG: `kraken_style_deribit_sim_quotes.png`
- Notebook: `notebooks/kraken_style_deribit_sim.ipynb`

## Assumptions

- Linear coin inventory (Kraken shape) on Deribit tape; inverse contract
  mechanics not modeled — sizes converted USD→BTC via trade price.
- LIVE units untouched; sim equity_usd≈100 → equity_coin = USD/mid₀.

