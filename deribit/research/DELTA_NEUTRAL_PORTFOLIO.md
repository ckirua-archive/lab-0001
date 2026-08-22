# Delta-neutral BTC futures portfolio (2026-08-20)

## What ``example.py`` intended

Not a single-name perpetual MM. The archival bot:

1. Discovers **all** BTC futures and quotes **each** name.
2. Splits inventory capacity: ``pos_lim = equity * pct_lim / len(futures)``.
3. Decays limits toward expiry; subtracts/adds **local** position so a long name
   posts fewer bids / more asks (and vice versa).
4. Tracks **portfolio delta** (``sum(position sizes)``, plus spot equity in status)
   and prints ``% Delta``.
5. Bollinger gate / layered quotes / EWMA vol per name.

Delta neutrality is an **emergent multi-leg book**: inventory skew on every future
+ shared equity budget, not an explicit calendar-weight optimizer.

## What ``deribit_mm`` does now

| Piece | Behavior |
|-------|----------|
| `strategy/portfolio.py` | `select_portfolio` (`auto` / `all` / CSV), `portfolio_snapshot`, min-clip capacity |
| `engine.py` | Capacity `/ n_instruments`; **real BTC** clip for limits; USD amount stepped by `contract_size`; **portfolio net-delta skew** + `max_net_delta` kill |
| `runner.py` | Builds multi-future book; refuses **LIVE** if `<2` names; logs net delta |

### Micro equity (~0.001 BTC)

Full 13-name book cannot fund a 10 USD min clip on every name.
``DERIBIT_MM_PORTFOLIO=auto`` picks the largest viable set (≥2, default max 4):
perpetual first, then names with inventory, then nearest dated.

Min clip @ ~72.5k ≈ **0.000138 BTC**. With 50%/100% lims, auto N ≈ 3.

### Env (deploy)

See `deploy/deribit-mm.service` + `research/LIVE_SIZING.md`.
**`DERIBIT_MM_LIVE_ORDERS` stays 0** until portfolio path verified.

## Stop / journal

```bash
systemctl --user stop deribit-mm.service
systemctl --user stop deribit-gateway-cpp.service   # optional
journalctl --user -u deribit-mm.service -u deribit-gateway-cpp.service -f
```
