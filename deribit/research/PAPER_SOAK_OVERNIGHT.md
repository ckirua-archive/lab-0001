# Paper soak overnight checklist (morning)

Started: **2026-08-21 ~00:27 CEST**. Linger=`yes`. LIVE left **AS-only** (no feature flip, no restart).

## Units that should be active

| Unit | Role |
|------|------|
| `deribit-mm-tape` | Prints + Binance USDM mid bus |
| `deribit-gateway-cpp` | Shared OE/MD gateway |
| `deribit-mm` | **LIVE** AS only (`MO_ALPHA=0`, no BASIS/TOX/DISCRETE) |
| `deribit-mm-paper-cartea` | Paper Cartea (`MO_ALPHA=1`, `LIVE_ORDERS=0`) |
| `deribit-mm-paper-discrete-hedge` | Paper discrete hedge (`DISCRETE_HEDGE=1`, dry) |
| `deribit-mm-paper-basis` | Paper Binance basis (`BASIS_FEATURES=1`, dry) |
| `deribit-mm-paper-toxicity` | Paper toxicity gate (**uncalibrated fixed weights**) |

Quick check:

```bash
systemctl --user is-active deribit-mm-tape deribit-gateway-cpp deribit-mm \
  deribit-mm-paper-cartea deribit-mm-paper-discrete-hedge \
  deribit-mm-paper-basis deribit-mm-paper-toxicity
loginctl show-user "$USER" -p Linger   # expect Linger=yes
```

## Journalctl one-liners

```bash
# Tape bus health (prints + binance mid)
journalctl --user -u deribit-mm-tape -n 30 --no-pager | grep -E 'heartbeat|binance_mid|ERROR'

# LIVE AS-only (live=True; no mo_alpha/basis/toxicity reasons)
journalctl --user -u deribit-mm -n 80 --no-pager | grep -E 'requote|pnl|mo_alpha|basis|toxicity|ERROR'

# Cartea: mo_alpha activity + dry_run
journalctl --user -u deribit-mm-paper-cartea -n 80 --no-pager | grep -E 'mo_alpha|tape bus|markout|dry_run|live=False|ERROR'

# Discrete: soft-PT / flatten dry_run
journalctl --user -u deribit-mm-paper-discrete-hedge -n 80 --no-pager | grep -E 'discrete_|flatten|dry_run|markout|ERROR'

# Basis: binance mid + basis_skew
journalctl --user -u deribit-mm-paper-basis -n 80 --no-pager | grep -E 'basis |binance_mid|basis_skew|tape bus|markout|dry_run|ERROR'

# Toxicity: UNCALIBRATED soak — gate activity only (not promote-ready)
journalctl --user -u deribit-mm-paper-toxicity -n 80 --no-pager | grep -E 'toxicity|tape bus|markout|dry_run|live=False|ERROR'
```

Confirm paper cannot place LIVE orders:

```bash
for u in cartea discrete-hedge basis toxicity; do
  echo "== paper-$u =="
  tr '\0' '\n' < /proc/$(systemctl --user show deribit-mm-paper-$u -p MainPID --value)/environ \
    | grep DERIBIT_MM_LIVE_ORDERS
done
# expect LIVE_ORDERS=0 on all; journals show -> dry_run and live=False
```

## What “good” looks like

- **Tape:** heartbeats with `ws_connected=True`, rising `push_count`, `binance_ws=True`, fresh `binance_mid`.
- **LIVE:** steady `requote … live=True reason=ok` (or inventory/book reasons); **no** `mo_alpha` / `basis_skew` / toxicity gate reasons; `MO_ALPHA=0` in environ.
- **Cartea:** `tape bus attached … ok=True`; recurring `mo_alpha … reason=mo_alpha_skew` and/or `requote … reason=mo_alpha_skew live=False`; buys/sells -> `dry_run`.
- **Basis:** `binance_mid=…` lines and `reason=basis_skew live=False`.
- **Discrete:** occasional `discrete_soft_pt` / flatten with `dry_run: True`; otherwise dry requotes `live=False`.
- **Toxicity:** `toxicity=1` at start; tape attached; dry requotes. Gate widen/skip lines if prints fire. **Model is fixed-weight / uncalibrated** — do **not** treat overnight as promote-ready (see `TOXICITY_PAPER_READY.md`).
- **Markouts:** startup `markout logger on live_orders=0`; overnight `fills_markouts` row growth in CH (paper `live=0`). Fees on paper pnl lines stay estimated / dry.
- **Fees / pnl:** paper units log `fees_est` / session pnl without real OE; LIVE alone shows real order edits.

## What would be bad

- **Inert:** unit active but no requotes / no tape attach / `binance_mid=None` for hours.
- **Thrash:** restart loops (`systemctl --user status` shows high restart count); constant cancel storms.
- **Fighting LIVE:** paper journals with `live=True` or missing `dry_run` on buy/sell/edit; any paper `LIVE_ORDERS=1`.
- **LIVE contaminated:** LIVE environ or journals showing `MO_ALPHA=1`, `BASIS_FEATURES=1`, `TOXICITY=1`, or `DISCRETE_HEDGE=1`.
- **Toxicity false confidence:** treating uncalibrated gate soak as cleared for promote.

## Toxicity note (important)

`deribit-mm-paper-toxicity` was **enabled for overnight paper soak by request** even though calibration is incomplete. Scoring uses **fixed AR weights** in code — morning review = soak health + gate plumbing only, **not** promote vs Cartea.

---

## Kraken (orthogonal — do not restart Deribit for this)

Width/model 2026-08-21: LIVE `KRAKEN_MM_QUOTE_MODEL=join_as` (`half=max(fee_floor, book½+join)` + light AS skew). See `kraken_mm/research/KRAKEN_AS_QUOTE_MODEL.md`. `kraken-mm-sim` disabled (optional A/B).

| Unit | Role |
|------|------|
| `kraken-gateway-cpp` | Futures gateway |
| `kraken-mm` | **LIVE** tiny XBT (`LIVE_ORDERS=1`, `QUOTE_MODEL=join_as`) |
| `kraken-mm-sim` | Disabled (optional paper A/B later) |

```bash
systemctl --user is-active kraken-gateway-cpp kraken-mm kraken-mm-sim
# LIVE: half ~3 bps, dry=False
journalctl --user -u kraken-mm -n 40 --no-pager | grep -E 'as_join|as_skew|model=join_as|half_bps|dry=|live_orders'
# Paper: live=0
journalctl --user -u kraken-mm-sim -n 20 --no-pager | grep -E 'live=0|ERROR'
# Rollback LIVE width: set KRAKEN_MM_QUOTE_BPS=10 in live-orders.conf -> daemon-reload + restart kraken-mm
```
