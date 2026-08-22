# hype_mm — native HYPE paper inventory MM

Single-book **join_as** inventory MM on Hyperliquid **native coin `HYPE`** (main books).

## Non-goals

- No HIP-3 `xyz` TradFi / no funding farm
- Do **not** trade Kraken `PF_HYPEUSD` / Binance `HYPEUSDT` from this unit (signal only)
- **No LIVE OE** (`HL_LIVE_ORDERS=0` / `HYPE_MM_LIVE_ORDERS=0` forever in this skeleton)
- κ / markouts recalibrated later — this ships infra + paper soak skeleton

## Architecture

| Piece | Path / unit |
|-------|-------------|
| C++ MD+dry OE binary | `quant/cpp/venues/hip3/gateway` (`hip3-gateway-cpp`) |
| Native HYPE unit | `hype-gateway-cpp.service` (`HL_DEX=native`, `HL_COINS=HYPE`) |
| HIP-3 xyz unit (disabled) | `hip3-gateway-cpp.service` — **do not enable** for this stack |
| Paper MM | `python -m hype_mm` / `hype-mm-paper.service` |
| CPU affinity | cores **12–13** (binance 14–15, deribit 16–17, kraken 18–19) |

### SHM layout

| Ring | Name | Magic |
|------|------|-------|
| MD SPSC | `hype_gateway_md` | `HLGT` (via libull / hip3 binder) |
| Notify SPSC | `hype_gateway_notify` | same |

Override via `HL_GATEWAY_MD_RING_NAME` / `HL_GATEWAY_SHM_NOTIFY_NAME`.

Unix RPC (dry OE plumbing): `unix:///tmp/hype-gateway.sock` — place/cancel return `dry_run` while `HL_LIVE_ORDERS=0`. Paper MM does **not** call OE.


## Cross-venue fair mid (paper)

Optional reservation signal (`HYPE_MM_FAIR_CROSS=1`, drop-in `deploy/fair-cross.conf`):

| Venue | Symbol | Feed |
|-------|--------|------|
| Hyperliquid native | `HYPE` | `hype-gateway` SHM (quotes + inventory) |
| Kraken Futures | `PF_HYPEUSD` | gateway RPC `futures.tickers` (REST fallback); **not** `kraken_gateway_md` SHM |
| Binance USDM | `HYPEUSDT` | lightweight `bookTicker` WSS; **not** `binance-md-cpp` forceOrder |

Blend: `f = Σ w·mid / Σ w` over non-stale venues → basis clip (`HYPE_MM_FAIR_MAX_BASIS_SKEW_BPS`) → reservation; inventory skew stays local HL.

| Knob | Default |
|------|---------|
| `HYPE_MM_FAIR_CROSS` | `0` |
| `HYPE_MM_FAIR_W_HL` / `_KRAKEN` / `_BN` | `0.40` / `0.30` / `0.30` |
| `HYPE_MM_FAIR_MAX_BASIS_SKEW_BPS` | `15` |
| `HYPE_MM_FAIR_STALE_MS` | `3000` |
| `HYPE_MM_FAIR_KRAKEN_SYMBOL` | `PF_HYPEUSD` |
| `HYPE_MM_FAIR_BN_SYMBOL` | `HYPEUSDT` |

Journal `quote {...}` includes `kraken_mid`, `bn_mid`, `fair_mid`, `basis_skew_*` when enabled.

## Verify MD is live

```bash
systemctl --user status hype-gateway-cpp hype-mm-paper
journalctl --user -u hype-gateway-cpp -n 40 --no-pager
python3 - <<'PY'
import json, socket
s=socket.socket(socket.AF_UNIX)
s.connect("/tmp/hype-gateway.sock")
req=json.dumps({"jsonrpc":"2.0","id":1,"method":"health","params":{}})+"\n"
s.sendall(req.encode()); print(s.recv(65536).decode())
PY
ls -l /dev/shm/hype_gateway_md /dev/shm/hype_gateway_notify
journalctl --user -u hype-mm-paper -n 30 --no-pager
```

Expect `dex=native`, instruments containing `HYPE`, rising `book_updates`, and `hype_mm` `quote {...}` lines.

## Research / tuning (paper-first)

| Artifact | Path |
|----------|------|
| Autopsy (multi-model demoted) | `research/out/HYPE_MULTI_MODEL_AUTOPSY.md` |
| Sober stack diag | `research/out/HYPE_SOBER_STACK_DIAG.md` · notebooks/`hype_mm_sober_stack.ipynb` |
| Harvest / κ fit | `research/out/harvest/` · `HYPE_KAPPA_FIT.md` |
| Paper env drop-in | `deploy/research-tune.conf` (+ `fair-cross.conf`) |

```bash
cd /home/dev/dev/lab/quant/python/strategies
PYTHONPATH=. python hype_mm/research/run_sober_stack_diag.py
```

**Fitted κ ≈ 0.32 /bp**. Paper runs sober stack (fair_tox + inventory), not multi-arm bakeoff winners. `promote_paper=False` until journal markouts look sane.

### Still next

1. Soak paper; watch inventory path, tox pauses, fill markouts in `hype_mm_sober_stack.ipynb`.
2. Optionally enable CH sink (`HYPE_MM_CLICKHOUSE=1`) after DDL.
3. Only after paper markouts look sane: dry OE soak (`LIVE=0`), never xyz / never LIVE OE.

## Paper units (sober stack)

| Unit | Role | Flags |
|------|------|-------|
| `hype-mm-paper` | Primary | join_as + κ + soft/hard inv + tox one-side + fair_cross |
| `hype-mm-paper-arm-b` | OLS ablation | same + `HYPE_MM_SIGNAL_OLS=1` |

Demoted (off): `HYPE_MM_GUEANT`, `HYPE_MM_AS_RESERVATION`, `HYPE_MM_OFI_SKEW_BPS`. See `research/RESEARCH.md`.
