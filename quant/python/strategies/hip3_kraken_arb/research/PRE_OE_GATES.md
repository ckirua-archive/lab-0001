# Pre-OE gates status (HIP-3 × Kraken)

**Frame:** portfolio MM + risk-free/locked crosses only; statistical basis =
research-only. **LIVE OE: off.**

Generated: `2026-08-21T17:01:56.841788+00:00`

| Gate | Status | What is done | Blocker | Next command |
|------|--------|--------------|---------|--------------|
| **1. Continuous paired tape** | **running (AAPL)** | User unit `rwa-collector@AAPL` enabled+active; writable raw root `/home/dev/var/rwa/raw`; both venues writing (`PF_AAPLXUSD` + `xyz:AAPL`) with `received_time_ns`; clean SIGTERM finalizes `.wal.zst`; derived BBO `/home/dev/var/rwa/derived/AAPL_continuous_bbo.ndjson` (174 rows from first finalized slice). Collector SIGTERM handling fixed so systemd stop finalizes. | `/var/rwa` still unprovisioned (using home raw). Orphan `.partial` from pre-SIGTERM-fix restarts must **not** be ingested. Multi-day depth still accumulating. | Follow: `journalctl --user -u rwa-collector@AAPL.service -f`. Stop: `systemctl --user stop rwa-collector@AAPL.service`. Derive: `./hip3_kraken_arb/scripts/build_derived_bbo.sh /home/dev/var/rwa/raw /home/dev/var/rwa/derived AAPL_continuous` (only reads `*.wal.zst`; re-run after hour rotate or clean stop) |
| **2. Account fees** | **done (captured; OOS still conservative)** | `fetch_account_fees.py` pulled Kraken tier-0 via volumes (~$7.5k → 2/5 bps) and HL `userFees` + AAPL `growthMode=enabled` (captured growth-scaled ~0.29/0.86 bps). Research bakeoff keeps labeled conservative 3/9 HIP-3 | None for capture. Do **not** assume growth discounts in OOS tables until OE policy says so | `set -a; source ~/.env; set +a; python3 hip3_kraken_arb/research/fetch_account_fees.py` |
| **3. Contract identity** | **blocked** | Live audit for all 13 pairs: tick/size verified; ISINs observed (equity ISIN **mismatch** on stocks); funding raw rates observed | Funding period/units not normalized; hours/halts/corp actions unknown; index methodology only observed | `python3 hip3_kraken_arb/research/audit_contract_identity.py` then manually fill hours/halts/corp/index from venue docs into `contract_identity.md` |
| **4. Hundreds of OOS fills** | **blocked** | Tardis bakeoff exists (fee-negative / not clearing costs). WAL runner `run_wal_bakeoff.py` consumes derived BBO when present; continuous tape just started | Need multi-session / multi-day finalized WAL + re-derived BBO before hundreds of pessimistic OOS fills | Keep collector up ≥20–60 sessions; periodic `build_derived_bbo.sh` as above; `python3 hip3_kraken_arb/research/run_wal_bakeoff.py --underlying AAPL` |

## Continuous MD ops (AAPL)

- **Raw:** `/home/dev/var/rwa/raw` (active `.partial` + finalized `*.wal.zst`; session `session-manifest.json` on clean stop)
- **Derived:** `/home/dev/var/rwa/derived/` (`AAPL_continuous_bbo.ndjson`, prior `AAPL_smoke_bbo.ndjson`)
- **Unit:** `~/.config/systemd/user/rwa-collector@.service` → `rwa-collector@AAPL.service` (enabled; linger on)
- **Binary:** `/home/dev/dev/lab/rwa/collector-rs/target/release/rwa-collector`
- **Follow logs:** `journalctl --user -u rwa-collector@AAPL.service -f`
- **Stop / start:** `systemctl --user stop|start rwa-collector@AAPL.service` (stop must finalize; SIGTERM now handled)
- **Disable:** `systemctl --user disable --now rwa-collector@AAPL.service`
- **LIVE OE:** off — unit never sets `HIP3_KRAKEN_ARB_LIVE_ORDERS`; MD/public WS only


## Parallel collector note

A separate user unit `rwa-collector.service` was already running (all 13 underlyings →
`/home/dev/.local/share/rwa/raw`, KillSignal=SIGINT). Gate-1 continuous path for this
worktree is **`rwa-collector@AAPL` → `/home/dev/var/rwa/raw`**. Do not mix the two
raw roots in derive/bakeoff without labeling. LIVE OE still off (neither unit places
orders).

## Explicit non-goals (still)

- No `HIP3_KRAKEN_ARB_LIVE_ORDERS`
- No gateway strategy unit
- No force-green PnL / assumed fee discounts in bakeoff tables

## Artifacts

- Fees: `research/out/account_fees_latest.json`
- Identity: `research/contract_identity.md`, `research/out/contract_identity_latest.json`
- Continuous WAL: `/home/dev/var/rwa/raw/`
- Derived BBO: `/home/dev/var/rwa/derived/`
- WAL bakeoff: `research/out/wal_bakeoff_latest.json`
- Tardis bakeoff: `research/out/oos_bakeoff_latest.json`
