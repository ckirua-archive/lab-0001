# Transport matrix — MD vs private (FIX clarification)

**Date:** 2026-08-20  
**Scope:** Answer “are private actions on FIX?” — meaning **Financial Information eXchange**, not a bugfix.

## Verdict

| Path | Protocol | Transport | Notes |
|------|----------|-----------|--------|
| Market data (BBO / book) | JSON-RPC `public/subscribe` | **WSS** `wss://www.deribit.com/ws/api/v2` | Same live session as private today |
| Private OE (`buy`/`sell`/`edit`/`cancel`/`cancel_all`) | JSON-RPC `private/*` | **Authenticated WSS** (same session after `public/auth`) | **Not** REST HTTP, **not** FIX |
| Strategy ↔ gateway | JSON-RPC 2.0 | Unix domain socket | Front-end only; venue wire is WSS |
| Archival `example.py` | REST | HTTPS `RestClient` | Do not run; not the live path |

**Current private path = WS JSON-RPC (ULL).** Not HTTP. Not FIX.

## Code evidence

- `gateway-cpp/src/deribit_ws.cpp`: `buy` → `request("private/buy", …)` over the connected WSS.
- `gateway-cpp/src/handlers.cpp`: live mutators call `ws_->buy|sell|edit|cancel|cancel_all` (dry-run only when `DERIBIT_MM_LIVE_ORDERS=0`).
- Live process: one TLS connection to Deribit `:443` (Cloudflare); authed scope includes `trade:read_write`.

## FIX status (Deribit / this repo)

| Item | Status |
|------|--------|
| FIX implementation in `/home/dev/dev/lab/deribit` | **None** (no QuickFIX, no `SenderCompID`, no FIX 4.4 session) |
| FIX elsewhere under `/home/dev/dev/lab` | **None** for Deribit |
| Venue FIX API | Exists: FIX 4.4 subset — `fix.deribit.com:9881` (tcp) / `:9883` (ssl); test `fix-test.deribit.com` |
| Credentials | Same API **Client ID / Secret** as WS (`DERIBIT_API_KEY` / `DERIBIT_API_SECRET`); Logon derives FIX Password from secret — **no separate FIX keys in `.env`** |
| Port reachability (this host) | `fix.deribit.com:9883` **reachable** |

Deribit docs: WS JSON-RPC and FIX are both persistent ULL paths; latency is **nearly identical**. FIX can be slightly better for some mass-cancels; WS is richer. REST is the slow path — we already avoid it for OE.

## Why not migrate private to FIX in this change

1. No FIX session stack yet (seqnums, heartbeats, resend, Logon RawData, ExecutionReport mapping).
2. Live OE already meets Deribit’s recommended non-REST path (authenticated WSS RPC).
3. Same WSS currently carries **MD + private** — Deribit best practice is to **split connections**; that is a higher-ROI latency step than a full FIX OE rewrite for this book size.
4. FIX enablement is account API access (already used for WS); still needs a purpose-built client, not a flag flip.

## Recommended next steps (ordered)

1. **Keep private on WSS JSON-RPC** (current) — intentional ULL choice vs REST.
2. Optional: **second WSS** for OE only (MD stays on session A; `private/buy|…` on session B).
3. Optional later: **FIX OE** behind a gateway method flag once a session client exists; keep WSS for MD and account RPCs WS-only methods need.

## Quoting / max_delta (secondary)

Private transport was not the quoting blocker. Kill trips were `|net_delta| ≥ max_net` on ~0.001 BTC with $10 clips; runner now budgets clips / refreshes delta mid-book. See journals + `DERIBIT_MM_MAX_NET_DELTA_BTC`.
