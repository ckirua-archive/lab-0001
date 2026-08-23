# Deribit duplicate-process and LIVE restart incident

## 2026-08-21: duplicate cleanup followed by unsafe LIVE profile regression

After duplicate gateway cleanup, `deribit-mm.service` restarted with an old
highest-precedence drop-in:

- Exact conflict: `~/.config/systemd/user/deribit-mm.service.d/zz-live-cartea.conf`
  (copied from the former `deploy/live-cartea.conf`).
- It intentionally sorted after `live-as-layers.conf` and
  `live-no-mo-alpha.conf`, overriding `QUOTE_MODEL=join_as`,
  `AS_GAMMA=0.1`, and `MO_ALPHA=0` with `as`, `1.0`, and `1`.
- The effective process logged `reason=mo_alpha_skew model=as` with roughly
  15–32 bps half widths while `LIVE_ORDERS=1`.

The gateway/router duplication was already removed, but restarting the one
remaining LIVE runner exposed this separate configuration-precedence failure.

## Remediation and prevention

LIVE settings now come from one highest-precedence source,
`deploy/zzz-live-profile.conf`. Installation removes the obsolete split LIVE
fragments and installs only `zzz-live-profile.conf` (plus unrelated operational
drop-ins such as hot-control publishing). The canonical profile pins:

- `LIVE_ORDERS=1`, `QUOTE_MODEL=join_as`, `AS_GAMMA=0.1`
- `MO_ALPHA=0`, `BASIS_FEATURES=0`, `TOXICITY=0`, `DISCRETE_HEDGE=0`, `TAPE=0`
- OE router ownership via strategy `live-as`
- the 1.0 bps fee buffer used by the fee-floor clamp

`deploy/validate_live_profile.sh` is an `ExecStartPre` guard. The LIVE runner
refuses to start unless every safety-critical selector exactly matches the
approved profile, including router URL and strategy ownership. The former
LIVE Cartea deployment source was removed; Cartea remains a dry-run paper unit.

Since 2026-08-21 that guard delegates to the shared preflight gate at
`quant/deploy/preflight/` (see its README), which Kraken uses as well. On top of
the env assertions it also refuses the start when a drop-in other than
`zzz-live-profile.conf` assigns a pinned selector, when the package does not
byte-compile or the entrypoint does not import, when a symbol outside the
approved allowlist is requested, or when a duplicate process, stale pidfile or
stale socket is present. The journal line to look for is now
`live_preflight: PASS unit=deribit-mm.service ... alpha=join_as`.

Timeline correction: the unintended Cartea/AS LIVE window was **01:49:18-01:57:22**
(two invocations, 302 `model=as` records, half widths 15-32 bps). The 01:57:22
restart installed `zzz-live-profile.conf`, logged
`validate_live_profile: PASS`, and ran `model=join_as` at ~2.5 bps. So the
02:00-02:07 `model=join_as` records are the *remediated* state and match intent;
they are not evidence of an effective-vs-intended mismatch.

Operational verification after any LIVE restart must include:

1. Effective systemd and `/proc/<pid>/environ` values for all pinned selectors.
2. Startup `validate_live_profile: PASS` and `quote_model=join_as mo_alpha=0`.
3. No LIVE `mo_alpha` log records after the new invocation starts.
4. `model=join_as`, `live=True`, and half widths consistent with fee floor/book
   join rather than the old AS 15–32 bps range.
5. Exactly one gateway, one router, one LIVE runner; all four paper units at
   `LIVE_ORDERS=0`.
6. Open orders reconciled through strategy `live-as`.

Do not restart the gateway or router to apply a runner-only profile correction.
Do not touch Kraken while remediating Deribit.

## Restart log — 2026-08-21 14:52 CEST (go-live)

Careful LIVE restart on the validated canonical profile only (no
`kraken_style_qslack`, no Cartea LIVE override).

| Check | Result |
| --- | --- |
| Drop-ins | `zzz-live-profile.conf` + `wave3-hot-ctrl-publish.conf` only |
| `validate_live_profile.sh` | PASS (ExecStartPre) |
| Units | 1× gateway, 1× oe-router, 1× `deribit-mm`; paper soaks left dry |
| Profile | `join_as` γ=0.1 `mo_alpha=0` via OE `live-as` fee_buffer=1.0 |
| Pre-start book | equity≈0.000911 BTC, positions=[], open_orders=0, Δ=0 |
| Post-start | `live=True` halves near fee floor (~2.5 bps); 8 orders `oe:live-as` |

Gateway/router were already healthy — only `deribit-mm` was started.
Kraken untouched. Residual Δ before start was **0** (prior ~−0.0008 cleared).
