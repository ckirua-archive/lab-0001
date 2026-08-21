# LIVE preflight gate

One shared `ExecStartPre` that refuses to start a LIVE trading unit unless every
declared invariant holds, plus the symmetric `ExecStopPost` that verifies the
book is actually flat after a stop.

It exists because four separate incidents on 2026-08-20/21 would each have been
caught by this single control.

| Incident | Check that blocks it |
|---|---|
| `zz-live-cartea.conf` sorted after the drop-ins it was meant to be overridden by, so LIVE quoted 15-32 bps half-widths with real orders on | `dropin_precedence`, `effective_config`, `intent` |
| ETH pushed into live Kraken twice via a free-form instrument env | `instrument_allowlist` |
| A tool wrote NUL bytes into `mid_source.py`, and the fix went straight to a live restart | `source_nul_bytes`, `bytecompile`, `import_entrypoint`, `undefined_names` |
| A LIVE restart left duplicate processes running concurrently | `singleton_processes`, `stale_pidfiles`, `sockets` |

## Layout

```
deploy/preflight/
  live_preflight.sh      ExecStartPre wrapper (also the hand-run entrypoint)
  live_preflight.py      the gate
  live_poststop.sh       ExecStopPost wrapper
  live_poststop.py       retrying cancel-all + book verification
  probes.py              systemd / procfs / socket access (fake-able in tests)
  unitfile.py            minimal systemd unit-file reader
  profiles/<unit>.conf   declared operator intent, one file per LIVE unit
  tests/                 offline tests, including one per incident above
```

`deribit/deploy/validate_live_profile.sh` now delegates here, so Deribit and
Kraken enforce the same invariants from one implementation. It keeps its old
env-only assertions as a fallback if the monorepo checkout is missing.

## The 16 checks

Ordered cheapest-first so a bad config fails before any subprocess is spawned.

| Check | Refuses the start when |
|---|---|
| `unit_identity` | unit unknown, masked, or has no resolvable fragment |
| `intent` | the effective alpha selector disagrees with `[intent].alpha`, or with an operator-supplied `--intend-alpha` |
| `effective_config` | any pinned `[expect]` selector does not match exactly |
| `runtime_env_agrees` | the started process's env disagrees with the merged unit config (an `EnvironmentFile` or inherited variable is shadowing a pinned selector) |
| `dropin_precedence` | a pinned selector is assigned by any drop-in other than the declared `authority_dropin`, whether it sorts after it (shadowing) or before it (ambiguous), or a drop-in contains a bare `Environment=` reset |
| `gate_wired` | this gate is not in the unit's effective `ExecStartPre` (a drop-in reset and dropped it) |
| `instrument_allowlist` | a requested symbol is not on `[instruments].allow` / `allow_pattern`, the list has duplicates, or the env is empty on a unit that requires it to be explicit |
| `masked_units` | a unit that must stay masked is no longer masked |
| `source_nul_bytes` | any `.py` on the live path contains a NUL byte |
| `bytecompile` | the package does not byte-compile |
| `import_entrypoint` | importing the declared entrypoint modules raises (catches import-time `NameError`, `ModuleNotFoundError`, ...) or blocks past the timeout |
| `undefined_names` | ruff reports F821/F811/F822 anywhere in the actual import closure. This is what catches a `NameError` inside a function body, which importing cannot see |
| `singleton_processes` | the per-role process count is not exactly what the profile declares, or the one process found is not the expected unit's `MainPID` (i.e. unmanaged) |
| `stale_pidfiles` | a declared pidfile points at a dead pid, or at a live pid whose cmdline does not match (recycled pid). Stale pidfiles outside this venue's stack are reported as `WARN` and do not block |
| `sockets` | a required socket is absent, is not a socket, or exists but refuses connections (stale socket file from a dead listener) |

The wrapper additionally refuses if the gate's own sources contain NUL bytes, so
a corrupt gate produces a readable journal line rather than a raw traceback.

Typical runtime is 100-200 ms.

## Running it by hand

```bash
cd /home/dev/dev/lab/quant

# Gate a unit against its effective merged config. Read-only: never starts,
# enables, or restarts anything.
deploy/preflight/live_preflight.sh --unit kraken-mm.service --explain
deploy/preflight/live_preflight.sh --unit deribit-mm.service --explain

# Config-only lint (skip process/socket/pidfile liveness)
deploy/preflight/live_preflight.sh --unit kraken-mm.service --ignore-process-state

# Assert what you believe you are starting. Fails if the unit disagrees.
deploy/preflight/live_preflight.sh --unit deribit-mm.service --intend-alpha cartea

# Machine-readable
deploy/preflight/live_preflight.sh --unit kraken-mm.service --json
```

A hand run excludes the target unit's own `MainPID` from the duplicate-process
count, since the unit is usually still running. Under systemd, `ExecStartPre`
runs before `ExecStart`, so `MainPID` is 0 and nothing can be hidden.

Verify the book after a stop:

```bash
deploy/preflight/live_poststop.sh kraken --strict   # non-zero if not clean
```

## Wiring it into a unit

Drop-in must sort after the authority drop-in so the gate is the last
`ExecStartPre`, i.e. runs after the gateway health wait:

```ini
# ~/.config/systemd/user/<unit>.service.d/zzz-preflight-gate.conf
[Service]
ExecStartPre=/home/dev/dev/lab/quant/deploy/preflight/live_preflight.sh %n
ExecStopPost=/home/dev/dev/lab/quant/deploy/preflight/live_poststop.sh kraken
```

`ExecStopPost`, never `ExecStop`: systemd runs `ExecStop` *before* SIGTERM, which
races the runner's own shutdown CancelAll. `ExecStopPost` runs strictly after the
main process is gone.

Without `--strict` the post-stop hook always exits 0 so a noisy stop cannot trip
`Restart=` or block the next start; failures are loud `ERROR` journal lines.

## Adding an approved symbol

Edit `[instruments].allow` in the unit's profile. That is the only way. Changing
`KRAKEN_MM_INSTRUMENTS` alone makes the gate refuse the start and name the
offending symbol. This is deliberate: incident 2 was an env tweak.

## Tests

```bash
cd /home/dev/dev/lab/quant/deploy/preflight
/home/dev/.venvs/dev/bin/python -m pytest tests -q
```

Fully offline. The four incidents are replayed as fixtures; the suite also runs
the real profiles against the real system read-only, and drives the post-stop
hook against a stub JSON-RPC gateway so it never touches a venue.
