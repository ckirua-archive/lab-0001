# archive

Abandoned lab trees. Nothing here is on the live/paper allowlist.

| Bucket | What moved |
|--------|------------|
| `studies/` | `basis`, `pair`, `momentum_portfolio`, `edge_res` — one-off sims / dumps |
| `venues/hip3`, `venues/okx` | leftover stubs after the move into `quant/` |
| `venues/deribit/` | deprecated top-level stubs (`gateway-cpp`, empty `deribit_mm`, `example.py`, old `pyproject.toml`) |
| `stink-quoter/` | retired Kraken stink stack (units stay masked; do not unmask) |
| `mm_prof/legacy/` | frozen `volume-mm` predecessor |
| `mm_prof/live/` | volume/profile research package (only consumer was stink-quoter) |
| `prototypes/` | empty `warehouse` stub |

Live work is `quant/` (plus `rwa/` collector). Top-level `deribit` is a **symlink**
to `quant/python/strategies/deribit_mm` so existing systemd `ExecStartPre` /
`deribit-eth-md` paths keep working. Unique Deribit notebooks, research, deploy
helpers, and tests live under that quant package.
