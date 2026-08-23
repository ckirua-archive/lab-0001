#!/usr/bin/env python3
"""Quick HVN empiric on Deribit trades (native ClickHouse client — no MCP).

Compares 5s markout of public trades when price is near vs far from a rolling
volume-profile HVN. Writes a short JSON summary consumed by the research note.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  PYTHONPATH=/home/dev/dev/lab/quant/python/strategies \\
    /home/dev/.venvs/dev/bin/python research/run_hvn_empiric.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path("/home/dev/dev/lab/quant/python/strategies/deribit_mm").resolve()
QUANT = Path("/home/dev/dev/lab/quant/python/strategies")
if str(QUANT) not in sys.path:
    sys.path.insert(0, str(QUANT))

from deribit_mm.strategy.basis_features import (  # noqa: E402
    BP,
    dist_to_nearest_hvn_bps,
    volume_profile_hvn,
)

ENV_PATH = Path.home() / ".env"
INSTRUMENT_KEY = "future:BTC-PERPETUAL"
WINDOW_HOURS = 6.0
LOOKBACK_TRADES = 500
NEAR_HVN_BPS = 5.0
MARKOUT_MS = 5000
OUT_JSON = REPO / "research" / "hvn_empiric_summary.json"


def load_dotenv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def ch_client(database: str):
    from clickhouse_driver import Client

    env = load_dotenv(ENV_PATH)
    return Client(
        host=env["CLICKHOUSE_HOST"],
        port=int(env.get("CLICKHOUSE_PORT", "9000")),
        user=env["CLICKHOUSE_USER"],
        password=env["CLICKHOUSE_PASSWORD"],
        database=database,
        connect_timeout=5,
        settings={"receive_timeout": 120},
    )


def main() -> int:
    t0 = time.time()
    summary: dict = {"status": "blocked", "source": "clickhouse-driver deribit_btc.trades"}
    try:
        client = ch_client("deribit_btc")
        mx = client.execute(
            "SELECT max(received_at_ms) FROM trades "
            f"WHERE instrument_key = '{INSTRUMENT_KEY}'"
        )[0][0]
        if mx is None:
            summary["blocker"] = "no trades"
            OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
            print(json.dumps(summary, indent=2))
            return 1
        t_start = int(mx) - int(WINDOW_HOURS * 3600 * 1000)
        rows = client.execute(
            f"""
            SELECT coalesce(exchange_ts_ms, received_at_ms) AS ts,
                   toFloat64(price) AS price,
                   toFloat64(size) AS size,
                   side
            FROM trades
            WHERE instrument_key = '{INSTRUMENT_KEY}'
              AND received_at_ms > {t_start}
              AND received_at_ms <= {int(mx)}
            ORDER BY ts
            """
        )
    except Exception as exc:  # noqa: BLE001
        summary["blocker"] = f"{type(exc).__name__}: {exc}"
        OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        return 1

    if len(rows) < LOOKBACK_TRADES + 50:
        summary["blocker"] = f"too few trades: {len(rows)}"
        summary["n_trades"] = len(rows)
        OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        return 1

    ts = np.array([int(r[0]) for r in rows], dtype=np.int64)
    px = np.array([float(r[1]) for r in rows], dtype=np.float64)
    sz = np.array([float(r[2]) for r in rows], dtype=np.float64)
    side = np.array([str(r[3]).lower() for r in rows])

    near_mo: list[float] = []
    far_mo: list[float] = []
    # Sample every ~10th trade after warm-up for speed.
    for i in range(LOOKBACK_TRADES, len(rows) - 1, 10):
        lo = i - LOOKBACK_TRADES
        hvn, _, poc = volume_profile_hvn(
            px[lo:i].tolist(),
            sz[lo:i].tolist(),
            n_bins=40,
            top_k=3,
        )
        if not hvn and poc is not None:
            hvn = [poc]
        dist = dist_to_nearest_hvn_bps(float(px[i]), hvn)
        if dist is None:
            continue
        # Forward mid proxy: next trade at/after +5s
        t_target = int(ts[i]) + MARKOUT_MS
        j = int(np.searchsorted(ts, t_target, side="left"))
        if j >= len(ts):
            continue
        mo_bps = (float(px[j]) - float(px[i])) / float(px[i]) / BP
        # Sign by aggressor: buy print → adverse if price falls
        if side[i].startswith("buy") or side[i] in ("b", "bid"):
            signed = -mo_bps
        else:
            signed = mo_bps
        if dist <= NEAR_HVN_BPS:
            near_mo.append(signed)
        else:
            far_mo.append(signed)

    def _stats(xs: list[float]) -> dict:
        if not xs:
            return {"n": 0, "mean_adverse_bps": None, "p50": None}
        a = np.asarray(xs, dtype=np.float64)
        return {
            "n": int(a.size),
            "mean_adverse_bps": float(np.mean(a)),
            "p50": float(np.median(a)),
        }

    near_s = _stats(near_mo)
    far_s = _stats(far_mo)
    useful = False
    note = "insufficient sample"
    if near_s["n"] >= 30 and far_s["n"] >= 30:
        # Lower adverse markout near HVN → useful resting magnet
        if near_s["mean_adverse_bps"] < far_s["mean_adverse_bps"] - 0.05:
            useful = True
            note = "near-HVN prints less adverse than far — weak positive signal"
        elif far_s["mean_adverse_bps"] < near_s["mean_adverse_bps"] - 0.05:
            useful = False
            note = "near-HVN more adverse — do not prefer HVN for resting yet"
        else:
            useful = False
            note = "near vs far adverse markout ≈ flat — inconclusive"

    summary = {
        "status": "ok",
        "instrument": INSTRUMENT_KEY,
        "window_hours": WINDOW_HOURS,
        "n_trades": int(len(rows)),
        "lookback_trades": LOOKBACK_TRADES,
        "near_hvn_bps": NEAR_HVN_BPS,
        "markout_s": MARKOUT_MS / 1000.0,
        "near": near_s,
        "far": far_s,
        "hvn_useful": useful,
        "verdict": note,
        "elapsed_s": time.time() - t0,
        "source": "clickhouse-driver deribit_btc.trades (no MCP)",
        "reuse": [
            "tv_research.indicators.volume_profile (Cython POC/VAH/VAL/hvn_strength)",
            "stink_quoter.strategy.profile (HVN/LVN placement modes)",
            "deribit_mm.strategy.basis_features.volume_profile_hvn (lightweight)",
        ],
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
