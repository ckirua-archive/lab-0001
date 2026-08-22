"""BTC–ETH pair-inventory diagnostics (research only; Kraken research only; no LIVE OE; not Deribit).

Coverage + causal rolling OLS / EWMA β + naive dollar-neutral vs smarter residual
paths. Writes under ``research/out/btc_eth_pair_inventory/``.

Usage (from ``quant/python/strategies``)::

    python3 -m kraken_mm.research.run_pair_inventory_diagnostics
    python3 -m kraken_mm.research.run_pair_inventory_diagnostics --days 3
"""

from __future__ import annotations

import argparse
import json
import math
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "out" / "btc_eth_pair_inventory"
TICK_DIR = Path(__file__).resolve().parent / "out" / "tick_cache"
UA = {"User-Agent": "kraken-mm-pair-inventory/0.1"}


def _get_json(url: str) -> Any:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.loads(resp.read().decode())


def fetch_kraken_ohlc(symbol: str, *, count: int = 1440) -> list[dict[str, float]]:
    url = f"https://futures.kraken.com/api/charts/v1/trade/{symbol}/1m?count={min(count, 1440)}"
    raw = _get_json(url)
    candles = raw.get("candles") or raw.get("data") or []
    bars: list[dict[str, float]] = []
    for c in candles:
        if isinstance(c, dict):
            ts = float(c.get("time") or c.get("timestamp") or c.get("t") or 0)
            if ts > 1e12:
                ts /= 1000.0
            cl = float(c.get("close") or c.get("c") or 0)
            if cl <= 0 or ts <= 0:
                continue
            bars.append(
                {
                    "ts": ts,
                    "open": float(c.get("open") or c.get("o") or cl),
                    "high": float(c.get("high") or c.get("h") or cl),
                    "low": float(c.get("low") or c.get("l") or cl),
                    "close": cl,
                    "volume": float(c.get("volume") or c.get("v") or 0),
                }
            )
        else:
            ts = float(c[0])
            if ts > 1e12:
                ts /= 1000.0
            bars.append(
                {
                    "ts": ts,
                    "open": float(c[1]),
                    "high": float(c[2]),
                    "low": float(c[3]),
                    "close": float(c[4]),
                    "volume": float(c[5]),
                }
            )
    bars.sort(key=lambda b: b["ts"])
    return bars


def fetch_binance_klines(symbol: str, *, limit: int = 1500) -> list[dict[str, float]]:
    """Paginate UM 1m klines backward to reach ``limit`` bars."""
    want = max(1, int(limit))
    by_ts: dict[float, dict[str, float]] = {}
    end_ms: int | None = None
    pages = 0
    max_pages = (want // 1500) + 3
    while len(by_ts) < want and pages < max_pages:
        chunk = min(1500, max(want - len(by_ts) + 50, 1))
        url = (
            "https://fapi.binance.com/fapi/v1/klines"
            f"?symbol={symbol}&interval=1m&limit={chunk}"
        )
        if end_ms is not None:
            url += f"&endTime={end_ms}"
        raw = _get_json(url)
        pages += 1
        if not raw:
            break
        for row in raw:
            ts = float(row[0]) / 1000.0
            by_ts[ts] = {
                "ts": ts,
                "open": float(row[1]),
                "high": float(row[2]),
                "low": float(row[3]),
                "close": float(row[4]),
                "volume": float(row[5]),
            }
        oldest = int(raw[0][0])
        next_end = oldest - 1
        if end_ms is not None and next_end >= end_ms:
            break
        end_ms = next_end
        if len(raw) < chunk:
            break
    bars = [by_ts[t] for t in sorted(by_ts)]
    return bars[-want:]


def load_tick_mids(path: Path, *, bucket_s: float = 1.0) -> dict[int, float]:
    buckets: dict[int, float] = {}
    if not path.exists():
        return buckets
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            ts = d.get("ts") or d.get("time") or d.get("timestamp")
            px = d.get("price") or d.get("px") or d.get("p")
            if ts is None or px is None:
                continue
            ts = float(ts)
            if ts > 1e12:
                ts /= 1000.0
            buckets[int(ts // bucket_s)] = float(px)
    return buckets


def align_bars(
    a: list[dict[str, float]], b: list[dict[str, float]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ta = {int(x["ts"]): x["close"] for x in a}
    tb = {int(x["ts"]): x["close"] for x in b}
    common = sorted(set(ta) & set(tb))
    if not common:
        return np.array([]), np.array([]), np.array([])
    ts = np.asarray(common, dtype=float)
    pa = np.asarray([ta[t] for t in common], dtype=float)
    pb = np.asarray([tb[t] for t in common], dtype=float)
    return ts, pa, pb


def rolling_ols_beta(
    x: np.ndarray, y: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(x)
    beta = np.full(n, np.nan)
    resid = np.full(n, np.nan)
    z = np.full(n, np.nan)
    rx = np.diff(np.log(x), prepend=np.nan)
    ry = np.diff(np.log(y), prepend=np.nan)
    for i in range(window + 1, n):
        xs = rx[i - window : i]
        ys = ry[i - window : i]
        m = np.isfinite(xs) & np.isfinite(ys)
        xs, ys = xs[m], ys[m]
        if len(xs) < max(10, window // 3):
            continue
        vx = float(np.dot(xs, xs))
        if vx < 1e-18:
            continue
        b = float(np.dot(xs, ys) / vx)
        beta[i] = b
        r = ry[i] - b * rx[i]
        resid[i] = r
        hist = ry[i - window : i] - b * rx[i - window : i]
        hist = hist[np.isfinite(hist)]
        if len(hist) < 10:
            continue
        s = float(np.std(hist))
        if s > 1e-12:
            z[i] = float(r / s)
    return beta, resid, z


def ewma_beta(x: np.ndarray, y: np.ndarray, halflife: int) -> np.ndarray:
    rx = np.diff(np.log(x), prepend=np.nan)
    ry = np.diff(np.log(y), prepend=np.nan)
    lam = math.exp(-math.log(2) / max(1, halflife))
    beta = np.full(len(x), np.nan)
    cov = var = 0.0
    warm = 0
    for i in range(1, len(x)):
        if not (np.isfinite(rx[i]) and np.isfinite(ry[i])):
            continue
        cov = lam * cov + (1 - lam) * float(rx[i] * ry[i])
        var = lam * var + (1 - lam) * float(rx[i] * rx[i])
        warm += 1
        if warm >= halflife and var > 1e-18:
            beta[i] = cov / var
    return beta


def dollar_neutral_pnl(pb: np.ndarray, pe: np.ndarray, hedge_usd: float = 1.0) -> np.ndarray:
    qb = -hedge_usd / pb[0]
    qe = hedge_usd / pe[0]
    return qb * (pb - pb[0]) + qe * (pe - pe[0])


def beta_hedged_pnl(
    pb: np.ndarray, pe: np.ndarray, beta_series: np.ndarray, hedge_usd: float = 1.0
) -> np.ndarray:
    pnl = np.zeros(len(pb))
    qb = qe = 0.0
    last_b = 1.0
    for i in range(len(pb)):
        b = float(beta_series[i]) if np.isfinite(beta_series[i]) else last_b
        last_b = b
        if i > 0:
            pnl[i] = pnl[i - 1] + qb * (pb[i] - pb[i - 1]) + qe * (pe[i] - pe[i - 1])
        qe = hedge_usd / pe[i]
        qb = -(b * hedge_usd) / pb[i]
    return pnl


def _ffill_beta(beta: np.ndarray, default: float = 1.0) -> np.ndarray:
    out = np.copy(beta)
    last = default
    for i in range(len(out)):
        if np.isfinite(out[i]):
            last = float(out[i])
        else:
            out[i] = last
    return out


def summarize(
    name: str,
    ts: np.ndarray,
    pb: np.ndarray,
    pe: np.ndarray,
    beta_ols: np.ndarray,
    z_ols: np.ndarray,
    beta_ew: np.ndarray,
) -> dict[str, Any]:
    mask = np.isfinite(beta_ols)
    out: dict[str, Any] = {
        "name": name,
        "n_aligned": int(len(ts)),
        "span_h": float((ts[-1] - ts[0]) / 3600.0) if len(ts) > 1 else 0.0,
        "t0": datetime.fromtimestamp(float(ts[0]), tz=timezone.utc).isoformat()
        if len(ts)
        else None,
        "t1": datetime.fromtimestamp(float(ts[-1]), tz=timezone.utc).isoformat()
        if len(ts)
        else None,
        "ols_beta_median": float(np.nanmedian(beta_ols)) if mask.any() else None,
        "ols_beta_p10": float(np.nanpercentile(beta_ols[mask], 10)) if mask.any() else None,
        "ols_beta_p90": float(np.nanpercentile(beta_ols[mask], 90)) if mask.any() else None,
        "ewma_beta_last": float(beta_ew[np.isfinite(beta_ew)][-1])
        if np.isfinite(beta_ew).any()
        else None,
        "time_in_band_z2": float(np.nanmean(np.abs(z_ols) < 2.0))
        if np.isfinite(z_ols).any()
        else None,
        "corr_logret": None,
    }
    if len(ts) > 5:
        rx = np.diff(np.log(pb))
        ry = np.diff(np.log(pe))
        m = np.isfinite(rx) & np.isfinite(ry)
        if int(m.sum()) > 5:
            out["corr_logret"] = float(np.corrcoef(rx[m], ry[m])[0, 1])
    return out


def _plot_window(
    path: Path,
    title: str,
    ts: np.ndarray,
    pb: np.ndarray,
    pe: np.ndarray,
    beta_ols: np.ndarray,
    beta_ew: np.ndarray,
    z: np.ndarray,
    pnl_dn: np.ndarray,
    pnl_beta: np.ndarray,
    pnl_stress: np.ndarray | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_rows = 4 if pnl_stress is not None else 3
    fig, axes = plt.subplots(n_rows, 1, figsize=(11, 2.4 * n_rows), sharex=True)
    t_h = (ts - ts[0]) / 3600.0
    axes[0].plot(t_h, pe / pe[0], label="ETH norm")
    axes[0].plot(t_h, pb / pb[0], label="BTC norm", alpha=0.85)
    axes[0].set_title(title)
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("norm")
    axes[1].plot(t_h, beta_ols, label="OLS β", lw=0.8)
    axes[1].plot(t_h, beta_ew, label="EWMA β", lw=0.8, alpha=0.85)
    axes[1].axhline(1.0, color="gray", ls="--", lw=0.6)
    axes[1].axhline(1.25, color="purple", ls=":", lw=0.7, label="stress floor")
    axes[1].legend(loc="upper left", fontsize=8)
    axes[1].set_ylabel("β")
    axes[2].plot(t_h, z, color="#9467bd", lw=0.55)
    axes[2].axhline(2, color="gray", ls="--", lw=0.5)
    axes[2].axhline(-2, color="gray", ls="--", lw=0.5)
    axes[2].set_ylabel("z")
    ax = axes[3] if pnl_stress is not None else axes[2]
    if pnl_stress is not None:
        axes[3].plot(t_h, pnl_dn, label="β=1 DN")
        axes[3].plot(t_h, pnl_beta, label="OLS β")
        axes[3].plot(t_h, pnl_stress, label="β≥1.25", alpha=0.85)
        axes[3].legend(loc="upper left", fontsize=8)
        axes[3].set_ylabel("MTM $")
        axes[3].set_xlabel("hours from t0")
    else:
        ax.plot(t_h, pnl_dn, label="β=1 DN")
        ax.plot(t_h, pnl_beta, label="OLS β")
        ax.legend(loc="upper left", fontsize=8)
        ax.set_xlabel("hours from t0")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def analyze_pair(
    name: str,
    ts: np.ndarray,
    pb: np.ndarray,
    pe: np.ndarray,
    *,
    window: int = 60,
    plot_path: Path | None = None,
    include_stress: bool = True,
) -> dict[str, Any]:
    beta_ols, _resid, z = rolling_ols_beta(pb, pe, window)
    beta_ew = ewma_beta(pb, pe, halflife=max(10, window // 2))
    s = summarize(name, ts, pb, pe, beta_ols, z, beta_ew)
    pnl_dn = dollar_neutral_pnl(pb, pe)
    beta_fill = _ffill_beta(beta_ols)
    pnl_beta = beta_hedged_pnl(pb, pe, beta_fill)
    s["pnl_dollar_neutral_end"] = float(pnl_dn[-1])
    s["pnl_rolling_ols_end"] = float(pnl_beta[-1])
    s["pnl_ols_vs_dn"] = float(pnl_beta[-1] - pnl_dn[-1])
    s["resid_path_vol_dn"] = float(np.std(np.diff(pnl_dn)))
    s["resid_path_vol_ols"] = float(np.std(np.diff(pnl_beta)))
    s["vol_reduction_frac"] = float(
        1.0 - s["resid_path_vol_ols"] / max(s["resid_path_vol_dn"], 1e-12)
    )
    pnl_stress = None
    if include_stress:
        pnl_stress = beta_hedged_pnl(pb, pe, np.maximum(beta_fill, 1.25))
        s["pnl_stress_beta_floor_end"] = float(pnl_stress[-1])
    if plot_path is not None:
        _plot_window(
            plot_path,
            name,
            ts,
            pb,
            pe,
            beta_ols,
            beta_ew,
            z,
            pnl_dn,
            pnl_beta,
            pnl_stress if include_stress else None,
        )
    return s


def run(*, days: float = 1.0, refresh: bool = False) -> dict[str, Any]:
    _ = refresh  # reserved: tick_cache refresh hook
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    minutes = max(60, int(days * 24 * 60))
    coverage: dict[str, Any] = {"sources": {}, "gaps": []}
    results: list[dict[str, Any]] = []

    coverage["sources"]["clickhouse"] = {
        "kraken_eu_pf_trades": "ABSENT — FF dated + SOL only (see RESEARCH.md)",
        "binance_trades_table": "EMPTY",
        "note": "native clickhouse_driver only; never ClickHouse MCP",
    }
    coverage["gaps"].append(
        "No PF_XBTUSD/PF_ETHUSD in kraken_eu — public charts + tick_cache + Binance UM"
    )

    try:
        btc_bn = fetch_binance_klines("BTCUSDT", limit=min(minutes, 10000))
        eth_bn = fetch_binance_klines("ETHUSDT", limit=min(minutes, 10000))
        coverage["sources"]["binance_um_1m"] = {
            "btc_n": len(btc_bn),
            "eth_n": len(eth_bn),
            "t0": datetime.fromtimestamp(btc_bn[0]["ts"], tz=timezone.utc).isoformat(),
            "t1": datetime.fromtimestamp(btc_bn[-1]["ts"], tz=timezone.utc).isoformat(),
        }
        ts, pb, pe = align_bars(btc_bn, eth_bn)
        if len(ts) > 120:
            results.append(
                analyze_pair(
                    f"binance_um_1m_{len(ts)}",
                    ts,
                    pb,
                    pe,
                    plot_path=OUT_DIR / "beta_residual_binance_um.png",
                )
            )
    except Exception as exc:  # noqa: BLE001 — research probe
        coverage["sources"]["binance_um_1m"] = {"error": str(exc)}
        coverage["gaps"].append("binance_um_klines_fetch_failed")

    try:
        # Kraken charts API caps ~1440; multi-day needs collector fill.
        count = min(1440, minutes)
        btc_k = fetch_kraken_ohlc("PF_XBTUSD", count=count)
        eth_k = fetch_kraken_ohlc("PF_ETHUSD", count=count)
        coverage["sources"]["kraken_pf_ohlc"] = {
            "btc_n": len(btc_k),
            "eth_n": len(eth_k),
            "cap_note": "public charts count<=1440; multi-day needs journal/CH PF",
        }
        ts, pb, pe = align_bars(btc_k, eth_k)
        if len(ts) > 120:
            results.append(
                analyze_pair(
                    "kraken_pf_ohlc_1m",
                    ts,
                    pb,
                    pe,
                    plot_path=OUT_DIR / "beta_residual_kraken_pf.png",
                )
            )
        elif minutes > 1440:
            coverage["gaps"].append("kraken_pf_ohlc_capped_at_1440_for_multi_day")
    except Exception as exc:  # noqa: BLE001
        coverage["sources"]["kraken_pf_ohlc"] = {"error": str(exc)}

    btc_tick = load_tick_mids(TICK_DIR / "PF_XBTUSD_trades_p800.jsonl")
    eth_tick = load_tick_mids(TICK_DIR / "PF_ETHUSD_trades_p800.jsonl")
    common = sorted(set(btc_tick) & set(eth_tick))
    coverage["sources"]["tick_cache_p800_1s"] = {
        "btc_buckets": len(btc_tick),
        "eth_buckets": len(eth_tick),
        "aligned_1s": len(common),
        "span_h": (common[-1] - common[0]) / 3600.0 if len(common) > 1 else 0.0,
    }
    if len(common) > 200:
        b5: dict[int, float] = {}
        e5: dict[int, float] = {}
        for b in common:
            k = b // 5
            b5[k] = btc_tick[b]
            e5[k] = eth_tick[b]
        keys = sorted(set(b5) & set(e5))
        ts = np.asarray([k * 5.0 for k in keys], dtype=float)
        pb = np.asarray([b5[k] for k in keys], dtype=float)
        pe = np.asarray([e5[k] for k in keys], dtype=float)
        results.append(
            analyze_pair(
                "tick_cache_5s_aligned",
                ts,
                pb,
                pe,
                window=60,
                plot_path=OUT_DIR / "beta_residual_tick_cache.png",
                include_stress=False,
            )
        )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "args": {"days": days},
        "coverage": coverage,
        "windows": results,
        "naive_vs_smarter": {
            "definition": "naive=static dollar-neutral β=1; smarter=rolling OLS return-β",
            "winner_by_vol_reduction": max(
                (r for r in results if "vol_reduction_frac" in r),
                key=lambda r: r.get("vol_reduction_frac") or -1.0,
                default={},
            ).get("name"),
        },
        "docs": {
            "research": str(OUT_DIR / "RESEARCH.md"),
            "plan": str(OUT_DIR / "PLAN.md"),
        },
    }
    (OUT_DIR / "phase0_coverage_beta_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days", type=float, default=1.0, help="target history days (Binance paginated)")
    p.add_argument("--refresh", action="store_true", help="reserved for tick_cache refresh")
    args = p.parse_args(argv)
    summary = run(days=float(args.days), refresh=bool(args.refresh))
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
