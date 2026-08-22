#!/usr/bin/env python3
"""Empirics: micro-range size concentration -> adverse markouts (research only).

User thesis: bad markouts come from loading / unloading too much size in a
tiny price band (same-side bursts at nearly identical prices), not from
generic too-tight AS width alone.

Loads LIVE fills + markouts via native clickhouse_driver (no MCP). Writes
under research/out/micro_range_tox/. Does not touch LIVE_ORDERS or knobs.
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from clickhouse_driver import Client

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "research" / "out" / "micro_range_tox"
CUTOFF = "2026-08-20 18:30:00"

XBT_INST = ("PF_XBTUSD", "FF_XBTUSD_260925", "FF_XBTUSD_261225")
ETH_INST = ("PF_ETHUSD", "FF_ETHUSD_260925")

TIME_WINDOWS_S = (5.0, 15.0, 60.0)
BPS_BANDS = (1.0, 2.0, 5.0, 10.0)
EPISODE_GAP_S = 8.0
EPISODE_BPS = 5.0
BURST_GAP_S = 8.0
BURST_BPS = 3.0
DUMP_MIN_FILLS = 3
TOP_EPISODE_FRAC = 0.20


def load_dotenv(path: Path | None = None) -> None:
    p = path or (Path.home() / ".env")
    if not p.is_file():
        return
    for line in p.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'").strip('"'))


def ch_client() -> Client:
    load_dotenv()
    host = (os.environ.get("CLICKHOUSE_HOST") or "").strip()
    if not host:
        raise SystemExit("CLICKHOUSE_HOST unset")
    return Client(
        host=host,
        port=int(os.environ.get("CLICKHOUSE_PORT") or 9000),
        user=(os.environ.get("CLICKHOUSE_USER") or "default").strip(),
        password=os.environ.get("CLICKHOUSE_PASSWORD") or "",
        database="kraken_mm",
        connect_timeout=5,
        send_receive_timeout=60,
    )


def asset_of(inst: str) -> str:
    if inst in XBT_INST or "XBT" in inst:
        return "XBT"
    if inst in ETH_INST or "ETH" in inst:
        return "ETH"
    return "OTHER"


def load_fills(client: Client) -> pd.DataFrame:
    rows, cols = client.execute(
        f"""
        SELECT ts, instrument, side, price, amount, amount_btc, fee, src,
               trade_id, order_id
        FROM kraken_mm.fills FINAL
        WHERE ts >= toDateTime64('{CUTOFF}', 3, 'UTC')
        """,
        with_column_types=True,
    )
    df = pd.DataFrame(rows, columns=[c[0] for c in cols])
    mo_rows, mo_cols = client.execute(
        f"""
        SELECT ts, instrument, trade_id, mid_at_fill,
               markout_1s_bps, markout_5s_bps, markout_30s_bps, fee_bps
        FROM kraken_mm.fills_markouts FINAL
        WHERE ts >= toDateTime64('{CUTOFF}', 3, 'UTC')
        """,
        with_column_types=True,
    )
    mo = pd.DataFrame(mo_rows, columns=[c[0] for c in mo_cols])
    if df.empty:
        return df
    df["trade_id"] = df["trade_id"].astype(str)
    mo["trade_id"] = mo["trade_id"].astype(str)
    df = df.merge(
        mo[
            [
                "trade_id",
                "instrument",
                "mid_at_fill",
                "markout_1s_bps",
                "markout_5s_bps",
                "markout_30s_bps",
                "fee_bps",
            ]
        ],
        on=["trade_id", "instrument"],
        how="left",
    )
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df["qty"] = df["amount_btc"].fillna(df["amount"]).astype(float).abs()
    df["price"] = df["price"].astype(float)
    df["notional"] = df["qty"] * df["price"]
    df["side"] = df["side"].astype(str).str.lower()
    df["src"] = df["src"].astype(str)
    df["asset"] = df["instrument"].map(asset_of)
    mid = df["mid_at_fill"].astype(float)
    df["mid"] = mid.where(mid > 0, df["price"])
    df["ts_s"] = df["ts"].astype("int64") / 1e9
    return df.sort_values("ts").reset_index(drop=True)


@dataclass
class Episode:
    asset: str
    side: str
    t0: float
    t1: float
    n_fills: int
    notional: float
    px_min: float
    px_max: float
    mid_ref: float
    range_bps: float
    mean_m5: float | None
    mean_m30: float | None
    sum_m5_pnl_proxy: float
    is_micro: bool
    fill_idxs: list[int]


def build_episodes(
    df: pd.DataFrame,
    *,
    gap_s: float = EPISODE_GAP_S,
    micro_bps: float = EPISODE_BPS,
) -> list[Episode]:
    eps: list[Episode] = []
    for (asset, side), g in df.groupby(["asset", "side"], sort=False):
        g = g.sort_values("ts_s")
        idxs = list(g.index)
        if not idxs:
            continue
        cur: list[int] = [idxs[0]]
        for i in idxs[1:]:
            prev_t = float(df.loc[cur[-1], "ts_s"])
            t = float(df.loc[i, "ts_s"])
            if t - prev_t > gap_s:
                eps.append(_finalize_episode(df, asset, side, cur, micro_bps))
                cur = [i]
            else:
                cur.append(i)
        eps.append(_finalize_episode(df, asset, side, cur, micro_bps))
    return eps


def _finalize_episode(
    df: pd.DataFrame, asset: str, side: str, idxs: list[int], micro_bps: float
) -> Episode:
    sub = df.loc[idxs]
    px_min = float(sub["price"].min())
    px_max = float(sub["price"].max())
    mid_ref = float(sub["mid"].median())
    range_bps = (px_max - px_min) / mid_ref * 1e4 if mid_ref > 0 else float("nan")
    m5 = sub["markout_5s_bps"].dropna()
    m30 = sub["markout_30s_bps"].dropna()
    proxy = 0.0
    for _, r in sub.iterrows():
        if pd.notna(r.get("markout_5s_bps")):
            proxy += float(r["notional"]) * float(r["markout_5s_bps"]) / 1e4
    return Episode(
        asset=str(asset),
        side=str(side),
        t0=float(sub["ts_s"].min()),
        t1=float(sub["ts_s"].max()),
        n_fills=len(sub),
        notional=float(sub["notional"].sum()),
        px_min=px_min,
        px_max=px_max,
        mid_ref=mid_ref,
        range_bps=float(range_bps),
        mean_m5=float(m5.mean()) if len(m5) else None,
        mean_m30=float(m30.mean()) if len(m30) else None,
        sum_m5_pnl_proxy=proxy,
        is_micro=bool(range_bps <= micro_bps and len(sub) >= 2),
        fill_idxs=list(idxs),
    )


def concentration_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    n = len(out)
    ts = out["ts_s"].to_numpy(dtype=float)
    px = out["price"].to_numpy(dtype=float)
    mid = out["mid"].to_numpy(dtype=float)
    notion = out["notional"].to_numpy(dtype=float)
    side = out["side"].to_numpy()
    asset = out["asset"].to_numpy()

    for win in TIME_WINDOWS_S:
        for band in BPS_BANDS:
            col = f"conc_n_{int(win)}s_{int(band)}bps"
            col_frac = f"conc_frac_{int(win)}s_{int(band)}bps"
            vals = np.zeros(n, dtype=float)
            for i in range(n):
                t0, t1 = ts[i] - win, ts[i] + win
                mask = (
                    (asset == asset[i])
                    & (side == side[i])
                    & (ts >= t0)
                    & (ts <= t1)
                )
                if not mask.any():
                    continue
                mref = mid[i] if mid[i] > 0 else px[i]
                if mref <= 0:
                    continue
                bp = np.abs(px - mref) / mref * 1e4
                vals[i] = float(notion[mask & (bp <= band)].sum())
            out[col] = vals
            wide = np.zeros(n, dtype=float)
            for i in range(n):
                t0, t1 = ts[i] - 60.0, ts[i] + 60.0
                mask = (
                    (asset == asset[i])
                    & (side == side[i])
                    & (ts >= t0)
                    & (ts <= t1)
                )
                wide[i] = float(notion[mask].sum()) if mask.any() else 0.0
            out[col_frac] = np.where(wide > 0, vals / wide, 0.0)
    return out


def summarize_asset(maker: pd.DataFrame, asset: str) -> dict[str, Any]:
    g = maker[maker["asset"] == asset].copy()
    if g.empty:
        return {"asset": asset, "n": 0}
    g = concentration_features(g.reset_index(drop=True))
    with_mo = g[g["markout_5s_bps"].notna()]
    ccol = "conc_n_15s_5bps"
    fcol = "conc_frac_15s_5bps"
    q75 = float(with_mo[ccol].quantile(0.75)) if len(with_mo) else 0.0
    high = with_mo[ccol] >= max(q75, 1e-9)
    low = with_mo[ccol] < max(q75, 1e-9)

    def mo_stats(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {"n": 0}
        return {
            "n": int(len(sub)),
            "notional": float(sub["notional"].sum()),
            "m5_mean": float(sub["markout_5s_bps"].mean()),
            "m30_mean": float(sub["markout_30s_bps"].dropna().mean())
            if sub["markout_30s_bps"].notna().any()
            else None,
            "win5": float((sub["markout_5s_bps"] > 0).mean()),
            "neg5": float((sub["markout_5s_bps"] < 0).mean()),
            "mean_conc_15s_5bps": float(sub[ccol].mean()),
            "mean_conc_frac": float(sub[fcol].mean()),
        }

    # Burst tags: same-side fills chained by <=BURST_GAP_S and within BURST_BPS of burst mid
    burst_id = np.full(len(g), -1, dtype=int)
    burst_size_n = np.zeros(len(g), dtype=int)
    burst_notional = np.zeros(len(g), dtype=float)
    bid = 0
    for (asset_k, side_k), gg in g.groupby(["asset", "side"], sort=False):
        gg = gg.sort_values("ts_s")
        idxs = list(gg.index)
        if not idxs:
            continue
        cur = [idxs[0]]
        for i in idxs[1:]:
            prev = cur[-1]
            dt = float(g.loc[i, "ts_s"] - g.loc[prev, "ts_s"])
            mid0 = float(g.loc[cur[0], "mid"]) or float(g.loc[cur[0], "price"])
            px = float(g.loc[i, "price"])
            bp = abs(px - mid0) / mid0 * 1e4 if mid0 > 0 else 1e9
            if dt <= BURST_GAP_S and bp <= BURST_BPS:
                cur.append(i)
            else:
                for j in cur:
                    burst_id[j] = bid
                    burst_size_n[j] = len(cur)
                    burst_notional[j] = float(g.loc[cur, "notional"].sum())
                bid += 1
                cur = [i]
        for j in cur:
            burst_id[j] = bid
            burst_size_n[j] = len(cur)
            burst_notional[j] = float(g.loc[cur, "notional"].sum())
        bid += 1
    g = g.copy()
    g["burst_id"] = burst_id
    g["burst_n"] = burst_size_n
    g["burst_notional"] = burst_notional
    g["is_dump"] = g["burst_n"] >= DUMP_MIN_FILLS
    with_mo = g[g["markout_5s_bps"].notna()]
    adv = with_mo[with_mo["markout_5s_bps"] < 0]
    non = with_mo[with_mo["markout_5s_bps"] >= 0]
    dumps = with_mo[with_mo["is_dump"]]
    singles = with_mo[~with_mo["is_dump"]]
    eps = build_episodes(g)
    # redefine micro via burst dumps with tight range
    micro = []
    spread = []
    for eid in sorted(g["burst_id"].unique()):
        if eid < 0:
            continue
        sub = g[g["burst_id"] == eid]
        if len(sub) < 2:
            continue
        px_min, px_max = float(sub["price"].min()), float(sub["price"].max())
        mid_ref = float(sub["mid"].median())
        range_bps = (px_max - px_min) / mid_ref * 1e4 if mid_ref > 0 else float("nan")
        m5 = sub["markout_5s_bps"].dropna()
        proxy = 0.0
        for _, r in sub.iterrows():
            if pd.notna(r.get("markout_5s_bps")):
                proxy += float(r["notional"]) * float(r["markout_5s_bps"]) / 1e4
        ep = Episode(
            asset=asset,
            side=str(sub["side"].iloc[0]),
            t0=float(sub["ts_s"].min()),
            t1=float(sub["ts_s"].max()),
            n_fills=len(sub),
            notional=float(sub["notional"].sum()),
            px_min=px_min,
            px_max=px_max,
            mid_ref=mid_ref,
            range_bps=float(range_bps),
            mean_m5=float(m5.mean()) if len(m5) else None,
            mean_m30=float(sub["markout_30s_bps"].dropna().mean())
            if sub["markout_30s_bps"].notna().any()
            else None,
            sum_m5_pnl_proxy=proxy,
            is_micro=bool(range_bps <= EPISODE_BPS and len(sub) >= DUMP_MIN_FILLS),
            fill_idxs=list(sub.index),
        )
        if ep.is_micro:
            micro.append(ep)
        elif ep.n_fills >= 2 and ep.range_bps > EPISODE_BPS:
            spread.append(ep)

    def ep_table(xs: list[Episode]) -> dict[str, Any]:
        if not xs:
            return {"n_episodes": 0}
        m5s = [e.mean_m5 for e in xs if e.mean_m5 is not None]
        proxies = [e.sum_m5_pnl_proxy for e in xs]
        return {
            "n_episodes": len(xs),
            "n_fills": int(sum(e.n_fills for e in xs)),
            "notional": float(sum(e.notional for e in xs)),
            "mean_range_bps": float(np.mean([e.range_bps for e in xs])),
            "mean_m5": float(np.mean(m5s)) if m5s else None,
            "sum_m5_pnl_proxy": float(sum(proxies)),
            "mean_fills_per_ep": float(np.mean([e.n_fills for e in xs])),
        }

    fill_proxy = [
        float(r["notional"]) * float(r["markout_5s_bps"]) / 1e4
        for _, r in with_mo.iterrows()
    ]
    total_proxy = float(sum(fill_proxy))
    adverse_proxy = float(sum(x for x in fill_proxy if x < 0))
    micro_sorted = sorted(micro, key=lambda e: e.notional, reverse=True)
    n_top = max(1, int(math.ceil(len(micro_sorted) * TOP_EPISODE_FRAC))) if micro_sorted else 0
    top = micro_sorted[:n_top]
    top_adv = float(sum(min(0.0, e.sum_m5_pnl_proxy) for e in top))
    all_micro_adv = float(sum(min(0.0, e.sum_m5_pnl_proxy) for e in micro))
    all_ep_adv = float(sum(min(0.0, e.sum_m5_pnl_proxy) for e in eps))

    conc_vs_m5 = None
    if len(with_mo) >= 10:
        conc_vs_m5 = float(
            np.corrcoef(
                with_mo[ccol].to_numpy(dtype=float),
                with_mo["markout_5s_bps"].to_numpy(dtype=float),
            )[0, 1]
        )

    micro_m5 = ep_table(micro).get("mean_m5")
    spread_m5 = ep_table(spread).get("mean_m5")
    micro_minus_spread = None
    if micro_m5 is not None and spread_m5 is not None:
        micro_minus_spread = float(micro_m5) - float(spread_m5)

    dump_vs = {
        "dump": mo_stats(dumps) if len(dumps) else {"n": 0},
        "singleton": mo_stats(singles) if len(singles) else {"n": 0},
        "delta_m5_dump_minus_single": (
            float(dumps["markout_5s_bps"].mean()) - float(singles["markout_5s_bps"].mean())
        )
        if len(dumps) and len(singles)
        else None,
        "dump_share_of_fills": float(len(dumps) / len(with_mo)) if len(with_mo) else None,
        "dump_share_of_notional": float(dumps["notional"].sum() / with_mo["notional"].sum())
        if len(with_mo) and with_mo["notional"].sum() > 0 and len(dumps)
        else None,
        "adverse_dump_frac": float((adv["is_dump"]).mean()) if len(adv) else None,
        "nonadverse_dump_frac": float((non["is_dump"]).mean()) if len(non) else None,
    }

    return {
        "asset": asset,
        "n_maker": int(len(g)),
        "n_with_m5": int(len(with_mo)),
        "notional": float(g["notional"].sum()),
        "dump_vs_singleton": dump_vs,
        "headline": {
            "m5_mean": float(with_mo["markout_5s_bps"].mean()) if len(with_mo) else None,
            "m30_mean": float(with_mo["markout_30s_bps"].dropna().mean())
            if with_mo["markout_30s_bps"].notna().any()
            else None,
            "win5": float((with_mo["markout_5s_bps"] > 0).mean()) if len(with_mo) else None,
        },
        "high_vs_low_concentration": {
            "q75_conc_15s_5bps_usd": q75,
            "high": mo_stats(with_mo[high]),
            "low": mo_stats(with_mo[low]),
            "delta_m5_high_minus_low": (
                float(with_mo.loc[high, "markout_5s_bps"].mean())
                - float(with_mo.loc[low, "markout_5s_bps"].mean())
            )
            if high.any() and low.any()
            else None,
        },
        "adverse_vs_nonadverse_concentration": {
            "adverse": {
                "n": int(len(adv)),
                "mean_conc_15s_5bps": float(adv[ccol].mean()) if len(adv) else None,
                "mean_conc_frac": float(adv[fcol].mean()) if len(adv) else None,
                "median_conc": float(adv[ccol].median()) if len(adv) else None,
            },
            "nonadverse": {
                "n": int(len(non)),
                "mean_conc_15s_5bps": float(non[ccol].mean()) if len(non) else None,
                "mean_conc_frac": float(non[fcol].mean()) if len(non) else None,
                "median_conc": float(non[ccol].median()) if len(non) else None,
            },
            "conc_lift_adverse_over_non": (
                float(adv[ccol].mean()) / float(non[ccol].mean())
                if len(adv) and len(non) and float(non[ccol].mean()) > 0
                else None
            ),
        },
        "corr_conc_vs_m5": conc_vs_m5,
        "episodes": {
            "all": ep_table(eps),
            "micro_range_le_5bps": ep_table(micro),
            "spread_out_gt_5bps": ep_table(spread),
            "micro_minus_spread_m5": micro_minus_spread,
        },
        "adverse_pnl_attribution": {
            "total_m5_pnl_proxy_usd": total_proxy,
            "adverse_only_proxy_usd": adverse_proxy,
            "all_episodes_adverse_proxy": all_ep_adv,
            "micro_episodes_adverse_proxy": all_micro_adv,
            "top20pct_micro_episodes_adverse_proxy": top_adv,
            "frac_adverse_from_micro_eps": (
                all_micro_adv / adverse_proxy if adverse_proxy < 0 else None
            ),
            "frac_adverse_from_top20pct_micro": (
                top_adv / adverse_proxy if adverse_proxy < 0 else None
            ),
            "n_top_micro_episodes": n_top,
            "top_micro_episodes": [
                {
                    "side": e.side,
                    "n_fills": e.n_fills,
                    "notional": round(e.notional, 2),
                    "range_bps": round(e.range_bps, 3),
                    "mean_m5": None if e.mean_m5 is None else round(e.mean_m5, 3),
                    "m5_pnl_proxy": round(e.sum_m5_pnl_proxy, 4),
                    "t0": datetime.fromtimestamp(e.t0, tz=timezone.utc).isoformat(),
                    "t1": datetime.fromtimestamp(e.t1, tz=timezone.utc).isoformat(),
                }
                for e in top[:8]
            ],
        },
        "band_sweep": {
            f"{int(w)}s_{int(b)}bps": {
                "mean_conc_adverse": float(adv[f"conc_n_{int(w)}s_{int(b)}bps"].mean())
                if len(adv)
                else None,
                "mean_conc_non": float(non[f"conc_n_{int(w)}s_{int(b)}bps"].mean())
                if len(non)
                else None,
            }
            for w in TIME_WINDOWS_S
            for b in BPS_BANDS
        },
        "_frame": g,
        "_episodes": eps,
    }


def plot_asset(summary: dict[str, Any], path: Path) -> None:
    g: pd.DataFrame = summary.pop("_frame")
    eps: list[Episode] = summary.pop("_episodes")
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    asset = summary["asset"]
    with_mo = g[g["markout_5s_bps"].notna()]
    ccol = "conc_n_15s_5bps"

    ax = axes[0, 0]
    if len(with_mo):
        ax.scatter(
            with_mo[ccol],
            with_mo["markout_5s_bps"],
            s=18,
            alpha=0.55,
            c=np.where(with_mo["markout_5s_bps"] < 0, "#c0392b", "#27ae60"),
        )
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_xlabel("same-side notional within 15s / 5bps ($)")
    ax.set_ylabel("maker m5 (bps)")
    ax.set_title(f"{asset}: concentration vs m5")

    ax = axes[0, 1]
    micro = [e for e in eps if e.is_micro and e.n_fills >= 2]
    spread = [e for e in eps if (not e.is_micro) and e.n_fills >= 2]
    labels, means = [], []
    for name, xs in (("micro <=5bps", micro), ("spread >5bps", spread)):
        m5s = [e.mean_m5 for e in xs if e.mean_m5 is not None]
        labels.append(f"{name}\nn={len(xs)}")
        means.append(float(np.mean(m5s)) if m5s else 0.0)
    ax.bar(labels, means, color=["#c0392b", "#2980b9"])
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_ylabel("episode mean m5 (bps)")
    ax.set_title(f"{asset}: micro-range vs spread-out episodes")

    ax = axes[1, 0]
    if len(with_mo):
        adv = with_mo[with_mo["markout_5s_bps"] < 0][ccol]
        non = with_mo[with_mo["markout_5s_bps"] >= 0][ccol]
        ax.hist([non, adv], bins=24, label=["m5>=0", "m5<0"], color=["#27ae60", "#c0392b"], alpha=0.65)
    ax.set_xlabel("conc notional 15s/5bps ($)")
    ax.set_ylabel("fills")
    ax.legend()
    ax.set_title(f"{asset}: conc dist adverse vs not")

    ax = axes[1, 1]
    scored = sorted([e for e in eps if e.n_fills >= 2], key=lambda e: (e.range_bps, -e.notional))
    cum, s = [], 0.0
    for e in scored:
        s += min(0.0, e.sum_m5_pnl_proxy)
        cum.append(s)
    if cum:
        ax.plot(range(1, len(cum) + 1), cum, color="#c0392b")
    ax.set_xlabel("episodes (tightest range first)")
    ax.set_ylabel("cum adverse m5 proxy ($)")
    ax.set_title(f"{asset}: adverse accumulates in tight episodes")
    fig.suptitle(f"Micro-range toxicity empirics — {asset}", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def thesis_verdict(by_asset: dict[str, dict[str, Any]]) -> dict[str, Any]:
    checks = []
    for asset, s in by_asset.items():
        if s.get("n_with_m5", 0) < 30:
            checks.append({"asset": asset, "ok": False, "reason": "thin_sample"})
            continue
        lift = (s.get("adverse_vs_nonadverse_concentration") or {}).get("conc_lift_adverse_over_non")
        delta = (s.get("high_vs_low_concentration") or {}).get("delta_m5_high_minus_low")
        frac_micro = (s.get("adverse_pnl_attribution") or {}).get("frac_adverse_from_micro_eps")
        ep_delta = (s.get("episodes") or {}).get("micro_minus_spread_m5")
        dump_delta = (s.get("dump_vs_singleton") or {}).get("delta_m5_dump_minus_single")
        adv_dump = (s.get("dump_vs_singleton") or {}).get("adverse_dump_frac")
        non_dump = (s.get("dump_vs_singleton") or {}).get("nonadverse_dump_frac")
        ok_lift = lift is not None and lift >= 1.10
        ok_delta = delta is not None and delta < -0.20
        ok_frac = frac_micro is not None and frac_micro >= 0.30
        ok_ep = ep_delta is not None and ep_delta < -0.2
        ok_dump = dump_delta is not None and dump_delta < -0.3
        ok_adv_dump = (
            adv_dump is not None and non_dump is not None and adv_dump >= non_dump + 0.05
        )
        score = sum([ok_lift, ok_delta, ok_frac, ok_ep, ok_dump, ok_adv_dump])
        checks.append(
            {
                "asset": asset,
                "score": score,
                "ok": score >= 2,
                "lift": lift,
                "delta_m5_high_low": delta,
                "frac_adverse_micro": frac_micro,
                "micro_minus_spread_m5": ep_delta,
                "dump_minus_single_m5": dump_delta,
                "adverse_dump_frac": adv_dump,
                "nonadverse_dump_frac": non_dump,
            }
        )
    n_ok = sum(1 for c in checks if c.get("ok"))
    if n_ok >= 1 and any(c.get("score", 0) >= 3 for c in checks):
        verdict = "SUPPORTS_THESIS"
        promote = "Proceed to anti-concentration bakeoff arms (clip/trail/enter!=exit/ladder/tox-size)."
    elif n_ok >= 1:
        verdict = "WEAK_SUPPORT"
        promote = "Thesis directionally supported; bakeoff still warranted."
    else:
        verdict = "DOES_NOT_SUPPORT"
        promote = "Kill concentration framing; revisit generic tox/width."
    return {"verdict": verdict, "promote_note": promote, "per_asset": checks, "live_apply": False}


def write_md(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# Micro-range toxicity — empirics",
        "",
        f"Generated: `{payload['generated_at']}`",
        "",
        "## Thesis",
        "",
        "Adverse markouts come from **loading/unloading too much size in a tiny "
        "price band** (same-side bursts), not only from generic AS buffer width.",
        "",
        f"**Verdict:** `{payload['thesis']['verdict']}` — {payload['thesis']['promote_note']}",
        "",
        "- LIVE untouched (`LIVE_ORDERS` not modified).",
        "- Native ClickHouse driver only (no MCP).",
        "",
        "## Coverage",
        "",
        f"- Cutoff: `{CUTOFF}` UTC (post stink-quoter)",
        f"- Maker fills: **{payload['n_maker']}**; with m5: **{payload['n_with_m5']}**",
        "",
    ]
    for asset, s in payload["by_asset"].items():
        h = s.get("headline") or {}
        hv = s.get("high_vs_low_concentration") or {}
        av = s.get("adverse_vs_nonadverse_concentration") or {}
        ep = s.get("episodes") or {}
        at = s.get("adverse_pnl_attribution") or {}
        lines += [
            f"## {asset}",
            "",
            f"- n_maker={s.get('n_maker')} with_m5={s.get('n_with_m5')} notional=${s.get('notional', 0):.0f}",
            f"- maker m5={h.get('m5_mean')} m30={h.get('m30_mean')} win5={h.get('win5')}",
            f"- dump vs singleton m5 Δ={((s.get('dump_vs_singleton') or {}).get('delta_m5_dump_minus_single'))} "
            f"(dump_share_fills={((s.get('dump_vs_singleton') or {}).get('dump_share_of_fills'))})",
            f"- high-conc m5={((hv.get('high') or {}).get('m5_mean'))} vs low-conc m5={((hv.get('low') or {}).get('m5_mean'))} (Δ={hv.get('delta_m5_high_minus_low')})",
            f"- adverse fill mean conc 15s/5bps={((av.get('adverse') or {}).get('mean_conc_15s_5bps'))} vs nonadverse={((av.get('nonadverse') or {}).get('mean_conc_15s_5bps'))} (lift={av.get('conc_lift_adverse_over_non')})",
            f"- corr(conc, m5)={s.get('corr_conc_vs_m5')}",
            f"- micro episodes m5={((ep.get('micro_range_le_5bps') or {}).get('mean_m5'))} vs spread={((ep.get('spread_out_gt_5bps') or {}).get('mean_m5'))} (Δ={ep.get('micro_minus_spread_m5')})",
            f"- frac adverse proxy from micro episodes={at.get('frac_adverse_from_micro_eps')}; from top-20% micro={at.get('frac_adverse_from_top20pct_micro')}",
            "",
        ]
        tops = at.get("top_micro_episodes") or []
        if tops:
            lines += [
                "| side | fills | notional | range_bps | mean_m5 | m5_proxy |",
                "|------|------:|---------:|----------:|--------:|---------:|",
            ]
            for e in tops:
                lines.append(
                    f"| {e['side']} | {e['n_fills']} | {e['notional']} | {e['range_bps']} | {e['mean_m5']} | {e['m5_pnl_proxy']} |"
                )
            lines.append("")
    lines += [
        "## Definitions",
        "",
        "- **Concentration (15s / 5bps):** same-asset same-side fill notional within ±5 bps of fill mid and within ±15s.",
        "- **Micro episode:** same-side burst (gap ≤15s) with price range ≤5 bps and ≥2 fills.",
        "- **m5 pnl proxy:** Σ notional × markout_5s_bps / 1e4 (USD-ish).",
        "",
        "## Artifacts",
        "",
        "- `empirics_summary.json`",
        "- `empirics_XBT.png` / `empirics_ETH.png`",
        "- Bakeoff: see bakeoff section appended after sim run.",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    client = ch_client()
    df = load_fills(client)
    maker = df[df["src"] == "maker"].copy()
    print(f"fills={len(df)} maker={len(maker)}")

    by_asset: dict[str, dict[str, Any]] = {}
    for asset in ("XBT", "ETH"):
        print(f"=== empirics {asset} ===", flush=True)
        s = summarize_asset(maker, asset)
        plot_path = OUT / f"empirics_{asset}.png"
        if s.get("n_maker", 0) > 0:
            plot_asset(s, plot_path)
            print(f"wrote {plot_path}")
        s.pop("_frame", None)
        s.pop("_episodes", None)
        by_asset[asset] = s

    thesis = thesis_verdict(by_asset)
    payload = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "cutoff_utc": CUTOFF,
        "n_fills": int(len(df)),
        "n_maker": int(len(maker)),
        "n_with_m5": int(maker["markout_5s_bps"].notna().sum()),
        "params": {
            "time_windows_s": list(TIME_WINDOWS_S),
            "bps_bands": list(BPS_BANDS),
            "episode_gap_s": EPISODE_GAP_S,
            "episode_micro_bps": EPISODE_BPS,
            "top_episode_frac": TOP_EPISODE_FRAC,
        },
        "by_asset": by_asset,
        "thesis": thesis,
        "live_unchanged": True,
        "clickhouse_mcp": False,
    }
    json_path = OUT / "empirics_summary.json"
    json_path.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    md_path = OUT / "MICRO_RANGE_TOX.md"
    write_md(payload, md_path)
    (REPO / "research" / "MICRO_RANGE_TOX.md").write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"\nTHESIS: {thesis['verdict']}")
    print(json.dumps(thesis, indent=2))
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
