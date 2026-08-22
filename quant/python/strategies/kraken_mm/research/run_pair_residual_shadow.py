"""Research shadow for kalman_sleeve_ou pair residual epoch.

Replays BTC/ETH mids + synthetic MM inventory, publishes worsen-only
``pair_residual_epoch.json`` each bar, logs backstop clips (no live OE).

Compares residual metrics to creative-round ``kalman_sleeve_ou`` claims.

Usage::

    python3 -m kraken_mm.research.run_pair_residual_shadow --days 3
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from kraken_mm.research.run_pair_inventory_diagnostics import (
    OUT_DIR,
    align_bars,
    fetch_binance_klines,
)
from kraken_mm.research.run_pair_inventory_bakeoff import (
    CLIP_USD,
    HARD_USD,
    INV_SHOCK_USD,
    MAKER_FEE_BPS,
    SOFT_USD,
    _apply_hedge_clip,
)
from kraken_mm.research.run_pair_inventory_creative import (
    BACKSTOP_BR_MULT,
    SKEW_FILL_FRAC,
)
from kraken_mm.strategy.pair_residual import (
    DEFAULT_BR_USD,
    KalmanBeta,
    ResidualOU,
    compute_kalman_sleeve_ou_epoch,
    epoch_path,
    write_epoch,
)

CREATIVE_JSON = OUT_DIR / "creative_round_summary.json"


def _load_creative_kalman() -> dict[str, Any] | None:
    if not CREATIVE_JSON.exists():
        return None
    raw = json.loads(CREATIVE_JSON.read_text())
    for row in raw.get("table") or []:
        if row.get("name") == "kalman_sleeve_ou":
            return {"row": row, "span_h": raw.get("span_h"), "generated_at": raw.get("generated_at")}
    return None


def run_shadow(*, days: float = 3.0, seed: int = 42, write_epoch_every: int = 1) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    minutes = max(120, int(days * 24 * 60))
    btc = fetch_binance_klines("BTCUSDT", limit=min(minutes, 10000))
    eth = fetch_binance_klines("ETHUSDT", limit=min(minutes, 10000))
    ts, pb, pe = align_bars(btc, eth)
    if len(ts) < 200:
        raise RuntimeError("insufficient aligned bars for shadow replay")

    rng = np.random.default_rng(seed)
    kalman = KalmanBeta()
    ou = ResidualOU(maxlen=80)
    Br = DEFAULT_BR_USD
    db = de = 0.0
    prev_pb, prev_pe = float(pb[0]), float(pe[0])

    resid = np.zeros(len(ts))
    corr = np.zeros(len(ts))
    n_clip = n_skew = 0
    skew_turn = clip_turn = 0.0
    fees_clip = fees_mm = 0.0
    skew_dabs = clip_dabs = 0.0
    building_in_band = in_band = 0
    epoch_i = 0
    sample_logs: list[str] = []
    last_ep_path = epoch_path()

    for i in range(len(ts)):
        # returns for Kalman
        if i > 0:
            rb = math.log(float(pb[i]) / prev_pb) if prev_pb > 0 else 0.0
            re = math.log(float(pe[i]) / prev_pe) if prev_pe > 0 else 0.0
        else:
            rb = re = 0.0
        beta = kalman.update(rb, re) if i > 0 else kalman.x
        r_pre = de - beta * db
        kappa = ou.push(r_pre)

        # Natural MM adverse fills
        shock_b = INV_SHOCK_USD * (0.25 + 35.0 * abs(rb))
        shock_e = INV_SHOCK_USD * (0.25 + 35.0 * abs(re))
        dep_b = math.copysign(shock_b, rb if rb != 0 else 1.0) + float(rng.normal(0, INV_SHOCK_USD * 0.12))
        dep_e = math.copysign(shock_e, re if re != 0 else 1.0) + float(rng.normal(0, INV_SHOCK_USD * 0.12))
        db0, de0 = db, de
        db = float(np.clip(db + dep_b, -SOFT_USD, SOFT_USD))
        de = float(np.clip(de + dep_e, -SOFT_USD, SOFT_USD))
        fees_mm += (abs(db - db0) + abs(de - de0)) * MAKER_FEE_BPS * 1e-4
        growing = abs(db) + abs(de) > abs(db0) + abs(de0) + 1e-9

        # Publish epoch (what dual MM would read)
        ep = compute_kalman_sleeve_ou_epoch(
            delta_btc_usd=db,
            delta_eth_usd=de,
            beta=beta,
            kappa_ou=kappa,
            Br_usd=Br,
            backstop_mult=BACKSTOP_BR_MULT,
            ts_unix=float(ts[i]),
            epoch=epoch_i,
            shadow=True,
        )
        if i % max(1, write_epoch_every) == 0:
            last_ep_path = write_epoch(ep)
            epoch_i += 1

        if len(sample_logs) < 5 or (ep.backstop_clip and len(sample_logs) < 12):
            xbt = ep.units["XBT"]
            eth_u = ep.units["ETH"]
            sample_logs.append(
                f"shadow epoch={ep.epoch} ts={ep.ts_unix:.0f} beta={ep.beta:.3f} "
                f"kappa={ep.kappa_ou:.3f} r={ep.residual_usd:.2f} Br={ep.Br_usd:.1f} "
                f"backstop={int(ep.backstop_clip)} "
                f"XBT_skew_bps={xbt.portfolio_skew_bps:.2f} "
                f"ETH_skew_bps={eth_u.portfolio_skew_bps:.2f} "
                f"XBT_prefer={xbt.prefer_side} ETH_prefer={eth_u.prefer_side}"
            )

        # Apply skew-directed MM fills from published epoch (construction)
        r_mid = de - beta * db
        if abs(ep.units["XBT"].portfolio_skew_bps) + abs(ep.units["ETH"].portfolio_skew_bps) > 1e-9:
            pressure = min(1.5, abs(r_mid) / max(Br, 1e-9))
            strength = 0.6 + 1.8 * kappa
            fill = SKEW_FILL_FRAC * INV_SHOCK_USD * pressure * strength
            skew_db = skew_de = 0.0
            if r_mid > 0:
                skew_db = fill
                skew_de = -0.5 * fill
            elif r_mid < 0:
                skew_db = -fill
                skew_de = 0.5 * fill
            if db * skew_db > 0 and abs(db) > 0.85 * SOFT_USD:
                skew_db *= 0.25
            if de * skew_de > 0 and abs(de) > 0.85 * SOFT_USD:
                skew_de *= 0.25
            nb = float(np.clip(db + skew_db, -HARD_USD, HARD_USD))
            ne = float(np.clip(de + skew_de, -HARD_USD, HARD_USD))
            if abs(nb - db) + abs(ne - de) > 1e-9:
                n_skew += 1
                skew_turn += abs(nb - db) + abs(ne - de)
                fees_mm += (abs(nb - db) + abs(ne - de)) * MAKER_FEE_BPS * 1e-4
                r_after = ne - beta * nb
                skew_dabs += max(0.0, abs(r_mid) - abs(r_after))
                db, de = nb, ne

        r_post = de - beta * db
        # Backstop clip log + synthetic apply (shadow only)
        if ep.backstop_clip:
            target = ep.backstop_target_usd
            nb, ne, traded = _apply_hedge_clip(
                db, de, beta=beta, target_r=target, max_clip=CLIP_USD, prefer_btc=True
            )
            nb = float(np.clip(nb, -HARD_USD, HARD_USD))
            ne = float(np.clip(ne, -HARD_USD, HARD_USD))
            if traded > 0:
                n_clip += 1
                clip_turn += traded
                fees_clip += traded * MAKER_FEE_BPS * 1e-4
                clip_dabs += max(0.0, abs(r_post) - abs(ne - beta * nb))
                db, de = nb, ne

        r = de - beta * db
        resid[i] = r
        stress = max(1.25, abs(beta))
        corr[i] = db + stress * de
        if abs(r) <= Br:
            in_band += 1
            if growing or n_skew > 0:
                building_in_band += 1

        prev_pb, prev_pe = float(pb[i]), float(pe[i])

    n = len(ts)
    total_red = skew_dabs + clip_dabs
    metrics = {
        "resid_path_vol": float(np.std(np.diff(resid))),
        "peak_abs_corr_delta": float(np.max(np.abs(corr))),
        "mean_abs_residual": float(np.mean(np.abs(resid))),
        "time_in_band_Br": float(in_band / n),
        "time_building_in_band": float(building_in_band / n),
        "fee_drag_clips": float(fees_clip),
        "fee_drag_mm": float(fees_mm),
        "n_clip_bars": n_clip,
        "n_skew_fill_bars": n_skew,
        "skew_turnover": float(skew_turn),
        "clip_turnover": float(clip_turn),
        "resid_reduction_from_skew_frac": float(skew_dabs / total_red) if total_red > 1e-9 else 0.0,
        "resid_reduction_from_clips_frac": float(clip_dabs / total_red) if total_red > 1e-9 else 0.0,
        "max_abs_residual": float(np.max(np.abs(resid))),
        "final_beta": float(kalman.x),
        "epochs_written": epoch_i,
    }

    creative = _load_creative_kalman()
    compare: dict[str, Any] = {"creative_available": creative is not None}
    kill = False
    reasons: list[str] = []
    if creative:
        crow = creative["row"]
        # Relative divergence gates
        def rel(a: float, b: float) -> float:
            return abs(a - b) / max(abs(b), 1e-9)

        checks = {
            "resid_path_vol": (metrics["resid_path_vol"], crow["resid_path_vol"], 0.35),
            "n_clip_bars": (float(metrics["n_clip_bars"]), float(crow["n_clip_bars"]), 2.0),  # both ~0
            "resid_reduction_from_skew_frac": (
                metrics["resid_reduction_from_skew_frac"],
                crow["resid_reduction_from_skew_frac"],
                0.25,
            ),
            "time_building_in_band": (
                metrics["time_building_in_band"],
                crow["time_building_in_band"],
                0.25,
            ),
        }
        for name, (a, b, tol) in checks.items():
            # for near-zero clips, absolute ok if both <= 5
            if name == "n_clip_bars" and a <= 5 and b <= 5:
                reasons.append(f"OK {name}: shadow={a:.0f} creative={b:.0f} (both near-zero)")
                continue
            rerr = rel(a, b)
            ok = rerr <= tol
            reasons.append(
                f"{'OK' if ok else 'DIVERGE'} {name}: shadow={a:.4f} creative={b:.4f} rel={rerr:.2%}"
            )
            if not ok:
                kill = True
        # qualitative: skew-dominated
        if metrics["resid_reduction_from_skew_frac"] < 0.70:
            kill = True
            reasons.append("KILL: skew_frac < 0.70 — shadow not pair-via-MM")
        if metrics["n_clip_bars"] > 50:
            kill = True
            reasons.append("KILL: too many backstop clips for kalman_sleeve_ou shadow")

    verdict = "shadow_kill_diverged" if kill else "shadow_ok_matches_creative"
    if not creative:
        verdict = "shadow_ok_no_creative_baseline"
        reasons.append("creative_round_summary.json missing kalman row")

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "policy": "kalman_sleeve_ou",
        "framing": "pair inventory via MM; worsen-only epoch; clips=backstop log only",
        "live_oe": False,
        "span_h": float((ts[-1] - ts[0]) / 3600.0),
        "n_bars": n,
        "epoch_path": str(last_ep_path),
        "metrics": metrics,
        "creative_compare": compare,
        "creative_row": None if not creative else creative["row"],
        "verdict": verdict,
        "reasons": reasons,
        "sample_log_lines": sample_logs,
        "consumer_contract": {
            "env_enable": "KRAKEN_MM_PAIR_RESIDUAL=1",
            "env_epoch": "KRAKEN_MM_PAIR_EPOCH=~/.local/state/kraken-mm/pair_residual_epoch.json",
            "env_br": "KRAKEN_MM_PAIR_BR_USD=70",
            "env_backstop": "KRAKEN_MM_PAIR_BACKSTOP_MULT=1.75",
            "env_skew_max": "KRAKEN_MM_PAIR_SKEW_MAX_BPS=12",
            "message_keys": [
                "beta",
                "kappa_ou",
                "residual_usd",
                "Br_usd",
                "backstop_clip",
                "units.XBT.portfolio_skew_bps",
                "units.ETH.portfolio_skew_bps",
                "units.*.worsen_bid/ask",
                "units.*.early_soft_frac_boost",
            ],
            "dual_instance": (
                "kraken-mm (XBT) and kraken-mm-eth (ETH) each read epoch each poll; "
                "add units[und].portfolio_skew_bps to local portfolio_skew (worsen-only "
                "via existing _worsen_only_shift / light_reservation); ignore backstop_clip "
                "for OE until paper promote — shadow only logs clip intent."
            ),
            "paper_promote_bar": (
                "Wire into paper MM when: (1) shadow_ok vs creative, (2) dual paper "
                "soak ≥48h with LIVE_ORDERS=0, (3) residual in-band ≥90%, clip bars "
                "<1% of epochs, no shared_risk hard latch increase."
            ),
        },
    }

    (OUT_DIR / "shadow_kalman_sleeve_ou_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )

    md = [
        "# Shadow — kalman_sleeve_ou pair residual epoch",
        "",
        f"Generated: `{summary['generated_at']}`",
        "",
        "**LIVE_OE: no.** Research shadow only.",
        "",
        f"**Verdict: `{verdict}`**",
        "",
        f"Epoch path: `{last_ep_path}`",
        f"Replay span: `{summary['span_h']:.2f}h` n=`{n}`",
        "",
        "## Metrics",
        "",
        "| metric | shadow | creative kalman |",
        "|--------|-------:|----------------:|",
    ]
    crow = creative["row"] if creative else {}
    for k in (
        "resid_path_vol",
        "peak_abs_corr_delta",
        "mean_abs_residual",
        "time_in_band_Br",
        "time_building_in_band",
        "n_clip_bars",
        "n_skew_fill_bars",
        "resid_reduction_from_skew_frac",
        "fee_drag_clips",
    ):
        md.append(
            f"| `{k}` | {metrics.get(k)} | {crow.get(k, '—')} |"
        )
    md += ["", "## Compare reasons", ""]
    for r in reasons:
        md.append(f"- {r}")
    md += ["", "## Example log lines", "", "```"]
    md.extend(sample_logs[:8])
    md += ["```", "", "## Consumer contract (future dual MM)", ""]
    cc = summary["consumer_contract"]
    md.append(f"- Enable: `{cc['env_enable']}`")
    md.append(f"- Epoch: `{cc['env_epoch']}`")
    md.append(f"- Dual instance: {cc['dual_instance']}")
    md.append(f"- Paper promote bar: {cc['paper_promote_bar']}")
    md += [
        "",
        "## Code paths",
        "",
        "- `kraken_mm/strategy/pair_residual.py` — Kalman/OU + epoch schema + write/read",
        "- `kraken_mm/research/run_pair_residual_shadow.py` — this shadow replay",
        "- Future hook: `runner` poll reads `read_epoch()` → add skew to engine config",
        "",
    ]
    (OUT_DIR / "SHADOW_KALMAN_SLEEVE_OU.md").write_text("\n".join(md) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--days", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--write-epoch-every", type=int, default=1)
    args = p.parse_args(argv)
    summary = run_shadow(
        days=float(args.days),
        seed=int(args.seed),
        write_epoch_every=int(args.write_epoch_every),
    )
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
