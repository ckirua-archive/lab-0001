#!/usr/bin/env python3
"""Fetch / cache account fee tiers for HIP-3 × Kraken research.

Does **not** enable LIVE OE. Captures real schedule + account rates when
credentials exist; otherwise writes conservative defaults labeled
``source=conservative_default``.

Env (any of):
  HIP3_USER / HL_USER                 — address for Hyperliquid ``userFees``
  KRAKEN_RO_KEY + KRAKEN_RO_SECRET    — preferred for fee volumes (read-only)
  KRAKEN_KEY + KRAKEN_SECRET          — Futures fallback

Optional overrides (bps) still honored by ``FeeSchedule.from_env``:
  HIP3_KRAKEN_ARB_KRAKEN_MAKER_BPS, HIP3_KRAKEN_ARB_KRAKEN_TAKER_BPS,
  HIP3_KRAKEN_ARB_HIP3_MAKER_BPS, HIP3_KRAKEN_ARB_HIP3_TAKER_BPS,
  HIP3_KRAKEN_ARB_RESIDUAL_EDGE_BPS

Usage:
  cd /home/dev/dev/lab/quant/python/strategies
  set -a; source ~/.env; set +a
  python3 hip3_kraken_arb/research/fetch_account_fees.py
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STRAT = ROOT.parent
if str(STRAT) not in sys.path:
    sys.path.insert(0, str(STRAT))

from hip3_kraken_arb.strategy.fees import (  # noqa: E402
    DEFAULT_HIP3_MAKER_BPS,
    DEFAULT_HIP3_TAKER_BPS,
    DEFAULT_KRAKEN_MAKER_BPS,
    DEFAULT_KRAKEN_TAKER_BPS,
    FeeSchedule,
)

OUT = Path(__file__).resolve().parent / "out"
CACHE = Path(__file__).resolve().parent / "cache" / "fees"
UA = "hip3-kraken-arb-fees/0.1"
HL_INFO = "https://api.hyperliquid.xyz/info"
KRAKEN_HOST = "https://futures.kraken.com"


def _load_dotenv() -> None:
    env_path = Path.home() / ".env"
    if not env_path.is_file():
        return
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'").strip('"'))
    except OSError:
        pass


def _post_json(url: str, payload: dict[str, Any], *, timeout: float = 20.0) -> Any:
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": UA},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _get_json(url: str, *, timeout: float = 20.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _kraken_creds() -> tuple[str, str, str] | None:
    pairs = (
        ("KRAKEN_RO_KEY", "KRAKEN_RO_SECRET"),
        ("KRAKEN_KEY", "KRAKEN_SECRET"),
        ("KRAKEN_FUTURES_API_KEY", "KRAKEN_FUTURES_API_SECRET"),
    )
    for kn, sn in pairs:
        k = os.environ.get(kn, "").strip()
        s = os.environ.get(sn, "").strip()
        if k and s:
            return k, s, f"{kn}/{sn}"
    return None


def _kraken_sign(secret_b64: str, postdata: str, nonce: str, url_path: str) -> str:
    sign_path = url_path.removeprefix("/derivatives")
    preimage = (postdata + nonce + sign_path).encode("utf-8")
    digest = hashlib.sha256(preimage).digest()
    mac = hmac.new(base64.b64decode(secret_b64), digest, hashlib.sha512)
    return base64.b64encode(mac.digest()).decode("utf-8")


def _kraken_private_get(path: str, key: str, secret: str) -> dict[str, Any]:
    nonce = str(int(time.time() * 1000))
    authent = _kraken_sign(secret, "", nonce, path)
    req = urllib.request.Request(
        KRAKEN_HOST + path,
        headers={
            "APIKey": key,
            "Nonce": nonce,
            "Authent": authent,
            "User-Agent": UA,
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=25.0) as resp:
        return json.loads(resp.read().decode())


def fetch_kraken_public_schedules() -> dict[str, Any]:
    return _get_json(f"{KRAKEN_HOST}/derivatives/api/v3/feeschedules")


def fetch_kraken_volumes(key: str, secret: str) -> dict[str, Any]:
    return _kraken_private_get("/derivatives/api/v3/feeschedules/volumes", key, secret)


def _tier_for_volume(schedule: dict[str, Any], volume_usd: float) -> dict[str, Any] | None:
    tiers = list(schedule.get("tiers") or [])
    if not tiers:
        return None
    # tiers sorted by usdVolume ascending; pick highest tier whose cutoff <= volume
    eligible = [t for t in tiers if float(t.get("usdVolume") or 0.0) <= float(volume_usd)]
    return eligible[-1] if eligible else tiers[0]


def resolve_kraken_tier(
    schedules_payload: dict[str, Any],
    volumes_payload: dict[str, Any] | None,
    *,
    prefer_name_substr: str = "MTF Linear",
) -> dict[str, Any]:
    schedules = list(schedules_payload.get("feeSchedules") or [])
    volumes = (volumes_payload or {}).get("volumesByFeeSchedule") or {}
    chosen = None
    for s in schedules:
        name = str(s.get("name") or "")
        if prefer_name_substr.lower() in name.lower():
            chosen = s
            break
    if chosen is None and schedules:
        chosen = schedules[0]
    if chosen is None:
        return {
            "ok": False,
            "reason": "no feeSchedules",
            "maker_bps": DEFAULT_KRAKEN_MAKER_BPS,
            "taker_bps": DEFAULT_KRAKEN_TAKER_BPS,
            "source": "conservative_default",
        }
    uid = str(chosen.get("uid") or "")
    vol = float(volumes.get(uid) or 0.0) if volumes else 0.0
    tier = _tier_for_volume(chosen, vol)
    if not tier:
        return {
            "ok": False,
            "reason": "empty tiers",
            "maker_bps": DEFAULT_KRAKEN_MAKER_BPS,
            "taker_bps": DEFAULT_KRAKEN_TAKER_BPS,
            "source": "conservative_default",
            "schedule_name": chosen.get("name"),
            "schedule_uid": uid,
            "volume_usd": vol,
        }
    # Kraken reports makerFee/takerFee as percent (0.02 = 2 bps).
    maker_bps = float(tier["makerFee"]) * 100.0
    taker_bps = float(tier["takerFee"]) * 100.0
    return {
        "ok": True,
        "schedule_name": chosen.get("name"),
        "schedule_uid": uid,
        "volume_usd": vol,
        "tier_usd_volume": float(tier.get("usdVolume") or 0.0),
        "maker_bps": maker_bps,
        "taker_bps": taker_bps,
        "source": "kraken_feeschedules+volumes" if volumes_payload else "kraken_feeschedules_tier0_assumed",
        "authenticated_volume": volumes_payload is not None,
    }


def fetch_hl_user_fees(user: str) -> dict[str, Any]:
    return _post_json(HL_INFO, {"type": "userFees", "user": user})


def fetch_hip3_growth_flags(*, dex: str = "xyz") -> dict[str, Any]:
    meta, _ctx = _post_json(HL_INFO, {"type": "metaAndAssetCtxs", "dex": dex})
    out: dict[str, Any] = {}
    for m in meta.get("universe") or []:
        name = str(m.get("name") or "")
        if ":" not in name:
            continue
        und = name.split(":", 1)[-1].upper()
        out[und] = {
            "name": name,
            "growthMode": m.get("growthMode"),
            "deployerFeeScale": m.get("deployerFeeScale"),
            "szDecimals": m.get("szDecimals"),
            "maxLeverage": m.get("maxLeverage"),
        }
    return out


def resolve_hip3_fees(
    user_fees: dict[str, Any] | None,
    growth: dict[str, Any],
    *,
    sample_underlying: str = "AAPL",
) -> dict[str, Any]:
    """Map HL userFees + HIP-3 growth/deployer scale into research bps.

    Conservative research default remains 3/9 unless account rates are
    captured. When ``userFees`` exists we convert userAdd/userCross rates
    (fraction of notional) to bps, then apply documented HIP-3 scale:

      scaleIfHip3 = deployerFeeScale + 1   if deployerFeeScale < 1
                  = deployerFeeScale * 2   otherwise
      growthModeScale = 0.1 if growthMode enabled else 1.0

    We **label** growth application; bakeoff still defaults to non-discounted
    conservative schedule unless ``--apply-captured`` is passed.
    """
    g = growth.get(sample_underlying.upper()) or {}
    try:
        deployer_scale = float(g.get("deployerFeeScale") or 1.0)
    except (TypeError, ValueError):
        deployer_scale = 1.0
    growth_on = str(g.get("growthMode") or "").lower() in ("enabled", "true", "1")
    if deployer_scale < 1.0:
        scale_hip3 = deployer_scale + 1.0
    else:
        scale_hip3 = deployer_scale * 2.0
    growth_scale = 0.1 if growth_on else 1.0

    if not user_fees:
        return {
            "ok": False,
            "reason": "no userFees (set HIP3_USER or HL_USER)",
            "maker_bps": DEFAULT_HIP3_MAKER_BPS,
            "taker_bps": DEFAULT_HIP3_TAKER_BPS,
            "maker_bps_with_growth": DEFAULT_HIP3_MAKER_BPS * growth_scale * scale_hip3 / 2.0,
            "taker_bps_with_growth": DEFAULT_HIP3_TAKER_BPS * growth_scale * scale_hip3 / 2.0,
            "source": "conservative_default",
            "sample_underlying": sample_underlying,
            "growthMode": g.get("growthMode"),
            "deployerFeeScale": g.get("deployerFeeScale"),
            "scale_hip3": scale_hip3,
            "growth_scale": growth_scale,
        }

    # userAddRate / userCrossRate are fractions of notional (e.g. 0.0001425 = 1.425 bps)
    add = float(user_fees.get("userAddRate") or 0.0)
    cross = float(user_fees.get("userCrossRate") or 0.0)
    base_maker_bps = add * 10_000.0
    base_taker_bps = cross * 10_000.0
    # Apply HIP-3 scale + growth on top of account base rates (HL fee formula).
    maker_hip3 = base_maker_bps * scale_hip3 * growth_scale
    taker_hip3 = base_taker_bps * scale_hip3 * growth_scale
    return {
        "ok": True,
        "user_add_rate": add,
        "user_cross_rate": cross,
        "base_maker_bps": base_maker_bps,
        "base_taker_bps": base_taker_bps,
        "maker_bps": maker_hip3,
        "taker_bps": taker_hip3,
        "maker_bps_no_growth": base_maker_bps * scale_hip3,
        "taker_bps_no_growth": base_taker_bps * scale_hip3,
        "activeReferralDiscount": user_fees.get("activeReferralDiscount"),
        "activeStakingDiscount": user_fees.get("activeStakingDiscount"),
        "source": "hl_userFees+hip3_scale",
        "sample_underlying": sample_underlying,
        "growthMode": g.get("growthMode"),
        "deployerFeeScale": g.get("deployerFeeScale"),
        "scale_hip3": scale_hip3,
        "growth_scale": growth_scale,
    }


def build_report(*, apply_captured: bool = False, sample: str = "AAPL") -> dict[str, Any]:
    _load_dotenv()
    gaps: list[str] = []
    kraken_schedules: dict[str, Any] | None = None
    kraken_volumes: dict[str, Any] | None = None
    try:
        kraken_schedules = fetch_kraken_public_schedules()
    except Exception as exc:  # noqa: BLE001
        gaps.append(f"kraken_feeschedules_failed: {exc}")
    creds = _kraken_creds()
    if creds:
        key, secret, src = creds
        try:
            kraken_volumes = fetch_kraken_volumes(key, secret)
        except Exception as exc:  # noqa: BLE001
            gaps.append(f"kraken_volumes_failed ({src}): {exc}")
    else:
        gaps.append(
            "kraken_auth_missing: set KRAKEN_RO_KEY/KRAKEN_RO_SECRET "
            "(or KRAKEN_KEY/KRAKEN_SECRET)"
        )

    kraken_tier = (
        resolve_kraken_tier(kraken_schedules, kraken_volumes)
        if kraken_schedules
        else {
            "ok": False,
            "maker_bps": DEFAULT_KRAKEN_MAKER_BPS,
            "taker_bps": DEFAULT_KRAKEN_TAKER_BPS,
            "source": "conservative_default",
            "reason": "no schedules",
        }
    )

    hl_user = (os.environ.get("HIP3_USER") or os.environ.get("HL_USER") or "").strip()
    user_fees: dict[str, Any] | None = None
    if hl_user:
        try:
            user_fees = fetch_hl_user_fees(hl_user)
        except Exception as exc:  # noqa: BLE001
            gaps.append(f"hl_userFees_failed: {exc}")
    else:
        gaps.append("hl_user_missing: set HIP3_USER or HL_USER (0x address)")

    growth: dict[str, Any] = {}
    try:
        growth = fetch_hip3_growth_flags()
    except Exception as exc:  # noqa: BLE001
        gaps.append(f"hip3_growth_meta_failed: {exc}")

    hip3 = resolve_hip3_fees(user_fees, growth, sample_underlying=sample)

    conservative = FeeSchedule()
    if apply_captured and kraken_tier.get("ok") and hip3.get("ok"):
        research = FeeSchedule(
            kraken_maker_bps=float(kraken_tier["maker_bps"]),
            kraken_taker_bps=float(kraken_tier["taker_bps"]),
            hip3_maker_bps=float(hip3["maker_bps"]),
            hip3_taker_bps=float(hip3["taker_bps"]),
        )
        schedule_label = "captured_account"
    else:
        research = conservative
        schedule_label = "conservative_default_labeled"

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "live_orders": False,
        "gaps": gaps,
        "kraken": kraken_tier,
        "hip3": hip3,
        "hip3_growth_sample_count": len(growth),
        "research_schedule_label": schedule_label,
        "research_fees": asdict(research),
        "conservative_defaults": asdict(conservative),
        "note": (
            "Bakeoff / sims keep conservative_default unless --apply-captured. "
            "Growth-mode HIP-3 discounts are captured for transparency but are "
            "not assumed in OOS tables."
        ),
        "env_required": {
            "hl_userFees": ["HIP3_USER", "HL_USER"],
            "kraken_volumes": [
                "KRAKEN_RO_KEY",
                "KRAKEN_RO_SECRET",
                "KRAKEN_KEY",
                "KRAKEN_SECRET",
            ],
            "optional_bps_overrides": [
                "HIP3_KRAKEN_ARB_KRAKEN_MAKER_BPS",
                "HIP3_KRAKEN_ARB_KRAKEN_TAKER_BPS",
                "HIP3_KRAKEN_ARB_HIP3_MAKER_BPS",
                "HIP3_KRAKEN_ARB_HIP3_TAKER_BPS",
                "HIP3_KRAKEN_ARB_RESIDUAL_EDGE_BPS",
            ],
        },
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fetch/cache HIP-3 × Kraken account fees")
    p.add_argument("--apply-captured", action="store_true", help="use captured rates in research_fees")
    p.add_argument("--sample", default="AAPL", help="HIP-3 underlying for growthMode sample")
    p.add_argument("--out-dir", type=Path, default=OUT)
    args = p.parse_args(argv)

    report = build_report(apply_captured=bool(args.apply_captured), sample=str(args.sample))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = args.out_dir / f"account_fees_{ts}.json"
    latest = args.out_dir / "account_fees_latest.json"
    cache_dest = CACHE / "account_fees_latest.json"
    text = json.dumps(report, indent=2, default=str)
    dest.write_text(text, encoding="utf-8")
    latest.write_text(text, encoding="utf-8")
    cache_dest.write_text(text, encoding="utf-8")

    print(
        json.dumps(
            {
                "wrote": str(dest),
                "latest": str(latest),
                "label": report["research_schedule_label"],
                "kraken_source": (report.get("kraken") or {}).get("source"),
                "hip3_source": (report.get("hip3") or {}).get("source"),
                "gaps": report.get("gaps"),
                "research_fees": report.get("research_fees"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
