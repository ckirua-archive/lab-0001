"""Build the real causal Market Profile event catalogue."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mm_prof.research.market_profile_events import (
    EventHypothesis,
    build_profile_events_frame,
    make_event,
)
from mm_prof.research.profile_contracts import CONTRACT_VERSION, canonical_hash, load_study_config

UTC = timezone.utc


def _dt(value: int) -> datetime:
    return datetime.fromtimestamp(value / 1_000_000, tz=UTC)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _zone_events(snapshots, zones, states, config_hash: str):
    import polars as pl

    events = []
    first_touches = {
        str(row["zone_id"]): row
        for row in (
            states.filter(pl.col("first_touch_ts").is_not_null())
            .sort("zone_id", "known_ts", "sequence")
            .group_by("zone_id", maintain_order=True)
            .first()
            .iter_rows(named=True)
        )
    }
    first_full = {
        str(row["zone_id"]): row
        for row in (
            states.filter(pl.col("status") == "full")
            .sort("zone_id", "known_ts", "sequence")
            .group_by("zone_id", maintain_order=True)
            .first()
            .iter_rows(named=True)
        )
    }
    for zone in zones.iter_rows(named=True):
        zone_id = str(zone["zone_id"])
        first_touch = first_touches.get(zone_id)
        full = first_full.get(zone_id)
        center = (float(zone["price_low"]) + float(zone["price_high"])) / 2.0
        for track in ("scalp", "swing"):
            eligible = (
                snapshots.filter(
                    (pl.col("track") == track)
                    & (pl.col("event_ts") >= int(zone["known_ts"].timestamp() * 1e6))
                    & (
                        pl.col("event_ts")
                        < (
                            int(first_touch["first_touch_ts"].timestamp() * 1e6)
                            if first_touch is not None
                            else 2**63 - 1
                        )
                    )
                )
                .sort("event_ts")
                .head(1)
            )
            if eligible.height:
                snapshot = eligible.row(0, named=True)
                entry = float(snapshot["vwap"])
                direction = 1 if entry < center else -1
                event_ts = _dt(int(snapshot["event_ts"]))
                events.append(
                    make_event(
                        symbol=str(zone["symbol"]),
                        track=track,
                        zone_id=zone_id,
                        zone_type=str(zone["zone_type"]),
                        origin_id=str(zone["origin_id"]),
                        session_family=str(zone["session_family"]),
                        hypothesis=EventHypothesis.MAGNET,
                        source_ts=_dt(int(snapshot["source_ts"])),
                        known_ts=_dt(int(snapshot["known_ts"])),
                        event_ts=event_ts,
                        eligible_ts=event_ts,
                        direction=direction,
                        entry_price=entry,
                        zone_low=float(zone["price_low"]),
                        zone_high=float(zone["price_high"]),
                        tick_size=float(zone["tick_size"]),
                        touch_sequence=0,
                        config_hash=config_hash,
                        features={
                            "snapshot_hash": snapshot["snapshot_hash"],
                            "zone_known_ts": zone["known_ts"],
                            "zone_state": "active",
                        },
                    )
                )
        if first_touch is None:
            continue
        reason = str(first_touch["reason"])
        approached_from_below = "from_below" in reason
        approached_from_above = "from_above" in reason
        rejection_direction = -1 if approached_from_below else 1 if approached_from_above else (
            -1 if first_touch["remaining_low"] is not None else 1
        )
        touch_ts = first_touch["first_touch_ts"]
        entry = float(zone["price_low"] if approached_from_below else zone["price_high"])
        for track in ("scalp", "swing"):
            common = dict(
                symbol=str(zone["symbol"]),
                track=track,
                zone_id=zone_id,
                zone_type=str(zone["zone_type"]),
                origin_id=str(zone["origin_id"]),
                session_family=str(zone["session_family"]),
                source_ts=touch_ts,
                known_ts=first_touch["known_ts"],
                event_ts=first_touch["known_ts"],
                eligible_ts=zone["known_ts"],
                direction=rejection_direction,
                entry_price=entry,
                zone_low=float(zone["price_low"]),
                zone_high=float(zone["price_high"]),
                tick_size=float(zone["tick_size"]),
                touch_sequence=1,
                config_hash=config_hash,
                features={
                    "zone_state_event_id": first_touch["event_id"],
                    "touch_reason": reason,
                },
            )
            events.append(make_event(hypothesis=EventHypothesis.FIRST_TOUCH, **common))
            events.append(
                make_event(hypothesis=EventHypothesis.REJECTION_CANDIDATE, **common)
            )
            if full is not None and full["known_ts"] > first_touch["known_ts"]:
                acceptance_direction = -rejection_direction
                acceptance_entry = float(
                    zone["price_high"] if acceptance_direction > 0 else zone["price_low"]
                )
                events.append(
                    make_event(
                        **{
                            **common,
                            "hypothesis": EventHypothesis.ACCEPTANCE_BREAKOUT,
                            "source_ts": full["source_ts"],
                            "known_ts": full["known_ts"],
                            "event_ts": full["known_ts"],
                            "acceptance_known_ts": full["known_ts"],
                            "direction": acceptance_direction,
                            "entry_price": acceptance_entry,
                            "features": {
                                "zone_state_event_id": full["event_id"],
                                "confirmation": "observed_opposite_endpoint",
                            },
                        }
                    )
                )
    return events


def _ib_events(snapshots, config_hash: str, tick_size: float):
    import polars as pl

    events = []
    for row in (
        snapshots.filter(pl.col("ib_60_is_final"))
        .sort("session_id", "track", "event_ts")
        .unique(["session_id", "track"], keep="first", maintain_order=True)
        .iter_rows(named=True)
    ):
        event_ts = _dt(int(row["event_ts"]))
        for side, price in (
            ("upper", float(row["ib_60_high"])),
            ("lower", float(row["ib_60_low"])),
        ):
            entry = float(row["vwap"])
            direction = 1 if price > entry else -1
            zone_id = f"ib:{canonical_hash({'session_id': row['session_id'], 'side': side})[:24]}"
            events.append(
                make_event(
                    symbol=str(row["symbol"]),
                    track=str(row["track"]),
                    zone_id=zone_id,
                    zone_type="initial_balance",
                    origin_id=str(row["session_id"]),
                    session_family=str(row["session_family"]),
                    hypothesis=EventHypothesis.MAGNET,
                    source_ts=_dt(int(row["source_ts"])),
                    known_ts=_dt(int(row["known_ts"])),
                    event_ts=event_ts,
                    eligible_ts=_dt(int(row["ib_60_end_ts"])),
                    direction=direction,
                    entry_price=entry,
                    zone_low=price,
                    zone_high=price,
                    tick_size=tick_size,
                    touch_sequence=0,
                    config_hash=config_hash,
                    features={
                        "snapshot_hash": row["snapshot_hash"],
                        "ib_duration_minutes": 60,
                        "ib_side": side,
                    },
                )
            )
    return events


def build_event_artifact(
    *,
    snapshots_path: Path,
    zones_path: Path,
    states_path: Path,
    config_path: Path,
    output_path: Path,
    qa_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    import polars as pl

    config, config_hash = load_study_config(config_path)
    snapshots = pl.read_parquet(snapshots_path)
    zones = pl.read_parquet(zones_path)
    states = pl.read_parquet(states_path)
    events = _zone_events(snapshots, zones, states, config_hash)
    events += _ib_events(
        snapshots, config_hash, float(config["profile_zones"]["tick_size"])
    )
    frame = build_profile_events_frame(events).sort("event_ts", "event_id")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    frame.write_parquet(temporary, compression="zstd", statistics=True)
    temporary.replace(output_path)
    qa = {
        "schema_version": "market_profile.events_qa.v1",
        "rows": frame.height,
        "counts_by_family": frame.group_by("event_family").len().sort("event_family").to_dicts(),
        "counts_by_track": frame.group_by("track").len().sort("track").to_dicts(),
        "duplicate_event_ids": frame.group_by("event_id").len().filter(pl.col("len") > 1).height,
        "temporal_violations": frame.filter(
            (pl.col("source_ts") > pl.col("known_ts"))
            | (pl.col("known_ts") > pl.col("event_ts"))
            | (pl.col("eligible_ts") > pl.col("event_ts"))
            | (
                pl.col("acceptance_known_ts").is_not_null()
                & (pl.col("acceptance_known_ts") > pl.col("event_ts"))
            )
        ).height,
    }
    _write_json(qa_path, qa)
    manifest = {
        "schema_version": "market_profile.events_manifest.v1",
        "contract_version": CONTRACT_VERSION,
        "code_version": "build_profile_events.v1",
        "config_hash": config_hash,
        "input_hashes": {
            str(snapshots_path): _sha256(snapshots_path),
            str(zones_path): _sha256(zones_path),
            str(states_path): _sha256(states_path),
        },
        "output_hash": _sha256(output_path),
        "research_status": "development",
        "qa": qa,
    }
    _write_json(manifest_path, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    result = build_event_artifact(
        snapshots_path=root / "data/research/market_profile/profile_snapshots.parquet",
        zones_path=root / "data/research/market_profile/zone_definitions.parquet",
        states_path=root / "data/research/market_profile/zone_state_history.parquet",
        config_path=root / "configs/market_profile_study_v1.toml",
        output_path=root / "data/research/market_profile/profile_events.parquet",
        qa_path=root / "data/research/profile_events_v1_qa.json",
        manifest_path=root / "data/research/market_profile/profile_events.manifest.json",
    )
    print(json.dumps(result["qa"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
