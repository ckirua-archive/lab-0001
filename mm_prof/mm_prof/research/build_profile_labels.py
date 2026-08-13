"""Build scalp and swing labels from strictly-future ordered trade prints."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import fields
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from mm_prof.research.market_profile_events import EventHypothesis, ProfileEvent
from mm_prof.research.profile_contracts import CONTRACT_VERSION, load_study_config
from mm_prof.research.profile_labels import build_profile_labels_frame, label_event_arrays

UTC = timezone.utc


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


def _profile_event(row: dict[str, Any]) -> ProfileEvent:
    return ProfileEvent(
        **{
            name: (
                EventHypothesis(row[name])
                if name == "hypothesis"
                else row[name]
            )
            for name in (field.name for field in fields(ProfileEvent))
        }
    )


def build_label_artifact(
    *,
    events_path: Path,
    trades_path: Path,
    config_path: Path,
    output_path: Path,
    qa_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    import polars as pl

    config, config_hash = load_study_config(config_path)
    label_config = config["profile_labels"]
    events_frame = pl.read_parquet(events_path).sort("event_ts", "event_id")
    events = [_profile_event(row) for row in events_frame.iter_rows(named=True)]
    tape_end_us = int(
        pl.scan_parquet(trades_path).select(pl.col("ts").max()).collect().item()
    )
    tape_end = datetime.fromtimestamp(tape_end_us / 1_000_000, tz=UTC)
    by_day: dict[datetime, list[ProfileEvent]] = {}
    for event in events:
        day = event.event_ts.replace(hour=0, minute=0, second=0, microsecond=0)
        by_day.setdefault(day, []).append(event)
    labels = []
    for day, day_events in sorted(by_day.items()):
        maximum = max(
            int(
                label_config[
                    "scalp_horizon_minutes"
                    if event.track == "scalp"
                    else "swing_horizon_minutes"
                ]
            )
            for event in day_events
        )
        start_us = int(day.timestamp() * 1_000_000)
        end_us = int((day + timedelta(days=1, minutes=maximum)).timestamp() * 1_000_000)
        tape = (
            pl.scan_parquet(trades_path)
            .filter((pl.col("ts") >= start_us) & (pl.col("ts") <= end_us))
            .select("ts", "price", "trade_id")
            .sort("ts", "trade_id")
            .collect(engine="streaming")
        )
        timestamps = tape["ts"].to_numpy()
        prices = tape["price"].to_numpy()
        sequences = tape["trade_id"].to_numpy()
        for event in day_events:
            minutes = int(
                label_config[
                    "scalp_horizon_minutes"
                    if event.track == "scalp"
                    else "swing_horizon_minutes"
                ]
            )
            label = label_event_arrays(
                event,
                timestamps_us=timestamps,
                prices=prices,
                sequences=sequences,
                horizon=timedelta(minutes=minutes),
                tape_end_ts=tape_end,
                round_trip_cost_bps=float(label_config["round_trip_cost_bps"]),
                acceptance_confirmation_trades=int(
                    config["profile_events"]["acceptance_confirmation_trades"]
                ),
            )
            if label is not None:
                labels.append(label)
    frame = build_profile_labels_frame(labels)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    frame.write_parquet(temporary, compression="zstd", statistics=True)
    temporary.replace(output_path)
    qa = {
        "schema_version": "market_profile.event_labels_qa.v1",
        "rows": frame.height,
        "events_without_future_print": len(events) - frame.height,
        "counts_by_track": frame.group_by("track").len().sort("track").to_dicts(),
        "horizon_censoring_rate": float(frame["horizon_censored"].mean()),
        "touch_censoring_rate": float(frame["touch_censored"].mean()),
        "ambiguous_rate": float(frame["primary_ambiguous"].mean()),
        "primary_unresolved_rate": float((frame["primary_hit"] == "none").mean()),
        "nan_counts": {
            name: int(frame[name].is_nan().sum())
            for name in (
                "mfe_bps",
                "mae_bps",
                "gross_return_bps",
                "net_return_8bps",
                "maximum_penetration_fraction",
            )
        },
        "null_counts": {
            name: int(frame[name].null_count())
            for name in (
                "touch_ts",
                "time_to_touch_seconds",
                "target_80_before_stop",
                "target_90_before_stop",
                "target_95_before_stop",
                "post_touch_return_1m_bps",
                "post_touch_return_5m_bps",
                "post_touch_return_15m_bps",
            )
        },
        "counts_by_primary_hit": frame.group_by("primary_hit").len().sort("primary_hit").to_dicts(),
        "temporal_violations": frame.join(
            events_frame.select("event_id", "event_ts"), on="event_id"
        ).filter(pl.col("label_start_ts") <= pl.col("event_ts")).height,
    }
    _write_json(qa_path, qa)
    manifest = {
        "schema_version": "market_profile.event_labels_manifest.v1",
        "contract_version": CONTRACT_VERSION,
        "code_version": "build_profile_labels.v1",
        "config_hash": config_hash,
        "input_hashes": {
            str(events_path): _sha256(events_path),
            str(trades_path): _sha256(trades_path),
        },
        "output_hash": _sha256(output_path),
        "tracks": ["scalp", "swing"],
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
    result = build_label_artifact(
        events_path=root / "data/research/market_profile/profile_events.parquet",
        trades_path=root
        / "data/derived/table=classified_trades/symbol=BTCUSDT/part.parquet",
        config_path=root / "configs/market_profile_study_v1.toml",
        output_path=root / "data/research/market_profile/profile_event_labels.parquet",
        qa_path=root / "data/research/profile_event_labels_v1_qa.json",
        manifest_path=root
        / "data/research/market_profile/profile_event_labels.manifest.json",
    )
    print(json.dumps(result["qa"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
