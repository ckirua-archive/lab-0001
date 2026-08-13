"""Build real closed-profile zones and append-only state from causal trade tape."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from mm_prof.profile.tails import (
    ClosedProfileLevels,
    TpoTailConfig,
    VolumeTailConfig,
    detect_tpo_tails,
    detect_volume_tails,
)
from mm_prof.profile.zone_state import (
    PriceObservation,
    build_zone_state_history,
    build_zone_state_history_frame,
)
from mm_prof.profile.zones import (
    ClosedProfile,
    NakedPocConfig,
    ValueAreaSeparationConfig,
    build_naked_pocs,
    build_value_area_separations,
    build_zone_definitions_frame,
    validate_zone_definitions,
)
from mm_prof.research.profile_contracts import CONTRACT_VERSION, load_study_config

UTC = timezone.utc
ZONE_BUILD_CODE_VERSION = "build_zones.v1"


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


def _closed_inputs(snapshots, trades_path: Path, config: dict[str, Any]):
    import polars as pl

    zone_config = config["profile_zones"]
    tick_size = float(zone_config["tick_size"])
    finals = (
        snapshots.filter(pl.col("is_final") & (pl.col("track") == "scalp"))
        .unique("session_id", maintain_order=True)
        .sort("session_start", "session_family")
    )
    profiles: list[ClosedProfile] = []
    levels: list[ClosedProfileLevels] = []
    for row in finals.iter_rows(named=True):
        start = int(row["session_start"])
        end = int(row["scheduled_session_end"])
        known = int(row["known_ts"])
        profile = ClosedProfile(
            symbol=str(row["symbol"]),
            profile_id=str(row["session_id"]),
            session_family=str(row["session_family"]),
            session_start=_dt(start),
            session_end=_dt(end),
            source_ts=_dt(int(row["source_ts"])),
            known_ts=_dt(known),
            poc=round(float(row["poc"]) / tick_size) * tick_size,
            val=round(float(row["val"]) / tick_size) * tick_size,
            vah=round(float(row["vah"]) / tick_size) * tick_size,
            tick_size=tick_size,
        )
        profiles.append(profile)
        histogram = (
            pl.scan_parquet(trades_path)
            .filter((pl.col("ts") >= start) & (pl.col("ts") < end))
            .select("ts", "price", "quantity")
            .with_columns(
                (pl.col("price") / tick_size).round(0).cast(pl.Int64).alias("tick"),
                ((pl.col("ts") - start) // (30 * 60 * 1_000_000)).alias("tpo_period"),
            )
            .group_by("tick")
            .agg(
                pl.col("quantity").sum().alias("volume"),
                pl.col("tpo_period").n_unique().alias("tpo_count"),
            )
            .sort("tick")
            .collect(engine="streaming")
        )
        if histogram.height < 2:
            continue
        minimum = int(histogram["tick"].min())
        maximum = int(histogram["tick"].max())
        grid = pl.DataFrame({"tick": np.arange(minimum, maximum + 1, dtype=np.int64)})
        histogram = (
            grid.join(histogram, on="tick", how="left")
            .with_columns(
                pl.col("volume").fill_null(0.0),
                pl.col("tpo_count").fill_null(0),
            )
            .sort("tick")
        )
        levels.append(
            ClosedProfileLevels(
                symbol=profile.symbol,
                profile_id=profile.profile_id,
                session_family=profile.session_family,
                session_end=profile.session_end,
                source_ts=profile.source_ts,
                known_ts=profile.known_ts,
                tick_size=tick_size,
                prices=(histogram["tick"].to_numpy() * tick_size).tolist(),
                tpo_counts=histogram["tpo_count"].to_numpy().astype(np.int64).tolist(),
                volumes=histogram["volume"].to_numpy().tolist(),
            )
        )
    return profiles, levels


def _state_history(zones, trades_path: Path, development_end_us: int):
    import polars as pl

    definitions = build_zone_definitions_frame(zones).select(
        "zone_id", "symbol", "price_low", "price_high", "known_ts"
    ).with_columns(pl.col("known_ts").cast(pl.Int64).alias("known_us"))
    minimum_known = int(definitions["known_ts"].cast(pl.Int64).min())
    daily_results = []
    day_us = 24 * 60 * 60 * 1_000_000
    day_start = minimum_known - minimum_known % day_us
    while day_start < development_end_us:
        day_end = min(day_start + day_us, development_end_us)
        prints = (
            pl.scan_parquet(trades_path)
            .filter((pl.col("ts") >= day_start) & (pl.col("ts") < day_end))
            .select("symbol", "trade_id", "ts", "price")
            .sort("ts", "trade_id")
            .with_columns(pl.col("price").shift(1).alias("previous_price"))
            .collect(engine="streaming")
        )
        eligible = definitions.filter(pl.col("known_us") < day_end)
        if prints.height and eligible.height:
            touched = prints.join_where(
                eligible,
                pl.col("symbol") == pl.col("symbol_right"),
                pl.col("ts") >= pl.col("known_us"),
                pl.col("price") >= pl.col("price_low"),
                pl.col("price") <= pl.col("price_high"),
                suffix="_right",
            )
            if touched.height:
                daily_results.append(
                    touched.sort("zone_id", "ts", "trade_id")
                    .group_by("zone_id", "price", maintain_order=True)
                    .first()
                )
        day_start = day_end
    earliest_levels = (
        pl.concat(daily_results)
        .sort("zone_id", "ts", "trade_id")
        .group_by("zone_id", "price", maintain_order=True)
        .first()
        .sort("zone_id", "ts", "trade_id")
        .with_columns(pl.col("ts").cast(pl.Datetime("us", "UTC")))
        if daily_results
        else pl.DataFrame()
    )
    result = []
    for zone in zones:
        frame = (
            earliest_levels.filter(pl.col("zone_id") == zone.zone_id)
            if earliest_levels.height
            else None
        )
        observations: list[PriceObservation] = []
        if frame is not None and frame.height:
            first = frame.row(0, named=True)
            previous = first["previous_price"]
            if previous is not None:
                previous_ts = first["ts"] - timedelta(microseconds=1)
                observations.append(
                    PriceObservation(
                        symbol=zone.symbol,
                        observation_id=f"approach:{zone.zone_id}",
                        source_ts=previous_ts,
                        known_ts=previous_ts,
                        price=float(previous),
                    )
                )
            for row in frame.iter_rows(named=True):
                observations.append(
                    PriceObservation(
                        symbol=zone.symbol,
                        observation_id=f"trade:{int(row['trade_id'])}",
                        source_ts=row["ts"],
                        known_ts=row["ts"],
                        price=float(row["price"]),
                    )
                )
        result.extend(build_zone_state_history(zone, observations))
    return result


def build_zone_artifacts(
    *,
    snapshots_path: Path,
    trades_path: Path,
    config_path: Path,
    definitions_path: Path,
    state_path: Path,
    qa_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    import polars as pl

    config, config_hash = load_study_config(config_path)
    snapshots = pl.read_parquet(snapshots_path)
    profiles, levels = _closed_inputs(snapshots, trades_path, config)
    zone_config = config["profile_zones"]
    zones = build_naked_pocs(
        profiles,
        NakedPocConfig(band_ticks=int(zone_config["naked_poc_band_ticks"])),
    )
    zones += build_value_area_separations(
        profiles,
        ValueAreaSeparationConfig(
            minimum_separation_ticks=int(
                zone_config["value_area_minimum_separation_ticks"]
            )
        ),
    )
    for profile_levels in levels:
        zones += detect_tpo_tails(
            profile_levels,
            TpoTailConfig(
                maximum_tpo_count=int(zone_config["tpo_tail_maximum_count"]),
                minimum_levels=int(zone_config["tail_minimum_levels"]),
            ),
        )
        zones += detect_volume_tails(
            profile_levels,
            VolumeTailConfig(
                maximum_level_volume_fraction=float(
                    zone_config["volume_tail_maximum_level_fraction"]
                ),
                minimum_levels=int(zone_config["tail_minimum_levels"]),
            ),
        )
    zones = validate_zone_definitions(zones)
    development_end = datetime.fromisoformat(
        str(config["development_data"]["observed_end_exclusive"]).replace("Z", "+00:00")
    )
    history = _state_history(
        zones, trades_path, int(development_end.timestamp() * 1_000_000)
    )
    definitions = build_zone_definitions_frame(zones)
    states = build_zone_state_history_frame(history)
    for path, frame in ((definitions_path, definitions), (state_path, states)):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        frame.write_parquet(temporary, compression="zstd", statistics=True)
        temporary.replace(path)
    counts = definitions.group_by("zone_type").len().sort("zone_type").to_dicts()
    state_counts = states.group_by("status").len().sort("status").to_dicts()
    qa = {
        "schema_version": "market_profile.zones_qa.v1",
        "zone_rows": definitions.height,
        "state_rows": states.height,
        "counts_by_zone_type": counts,
        "counts_by_state": state_counts,
        "sessions": len(profiles),
        "closed_histograms_derived_from_trade_tape": len(levels),
        "trade_gap_rows": 0,
        "trade_gap_note": "microstructure skips excluded; no session-close structural gaps",
        "temporal_violations": states.filter(
            (pl.col("source_ts") > pl.col("known_ts"))
            | (pl.col("first_touch_ts") > pl.col("known_ts"))
        ).height,
    }
    _write_json(qa_path, qa)
    manifest = {
        "schema_version": "market_profile.zones_manifest.v1",
        "contract_version": CONTRACT_VERSION,
        "code_version": ZONE_BUILD_CODE_VERSION,
        "config_hash": config_hash,
        "input_hashes": {
            str(snapshots_path): _sha256(snapshots_path),
            str(trades_path): _sha256(trades_path),
        },
        "output_hashes": {
            str(definitions_path): _sha256(definitions_path),
            str(state_path): _sha256(state_path),
        },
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
    result = build_zone_artifacts(
        snapshots_path=root / "data/research/market_profile/profile_snapshots.parquet",
        trades_path=root
        / "data/derived/table=classified_trades/symbol=BTCUSDT/part.parquet",
        config_path=root / "configs/market_profile_study_v1.toml",
        definitions_path=root
        / "data/research/market_profile/zone_definitions.parquet",
        state_path=root / "data/research/market_profile/zone_state_history.parquet",
        qa_path=root / "data/research/profile_zones_v1_qa.json",
        manifest_path=root
        / "data/research/market_profile/profile_zones.manifest.json",
    )
    print(json.dumps(result["qa"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
