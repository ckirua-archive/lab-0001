"""Run the causal Market Profile magnet/time-to-touch development study."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import fields, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from mm_prof.research.magnet_time_to_touch import (
    DEVELOPMENT_END_EXCLUSIVE,
    STUDY_CODE_VERSION,
    STUDY_SCHEMA_VERSION,
    assert_development_only,
    assign_fold,
    barrier_return_bps,
    build_expanding_folds,
    candidate_gate,
    cluster_bootstrap_interval,
    kaplan_meier,
    match_placebos,
    validate_event_label_join,
)
from mm_prof.research.market_profile_events import (
    EventHypothesis,
    ProfileEvent,
    fixed_barriers,
)
from mm_prof.research.profile_contracts import (
    CONTRACT_VERSION,
    ContractViolation,
    canonical_hash,
    load_study_config,
)
from mm_prof.research.profile_labels import EventLabel, label_event_arrays

UTC = timezone.utc
SEED = 44491768
HORIZONS_SECONDS = (900.0, 3600.0, 14_400.0, 86_400.0, 432_000.0)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(value: object) -> object:
    if isinstance(value, datetime):
        return value.isoformat().replace("+00:00", "Z")
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n"
    )
    temporary.replace(path)


def _profile_event(row: dict[str, Any]) -> ProfileEvent:
    return ProfileEvent(
        **{
            field.name: (
                EventHypothesis(row[field.name])
                if field.name == "hypothesis"
                else row[field.name]
            )
            for field in fields(ProfileEvent)
        }
    )


def _quantiles(values: Iterable[float]) -> dict[str, float]:
    array = np.asarray(list(values), dtype=float)
    return {
        "min": float(np.min(array)),
        "p10": float(np.quantile(array, 0.10)),
        "p25": float(np.quantile(array, 0.25)),
        "median": float(np.quantile(array, 0.50)),
        "p75": float(np.quantile(array, 0.75)),
        "p90": float(np.quantile(array, 0.90)),
        "max": float(np.max(array)),
    }


def _enrich_features(events, snapshots, zones):
    import polars as pl

    event_features = events.with_columns(
        pl.col("event_ts").dt.epoch("us").alias("event_us"),
        pl.col("event_ts").dt.date().cast(pl.String).alias("event_day"),
        (pl.col("zone_high") - pl.col("zone_low")).alias("zone_width"),
        pl.when(pl.col("direction") > 0)
        .then(pl.col("zone_low") - pl.col("entry_price"))
        .otherwise(pl.col("entry_price") - pl.col("zone_high"))
        .abs()
        .truediv(pl.col("entry_price"))
        .mul(10_000.0)
        .alias("distance_bps"),
    ).sort("track", "event_us")
    snapshot_features = (
        snapshots.select(
            "track",
            pl.col("event_ts").alias("snapshot_event_us"),
            "vwap",
            "vwap_std",
        )
        .sort("track", "snapshot_event_us")
        .unique(["track", "snapshot_event_us"], keep="last")
    )
    enriched = event_features.join_asof(
        snapshot_features,
        left_on="event_us",
        right_on="snapshot_event_us",
        by="track",
        strategy="backward",
        check_sortedness=False,
    )
    zone_times = zones.select(
        "zone_id", pl.col("known_ts").alias("zone_known_ts"), pl.col("side").alias("zone_side")
    )
    enriched = enriched.join(zone_times, on="zone_id", how="left").with_columns(
        pl.when(pl.col("zone_known_ts").is_null())
        .then(pl.col("eligible_ts"))
        .otherwise(pl.col("zone_known_ts"))
        .alias("reference_known_ts")
    )
    return enriched.with_columns(
        (
            (pl.col("event_ts") - pl.col("reference_known_ts")).dt.total_seconds()
            / 3600.0
        )
        .clip(lower_bound=0.0)
        .alias("age_hours"),
        (
            pl.col("vwap_std").fill_null(0.0)
            / pl.col("vwap").fill_null(pl.col("entry_price"))
            * 10_000.0
        )
        .clip(lower_bound=0.0)
        .alias("volatility_bps"),
        pl.when(pl.col("direction") > 0)
        .then(pl.lit("above"))
        .otherwise(pl.lit("below"))
        .alias("side"),
    )


def _make_placebo_event(event: ProfileEvent, match: dict[str, Any]) -> ProfileEvent:
    low = float(match["placebo_zone_low"])
    high = float(match["placebo_zone_high"])
    target_80, target_90, target_95, stop = fixed_barriers(
        hypothesis=EventHypothesis.MAGNET,
        direction=event.direction,
        entry_price=event.entry_price,
        zone_low=low,
        zone_high=high,
        tick_size=0.1,
    )
    return replace(
        event,
        event_id=str(match["placebo_id"]),
        zone_id=f"placebo:{str(match['placebo_id'])[:24]}",
        event_family=f"{event.zone_type}.matched_placebo",
        zone_low=low,
        zone_high=high,
        target_80=target_80,
        target_90=target_90,
        target_95=target_95,
        stop_price=stop,
        feature_hash=canonical_hash(
            {
                "placebo_match": match["donor_event_id"],
                "matching_uses_labels": False,
                "seed": SEED,
            }
        ),
    )


def _label_placebos(
    events,
    matches,
    *,
    trades_path: Path,
    config: dict[str, Any],
) -> tuple[dict[str, EventLabel], dict[str, ProfileEvent]]:
    import polars as pl

    match_by_id = {str(row["event_id"]): row for row in matches.iter_rows(named=True)}
    placebo_events = {
        event.event_id: _make_placebo_event(event, match_by_id[event.event_id])
        for event in (_profile_event(row) for row in events.iter_rows(named=True))
    }
    tape_end_us = int(
        pl.scan_parquet(trades_path).select(pl.col("ts").max()).collect().item()
    )
    tape_end = datetime.fromtimestamp(tape_end_us / 1_000_000, tz=UTC)
    grouped: dict[datetime, list[tuple[str, ProfileEvent]]] = {}
    for active_id, event in placebo_events.items():
        day = event.event_ts.replace(hour=0, minute=0, second=0, microsecond=0)
        grouped.setdefault(day, []).append((active_id, event))
    labels: dict[str, EventLabel] = {}
    for day, day_events in sorted(grouped.items()):
        maximum = max(
            int(
                config["profile_labels"][
                    "scalp_horizon_minutes"
                    if event.track == "scalp"
                    else "swing_horizon_minutes"
                ]
            )
            for _, event in day_events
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
        for active_id, event in day_events:
            minutes = int(
                config["profile_labels"][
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
                round_trip_cost_bps=8.0,
                acceptance_confirmation_trades=int(
                    config["profile_events"]["acceptance_confirmation_trades"]
                ),
            )
            if label is None:
                raise ContractViolation(f"placebo has no strictly-future print: {active_id}")
            labels[active_id] = label
    return labels, placebo_events


def _analysis_frame(
    features,
    active_labels,
    matches,
    placebo_labels: dict[str, EventLabel],
    placebo_events: dict[str, ProfileEvent],
):
    import polars as pl

    labels = {str(row["event_id"]): row for row in active_labels.iter_rows(named=True)}
    match_rows = {str(row["event_id"]): row for row in matches.iter_rows(named=True)}
    rows: list[dict[str, Any]] = []
    fold_sets = {
        track: build_expanding_folds(
            min(
                row["event_ts"]
                for row in features.filter(pl.col("track") == track).iter_rows(named=True)
            ),
            track=track,
            n_splits=3,
        )
        for track in ("scalp", "swing")
    }
    for feature in features.iter_rows(named=True):
        event_id = str(feature["event_id"])
        active = labels[event_id]
        placebo = placebo_labels[event_id]
        placebo_event = placebo_events[event_id]
        horizon_seconds = 14_400.0 if feature["track"] == "scalp" else 432_000.0
        active_followup = min(
            horizon_seconds,
            max(0.0, (active["label_end_ts"] - feature["event_ts"]).total_seconds()),
        )
        placebo_followup = min(
            horizon_seconds,
            max(0.0, (placebo.label_end_ts - feature["event_ts"]).total_seconds()),
        )
        volatility = float(feature["volatility_bps"])
        regime = "low" if volatility < 10.0 else "medium" if volatility < 30.0 else "high"
        row = {
            "event_id": event_id,
            "track": feature["track"],
            "zone_type": feature["zone_type"],
            "session_family": feature["session_family"],
            "origin_id": feature["origin_id"],
            "zone_id": feature["zone_id"],
            "event_ts": feature["event_ts"],
            "event_day": feature["event_day"],
            "fold": assign_fold(feature["event_ts"], fold_sets[str(feature["track"])]),
            "direction": feature["direction"],
            "side": feature["side"],
            "entry_price": feature["entry_price"],
            "distance_bps": feature["distance_bps"],
            "placebo_distance_bps": match_rows[event_id]["placebo_distance_bps"],
            "volatility_bps": volatility,
            "volatility_regime": regime,
            "age_hours": feature["age_hours"],
            "active_followup_seconds": active_followup,
            "active_touch": not bool(active["touch_censored"]),
            "active_time_to_touch_seconds": (
                float(active["time_to_touch_seconds"])
                if active["time_to_touch_seconds"] is not None
                else active_followup
            ),
            "active_horizon_censored": active["horizon_censored"],
            "placebo_followup_seconds": placebo_followup,
            "placebo_touch": not placebo.touch_censored,
            "placebo_time_to_touch_seconds": (
                float(placebo.time_to_touch_seconds)
                if placebo.time_to_touch_seconds is not None
                else placebo_followup
            ),
            "placebo_horizon_censored": placebo.horizon_censored,
            "match_distance_log_error": match_rows[event_id]["match_distance_log_error"],
            "match_volatility_log_error": match_rows[event_id][
                "match_volatility_log_error"
            ],
            "match_age_log_error": match_rows[event_id]["match_age_log_error"],
            "cluster_day": feature["event_day"],
            "cluster_zone_session": f"{feature['zone_id']}|{feature['origin_id']}",
        }
        for arm, label, event in (
            ("active", active, _profile_event(feature)),
            ("placebo", placebo, placebo_event),
        ):
            unresolved = float(
                label["gross_return_bps"]
                if isinstance(label, dict)
                else label.gross_return_bps
            )
            stop = float(event.stop_price)
            for target in (80, 90, 95):
                hit_name = f"target_{target}_before_stop"
                hit = label[hit_name] if isinstance(label, dict) else getattr(label, hit_name)
                row[f"{arm}_target_{target}_resolved"] = hit is not None
                row[f"{arm}_target_{target}_success"] = hit
                row[f"{arm}_gross_{target}_bps"] = barrier_return_bps(
                    hit=hit,
                    target_price=float(getattr(event, f"target_{target}")),
                    stop_price=stop,
                    entry_price=float(event.entry_price),
                    direction=int(event.direction),
                    unresolved_return_bps=unresolved,
                )
        rows.append(row)
    return (
        pl.DataFrame(rows, infer_schema_length=None).sort("event_ts", "event_id"),
        fold_sets,
    )


def _counts_summary(frame) -> list[dict[str, Any]]:
    output = []
    for key, group in frame.group_by("track", "zone_type", maintain_order=True):
        track, zone_type = key
        output.append(
            {
                "track": track,
                "reference_family": zone_type,
                "n": group.height,
                "active_touch_censor_rate": float(1.0 - group["active_touch"].mean()),
                "placebo_touch_censor_rate": float(1.0 - group["placebo_touch"].mean()),
                "horizon_censor_rate": float(group["active_horizon_censored"].mean()),
                "distance_bps": _quantiles(group["distance_bps"]),
                "placebo_distance_bps": _quantiles(group["placebo_distance_bps"]),
                "age_hours": _quantiles(group["age_hours"]),
                "side_counts": group.group_by("side").len().sort("side").to_dicts(),
            }
        )
    return sorted(output, key=lambda row: (str(row["track"]), str(row["reference_family"])))


def _survival_summary(frame) -> list[dict[str, Any]]:
    output = []
    for key, group in frame.group_by("track", "zone_type", maintain_order=True):
        track, zone_type = key
        for arm in ("active", "placebo"):
            maximum = 14_400.0 if track == "scalp" else 432_000.0
            horizons = [value for value in HORIZONS_SECONDS if value <= maximum]
            output.append(
                {
                    "track": track,
                    "reference_family": zone_type,
                    "arm": arm,
                    "n": group.height,
                    "curve": kaplan_meier(
                        group[f"{arm}_time_to_touch_seconds"].to_list(),
                        group[f"{arm}_touch"].to_list(),
                        horizons,
                    ),
                }
            )
    return output


def _placebo_advantage_summary(frame) -> list[dict[str, Any]]:
    output = []
    for key, group in frame.group_by("track", "zone_type", maintain_order=True):
        track, zone_type = key
        maximum = 14_400.0 if track == "scalp" else 432_000.0
        horizons = [value for value in HORIZONS_SECONDS if value <= maximum]
        points = []
        for horizon in horizons:
            active = (
                group["active_touch"]
                & (group["active_time_to_touch_seconds"] <= horizon)
            ).cast(int)
            placebo = (
                group["placebo_touch"]
                & (group["placebo_time_to_touch_seconds"] <= horizon)
            ).cast(int)
            paired = (active - placebo).to_numpy()
            ci90 = cluster_bootstrap_interval(
                paired, group["cluster_day"].to_list(), confidence=0.90
            )
            ci95 = cluster_bootstrap_interval(
                paired, group["cluster_day"].to_list(), confidence=0.95
            )
            points.append(
                {
                    "horizon_seconds": horizon,
                    "active_fill_rate": float(active.mean()),
                    "placebo_fill_rate": float(placebo.mean()),
                    "paired_fill_advantage": float(paired.mean()),
                    "ci90": list(ci90),
                    "ci95": list(ci95),
                }
            )
        output.append(
            {
                "track": track,
                "reference_family": zone_type,
                "n": group.height,
                "discrete_hazard_fill_advantage": points,
            }
        )
    return output


def _ev_record(group, *, arm: str, target: int, cost: float) -> dict[str, Any]:
    gross = group[f"{arm}_gross_{target}_bps"].to_numpy()
    net = gross - cost
    record = {
        "arm": arm,
        "target_fraction": target / 100.0,
        "cost_bps": cost,
        "n": group.height,
        "resolved_rate": float(group[f"{arm}_target_{target}_resolved"].mean()),
        "success_rate_resolved": (
            float(
                group.filter(group[f"{arm}_target_{target}_resolved"])[
                    f"{arm}_target_{target}_success"
                ].mean()
            )
            if group[f"{arm}_target_{target}_resolved"].sum()
            else None
        ),
        "gross_mean_bps": float(gross.mean()),
        "net_mean_bps": float(net.mean()),
    }
    if target == 90 and cost == 8.0:
        record["net_ci90"] = list(
            cluster_bootstrap_interval(
                net, group["cluster_day"].to_list(), confidence=0.90
            )
        )
        record["net_ci95"] = list(
            cluster_bootstrap_interval(
                net, group["cluster_day"].to_list(), confidence=0.95
            )
        )
    return record


def _ev_summary(frame) -> list[dict[str, Any]]:
    output = []
    oos = frame.filter(frame["fold"].is_not_null())
    for key, group in oos.group_by("track", "zone_type", maintain_order=True):
        track, zone_type = key
        metrics = [
            _ev_record(group, arm=arm, target=target, cost=cost)
            for arm in ("active", "placebo")
            for target in (80, 90, 95)
            for cost in (2.0, 4.0, 8.0)
        ]
        output.append(
            {
                "track": track,
                "reference_family": zone_type,
                "sample": "purged_walk_forward_oos",
                "metrics": metrics,
            }
        )
    return output


def _fold_summary(frame, fold_sets) -> list[dict[str, Any]]:
    output = []
    for track, folds in fold_sets.items():
        track_frame = frame.filter(frame["track"] == track)
        for fold in folds:
            train = track_frame.filter(
                (track_frame["event_ts"] >= fold.train_start)
                & (track_frame["event_ts"] < fold.train_end_exclusive)
            )
            test = track_frame.filter(track_frame["fold"] == fold.fold)
            for zone_type in sorted(test["zone_type"].unique().to_list()):
                train_family = train.filter(train["zone_type"] == zone_type)
                test_family = test.filter(test["zone_type"] == zone_type)
                train_resolved = train_family.filter(
                    train_family["active_target_90_resolved"]
                )
                probability = (
                    float(train_resolved["active_target_90_success"].mean())
                    if train_resolved.height
                    else 0.5
                )
                test_resolved = test_family.filter(
                    test_family["active_target_90_resolved"]
                )
                brier = (
                    float(
                        np.mean(
                            (
                                test_resolved["active_target_90_success"]
                                .cast(int)
                                .to_numpy()
                                - probability
                            )
                            ** 2
                        )
                    )
                    if test_resolved.height
                    else None
                )
                output.append(
                    {
                        "track": track,
                        "fold": fold.fold,
                        "reference_family": zone_type,
                        "train_start": fold.train_start,
                        "train_end_exclusive": fold.train_end_exclusive,
                        "test_start": fold.test_start,
                        "test_end_exclusive": fold.test_end_exclusive,
                        "purge_hours": fold.purge.total_seconds() / 3600.0,
                        "embargo_hours": fold.embargo.total_seconds() / 3600.0,
                        "n_train": train_family.height,
                        "n_test": test_family.height,
                        "active_touch_rate": float(test_family["active_touch"].mean()),
                        "placebo_touch_rate": float(test_family["placebo_touch"].mean()),
                        "active_net_8bps_mean": float(
                            (test_family["active_gross_90_bps"] - 8.0).mean()
                        ),
                        "placebo_net_8bps_mean": float(
                            (test_family["placebo_gross_90_bps"] - 8.0).mean()
                        ),
                        "train_calibrated_probability": probability,
                        "test_brier": brier,
                    }
                )
    return output


def _stability_summary(frame) -> list[dict[str, Any]]:
    output = []
    oos = frame.filter(frame["fold"].is_not_null())
    for dimensions in (
        ("track", "zone_type", "session_family"),
        ("track", "zone_type", "volatility_regime"),
        ("track", "zone_type", "fold"),
    ):
        for key, group in oos.group_by(*dimensions, maintain_order=True):
            keys = key if isinstance(key, tuple) else (key,)
            output.append(
                {
                    "dimensions": list(dimensions),
                    "group": dict(zip(dimensions, keys, strict=True)),
                    "n": group.height,
                    "active_touch_rate": float(group["active_touch"].mean()),
                    "placebo_touch_rate": float(group["placebo_touch"].mean()),
                    "net_8bps_mean": float(
                        (group["active_gross_90_bps"] - 8.0).mean()
                    ),
                }
            )
    return output


def _candidate_results(frame) -> list[dict[str, Any]]:
    output = []
    oos = frame.filter(frame["fold"].is_not_null())
    for key, group in oos.group_by("track", "zone_type", maintain_order=True):
        track, zone_type = key
        gate = candidate_gate(
            net_8bps=(group["active_gross_90_bps"] - 8.0).to_list(),
            touch_advantage=(
                group["active_touch"].cast(int) - group["placebo_touch"].cast(int)
            ).to_list(),
            clusters=group["cluster_day"].to_list(),
            fold_ids=group["fold"].cast(int).to_list(),
        )
        output.append(
            {
                "candidate_id": f"magnet.{track}.{zone_type}.primary90",
                "track": track,
                "reference_family": zone_type,
                "rule": "all causal magnet events in the stated track/reference family",
                "primary_target_fraction": 0.90,
                "primary_cost_bps": 8.0,
                **gate,
            }
        )
    return output


def build_study_artifacts(
    *,
    events_path: Path,
    labels_path: Path,
    snapshots_path: Path,
    zones_path: Path,
    trades_path: Path,
    config_path: Path,
    rows_output_path: Path,
    result_output_path: Path,
    manifest_output_path: Path,
    frozen_candidate_path: Path,
) -> dict[str, Any]:
    import polars as pl

    config, config_hash = load_study_config(config_path)
    if not config_hash.startswith("44491768"):
        raise ContractViolation("shared config hash prefix mismatch")
    events_all = pl.read_parquet(events_path)
    labels_all = pl.read_parquet(labels_path)
    validate_event_label_join(events_all, labels_all)
    assert_development_only(events_all, ["event_ts"])
    assert_development_only(labels_all, ["label_start_ts"])
    magnet_events = events_all.filter(pl.col("hypothesis") == "magnet")
    magnet_labels = labels_all.join(
        magnet_events.select("event_id"), on="event_id", how="semi"
    )
    snapshots = pl.read_parquet(snapshots_path)
    zones = pl.read_parquet(zones_path)
    features = _enrich_features(magnet_events, snapshots, zones)
    matching_features = features.select(
        "event_id",
        "track",
        "zone_id",
        "session_family",
        "event_day",
        "direction",
        "entry_price",
        "distance_bps",
        "volatility_bps",
        "age_hours",
        "zone_width",
    )
    matches = match_placebos(matching_features, seed=SEED)
    placebo_labels, placebo_events = _label_placebos(
        magnet_events, matches, trades_path=trades_path, config=config
    )
    frame, fold_sets = _analysis_frame(
        features, magnet_labels, matches, placebo_labels, placebo_events
    )
    rows_output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = rows_output_path.with_suffix(rows_output_path.suffix + ".tmp")
    frame.write_parquet(temporary, compression="zstd", statistics=True)
    temporary.replace(rows_output_path)
    candidates = _candidate_results(frame)
    passing = [candidate for candidate in candidates if candidate["pass"]]
    status = "frozen_pending_holdout" if passing else "killed"
    verdict = "freeze_candidate" if passing else "no_trade"
    result = {
        "schema_version": STUDY_SCHEMA_VERSION,
        "contract_version": CONTRACT_VERSION,
        "code_version": STUDY_CODE_VERSION,
        "config_hash": config_hash,
        "study": "magnetism_toward_active_market_profile_levels",
        "scope": {
            "hypothesis": "magnet",
            "reference_families": sorted(frame["zone_type"].unique().to_list()),
            "holding_families": ["scalp", "swing"],
            "development_end_exclusive": DEVELOPMENT_END_EXCLUSIVE,
            "future_holdout_accessed": False,
            "post_touch_reaction_used": False,
            "placebo_matching_uses_labels": False,
            "primary_target_fraction": 0.90,
            "cost_sensitivities_bps": [2.0, 4.0, 8.0],
        },
        "rows": frame.height,
        "counts_censoring_distance": _counts_summary(frame),
        "survival": _survival_summary(frame),
        "placebo_comparison": _placebo_advantage_summary(frame),
        "directional_ev": _ev_summary(frame),
        "walk_forward": _fold_summary(frame, fold_sets),
        "stability": _stability_summary(frame),
        "candidate_gates": candidates,
        "candidate_verdict": verdict,
        "research_status": status,
        "caveats": [
            "The entire 2026-07-11..2026-08-09 period is observed development data, not a valid holdout.",
            "Placebos are synthetic same-side levels matched without outcomes; they cannot remove every latent path-selection confounder.",
            "Horizon-censored rows retain their observed follow-up and are not counted as touches after censoring.",
            "No Cox model was fit: 30 development days and clustered repeated levels favor transparent paired nonparametric estimates.",
            "HVN/LVN are absent because their detector geometry remains unfrozen upstream.",
        ],
    }
    _write_json(result_output_path, result)
    if passing:
        _write_json(
            frozen_candidate_path,
            {
                "schema_version": "market_profile.frozen_magnet_candidate.v1",
                "research_status": "frozen_pending_holdout",
                "config_hash": config_hash,
                "candidates": passing[:3],
                "result_hash": _sha256(result_output_path),
                "no_holdout_access": True,
            },
        )
    elif frozen_candidate_path.exists():
        frozen_candidate_path.unlink()
    manifest = {
        "schema_version": "market_profile.magnet_time_to_touch_manifest.v1",
        "contract_version": CONTRACT_VERSION,
        "code_version": STUDY_CODE_VERSION,
        "config_hash": config_hash,
        "input_hashes": {
            str(path): _sha256(path)
            for path in (
                events_path,
                labels_path,
                snapshots_path,
                zones_path,
                trades_path,
            )
        },
        "output_hashes": {
            str(rows_output_path): _sha256(rows_output_path),
            str(result_output_path): _sha256(result_output_path),
        },
        "research_status": status,
        "candidate_verdict": verdict,
        "future_holdout_accessed": False,
    }
    _write_json(manifest_output_path, manifest)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    directory = root / "data/research/market_profile"
    result = build_study_artifacts(
        events_path=directory / "profile_events.parquet",
        labels_path=directory / "profile_event_labels.parquet",
        snapshots_path=directory / "profile_snapshots.parquet",
        zones_path=directory / "zone_definitions.parquet",
        trades_path=root
        / "data/derived/table=classified_trades/symbol=BTCUSDT/part.parquet",
        config_path=root / "configs/market_profile_study_v1.toml",
        rows_output_path=directory / "magnet_time_to_touch_rows.parquet",
        result_output_path=directory / "magnet_time_to_touch_v1.json",
        manifest_output_path=directory / "magnet_time_to_touch_v1.manifest.json",
        frozen_candidate_path=directory / "frozen_magnet_candidate_v1.json",
    )
    print(
        json.dumps(
            {
                "rows": result["rows"],
                "candidate_verdict": result["candidate_verdict"],
                "research_status": result["research_status"],
                "passing_candidates": sum(
                    bool(candidate["pass"]) for candidate in result["candidate_gates"]
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
