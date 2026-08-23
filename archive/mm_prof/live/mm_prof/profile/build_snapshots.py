"""CLI for the real-tape causal profile snapshot artefact."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from mm_prof.io_parquet import frame_to_columns
from mm_prof.profile.developing import (
    DEVELOPING_CODE_VERSION,
    PROFILE_SNAPSHOT_SCHEMA_VERSION,
    SnapshotCadence,
    build_developing_snapshots,
)
from mm_prof.profile.session_context import calendar_session_contexts
from mm_prof.research.profile_contracts import CONTRACT_VERSION, load_study_config

UTC = timezone.utc


def _require_polars():
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError("polars is required to build profile snapshots") from exc
    return pl


def _parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ValueError(f"timestamp must be UTC: {value}")
    return parsed


def _sha256_file(path: Path) -> str:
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


def _qa(frame: Any) -> dict[str, Any]:
    pl = _require_polars()
    metric_columns = [
        "poc", "vah", "val", "vwap", "vwap_std", "high", "low",
        "total_volume", "session_delta", "ib_30_high", "ib_30_low",
        "ib_60_high", "ib_60_low",
    ]
    counts = (
        frame.group_by("session_family", "track")
        .agg(
            pl.len().alias("rows"),
            pl.col("is_final").sum().alias("final_rows"),
            pl.col("session_id").n_unique().alias("sessions"),
        )
        .sort("session_family", "track")
        .to_dicts()
    )
    nan_by_family: dict[str, dict[str, int]] = {}
    for family in frame["session_family"].unique().sort().to_list():
        subset = frame.filter(pl.col("session_family") == family)
        nan_by_family[str(family)] = {
            name: int(subset[name].is_nan().sum()) for name in metric_columns
        }
    duplicate_rows = int(
        frame.group_by(
            "symbol", "track", "session_family", "session_id", "snapshot_ts"
        )
        .len()
        .filter(pl.col("len") > 1)
        .select((pl.col("len") - 1).sum())
        .item()
        or 0
    )
    temporal_violations = int(
        frame.filter(
            (pl.col("source_ts") > pl.col("known_ts"))
            | (pl.col("known_ts") > pl.col("event_ts"))
            | (pl.col("asof_trade_ts") > pl.col("snapshot_ts"))
            | (
                pl.col("is_final")
                & (pl.col("snapshot_ts") < pl.col("scheduled_session_end"))
            )
        ).height
    )
    return {
        "schema_version": PROFILE_SNAPSHOT_SCHEMA_VERSION,
        "rows": frame.height,
        "counts_by_family_track": counts,
        "nan_counts_by_family": nan_by_family,
        "duplicate_identity_rows": duplicate_rows,
        "temporal_violations": temporal_violations,
        "snapshot_min": int(frame["snapshot_ts"].min()),
        "snapshot_max": int(frame["snapshot_ts"].max()),
    }


def build_snapshot_artifact(
    *,
    repo_root: Path,
    input_path: Path,
    output_path: Path,
    config_path: Path,
    qa_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    """Build parquet, QA, and lineage manifest for the configured dev window."""

    pl = _require_polars()
    config, config_hash = load_study_config(config_path)
    symbol = str(config["universe"]["symbol"])
    start = _parse_utc(str(config["development_data"]["observed_start"]))
    end = _parse_utc(str(config["development_data"]["observed_end_exclusive"]))
    start_us = int(start.timestamp() * 1e6)
    end_us = int(end.timestamp() * 1e6)

    snapshot_config = config["profile_snapshots"]
    cadences = tuple(
        SnapshotCadence(
            track=str(item["track"]),
            minutes=int(item["minutes"]),
            include_session_close=bool(item.get("include_session_close", True)),
        )
        for item in snapshot_config["cadences"]
    )
    ib_minutes = tuple(int(value) for value in snapshot_config["initial_balance_minutes"])
    value_area_fraction = float(snapshot_config["value_area_fraction"])

    lazy = (
        pl.scan_parquet(input_path)
        .filter(
            (pl.col("symbol") == symbol)
            & (pl.col("ts") >= start_us)
            & (pl.col("ts") < end_us)
        )
        .select("symbol", "ts", "price", "quantity", "aggressor_side")
        .sort("ts")
    )
    trades = frame_to_columns(lazy.collect(engine="streaming"))
    if not trades:
        raise FileNotFoundError(f"no configured trades in {input_path}")

    contexts = calendar_session_contexts(start.date(), (end.date()))
    snapshots = build_developing_snapshots(
        trades,
        symbol=symbol,
        contexts=contexts,
        cadences=cadences,
        ib_minutes=ib_minutes,
        value_area_fraction=value_area_fraction,
        config_hash=config_hash,
    )
    frame = pl.DataFrame(snapshots)
    if frame.is_empty():
        raise RuntimeError("snapshot builder produced no rows")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    frame.write_parquet(temporary, compression="zstd", statistics=True)
    temporary.replace(output_path)

    qa = _qa(frame)
    _write_json(qa_path, qa)
    source_files = [
        repo_root / "mm_prof/profile/developing.py",
        repo_root / "mm_prof/profile/initial_balance.py",
        repo_root / "mm_prof/profile/session_context.py",
        repo_root / "mm_prof/profile/build_snapshots.py",
    ]
    code_digest = hashlib.sha256()
    for source_file in source_files:
        code_digest.update(source_file.relative_to(repo_root).as_posix().encode())
        code_digest.update(source_file.read_bytes())
    manifest = {
        "schema_version": PROFILE_SNAPSHOT_SCHEMA_VERSION,
        "contract_version": CONTRACT_VERSION,
        "code_version": DEVELOPING_CODE_VERSION,
        "code_hash": code_digest.hexdigest(),
        "config_hash": config_hash,
        "input_hashes": {str(input_path): _sha256_file(input_path)},
        "output_hash": _sha256_file(output_path),
        "output_path": str(output_path),
        "qa_path": str(qa_path),
        "symbol": symbol,
        "range_start": start.isoformat().replace("+00:00", "Z"),
        "range_end_exclusive": end.isoformat().replace("+00:00", "Z"),
        "rows": frame.height,
        "tracks": sorted(frame["track"].unique().to_list()),
        "research_status": "development",
    }
    _write_json(manifest_path, manifest)
    return {"qa": qa, "manifest": manifest}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/derived/table=classified_trades/symbol=BTCUSDT/part.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/research/market_profile/profile_snapshots.parquet"),
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/market_profile_study_v1.toml")
    )
    parser.add_argument(
        "--qa", type=Path, default=Path("data/research/profile_snapshots_v1_qa.json")
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/research/market_profile/profile_snapshots.manifest.json"),
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    root = args.repo_root.resolve()

    def resolve(path: Path) -> Path:
        return path if path.is_absolute() else root / path

    result = build_snapshot_artifact(
        repo_root=root,
        input_path=resolve(args.input),
        output_path=resolve(args.output),
        config_path=resolve(args.config),
        qa_path=resolve(args.qa),
        manifest_path=resolve(args.manifest),
    )
    print(json.dumps(result["qa"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
