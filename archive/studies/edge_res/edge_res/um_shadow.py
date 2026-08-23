"""Atomic, file-backed publication of Phase 2 UM shadow snapshots.

The module deliberately has no execution, order, or quote-engine dependency.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Callable
from uuid import uuid4

from .um_ranking import ValidationResultError, build_um_ranking_report


class ShadowPublicationError(ValueError):
    """A saved ranking artifact cannot safely produce a shadow snapshot."""


_UTC_INSTANT = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z$")
_NEUTRAL_CONTROLS = {
    "skew_multiplier": 0.0,
    "skew_multiplier_raw": 0.0,
    "spread_multiplier_raw": 1.0,
    "spread_multiplier": 1.0,
    "inventory_unwind_pace_raw": 1.0,
    "inventory_unwind_pace": 1.0,
    "signal_components": [],
}


def _mapping(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ShadowPublicationError(f"{field} must be an object")
    return value


def _string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ShadowPublicationError(f"{field} must be a non-empty string")
    return value.strip()


def _timestamp(value: str | datetime, field: str) -> datetime:
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, str) and _UTC_INSTANT.fullmatch(value):
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        raise ShadowPublicationError(f"{field} must be an ISO 8601 UTC instant with microseconds and Z")
    if result.tzinfo is None or result.utcoffset() != timedelta(0):
        raise ShadowPublicationError(f"{field} must be UTC")
    return result.astimezone(UTC)


def _format_timestamp(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _read_artifact(path: Path) -> tuple[Mapping[str, object], str]:
    try:
        content = path.read_bytes()
        payload = json.loads(content)
    except (OSError, json.JSONDecodeError) as exc:
        raise ShadowPublicationError(f"could not load ranking artifact {path}: {exc}") from exc
    return _mapping(payload, str(path)), sha256(content).hexdigest()


def _artifact_rows(payload: Mapping[str, object]) -> tuple[dict[str, object], ...]:
    """Read raw validation artifacts and JSON reports rendered by ``um_ranking``."""
    if "signals" in payload:
        signals = _mapping(payload["signals"], "ranking artifact.signals")
        rows: list[dict[str, object]] = []
        for signal, raw in signals.items():
            row = dict(_mapping(raw, f"ranking artifact.signals[{signal!r}]"))
            if "signal" in row and row["signal"] != signal:
                raise ShadowPublicationError(f"ranking artifact.signals[{signal!r}] has a conflicting signal field")
            row["signal"] = _string(signal, "signal")
            rows.append(row)
        return tuple(rows)
    if "results" in payload:
        results = payload["results"]
        if isinstance(results, (str, bytes)) or not isinstance(results, Sequence):
            raise ShadowPublicationError("ranking artifact.results must be an array")
        return tuple(dict(_mapping(item, f"ranking artifact.results[{index}]")) for index, item in enumerate(results))
    if "ranked" in payload:
        ranked = payload["ranked"]
        if isinstance(ranked, (str, bytes)) or not isinstance(ranked, Sequence):
            raise ShadowPublicationError("ranking artifact.ranked must be an array")
        return tuple(dict(_mapping(item, f"ranking artifact.ranked[{index}]")) for index, item in enumerate(ranked))
    return (dict(payload),)


def _normalise_for_ranking(rows: Sequence[Mapping[str, object]]) -> tuple[dict[str, object], ...]:
    """Losslessly adapt measured profile coverage to ``um_ranking``'s schema."""
    normalized: list[dict[str, object]] = []
    for index, raw in enumerate(rows):
        row = dict(raw)
        if row.get("disposition") in {"candidate", "rejected"}:
            coverage = _mapping(row.get("coverage"), f"results[{index}].coverage")
            # The measured Phase 2 artifact stores distinct timestamps in evidence.
            if "features" not in coverage:
                evidence = _mapping(row.get("evidence"), f"results[{index}].evidence")
                evidence_coverage = _mapping(evidence.get("coverage"), f"results[{index}].evidence.coverage")
                row["coverage"] = {
                    "features": {"rows": coverage.get("feature_rows")},
                    "targets": {"rows": coverage.get("target_rows")},
                    "joined": {
                        "rows": coverage.get("joined_rows"),
                        "complete_observations": coverage.get("complete_rows"),
                        "distinct_timestamps": evidence_coverage.get("distinct_timestamps"),
                    },
                }
        normalized.append(row)
    return tuple(normalized)


def _candidate(rows: Sequence[Mapping[str, object]], signal: str | None) -> Mapping[str, object]:
    ranked_rows = tuple(row for row in rows if row.get("disposition") in {"candidate", "rejected"})
    try:
        report = build_um_ranking_report(_normalise_for_ranking(ranked_rows))
    except (ShadowPublicationError, ValidationResultError) as exc:
        raise ShadowPublicationError(f"ranking artifact has incomplete validation evidence: {exc}") from exc
    eligible = {item.signal for item in report.ranked if item.shadow_eligible}
    selected = [row for row in rows if row.get("disposition") == "candidate" and row.get("signal") in eligible]
    if signal is not None:
        selected = [row for row in selected if row.get("signal") == signal]
    if not selected:
        label = signal if signal is not None else "the selected result"
        raise ShadowPublicationError(f"{label} is not an eligible candidate")
    if len(selected) != 1:
        raise ShadowPublicationError("ranking artifact has multiple candidates; signal is required")
    candidate = selected[0]
    if candidate.get("availability") not in {None, "available"}:
        raise ShadowPublicationError("candidate availability must be available")
    if candidate.get("shadow_eligible") is False:
        raise ShadowPublicationError("ranking artifact explicitly marks the candidate shadow-ineligible")
    _require_complete_evidence(candidate)
    return candidate


def _require_complete_evidence(row: Mapping[str, object]) -> None:
    evidence = _mapping(row.get("evidence"), "candidate.evidence")
    for field in ("observed_contrast", "control_contrast", "null_contrast"):
        value = evidence.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ShadowPublicationError(f"candidate.evidence.{field} must be finite")
    bootstrap = _mapping(evidence.get("bootstrap_interval", evidence.get("bootstrap")), "candidate.evidence.bootstrap")
    lower, upper = bootstrap.get("lower"), bootstrap.get("upper")
    if (any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in (lower, upper))
            or lower > upper):
        raise ShadowPublicationError("candidate evidence bootstrap interval is invalid")
    observed = float(evidence["observed_contrast"])
    folds = row.get("fold_metrics")
    if observed == 0 or isinstance(folds, (str, bytes)) or not isinstance(folds, Sequence):
        raise ShadowPublicationError("candidate requires non-zero evidence and fold metrics")
    matching = 0
    for index, raw_fold in enumerate(folds):
        fold = _mapping(raw_fold, f"candidate.fold_metrics[{index}]")
        value = fold.get("observed_contrast")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ShadowPublicationError(f"candidate.fold_metrics[{index}].observed_contrast must be finite")
        if value != 0 and (value > 0) == (observed > 0):
            matching += 1
    if matching < 2:
        raise ShadowPublicationError("candidate requires at least two matching out-of-sample fold signs")


def _fold_time(row: Mapping[str, object], field: str, select: Callable[[list[datetime]], datetime]) -> datetime | None:
    values: list[datetime] = []
    folds = row.get("fold_metrics")
    if isinstance(folds, Sequence) and not isinstance(folds, (str, bytes)):
        for index, raw_fold in enumerate(folds):
            fold = _mapping(raw_fold, f"candidate.fold_metrics[{index}]")
            if field in fold:
                values.append(_timestamp(fold[field], f"candidate.fold_metrics[{index}].{field}"))  # type: ignore[arg-type]
    return select(values) if values else None


def _next_version(symbol_dir: Path) -> int:
    latest = symbol_dir / "latest.json"
    if not latest.exists():
        return 1
    try:
        existing = _mapping(json.loads(latest.read_text(encoding="utf-8")), str(latest))
    except (OSError, json.JSONDecodeError, ShadowPublicationError) as exc:
        raise ShadowPublicationError(f"could not read existing shadow state: {exc}") from exc
    version = existing.get("state_version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ShadowPublicationError("existing shadow state has an invalid state_version")
    return version + 1


def _write_json(path: Path, state: Mapping[str, object], *, replace: bool) -> None:
    payload = json.dumps(state, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid4().hex}.tmp"
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            # Immutable revisions use exclusive creation; a retry cannot rewrite one.
            with temporary.open("rb") as source, path.open("xb") as destination:
                destination.write(source.read())
                destination.flush()
                os.fsync(destination.fileno())
            temporary.unlink()
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise ShadowPublicationError(f"could not publish shadow snapshot {path}: {exc}") from exc


def publish_um_shadow_snapshot(
    ranking_artifact: str | Path,
    output_dir: str | Path,
    *,
    symbol: str,
    signal: str | None = None,
    decision_time: str | datetime | None = None,
    source_timestamp: str | datetime | None = None,
    expires_at: str | datetime | None = None,
    ttl: timedelta = timedelta(minutes=5),
    feature_definition_version: str = "um-profile-validation-v1",
) -> Path:
    """Atomically publish one candidate-only, neutral-control shadow snapshot.

    The immutable revision is retained under ``<output>/<symbol>/snapshots``;
    only the complete ``latest.json`` state is atomically replaced.  No gate,
    approval, execution, or quoting API is accepted or invoked.
    """
    artifact_path = Path(ranking_artifact)
    artifact, digest = _read_artifact(artifact_path)
    candidate = _candidate(_artifact_rows(artifact), signal)
    symbol = _string(symbol, "symbol")
    feature_definition_version = _string(feature_definition_version, "feature_definition_version")
    source = _timestamp(source_timestamp, "source_timestamp") if source_timestamp is not None else _fold_time(candidate, "test_end", max)
    if source is None:
        raise ShadowPublicationError("source_timestamp is required when fold test_end is unavailable")
    window_start = _fold_time(candidate, "train_start", min) or source - timedelta(microseconds=1)
    decision = _timestamp(decision_time, "decision_time") if decision_time is not None else datetime.now(UTC)
    if source > decision or window_start > source:
        raise ShadowPublicationError("source timestamps are inconsistent with decision_time")
    if not isinstance(ttl, timedelta) or ttl <= timedelta(0):
        raise ShadowPublicationError("ttl must be positive")
    expiry = _timestamp(expires_at, "expires_at") if expires_at is not None else decision + ttl
    if expiry <= decision:
        raise ShadowPublicationError("expires_at must be later than decision_time")
    run_path = _string(artifact.get("run_path", str(artifact_path.parent)), "run_path")
    target = candidate.get("target_name", candidate.get("target"))
    if isinstance(target, Mapping):
        target = target.get("name")
    target = _string(target, "candidate.target")
    candidate_signal = _string(candidate.get("signal"), "candidate.signal")
    published = max(datetime.now(UTC), decision)
    root = Path(output_dir)
    symbol_dir = root / symbol
    version = _next_version(symbol_dir)
    state_id = f"{symbol}-{version}-{digest[:16]}"
    artifact_ref = f"file://{artifact_path.resolve()}#sha256={digest}"
    state: dict[str, object] = {
        "schema_name": "profile-signal-state",
        "schema_version": 1,
        "state_id": state_id,
        "state_version": version,
        "symbol": symbol,
        "mode": "shadow",
        "decision_time": _format_timestamp(decision),
        "published_at": _format_timestamp(published),
        "valid_from": _format_timestamp(decision),
        "expires_at": _format_timestamp(expiry),
        "source": {
            "source_timestamp": _format_timestamp(source),
            "source_watermark": _format_timestamp(source),
            "input_window_start": _format_timestamp(window_start),
            "input_window_end": _format_timestamp(decision),
            "run_path": run_path,
            "artifact_ref": artifact_ref,
            "feature_builder_version": feature_definition_version,
        },
        "provenance": {
            "phase": "phase_2",
            "hypothesis_id": candidate_signal,
            "result_id": f"sha256:{digest}",
            "result_disposition": "candidate",
            "result_completed_at": _format_timestamp(source),
            "result_artifact_ref": artifact_ref,
            "data_extract_refs": [run_path],
            "target_definition": target,
            "feature_definition_version": feature_definition_version,
            "result_config_ref": artifact_ref,
            "signal": candidate_signal,
            "evidence": candidate["evidence"],
        },
        "quality": {
            "status": "valid",
            "missing_inputs": [],
            "excluded_reasons": [],
            "classification_quality": None,
            "completeness": 1.0,
            "stale": False,
            "diagnostic_code": None,
        },
        "controls": dict(_NEUTRAL_CONTROLS),
    }
    snapshot = symbol_dir / "snapshots" / f"{state_id}.json"
    _write_json(snapshot, state, replace=False)
    _write_json(symbol_dir / "latest.json", state, replace=True)
    return snapshot


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, metavar="RANKING_JSON", help="Saved UM ranking artifact")
    parser.add_argument("--output", required=True, metavar="OUTPUT_DIR", help="Shadow snapshot output directory")
    parser.add_argument("--symbol", required=True, help="Instrument symbol for the shadow state")
    parser.add_argument("--signal", help="Candidate signal to publish when the artifact has multiple candidates")
    parser.add_argument("--decision-time", help="UTC ISO-8601 decision timestamp")
    parser.add_argument("--source-timestamp", help="UTC ISO-8601 source timestamp")
    parser.add_argument("--expires-at", help="UTC ISO-8601 snapshot expiry timestamp")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Publish a candidate-only UM shadow snapshot from an explicit artifact."""
    args = _argument_parser().parse_args(argv)
    try:
        snapshot = publish_um_shadow_snapshot(
            args.artifact,
            args.output,
            symbol=args.symbol,
            signal=args.signal,
            decision_time=args.decision_time,
            source_timestamp=args.source_timestamp,
            expires_at=args.expires_at,
        )
    except ShadowPublicationError as exc:
        print(f"error: UM shadow publication failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"snapshot_path": str(snapshot)}, separators=(",", ":"), sort_keys=True))
    return 0


__all__ = ["ShadowPublicationError", "main", "publish_um_shadow_snapshot"]


if __name__ == "__main__":
    raise SystemExit(main())
