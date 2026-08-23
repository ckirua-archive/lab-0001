#!/usr/bin/env python3
"""Frozen Binance Vision external replay of one buffered configuration."""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    from binance_frozen_data import ASSETS, FrozenMarketData, load_frozen_market_data
    from buffered_defensive_replay import (
        ASSETS as BUFFERED_ASSETS,
        BAR_SECONDS,
        CONFIGURATION,
        PROFILE_BARS,
        STARTING_EQUITY_USD,
        TICK_BAR_TRADES,
        causal_signal,
        iso_timestamp,
        simulate,
    )
except ImportError:  # Also support execution as a package module.
    from .binance_frozen_data import ASSETS, FrozenMarketData, load_frozen_market_data
    from .buffered_defensive_replay import (
        ASSETS as BUFFERED_ASSETS,
        BAR_SECONDS,
        CONFIGURATION,
        PROFILE_BARS,
        STARTING_EQUITY_USD,
        TICK_BAR_TRADES,
        causal_signal,
        iso_timestamp,
        simulate,
    )

HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / "untouched_window_assessment.json"
JSON_OUTPUT = HERE / "frozen_external_replay.json"
MARKDOWN_OUTPUT = HERE / "FROZEN_EXTERNAL_REPLAY.md"
BUNDLE_DIRECTORY_NAME = ".frozen_external_replay_bundles"
CURRENT_POINTER_NAME = "frozen_external_replay_current"
WARMUP_START = 1_775_001_600
FOLDS = (
    (1, "May 2026", 1_777_593_600, 1_780_272_000),
    (2, "June 2026", 1_780_272_000, 1_782_864_000),
    (3, "July 2026", 1_782_864_000, 1_785_542_400),
)
SCORED_START = FOLDS[0][2]
SCORED_END_EXCLUSIVE = FOLDS[-1][3]
_HEX = frozenset("0123456789abcdef")

CHRONOLOGY_STATEMENT = (
    "The pre-run assessment/process chronology exists in the research session but lacked an immutable "
    "external timestamp or committed hash before outcome generation. The external replay is outcome-sealed "
    "by documented process but is not cryptographically timestamp-proven. The exact original replay "
    "completion time was not recorded in-result; no retroactive trusted timestamp is asserted."
)


def _normalise_sha256(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip().lower().removeprefix("sha256:")
    return value if len(value) == 64 and set(value) <= _HEX else None


def _manifest_contract(path: Path) -> tuple[str, str, tuple[str, ...]]:
    """Validate the pre-run assessment contract and return its fingerprints plus ZIP keys."""
    try:
        raw = path.read_bytes()
        manifest = json.loads(raw)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot read frozen manifest {path}") from error
    frozen = manifest.get("frozen_window")
    guardrail = manifest.get("guardrail")
    loader = manifest.get("loader_manifest")
    expected_folds = [
        {"fold": number, "start_utc": iso_timestamp(start), "end_exclusive_utc": iso_timestamp(end)}
        for number, _label, start, end in FOLDS
    ]
    if not isinstance(frozen, Mapping) or frozen.get("folds") != expected_folds:
        raise RuntimeError("manifest does not contain the frozen May/June/July folds")
    if (
        frozen.get("warmup_start_utc") != iso_timestamp(WARMUP_START)
        or frozen.get("scored_start_utc") != iso_timestamp(SCORED_START)
        or frozen.get("scored_end_exclusive_utc") != iso_timestamp(SCORED_END_EXCLUSIVE)
        or frozen.get("outcome_status") != "UNSEEN"
        or frozen.get("all_required_daily_objects_present") is not True
    ):
        raise RuntimeError("manifest frozen-window assessment is incomplete or changed")
    if not isinstance(guardrail, Mapping) or any(
        guardrail.get(key) is not False
        for key in ("returns_constructed", "signals_or_positions_constructed", "strategy_outcomes_inspected")
    ):
        raise RuntimeError("manifest outcome guardrail is incomplete or changed")
    if not isinstance(loader, Mapping) or (
        loader.get("source_id") != "binance_vision_usdm_daily_aggtrades"
        or loader.get("required_date_interval") != {"start": "2026-04-01", "end_exclusive": "2026-08-01"}
        or loader.get("symbols") != {asset: f"{asset}USDT" for asset in ASSETS}
    ):
        raise RuntimeError("manifest loader source, symbols, or interval changed")
    objects = loader.get("objects")
    if not isinstance(objects, list):
        raise RuntimeError("manifest archive inventory is missing")
    keys = tuple(item.get("key") for item in objects if isinstance(item, Mapping))
    if len(keys) != 4 * 122 or len(keys) != len(objects) or len(set(keys)) != len(keys):
        raise RuntimeError("manifest archive inventory is incomplete or malformed")
    if any(not isinstance(key, str) for key in keys):
        raise RuntimeError("manifest archive key is malformed")
    canonical = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), hashlib.sha256(canonical).hexdigest(), keys


def _jsonable(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _validated_provenance(
    provenance: object,
    path: Path,
    manifest_sha256: str,
    manifest_fingerprint: str,
    manifest_keys: Sequence[str],
) -> dict[str, object]:
    """Fail closed unless every manifest ZIP has a published verified SHA-256."""
    if not isinstance(provenance, Mapping):
        raise RuntimeError("loader provenance is missing")
    reported = _normalise_sha256(provenance.get("manifest_sha256"))
    if reported != manifest_sha256:
        raise RuntimeError("loader provenance does not match the raw manifest fingerprint")
    count = len(manifest_keys)
    if (
        provenance.get("manifest_object_count") != count
        or provenance.get("verified_archive_count") != count
        or provenance.get("all_checksums_verified") is not True
    ):
        raise RuntimeError("loader did not attest verification of every frozen archive")
    checksums = provenance.get("archive_checksums")
    if not isinstance(checksums, Mapping) or set(checksums) != set(manifest_keys):
        raise RuntimeError("loader checksum inventory does not match the manifest")
    normalised = {key: _normalise_sha256(checksums[key]) for key in manifest_keys}
    if any(value is None for value in normalised.values()):
        raise RuntimeError("loader checksum inventory contains an invalid SHA-256")
    canonical = _normalise_sha256(provenance.get("manifest_fingerprint"))
    if canonical != manifest_fingerprint:
        raise RuntimeError("loader provenance does not match the canonical manifest fingerprint")
    return {
        "manifest_path": str(path.resolve()),
        "manifest_sha256": manifest_sha256,
        "assessment_file_path": str(path.resolve()),
        "assessment_file_sha256": manifest_sha256,
        "manifest_fingerprint": canonical,
        "manifest_object_count": count,
        "verified_archive_count": count,
        "all_checksums_verified": True,
        "archive_checksums": normalised,
        "loader": _jsonable(provenance),
    }


def _validate_arrays(data: FrozenMarketData) -> tuple[np.ndarray, ...]:
    timestamps = np.asarray(data.close_timestamps)
    price = np.asarray(data.price, dtype=float)
    center = np.asarray(data.profile_center, dtype=float)
    dispersion = np.asarray(data.profile_dispersion, dtype=float)
    if timestamps.ndim != 1 or not np.issubdtype(timestamps.dtype, np.integer):
        raise RuntimeError("close timestamps must be a nonempty integer vector")
    timestamps = timestamps.astype(np.int64, copy=False)
    shape = (len(timestamps), len(ASSETS))
    if len(timestamps) == 0 or any(values.shape != shape for values in (price, center, dispersion)):
        raise RuntimeError("frozen market arrays are incomplete or have the wrong asset order")
    if tuple(ASSETS) != tuple(BUFFERED_ASSETS):
        raise RuntimeError("loader and simulator asset orders differ")
    if np.any(np.diff(timestamps) != BAR_SECONDS) or np.any(timestamps % BAR_SECONDS != 0):
        raise RuntimeError("five-minute close grid is incomplete or not Unix aligned")
    if timestamps[0] < WARMUP_START or timestamps[0] > WARMUP_START + BAR_SECONDS:
        raise RuntimeError("April-only warmup does not begin at its frozen boundary")
    for _number, label, boundary, end_exclusive in FOLDS:
        start = int(np.searchsorted(timestamps, boundary, side="left"))
        stop = int(np.searchsorted(timestamps, end_exclusive, side="left"))
        expected = (end_exclusive - boundary) // BAR_SECONDS
        if stop - start != expected or timestamps[start] < boundary or timestamps[stop - 1] >= end_exclusive:
            raise RuntimeError(f"{label} does not have complete end-exclusive close ownership")
        for name, values in (("price", price), ("profile center", center), ("profile dispersion", dispersion)):
            if not np.all(np.isfinite(values[start:stop])):
                raise RuntimeError(f"{name} is incomplete in {label}")
        if np.any(price[start:stop] <= 0) or np.any(center[start:stop] <= 0) or np.any(dispersion[start:stop] < 0):
            raise RuntimeError(f"invalid market/profile state in {label}")
    return timestamps, price, center, dispersion


def build_report(data: FrozenMarketData, manifest_path: Path | str = DEFAULT_MANIFEST) -> dict[str, object]:
    """Validate provenance before deriving outcomes, then run exactly three folds."""
    path = Path(manifest_path)
    manifest_sha256, manifest_fingerprint, manifest_keys = _manifest_contract(path)
    provenance = _validated_provenance(
        data.provenance, path, manifest_sha256, manifest_fingerprint, manifest_keys
    )
    timestamps, price, center, dispersion = _validate_arrays(data)

    # First scored-data derivation: every structural and integrity check is done.
    returns, direction, strength, edge_z, indicator_start = causal_signal(price, center, dispersion)
    folds: list[dict[str, object]] = []
    fold_results: list[dict[str, object]] = []
    for number, label, boundary, end_exclusive in FOLDS:
        start = int(np.searchsorted(timestamps, boundary, side="left"))
        stop = int(np.searchsorted(timestamps, end_exclusive, side="left"))
        end = stop - 1
        if start < indicator_start:
            raise RuntimeError(f"April warmup is insufficient for {label}")
        fold = {
            "fold": number,
            "label": label,
            "start_index": start,
            "end_index": end,
            "boundary_start_ts": boundary,
            "boundary_end_exclusive_ts": end_exclusive,
            "boundary_start": iso_timestamp(boundary),
            "boundary_end_exclusive": iso_timestamp(end_exclusive),
            "first_owned_close": iso_timestamp(timestamps[start]),
            "last_owned_close": iso_timestamp(timestamps[end]),
            "close_count": stop - start,
            "ownership": "start <= close timestamp < end_exclusive",
            "asset_buy_hold_returns": {
                asset: float(price[end, column] / price[start, column] - 1.0)
                for column, asset in enumerate(ASSETS)
            },
        }
        result = simulate(timestamps, price, returns, direction, strength, edge_z, start, end)
        result["fold"] = number
        opening = result.get("equity_points", [{}])[0]
        if (
            opening.get("timestamp") != fold["first_owned_close"]
            or opening.get("equity_usd") != STARTING_EQUITY_USD
            or opening.get("cash_usd") != STARTING_EQUITY_USD
            or any(opening.get("holdings_usd", {}).get(asset) != 0.0 for asset in ASSETS)
        ):
            raise RuntimeError(f"{label} did not independently reset to $100 cash")
        folds.append(fold)
        fold_results.append(result)

    positive = all(item["return"] > 0.0 for item in fold_results)
    worst_mdd = min(item["max_drawdown"] for item in fold_results)
    violations = sum(item["exposure_limit_violations"] for item in fold_results)
    gate = {
        "rule": "all three net fold returns > 0; worst MDD >= -20%; zero exposure violations",
        "all_three_net_fold_returns_gt_zero": bool(positive),
        "worst_mdd_gte_negative_20_percent": bool(worst_mdd >= -0.20),
        "zero_exposure_violations": bool(violations == 0),
    }
    gate["pass"] = bool(
        gate["all_three_net_fold_returns_gt_zero"]
        and gate["worst_mdd_gte_negative_20_percent"]
        and gate["zero_exposure_violations"]
    )
    conclusion = (
        "FROZEN EXTERNAL RESULT — ACCEPT: the unchanged buffered defensive configuration passed the exact all-fold gate."
        if gate["pass"]
        else "FROZEN EXTERNAL RESULT — REJECT: the unchanged buffered defensive configuration failed the exact all-fold gate; no alternative was evaluated."
    )
    replay_completed_at_utc = (
        datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    )
    return {
        "experiment": "frozen Binance external replay",
        "configuration_source": "buffered_defensive_replay.py (unchanged)",
        "configuration": copy.deepcopy(CONFIGURATION),
        "replay_completed_at_utc": replay_completed_at_utc,
        "chronology": {
            "statement": CHRONOLOGY_STATEMENT,
            "pre_run_assessment_process_recorded_in_research_session": True,
            "immutable_external_timestamp_before_outcome_generation": False,
            "committed_assessment_hash_before_outcome_generation": False,
            "cryptographically_timestamp_proven": False,
        },
        "data": {
            "source": "Binance Vision USD-M futures daily aggTrades",
            "instrument": "USD-M perpetual futures",
            "assets": list(ASSETS),
            "profile": f"{PROFILE_BARS} prior completed sequential {TICK_BAR_TRADES}-aggTrade bars",
            "five_minute_close_count": int(len(timestamps)),
            "trade_counts": _jsonable(data.trade_counts),
            "completed_300_aggtrade_group_counts": _jsonable(data.profile_group_counts),
            "warmup_start": iso_timestamp(WARMUP_START),
            "scored_start": iso_timestamp(SCORED_START),
            "scored_end_exclusive": iso_timestamp(SCORED_END_EXCLUSIVE),
            "timestamp_convention": "Unix-aligned five-minute VWAP closes; fold ownership is start-inclusive/end-exclusive.",
        },
        "provenance": provenance,
        "protocol": {
            "starting_equity_usd_per_fold": STARTING_EQUITY_USD,
            "warmup": "April 2026 initializes causal indicators only and is never simulated or scored.",
            "folds": "May, June, and July 2026 are independent $100 cash simulations.",
            "source": "Binance Vision USD-M futures aggTrades, not Kraken prints.",
            "profile_causality": "Exactly 48 prior completed sequential 300-aggTrade groups, visible only after each final transaction timestamp.",
            "mechanics": "Causal signal, dollar-holdings accounting, target buffers, costs, rails, and simulator are imported unchanged from buffered_defensive_replay.py.",
            "model_selection": "Exactly one frozen configuration; no parameter selection or sweep.",
            "recording": "No intermediate outcome is emitted; both outputs are staged after all folds finish.",
        },
        "folds": folds,
        "result": {
            "folds": fold_results,
            "mean_return": float(np.mean([item["return"] for item in fold_results])),
            "positive_folds": int(sum(item["return"] > 0 for item in fold_results)),
            "worst_fold_drawdown": float(worst_mdd),
            "total_exposure_limit_violations": int(violations),
            "total_queued_reductions": int(sum(item["queued_reduction_count"] for item in fold_results)),
            "pass_fail_gate": gate,
            "conclusion": conclusion,
        },
    }


def markdown(report: Mapping[str, object]) -> str:
    result = report["result"]
    config = report["configuration"]
    provenance = report["provenance"]
    rails = config["acceptance_rails"]
    buffers = config["scheduled_target_buffers"]
    completed_at = report.get("replay_completed_at_utc")
    completion_line = (
        f"- Regenerated replay completed at (UTC, recorded after all folds and before output publication): `{completed_at}`"
        if completed_at
        else "- Replay completion timestamp: not recorded in the original result; no retroactive trusted timestamp is asserted."
    )
    lines = [
        "# Frozen Binance External Replay",
        "",
        "## Frozen protocol",
        "",
        "One unchanged `buffered_overlay_defensive` configuration is run. April 2026 initializes indicators only; May, June, and July are independent scored folds, each reset to **$100 cash and zero inventory**. There is no parameter selection or sweep.",
        "",
        "- **Source:** Binance Vision USD-M futures aggTrades, not Kraken prints.",
        f"- **Profile:** exactly {PROFILE_BARS} prior completed sequential {TICK_BAR_TRADES}-aggTrade groups; each becomes visible only after its final transaction timestamp.",
        "- **Fold ownership:** `start <= five-minute close timestamp < end_exclusive`.",
        "- **Mechanics:** causal signal, dollar-holdings ledger, buffers, costs, rails, queued reductions, and simulator are imported unchanged.",
        "",
        "## Assessment and checksum provenance",
        "",
        f"- Assessment file referenced by this run: `{provenance['assessment_file_path']}`",
        f"- Assessment file SHA-256 referenced by this run: `{provenance['assessment_file_sha256']}`",
        f"- Canonical manifest fingerprint: `{provenance['manifest_fingerprint']}`",
        f"- Published checksums verified before parsing: {provenance['verified_archive_count']} / {provenance['manifest_object_count']}",
        "- Complete per-object checksum provenance is in `frozen_external_replay.json`.",
        completion_line,
        "",
        str(report["chronology"]["statement"]),
        "",
        "## Unchanged configuration",
        "",
        "| Ann. vol | Schedule | Profile | Edge gate / tilt | Step | Soft / hard DD | Cost |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        f"| {config['annual_volatility_target']:.0%} | {config['scheduled_decision_bars']} closes | {PROFILE_BARS} × {TICK_BAR_TRADES} aggTrades | {config['edge_gate']:.2f} / {config['edge_tilt']:.2f} | {config['inventory_step']:.0%} | {config['drawdown_soft']:.0%} / {config['drawdown_hard']:.0%} | {config['one_way_cost_bps']:.0f} bps |",
        "",
        "| Limit | Rail | Target buffer |",
        "|---|---:|---:|",
        f"| Single asset | {rails['single_asset']:.1%} | {buffers['single_asset']:.1%} |",
        f"| Gross | {rails['gross']:.1%} | {buffers['gross']:.1%} |",
        f"| Absolute net | {rails['absolute_net']:.1%} | {buffers['absolute_net']:.1%} |",
        "",
        "## Three independent folds after all costs",
        "",
        "| Fold | Owned close interval UTC | Return | MDD | Turnover | Cost | Trades | Peak gross | Peak abs net | Peak asset | Violations |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fold, item in zip(report["folds"], result["folds"]):
        lines.append(
            f"| {fold['fold']} | {fold['boundary_start']} to {fold['boundary_end_exclusive']} (exclusive) | "
            f"{item['return']:.2%} | {item['max_drawdown']:.2%} | {item['total_turnover']:.4f} | "
            f"${item['estimated_cost_usd']:.4f} | {item['trade_count']} | {item['peak_gross_exposure']:.4f} | "
            f"{item['peak_abs_net_exposure']:.4f} | {item['peak_single_asset_exposure']:.4f} | {item['exposure_limit_violations']} |"
        )
    gate = result["pass_fail_gate"]
    lines += [
        "", "## Exact all-fold gate", "",
        "**All three net fold returns > 0; worst MDD ≥ -20%; zero exposure violations.** Every condition must pass.", "",
        f"- All three net returns > 0: **{'PASS' if gate['all_three_net_fold_returns_gt_zero'] else 'FAIL'}**",
        f"- Worst MDD ≥ -20% ({result['worst_fold_drawdown']:.2%}): **{'PASS' if gate['worst_mdd_gte_negative_20_percent'] else 'FAIL'}**",
        f"- Zero exposure violations ({result['total_exposure_limit_violations']}): **{'PASS' if gate['zero_exposure_violations'] else 'FAIL'}**",
        f"- **Overall: {'PASS' if gate['pass'] else 'FAIL'}**", "", str(result["conclusion"]), "",
    ]
    return "\n".join(lines)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def _publication_lock(directory: Path) -> Iterator[None]:
    """Serialize publishers without adding a persistent lock artifact."""
    descriptor = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _pair_digest(files: tuple[tuple[str, bytes], ...]) -> str:
    digest = hashlib.sha256()
    for name, contents in files:
        encoded_name = name.encode("utf-8")
        digest.update(len(encoded_name).to_bytes(4, "big"))
        digest.update(encoded_name)
        digest.update(len(contents).to_bytes(8, "big"))
        digest.update(contents)
    return digest.hexdigest()


def _write_bundle_file(path: Path, contents: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(contents)
        handle.flush()
        os.fsync(handle.fileno())


def _file_sha256(path: Path) -> bytes:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").digest()


def _bundle_matches(bundle: Path, files: tuple[tuple[str, bytes], ...]) -> bool:
    expected_names = {name for name, _contents in files}
    if {entry.name for entry in bundle.iterdir()} != expected_names:
        return False
    return all(
        (bundle / name).is_file()
        and (bundle / name).stat().st_size == len(contents)
        and _file_sha256(bundle / name) == hashlib.sha256(contents).digest()
        for name, contents in files
    )


def _install_bundle(
    bundle_root: Path, files: tuple[tuple[str, bytes], ...]
) -> tuple[Path, bool]:
    bundle_root.mkdir(parents=True, exist_ok=True)
    _fsync_directory(bundle_root.parent)
    destination = bundle_root / f"bundle-{_pair_digest(files)}"
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=bundle_root))
    installed = False
    try:
        for name, contents in files:
            _write_bundle_file(staging / name, contents)
        _fsync_directory(staging)
        if destination.is_symlink() or destination.exists():
            if not destination.is_dir() or not _bundle_matches(destination, files):
                raise RuntimeError(f"content-addressed bundle collision: {destination}")
        else:
            os.rename(staging, destination)
            installed = True
        _fsync_directory(bundle_root)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination, installed


def _temporary_symlink(link: Path, target: str) -> Path:
    descriptor, name = tempfile.mkstemp(
        prefix=f".{link.name}.", suffix=".tmp", dir=link.parent
    )
    os.close(descriptor)
    temporary = Path(name)
    temporary.unlink()
    try:
        os.symlink(target, temporary)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def _relative_bundle_target(bundle: Path, directory: Path) -> str:
    return os.path.relpath(bundle, directory)


def _atomic_replace_pointer(
    pointer: Path, bundle: Path, mark_switched: Callable[[], None]
) -> None:
    temporary = _temporary_symlink(
        pointer, _relative_bundle_target(bundle, pointer.parent)
    )
    try:
        _fsync_directory(pointer.parent)
        os.replace(temporary, pointer)
        mark_switched()
        _fsync_directory(pointer.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _initialize_pointer(pointer: Path, bundle: Path) -> None:
    target = _relative_bundle_target(bundle, pointer.parent)
    try:
        os.symlink(target, pointer)
    except FileExistsError:
        if not pointer.is_symlink():
            raise RuntimeError(f"publication pointer is not a symlink: {pointer}")
        if pointer.resolve() != bundle.resolve():
            raise RuntimeError(f"publication pointer does not identify the old pair: {pointer}")
    _fsync_directory(pointer.parent)


def _expected_output_target(pointer: Path, output: Path) -> str:
    return f"{pointer.name}/{output.name}"


def _replace_regular_outputs_with_links(
    outputs: tuple[Path, Path], pointer: Path
) -> None:
    backups: list[tuple[Path, Path]] = []
    replaced: list[tuple[Path, Path]] = []
    try:
        for output in outputs:
            expected = _expected_output_target(pointer, output)
            if output.is_symlink():
                if os.readlink(output) != expected:
                    raise RuntimeError(f"unexpected output symlink target: {output}")
                continue
            if not output.is_file():
                raise RuntimeError(
                    f"output is neither a regular file nor the stable symlink: {output}"
                )
            descriptor, name = tempfile.mkstemp(
                prefix=f".{output.name}.", suffix=".bak", dir=output.parent
            )
            os.close(descriptor)
            backup = Path(name)
            backup.unlink()
            os.link(output, backup)
            backups.append((output, backup))
            temporary = _temporary_symlink(output, expected)
            try:
                os.replace(temporary, output)
            finally:
                temporary.unlink(missing_ok=True)
            replaced.append((output, backup))
        _fsync_directory(pointer.parent)
    except BaseException:
        for output, backup in reversed(replaced):
            os.replace(backup, output)
        _fsync_directory(pointer.parent)
        raise
    finally:
        for _output, backup in backups:
            backup.unlink(missing_ok=True)


def _ensure_stable_layout(
    outputs: tuple[Path, Path],
    pointer: Path,
    bundle_root: Path,
    created_outputs: set[Path],
) -> None:
    states = [
        "link" if output.is_symlink() else "file" if output.is_file() else "missing"
        for output in outputs
    ]
    if states == ["missing", "missing"]:
        temporaries: list[Path] = []
        try:
            for output in outputs:
                temporaries.append(
                    _temporary_symlink(
                        output, _expected_output_target(pointer, output)
                    )
                )
            for temporary, output in zip(temporaries, outputs):
                os.replace(temporary, output)
                created_outputs.add(output)
            _fsync_directory(pointer.parent)
        finally:
            for temporary in temporaries:
                temporary.unlink(missing_ok=True)
        return
    if "missing" in states:
        raise RuntimeError("the generated artifact pair is incomplete")
    if states == ["link", "link"]:
        for output in outputs:
            if os.readlink(output) != _expected_output_target(pointer, output):
                raise RuntimeError(f"unexpected output symlink target: {output}")
        if not pointer.is_symlink():
            raise RuntimeError(f"publication pointer is not a symlink: {pointer}")
        _current_bundle(pointer, bundle_root)
        return
    regular_files = tuple(
        output for output, state in zip(outputs, states) if state == "file"
    )
    if states == ["file", "file"]:
        if pointer.is_symlink():
            old_bundle = _current_bundle(pointer, bundle_root)
            assert old_bundle is not None
            for output in outputs:
                bundled_output = old_bundle / output.name
                if (
                    not bundled_output.is_file()
                    or bundled_output.stat().st_size != output.stat().st_size
                    or _file_sha256(bundled_output) != _file_sha256(output)
                ):
                    raise RuntimeError(
                        "publication pointer does not identify the regular-file pair"
                    )
        elif pointer.exists():
            raise RuntimeError(f"publication pointer is not a symlink: {pointer}")
        else:
            old_files = tuple((output.name, output.read_bytes()) for output in outputs)
            old_bundle, _installed = _install_bundle(bundle_root, old_files)
            _initialize_pointer(pointer, old_bundle)
    else:
        current_bundle = _current_bundle(pointer, bundle_root)
        if current_bundle is None:
            raise RuntimeError("mixed migration state has no publication pointer")
        for output in regular_files:
            current_file = current_bundle / output.name
            if (
                not current_file.is_file()
                or current_file.stat().st_size != output.stat().st_size
                or _file_sha256(current_file) != _file_sha256(output)
            ):
                raise RuntimeError("mixed migration state does not contain one identical pair")
    _replace_regular_outputs_with_links(outputs, pointer)


def _current_bundle(pointer: Path, bundle_root: Path) -> Path | None:
    if not pointer.is_symlink():
        return None
    target = pointer.resolve()
    resolved_root = bundle_root.resolve()
    if (
        target.parent != resolved_root
        or not target.name.startswith("bundle-")
        or not target.is_dir()
    ):
        raise RuntimeError(f"publication pointer escapes the bundle directory: {pointer}")
    return target


def _remove_obsolete_bundles(bundle_root: Path, current_bundle: Path) -> None:
    for candidate in bundle_root.iterdir():
        if (
            candidate != current_bundle
            and not candidate.is_symlink()
            and candidate.is_dir()
            and candidate.name.startswith(("bundle-", ".staging-"))
        ):
            shutil.rmtree(candidate)
    _fsync_directory(bundle_root)


def atomic_write_outputs(
    report: Mapping[str, object],
    json_path: Path | str = JSON_OUTPUT,
    markdown_path: Path | str = MARKDOWN_OUTPUT,
) -> None:
    """Publish both outputs by one atomic replacement of their shared pointer."""
    json_path, markdown_path = Path(json_path), Path(markdown_path)
    if json_path.parent.resolve() != markdown_path.parent.resolve():
        raise ValueError("paired outputs must have the same parent directory")
    if json_path.name == markdown_path.name:
        raise ValueError("paired outputs must have distinct names")
    directory = json_path.parent
    directory.mkdir(parents=True, exist_ok=True)
    pointer = directory / CURRENT_POINTER_NAME
    bundle_root = directory / BUNDLE_DIRECTORY_NAME
    files = (
        (
            json_path.name,
            (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8"),
        ),
        (markdown_path.name, markdown(report).encode("utf-8")),
    )

    with _publication_lock(directory):
        created_outputs: set[Path] = set()
        new_bundle, installed = _install_bundle(bundle_root, files)
        switched = False

        def mark_switched() -> None:
            nonlocal switched
            switched = True

        try:
            _ensure_stable_layout(
                (json_path, markdown_path),
                pointer,
                bundle_root,
                created_outputs,
            )
            _atomic_replace_pointer(pointer, new_bundle, mark_switched)
            _remove_obsolete_bundles(bundle_root, new_bundle)
        except BaseException as error:
            cleanup_errors: list[BaseException] = []
            if not switched:
                outputs_removed = False
                for output in created_outputs:
                    try:
                        if (
                            output.is_symlink()
                            and os.readlink(output)
                            == _expected_output_target(pointer, output)
                        ):
                            output.unlink()
                            outputs_removed = True
                    except BaseException as cleanup_error:
                        cleanup_errors.append(cleanup_error)
                if outputs_removed:
                    try:
                        _fsync_directory(directory)
                    except BaseException as cleanup_error:
                        cleanup_errors.append(cleanup_error)
                if installed:
                    try:
                        shutil.rmtree(new_bundle)
                        _fsync_directory(bundle_root)
                    except BaseException as cleanup_error:
                        cleanup_errors.append(cleanup_error)
            for cleanup_error in cleanup_errors:
                error.add_note(f"publication cleanup also failed: {cleanup_error!r}")
            raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--no-acquire", action="store_true", help="require an already verified cache")
    arguments = parser.parse_args(argv)
    data = load_frozen_market_data(
        manifest_path=arguments.manifest,
        cache_dir=arguments.cache_dir,
        acquire=not arguments.no_acquire,
    )
    report = build_report(data, arguments.manifest)
    atomic_write_outputs(report)
    result = report["result"]
    print(json.dumps({
        "conclusion": result["conclusion"],
        "fold_returns": [item["return"] for item in result["folds"]],
        "worst_mdd": result["worst_fold_drawdown"],
        "exposure_violations": result["total_exposure_limit_violations"],
        "pass": result["pass_fail_gate"]["pass"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
