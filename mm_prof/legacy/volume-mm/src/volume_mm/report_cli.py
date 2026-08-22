"""Generate an evidence report from one persisted experiment artifact."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from .real_report import RealReport, generate_real_report


class ReportCliError(RuntimeError):
    """The generated report cannot be represented safely by the command line."""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate an evidence report for one experiment artifact.")
    parser.add_argument("artifact", type=Path, help="persisted experiment artifact JSON path")
    parser.add_argument("output_directory", type=Path, help="directory for the JSON and Markdown reports")
    return parser


def _classification(report: RealReport) -> str:
    assessment = report.payload.get("assessment")
    if not isinstance(assessment, Mapping):
        raise ReportCliError("generated report assessment must be an object")
    classification = assessment.get("classification")
    if not isinstance(classification, str) or not classification:
        raise ReportCliError("generated report classification must be a non-empty string")
    if report.payload.get("artifact_verdict") == "rejected" and classification != "rejected":
        raise ReportCliError("a rejected artifact must retain the rejected classification")
    return classification


def main(argv: Sequence[str] | None = None) -> int:
    """Generate a report and print its paths and classification as JSON."""

    parser = _parser()
    arguments = parser.parse_args(argv)
    try:
        report = generate_real_report(arguments.artifact, output_directory=arguments.output_directory)
        summary = {
            "classification": _classification(report),
            "json_path": str(report.json_path),
            "markdown_path": str(report.markdown_path),
        }
    except (OSError, ValueError, ReportCliError) as error:
        parser.error(str(error))
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
