"""CLI entry: ``python -m eth_md …`` (run from research/ with PYTHONPATH)."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in {"-h", "--help"}:
        print("usage: python -m eth_md {schema|collect|coverage} ...")
        return 0 if argv and argv[0] in {"-h", "--help"} else 1
    cmd, rest = argv[0], argv[1:]
    if cmd == "schema":
        from .schema import main as schema_main

        return schema_main(rest)
    if cmd in {"collect", "collector"}:
        from .collector import main as collector_main

        return collector_main(rest)
    if cmd in {"coverage", "cover"}:
        from .coverage import main as coverage_main

        return coverage_main(rest)
    print(f"unknown command: {cmd}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
