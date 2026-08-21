"""Minimal systemd unit-file reader: enough to resolve effective ``[Service]``.

Only the directives the LIVE preflight gate reasons about are parsed. Values are
tokenised the way systemd does (shell-like quoting), so ``Environment="A=b c"``
and bare ``Environment=`` resets behave the same as in the real merge.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ServiceSection:
    """The ``[Service]`` directives of one unit fragment or drop-in."""

    path: Path
    # Ordered assignments so a later duplicate inside one file still wins.
    environment: list[tuple[str, str]] = field(default_factory=list)
    # True when the file contains a bare ``Environment=`` (a reset).
    resets_environment: bool = False
    exec_start_pre: list[str] = field(default_factory=list)
    resets_exec_start_pre: bool = False
    environment_files: list[str] = field(default_factory=list)

    def env_keys(self) -> set[str]:
        return {k for k, _ in self.environment}

    def env_value(self, key: str) -> str | None:
        for k, v in reversed(self.environment):
            if k == key:
                return v
        return None


def _logical_lines(text: str) -> list[str]:
    """Join systemd continuation lines and drop comments/blanks."""
    out: list[str] = []
    pending: list[str] = []
    for raw in text.splitlines():
        line = raw.rstrip("\n")
        if pending:
            pending.append(line.strip())
        else:
            stripped = line.strip()
            if not stripped or stripped[0] in "#;":
                continue
            pending.append(stripped)
        if pending[-1].endswith("\\"):
            pending[-1] = pending[-1][:-1].rstrip()
            continue
        out.append(" ".join(p for p in pending if p))
        pending = []
    if pending:
        out.append(" ".join(p for p in pending if p))
    return out


def _split_assignments(value: str) -> list[tuple[str, str]]:
    """Split a systemd ``Environment=`` value into ``(key, value)`` pairs."""
    try:
        tokens = shlex.split(value, comments=False, posix=True)
    except ValueError:
        # Unbalanced quotes: fall back to whitespace split so the caller still
        # sees which keys the file touches.
        tokens = value.split()
    pairs: list[tuple[str, str]] = []
    for tok in tokens:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        k = k.strip()
        if k:
            pairs.append((k, v))
    return pairs


def parse_service_section(path: str | Path) -> ServiceSection:
    """Parse the ``[Service]`` section of a unit fragment or drop-in file."""
    p = Path(path)
    sec = ServiceSection(path=p)
    text = p.read_text(encoding="utf-8", errors="replace")
    in_service = False
    for line in _logical_lines(text):
        if line.startswith("["):
            in_service = line.strip().lower() == "[service]"
            continue
        if not in_service or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if key == "Environment":
            if not value:
                sec.resets_environment = True
                sec.environment.clear()
                continue
            sec.environment.extend(_split_assignments(value))
        elif key == "ExecStartPre":
            if not value:
                sec.resets_exec_start_pre = True
                sec.exec_start_pre.clear()
                continue
            sec.exec_start_pre.append(value)
        elif key == "EnvironmentFile":
            if value:
                sec.environment_files.append(value)
    return sec


def merge_environment(sections: list[ServiceSection]) -> dict[str, str]:
    """Merge ``Environment=`` across fragment + drop-ins in application order."""
    env: dict[str, str] = {}
    for sec in sections:
        if sec.resets_environment and not sec.environment:
            env.clear()
        for k, v in sec.environment:
            env[k] = v
    return env


def expand_specifiers(
    value: str, *, uid: int, user: str, home: str, runtime_dir: str, unit: str = ""
) -> str:
    """Expand the systemd specifiers used by this repo's unit files."""
    out = value
    for spec, repl in (
        ("%U", str(uid)),
        ("%u", user),
        ("%h", home),
        ("%t", runtime_dir),
        ("%n", unit),
    ):
        out = out.replace(spec, repl)
    return out.replace("%%", "%")
