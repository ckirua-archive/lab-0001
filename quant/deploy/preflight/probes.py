"""System probes for the LIVE preflight gate.

Every check reads the world through one of these objects so the gate can be
driven offline from fixtures in tests. ``Real*`` talks to systemd / procfs;
``Fake*`` is constructed from literals.
"""

from __future__ import annotations

import os
import pwd
import re
import socket
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from unitfile import ServiceSection, parse_service_section

_UNIT_PROP_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class ProcInfo:
    pid: int
    cmdline: str
    environ: dict[str, str]
    # ``/proc/<pid>/cgroup`` contents - names the owning systemd unit, which is
    # how the gate tells a managed process from a hand-launched duplicate.
    cgroup: str = ""


@dataclass(frozen=True)
class UnitInfo:
    name: str
    fragment_path: str
    drop_in_paths: tuple[str, ...]
    load_state: str
    unit_file_state: str
    active_state: str
    main_pid: int
    exec_start_pre: tuple[str, ...]


class SystemdProbe:
    """Reads unit properties from ``systemctl --user show``."""

    def __init__(self, *, user_mode: bool = True) -> None:
        self._scope = "--user" if user_mode else "--system"
        self._cache: dict[str, UnitInfo] = {}

    def _show(self, unit: str, props: list[str]) -> dict[str, str]:
        cmd = ["systemctl", self._scope, "show", unit]
        cmd += [f"-p{p}" for p in props]
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=_UNIT_PROP_TIMEOUT_S,
            check=False,
        )
        out: dict[str, str] = {}
        for line in res.stdout.splitlines():
            k, _, v = line.partition("=")
            if k:
                out[k] = v
        return out

    def unit(self, name: str) -> UnitInfo:
        if name in self._cache:
            return self._cache[name]
        props = self._show(
            name,
            [
                "FragmentPath",
                "DropInPaths",
                "LoadState",
                "UnitFileState",
                "ActiveState",
                "MainPID",
                "ExecStartPre",
            ],
        )
        raw_pre = props.get("ExecStartPre", "")
        pre = tuple(m.group(1) for m in re.finditer(r"argv\[\]=([^;]+);", raw_pre))
        info = UnitInfo(
            name=name,
            fragment_path=props.get("FragmentPath", ""),
            drop_in_paths=tuple(p for p in props.get("DropInPaths", "").split() if p),
            load_state=props.get("LoadState", ""),
            unit_file_state=props.get("UnitFileState", ""),
            active_state=props.get("ActiveState", ""),
            main_pid=int(props.get("MainPID", "0") or 0),
            exec_start_pre=pre,
        )
        self._cache[name] = info
        return info

    def sections(self, name: str) -> list[ServiceSection]:
        """Fragment + drop-ins as parsed ``[Service]`` sections, in merge order."""
        info = self.unit(name)
        paths: list[str] = []
        if info.fragment_path:
            paths.append(info.fragment_path)
        paths.extend(info.drop_in_paths)
        out: list[ServiceSection] = []
        for p in paths:
            path = Path(p)
            if path.is_symlink() and os.readlink(path) == "/dev/null":
                continue
            if not path.is_file():
                continue
            out.append(parse_service_section(path))
        return out


@dataclass
class FakeSystemdProbe:
    """Unit metadata + parsed sections supplied directly by a test."""

    units: dict[str, UnitInfo] = field(default_factory=dict)
    unit_sections: dict[str, list[ServiceSection]] = field(default_factory=dict)

    def unit(self, name: str) -> UnitInfo:
        if name not in self.units:
            return UnitInfo(name, "", (), "not-found", "", "inactive", 0, ())
        return self.units[name]

    def sections(self, name: str) -> list[ServiceSection]:
        return list(self.unit_sections.get(name, []))


class ProcessProbe:
    """Enumerates this user's processes with cmdline + environment."""

    def __init__(self) -> None:
        self._procs: list[ProcInfo] | None = None

    def all(self) -> list[ProcInfo]:
        if self._procs is not None:
            return self._procs
        uid = os.getuid()
        out: list[ProcInfo] = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                if entry.stat().st_uid != uid:
                    continue
                cmd = (entry / "cmdline").read_bytes()
                raw_env = (entry / "environ").read_bytes()
            except (OSError, ValueError):
                continue
            cmdline = cmd.replace(b"\x00", b" ").decode("utf-8", "replace").strip()
            if not cmdline:
                continue
            env: dict[str, str] = {}
            for chunk in raw_env.split(b"\x00"):
                if not chunk:
                    continue
                k, _, v = chunk.decode("utf-8", "replace").partition("=")
                if k:
                    env[k] = v
            try:
                cgroup = (entry / "cgroup").read_text(errors="replace").strip()
            except OSError:
                cgroup = ""
            out.append(
                ProcInfo(
                    pid=int(entry.name),
                    cmdline=cmdline,
                    environ=env,
                    cgroup=cgroup,
                )
            )
        self._procs = out
        return out

    def alive(self, pid: int) -> bool:
        return pid > 0 and Path(f"/proc/{pid}").exists()

    def cmdline(self, pid: int) -> str:
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            return ""
        return raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()


@dataclass
class FakeProcessProbe:
    procs: list[ProcInfo] = field(default_factory=list)

    def all(self) -> list[ProcInfo]:
        return list(self.procs)

    def alive(self, pid: int) -> bool:
        return any(p.pid == pid for p in self.procs)

    def cmdline(self, pid: int) -> str:
        for p in self.procs:
            if p.pid == pid:
                return p.cmdline
        return ""


class FsProbe:
    """Filesystem + unix-socket reachability."""

    def exists(self, path: str) -> bool:
        return Path(path).exists()

    def read_text(self, path: str) -> str:
        return Path(path).read_text(encoding="utf-8", errors="replace")

    def is_socket(self, path: str) -> bool:
        p = Path(path)
        try:
            return p.is_socket()
        except OSError:
            return False

    def connect_unix(self, path: str, timeout_s: float = 1.5) -> str:
        """Return "" when a connect+close succeeds, else the error string."""
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(timeout_s)
            s.connect(path)
            return ""
        except OSError as e:
            return f"{type(e).__name__}: {e}"
        finally:
            try:
                s.close()
            except OSError:
                pass


@dataclass
class FakeFsProbe:
    files: dict[str, str] = field(default_factory=dict)
    sockets: dict[str, str] = field(default_factory=dict)  # path -> "" ok | error

    def exists(self, path: str) -> bool:
        return path in self.files or path in self.sockets

    def read_text(self, path: str) -> str:
        return self.files[path]

    def is_socket(self, path: str) -> bool:
        return path in self.sockets

    def connect_unix(self, path: str, timeout_s: float = 1.5) -> str:
        if path not in self.sockets:
            return "FileNotFoundError: [Errno 2] No such file or directory"
        return self.sockets[path]


def runtime_context() -> dict[str, str]:
    """Values for systemd specifier expansion (``%U``, ``%h``, ``%t``, ...)."""
    uid = os.getuid()
    try:
        user = pwd.getpwuid(uid).pw_name
    except KeyError:  # pragma: no cover - unusual container setups
        user = str(uid)
    return {
        "uid": str(uid),
        "user": user,
        "home": os.path.expanduser("~"),
        "runtime_dir": os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{uid}"),
    }
