#!/usr/bin/env python3
"""Shared LIVE preflight gate for Deribit / Kraken trading units.

Runs as a systemd ``ExecStartPre`` and refuses to let a LIVE unit start unless
every declared invariant holds. Each check emits exactly one journal line so an
operator reading ``journalctl`` can tell which invariant failed and why.

Hand run (offline, no side effects):

    deploy/preflight/live_preflight.sh --unit kraken-mm.service
    deploy/preflight/live_preflight.sh --unit deribit-mm.service --explain

The declared invariants live in ``profiles/<unit>.conf``. Approved LIVE symbols
are part of that file on purpose: adding one is a reviewable edit, never an
environment tweak.
"""

from __future__ import annotations

import argparse
import compileall
import configparser
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from glob import glob
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from probes import (  # noqa: E402
    FsProbe,
    ProcessProbe,
    SystemdProbe,
    runtime_context,
)
from unitfile import (  # noqa: E402
    ServiceSection,
    expand_specifiers,
    merge_environment,
)

PROFILE_DIR = Path(__file__).resolve().parent / "profiles"
GATE_SCRIPT = Path(__file__).resolve().parent / "live_preflight.sh"

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"
SKIP = "SKIP"


@dataclass
class Finding:
    level: str
    check: str
    message: str

    def render(self, unit: str) -> str:
        return f"live_preflight: {self.level}[{self.check}] unit={unit} {self.message}"


@dataclass
class SingletonRole:
    role: str
    unit: str
    match: str
    live_marker: str
    expect: int


@dataclass
class Profile:
    path: Path
    unit: str
    venue: str
    # ExecStartPre entries that count as "the gate is wired". Deribit reaches the
    # gate through the legacy deploy/validate_live_profile.sh wrapper.
    gate_scripts: tuple[str, ...]
    intent: dict[str, str]
    authority_dropin: str
    expect: dict[str, str]
    instruments_env: str
    instruments_allow: tuple[str, ...]
    instruments_allow_pattern: str
    instruments_require_explicit: bool
    python_root: str
    package_dir: str
    exclude_dirs: tuple[str, ...]
    import_modules: tuple[str, ...]
    undefined_name_check: bool
    singletons: list[SingletonRole] = field(default_factory=list)
    require_live_pidfiles: list[tuple[str, str]] = field(default_factory=list)
    pidfile_scan_globs: tuple[str, ...] = ()
    require_live_sockets: tuple[str, ...] = ()
    masked_units: tuple[str, ...] = ()


def _split_lines(raw: str) -> tuple[str, ...]:
    out: list[str] = []
    for chunk in raw.replace(",", "\n").splitlines():
        item = chunk.strip()
        if item and not item.startswith("#"):
            out.append(item)
    return tuple(out)


def load_profile(path: Path, ctx: dict[str, str]) -> Profile:
    cp = configparser.RawConfigParser()
    cp.optionxform = str  # keep environment-variable case
    if not cp.read(path, encoding="utf-8"):
        raise FileNotFoundError(f"profile not readable: {path}")

    def expand(value: str) -> str:
        return expand_specifiers(
            value,
            uid=int(ctx["uid"]),
            user=ctx["user"],
            home=ctx["home"],
            runtime_dir=ctx["runtime_dir"],
        )

    unit = cp.get("unit", "name")
    # systemd expands specifiers in Environment= values at load time, so the
    # pinned expectations must be expanded the same way to compare equal.
    expect = (
        {k: expand(v) for k, v in cp.items("expect")} if cp.has_section("expect") else {}
    )
    singletons: list[SingletonRole] = []
    for section in cp.sections():
        if not section.startswith("singleton."):
            continue
        role = section.split(".", 1)[1]
        if not cp.get(section, "unit", fallback="").strip():
            continue
        singletons.append(
            SingletonRole(
                role=role,
                unit=cp.get(section, "unit"),
                match=cp.get(section, "match"),
                live_marker=cp.get(section, "live_marker", fallback="").strip(),
                expect=cp.getint(section, "expect", fallback=1),
            )
        )

    pidfiles: list[tuple[str, str]] = []
    for line in _split_lines(cp.get("pidfiles", "require_live", fallback="")):
        target, _, pattern = line.partition("::")
        pidfiles.append((expand(target.strip()), pattern.strip()))

    return Profile(
        path=path,
        unit=unit,
        venue=cp.get("unit", "venue", fallback=""),
        gate_scripts=_split_lines(cp.get("unit", "gate_scripts", fallback=""))
        or (str(GATE_SCRIPT),),
        intent=dict(cp.items("intent")) if cp.has_section("intent") else {},
        authority_dropin=cp.get("intent", "authority_dropin", fallback="").strip(),
        expect=expect,
        instruments_env=cp.get("instruments", "env", fallback="").strip(),
        instruments_allow=_split_lines(cp.get("instruments", "allow", fallback="")),
        instruments_allow_pattern=cp.get(
            "instruments", "allow_pattern", fallback=""
        ).strip(),
        instruments_require_explicit=cp.getboolean(
            "instruments", "require_explicit", fallback=True
        ),
        python_root=expand(cp.get("code", "python_root", fallback="")),
        package_dir=expand(cp.get("code", "package_dir", fallback="")),
        exclude_dirs=_split_lines(cp.get("code", "exclude_dirs", fallback="")),
        import_modules=_split_lines(cp.get("code", "import_modules", fallback="")),
        undefined_name_check=cp.getboolean("code", "undefined_name_check", fallback=True),
        singletons=singletons,
        require_live_pidfiles=pidfiles,
        pidfile_scan_globs=_split_lines(
            cp.get("pidfiles", "scan_globs", fallback="")
        ),
        require_live_sockets=tuple(
            expand(s) for s in _split_lines(cp.get("sockets", "require_live", fallback=""))
        ),
        masked_units=_split_lines(cp.get("masked", "units", fallback="")),
    )


# --------------------------------------------------------------------------- #
# checks
# --------------------------------------------------------------------------- #


@dataclass
class Context:
    profile: Profile
    systemd: object
    procs: object
    fs: object
    runtime_env: dict[str, str] | None
    ctx: dict[str, str]
    intend_alpha: str = ""
    check_gate_wired: bool = True
    import_timeout_s: float = 45.0
    ruff_path: str = ""


def _socket_path(url: str) -> str:
    return url[len("unix://") :] if url.startswith("unix://") else url


def _unit_env(c: Context) -> tuple[dict[str, str], list[ServiceSection]]:
    """Merged ``Environment=`` with systemd specifiers expanded, as systemd does."""
    sections = c.systemd.sections(c.profile.unit)
    merged = merge_environment(sections)
    env = {
        k: expand_specifiers(
            v,
            uid=int(c.ctx["uid"]),
            user=c.ctx["user"],
            home=c.ctx["home"],
            runtime_dir=c.ctx["runtime_dir"],
            unit=c.profile.unit,
        )
        for k, v in merged.items()
    }
    return env, sections


def check_unit_identity(c: Context) -> list[Finding]:
    info = c.systemd.unit(c.profile.unit)
    if info.load_state in ("not-found", ""):
        return [
            Finding(
                FAIL,
                "unit_identity",
                f"systemd does not know this unit (LoadState={info.load_state!r}); "
                f"profile {c.profile.path} targets a unit that is not installed",
            )
        ]
    if info.load_state == "masked":
        return [Finding(FAIL, "unit_identity", "unit is masked; refusing to gate a start")]
    if not info.fragment_path:
        return [
            Finding(
                FAIL,
                "unit_identity",
                "unit has no FragmentPath; effective config cannot be resolved",
            )
        ]
    return [
        Finding(
            PASS,
            "unit_identity",
            f"fragment={info.fragment_path} drop_ins={len(info.drop_in_paths)} "
            f"enabled={info.unit_file_state} active={info.active_state}",
        )
    ]


def check_intent(c: Context) -> list[Finding]:
    """Record the operator's declared intent and refuse on disagreement."""
    p = c.profile
    env, _ = _unit_env(c)
    effective = dict(env)
    if c.runtime_env:
        effective.update({k: v for k, v in c.runtime_env.items() if k in env or k in p.expect})
    alpha_key = p.intent.get("alpha_env", "")
    declared = p.intent.get("alpha", "").strip()
    effective_alpha = effective.get(alpha_key, "") if alpha_key else ""
    out = [
        Finding(
            PASS,
            "intent",
            "declared intent "
            f"alpha={declared or '<none>'} live_orders={p.intent.get('live_orders', '?')} "
            f"instruments={','.join(p.instruments_allow) or '<none>'} profile={p.path}",
        )
    ]
    if alpha_key and declared and effective_alpha != declared:
        out.append(
            Finding(
                FAIL,
                "intent",
                f"EFFECTIVE alpha disagrees with declared intent: {alpha_key}="
                f"{effective_alpha or '<unset>'} but profile declares {declared}. "
                "The merged unit config is not the strategy you think you are starting.",
            )
        )
    if c.intend_alpha and declared and c.intend_alpha != declared:
        out.append(
            Finding(
                FAIL,
                "intent",
                f"operator asserted --intend-alpha={c.intend_alpha} but this unit's "
                f"approved profile is {declared}; refusing to start the wrong strategy",
            )
        )
    return out


def check_effective_config(c: Context) -> list[Finding]:
    p = c.profile
    if not p.expect:
        return [Finding(SKIP, "effective_config", "no pinned selectors in profile")]
    env, _ = _unit_env(c)
    source = c.runtime_env if c.runtime_env is not None else env
    bad: list[str] = []
    for key, want in sorted(p.expect.items()):
        got = source.get(key)
        if got != want:
            bad.append(f"{key} expected={want!r} effective={got if got is not None else '<unset>'!r}")
    if bad:
        return [
            Finding(
                FAIL,
                "effective_config",
                f"{len(bad)} pinned safety selector(s) do not match the approved "
                f"profile: " + "; ".join(bad),
            )
        ]
    return [
        Finding(
            PASS,
            "effective_config",
            f"{len(p.expect)} pinned selectors match "
            f"(source={'process env' if c.runtime_env is not None else 'unit files'})",
        )
    ]


def check_runtime_env_agrees(c: Context) -> list[Finding]:
    """The started process's env must agree with the merged unit config."""
    if c.runtime_env is None:
        return [Finding(SKIP, "runtime_env_agrees", "not running under systemd")]
    env, _ = _unit_env(c)
    bad = [
        f"{k}: unit={env.get(k, '<unset>')!r} process={c.runtime_env.get(k, '<unset>')!r}"
        for k in sorted(c.profile.expect)
        if env.get(k) != c.runtime_env.get(k)
    ]
    if bad:
        return [
            Finding(
                FAIL,
                "runtime_env_agrees",
                "merged unit config and the actual process environment disagree "
                "(EnvironmentFile or an inherited variable is shadowing a pinned "
                "selector): " + "; ".join(bad),
            )
        ]
    return [
        Finding(PASS, "runtime_env_agrees", "process env matches merged unit config")
    ]


def check_dropin_precedence(c: Context) -> list[Finding]:
    """Exactly one drop-in may own the pinned selectors, and it must win."""
    p = c.profile
    if not p.expect:
        return [Finding(SKIP, "dropin_precedence", "no pinned selectors in profile")]
    info = c.systemd.unit(p.unit)
    _, sections = _unit_env(c)
    fragment = info.fragment_path
    dropins = [s for s in sections if str(s.path) != fragment]
    pinned = set(p.expect)

    owners: list[tuple[str, set[str]]] = []
    for sec in dropins:
        touched = sec.env_keys() & pinned
        if touched:
            owners.append((sec.path.name, touched))

    if not p.authority_dropin:
        return [Finding(SKIP, "dropin_precedence", "no authority drop-in declared")]

    names = [name for name, _ in owners]
    if p.authority_dropin not in names:
        return [
            Finding(
                FAIL,
                "dropin_precedence",
                f"authority drop-in {p.authority_dropin} does not assign any pinned "
                f"selector (present drop-ins touching pinned keys: {names or 'none'}); "
                "the approved LIVE profile is not installed",
            )
        ]

    authority_idx = names.index(p.authority_dropin)
    problems: list[str] = []
    for idx, (name, touched) in enumerate(owners):
        if name == p.authority_dropin:
            continue
        where = "AFTER (shadows)" if idx > authority_idx else "before (ambiguous)"
        problems.append(
            f"{name} sorts {where} {p.authority_dropin} and assigns "
            f"{','.join(sorted(touched))}"
        )
    if problems:
        return [
            Finding(
                FAIL,
                "dropin_precedence",
                "pinned LIVE selectors must come from exactly one drop-in "
                f"({p.authority_dropin}); " + "; ".join(problems),
            )
        ]
    if any(s.resets_environment for s in dropins):
        return [
            Finding(
                FAIL,
                "dropin_precedence",
                "a drop-in contains a bare 'Environment=' reset; the merged config "
                "is ambiguous",
            )
        ]
    return [
        Finding(
            PASS,
            "dropin_precedence",
            f"{p.authority_dropin} is the sole owner of {len(pinned)} pinned selectors "
            f"across {len(dropins)} drop-in(s)",
        )
    ]


def check_gate_wired(c: Context) -> list[Finding]:
    """Refuse if a later drop-in reset ExecStartPre and dropped this gate."""
    if not c.check_gate_wired:
        return [Finding(SKIP, "gate_wired", "hand run (--no-gate-wired-check)")]
    info = c.systemd.unit(c.profile.unit)
    for wanted in c.profile.gate_scripts:
        if any(wanted in line for line in info.exec_start_pre):
            return [Finding(PASS, "gate_wired", f"ExecStartPre includes {wanted}")]
    return [
        Finding(
            FAIL,
            "gate_wired",
            "none of the accepted gate entrypoints "
            f"({', '.join(c.profile.gate_scripts)}) is in the unit's effective "
            "ExecStartPre; a drop-in has reset or removed the preflight gate",
        )
    ]


def check_instrument_allowlist(c: Context) -> list[Finding]:
    p = c.profile
    if not p.instruments_env:
        return [Finding(SKIP, "instrument_allowlist", "no instrument env declared")]
    env, _ = _unit_env(c)
    source = c.runtime_env if c.runtime_env is not None else env
    raw = (source.get(p.instruments_env) or "").strip()
    if not raw:
        if p.instruments_require_explicit:
            return [
                Finding(
                    FAIL,
                    "instrument_allowlist",
                    f"{p.instruments_env} is unset/empty. A LIVE unit must name its "
                    "instruments explicitly - the runner's built-in default catalog "
                    "includes symbols that are not approved for LIVE. Approved: "
                    + ",".join(p.instruments_allow),
                )
            ]
        return [
            Finding(
                WARN,
                "instrument_allowlist",
                f"{p.instruments_env} is unset, so the runner selects its universe "
                "from the venue catalog at runtime and the gate cannot enforce the "
                "symbol allowlist before start. Guaranteed only by "
                f"[instruments].allow_pattern={p.instruments_allow_pattern or '<none>'}"
                " once the env is used. Approved set: "
                + ",".join(p.instruments_allow),
            )
        ]
    requested = [s.strip() for s in raw.split(",") if s.strip()]
    allow = set(p.instruments_allow)
    pattern = re.compile(p.instruments_allow_pattern) if p.instruments_allow_pattern else None
    offenders = [
        s
        for s in requested
        if s not in allow and not (pattern and pattern.fullmatch(s))
    ]
    if offenders:
        return [
            Finding(
                FAIL,
                "instrument_allowlist",
                f"{p.instruments_env} requests symbol(s) that are NOT approved for "
                f"LIVE: {','.join(offenders)}. Approved: {','.join(p.instruments_allow)}. "
                f"Adding a symbol requires editing [instruments].allow in {p.path}; "
                "an environment tweak is deliberately not enough.",
            )
        ]
    dupes = sorted({s for s in requested if requested.count(s) > 1})
    if dupes:
        return [
            Finding(
                FAIL,
                "instrument_allowlist",
                f"{p.instruments_env} lists duplicate symbol(s): {','.join(dupes)}",
            )
        ]
    return [
        Finding(
            PASS,
            "instrument_allowlist",
            f"{len(requested)} symbol(s) all on the approved allowlist: "
            + ",".join(requested),
        )
    ]


def _package_py_files(p: Profile) -> list[Path]:
    root = Path(p.package_dir)
    if not root.is_dir():
        return []
    excluded = set(p.exclude_dirs)
    out: list[Path] = []
    for path in root.rglob("*.py"):
        parts = set(path.relative_to(root).parts[:-1])
        if parts & excluded:
            continue
        out.append(path)
    return sorted(out)


def check_source_nul_bytes(c: Context) -> list[Finding]:
    p = c.profile
    files = _package_py_files(p)
    if not files:
        return [Finding(FAIL, "source_nul_bytes", f"no .py files under {p.package_dir}")]
    for path in files:
        try:
            data = path.read_bytes()
        except OSError as e:
            return [Finding(FAIL, "source_nul_bytes", f"cannot read {path}: {e}")]
        idx = data.find(b"\x00")
        if idx >= 0:
            return [
                Finding(
                    FAIL,
                    "source_nul_bytes",
                    f"{path} contains a NUL byte at offset {idx} "
                    f"({data.count(b'\x00')} total). The file is corrupt - a tool "
                    "wrote binary into a source file. Restore it before starting LIVE.",
                )
            ]
    return [
        Finding(PASS, "source_nul_bytes", f"{len(files)} source file(s) NUL-byte clean")
    ]


def check_bytecompile(c: Context) -> list[Finding]:
    p = c.profile
    files = _package_py_files(p)
    if not files:
        return [Finding(FAIL, "bytecompile", f"no .py files under {p.package_dir}")]
    # workers must stay 1: workers=0 enables multiprocessing forkserver /
    # resource_tracker children inside the unit cgroup. When ExecStartPre
    # exits those helpers are left behind and systemd logs
    # "Found left-over process (python) in control group while starting unit"
    # on every LIVE start — and they can race the new MainPID.
    ok = compileall.compile_dir(
        p.package_dir,
        quiet=2,
        force=False,
        legacy=False,
        rx=re.compile("|".join(re.escape(d) for d in p.exclude_dirs))
        if p.exclude_dirs
        else None,
        workers=1,
    )
    if not ok:
        errors: list[str] = []
        for path in files:
            proc = subprocess.run(
                [sys.executable, "-c", f"compile(open({str(path)!r},'rb').read(), {str(path)!r}, 'exec')"],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                errors.append(
                    f"{path}: " + (proc.stderr.strip().splitlines() or ["?"])[-1]
                )
        return [
            Finding(
                FAIL,
                "bytecompile",
                "package does not byte-compile: "
                + ("; ".join(errors[:5]) if errors else "see compileall output"),
            )
        ]
    return [Finding(PASS, "bytecompile", f"{len(files)} file(s) byte-compile clean")]


_IMPORT_PROBE = r"""
import json, sys, importlib, traceback
root = sys.argv[1]
mods = sys.argv[2:]
for m in mods:
    try:
        importlib.import_module(m)
    except BaseException as e:
        tb = traceback.format_exc().strip().splitlines()
        print(json.dumps({
            "ok": False, "module": m, "exc_type": type(e).__name__,
            "exc": str(e), "tb": tb[-6:],
        }))
        raise SystemExit(0)
closure = sorted({
    getattr(mod, "__file__", "") or ""
    for mod in list(sys.modules.values())
    if getattr(mod, "__file__", None) and str(getattr(mod, "__file__")).startswith(root)
})
print(json.dumps({"ok": True, "closure": closure}))
"""


def check_import_entrypoint(c: Context) -> tuple[list[Finding], list[str]]:
    p = c.profile
    if not p.import_modules:
        return [Finding(SKIP, "import_entrypoint", "no entrypoint modules declared")], []
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        p.python_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    )
    # An import must never place orders; keep the probe paper-safe regardless of
    # what the unit env says.
    for key in list(env):
        if key.endswith("_LIVE_ORDERS"):
            env[key] = "0"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _IMPORT_PROBE, p.python_root, *p.import_modules],
            capture_output=True,
            text=True,
            cwd=p.python_root,
            env=env,
            timeout=c.import_timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return [
            Finding(
                FAIL,
                "import_entrypoint",
                f"importing {','.join(p.import_modules)} did not finish within "
                f"{c.import_timeout_s:.0f}s (import-time blocking call?)",
            )
        ], []
    payload: dict = {}
    for line in reversed(proc.stdout.splitlines()):
        try:
            payload = json.loads(line)
            break
        except ValueError:
            continue
    if not payload:
        return [
            Finding(
                FAIL,
                "import_entrypoint",
                f"import probe produced no result (rc={proc.returncode}): "
                + (proc.stderr.strip().splitlines() or [""])[-1],
            )
        ], []
    if not payload.get("ok"):
        return [
            Finding(
                FAIL,
                "import_entrypoint",
                f"import {payload.get('module')} raised "
                f"{payload.get('exc_type')}: {payload.get('exc')} | "
                + " | ".join(payload.get("tb", [])),
            )
        ], []
    closure = [f for f in payload.get("closure", []) if f.endswith(".py")]
    return [
        Finding(
            PASS,
            "import_entrypoint",
            f"imported {','.join(p.import_modules)} ({len(closure)} package modules "
            "in the import closure)",
        )
    ], closure


def _find_ruff() -> str:
    """systemd user units get a minimal PATH, so probe the known locations too."""
    explicit = os.environ.get("PREFLIGHT_RUFF", "").strip()
    if explicit:
        return explicit if os.access(explicit, os.X_OK) else ""
    found = shutil.which("ruff")
    if found:
        return found
    for candidate in (
        Path.home() / ".local/bin/ruff",
        Path("/home/dev/.venvs/dev/bin/ruff"),
        Path("/usr/local/bin/ruff"),
        Path("/usr/bin/ruff"),
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return ""


def check_undefined_names(c: Context, closure: list[str]) -> list[Finding]:
    p = c.profile
    if not p.undefined_name_check:
        return [Finding(SKIP, "undefined_names", "disabled in profile")]
    if not closure:
        return [Finding(SKIP, "undefined_names", "no import closure to lint")]
    ruff = c.ruff_path or _find_ruff()
    if not ruff:
        return [
            Finding(
                WARN,
                "undefined_names",
                "ruff not found; undefined-name analysis skipped (import-time "
                "breakage is still caught, in-function NameError is not)",
            )
        ]
    proc = subprocess.run(
        [
            ruff,
            "check",
            "--quiet",
            "--no-cache",
            "--select",
            "F821,F811,F822",
            "--output-format",
            "concise",
            *closure,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    hits = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if hits:
        return [
            Finding(
                FAIL,
                "undefined_names",
                f"{len(hits)} undefined/duplicate name(s) on the live code path "
                "(a NameError waiting to fire at runtime): " + " | ".join(hits[:5]),
            )
        ]
    if proc.returncode not in (0, 1):
        return [
            Finding(
                WARN,
                "undefined_names",
                f"ruff exited {proc.returncode}: {proc.stderr.strip()[:200]}",
            )
        ]
    return [
        Finding(
            PASS,
            "undefined_names",
            f"no F821/F811/F822 across {len(closure)} live-path module(s)",
        )
    ]


def _owning_unit(cgroup: str) -> str:
    m = re.search(r"([A-Za-z0-9@._-]+\.service)", cgroup)
    return m.group(1) if m else "?"


def check_singletons(c: Context) -> list[Finding]:
    p = c.profile
    if not p.singletons:
        return [Finding(SKIP, "singleton_processes", "no roles declared")]
    me = os.getpid()
    procs = c.procs.all()
    out: list[Finding] = []
    hand_run = c.runtime_env is None
    for role in p.singletons:
        rx = re.compile(role.match)
        marker_k, _, marker_v = role.live_marker.partition("=")
        # On a hand run the unit under test is usually still running, and its own
        # MainPID is not a duplicate. Under systemd, ExecStartPre runs before
        # ExecStart so MainPID is 0 and this exclusion cannot hide anything.
        own_pid = c.systemd.unit(role.unit).main_pid if hand_run else 0
        skipped_own = False
        found = []
        for proc in procs:
            if proc.pid == me or not rx.search(proc.cmdline):
                continue
            if marker_k and proc.environ.get(marker_k) != marker_v:
                continue
            if role.expect == 0 and proc.pid == own_pid > 0:
                skipped_own = True
                continue
            found.append(proc)
        described = ", ".join(
            f"pid={x.pid} owner={_owning_unit(x.cgroup)} cmd={x.cmdline[:80]!r}"
            for x in found
        )
        if len(found) != role.expect:
            out.append(
                Finding(
                    FAIL,
                    "singleton_processes",
                    f"role={role.role} expected exactly {role.expect} process(es) "
                    f"matching {role.match!r}"
                    + (f" with {role.live_marker}" if role.live_marker else "")
                    + f" but found {len(found)}: {described or 'none'}. "
                    + (
                        "A stale/duplicate process from a previous LIVE run is still "
                        "holding orders - stop it before starting."
                        if len(found) > role.expect
                        else f"{role.unit} is not running."
                    ),
                )
            )
            continue
        if role.expect == 1:
            info = c.systemd.unit(role.unit)
            if found[0].pid != info.main_pid:
                out.append(
                    Finding(
                        FAIL,
                        "singleton_processes",
                        f"role={role.role} the single matching process "
                        f"pid={found[0].pid} is not {role.unit}'s MainPID "
                        f"({info.main_pid}); it is unmanaged "
                        f"(owner={_owning_unit(found[0].cgroup)})",
                    )
                )
                continue
        out.append(
            Finding(
                PASS,
                "singleton_processes",
                f"role={role.role} count={len(found)} as expected"
                + (f" ({described})" if described else " (not yet started)")
                + (
                    f"; {role.unit} MainPID {own_pid} excluded (hand run, not a "
                    "duplicate)"
                    if skipped_own
                    else ""
                ),
            )
        )
    return out


def check_pidfiles(c: Context) -> list[Finding]:
    p = c.profile
    out: list[Finding] = []
    for path, pattern in p.require_live_pidfiles:
        if not c.fs.exists(path):
            out.append(Finding(PASS, "stale_pidfiles", f"{path} absent"))
            continue
        raw = c.fs.read_text(path).strip()
        if not raw.isdigit():
            out.append(
                Finding(
                    FAIL,
                    "stale_pidfiles",
                    f"{path} does not contain a pid ({raw[:40]!r}); refusing to "
                    "guess whether a previous run is still alive",
                )
            )
            continue
        pid = int(raw)
        if not c.procs.alive(pid):
            out.append(
                Finding(
                    FAIL,
                    "stale_pidfiles",
                    f"{path} points at pid {pid} which is gone - stale pidfile from a "
                    f"crashed run. Remove it (rm {path}) after confirming no orders "
                    "are resting, then retry.",
                )
            )
            continue
        cmd = c.procs.cmdline(pid)
        if pattern and not re.search(pattern, cmd):
            out.append(
                Finding(
                    FAIL,
                    "stale_pidfiles",
                    f"{path} points at live pid {pid} whose cmdline {cmd[:80]!r} does "
                    f"not match {pattern!r} - the pid was recycled, so the pidfile is "
                    "stale and must not be trusted",
                )
            )
            continue
        out.append(Finding(PASS, "stale_pidfiles", f"{path} -> live pid {pid} matches"))

    declared = {path for path, _ in p.require_live_pidfiles}
    stale_elsewhere: list[str] = []
    for path in sorted({m for pattern in p.pidfile_scan_globs for m in glob(pattern)}):
        if path not in declared:
            try:
                raw = Path(path).read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            if raw.isdigit() and not c.procs.alive(int(raw)):
                stale_elsewhere.append(f"{path}(pid {raw})")
    if stale_elsewhere:
        out.append(
            Finding(
                WARN,
                "stale_pidfiles",
                f"{len(stale_elsewhere)} stale pidfile(s) outside this venue's stack "
                "(not blocking, but worth reaping): " + ", ".join(stale_elsewhere),
            )
        )
    if not out:
        out.append(Finding(SKIP, "stale_pidfiles", "no pidfiles declared or scanned"))
    return out


def check_sockets(c: Context) -> list[Finding]:
    p = c.profile
    if not p.require_live_sockets:
        return [Finding(SKIP, "sockets", "no sockets declared")]
    out: list[Finding] = []
    for url in p.require_live_sockets:
        path = _socket_path(url)
        if not c.fs.exists(path):
            out.append(
                Finding(
                    FAIL,
                    "sockets",
                    f"{path} does not exist; the gateway/router this unit talks to is "
                    "not up",
                )
            )
            continue
        if not c.fs.is_socket(path):
            out.append(
                Finding(FAIL, "sockets", f"{path} exists but is not a unix socket")
            )
            continue
        err = c.fs.connect_unix(path)
        if err:
            out.append(
                Finding(
                    FAIL,
                    "sockets",
                    f"{path} exists but refuses connections ({err}) - stale socket "
                    "file left by a dead process; the listener is gone",
                )
            )
            continue
        out.append(Finding(PASS, "sockets", f"{path} reachable"))
    return out


def check_masked_units(c: Context) -> list[Finding]:
    p = c.profile
    if not p.masked_units:
        return [Finding(SKIP, "masked_units", "none declared")]
    bad: list[str] = []
    for unit in p.masked_units:
        info = c.systemd.unit(unit)
        if info.load_state != "masked":
            bad.append(f"{unit}(LoadState={info.load_state or '?'})")
    if bad:
        return [
            Finding(
                FAIL,
                "masked_units",
                "unit(s) that must stay masked are no longer masked: "
                + ", ".join(bad),
            )
        ]
    return [
        Finding(PASS, "masked_units", f"{len(p.masked_units)} unit(s) still masked")
    ]


def run_checks(c: Context) -> list[Finding]:
    """Cheap config checks first so a bad profile fails before we spawn python."""
    findings: list[Finding] = []
    findings += check_unit_identity(c)
    if any(f.level == FAIL for f in findings):
        return findings
    findings += check_intent(c)
    findings += check_effective_config(c)
    findings += check_runtime_env_agrees(c)
    findings += check_dropin_precedence(c)
    findings += check_gate_wired(c)
    findings += check_instrument_allowlist(c)
    findings += check_masked_units(c)
    findings += check_source_nul_bytes(c)
    findings += check_bytecompile(c)
    import_findings, closure = check_import_entrypoint(c)
    findings += import_findings
    findings += check_undefined_names(c, closure)
    findings += check_singletons(c)
    findings += check_pidfiles(c)
    findings += check_sockets(c)
    return findings


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _profile_path(unit: str, explicit: str) -> Path:
    if explicit:
        return Path(explicit)
    return PROFILE_DIR / f"{unit}.conf"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="live_preflight",
        description="Refuse to start a LIVE trading unit unless every declared "
        "invariant holds.",
    )
    ap.add_argument(
        "--unit",
        default=os.environ.get("PREFLIGHT_UNIT", ""),
        help="systemd unit to gate (default $PREFLIGHT_UNIT)",
    )
    ap.add_argument("--profile", default="", help="explicit profile path")
    ap.add_argument(
        "--intend-alpha",
        default=os.environ.get("PREFLIGHT_INTEND_ALPHA", ""),
        help="assert the strategy the operator believes is being started",
    )
    ap.add_argument(
        "--no-gate-wired-check",
        action="store_true",
        help="skip the ExecStartPre self-check (for hand runs before install)",
    )
    ap.add_argument(
        "--ignore-process-state",
        action="store_true",
        help="skip process/socket/pidfile liveness (pure config lint)",
    )
    ap.add_argument("--explain", action="store_true", help="also print PASS/SKIP detail")
    ap.add_argument("--json", action="store_true", help="emit findings as JSON")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    if not args.unit:
        print(
            "live_preflight: REFUSING LIVE START: no --unit given (and "
            "$PREFLIGHT_UNIT unset)",
            file=sys.stderr,
        )
        return 2

    ctx = runtime_context()
    profile_path = _profile_path(args.unit, args.profile)
    try:
        profile = load_profile(profile_path, ctx)
    except (OSError, configparser.Error, KeyError) as e:
        print(
            f"live_preflight: REFUSING LIVE START unit={args.unit}: cannot load "
            f"profile {profile_path}: {type(e).__name__}: {e}",
            file=sys.stderr,
        )
        return 2
    if profile.unit != args.unit:
        print(
            f"live_preflight: REFUSING LIVE START unit={args.unit}: profile "
            f"{profile_path} declares unit={profile.unit}",
            file=sys.stderr,
        )
        return 2

    under_systemd = bool(os.environ.get("INVOCATION_ID"))
    c = Context(
        profile=profile,
        systemd=SystemdProbe(),
        procs=ProcessProbe(),
        fs=FsProbe(),
        runtime_env=dict(os.environ) if under_systemd else None,
        ctx=ctx,
        intend_alpha=args.intend_alpha.strip(),
        check_gate_wired=not args.no_gate_wired_check,
    )
    if args.ignore_process_state:
        c.profile.singletons = []
        c.profile.require_live_pidfiles = []
        c.profile.require_live_sockets = ()

    findings = run_checks(c)
    fails = [f for f in findings if f.level == FAIL]
    warns = [f for f in findings if f.level == WARN]
    elapsed_ms = (time.monotonic() - t0) * 1000.0

    if args.json:
        print(
            json.dumps(
                {
                    "unit": args.unit,
                    "profile": str(profile_path),
                    "ok": not fails,
                    "elapsed_ms": round(elapsed_ms, 1),
                    "findings": [
                        {"level": f.level, "check": f.check, "message": f.message}
                        for f in findings
                    ],
                },
                indent=2,
            )
        )
        return 1 if fails else 0

    for f in findings:
        if f.level in (FAIL, WARN) or args.explain:
            stream = sys.stderr if f.level == FAIL else sys.stdout
            print(f.render(args.unit), file=stream, flush=True)

    if fails:
        print(
            f"live_preflight: REFUSING LIVE START unit={args.unit} "
            f"failed={len(fails)} checks=[{','.join(sorted({f.check for f in fails}))}] "
            f"profile={profile_path} elapsed_ms={elapsed_ms:.0f} "
            "- see the FAIL line(s) above",
            file=sys.stderr,
            flush=True,
        )
        return 1
    print(
        f"live_preflight: PASS unit={args.unit} checks={len(findings)} "
        f"warn={len(warns)} alpha={profile.intent.get('alpha', '?')} "
        f"instruments={','.join(profile.instruments_allow) or '-'} "
        f"profile={profile_path} elapsed_ms={elapsed_ms:.0f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
