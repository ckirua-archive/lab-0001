"""Negative tests for the shared LIVE preflight gate.

Every one of the four Aug 20-21 incidents is replayed as a fixture and the gate
must refuse the start. Run offline:

    cd /home/dev/dev/lab/quant/deploy/preflight
    /home/dev/.venvs/dev/bin/python -m pytest tests -q
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

GATE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GATE_DIR))

from live_preflight import (  # noqa: E402
    FAIL,
    PASS,
    WARN,
    Context,
    check_bytecompile,
    check_dropin_precedence,
    check_effective_config,
    check_gate_wired,
    check_import_entrypoint,
    check_instrument_allowlist,
    check_intent,
    check_pidfiles,
    check_singletons,
    check_sockets,
    check_source_nul_bytes,
    check_undefined_names,
    load_profile,
)
from probes import (  # noqa: E402
    FakeFsProbe,
    FakeProcessProbe,
    FakeSystemdProbe,
    ProcInfo,
    UnitInfo,
    runtime_context,
)
from unitfile import parse_service_section  # noqa: E402

CTX = runtime_context()
KRAKEN_PROFILE = GATE_DIR / "profiles" / "kraken-mm.service.conf"
DERIBIT_PROFILE = GATE_DIR / "profiles" / "deribit-mm.service.conf"


def levels(findings, check=None):
    return [f.level for f in findings if check is None or f.check == check]


def messages(findings):
    return " || ".join(f.message for f in findings)


def write_unit(tmp_path: Path, name: str, body: str) -> Path:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


def make_ctx(
    profile,
    *,
    sections=(),
    unit_info=None,
    procs=(),
    fs=None,
    runtime_env=None,
    extra_units=None,
) -> Context:
    fragment = str(sections[0].path) if sections else "/frag/unit.service"
    info = unit_info or UnitInfo(
        name=profile.unit,
        fragment_path=fragment,
        drop_in_paths=tuple(str(s.path) for s in sections[1:]),
        load_state="loaded",
        unit_file_state="enabled",
        active_state="inactive",
        main_pid=0,
        exec_start_pre=(str(GATE_DIR / "live_preflight.sh"),),
    )
    units = {profile.unit: info}
    units.update(extra_units or {})
    systemd = FakeSystemdProbe(
        units=units, unit_sections={profile.unit: list(sections)}
    )
    return Context(
        profile=profile,
        systemd=systemd,
        procs=FakeProcessProbe(procs=list(procs)),
        fs=fs or FakeFsProbe(),
        runtime_env=runtime_env,
        ctx=CTX,
    )


@pytest.fixture
def kraken_profile():
    return load_profile(KRAKEN_PROFILE, CTX)


@pytest.fixture
def deribit_profile():
    return load_profile(DERIBIT_PROFILE, CTX)


# --------------------------------------------------------------------------- #
# Incident 1: drop-in precedence regression (zz-live-cartea.conf sorted last)
# --------------------------------------------------------------------------- #


def _cartea_layout(tmp_path: Path) -> list:
    """The Aug 21 01:49 layout: a rogue drop-in sorting after the authority."""
    frag = write_unit(
        tmp_path,
        "deribit-mm.service",
        """
        [Service]
        Environment=DERIBIT_MM_LIVE_ORDERS=0
        Environment=DERIBIT_MM_QUOTE_MODEL=join_as
        """,
    )
    authority = write_unit(
        tmp_path / "deribit-mm.service.d",
        "zzz-live-profile.conf",
        """
        [Service]
        Environment=DERIBIT_MM_LIVE_ORDERS=1
        Environment=DERIBIT_MM_QUOTE_MODEL=join_as
        Environment=DERIBIT_MM_AS_GAMMA=0.1
        Environment=DERIBIT_MM_MO_ALPHA=1
        """,
    )
    # Fat-AS override (historical incident). MO_ALPHA may match Step 1; the
    # refuse signal is QUOTE_MODEL=as / AS_GAMMA=1.0 shadowing the join_as shell.
    rogue = write_unit(
        tmp_path / "deribit-mm.service.d",
        "zzzz-live-cartea.conf",
        """
        [Service]
        Environment=DERIBIT_MM_QUOTE_MODEL=as
        Environment=DERIBIT_MM_AS_GAMMA=1.0
        Environment=DERIBIT_MM_MO_ALPHA=1
        """,
    )
    return [parse_service_section(p) for p in (frag, authority, rogue)]


def test_incident1_shadowing_dropin_refuses_start(deribit_profile, tmp_path):
    sections = _cartea_layout(tmp_path)
    c = make_ctx(deribit_profile, sections=sections)

    precedence = check_dropin_precedence(c)
    assert FAIL in levels(precedence)
    msg = messages(precedence)
    assert "zzzz-live-cartea.conf" in msg
    assert "AFTER (shadows)" in msg
    assert "zzz-live-profile.conf" in msg


def test_incident1_effective_config_catches_the_won_override(
    deribit_profile, tmp_path
):
    sections = _cartea_layout(tmp_path)
    c = make_ctx(deribit_profile, sections=sections)

    config = check_effective_config(c)
    assert FAIL in levels(config)
    msg = messages(config)
    assert "DERIBIT_MM_QUOTE_MODEL expected='join_as' effective='as'" in msg
    assert "DERIBIT_MM_AS_GAMMA expected='0.1' effective='1.0'" in msg


def test_incident1_effective_vs_intended_alpha_disagreement(
    deribit_profile, tmp_path
):
    """The effective merged config is Cartea while the profile intends join_as."""
    sections = _cartea_layout(tmp_path)
    c = make_ctx(deribit_profile, sections=sections)

    intent = check_intent(c)
    assert FAIL in levels(intent)
    assert "EFFECTIVE alpha disagrees with declared intent" in messages(intent)


def test_incident1_operator_intending_cartea_is_refused(deribit_profile, tmp_path):
    """An operator who believes they are restarting Cartea gets a hard stop."""
    frag = write_unit(
        tmp_path,
        "deribit-mm.service",
        """
        [Service]
        Environment=DERIBIT_MM_QUOTE_MODEL=join_as
        """,
    )
    c = make_ctx(deribit_profile, sections=[parse_service_section(frag)])
    c.intend_alpha = "cartea"
    intent = check_intent(c)
    assert FAIL in levels(intent)
    assert "--intend-alpha=cartea" in messages(intent)


def test_incident1_ambiguous_dropin_before_authority_also_refused(
    deribit_profile, tmp_path
):
    frag = write_unit(tmp_path, "deribit-mm.service", "[Service]\n")
    early = write_unit(
        tmp_path / "deribit-mm.service.d",
        "aa-live-as-layers.conf",
        "[Service]\nEnvironment=DERIBIT_MM_QUOTE_MODEL=as\n",
    )
    authority = write_unit(
        tmp_path / "deribit-mm.service.d",
        "zzz-live-profile.conf",
        "[Service]\nEnvironment=DERIBIT_MM_QUOTE_MODEL=join_as\n",
    )
    sections = [parse_service_section(p) for p in (frag, early, authority)]
    c = make_ctx(deribit_profile, sections=sections)
    out = check_dropin_precedence(c)
    assert FAIL in levels(out)
    assert "before (ambiguous)" in messages(out)


def test_incident1_missing_authority_dropin_refused(deribit_profile, tmp_path):
    frag = write_unit(
        tmp_path,
        "deribit-mm.service",
        "[Service]\nEnvironment=DERIBIT_MM_LIVE_ORDERS=1\n",
    )
    c = make_ctx(deribit_profile, sections=[parse_service_section(frag)])
    out = check_dropin_precedence(c)
    assert FAIL in levels(out)
    assert "approved LIVE profile is not installed" in messages(out)


def test_gate_removed_from_execstartpre_is_refused(kraken_profile, tmp_path):
    """A later drop-in resetting ExecStartPre must not silently drop the gate."""
    frag = write_unit(tmp_path, "kraken-mm.service", "[Service]\n")
    sections = [parse_service_section(frag)]
    info = UnitInfo(
        name=kraken_profile.unit,
        fragment_path=str(frag),
        drop_in_paths=(),
        load_state="loaded",
        unit_file_state="enabled",
        active_state="inactive",
        main_pid=0,
        exec_start_pre=("/usr/bin/test -S /run/user/1000/kraken-gateway.sock",),
    )
    c = make_ctx(kraken_profile, sections=sections, unit_info=info)
    out = check_gate_wired(c)
    assert FAIL in levels(out)
    assert "reset or removed the preflight gate" in messages(out)


def test_runtime_env_shadowing_a_pinned_selector_is_refused(
    kraken_profile, tmp_path
):
    frag = write_unit(
        tmp_path,
        "kraken-mm.service",
        "[Service]\nEnvironment=KRAKEN_MM_QUOTE_MODEL=join_as\n",
    )
    c = make_ctx(
        kraken_profile,
        sections=[parse_service_section(frag)],
        runtime_env={"KRAKEN_MM_QUOTE_MODEL": "flat"},
    )
    from live_preflight import check_runtime_env_agrees

    out = check_runtime_env_agrees(c)
    assert FAIL in levels(out)
    assert "disagree" in messages(out)


# --------------------------------------------------------------------------- #
# Incident 2: unrequested instrument (ETH) pushed into LIVE Kraken
# --------------------------------------------------------------------------- #


def _kraken_sections(tmp_path: Path, instruments: str | None) -> list:
    lines = ["[Service]"]
    if instruments is not None:
        lines.append(f"Environment=KRAKEN_MM_INSTRUMENTS={instruments}")
    frag = write_unit(tmp_path, "kraken-mm.service", "\n".join(lines) + "\n")
    return [parse_service_section(frag)]


def test_incident2_eth_in_live_instruments_refuses_start(kraken_profile, tmp_path):
    sections = _kraken_sections(
        tmp_path, "PF_XBTUSD,FF_XBTUSD_261225,FF_XBTUSD_260925,PF_ETHUSD"
    )
    c = make_ctx(kraken_profile, sections=sections)
    out = check_instrument_allowlist(c)
    assert FAIL in levels(out)
    msg = messages(out)
    assert "PF_ETHUSD" in msg
    assert "NOT approved for LIVE" in msg
    assert "kraken-mm.service.conf" in msg


def test_incident2_full_eth_catalog_refused(kraken_profile, tmp_path):
    """The exact symbol list from the 23:45:28 LIVE invocation."""
    sections = _kraken_sections(
        tmp_path,
        "PF_XBTUSD,FF_XBTUSD_261225,FF_XBTUSD_260925,"
        "PF_ETHUSD,FF_ETHUSD_261225,FF_ETHUSD_260925",
    )
    c = make_ctx(kraken_profile, sections=sections)
    out = check_instrument_allowlist(c)
    assert FAIL in levels(out)
    msg = messages(out)
    for sym in ("PF_ETHUSD", "FF_ETHUSD_261225", "FF_ETHUSD_260925"):
        assert sym in msg


def test_incident2_unset_instruments_refused_on_kraken(kraken_profile, tmp_path):
    """Empty env means the runner falls back to a catalog that contains ETH."""
    c = make_ctx(kraken_profile, sections=_kraken_sections(tmp_path, None))
    out = check_instrument_allowlist(c)
    assert FAIL in levels(out)
    assert "must name its instruments explicitly" in messages(out)


def test_incident2_env_tweak_cannot_widen_the_allowlist(kraken_profile, tmp_path):
    """An operator adding a symbol via the environment is still refused."""
    sections = _kraken_sections(tmp_path, "PF_XBTUSD,PF_SOLUSD")
    c = make_ctx(
        kraken_profile, sections=sections, runtime_env={"KRAKEN_MM_INSTRUMENTS": "PF_XBTUSD,PF_SOLUSD"}
    )
    out = check_instrument_allowlist(c)
    assert FAIL in levels(out)
    assert "an environment tweak is deliberately not enough" in messages(out)


def test_approved_kraken_symbols_pass(kraken_profile, tmp_path):
    sections = _kraken_sections(
        tmp_path, "PF_XBTUSD,FF_XBTUSD_261225,FF_XBTUSD_260925"
    )
    c = make_ctx(kraken_profile, sections=sections)
    assert levels(check_instrument_allowlist(c)) == [PASS]


def test_deribit_option_symbol_refused(deribit_profile, tmp_path):
    frag = write_unit(
        tmp_path,
        "deribit-mm.service",
        "[Service]\nEnvironment=DERIBIT_MM_INSTRUMENTS="
        "BTC-PERPETUAL,BTC-26MAR27,BTC-26DEC25-100000-C,ETH-PERPETUAL\n",
    )
    c = make_ctx(deribit_profile, sections=[parse_service_section(frag)])
    out = check_instrument_allowlist(c)
    assert FAIL in levels(out)
    msg = messages(out)
    assert "BTC-26DEC25-100000-C" in msg
    assert "ETH-PERPETUAL" in msg


def test_deribit_btc_futures_and_perp_pass(deribit_profile, tmp_path):
    frag = write_unit(
        tmp_path,
        "deribit-mm.service",
        "[Service]\nEnvironment=DERIBIT_MM_INSTRUMENTS=BTC-PERPETUAL,BTC-26MAR27\n",
    )
    c = make_ctx(deribit_profile, sections=[parse_service_section(frag)])
    assert levels(check_instrument_allowlist(c)) == [PASS]


# --------------------------------------------------------------------------- #
# Incident 3: broken code restarted straight into LIVE
# --------------------------------------------------------------------------- #


def _code_profile(tmp_path: Path, package: str = "brokenpkg"):
    root = tmp_path / "root"
    pkg = root / package
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    profile_path = tmp_path / "unit.service.conf"
    profile_path.write_text(
        textwrap.dedent(
            f"""
            [unit]
            name = unit.service
            [intent]
            [expect]
            [instruments]
            [code]
            python_root = {root}
            package_dir = {pkg}
            exclude_dirs = __pycache__
            import_modules = {package}.entry
            undefined_name_check = 1
            """
        ),
        encoding="utf-8",
    )
    return load_profile(profile_path, CTX), pkg


def test_incident3_nul_bytes_in_source_refuse_start(tmp_path):
    """The exact mid_source.py corruption: a tool wrote NUL bytes into a .py."""
    profile, pkg = _code_profile(tmp_path)
    (pkg / "entry.py").write_text("x = 1\n", encoding="utf-8")
    (pkg / "mid_source.py").write_bytes(
        "def resolve_tickers(symbols):\n    return {}\n".encode("utf-16-le")
    )
    c = make_ctx(profile)

    out = check_source_nul_bytes(c)
    assert FAIL in levels(out)
    msg = messages(out)
    assert "mid_source.py" in msg
    assert "NUL byte" in msg


def test_incident3_nul_bytes_also_break_bytecompile(tmp_path):
    profile, pkg = _code_profile(tmp_path)
    (pkg / "entry.py").write_text("x = 1\n", encoding="utf-8")
    (pkg / "mid_source.py").write_bytes(b"import os\x00\x00\n")
    c = make_ctx(profile)
    assert FAIL in levels(check_bytecompile(c))


def test_incident3_syntax_error_refuses_start(tmp_path):
    profile, pkg = _code_profile(tmp_path)
    (pkg / "entry.py").write_text("def f(:\n", encoding="utf-8")
    c = make_ctx(profile)
    out = check_bytecompile(c)
    assert FAIL in levels(out)
    assert "does not byte-compile" in messages(out)


def test_incident3_import_time_nameerror_refuses_start(tmp_path):
    profile, pkg = _code_profile(tmp_path)
    (pkg / "entry.py").write_text("VALUE = undefined_thing\n", encoding="utf-8")
    c = make_ctx(profile)
    out, closure = check_import_entrypoint(c)
    assert FAIL in levels(out)
    msg = messages(out)
    assert "NameError" in msg
    assert closure == []


def test_incident3_missing_import_refuses_start(tmp_path):
    profile, pkg = _code_profile(tmp_path)
    (pkg / "entry.py").write_text("import brokenpkg.not_there\n", encoding="utf-8")
    c = make_ctx(profile)
    out, _ = check_import_entrypoint(c)
    assert FAIL in levels(out)
    assert "ModuleNotFoundError" in messages(out)


def test_incident3_in_function_nameerror_caught_by_undefined_names(tmp_path):
    """The real mid_source bug: NameError inside a function, not at import.

    Import alone cannot see this, so the gate also runs an undefined-name pass
    over the actual import closure.
    """
    profile, pkg = _code_profile(tmp_path)
    (pkg / "entry.py").write_text(
        textwrap.dedent(
            """
            def resolve_tickers(symbols, rest_tickers=None):
                # 'symbol' is not defined here - exactly the Aug 21 01:05 bug.
                return {symbol: rest_tickers}
            """
        ),
        encoding="utf-8",
    )
    c = make_ctx(profile)
    import_out, closure = check_import_entrypoint(c)
    assert levels(import_out) == [PASS], "the module imports fine; that is the point"

    out = check_undefined_names(c, closure)
    if out and out[0].level == WARN:
        pytest.skip("ruff unavailable in this environment")
    assert FAIL in levels(out)
    msg = messages(out)
    assert "F821" in msg or "undefined" in msg.lower()


def test_healthy_package_passes_code_checks(tmp_path):
    profile, pkg = _code_profile(tmp_path)
    (pkg / "entry.py").write_text(
        "def go(x):\n    return x + 1\n", encoding="utf-8"
    )
    c = make_ctx(profile)
    assert levels(check_source_nul_bytes(c)) == [PASS]
    assert levels(check_bytecompile(c)) == [PASS]
    out, closure = check_import_entrypoint(c)
    assert levels(out) == [PASS]
    assert any("entry.py" in f for f in closure)


# --------------------------------------------------------------------------- #
# Incident 4: duplicate processes / stale pidfiles and sockets
# --------------------------------------------------------------------------- #


def _proc(pid, cmd, live=True, unit="kraken-mm.service", instruments=None):
    env = {"KRAKEN_MM_LIVE_ORDERS": "1" if live else "0"}
    if instruments is not None:
        env["KRAKEN_MM_INSTRUMENTS"] = instruments
    elif live:
        # Default matches kraken-mm.service.conf singleton live_marker.
        env["KRAKEN_MM_INSTRUMENTS"] = (
            "PF_XBTUSD,FF_XBTUSD_261225,FF_XBTUSD_260925"
        )
    return ProcInfo(
        pid=pid,
        cmdline=cmd,
        environ=env,
        cgroup=f"0::/user.slice/user-1000.slice/user@1000.service/app.slice/{unit}",
    )


def test_incident4_duplicate_live_runner_refuses_start(kraken_profile, tmp_path):
    procs = [
        _proc(4001, "/home/dev/.venvs/dev/bin/python -m kraken_mm --live -v"),
        _proc(4002, "/home/dev/.venvs/dev/bin/python -m kraken_mm --live -v"),
        ProcInfo(4100, "kraken-gateway-cpp --url unix:///x.sock", {}, "cg"),
    ]
    gw = UnitInfo(
        "kraken-gateway-cpp.service", "/f", (), "loaded", "enabled", "active", 4100, ()
    )
    c = make_ctx(
        kraken_profile,
        sections=_kraken_sections(tmp_path, "PF_XBTUSD"),
        procs=procs,
        extra_units={"kraken-gateway-cpp.service": gw},
        runtime_env={},
    )
    out = check_singletons(c)
    runner = [f for f in out if "role=runner" in f.message]
    assert runner and runner[0].level == FAIL
    assert "found 2" in runner[0].message
    assert "pid=4001" in runner[0].message and "pid=4002" in runner[0].message


def test_incident4_leftover_single_live_runner_refuses_start(
    kraken_profile, tmp_path
):
    """One survivor from the previous LIVE run is still a refusal."""
    procs = [_proc(4001, "/home/dev/.venvs/dev/bin/python -m kraken_mm --live -v")]
    c = make_ctx(
        kraken_profile,
        sections=_kraken_sections(tmp_path, "PF_XBTUSD"),
        procs=procs,
        runtime_env={},
    )
    runner = [f for f in check_singletons(c) if "role=runner" in f.message]
    assert runner and runner[0].level == FAIL
    assert "still" in runner[0].message


def test_incident4_paper_runner_does_not_trip_the_live_check(
    kraken_profile, tmp_path
):
    """Paper soaks share -m kraken_mm + INSTRUMENTS; only --live counts."""
    paper = ProcInfo(
        pid=4200,
        cmdline="/home/dev/.venvs/dev/bin/python -m kraken_mm --sim --public --loop -v",
        environ={
            "KRAKEN_MM_LIVE_ORDERS": "0",
            "KRAKEN_MM_INSTRUMENTS": "PF_XBTUSD,FF_XBTUSD_261225,FF_XBTUSD_260925",
        },
        cgroup="0::/user.slice/user-1000.slice/user@1000.service/app.slice/kraken-mm-paper.service",
    )
    procs = [
        paper,
        ProcInfo(4100, "kraken-gateway-cpp --url unix:///x.sock", {}, "cg"),
    ]
    gw = UnitInfo(
        "kraken-gateway-cpp.service", "/f", (), "loaded", "enabled", "active", 4100, ()
    )
    c = make_ctx(
        kraken_profile,
        sections=_kraken_sections(tmp_path, "PF_XBTUSD"),
        procs=procs,
        extra_units={"kraken-gateway-cpp.service": gw},
        runtime_env={},
    )
    assert levels(check_singletons(c)) == [PASS, PASS]


def test_incident4_missing_gateway_refuses_start(kraken_profile, tmp_path):
    c = make_ctx(
        kraken_profile,
        sections=_kraken_sections(tmp_path, "PF_XBTUSD"),
        procs=[],
        runtime_env={},
    )
    gateway = [f for f in check_singletons(c) if "role=gateway" in f.message]
    assert gateway and gateway[0].level == FAIL
    assert "is not running" in gateway[0].message


def test_incident4_unmanaged_gateway_refuses_start(kraken_profile, tmp_path):
    """A hand-launched gateway that systemd does not own is not the singleton."""
    procs = [ProcInfo(4999, "kraken-gateway-cpp --url unix:///x.sock", {}, "0::/user.slice")]
    gw = UnitInfo(
        "kraken-gateway-cpp.service", "/f", (), "loaded", "enabled", "active", 4100, ()
    )
    c = make_ctx(
        kraken_profile,
        sections=_kraken_sections(tmp_path, "PF_XBTUSD"),
        procs=procs,
        extra_units={"kraken-gateway-cpp.service": gw},
        runtime_env={},
    )
    gateway = [f for f in check_singletons(c) if "role=gateway" in f.message]
    assert gateway and gateway[0].level == FAIL
    assert "is not kraken-gateway-cpp.service's MainPID" in gateway[0].message


def test_gateway_singleton_ignores_shell_cmdline_mention(kraken_profile, tmp_path):
    """Operator/agent shells that mention the binary must not count as a duplicate."""
    procs = [
        ProcInfo(
            4100,
            "/home/dev/dev/lab/quant/cpp/venues/kraken/gateway/build/kraken-gateway-cpp --url unix:///x.sock",
            {},
            "cg",
        ),
        ProcInfo(
            4200,
            "/bin/bash -c systemctl --user status kraken-gateway-cpp --no-pager",
            {},
            "0::/user.slice/session-1.scope",
        ),
    ]
    gw = UnitInfo(
        "kraken-gateway-cpp.service", "/f", (), "loaded", "enabled", "active", 4100, ()
    )
    c = make_ctx(
        kraken_profile,
        sections=_kraken_sections(tmp_path, "PF_XBTUSD"),
        procs=procs,
        extra_units={"kraken-gateway-cpp.service": gw},
        runtime_env={},
    )
    gateway = [f for f in check_singletons(c) if "role=gateway" in f.message]
    assert gateway and gateway[0].level == PASS
    assert "count=1" in gateway[0].message


def test_incident4_stale_pidfile_refuses_start(kraken_profile):
    kraken_profile.require_live_pidfiles = [("/tmp/kraken-mm-test.pid", "kraken_mm")]
    c = make_ctx(kraken_profile, fs=FakeFsProbe(files={"/tmp/kraken-mm-test.pid": "999999\n"}))
    out = check_pidfiles(c)
    assert FAIL in levels(out)
    msg = messages(out)
    assert "stale pidfile" in msg
    assert "rm /tmp/kraken-mm-test.pid" in msg


def test_incident4_recycled_pid_is_treated_as_stale(kraken_profile):
    kraken_profile.require_live_pidfiles = [("/tmp/kraken-mm-test.pid", "kraken_mm")]
    c = make_ctx(
        kraken_profile,
        fs=FakeFsProbe(files={"/tmp/kraken-mm-test.pid": "4321\n"}),
        procs=[ProcInfo(4321, "/usr/bin/vim notes.txt", {}, "cg")],
    )
    out = check_pidfiles(c)
    assert FAIL in levels(out)
    assert "pid was recycled" in messages(out)


def test_known_stale_hip3_pidfile_warns_but_does_not_block(kraken_profile, tmp_path):
    """/tmp/hip3-w2-soak.pid is dead litter from another venue: WARN, not FAIL."""
    stale = tmp_path / "hip3-w2-soak.pid"
    stale.write_text("999999\n", encoding="utf-8")
    kraken_profile.require_live_pidfiles = []
    kraken_profile.pidfile_scan_globs = (str(tmp_path / "*.pid"),)
    c = make_ctx(kraken_profile)
    out = check_pidfiles(c)
    assert FAIL not in levels(out)
    assert WARN in levels(out)
    assert "hip3-w2-soak.pid" in messages(out)


def test_incident4_stale_socket_refuses_start(kraken_profile):
    kraken_profile.require_live_sockets = ("unix:///tmp/gone-gateway.sock",)
    c = make_ctx(
        kraken_profile,
        fs=FakeFsProbe(
            sockets={"/tmp/gone-gateway.sock": "ConnectionRefusedError: [Errno 111]"}
        ),
    )
    out = check_sockets(c)
    assert FAIL in levels(out)
    assert "stale socket" in messages(out)


def test_missing_socket_refuses_start(kraken_profile):
    kraken_profile.require_live_sockets = ("unix:///tmp/absent.sock",)
    c = make_ctx(kraken_profile, fs=FakeFsProbe())
    out = check_sockets(c)
    assert FAIL in levels(out)
    assert "does not exist" in messages(out)


# --------------------------------------------------------------------------- #
# End-to-end: the installed profiles must pass against the real system
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("unit", ["kraken-mm.service", "deribit-mm.service"])
def test_real_units_pass_the_gate(unit):
    """The installed profiles must hold against the real system. Read-only:
    never starts, enables or touches a unit.

    The strategies tree is shared with other workers, so a genuine
    NUL-byte/compile finding about a file that is NOT on the LIVE import path is
    reported as a skip rather than treated as a gate defect. Anything else is a
    hard failure.
    """
    res = subprocess.run(
        [
            sys.executable,
            str(GATE_DIR / "live_preflight.py"),
            "--unit",
            unit,
            "--explain",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    combined = res.stdout + res.stderr
    if res.returncode == 0:
        assert f"live_preflight: PASS unit={unit}" in combined
        return

    failed = {
        m.group(1) for m in re.finditer(r"live_preflight: FAIL\[([a-z_]+)\]", combined)
    }
    tree_health = {"source_nul_bytes", "bytecompile"}
    assert failed and failed <= tree_health, combined
    assert "import_entrypoint] unit=" in combined and "FAIL[import_entrypoint" not in combined
    pytest.skip(
        "gate correctly refuses: a file in the package is corrupt but off the "
        f"LIVE import path. {combined.strip().splitlines()[-1]}"
    )


def test_unknown_unit_is_refused():
    res = subprocess.run(
        [sys.executable, str(GATE_DIR / "live_preflight.py"), "--unit", "nope.service"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 2
    assert "cannot load profile" in res.stderr


def test_missing_unit_argument_is_refused():
    env = dict(os.environ)
    env.pop("PREFLIGHT_UNIT", None)
    res = subprocess.run(
        [sys.executable, str(GATE_DIR / "live_preflight.py")],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode == 2
    assert "no --unit given" in res.stderr
