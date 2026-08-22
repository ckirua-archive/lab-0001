"""Gateway health/metrics watchdog → journal ALERTs + ClickHouse heartbeats.

Invoked by systemd user timer ``stink-quoter-gateway-watchdog.timer`` (oneshot
each minute) or manually::

    python -m stink_quoter.gateway.watchdog
    python -m stink_quoter.gateway.watchdog --dry-run-alert

ClickHouse inserts are best-effort (never raise to the caller / timer).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("stink_quoter.gateway.watchdog")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATE_PATH = REPO_ROOT / "logs" / "gateway_watchdog_state.json"
DEFAULT_POLL_S = 20.0
DEFAULT_WS_UNHEALTHY_S = 60.0
DEFAULT_LAST_MSG_AGE_S = 120.0
DEFAULT_RECONNECT_WINDOW_S = 600.0
DEFAULT_RECONNECT_MAX = 5
JOURNAL_LOOKBACK_S = 90.0
JOURNAL_ALERT_RE = re.compile(
    r"(type_error|TypeError|cancel.?fills|cancel_all.*fail|fills_since.*error)",
    re.IGNORECASE,
)


def _load_dotenv() -> None:
    env_path = Path.home() / ".env"
    if not env_path.is_file():
        return
    try:
        for line in env_path.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'").strip('"'))
    except OSError:
        pass


def _truthy(v: str | None, default: bool = False) -> bool:
    if v is None or str(v).strip() == "":
        return default
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _f(value: Any, default: float | None = None) -> float | None:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _i(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def default_gateway_url() -> str:
    raw = (os.environ.get("STINK_GATEWAY_URL") or "").strip()
    if raw:
        return raw
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    return f"unix://{runtime}/stink-quoter-gateway.sock"


def parse_url(url: str) -> tuple[str, str | tuple[str, int]]:
    url = (url or "").strip()
    if url.startswith("unix://"):
        return "unix", url[len("unix://") :]
    if url.startswith("tcp://"):
        rest = url[len("tcp://") :]
        host, _, port_s = rest.partition(":")
        return "tcp", (host or "127.0.0.1", int(port_s or "0"))
    if url.startswith("/") or url.startswith("@"):
        return "unix", url
    raise ValueError(f"unsupported STINK_GATEWAY_URL={url!r}")


def rpc_call(url: str, method: str, timeout_s: float = 5.0) -> dict[str, Any]:
    kind, target = parse_url(url)
    req = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": {}}) + "\n"
    ).encode()
    if kind == "unix":
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout_s)
        sock.connect(target)  # type: ignore[arg-type]
    else:
        host, port = target  # type: ignore[misc]
        sock = socket.create_connection((host, port), timeout=timeout_s)
        sock.settimeout(timeout_s)
    try:
        sock.sendall(req)
        buf = b""
        while b"\n" not in buf:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf += chunk
    finally:
        sock.close()
    if not buf:
        raise RuntimeError(f"empty {method} response")
    msg = json.loads(buf.split(b"\n", 1)[0].decode())
    if "error" in msg:
        raise RuntimeError(msg["error"])
    result = msg.get("result")
    return dict(result) if isinstance(result, dict) else {}


def load_state(path: Path) -> dict[str, Any]:
    try:
        if path.is_file():
            return dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError):
        log.debug("watchdog state load failed", exc_info=True)
    return {}


def save_state(path: Path, state: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(path)
    except OSError:
        log.debug("watchdog state save failed", exc_info=True)


def emit_alert(message: str) -> None:
    """Journal-friendly alert line (prefix for journalctl / Loki)."""
    line = f"ALERT {message}"
    log.warning(line)
    # Also print so oneshot unit journal captures even if logging misconfigured.
    print(line, flush=True)
    _maybe_webhook(message)


def _maybe_webhook(message: str) -> None:
    """Best-effort Slack-compatible webhook POST with 5-minute dedupe."""
    url = (os.environ.get("STINK_WATCHDOG_WEBHOOK_URL") or "").strip()
    if not url:
        return
    state_path = Path(os.environ.get("STINK_WATCHDOG_STATE") or DEFAULT_STATE_PATH)
    state = load_state(state_path)
    dedupe: dict[str, float] = dict(state.get("webhook_dedupe") or {})
    now = time.time()
    last = float(dedupe.get(message, 0.0) or 0.0)
    if now - last < 300.0:
        return
    dedupe[message] = now
    # Trim old entries
    dedupe = {k: v for k, v in dedupe.items() if now - v < 3600.0}
    state["webhook_dedupe"] = dedupe
    save_state(state_path, state)
    payload = json.dumps({"text": f"stink gateway: {message}"}).encode("utf-8")
    try:
        import urllib.request

        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            _ = resp.read()
    except Exception as e:
        log.debug("webhook post failed: %s", e)


def _ws_block(health: dict[str, Any], key: str) -> dict[str, Any]:
    block = health.get(key)
    return block if isinstance(block, dict) else {}


def _counter_from(health: dict[str, Any], metrics: dict[str, Any], name: str) -> int:
    if name in health:
        return _i(health.get(name))
    counters = metrics.get("counters")
    if isinstance(counters, dict) and name in counters:
        return _i(counters.get(name))
    return _i(metrics.get(name))


def _submit_p99_us(metrics: dict[str, Any]) -> float | None:
    ops = metrics.get("ops")
    if not isinstance(ops, dict):
        return None
    best: float | None = None
    for key in ("submit.futures.send_order", "submit.spot.add_order"):
        row = ops.get(key)
        if isinstance(row, dict) and "p99_us" in row:
            v = _f(row.get("p99_us"))
            if v is None:
                continue
            best = v if best is None else max(best, v)
    return best


def build_heartbeat(
    health: dict[str, Any],
    metrics: dict[str, Any] | None = None,
    *,
    src: str = "watchdog",
) -> dict[str, Any]:
    metrics = metrics or {}
    if not metrics and isinstance(health.get("metrics"), dict):
        metrics = dict(health["metrics"])
    fut = _ws_block(health, "private_ws")
    spot = _ws_block(health, "spot_private_ws")
    dm = health.get("deadman") if isinstance(health.get("deadman"), dict) else {}
    shm_notify = None
    if "shm_notify_drop" in health:
        shm_notify = _i(health.get("shm_notify_drop"))
    elif isinstance(metrics.get("counters"), dict) and "shm_notify_drop" in metrics["counters"]:
        shm_notify = _i(metrics["counters"].get("shm_notify_drop"))
    elif "shm_notify_drop" in metrics:
        shm_notify = _i(metrics.get("shm_notify_drop"))
    return {
        "ts": time.time(),
        "impl": str(health.get("impl") or ""),
        "deadman_armed": bool(dm.get("armed")),
        "fut_ws_healthy": bool(fut.get("healthy")),
        "spot_ws_healthy": bool(spot.get("healthy")),
        "fut_last_msg_age_s": _f(fut.get("last_msg_age_s")),
        "spot_last_msg_age_s": _f(spot.get("last_msg_age_s")),
        "http_backend": str(health.get("http_backend") or metrics.get("http_backend") or ""),
        "shm_on": bool(health.get("shm_on")),
        "ws_reconnect_total": _counter_from(health, metrics, "ws_reconnect_total"),
        "deadman_renew_fail": _counter_from(health, metrics, "deadman_renew_fail"),
        "rpc_handler_error": _counter_from(health, metrics, "rpc_handler_error"),
        "shm_notify_drop": shm_notify,
        "submit_p99_us": _submit_p99_us(metrics),
        "uptime_s": _f(health.get("uptime_s")),
        "src": src,
    }


def check_shm_attach_expected() -> str | None:
    """If strategy SHM is expected, try a binder attach and report failure."""
    raw = (os.environ.get("STINK_GATEWAY_SHM") or "").strip().lower()
    # Mirror binder: only alert when explicitly preferred (1) or env says gateway shm on
    # and watchdog is configured to require attach.
    require = _truthy(os.environ.get("STINK_WATCHDOG_REQUIRE_SHM"), default=False)
    prefer = raw in ("1", "true", "yes", "on")
    if not (require or prefer):
        return None
    try:
        from stink_quoter.gateway import shm_binder

        ok = bool(shm_binder.open_client())
        try:
            shm_binder.close_client()
        except Exception:
            pass
        if not ok:
            return "SHM expected but attach fail"
    except Exception as e:
        return f"SHM expected but attach fail ({e})"
    return None


def scan_journal_alerts(since_mono_marker: float | None, state: dict[str, Any]) -> list[str]:
    """Return new journal ALERT candidates from live/gateway units."""
    lookback = float(os.environ.get("STINK_WATCHDOG_JOURNAL_S", JOURNAL_LOOKBACK_S) or JOURNAL_LOOKBACK_S)
    since = f"{max(30, int(lookback))} seconds ago"
    units = [
        "stink-quoter-gateway.service",
        "stink-quoter-gateway-cpp.service",
        "stink-quoter-live.service",
        "stink-quoter-futures-live.service",
    ]
    cmd = ["journalctl", "--user", "--no-pager", "-o", "cat", f"--since={since}"]
    for u in units:
        cmd.extend(["-u", u])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        log.debug("journalctl failed: %s", e)
        return []
    if proc.returncode not in (0, 1):
        log.debug("journalctl rc=%s stderr=%s", proc.returncode, (proc.stderr or "")[:200])
        return []
    seen = set(state.get("journal_seen") or [])
    fresh: list[str] = []
    new_seen: list[str] = []
    for line in (proc.stdout or "").splitlines():
        s = line.strip()
        if not s or s.startswith("ALERT "):
            continue
        if not JOURNAL_ALERT_RE.search(s):
            continue
        key = s[:240]
        new_seen.append(key)
        if key not in seen:
            fresh.append(key)
    # Keep a bounded dedupe set.
    merged = list(dict.fromkeys([*list(seen)[-200:], *new_seen]))[-400:]
    state["journal_seen"] = merged
    _ = since_mono_marker  # reserved for future cursor-based scans
    return fresh


def evaluate_alerts(
    health: dict[str, Any],
    metrics: dict[str, Any],
    state: dict[str, Any],
    *,
    now: float | None = None,
    scan_journal: bool = True,
) -> list[str]:
    """Return alert messages (without ALERT prefix). Updates ``state`` in place."""
    now = time.time() if now is None else float(now)
    alerts: list[str] = []
    fut_enabled = bool(health.get("futures_private_ws_enabled", True))
    spot_enabled = bool(health.get("spot_private_ws_enabled", True))
    dm = health.get("deadman") if isinstance(health.get("deadman"), dict) else {}
    own_dm = bool(health.get("own_deadman", True))

    if own_dm and not dm.get("armed"):
        alerts.append("deadman not armed while gateway up")

    unhealthy_s = float(
        os.environ.get("STINK_WATCHDOG_WS_UNHEALTHY_S", DEFAULT_WS_UNHEALTHY_S)
        or DEFAULT_WS_UNHEALTHY_S
    )
    last_msg_limit = float(
        os.environ.get("STINK_WATCHDOG_LAST_MSG_AGE_S", DEFAULT_LAST_MSG_AGE_S)
        or DEFAULT_LAST_MSG_AGE_S
    )
    reconnect_window = float(
        os.environ.get("STINK_WATCHDOG_RECONNECT_WINDOW_S", DEFAULT_RECONNECT_WINDOW_S)
        or DEFAULT_RECONNECT_WINDOW_S
    )
    reconnect_max = int(
        os.environ.get("STINK_WATCHDOG_RECONNECT_MAX", DEFAULT_RECONNECT_MAX)
        or DEFAULT_RECONNECT_MAX
    )

    for label, enabled, block_key in (
        ("futures private WS", fut_enabled, "private_ws"),
        ("spot private WS", spot_enabled, "spot_private_ws"),
    ):
        if not enabled:
            state.pop(f"{block_key}_unhealthy_since", None)
            continue
        block = _ws_block(health, block_key)
        healthy = bool(block.get("healthy"))
        key = f"{block_key}_unhealthy_since"
        if healthy:
            state.pop(key, None)
        else:
            since = _f(state.get(key), now) or now
            state[key] = since
            if (now - since) >= unhealthy_s:
                alerts.append(f"{label} unhealthy > {int(unhealthy_s)}s continuous")

        age = _f(block.get("last_msg_age_s"))
        if healthy and age is not None and age > last_msg_limit:
            alerts.append(
                f"{label} last_msg_age_s={age:.1f} > {last_msg_limit:.0f} while healthy"
            )

    reconnect_total = _counter_from(health, metrics, "ws_reconnect_total")
    samples: list[list[float]] = list(state.get("reconnect_samples") or [])
    samples.append([now, float(reconnect_total)])
    cutoff = now - reconnect_window
    samples = [s for s in samples if len(s) == 2 and s[0] >= cutoff]
    state["reconnect_samples"] = samples
    if len(samples) >= 2:
        delta = samples[-1][1] - samples[0][1]
        if delta > reconnect_max:
            alerts.append(
                f"WS reconnect rate {int(delta)} / {int(reconnect_window / 60)} min "
                f"(threshold {reconnect_max})"
            )

    shm_alert = check_shm_attach_expected()
    if shm_alert:
        alerts.append(shm_alert)

    expected_http = (os.environ.get("STINK_WATCHDOG_EXPECT_HTTP_BACKEND") or "iouring").strip().lower()
    http_backend = str(health.get("http_backend") or metrics.get("http_backend") or "").lower()
    if expected_http and http_backend and http_backend != expected_http:
        alerts.append(f"http_backend={http_backend} expected {expected_http}")

    shm_drop = _counter_from(health, metrics, "shm_notify_drop")
    prev_drop = _i(state.get("last_shm_notify_drop"))
    if shm_drop > prev_drop and shm_drop > 0:
        alerts.append(f"shm_notify_drop increased to {shm_drop} (delta {shm_drop - prev_drop})")
    state["last_shm_notify_drop"] = shm_drop

    if scan_journal:
        for jline in scan_journal_alerts(None, state):
            alerts.append(f"journal: {jline[:180]}")

    state["last_check_ts"] = now
    state["last_ws_reconnect_total"] = reconnect_total
    return alerts


def insert_heartbeat_best_effort(row: dict[str, Any]) -> None:
    try:
        from stink_quoter.futures.clickhouse import emit_heartbeat

        emit_heartbeat(row)
    except Exception:
        log.exception("heartbeat emit failed (ignored)")


def run_once(
    *,
    url: str | None = None,
    state_path: Path | None = None,
    skip_ch: bool = False,
    skip_journal: bool = False,
) -> int:
    url = url or default_gateway_url()
    path = Path(state_path or os.environ.get("STINK_WATCHDOG_STATE") or DEFAULT_STATE_PATH)
    state = load_state(path)
    try:
        health = rpc_call(url, "health")
    except Exception as e:
        emit_alert(f"gateway unreachable ({e})")
        save_state(path, state)
        return 1
    try:
        metrics = rpc_call(url, "metrics")
    except Exception:
        metrics = dict(health.get("metrics") or {}) if isinstance(health.get("metrics"), dict) else {}

    hb = build_heartbeat(health, metrics)
    if not skip_ch:
        insert_heartbeat_best_effort(hb)

    alerts = evaluate_alerts(
        health, metrics, state, scan_journal=not skip_journal
    )

    for msg in alerts:
        emit_alert(msg)
    save_state(path, state)
    log.info(
        "watchdog ok impl=%s deadman=%s fut=%s spot=%s reconnect=%s alerts=%d",
        hb.get("impl"),
        hb.get("deadman_armed"),
        hb.get("fut_ws_healthy"),
        hb.get("spot_ws_healthy"),
        hb.get("ws_reconnect_total"),
        len(alerts),
    )
    return 0


def dry_run_alert() -> int:
    emit_alert("synthetic dry-run (watchdog wiring ok)")
    return 0


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    p = argparse.ArgumentParser(description="Stink gateway watchdog / heartbeats")
    p.add_argument("--url", default=None, help="STINK_GATEWAY_URL override")
    p.add_argument("--state", type=Path, default=None, help="Persistent state JSON path")
    p.add_argument("--loop", action="store_true", help="Poll continuously (default: oneshot)")
    p.add_argument(
        "--interval-s",
        type=float,
        default=float(os.environ.get("STINK_WATCHDOG_POLL_S", DEFAULT_POLL_S) or DEFAULT_POLL_S),
        help="Loop interval seconds (default ~20)",
    )
    p.add_argument("--skip-ch", action="store_true", help="Do not insert ClickHouse heartbeats")
    p.add_argument("--skip-journal", action="store_true", help="Skip journalctl scan")
    p.add_argument(
        "--dry-run-alert",
        action="store_true",
        help="Emit one synthetic ALERT line and exit (no gateway required)",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.dry_run_alert:
        return dry_run_alert()
    if not args.loop:
        return run_once(
            url=args.url,
            state_path=args.state,
            skip_ch=args.skip_ch,
            skip_journal=args.skip_journal,
        )
    rc = 0
    while True:
        rc = run_once(
            url=args.url,
            state_path=args.state,
            skip_ch=args.skip_ch,
            skip_journal=args.skip_journal,
        )
        time.sleep(max(5.0, float(args.interval_s)))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
