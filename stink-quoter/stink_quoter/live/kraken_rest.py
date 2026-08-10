"""Resilient Kraken spot private REST client.

Public helpers for runner / broker
----------------------------------
* :class:`KrakenRestClient` — signed REST with retries, rate-limit signal,
  and reconcile-on-uncertain AddOrder/Cancel.
* :class:`RateLimitState` — ``should_slow_poll()`` / ``poll_delay(base)`` for
  the runner loop.
* :func:`make_cl_ord_id` — idempotent client order id (UUID; mutually exclusive
  with ``userref`` on Kraken spot).
* :func:`load_api_credentials` — reads ``KRAKEN_SPOT_*`` then ``KRAKEN_*`` from
  the environment (typically loaded from ``~/.env``); never logs secrets.
* Exceptions: :class:`KrakenAPIError`, :class:`KrakenRateLimitError`,
  :class:`UncertainOrderOutcome`.

Never double-submit AddOrder after a timeout: reconcile via OpenOrders /
QueryOrders first. Cancel follows the same pattern.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError

from .retry import DEFAULT_BACKOFF, RATE_LIMIT_BACKOFF, BackoffPolicy, sleep_backoff

log = logging.getLogger("stink_quoter.live.kraken_rest")

AcquireFn = Callable[[], Any]
RateLimitHook = Callable[[str, float], None]

KRAKEN_API = "https://api.kraken.com"

# Transient HTTP statuses (retryable).
_RETRY_HTTP = frozenset({408, 425, 429, 500, 502, 503, 504})

# Kraken requires a strictly increasing nonce per API key. Use nanoseconds so we
# stay ahead of common ms / µs schemes used by other clients sharing the key.
_NONCE_BUMP = 1_000_000_000  # +1s of ns when Invalid nonce is observed
_NONCE_MAX_RETRIES = 4


class OrderOutcome(str, Enum):
    OK = "ok"
    RECONCILED = "reconciled"
    ALREADY_DONE = "already_done"
    NOT_FOUND = "not_found"
    UNCERTAIN = "uncertain"


class KrakenAPIError(RuntimeError):
    """Non-retryable Kraken application error (``error`` array)."""

    def __init__(self, message: str, *, errors: list[str] | None = None) -> None:
        super().__init__(message)
        self.errors = list(errors or [])


class KrakenRateLimitError(KrakenAPIError):
    """Rate limit / temporary lockout — caller should slow polls."""


class KrakenNonceError(KrakenAPIError):
    """Invalid nonce — bump local counter and retry (bounded)."""


class UncertainOrderOutcome(RuntimeError):
    """Mutating call timed out / failed after send; reconcile did not resolve."""

    def __init__(self, message: str, *, action: str, cl_ord_id: str | None = None) -> None:
        super().__init__(message)
        self.action = action
        self.cl_ord_id = cl_ord_id


@dataclass
class RateLimitState:
    """Shared signal the runner can use to stretch poll intervals."""

    limited_until: float = 0.0
    last_error: str = ""
    hits: int = 0

    def note(self, message: str, *, cooldown_s: float) -> None:
        self.hits += 1
        self.last_error = message
        self.limited_until = max(self.limited_until, time.time() + max(0.0, cooldown_s))
        log.warning(
            "rate_limit hit=%d cooldown=%.1fs until=%.0f err=%s",
            self.hits,
            cooldown_s,
            self.limited_until,
            message,
        )

    def clear_if_expired(self) -> None:
        if self.limited_until and time.time() >= self.limited_until:
            self.limited_until = 0.0

    def should_slow_poll(self) -> bool:
        self.clear_if_expired()
        return self.limited_until > time.time()

    def cooldown_remaining(self) -> float:
        self.clear_if_expired()
        return max(0.0, self.limited_until - time.time())

    def poll_delay(self, base_poll_s: float) -> float:
        """Return sleep seconds for the runner (at least ``base_poll_s``)."""
        rem = self.cooldown_remaining()
        if rem <= 0:
            return max(1.0, base_poll_s)
        # Stretch poll while limited; never shorter than base.
        return max(base_poll_s, min(60.0, rem + 1.0))


@dataclass(frozen=True, slots=True)
class SafeOrderResult:
    """Result of a resilient AddOrder / CancelOrder."""

    outcome: OrderOutcome
    result: dict[str, Any] = field(default_factory=dict)
    txid: str | None = None
    vol_exec: float = 0.0
    cl_ord_id: str | None = None
    attempts: int = 1


@dataclass(frozen=True, slots=True)
class PairMeta:
    """Exchange constraints for one tradeable pair."""

    altname: str
    pair_key: str
    base: str
    quote: str
    ordermin: float
    costmin: float
    tick_size: float
    pair_decimals: int
    lot_decimals: int
    status: str


def load_api_credentials() -> tuple[str, str, str]:
    """Return ``(key, secret, source_label)``. Prefer spot keys. Never log secrets."""
    spot_k = os.environ.get("KRAKEN_SPOT_KEY", "").strip()
    spot_s = os.environ.get("KRAKEN_SPOT_SECRET", "").strip()
    if spot_k and spot_s:
        return spot_k, spot_s, "KRAKEN_SPOT_*"
    k = os.environ.get("KRAKEN_KEY", "").strip()
    s = os.environ.get("KRAKEN_SECRET", "").strip()
    if k and s:
        return k, s, "KRAKEN_KEY/SECRET"
    raise RuntimeError(
        "Missing Kraken API credentials. Set KRAKEN_SPOT_KEY/SECRET or KRAKEN_KEY/SECRET in ~/.env"
    )


def make_cl_ord_id(prefix: str = "sk") -> str:
    """Build a Kraken-legal client order id (short UUID, optional 2-char prefix).

    ``cl_ord_id`` is mutually exclusive with ``userref`` on spot AddOrder.
    Uniqueness is enforced for *open* orders per API key — retries with the
    same id will not create a second resting order.
    """
    p = "".join(c for c in (prefix or "") if c.isalnum())[:2].lower()
    body = uuid.uuid4().hex  # 32 hex, no dashes
    if p:
        # Keep total as free-text ≤18 if prefix used: pref + 16 hex
        return f"{p}{body[:16]}"
    return body


def is_rate_limit_error(message: str) -> bool:
    m = message.lower()
    return (
        "rate limit" in m
        or "eapi:rate" in m
        or "exceeded" in m and "rate" in m
        or "temporary lockout" in m
        or "too many requests" in m
    )


def is_invalid_nonce_error(message: str) -> bool:
    m = message.lower()
    return "invalid nonce" in m or "eapi:invalid nonce" in m


def is_transient_kraken_error(message: str) -> bool:
    m = message.lower()
    if is_rate_limit_error(message) or is_invalid_nonce_error(message):
        return True
    # Internal / busy — safe to retry read-ish and some writes after backoff.
    return any(
        tok in m
        for tok in (
            "internal error",
            "timeout",
            "temporar",
            "unavailable",
            "service",
            "busy",
            "egeneral:temporary",
        )
    )


def _default_nonce_path(api_key: str) -> Path:
    """Per-key nonce file under ``$STINK_NONCE_DIR`` or ``~/.cache/stink-quoter``."""
    override = os.environ.get("STINK_NONCE_PATH", "").strip()
    if override:
        return Path(override)
    env_dir = os.environ.get("STINK_NONCE_DIR", "").strip()
    base = Path(env_dir).expanduser() if env_dir else (Path.home() / ".cache" / "stink-quoter")
    digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
    return base / f"kraken_nonce_{digest}"


class KrakenRestClient:
    """Signed Kraken spot REST with structured retries + order reconcile.

    Runner integration
    ------------------
    After each cycle (or before ``time.sleep``)::

        delay = private.rate_limit.poll_delay(args.poll)
        if private.rate_limit.should_slow_poll():
            log.warning("slowing poll due to rate limit (%.1fs)", delay)
        time.sleep(delay)

    Broker integration
    ------------------
    Prefer :meth:`add_order_safe` / :meth:`cancel_order_safe` for mutating
    calls. Pass a stable :func:`make_cl_ord_id` per *intent* so a timeout can
    be reconciled without a second buy. ``vol_exec`` on the result surfaces
    filled quantity for inventory updates.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_secret: str | None = None,
        timeout: float = 20.0,
        max_retries: int = 5,
        user_agent: str = "stink-quoter-live/0.2",
        backoff: BackoffPolicy = DEFAULT_BACKOFF,
        rate_backoff: BackoffPolicy = RATE_LIMIT_BACKOFF,
        rate_limit: RateLimitState | None = None,
        acquire_fn: AcquireFn | None = None,
        on_rate_limit: RateLimitHook | None = None,
    ) -> None:
        if api_key is None or api_secret is None:
            api_key, api_secret, src = load_api_credentials()
            log.info("loaded credentials from %s (key_len=%d)", src, len(api_key))
        self.api_key = api_key
        self._secret = base64.b64decode(api_secret)
        self.timeout = timeout
        self.max_retries = max_retries
        self.user_agent = user_agent
        self.backoff = backoff
        self.rate_backoff = rate_backoff
        self.rate_limit = rate_limit or RateLimitState()
        self._acquire_fn = acquire_fn
        self._on_rate_limit = on_rate_limit
        self._nonce_lock = threading.Lock()
        self._nonce_path = _default_nonce_path(api_key)
        self._nonce_last = self._load_nonce()

    def _acquire(self) -> None:
        if self._acquire_fn is not None:
            self._acquire_fn()

    def _note_limit(self, message: str, *, cooldown_s: float) -> None:
        self.rate_limit.note(message, cooldown_s=cooldown_s)
        if self._on_rate_limit is not None:
            self._on_rate_limit(message, cooldown_s)

    # --- crypto / transport -------------------------------------------------

    def _load_nonce(self) -> int:
        try:
            raw = self._nonce_path.read_text(encoding="utf-8").strip()
            if raw:
                return max(0, int(raw))
        except FileNotFoundError:
            pass
        except Exception:
            log.warning("nonce load failed path=%s", self._nonce_path, exc_info=True)
        return 0

    def _persist_nonce(self, value: int) -> None:
        try:
            self._nonce_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._nonce_path.with_suffix(self._nonce_path.suffix + ".tmp")
            tmp.write_text(str(value), encoding="utf-8")
            tmp.replace(self._nonce_path)
        except Exception:
            log.warning("nonce persist failed path=%s", self._nonce_path, exc_info=True)

    def _next_nonce(self) -> str:
        """Strictly increasing nonce (nanoseconds floor, locked + persisted)."""
        with self._nonce_lock:
            now = time.time_ns()
            nxt = now if now > self._nonce_last else self._nonce_last + 1
            self._nonce_last = nxt
            self._persist_nonce(nxt)
            return str(nxt)

    def _bump_nonce(self, jump: int = _NONCE_BUMP) -> int:
        """Jump ahead after EAPI:Invalid nonce (another client may have raced)."""
        with self._nonce_lock:
            now = time.time_ns()
            nxt = max(self._nonce_last + max(1, jump), now + max(1, jump))
            self._nonce_last = nxt
            self._persist_nonce(nxt)
            log.warning("nonce bumped to %d (jump=%d path=%s)", nxt, jump, self._nonce_path)
            return nxt

    def _sign(self, path: str, postdata: str, nonce: str) -> str:
        message = path.encode() + hashlib.sha256((nonce + postdata).encode()).digest()
        mac = hmac.new(self._secret, message, hashlib.sha512)
        return base64.b64encode(mac.digest()).decode()

    def _post_once(self, path: str, data: dict[str, Any]) -> dict[str, Any]:
        """Single logical POST; regenerates nonce and retries on Invalid nonce."""
        last_err: BaseException | None = None
        for nonce_try in range(_NONCE_MAX_RETRIES):
            try:
                return self._post_transport(path, data)
            except KrakenNonceError as e:
                last_err = e
                if nonce_try + 1 >= _NONCE_MAX_RETRIES:
                    break
                self._bump_nonce()
                time.sleep(0.05 * (nonce_try + 1))
        raise KrakenNonceError(
            f"Kraken private error: EAPI:Invalid nonce (after {_NONCE_MAX_RETRIES} bumps)",
            errors=["EAPI:Invalid nonce"],
        ) from last_err

    def _post_transport(self, path: str, data: dict[str, Any]) -> dict[str, Any]:
        self._acquire()
        payload = dict(data)
        payload["nonce"] = self._next_nonce()
        post = urllib.parse.urlencode(payload)
        headers = {
            "API-Key": self.api_key,
            "API-Sign": self._sign(path, post, payload["nonce"]),
            "User-Agent": self.user_agent,
            "Content-Type": "application/x-www-form-urlencoded",
        }
        req = urllib.request.Request(
            KRAKEN_API + path,
            data=post.encode(),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                status = getattr(resp, "status", 200) or 200
                raw = resp.read()
        except HTTPError as e:
            body = e.read() if hasattr(e, "read") else b""
            if e.code in _RETRY_HTTP:
                if e.code == 429 or (body and is_rate_limit_error(body.decode("utf-8", "replace"))):
                    raise KrakenRateLimitError(
                        f"HTTP {e.code}: {body.decode('utf-8', 'replace')[:200]}",
                        errors=[f"HTTP:{e.code}"],
                    ) from e
                raise TimeoutError(f"HTTP {e.code}: {body.decode('utf-8', 'replace')[:200]}") from e
            raise KrakenAPIError(f"HTTP {e.code}: {body.decode('utf-8', 'replace')[:200]}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise TimeoutError(str(e)) from e

        try:
            body_j = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as e:
            raise TimeoutError(f"invalid JSON (status={status})") from e

        errs = [str(x) for x in (body_j.get("error") or [])]
        if errs:
            joined = ";".join(errs)
            if is_invalid_nonce_error(joined):
                raise KrakenNonceError(f"Kraken private error: {joined}", errors=errs)
            if is_rate_limit_error(joined):
                raise KrakenRateLimitError(joined, errors=errs)
            if is_transient_kraken_error(joined):
                raise TimeoutError(joined)
            raise KrakenAPIError(f"Kraken private error: {joined}", errors=errs)
        return body_j.get("result") or {}

    def query(
        self,
        path: str,
        data: dict[str, Any] | None = None,
        *,
        idempotent: bool = True,
    ) -> dict[str, Any]:
        """POST a private path with exponential backoff + jitter.

        ``idempotent=True`` (default): retry timeouts / 5xx / rate limits /
        invalid nonce. For mutating endpoints that are *not* safe to retry
        blindly, callers should use :meth:`add_order_safe` /
        :meth:`cancel_order_safe` instead of raw ``query`` retries after a
        send may have succeeded.
        """
        path = path if path.startswith("/") else f"/0/private/{path}"
        last_err: BaseException | None = None
        attempts = self.max_retries if idempotent else 1

        for attempt in range(attempts):
            try:
                log.debug(
                    "kraken_rest attempt=%d/%d path=%s keys=%s",
                    attempt + 1,
                    attempts,
                    path,
                    sorted((data or {}).keys()),
                )
                result = self._post_once(path, dict(data or {}))
                if attempt:
                    log.info("kraken_rest ok path=%s after attempt=%d", path, attempt + 1)
                return result
            except KrakenNonceError as e:
                last_err = e
                self._bump_nonce()
                delay = min(1.0, 0.1 * (attempt + 1))
                log.warning(
                    "kraken_rest invalid_nonce path=%s attempt=%d/%d sleep=%.2fs err=%s",
                    path,
                    attempt + 1,
                    attempts,
                    delay,
                    e,
                )
                if attempt + 1 >= attempts:
                    break
                time.sleep(delay)
            except KrakenRateLimitError as e:
                last_err = e
                cooldown = self.rate_backoff.delay(attempt)
                # Ensure a meaningful floor so the runner signal sticks.
                cooldown = max(cooldown, 2.0)
                self._note_limit(str(e), cooldown_s=cooldown)
                log.warning(
                    "kraken_rest rate_limit path=%s attempt=%d/%d sleep=%.2fs err=%s",
                    path,
                    attempt + 1,
                    attempts,
                    cooldown,
                    e,
                )
                if attempt + 1 >= attempts:
                    break
                time.sleep(cooldown)
            except (TimeoutError, OSError) as e:
                last_err = e
                if not idempotent or attempt + 1 >= attempts:
                    break
                delay = sleep_backoff(self.backoff, attempt)
                log.warning(
                    "kraken_rest transient path=%s attempt=%d/%d sleep=%.2fs err=%s",
                    path,
                    attempt + 1,
                    attempts,
                    delay,
                    e,
                )
            except KrakenAPIError:
                raise

        raise RuntimeError(f"Kraken private request failed after retries: {last_err}")

    # --- account / query ----------------------------------------------------

    def balance(self) -> dict[str, float]:
        raw = self.query("/0/private/Balance")
        return {str(k): float(v) for k, v in raw.items()}

    def open_orders(self) -> dict[str, dict[str, Any]]:
        raw = self.query("/0/private/OpenOrders")
        return dict(raw.get("open") or {})

    def query_orders(self, txids: list[str]) -> dict[str, dict[str, Any]]:
        if not txids:
            return {}
        raw = self.query("/0/private/QueryOrders", {"txid": ",".join(txids)})
        return dict(raw)

    def find_open_by_cl_ord_id(self, cl_ord_id: str) -> tuple[str, dict[str, Any]] | None:
        for txid, row in self.open_orders().items():
            if str(row.get("cl_ord_id") or "") == cl_ord_id:
                return txid, row
        return None

    def find_open_by_fingerprint(
        self,
        *,
        pair: str,
        side: str,
        price: str,
        volume: str,
        userref: int | None = None,
    ) -> list[tuple[str, dict[str, Any]]]:
        """Best-effort match when only ``userref`` grouping is available."""
        hits: list[tuple[str, dict[str, Any]]] = []
        want_pair = pair.upper()
        want_side = side.lower()
        try:
            want_px = float(price)
            want_vol = float(volume)
        except (TypeError, ValueError):
            return hits
        for txid, row in self.open_orders().items():
            descr = row.get("descr") or {}
            if str(descr.get("type") or "").lower() != want_side:
                continue
            opair = str(descr.get("pair") or "")
            if opair.upper() != want_pair and want_pair not in opair.upper():
                # altname vs pair_key — loose contains check both ways
                if want_pair not in opair.upper() and opair.upper() not in want_pair:
                    continue
            if userref is not None:
                try:
                    if int(row.get("userref") or 0) != int(userref):
                        continue
                except (TypeError, ValueError):
                    continue
            try:
                px = float(descr.get("price") or 0)
                vol = float(row.get("vol") or 0)
            except (TypeError, ValueError):
                continue
            if abs(px - want_px) > max(1e-12, abs(want_px) * 1e-10):
                continue
            if abs(vol - want_vol) > max(1e-12, abs(want_vol) * 1e-8):
                continue
            hits.append((txid, row))
        return hits

    # --- mutating (safe) ----------------------------------------------------

    def add_order(
        self,
        *,
        pair: str,
        side: str,
        volume: str,
        price: str,
        ordertype: str = "limit",
        oflags: str | None = "post",
        validate: bool = False,
        userref: int | None = None,
        cl_ord_id: str | None = None,
        idempotent: bool = True,
        prefix: str = "sk",
    ) -> dict[str, Any]:
        """AddOrder. Live (non-validate) uses :meth:`add_order_safe` under the hood."""
        if validate:
            if userref is not None and cl_ord_id is not None:
                raise ValueError("Kraken spot: userref and cl_ord_id are mutually exclusive")
            data = self._add_order_payload(
                pair=pair,
                side=side,
                volume=volume,
                price=price,
                ordertype=ordertype,
                oflags=oflags,
                validate=True,
                userref=userref,
                cl_ord_id=cl_ord_id,
            )
            result = self.query("/0/private/AddOrder", data, idempotent=True)
            log.info(
                "ORDER %s %s %s @ %s validate=True cl_ord_id=%s userref=%s txid=%s descr=%s",
                side,
                volume,
                pair,
                price,
                cl_ord_id,
                userref,
                result.get("txid"),
                (result.get("descr") or {}).get("order"),
            )
            return result
        safe = self.add_order_safe(
            pair=pair,
            side=side,
            volume=volume,
            price=price,
            ordertype=ordertype,
            oflags=oflags,
            validate=False,
            userref=userref,
            cl_ord_id=cl_ord_id,
            idempotent=idempotent,
            prefix=prefix,
        )
        if safe.result:
            return safe.result
        return {"txid": [safe.txid] if safe.txid else [], "descr": {}}

    def add_market_order(
        self,
        *,
        pair: str,
        side: str,
        volume: str,
        validate: bool = False,
        userref: int | None = None,
        cl_ord_id: str | None = None,
        idempotent: bool = True,
        prefix: str = "ex",
    ) -> dict[str, Any]:
        """Market AddOrder; live path reconciles on uncertain timeout."""
        if validate:
            if userref is not None and cl_ord_id is not None:
                raise ValueError("Kraken spot: userref and cl_ord_id are mutually exclusive")
            data: dict[str, Any] = {
                "pair": pair,
                "type": side,
                "ordertype": "market",
                "volume": volume,
                "validate": "true",
            }
            if userref is not None:
                data["userref"] = int(userref)
            if cl_ord_id is not None:
                data["cl_ord_id"] = cl_ord_id
            result = self.query("/0/private/AddOrder", data, idempotent=True)
            log.info(
                "MARKET %s %s %s validate=True cl_ord_id=%s userref=%s txid=%s",
                side,
                volume,
                pair,
                cl_ord_id,
                userref,
                result.get("txid"),
            )
            return result
        safe = self.add_market_order_safe(
            pair=pair,
            side=side,
            volume=volume,
            userref=userref,
            cl_ord_id=cl_ord_id,
            idempotent=idempotent,
            prefix=prefix,
        )
        if safe.result:
            return safe.result
        return {"txid": [safe.txid] if safe.txid else [], "descr": {}}

    def add_market_order_safe(
        self,
        *,
        pair: str,
        side: str,
        volume: str,
        userref: int | None = None,
        cl_ord_id: str | None = None,
        idempotent: bool = True,
        prefix: str = "ex",
    ) -> SafeOrderResult:
        """Market AddOrder with reconcile-on-uncertain (never blind double-sell)."""
        cid = cl_ord_id
        uref = userref
        if idempotent:
            if cid is None:
                cid = make_cl_ord_id(prefix)
            uref = None
        elif uref is not None and cid is not None:
            raise ValueError("Kraken spot: userref and cl_ord_id are mutually exclusive")

        data: dict[str, Any] = {
            "pair": pair,
            "type": side,
            "ordertype": "market",
            "volume": volume,
        }
        if uref is not None:
            data["userref"] = int(uref)
        if cid is not None:
            data["cl_ord_id"] = cid

        attempts = 0
        last_err: BaseException | None = None
        for attempt in range(self.max_retries):
            attempts = attempt + 1
            try:
                log.info(
                    "add_market_safe attempt=%d/%d pair=%s side=%s cl_ord_id=%s",
                    attempts,
                    self.max_retries,
                    pair,
                    side,
                    cid,
                )
                result = self._post_once("/0/private/AddOrder", data)
                txids = result.get("txid") or []
                txid = txids[0] if txids else None
                vol_exec = 0.0
                if txid:
                    try:
                        time.sleep(0.35)
                        det = self.query_orders([txid]).get(txid) or {}
                        vol_exec = float(det.get("vol_exec") or 0)
                    except Exception:
                        log.exception("post-market QueryOrders failed txid=%s", txid)
                return SafeOrderResult(
                    outcome=OrderOutcome.OK,
                    result=result,
                    txid=txid,
                    vol_exec=vol_exec,
                    cl_ord_id=cid,
                    attempts=attempts,
                )
            except KrakenRateLimitError as e:
                last_err = e
                cooldown = max(self.rate_backoff.delay(attempt), 2.0)
                self._note_limit(str(e), cooldown_s=cooldown)
                time.sleep(cooldown)
                continue
            except KrakenAPIError as e:
                msg = str(e).lower()
                if cid and ("cl_ord_id" in msg or "duplicate" in msg or "unique" in msg):
                    hit = self._reconcile_closed_by_cl_ord_id(cid)
                    if hit is not None:
                        return SafeOrderResult(
                            outcome=OrderOutcome.RECONCILED,
                            result={"txid": [hit[0]]},
                            txid=hit[0],
                            vol_exec=float(hit[1].get("vol_exec") or 0),
                            cl_ord_id=cid,
                            attempts=attempts,
                        )
                raise
            except (TimeoutError, OSError) as e:
                last_err = e
                log.warning(
                    "add_market_safe uncertain attempt=%d pair=%s cl_ord_id=%s err=%s — reconciling",
                    attempts,
                    pair,
                    cid,
                    e,
                )
                if cid:
                    hit = self._reconcile_closed_by_cl_ord_id(cid)
                    if hit is not None:
                        return SafeOrderResult(
                            outcome=OrderOutcome.RECONCILED,
                            result={"txid": [hit[0]]},
                            txid=hit[0],
                            vol_exec=float(hit[1].get("vol_exec") or 0),
                            cl_ord_id=cid,
                            attempts=attempts,
                        )
                # Not found — likely never accepted; retry same cl_ord_id.
                if attempt + 1 >= self.max_retries:
                    break
                sleep_backoff(self.backoff, attempt)

        raise UncertainOrderOutcome(
            f"Market AddOrder uncertain after {attempts} attempts: {last_err}",
            action="AddOrder",
            cl_ord_id=cid,
        )

    def add_order_safe(
        self,
        *,
        pair: str,
        side: str,
        volume: str,
        price: str,
        ordertype: str = "limit",
        oflags: str | None = "post",
        validate: bool = False,
        userref: int | None = None,
        cl_ord_id: str | None = None,
        idempotent: bool = True,
        prefix: str = "sk",
    ) -> SafeOrderResult:
        """AddOrder with reconcile-on-uncertain (never blind double-buy).

        When ``idempotent`` and not ``validate``, ensures a ``cl_ord_id``
        (generated if omitted). On timeout / connection loss after the request
        may have been accepted, reconciles via OpenOrders instead of retrying
        AddOrder.
        """
        if validate:
            raw = self.add_order(
                pair=pair,
                side=side,
                volume=volume,
                price=price,
                ordertype=ordertype,
                oflags=oflags,
                validate=True,
                userref=userref,
                cl_ord_id=cl_ord_id,
            )
            txids = raw.get("txid") or []
            return SafeOrderResult(
                outcome=OrderOutcome.OK,
                result=raw,
                txid=txids[0] if txids else None,
                cl_ord_id=cl_ord_id,
                attempts=1,
            )

        cid = cl_ord_id
        uref = userref
        if idempotent:
            if cid is None:
                cid = make_cl_ord_id(prefix)
            # cl_ord_id wins for uniqueness; drop userref (mutual exclusion).
            uref = None
        elif uref is not None and cid is not None:
            raise ValueError("Kraken spot: userref and cl_ord_id are mutually exclusive")

        data = self._add_order_payload(
            pair=pair,
            side=side,
            volume=volume,
            price=price,
            ordertype=ordertype,
            oflags=oflags,
            validate=False,
            userref=uref,
            cl_ord_id=cid,
        )

        attempts = 0
        last_err: BaseException | None = None
        for attempt in range(self.max_retries):
            attempts = attempt + 1
            try:
                log.info(
                    "add_order_safe attempt=%d/%d pair=%s side=%s cl_ord_id=%s userref=%s",
                    attempts,
                    self.max_retries,
                    pair,
                    side,
                    cid,
                    uref,
                )
                # Single-shot POST — do not auto-retry mutating AddOrder.
                result = self._post_once("/0/private/AddOrder", data)
                txids = result.get("txid") or []
                txid = txids[0] if txids else None
                vol_exec = 0.0
                if txid:
                    try:
                        det = self.query_orders([txid]).get(txid) or {}
                        vol_exec = float(det.get("vol_exec") or 0)
                    except Exception:
                        log.exception("post-add QueryOrders failed txid=%s", txid)
                log.info(
                    "add_order_safe ok pair=%s txid=%s cl_ord_id=%s vol_exec=%s",
                    pair,
                    txid,
                    cid,
                    vol_exec,
                )
                return SafeOrderResult(
                    outcome=OrderOutcome.OK,
                    result=result,
                    txid=txid,
                    vol_exec=vol_exec,
                    cl_ord_id=cid,
                    attempts=attempts,
                )
            except KrakenRateLimitError as e:
                last_err = e
                cooldown = max(self.rate_backoff.delay(attempt), 2.0)
                self._note_limit(str(e), cooldown_s=cooldown)
                log.warning(
                    "add_order_safe rate_limit attempt=%d sleep=%.2fs err=%s",
                    attempts,
                    cooldown,
                    e,
                )
                time.sleep(cooldown)
                # Rate limit before accept — safe to retry same cl_ord_id.
                continue
            except KrakenAPIError as e:
                # Duplicate cl_ord_id ⇒ order already open — reconcile.
                msg = str(e).lower()
                if cid and ("cl_ord_id" in msg or "duplicate" in msg or "unique" in msg):
                    reconciled = self._reconcile_add(
                        cl_ord_id=cid,
                        pair=pair,
                        side=side,
                        price=price,
                        volume=volume,
                        userref=uref,
                    )
                    if reconciled is not None:
                        return SafeOrderResult(
                            outcome=OrderOutcome.RECONCILED,
                            result={"txid": [reconciled[0]], "descr": (reconciled[1].get("descr") or {})},
                            txid=reconciled[0],
                            vol_exec=float(reconciled[1].get("vol_exec") or 0),
                            cl_ord_id=cid,
                            attempts=attempts,
                        )
                raise
            except (TimeoutError, OSError) as e:
                last_err = e
                log.warning(
                    "add_order_safe uncertain attempt=%d pair=%s cl_ord_id=%s err=%s — reconciling",
                    attempts,
                    pair,
                    cid,
                    e,
                )
                reconciled = self._reconcile_add(
                    cl_ord_id=cid,
                    pair=pair,
                    side=side,
                    price=price,
                    volume=volume,
                    userref=uref,
                )
                if reconciled is not None:
                    return SafeOrderResult(
                        outcome=OrderOutcome.RECONCILED,
                        result={"txid": [reconciled[0]], "descr": (reconciled[1].get("descr") or {})},
                        txid=reconciled[0],
                        vol_exec=float(reconciled[1].get("vol_exec") or 0),
                        cl_ord_id=cid,
                        attempts=attempts,
                    )
                # Not found — request likely never landed; backoff then retry same id.
                if attempt + 1 >= self.max_retries:
                    break
                delay = sleep_backoff(self.backoff, attempt)
                log.warning(
                    "add_order_safe not found after uncertain; retry same cl_ord_id sleep=%.2fs",
                    delay,
                )

        raise UncertainOrderOutcome(
            f"AddOrder uncertain after {attempts} attempts: {last_err}",
            action="AddOrder",
            cl_ord_id=cid,
        )

    def cancel_order(self, txid: str = "", *, cl_ord_id: str | None = None) -> dict[str, Any]:
        """CancelOrder via :meth:`cancel_order_safe` (reconcile on uncertain)."""
        safe = self.cancel_order_safe(txid, cl_ord_id=cl_ord_id)
        return safe.result

    def cancel_order_safe(
        self,
        txid: str = "",
        *,
        cl_ord_id: str | None = None,
    ) -> SafeOrderResult:
        """Cancel with reconcile-on-uncertain (no double-cancel storm)."""
        if not txid and not cl_ord_id:
            raise ValueError("cancel_order_safe requires txid or cl_ord_id")
        data: dict[str, Any] = {}
        if txid:
            data["txid"] = txid
        if cl_ord_id:
            data["cl_ord_id"] = cl_ord_id

        attempts = 0
        last_err: BaseException | None = None
        for attempt in range(self.max_retries):
            attempts = attempt + 1
            try:
                log.info(
                    "cancel_order_safe attempt=%d/%d txid=%s cl_ord_id=%s",
                    attempts,
                    self.max_retries,
                    txid,
                    cl_ord_id,
                )
                result = self._post_once("/0/private/CancelOrder", data)
                log.info("cancel_order_safe ok txid=%s result=%s", txid, result)
                return SafeOrderResult(
                    outcome=OrderOutcome.OK,
                    result=result,
                    txid=txid or None,
                    cl_ord_id=cl_ord_id,
                    attempts=attempts,
                )
            except KrakenRateLimitError as e:
                last_err = e
                cooldown = max(self.rate_backoff.delay(attempt), 2.0)
                self._note_limit(str(e), cooldown_s=cooldown)
                time.sleep(cooldown)
                continue
            except KrakenAPIError as e:
                msg = str(e).lower()
                # Already cancelled / unknown — treat as success if gone.
                if "unknown order" in msg or "invalid order" in msg or "not found" in msg:
                    if self._order_absent(txid=txid, cl_ord_id=cl_ord_id):
                        return SafeOrderResult(
                            outcome=OrderOutcome.ALREADY_DONE,
                            result={},
                            txid=txid or None,
                            cl_ord_id=cl_ord_id,
                            attempts=attempts,
                        )
                raise
            except (TimeoutError, OSError) as e:
                last_err = e
                log.warning(
                    "cancel_order_safe uncertain attempt=%d txid=%s err=%s — reconciling",
                    attempts,
                    txid,
                    e,
                )
                if self._order_absent(txid=txid, cl_ord_id=cl_ord_id):
                    return SafeOrderResult(
                        outcome=OrderOutcome.ALREADY_DONE,
                        result={},
                        txid=txid or None,
                        cl_ord_id=cl_ord_id,
                        attempts=attempts,
                    )
                # Still open — cancel may not have landed; retry.
                if attempt + 1 >= self.max_retries:
                    break
                sleep_backoff(self.backoff, attempt)

        raise UncertainOrderOutcome(
            f"CancelOrder uncertain after {attempts} attempts: {last_err}",
            action="CancelOrder",
            cl_ord_id=cl_ord_id,
        )

    def cancel_all(self) -> dict[str, Any]:
        # CancelAll is somewhat idempotent; allow limited retries on transient.
        last_err: BaseException | None = None
        for attempt in range(self.max_retries):
            try:
                result = self._post_once("/0/private/CancelAll", {})
                log.info("CANCEL_ALL result=%s", result)
                return result
            except KrakenRateLimitError as e:
                last_err = e
                cooldown = max(self.rate_backoff.delay(attempt), 2.0)
                self._note_limit(str(e), cooldown_s=cooldown)
                time.sleep(cooldown)
            except (TimeoutError, OSError) as e:
                last_err = e
                sleep_backoff(self.backoff, attempt)
            except KrakenAPIError:
                raise
        raise RuntimeError(f"CancelAll failed after retries: {last_err}")

    # --- internals ----------------------------------------------------------

    def _add_order_payload(
        self,
        *,
        pair: str,
        side: str,
        volume: str,
        price: str,
        ordertype: str,
        oflags: str | None,
        validate: bool,
        userref: int | None,
        cl_ord_id: str | None,
    ) -> dict[str, Any]:
        data: dict[str, Any] = {
            "pair": pair,
            "type": side,
            "ordertype": ordertype,
            "volume": volume,
            "price": price,
        }
        if oflags:
            data["oflags"] = oflags
        if validate:
            data["validate"] = "true"
        if userref is not None:
            data["userref"] = int(userref)
        if cl_ord_id is not None:
            data["cl_ord_id"] = cl_ord_id
        return data

    def closed_orders(self, *, cl_ord_id: str | None = None) -> dict[str, dict[str, Any]]:
        data: dict[str, Any] = {}
        if cl_ord_id:
            data["cl_ord_id"] = cl_ord_id
        raw = self.query("/0/private/ClosedOrders", data)
        return dict(raw.get("closed") or {})

    def _reconcile_closed_by_cl_ord_id(
        self, cl_ord_id: str
    ) -> tuple[str, dict[str, Any]] | None:
        time.sleep(0.35)
        try:
            closed = self.closed_orders(cl_ord_id=cl_ord_id)
            for txid, row in closed.items():
                row_cid = str(row.get("cl_ord_id") or "")
                if row_cid == cl_ord_id or (not row_cid and len(closed) == 1):
                    log.info("reconcile_closed found cl_ord_id=%s txid=%s", cl_ord_id, txid)
                    return txid, row
            # Fallback: scan recent closed if filter unsupported / empty.
            for txid, row in self.closed_orders().items():
                if str(row.get("cl_ord_id") or "") == cl_ord_id:
                    log.info("reconcile_closed scan hit cl_ord_id=%s txid=%s", cl_ord_id, txid)
                    return txid, row
        except Exception:
            log.exception("reconcile_closed failed cl_ord_id=%s", cl_ord_id)
        return None

    def _reconcile_add(
        self,
        *,
        cl_ord_id: str | None,
        pair: str,
        side: str,
        price: str,
        volume: str,
        userref: int | None,
    ) -> tuple[str, dict[str, Any]] | None:
        """Locate an order that may have been accepted despite client timeout."""
        # Brief pause — OpenOrders can lag the matching engine slightly.
        time.sleep(0.35)
        try:
            if cl_ord_id:
                hit = self.find_open_by_cl_ord_id(cl_ord_id)
                if hit is not None:
                    log.info(
                        "reconcile_add found open cl_ord_id=%s txid=%s",
                        cl_ord_id,
                        hit[0],
                    )
                    return hit
            else:
                hits = self.find_open_by_fingerprint(
                    pair=pair, side=side, price=price, volume=volume, userref=userref
                )
                if len(hits) == 1:
                    log.info("reconcile_add fingerprint match txid=%s", hits[0][0])
                    return hits[0]
                if len(hits) > 1:
                    # Prefer newest opentm
                    hits.sort(key=lambda kv: float(kv[1].get("opentm") or 0), reverse=True)
                    log.warning(
                        "reconcile_add ambiguous fingerprint n=%d; taking newest %s",
                        len(hits),
                        hits[0][0],
                    )
                    return hits[0]
        except Exception:
            log.exception("reconcile_add OpenOrders failed")
        return None

    def _order_absent(self, *, txid: str = "", cl_ord_id: str | None = None) -> bool:
        try:
            if cl_ord_id and self.find_open_by_cl_ord_id(cl_ord_id) is not None:
                return False
            open_ids = self.open_orders()
            if txid and txid in open_ids:
                return False
            if txid:
                det = self.query_orders([txid]).get(txid)
                if det is not None:
                    status = str(det.get("status") or "").lower()
                    # canceled / closed / expired ⇒ cancel achieved
                    return status in ("canceled", "cancelled", "closed", "expired")
            return True
        except Exception:
            log.exception("order-absent check failed")
            return False


def fetch_asset_pairs(
    pairs: list[str] | None = None,
    *,
    acquire_fn: AcquireFn | None = None,
) -> dict[str, PairMeta]:
    """Public AssetPairs → PairMeta keyed by altname and pair_key."""
    if acquire_fn is not None:
        acquire_fn()
    url = f"{KRAKEN_API}/0/public/AssetPairs"
    with urllib.request.urlopen(url, timeout=30) as resp:
        payload = json.loads(resp.read().decode())
    if payload.get("error"):
        raise RuntimeError(f"AssetPairs error: {payload['error']}")
    out: dict[str, PairMeta] = {}
    wanted = {p.upper() for p in pairs} if pairs else None
    for key, row in (payload.get("result") or {}).items():
        alt = str(row.get("altname") or key)
        if wanted is not None and alt.upper() not in wanted and key.upper() not in wanted:
            continue
        meta = PairMeta(
            altname=alt,
            pair_key=key,
            base=str(row.get("base") or ""),
            quote=str(row.get("quote") or ""),
            ordermin=float(row.get("ordermin") or 0),
            costmin=float(row.get("costmin") or 0),
            tick_size=float(row.get("tick_size") or 10 ** (-int(row.get("pair_decimals") or 1))),
            pair_decimals=int(row.get("pair_decimals") or 1),
            lot_decimals=int(row.get("lot_decimals") or 8),
            status=str(row.get("status") or ""),
        )
        out[alt] = meta
        out[key] = meta
        out[alt.upper()] = meta
    return out
