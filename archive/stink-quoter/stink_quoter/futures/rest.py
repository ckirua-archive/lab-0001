"""Kraken Futures private + public REST (PF_ / multi-collateral).

Auth uses mercat-compatible signing: strip leading ``/derivatives`` from the
URL path before HMAC. Credentials prefer ``KRAKEN_KEY`` / ``KRAKEN_SECRET``
(futures), then ``KRAKEN_FUTURES_API_KEY`` / ``KRAKEN_FUTURES_API_SECRET``.

Never logs secrets. Separate from spot ``KRAKEN_SPOT_*`` / nonce space.
"""

from __future__ import annotations

import hashlib
import hmac
import base64
import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("stink_quoter.futures.rest")

AcquireFn = Callable[[], Any]
RateLimitHook = Callable[[str, float], None]

FUTURES_HOST = "https://futures.kraken.com"
UA = "stink-quoter-futures-live/0.1"


@dataclass(frozen=True, slots=True)
class FutInstrumentMeta:
    symbol: str
    tick_size: float
    size_decimals: int
    contract_size: float
    initial_margin: float
    tradeable: bool


def load_futures_credentials() -> tuple[str, str, str]:
    """Return (key, secret, source_label)."""
    env_path = Path.home() / ".env"
    if env_path.is_file():
        try:
            for line in env_path.read_text().splitlines():
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'").strip('"'))
        except OSError:
            pass

    pairs = (
        ("KRAKEN_KEY", "KRAKEN_SECRET"),
        ("KRAKEN_FUTURES_API_KEY", "KRAKEN_FUTURES_API_SECRET"),
        ("KRAKEN_FUTURES_KEY", "KRAKEN_FUTURES_SECRET"),
        ("KRAKEN_API_KEY", "KRAKEN_API_SECRET"),
    )
    for kn, sn in pairs:
        key = os.environ.get(kn, "").strip()
        secret = os.environ.get(sn, "").strip()
        if key and secret:
            return key, secret, f"{kn}/{sn}"
    raise RuntimeError(
        "Missing Kraken Futures API credentials. Set KRAKEN_KEY/SECRET "
        "(or KRAKEN_FUTURES_API_KEY/SECRET) in ~/.env"
    )


def _sign(secret_b64: str, postdata: str, nonce: str, url_path: str) -> str:
    sign_path = url_path.removeprefix("/derivatives")
    preimage = (postdata + nonce + sign_path).encode("utf-8")
    digest = hashlib.sha256(preimage).digest()
    mac = hmac.new(base64.b64decode(secret_b64), digest, hashlib.sha512)
    return base64.b64encode(mac.digest()).decode("utf-8")


class KrakenFuturesRest:
    """Synchronous Futures REST client with its own nonce clock."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_secret: str | None = None,
        timeout: float = 25.0,
        acquire_fn: AcquireFn | None = None,
        on_rate_limit: RateLimitHook | None = None,
    ) -> None:
        if api_key is None or api_secret is None:
            api_key, api_secret, src = load_futures_credentials()
            log.info("futures credentials from %s", src)
        self.api_key = api_key
        self.api_secret = api_secret
        self.timeout = timeout
        self._acquire_fn = acquire_fn
        self._on_rate_limit = on_rate_limit
        self._last_nonce = 0

    def _nonce(self) -> str:
        n = int(time.time() * 1000)
        if n <= self._last_nonce:
            n = self._last_nonce + 1
        self._last_nonce = n
        return str(n)

    def _acquire(self) -> None:
        if self._acquire_fn is not None:
            self._acquire_fn()

    def _request(
        self,
        method: str,
        url_path: str,
        params: dict[str, Any] | None = None,
        *,
        private: bool = False,
    ) -> dict[str, Any]:
        self._acquire()
        params = {k: v for k, v in (params or {}).items() if v is not None}
        postdata = ""
        url = FUTURES_HOST + url_path
        if method.upper() == "GET":
            if params:
                url = f"{url}?{urllib.parse.urlencode(params)}"
            # Private GET: sign with empty postData (query not in Authent for these endpoints)
            req = urllib.request.Request(url, method="GET")
        else:
            postdata = urllib.parse.urlencode(params)
            req = urllib.request.Request(url, data=postdata.encode(), method="POST")
            req.add_header("Content-Type", "application/x-www-form-urlencoded")

        req.add_header("User-Agent", UA)
        if private:
            nonce = self._nonce()
            authent = _sign(self.api_secret, postdata, nonce, url_path)
            req.add_header("APIKey", self.api_key)
            req.add_header("Nonce", nonce)
            req.add_header("Authent", authent)

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode()
        except urllib.error.HTTPError as e:
            body = e.read().decode() if e.fp else str(e)
            msg = body[:300]
            try:
                payload = json.loads(body)
                msg = str(payload.get("error") or body[:300])
            except json.JSONDecodeError as err:
                raise RuntimeError(f"Futures HTTP {e.code}: {body[:300]}") from err
            if e.code == 429 or "rate" in msg.lower() or "too many" in msg.lower():
                if self._on_rate_limit is not None:
                    self._on_rate_limit(msg, 5.0)
            raise RuntimeError(f"Futures HTTP {e.code}: {msg}") from e

        payload = json.loads(body)
        if payload.get("result") == "error":
            err = payload.get("error")
            msg = str(err)
            if "rate" in msg.lower() or "too many" in msg.lower():
                if self._on_rate_limit is not None:
                    self._on_rate_limit(msg, 5.0)
            raise RuntimeError(f"Futures API error: {err}")
        return payload

    def get_public(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._request("GET", f"/derivatives/api/v3/{path.lstrip('/')}", params)

    def get_private(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._request(
            "GET", f"/derivatives/api/v3/{path.lstrip('/')}", params, private=True
        )

    def post_private(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._request(
            "POST", f"/derivatives/api/v3/{path.lstrip('/')}", params, private=True
        )

    # --- account ---
    def accounts(self) -> dict[str, Any]:
        return self.get_private("accounts")

    def flex_margin(self) -> dict[str, float]:
        acc = (self.accounts().get("accounts") or {}).get("flex") or {}
        return {
            "available_margin": float(acc.get("availableMargin") or 0.0),
            "portfolio_value": float(acc.get("portfolioValue") or 0.0),
            "balance_value": float(acc.get("balanceValue") or 0.0),
            "collateral_value": float(acc.get("collateralValue") or 0.0),
            "pnl": float(acc.get("pnl") or 0.0),
        }

    def open_positions(self) -> list[dict[str, Any]]:
        return list(self.get_private("openpositions").get("openPositions") or [])

    def open_orders(self) -> list[dict[str, Any]]:
        return list(self.get_private("openorders").get("openOrders") or [])

    def fills(self, last_fill_time: str | None = None) -> list[dict[str, Any]]:
        params = {"lastFillTime": last_fill_time} if last_fill_time else None
        return list(self.get_private("fills", params).get("fills") or [])

    # --- orders ---
    def send_order(self, **params: Any) -> dict[str, Any]:
        return self.post_private("sendorder", params)

    def cancel_order(
        self, *, order_id: str | None = None, cli_ord_id: str | None = None
    ) -> dict[str, Any]:
        p: dict[str, Any] = {}
        if order_id:
            p["order_id"] = order_id
        if cli_ord_id:
            p["cliOrdId"] = cli_ord_id
        return self.post_private("cancelorder", p)

    def cancel_all_orders(self, symbol: str | None = None) -> dict[str, Any]:
        params = {"symbol": symbol} if symbol else {}
        return self.post_private("cancelallorders", params)

    def cancel_all_orders_after(self, timeout_s: int) -> dict[str, Any]:
        """Dead-man: cancel all open orders after ``timeout_s`` (0 disables)."""
        return self.post_private("cancelallordersafter", {"timeout": int(timeout_s)})

    # --- public helpers ---
    def instruments(self) -> list[dict[str, Any]]:
        return list(self.get_public("instruments").get("instruments") or [])

    def tickers(self) -> list[dict[str, Any]]:
        return list(self.get_public("tickers").get("tickers") or [])

    def history(self, symbol: str) -> list[dict[str, Any]]:
        return list(self.get_public("history", {"symbol": symbol}).get("history") or [])

    def instrument_meta(self, symbols: list[str]) -> dict[str, FutInstrumentMeta]:
        want = set(symbols)
        out: dict[str, FutInstrumentMeta] = {}
        for raw in self.instruments():
            sym = str(raw.get("symbol") or "")
            if sym not in want:
                continue
            levels = raw.get("retailMarginLevels") or raw.get("marginLevels") or []
            im = float(levels[0]["initialMargin"]) if levels else 0.01
            prec = raw.get("contractValueTradePrecision")
            size_decimals = int(prec) if prec is not None else 4
            out[sym] = FutInstrumentMeta(
                symbol=sym,
                tick_size=float(raw.get("tickSize") or 0.01),
                size_decimals=size_decimals,
                contract_size=float(raw.get("contractSize") or 1.0),
                initial_margin=im,
                tradeable=bool(raw.get("tradeable")),
            )
        return out


def round_fut_price(px: float, tick: float) -> float:
    if tick <= 0:
        return float(px)
    n = round(float(px) / tick)
    # avoid float drift
    decimals = max(0, min(12, len(str(tick).rstrip("0").split(".")[-1]) if "." in str(tick) else 0))
    return round(n * tick, decimals + 2)


def round_fut_size(size: float, decimals: int) -> float:
    if decimals < 0:
        return float(size)
    factor = 10**decimals
    return float(int(float(size) * factor + 1e-12)) / factor


__all__ = [
    "FutInstrumentMeta",
    "KrakenFuturesRest",
    "load_futures_credentials",
    "round_fut_price",
    "round_fut_size",
]
