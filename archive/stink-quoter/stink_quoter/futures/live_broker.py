"""Futures live broker: post-only entries, market reduce-only exits, dead-man."""

from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from stink_quoter.live.market import TickerSnap

if TYPE_CHECKING:
    from stink_quoter.futures.portfolio.router import SmartOrderRouter

from .live_engine import FutDesiredOrder, FutLivePosition, FuturesLiveEngine
from .rest import KrakenFuturesRest, round_fut_price

log = logging.getLogger("stink_quoter.futures.live_broker")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return float(default)
    try:
        return float(raw)
    except ValueError:
        return float(default)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return int(default)
    try:
        return int(raw)
    except ValueError:
        return int(default)

DEFAULT_STATE = Path(__file__).resolve().parents[2] / "logs" / "stink_futures_live_state.json"
DEFAULT_TRADES_LOG = Path(__file__).resolve().parents[2] / "logs" / "futures_trades.jsonl"
CLI_PREFIX = "skf"
MM_CLI_PREFIX = "skmm"
# Wait this many detect_fills cycles for exchange exit fee before approx_timeout.
EXIT_FEE_WAIT_CYCLES = 3
# After this many cycles without fee, probe REST /fills by order_id / cliOrdId.
EXIT_FEE_REST_AFTER = 2
# Defaults: after a WS/local fill, exchange open_positions can lag briefly.
# Never clear the local book as "stale" inside this window (LINK 2026-08-11).
DEFAULT_POS_CONFIRM_GRACE_S = 45.0
DEFAULT_STALE_CLEAR_MISS_CYCLES = 3
# After a local exit close, block re-arm until exchange is flat (or grace elapses).
DEFAULT_FLAT_CONFIRM_GRACE_S = 20.0
# After REST place, private WS open_orders can lag (or stay frozen while
# is_healthy still True). Do not treat local entries as "gone" inside this
# window — otherwise reconcile re-places and stacks clips (HYPE 2026-08-13).
DEFAULT_ENTRY_GONE_GRACE_S = 45.0
# Hard cap on PF_ resting entry limits (local + exchange); stink targets one entry.
DEFAULT_MAX_RESTING_ORDERS = 1
# After a cancel attempt, do not re-hit the same OID every poll. Private WS can
# retain ghost rows while REST cancelStatus=notFound (ZEC/XRP 2026-08-20).
DEFAULT_CANCEL_RETRY_COOLDOWN_S = 60.0


def _symbols_with_size(positions: list[dict[str, Any]]) -> set[str]:
    """PF_ symbols with non-zero exchange size."""
    out: set[str] = set()
    for p in positions:
        sym = str(p.get("symbol") or "")
        if not sym.startswith("PF_"):
            continue
        try:
            size = abs(float(p.get("size") or p.get("balance") or 0.0))
        except (TypeError, ValueError):
            continue
        if size > 1e-12:
            out.add(sym)
    return out


def _pair_match_tokens(pair: str) -> set[str]:
    p = str(pair or "").upper()
    toks = {p, p.lower()}
    if p.startswith("PF_"):
        core = p[3:]
        toks.add(core)
        toks.add(core.lower())
        if core.endswith("USD"):
            base = core[:-3]
            toks.add(base)
            toks.add(base.lower())
            if base == "XBT":
                toks.update({"BTC", "btc", "xbt"})
    return {t for t in toks if t}


def funding_usd_from_account_log(
    logs: list[dict[str, Any]],
    pair: str,
    *,
    t0: float,
    t1: float,
) -> float:
    """Sum realized_funding for ``pair`` in ``[t0, t1]`` from account_log rows."""
    tokens = _pair_match_tokens(pair)
    if not tokens:
        return 0.0
    total = 0.0
    for e in logs:
        try:
            fund = float(e.get("realized_funding") or 0.0)
        except (TypeError, ValueError):
            continue
        if fund == 0.0:
            info = str(e.get("info") or "").lower()
            if "funding" not in info:
                continue
        asset = str(e.get("asset") or "")
        sym = str(e.get("symbol") or e.get("contract") or "")
        if asset.upper() not in tokens and asset.lower() not in tokens:
            if sym.upper() not in tokens and sym.lower() not in tokens:
                continue
        ts = float(e.get("ts") or 0.0)
        if ts <= 0:
            continue
        if t0 - 1.0 <= ts <= t1 + 1.0:
            total += fund
    return float(total)


@dataclass
class ManagedFutOrder:
    order_id: str
    cli_ord_id: str
    pair: str
    side: str
    price: float
    size: float
    filled: float = 0.0
    arm_ts: float = 0.0
    mid_at_arm: float = float("nan")
    depth: float = 0.0


@dataclass
class BrokerState:
    open_entries: dict[str, ManagedFutOrder] = field(default_factory=dict)  # order_id
    kill_latched: bool = False
    day_key: str = ""
    day_pnl: float = 0.0
    realized_pnl: float = 0.0
    fills_cursor: int = 0


class FuturesLiveBroker:
    def __init__(
        self,
        client: KrakenFuturesRest,
        engine: FuturesLiveEngine,
        *,
        state_path: Path | None = None,
        trades_log: Path | None = None,
        dry_run: bool = False,
        deadman_s: int = 90,
        price_replace_bps: float = 12.0,
        router: SmartOrderRouter | None = None,
    ) -> None:
        self.client = client
        self.engine = engine
        self._router = router
        self.state_path = Path(state_path or DEFAULT_STATE)
        self.trades_log = Path(trades_log or DEFAULT_TRADES_LOG)
        self.dry_run = dry_run
        self.deadman_s = int(deadman_s)
        self.price_replace_bps = float(price_replace_bps)
        self.state = BrokerState()
        self._desired_meta: dict[str, FutDesiredOrder] = {}
        self._pending_exits: dict[str, FutLivePosition] = {}  # order_id / cli → pos
        self._last_ws_connect_count: int = -1
        self._startup_drain_done: bool = False
        # When private WS is unhealthy, throttle REST open_orders/positions polls.
        self.book_sync_min_s = max(0.0, _env_float("STINK_FUTURES_BOOK_SYNC_MIN_S", 10.0))
        self._last_book_sync_mono = 0.0
        self._cached_orders: list[dict[str, Any]] = []
        self._cached_positions: list[dict[str, Any]] = []
        # Position reconcile race guards (see detect_fills / reconcile_entries).
        self.pos_confirm_grace_s = max(
            1.0, _env_float("STINK_FUTURES_POS_CONFIRM_GRACE_S", DEFAULT_POS_CONFIRM_GRACE_S)
        )
        self.stale_clear_miss_cycles = max(
            1, int(_env_float("STINK_FUTURES_STALE_CLEAR_MISSES", DEFAULT_STALE_CLEAR_MISS_CYCLES))
        )
        self.flat_confirm_grace_s = max(
            1.0, _env_float("STINK_FUTURES_FLAT_CONFIRM_GRACE_S", DEFAULT_FLAT_CONFIRM_GRACE_S)
        )
        self.entry_gone_grace_s = max(
            1.0, _env_float("STINK_FUTURES_ENTRY_GONE_GRACE_S", DEFAULT_ENTRY_GONE_GRACE_S)
        )
        self.max_resting_orders = max(
            1,
            _env_int("STINK_FUTURES_MAX_RESTING_ORDERS", DEFAULT_MAX_RESTING_ORDERS),
        )
        self.exit_mkt_fallback_s = max(
            1.0, _env_float("STINK_FUTURES_EXIT_MKT_FALLBACK_S", 120.0)
        )
        self.exit_sl_mkt_s = max(0.0, _env_float("STINK_FUTURES_EXIT_SL_MKT_S", 3.0))
        self.exit_requote_bps = max(0.0, _env_float("STINK_FUTURES_EXIT_REQUOTE_BPS", 5.0))
        self.cancel_retry_cooldown_s = max(
            1.0,
            _env_float(
                "STINK_FUTURES_CANCEL_RETRY_COOLDOWN_S", DEFAULT_CANCEL_RETRY_COOLDOWN_S
            ),
        )
        self._exchange_pos_syms: set[str] = set()
        self._exchange_order_pairs: set[str] = set()
        self._missed_exchange_counts: dict[str, int] = {}
        self._awaiting_flat_confirm: dict[str, float] = {}  # pair -> close wall ts
        # OIDs where REST cancel returned notFound while WS still lists them.
        self._ws_ghost_oids: set[str] = set()
        # Last cancel attempt (monotonic) per OID — throttle orphan/stale spam.
        self._cancel_attempt_mono: dict[str, float] = {}
        self._load_state()

    def _load_state(self) -> None:
        if not self.state_path.is_file():
            return
        try:
            raw = json.loads(self.state_path.read_text())
        except (OSError, json.JSONDecodeError):
            return
        self.state.day_key = str(raw.get("day_key") or "")
        self.state.day_pnl = float(raw.get("day_pnl") or 0.0)
        self.state.realized_pnl = float(raw.get("realized_pnl") or 0.0)
        self.state.fills_cursor = int(raw.get("fills_cursor") or 0)
        self.engine.state.day_key = self.state.day_key
        self.engine.state.day_pnl = self.state.day_pnl
        self.engine.state.realized_pnl = self.state.realized_pnl
        for pair, ts in (raw.get("last_exit_ts") or {}).items():
            try:
                self.engine.state.last_exit_ts[str(pair)] = float(ts)
            except (TypeError, ValueError):
                pass
        for pair, ts in (raw.get("last_trail_exit_ts") or {}).items():
            try:
                self.engine.state.last_trail_exit_ts[str(pair)] = float(ts)
            except (TypeError, ValueError):
                pass
        self.engine.state.last_exit_pair = str(raw.get("last_exit_pair") or "")
        for pair, side in (raw.get("last_exit_side") or {}).items():
            try:
                self.engine.state.last_exit_side[str(pair)] = str(side)
            except (TypeError, ValueError):
                pass
        for pair, reason in (raw.get("last_exit_reason") or {}).items():
            try:
                self.engine.state.last_exit_reason[str(pair)] = str(reason)
            except (TypeError, ValueError):
                pass
        # Legacy: trail clock without reason → treat as trail for same-side gate.
        for pair, ts in list(self.engine.state.last_trail_exit_ts.items()):
            if pair not in self.engine.state.last_exit_reason:
                self.engine.state.last_exit_reason[pair] = "trail"
            if pair not in self.engine.state.last_exit_ts:
                self.engine.state.last_exit_ts[pair] = float(ts)
        for pair, ts in (raw.get("awaiting_flat_confirm") or {}).items():
            try:
                self._awaiting_flat_confirm[str(pair)] = float(ts)
            except (TypeError, ValueError):
                pass
        for row in raw.get("open_positions") or []:
            if self.engine.open_position_for(row["pair"]):
                continue
            self.engine.register_fill(
                row["pair"],
                side=row.get("side", "long"),
                fill_px=float(row["fill_px"]),
                size=float(row["size"]),
                depth=float(row.get("depth") or 0.02),
                now=float(row.get("fill_ts") or time.time()),
                entry_order_id=str(row.get("entry_order_id") or ""),
                ref=float(row["ref"]) if row.get("ref") is not None else None,
                entry_fee=float(row["entry_fee"]) if row.get("entry_fee") is not None else None,
                entry_fill_type=str(row.get("entry_fill_type") or ""),
                entry_cli_ord_id=str(row.get("entry_cli_ord_id") or ""),
                arm_ts=float(row["arm_ts"]) if row.get("arm_ts") else None,
                limit_px=float(row["limit_px"]) if row.get("limit_px") is not None else None,
                mid_at_arm=(
                    float(row["mid_at_arm"]) if row.get("mid_at_arm") is not None else None
                ),
                depth_at_arm=(
                    float(row["depth_at_arm"])
                    if row.get("depth_at_arm") is not None
                    else None
                ),
                rv_ratio=float(row["rv_ratio"]) if row.get("rv_ratio") is not None else None,
                entry_fee_bps_assumed=(
                    float(row["entry_fee_bps_assumed"])
                    if row.get("entry_fee_bps_assumed") is not None
                    else None
                ),
                expected_exit_fee_bps=(
                    float(row["expected_exit_fee_bps"])
                    if row.get("expected_exit_fee_bps") is not None
                    else None
                ),
            )
            pos = self.engine.open_position_for(row["pair"])
            if pos and row.get("stop_loss_frac") is not None:
                try:
                    sl = float(row["stop_loss_frac"])
                    pos.stop_loss_frac = None if sl <= 0 else sl
                except (TypeError, ValueError):
                    pass
            elif pos and "stop_loss_frac" in row and row.get("stop_loss_frac") is None:
                pos.stop_loss_frac = None
            if pos and row.get("exit_trail_activate_bps") is not None:
                try:
                    pos.exit_trail_activate_bps = float(row["exit_trail_activate_bps"])
                except (TypeError, ValueError):
                    pass
            if pos and row.get("exit_trail_bps") is not None:
                try:
                    pos.exit_trail_bps = float(row["exit_trail_bps"])
                except (TypeError, ValueError):
                    pass
            if pos and row.get("exit_ts"):
                pos.exit_ts = float(row["exit_ts"])
            if pos and row.get("trail_arm_eligible_ts") is not None:
                try:
                    pos.trail_arm_eligible_ts = float(row["trail_arm_eligible_ts"])
                except (TypeError, ValueError):
                    pass
            if pos:
                if row.get("exit_arm_ts"):
                    pos.exit_arm_ts = float(row["exit_arm_ts"])
                if row.get("exit_mid_at_arm") is not None:
                    try:
                        pos.exit_mid_at_arm = float(row["exit_mid_at_arm"])
                    except (TypeError, ValueError):
                        pass
                for fld in (
                    "exit_maker_oid",
                    "exit_maker_cli",
                    "exit_maker_deadline",
                    "exit_maker_limit_px",
                    "exit_maker_mid_at_place",
                    "exit_force_market",
                ):
                    if fld in row and row.get(fld) is not None:
                        val = row[fld]
                        if fld == "exit_force_market":
                            setattr(pos, fld, bool(val))
                        elif fld in ("exit_maker_oid", "exit_maker_cli"):
                            setattr(pos, fld, str(val or ""))
                        else:
                            try:
                                setattr(pos, fld, float(val))
                            except (TypeError, ValueError):
                                pass

    def persist(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 2,
            "updated_ts": time.time(),
            "day_key": self.engine.state.day_key,
            "day_pnl": self.engine.state.day_pnl,
            "realized_pnl": self.engine.state.realized_pnl,
            "fills_cursor": self.state.fills_cursor,
            "mode": self.engine.mode,
            "dry_run": self.dry_run,
            "last_exit_ts": dict(self.engine.state.last_exit_ts),
            "last_trail_exit_ts": dict(self.engine.state.last_trail_exit_ts),
            "last_exit_pair": self.engine.state.last_exit_pair,
            "last_exit_side": dict(self.engine.state.last_exit_side),
            "last_exit_reason": dict(self.engine.state.last_exit_reason),
            "awaiting_flat_confirm": dict(self._awaiting_flat_confirm),
            "open_positions": [
                {
                    "pair": p.pair,
                    "side": p.side,
                    "fill_px": p.fill_px,
                    "size": p.size,
                    "depth": p.depth,
                    "fill_ts": p.fill_ts,
                    "exit_ts": p.exit_ts,
                    "entry_order_id": p.entry_order_id,
                    "entry_fee": p.entry_fee,
                    "entry_fill_type": p.entry_fill_type,
                    "entry_fee_bps_assumed": p.entry_fee_bps_assumed,
                    "expected_exit_fee_bps": p.expected_exit_fee_bps,
                    "entry_cli_ord_id": p.entry_cli_ord_id,
                    "ref": (p.exit_book.ref_high_at_fill if p.exit_book else None),
                    "arm_ts": p.arm_ts if p.arm_ts > 0 else None,
                    "limit_px": p.limit_px if math.isfinite(p.limit_px) else None,
                    "mid_at_arm": p.mid_at_arm if math.isfinite(p.mid_at_arm) else None,
                    "depth_at_arm": (
                        p.depth_at_arm if math.isfinite(p.depth_at_arm) else None
                    ),
                    "exit_arm_ts": p.exit_arm_ts if p.exit_arm_ts > 0 else None,
                    "exit_mid_at_arm": (
                        p.exit_mid_at_arm if math.isfinite(p.exit_mid_at_arm) else None
                    ),
                    "stop_loss_frac": p.stop_loss_frac,
                    "exit_trail_activate_bps": p.exit_trail_activate_bps,
                    "exit_trail_bps": p.exit_trail_bps,
                    "trail_arm_eligible_ts": p.trail_arm_eligible_ts,
                    "exit_maker_oid": p.exit_maker_oid or None,
                    "exit_maker_cli": p.exit_maker_cli or None,
                    "exit_maker_deadline": p.exit_maker_deadline if p.exit_maker_deadline > 0 else None,
                    "exit_maker_limit_px": (
                        p.exit_maker_limit_px if math.isfinite(p.exit_maker_limit_px) else None
                    ),
                    "exit_maker_mid_at_place": (
                        p.exit_maker_mid_at_place
                        if math.isfinite(p.exit_maker_mid_at_place)
                        else None
                    ),
                    "exit_force_market": p.exit_force_market or None,
                }
                for p in self.engine.state.open_positions
            ],
            "open_entries": [asdict(o) for o in self.state.open_entries.values()],
        }
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(self.state_path)

    def _append_trade(self, row: dict[str, Any]) -> None:
        if not row:
            return
        try:
            from stink_quoter.futures.clickhouse import enrich_trade_row, emit_trade

            row = enrich_trade_row(row)
        except Exception:
            log.exception("trade enrich failed (continuing with raw row)")
        try:
            self.trades_log.parent.mkdir(parents=True, exist_ok=True)
            with self.trades_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
        except OSError:
            log.exception("failed to append futures trade log")
        # Best-effort ClickHouse; never block / fail the trading path.
        try:
            from stink_quoter.futures.clickhouse import emit_trade

            emit_trade(row)
        except Exception:
            log.exception("clickhouse emit failed (ignored)")

    def renew_deadman(self) -> None:
        if self.dry_run:
            return
        try:
            self.client.cancel_all_orders_after(self.deadman_s)
        except Exception:
            log.exception("deadman renew failed")

    def cancel_all(self) -> None:
        if self.dry_run:
            log.info("dry_run cancel_all (noop)")
            return
        try:
            if self._router is not None:
                r = self._router.cancel_all()
            else:
                r = self.client.cancel_all_orders()
            log.info("cancel_all: %s", r.get("cancelStatus", r.get("result")))
        except Exception:
            log.exception("cancel_all failed")
        try:
            self.client.cancel_all_orders_after(0)
        except Exception:
            pass
        self.state.open_entries.clear()

    def kill(self) -> None:
        self.state.kill_latched = True
        self.cancel_all()
        self.persist()

    def _cli_id(self) -> str:
        # Kraken futures cliOrdId: max 16 alphanumeric typically
        return f"{CLI_PREFIX}{int(time.time() * 1000) % 10_000_000_000:010d}"[:16]

    def _fee_from_fill(self, fill: dict[str, Any]) -> float | None:
        fee = fill.get("fee_paid")
        if fee is None:
            return None
        try:
            return float(fee)
        except (TypeError, ValueError):
            return None

    def _match_entry(self, fill: dict[str, Any]) -> ManagedFutOrder | None:
        oid = str(fill.get("order_id") or "")
        cli = str(fill.get("cliOrdId") or fill.get("cli_ord_id") or "")
        if oid and oid in self.state.open_entries:
            return self.state.open_entries[oid]
        if cli:
            for mo in self.state.open_entries.values():
                if mo.cli_ord_id and mo.cli_ord_id == cli:
                    return mo
        return None

    def _match_pending_exit(self, fill: dict[str, Any]) -> FutLivePosition | None:
        oid = str(fill.get("order_id") or "")
        cli = str(fill.get("cliOrdId") or fill.get("cli_ord_id") or "")
        if oid and oid in self._pending_exits:
            return self._pending_exits[oid]
        if cli and cli in self._pending_exits:
            return self._pending_exits[cli]
        return None

    def _clear_pending_exit(self, pos: FutLivePosition) -> None:
        for key in list(self._pending_exits):
            if self._pending_exits.get(key) is pos:
                self._pending_exits.pop(key, None)

    def _refresh_exchange_pos_syms(self, positions: list[dict[str, Any]]) -> set[str]:
        """Update cached exchange occupancy from a positions snapshot."""
        syms = _symbols_with_size(positions)
        self._exchange_pos_syms = syms
        # Flat confirmed → drop re-arm block for those pairs.
        for pair in list(self._awaiting_flat_confirm):
            if pair not in syms:
                self._awaiting_flat_confirm.pop(pair, None)
        return syms

    def _prune_flat_confirm(self, *, now: float | None = None) -> None:
        now = float(now if now is not None else time.time())
        grace = float(self.flat_confirm_grace_s)
        for pair, ts in list(self._awaiting_flat_confirm.items()):
            if pair not in self._exchange_pos_syms and (now - float(ts)) >= grace:
                self._awaiting_flat_confirm.pop(pair, None)
            elif (now - float(ts)) >= grace and pair in self._exchange_pos_syms:
                # Still on exchange past grace — keep blocking (real inventory).
                pass

    @staticmethod
    def _order_cli(o: dict[str, Any]) -> str:
        return str(o.get("cliOrdId") or o.get("cli_ord_id") or "")

    @staticmethod
    def _cancel_status(resp: Any) -> str:
        """Normalize Kraken/gateway cancelStatus.status (e.g. notFound)."""
        if not isinstance(resp, dict):
            return ""
        cs = resp.get("cancelStatus")
        if isinstance(cs, dict):
            return str(cs.get("status") or "")
        if isinstance(cs, str):
            return cs
        return str(resp.get("status") or "")

    def _cancel_suppressed(self, order_id: str, *, now: float | None = None) -> bool:
        """True when we already cancelled / got notFound recently for this OID."""
        oid = str(order_id or "")
        if not oid:
            return False
        if oid in self._ws_ghost_oids:
            return True
        ts = self._cancel_attempt_mono.get(oid)
        if ts is None:
            return False
        now_m = float(now if now is not None else time.monotonic())
        return (now_m - float(ts)) < float(self.cancel_retry_cooldown_s)

    def _note_cancel_attempt(self, order_id: str, *, status: str = "") -> None:
        oid = str(order_id or "")
        if not oid:
            return
        self._cancel_attempt_mono[oid] = time.monotonic()
        st = str(status or "").lower()
        if st in ("notfound", "noorderstocancel"):
            self._ws_ghost_oids.add(oid)

    def _filter_ws_ghost_orders(self, orders: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self._ws_ghost_oids:
            return orders
        out: list[dict[str, Any]] = []
        for o in orders:
            oid = str(o.get("order_id") or o.get("orderId") or "")
            if oid and oid in self._ws_ghost_oids:
                continue
            out.append(o)
        return out

    def _is_mm_exchange_order(self, o: dict[str, Any]) -> bool:
        return self._order_cli(o).startswith(MM_CLI_PREFIX)

    def _is_stink_exchange_order(self, o: dict[str, Any]) -> bool:
        """True for stink-owned rows (local book, skf cli, or untagged legacy)."""
        oid = str(o.get("order_id") or o.get("orderId") or "")
        if oid and oid in self.state.open_entries:
            return True
        if self._is_mm_exchange_order(o):
            return False
        # Untracked limits on pairs we already hold are MM quotes or stale book
        # rows — stink does not rest entry while inventory is occupied.
        sym = str(o.get("symbol") or o.get("instrument") or "")
        if sym and self.engine.open_position_for(sym):
            return False
        return True

    def _drop_cached_order(self, order_id: str) -> None:
        self._cached_orders = [
            o
            for o in self._cached_orders
            if str(o.get("order_id") or o.get("orderId") or "") != order_id
        ]
        self._refresh_exchange_order_pairs(self._cached_orders)

    def _refresh_exchange_order_pairs(self, orders: list[dict[str, Any]]) -> set[str]:
        """Track PF_ symbols with resting stink exchange orders (blocks re-arm stack)."""
        pairs: set[str] = set()
        for o in orders:
            if not self._is_stink_exchange_order(o):
                continue
            sym = str(o.get("symbol") or o.get("instrument") or "")
            if sym.startswith("PF_"):
                pairs.add(sym)
        self._exchange_order_pairs = pairs
        return pairs

    def _wrong_pair_stink_resting(self, target_pair: str | None) -> bool:
        """Untracked stink orders on pairs other than the current signal winner."""
        if not target_pair:
            return False
        tracked = set(self.state.open_entries)
        for o in self._cached_orders:
            if not self._is_stink_exchange_order(o):
                continue
            sym = str(o.get("symbol") or o.get("instrument") or "")
            if not sym.startswith("PF_") or sym == target_pair:
                continue
            oid = str(o.get("order_id") or o.get("orderId") or "")
            if oid and oid not in tracked:
                return True
        return False

    def _resting_entries(self) -> list[dict[str, Any]]:
        """Stink resting rows: local open_entries plus untracked exchange snapshot."""
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for mo in self.state.open_entries.values():
            if mo.order_id in seen:
                continue
            rows.append({"order_id": mo.order_id, "symbol": mo.pair})
            seen.add(mo.order_id)
        for o in self._cached_orders:
            if not self._is_stink_exchange_order(o):
                continue
            sym = str(o.get("symbol") or o.get("instrument") or "")
            if not sym.startswith("PF_"):
                continue
            oid = str(o.get("order_id") or o.get("orderId") or "")
            if not oid or oid in seen:
                continue
            rows.append(o)
            seen.add(oid)
        return rows

    def _inventory_slot_pairs(self, *, exclude_tracked_entry_pairs: bool = False) -> set[str]:
        """Conservative union of local + exchange + pending-confirm occupancy."""
        self._prune_flat_confirm()
        local = {p.pair for p in self.engine.state.open_positions}
        ex = set(self._exchange_pos_syms)
        # Pairs we closed locally but exchange may still show size.
        flat_block = {
            pair
            for pair, ts in self._awaiting_flat_confirm.items()
            if pair in ex or (time.time() - float(ts)) < float(self.flat_confirm_grace_s)
        }
        # Resting entry orders on exchange (even if local open_entries drifted).
        oo = set(self._exchange_order_pairs)
        if exclude_tracked_entry_pairs:
            tracked = {mo.pair for mo in self.state.open_entries.values()}
            oo -= tracked
        return local | ex | flat_block | oo

    def _inventory_full(self, *, exclude_tracked_entry_pairs: bool = False) -> bool:
        max_pos = max(1, int(self.engine.params.max_positions))
        return (
            len(
                self._inventory_slot_pairs(
                    exclude_tracked_entry_pairs=exclude_tracked_entry_pairs
                )
            )
            >= max_pos
        )

    def _attach_funding(self, pos: FutLivePosition, *, now: float | None = None) -> None:
        fn = getattr(self.client, "account_log_since", None)
        if not callable(fn):
            return
        try:
            payload = fn(0) or {}
        except Exception:
            log.exception("account_log_since failed")
            return
        logs = list(payload.get("logs") or [])
        if not logs:
            return
        t1 = float(now if now is not None else time.time())
        fund = funding_usd_from_account_log(logs, pos.pair, t0=float(pos.fill_ts), t1=t1)
        if fund != 0.0:
            pos.funding_usd = float(fund)
            log.info("funding attach pair=%s funding_usd=%.8g", pos.pair, fund)

    def _close_pending_exit(
        self,
        pos: FutLivePosition,
        *,
        px: float,
        reason: str,
        exit_order_id: str = "",
        exit_fee: float | None = None,
        exit_fill_type: str = "",
        exit_cli_ord_id: str = "",
        fee_source: str | None = None,
    ) -> dict[str, Any]:
        self._attach_funding(pos)
        trade = self.engine.close_position(
            pos,
            px,
            reason,
            exit_order_id=exit_order_id or pos.exit_order_id,
            exit_fee=exit_fee if exit_fee is not None else pos.exit_fee,
            exit_fill_type=exit_fill_type or pos.exit_fill_type,
            exit_cli_ord_id=exit_cli_ord_id or pos.exit_cli_ord_id,
            fee_source=fee_source,
        )
        self._append_trade(trade)
        self._clear_pending_exit(pos)
        # Block immediate re-arm until exchange confirms flat (or grace elapses).
        self._awaiting_flat_confirm[pos.pair] = time.time()
        return trade

    def _rest_fill_for_exit(self, pos: FutLivePosition) -> dict[str, Any] | None:
        fills_fn = getattr(self.client, "fills", None)
        if not callable(fills_fn):
            return None
        oid = str(pos.exit_order_id or "")
        cli = str(pos.exit_cli_ord_id or "")
        try:
            rows = list(fills_fn() or [])
        except Exception:
            log.exception("REST /fills lookup failed oid=%s", oid or "-")
            return None
        for row in rows:
            if not isinstance(row, dict):
                continue
            row_oid = str(row.get("order_id") or row.get("orderId") or "")
            row_cli = str(row.get("cliOrdId") or row.get("cli_ord_id") or "")
            if oid and row_oid == oid:
                return row
            if cli and row_cli == cli:
                return row
        return None

    def _apply_rest_fill_to_pending(self, pos: FutLivePosition, row: dict[str, Any]) -> None:
        px = float(row.get("price") or 0.0)
        if px > 0:
            pos.pending_exit_px = px
        fee = self._fee_from_fill(row)
        if fee is None:
            raw = row.get("fee")
            if raw is not None:
                try:
                    fee = float(raw)
                except (TypeError, ValueError):
                    fee = None
        if fee is not None:
            pos.exit_fee = fee
        ft = str(row.get("fill_type") or row.get("fillType") or "")
        if ft:
            pos.exit_fill_type = ft

    def _unique_pending_exits(self) -> list[FutLivePosition]:
        seen: set[int] = set()
        out: list[FutLivePosition] = []
        for pos in self._pending_exits.values():
            i = id(pos)
            if i in seen:
                continue
            seen.add(i)
            out.append(pos)
        return out

    def _resolve_pending_exits(self) -> int:
        """REST lookup after a few cycles; approx_timeout if fee still missing."""
        closed = 0
        for pos in self._unique_pending_exits():
            if not pos.open:
                self._clear_pending_exit(pos)
                continue
            pos.exit_resolve_cycles += 1
            if pos.exit_fee is None and pos.exit_resolve_cycles >= EXIT_FEE_REST_AFTER:
                row = self._rest_fill_for_exit(pos)
                if row is not None:
                    self._apply_rest_fill_to_pending(pos, row)
                    log.info(
                        "EXIT_FEE REST oid=%s pair=%s fee=%s cycles=%d",
                        pos.exit_order_id or "-",
                        pos.pair,
                        f"{pos.exit_fee:.8g}" if pos.exit_fee is not None else "-",
                        pos.exit_resolve_cycles,
                    )
            if pos.exit_fee is not None:
                px = (
                    pos.pending_exit_px
                    if math.isfinite(pos.pending_exit_px) and pos.pending_exit_px > 0
                    else pos.fill_px
                )
                self._close_pending_exit(
                    pos,
                    px=px,
                    reason=pos.pending_exit_reason or "exit",
                    fee_source=None,
                )
                closed += 1
                continue
            if pos.exit_resolve_cycles >= EXIT_FEE_WAIT_CYCLES:
                px = (
                    pos.pending_exit_px
                    if math.isfinite(pos.pending_exit_px) and pos.pending_exit_px > 0
                    else pos.fill_px
                )
                log.warning(
                    "EXIT_FEE approx_timeout oid=%s pair=%s cycles=%d px=%.6g",
                    pos.exit_order_id or "-",
                    pos.pair,
                    pos.exit_resolve_cycles,
                    px,
                )
                self._close_pending_exit(
                    pos,
                    px=px,
                    reason=pos.pending_exit_reason or "exit",
                    fee_source="approx_timeout",
                )
                closed += 1
        return closed

    def _maybe_oneshot_reconnect_drain(self) -> None:
        """One-shot drain on startup and whenever private WS connect_count advances."""
        force = not self._startup_drain_done
        st_fn = getattr(self.client, "private_ws_status", None)
        if callable(st_fn):
            try:
                st = st_fn() or {}
                cc = int(st.get("connect_count") or 0)
                if cc and cc != self._last_ws_connect_count:
                    if self._last_ws_connect_count >= 0:
                        force = True
                        log.info(
                            "private WS reconnect connect_count=%s→%s — one-shot drain",
                            self._last_ws_connect_count,
                            cc,
                        )
                        # Fresh snapshot may resurrect or clear ghosts — reset suppress.
                        self._ws_ghost_oids.clear()
                        self._cancel_attempt_mono.clear()
                    self._last_ws_connect_count = cc
            except Exception:
                log.exception("private_ws_status check failed")
        if force and not self._startup_drain_done:
            log.info("broker startup — one-shot fills drain")
        self._startup_drain_done = True
        if force:
            self._drain_ws_fills()

    def _drain_ws_fills(self) -> int:
        fills_fn = getattr(self.client, "fills_since", None)
        if not callable(fills_fn):
            return 0
        try:
            payload = fills_fn(self.state.fills_cursor) or {}
        except Exception:
            log.exception("fills_since drain failed")
            return 0
        fills = list(payload.get("fills") or [])
        new_cur = int(payload.get("cursor") or self.state.fills_cursor)
        applied = 0
        for fill in fills:
            oid = str(fill.get("order_id") or "")
            cli = str(fill.get("cliOrdId") or fill.get("cli_ord_id") or "")
            px = float(fill.get("price") or 0.0)
            qty = float(fill.get("qty") or fill.get("size") or 0.0)
            fee = self._fee_from_fill(fill)
            fill_type = str(fill.get("fill_type") or "")
            side = str(fill.get("side") or "").lower()

            pending = self._match_pending_exit(fill)
            if pending is not None and pending.open:
                if px > 0:
                    pending.pending_exit_px = px
                if fill_type:
                    pending.exit_fill_type = fill_type
                if oid:
                    pending.exit_order_id = oid or pending.exit_order_id
                if cli:
                    pending.exit_cli_ord_id = cli or pending.exit_cli_ord_id
                if fee is None:
                    # Keep pending until exchange fee arrives or resolve timeout.
                    log.info(
                        "EXIT_FILL pending fee oid=%s pair=%s px=%.6g fill_type=%s",
                        oid or "-",
                        pending.pair,
                        px,
                        fill_type or "-",
                    )
                    continue
                pending.exit_fee = fee
                reason = pending.pending_exit_reason or "exit"
                self._close_pending_exit(
                    pending,
                    px=px if px > 0 else pending.fill_px,
                    reason=reason,
                    exit_order_id=oid or pending.exit_order_id,
                    exit_fee=fee,
                    exit_fill_type=fill_type,
                    exit_cli_ord_id=cli,
                )
                applied += 1
                log.info(
                    "EXIT_FILL oid=%s pair=%s px=%.6g fee=%s fill_type=%s",
                    oid or "-",
                    pending.pair,
                    px,
                    f"{fee:.8g}",
                    fill_type or pending.exit_fill_type or "-",
                )
                continue

            mo = self._match_entry(fill)
            if mo is None:
                continue
            if self.engine.open_position_for(mo.pair):
                self.state.open_entries.pop(mo.order_id, None)
                continue
            meta = self._desired_meta.get(mo.pair)
            size = qty if qty > 0 else mo.size
            fill_px = px if px > 0 else mo.price
            pos_side = "long" if (side.startswith("b") or mo.side == "buy") else "short"
            block = self.engine.entry_rearm_block_reason(
                mo.pair, side=pos_side, now=time.time()
            )
            if block:
                log.info(
                    "skip entry fill oid=%s pair=%s reason=%s",
                    mo.order_id,
                    mo.pair,
                    block,
                )
                self.state.open_entries.pop(mo.order_id, None)
                continue
            depth = mo.depth if mo.depth > 0 else (meta.depth if meta else 0.02)
            self.engine.register_fill(
                mo.pair,
                side=pos_side,
                fill_px=fill_px,
                size=size,
                depth=depth,
                entry_order_id=mo.order_id,
                ref=meta.ref if meta else None,
                entry_fee=fee,
                entry_fill_type=fill_type,
                entry_cli_ord_id=mo.cli_ord_id or cli,
                arm_ts=mo.arm_ts if mo.arm_ts > 0 else None,
                limit_px=mo.price if mo.price > 0 else None,
                mid_at_arm=mo.mid_at_arm if math.isfinite(mo.mid_at_arm) else (
                    meta.mid if meta and math.isfinite(meta.mid) else None
                ),
                depth_at_arm=depth,
            )
            self.state.open_entries.pop(mo.order_id, None)
            applied += 1
            log.info(
                "ENTRY_FILL oid=%s pair=%s px=%.6g size=%.8g fee=%s type=%s",
                mo.order_id,
                mo.pair,
                fill_px,
                size,
                f"{fee:.8g}" if fee is not None else "-",
                fill_type or "-",
            )
        self.state.fills_cursor = max(self.state.fills_cursor, new_cur)
        return applied

    def _private_ws_healthy(self) -> bool:
        """True when gateway private WS can serve open_orders without REST."""
        fn = getattr(self.client, "private_ws_status", None)
        if not callable(fn):
            return False
        try:
            st = fn() or {}
            return bool(st.get("healthy"))
        except Exception:
            return False

    def _poll_exchange_book(
        self,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Fetch open orders + positions; gate REST when private WS is down."""
        ws_ok = self._private_ws_healthy()
        now = time.monotonic()
        min_s = float(self.book_sync_min_s)
        if (
            not ws_ok
            and min_s > 0
            and self._last_book_sync_mono > 0
            and (now - self._last_book_sync_mono) < min_s
        ):
            return self._cached_orders, self._cached_positions
        try:
            orders = list(self.client.open_orders() or [])
            positions = list(self.client.open_positions() or [])
        except Exception:
            log.exception("detect_fills poll failed")
            return self._cached_orders, self._cached_positions
        orders = self._filter_ws_ghost_orders(orders)
        self._cached_orders = orders
        self._cached_positions = positions
        self._last_book_sync_mono = now
        return orders, positions

    def detect_fills(self) -> None:
        """Reconcile WS fills first, then open orders + positions as safety net."""
        if self.dry_run:
            return
        self._maybe_oneshot_reconnect_drain()
        self._drain_ws_fills()
        self._resolve_pending_exits()
        orders, positions = self._poll_exchange_book()
        self._refresh_exchange_order_pairs(orders)

        live_ids = {str(o.get("order_id") or o.get("orderId")) for o in orders}
        now_wall = time.time()
        for oid in list(self.state.open_entries):
            if oid not in live_ids:
                mo = self.state.open_entries[oid]
                # Fresh REST place may not yet appear on a stale/frozen WS book.
                age = now_wall - float(mo.arm_ts) if mo.arm_ts > 0 else float("inf")
                if age < float(self.entry_gone_grace_s):
                    log.info(
                        "holding local entry oid=%s pair=%s pending book confirm age=%.1fs",
                        oid,
                        mo.pair,
                        age,
                    )
                    continue
                # May have filled or cancelled — check positions
                mo = self.state.open_entries.pop(oid)
                matched = None
                for p in positions:
                    if str(p.get("symbol")) == mo.pair:
                        matched = p
                        break
                if matched and not self.engine.open_position_for(mo.pair):
                    side = str(matched.get("side") or "").lower()
                    pos_side = (
                        "long"
                        if side.startswith("l") or mo.side == "buy"
                        else "short"
                    )
                    block = self.engine.entry_rearm_block_reason(
                        mo.pair, side=pos_side, now=now_wall
                    )
                    if block:
                        log.info(
                            "skip entry reconcile oid=%s pair=%s reason=%s",
                            oid,
                            mo.pair,
                            block,
                        )
                        continue
                    size = abs(float(matched.get("size") or matched.get("balance") or mo.size))
                    px = float(matched.get("price") or matched.get("entryPrice") or mo.price)
                    meta = self._desired_meta.get(mo.pair)
                    depth = mo.depth if mo.depth > 0 else (meta.depth if meta else 0.02)
                    self.engine.register_fill(
                        mo.pair,
                        side=pos_side,
                        fill_px=px,
                        size=size,
                        depth=depth,
                        entry_order_id=oid,
                        ref=meta.ref if meta else None,
                        entry_cli_ord_id=mo.cli_ord_id,
                        arm_ts=mo.arm_ts if mo.arm_ts > 0 else None,
                        limit_px=mo.price if mo.price > 0 else None,
                        mid_at_arm=mo.mid_at_arm if math.isfinite(mo.mid_at_arm) else (
                            meta.mid if meta and math.isfinite(meta.mid) else None
                        ),
                        depth_at_arm=depth,
                    )
                elif not matched:
                    log.info("entry gone without position oid=%s pair=%s (cancelled?)", oid, mo.pair)

        # Sync engine from exchange if we missed local fill tracking
        live_syms = self._refresh_exchange_pos_syms(positions)
        for p in positions:
            sym = str(p.get("symbol") or "")
            if not sym.startswith("PF_"):
                continue
            if self.engine.open_position_for(sym):
                self._missed_exchange_counts.pop(sym, None)
                continue
            side = str(p.get("side") or "").lower()
            size = abs(float(p.get("size") or p.get("balance") or 0.0))
            px = float(p.get("price") or p.get("entryPrice") or 0.0)
            if size <= 0 or px <= 0:
                continue
            now_sync = time.time()
            if sym in self._awaiting_flat_confirm:
                age = now_sync - float(self._awaiting_flat_confirm[sym])
                if age < float(self.flat_confirm_grace_s):
                    log.info(
                        "skip exchange sync fill pair=%s — awaiting flat confirm %.1fs",
                        sym,
                        age,
                    )
                    continue
            pos_side = "long" if side.startswith("l") else "short"
            block = self.engine.entry_rearm_block_reason(
                sym, side=pos_side, now=now_sync
            )
            if block:
                log.info("skip exchange sync fill pair=%s reason=%s", sym, block)
                continue
            self.engine.register_fill(
                sym,
                side=pos_side,
                fill_px=px,
                size=size,
                depth=0.02,
            )
            self._missed_exchange_counts.pop(sym, None)

        # Clear phantom engine positions not on exchange — but never drop a
        # just-filled local pos while the exchange snapshot is still lagging.
        now = time.time()
        for pos in list(self.engine.state.open_positions):
            if pos.pair in live_syms:
                self._missed_exchange_counts.pop(pos.pair, None)
                continue
            # still might be racing; only clear if no open entry either
            if any(o.pair == pos.pair for o in self.state.open_entries.values()):
                continue
            if pos.exit_order_id or any(
                p is pos for p in self._pending_exits.values()
            ):
                continue
            age = now - float(pos.fill_ts)
            if age < float(self.pos_confirm_grace_s):
                log.info(
                    "holding local pos %s pending exchange confirm age=%.1fs",
                    pos.pair,
                    age,
                )
                continue
            misses = self._missed_exchange_counts.get(pos.pair, 0) + 1
            self._missed_exchange_counts[pos.pair] = misses
            if misses < int(self.stale_clear_miss_cycles):
                log.info(
                    "pos %s absent on exchange miss=%d/%d — defer clear",
                    pos.pair,
                    misses,
                    self.stale_clear_miss_cycles,
                )
                continue
            log.warning("clearing stale local pos %s (not on exchange)", pos.pair)
            if pos.open and float(pos.size) > 0:
                self.engine.close_position(pos, float(pos.fill_px), "stale_clear")
            else:
                self.engine.stamp_exit_rearm(
                    pos.pair, side=pos.side, reason="stale_clear", now=now
                )
            pos.open = False
            pos.size = 0.0
            self._missed_exchange_counts.pop(pos.pair, None)

        self.persist()

    def _clear_exit_maker_state(self, pos: FutLivePosition) -> None:
        pos.exit_maker_oid = ""
        pos.exit_maker_cli = ""
        pos.exit_maker_deadline = 0.0
        pos.exit_maker_limit_px = float("nan")
        pos.exit_maker_mid_at_place = float("nan")
        pos.exit_force_market = False

    def _clear_ghost_position(self, pos: FutLivePosition, *, detail: str) -> None:
        """Drop local book when exchange rejects reduce-only (no position to close).

        Critical: still stamp exit rearm clocks. The XRP trail→same-side reopen
        bug was wouldNotReducePosition clearing the book without last_exit_ts.
        """
        log.warning(
            "clearing ghost local pos %s — %s",
            pos.pair,
            detail,
        )
        reason = str(pos.pending_exit_reason or detail or "ghost")
        px = (
            float(pos.pending_exit_px)
            if math.isfinite(pos.pending_exit_px) and pos.pending_exit_px > 0
            else float(pos.fill_px)
        )
        if pos.open and float(pos.size) > 0:
            self._close_pending_exit(
                pos,
                px=px if px > 0 else float(pos.fill_px),
                reason=reason,
                exit_order_id=pos.exit_order_id,
                exit_cli_ord_id=pos.exit_cli_ord_id,
                fee_source="ghost_flat",
            )
        else:
            self.engine.stamp_exit_rearm(
                pos.pair, side=pos.side, reason=reason, now=time.time()
            )
            self._clear_pending_exit(pos)
            self._awaiting_flat_confirm[pos.pair] = time.time()
        self._clear_exit_maker_state(pos)
        pos.exit_order_id = ""
        pos.exit_cli_ord_id = ""
        pos.open = False
        pos.size = 0.0
        self._missed_exchange_counts.pop(pos.pair, None)

    def _cancel_exit_maker(self, pos: FutLivePosition) -> None:
        oid = str(pos.exit_maker_oid or pos.exit_order_id or "")
        cli = str(pos.exit_maker_cli or pos.exit_cli_ord_id or "")
        if not oid and not cli:
            self._clear_exit_maker_state(pos)
            return
        if self.dry_run:
            self._clear_exit_maker_state(pos)
            pos.exit_order_id = ""
            pos.exit_cli_ord_id = ""
            return
        try:
            if self._router is not None:
                self._router.cancel_order(order_id=oid or None, cli_ord_id=cli or None)
            elif oid or cli:
                self.client.cancel_order(order_id=oid or None, cli_ord_id=cli or None)
        except Exception:
            log.warning(
                "cancel exit maker failed pair=%s oid=%s",
                pos.pair,
                oid or "-",
                exc_info=True,
            )
        self._clear_pending_exit(pos)
        self._clear_exit_maker_state(pos)
        pos.exit_order_id = ""
        pos.exit_cli_ord_id = ""

    def _exit_limit_px(
        self, pos: FutLivePosition, ticker: TickerSnap, reason: str
    ) -> float:
        meta = self.engine.meta.get(pos.pair)
        tick = float(meta.tick_size) if meta and meta.tick_size > 0 else 0.01
        bid = float(ticker.bid) if ticker.bid > 0 else float(ticker.mid)
        ask = float(ticker.ask) if ticker.ask > 0 else float(ticker.mid)
        if pos.side == "long":
            px = bid - tick if reason == "sl" else bid
        else:
            px = ask + tick if reason == "sl" else ask
        return round_fut_price(px, tick)

    def _send_exit_order(
        self,
        pos: FutLivePosition,
        *,
        order_type: str,
        limit_px: float | None,
        post_only: bool,
        cli: str,
        mid: float,
    ) -> dict[str, Any]:
        close_side = "sell" if pos.side == "long" else "buy"
        if self._router is not None:
            from stink_quoter.futures.portfolio.router import OrderIntent

            return self._router.submit(
                OrderIntent(
                    strategy="stink",
                    pair=pos.pair,
                    side=close_side,
                    size=pos.size,
                    price=limit_px,
                    order_type=order_type,
                    post_only=post_only,
                    reduce_only=True,
                    cli_ord_id=cli,
                ),
                marks={pos.pair: mid},
            )
        params: dict[str, Any] = {
            "orderType": order_type,
            "symbol": pos.pair,
            "side": close_side,
            "size": pos.size,
            "reduceOnly": "true",
            "cliOrdId": cli,
        }
        if order_type == "lmt" and limit_px is not None:
            params["limitPrice"] = limit_px
            if post_only:
                params["postOnly"] = "true"
        return self.client.send_order(**params)

    def _handle_exit_send_response(
        self,
        pos: FutLivePosition,
        resp: dict[str, Any],
        *,
        reason: str,
        cli: str,
        px_hint: float,
        mid: float,
        maker: bool,
    ) -> bool:
        """Return True when exit path is complete (filled+closed or market sent)."""
        if resp.get("result") == "error" or resp.get("error"):
            err = str(resp.get("error") or "")
            if "wouldnotreduceposition" in err.lower():
                self._clear_ghost_position(pos, detail=err)
                return True
            log.error("exit router reject pair=%s error=%s", pos.pair, resp.get("error"))
            return False
        st = resp.get("sendStatus") or {}
        oid = str(st.get("order_id") or "")
        status = str(st.get("status") or "")
        otype = "lmt" if maker else "mkt"
        log.info(
            "EXIT_ORDER type=%s fill_type=%s side=%s pair=%s status=%s oid=%s reason=%s",
            otype,
            "maker" if maker else "taker",
            "sell" if pos.side == "long" else "buy",
            pos.pair,
            status,
            oid,
            reason,
        )
        if oid:
            self._pending_exits[oid] = pos
        self._pending_exits[cli] = pos
        pos.exit_order_id = oid
        pos.exit_cli_ord_id = cli
        if maker:
            pos.exit_maker_oid = oid
            pos.exit_maker_cli = cli
        fill_px = px_hint
        exit_fee: float | None = None
        exit_type = ""
        for ev in st.get("orderEvents") or []:
            if "price" in (ev.get("order") or {}):
                fill_px = float(ev["order"]["price"])
            if ev.get("type") == "EXECUTION" and "price" in ev:
                fill_px = float(ev["price"])
            fee_raw = ev.get("fee_paid") or ev.get("fee")
            if fee_raw is not None:
                try:
                    exit_fee = float(fee_raw)
                except (TypeError, ValueError):
                    pass
            if ev.get("fill_type"):
                exit_type = str(ev["fill_type"])
        if status in ("placed",):
            return True
        if status == "wouldNotReducePosition":
            self._clear_ghost_position(pos, detail="wouldNotReducePosition")
            return True
        if status in ("filled", "fullyFilled", "iocFullyFilled", "marketFilled"):
            pos.pending_exit_px = float(fill_px)
            pos.exit_resolve_cycles = 0
            if exit_type:
                pos.exit_fill_type = exit_type
            if exit_fee is not None:
                self._close_pending_exit(
                    pos,
                    px=fill_px,
                    reason=reason,
                    exit_order_id=oid,
                    exit_fee=exit_fee,
                    exit_fill_type=exit_type,
                    exit_cli_ord_id=cli,
                )
                self._clear_exit_maker_state(pos)
            else:
                log.info(
                    "EXIT_FEE wait oid=%s pair=%s px=%.6g (exchange fee pending)",
                    oid or "-",
                    pos.pair,
                    fill_px,
                )
            return True
        log.error("exit rejected: %s", resp)
        if oid:
            self._pending_exits.pop(oid, None)
        self._pending_exits.pop(cli, None)
        pos.exit_order_id = ""
        pos.exit_cli_ord_id = ""
        self._clear_exit_maker_state(pos)
        return False

    def _place_exit_maker(
        self, pos: FutLivePosition, ticker: TickerSnap, reason: str
    ) -> bool:
        px = self._exit_limit_px(pos, ticker, reason)
        mid = float(ticker.mid) if ticker.mid > 0 else px
        cli = self._cli_id()
        now = time.time()
        if pos.exit_arm_ts <= 0:
            pos.exit_arm_ts = now
            pos.exit_mid_at_arm = mid
        deadline_s = self.exit_sl_mkt_s if reason == "sl" else self.exit_mkt_fallback_s
        pos.exit_maker_deadline = now + float(deadline_s)
        pos.exit_maker_limit_px = px
        pos.exit_maker_mid_at_place = mid
        pos.pending_exit_reason = reason
        if self.dry_run:
            trade = self.engine.close_position(pos, px, f"dry_{reason}")
            self._append_trade(trade)
            return True
        try:
            self.cancel_all()
            resp = self._send_exit_order(
                pos,
                order_type="lmt",
                limit_px=px,
                post_only=True,
                cli=cli,
                mid=mid,
            )
            return self._handle_exit_send_response(
                pos, resp, reason=reason, cli=cli, px_hint=px, mid=mid, maker=True
            )
        except Exception:
            log.exception("exit maker failed pair=%s", pos.pair)
            return False

    def _place_exit_market(
        self, pos: FutLivePosition, ticker: TickerSnap, reason: str
    ) -> bool:
        px = float(ticker.last) if ticker.last > 0 else float(ticker.mid)
        mid = float(ticker.mid) if ticker.mid > 0 else px
        cli = self._cli_id()
        pos.exit_force_market = True
        pos.pending_exit_reason = reason
        if self.dry_run:
            trade = self.engine.close_position(pos, px, f"dry_{reason}")
            self._append_trade(trade)
            return True
        try:
            resp = self._send_exit_order(
                pos,
                order_type="mkt",
                limit_px=None,
                post_only=False,
                cli=cli,
                mid=mid,
            )
            return self._handle_exit_send_response(
                pos, resp, reason=reason, cli=cli, px_hint=px, mid=mid, maker=False
            )
        except Exception:
            log.exception("exit market failed pair=%s", pos.pair)
            return False

    def _fee_hurdle_allows_market(
        self, pos: FutLivePosition, ticker: TickerSnap, reason: str
    ) -> bool:
        if reason == "sl":
            return True
        policy = self.engine.exit_profit_policy
        if policy is not None and policy.enabled:
            px = (
                float(ticker.bid)
                if pos.side == "long" and ticker.bid > 0
                else float(ticker.ask)
                if pos.side == "short" and ticker.ask > 0
                else float(ticker.last)
                if ticker.last > 0
                else float(ticker.mid)
            )
            hard_timeout = (
                reason == "timeout"
                and time.time()
                >= float(pos.fill_ts)
                + float(self.engine.params.exit_horizon_m) * 60.0
                + float(policy.timeout_max_defer_s)
            )
            decision = self.engine.exit_profit_decision(
                pos,
                exit_px=px,
                reason=reason,
                market_fallback=True,
                force_timeout=hard_timeout,
            )
            return bool(decision["allowed"])
        from stink_quoter.strategy.exit_logic import exit_gross_meets_min

        px = (
            float(ticker.bid)
            if pos.side == "long" and ticker.bid > 0
            else float(ticker.ask)
            if pos.side == "short" and ticker.ask > 0
            else float(ticker.last)
            if ticker.last > 0
            else float(ticker.mid)
        )
        return exit_gross_meets_min(
            self.engine.params,
            pos.fill_px,
            px,
            long=(pos.side == "long"),
        )

    def _manage_resting_exit(self, pos: FutLivePosition, ticker: TickerSnap) -> None:
        if pos.exit_force_market or not pos.open:
            return
        if not (pos.exit_maker_oid or pos.exit_order_id):
            return
        reason = pos.pending_exit_reason or "exit"
        now = time.time()
        mid = float(ticker.mid) if ticker.mid > 0 else float(ticker.last)
        if (
            pos.exit_maker_mid_at_place > 0
            and mid > 0
            and self.exit_requote_bps > 0
            and now < float(pos.exit_maker_deadline)
        ):
            drift_bps = abs(mid - pos.exit_maker_mid_at_place) / mid * 1e4
            if drift_bps >= self.exit_requote_bps:
                new_px = self._exit_limit_px(pos, ticker, reason)
                if abs(new_px - pos.exit_maker_limit_px) > 1e-12:
                    log.info(
                        "EXIT_REQUOTE pair=%s drift=%.1fbps old=%.6g new=%.6g",
                        pos.pair,
                        drift_bps,
                        pos.exit_maker_limit_px,
                        new_px,
                    )
                    self._cancel_exit_maker(pos)
                    self._place_exit_maker(pos, ticker, reason)
                    return
        if now >= float(pos.exit_maker_deadline):
            if not self._fee_hurdle_allows_market(pos, ticker, reason):
                log.info(
                    "exit_mkt_fallback blocked fee_hurdle pair=%s reason=%s",
                    pos.pair,
                    reason,
                )
                self._cancel_exit_maker(pos)
                return
            log.info(
                "EXIT_MKT_FALLBACK pair=%s reason=%s after=%.1fs",
                pos.pair,
                reason,
                now - float(pos.exit_arm_ts or now),
            )
            self._cancel_exit_maker(pos)
            self._place_exit_market(pos, ticker, reason)

    def advance_exit_orders(self, tickers: dict[str, TickerSnap]) -> None:
        """Requote or market-fallback resting maker exits."""
        for pos in list(self.engine.state.open_positions):
            ticker = tickers.get(pos.pair)
            if ticker is None:
                continue
            self._manage_resting_exit(pos, ticker)

    def execute_exits(self, due: list[FutLivePosition], tickers: dict[str, TickerSnap]) -> None:
        for pos in due:
            if pos.exit_order_id or pos.exit_cli_ord_id:
                continue
            ticker = tickers.get(pos.pair)
            if ticker is None:
                continue
            reason = pos.pending_exit_reason or "exit"
            self._place_exit_maker(pos, ticker, reason)
        self.advance_exit_orders(tickers)
        self._drain_ws_fills()
        self.persist()

    def resting_summary(self, *, stink_only: bool = True) -> list[str]:
        """Resting entry orders: local book plus untracked exchange rows (*).

        When ``stink_only`` (default), MM quotes (``skmm`` cli) are excluded so
        armed/resting logs reflect stink occupancy, not inventory-MM on shared pairs.
        """
        out = [
            f"{mo.side}:{mo.pair}@{mo.price:g}"
            for mo in self.state.open_entries.values()
        ]
        tracked = set(self.state.open_entries)
        seen: set[str] = set(out)
        for o in self._cached_orders:
            if stink_only and self._is_mm_exchange_order(o):
                continue
            sym = str(o.get("symbol") or o.get("instrument") or "")
            oid = str(o.get("order_id") or o.get("orderId") or "")
            if not sym.startswith("PF_") or not oid or oid in tracked:
                continue
            side = str(o.get("side") or "").lower()
            if side.startswith("b"):
                side = "buy"
            elif side.startswith("s"):
                side = "sell"
            px = float(
                o.get("limitPrice") or o.get("limit_price") or o.get("price") or 0.0
            )
            tag = f"{side}:{sym}@{px:g}*" if px > 0 else f"{side}:{sym}*"
            if tag not in seen:
                out.append(tag)
                seen.add(tag)
        return out

    def _untracked_entry_matches_desired(
        self, o: dict[str, Any], d: FutDesiredOrder
    ) -> bool:
        ex_side = str(o.get("side") or "").lower()
        if ex_side.startswith("b"):
            ex_side = "buy"
        elif ex_side.startswith("s"):
            ex_side = "sell"
        ex_size = abs(float(o.get("size") or o.get("quantity") or 0.0))
        ex_limit = float(
            o.get("limitPrice") or o.get("limit_price") or o.get("price") or 0.0
        )
        if ex_side != d.side:
            return False
        if ex_size > 0 and abs(d.size - ex_size) > self._size_tolerance(d.pair):
            return False
        if (
            ex_limit > 0
            and abs(d.limit - ex_limit) / ex_limit * 1e4 >= self.price_replace_bps
        ):
            return False
        return True

    def _cancel_stale_exchange_entries(
        self,
        target_pair: str | None,
        *,
        want: dict[str, FutDesiredOrder] | None = None,
    ) -> int:
        """Cancel untracked stink resting orders that should not remain live.

        When the engine winner rotates (e.g. HYPE → SOL), locally cancelled
        orders can linger on the exchange. Also cancels stale clips on the
        current target pair (price drift / post-exit orphans). MM orders
        (``skmm`` cli) are left alone — pair lock handles shared MM pairs.
        """
        tracked_oids = set(self.state.open_entries)
        want = want or {}
        now = time.time()
        stale: list[tuple[str, str, str]] = []
        for o in self._cached_orders:
            if not self._is_stink_exchange_order(o):
                continue
            sym = str(o.get("symbol") or o.get("instrument") or "")
            if not sym.startswith("PF_"):
                continue
            oid = str(o.get("order_id") or o.get("orderId") or "")
            if not oid or oid in tracked_oids:
                continue
            d = want.get(sym)
            if d is not None and self._untracked_entry_matches_desired(o, d):
                continue
            if self.engine.open_position_for(sym):
                stale.append((oid, sym, self._order_cli(o)))
                continue
            if self.engine.pair_rearm_blocked(sym, now=now):
                stale.append((oid, sym, self._order_cli(o)))
                continue
            if sym in self._awaiting_flat_confirm:
                age = now - float(self._awaiting_flat_confirm[sym])
                if age < float(self.flat_confirm_grace_s):
                    stale.append((oid, sym, self._order_cli(o)))
                    continue
            if target_pair is not None and sym == target_pair and d is not None:
                continue
            stale.append((oid, sym, self._order_cli(o)))
        n = 0
        for oid, sym, cli in stale:
            if self._cancel_suppressed(oid):
                continue
            log.warning(
                "stale entry cancel oid=%s pair=%s desired=%s",
                oid,
                sym,
                target_pair or "-",
            )
            if self._cancel_orphan_order(oid, pair=sym, cli_ord_id=cli):
                n += 1
        return n

    def reconcile_entries(self, desired: list[FutDesiredOrder]) -> None:
        if self.state.kill_latched:
            return
        want = {d.pair: d for d in desired}
        self._desired_meta = want
        target_pair = desired[0].pair if desired else None

        n_stale = self._cancel_stale_exchange_entries(target_pair, want=want)

        if target_pair:
            for oid, mo in list(self.state.open_entries.items()):
                if mo.pair != target_pair:
                    self._cancel_entry(oid)

        # Cancel entries not desired or inventory full.
        # Occupancy = conservative union of local open + exchange snapshot +
        # post-exit flat-confirm blocks (prevents phantom-clear re-arm stack).
        # Do not count our own tracked resting entry — that is desired occupancy,
        # not a filled slot (LINK place→cancel loop when max_positions=1).
        if self._inventory_full(exclude_tracked_entry_pairs=True) or not desired:
            for oid, mo in list(self.state.open_entries.items()):
                self._cancel_entry(oid)
            return

        # Cancel mismatched (side, price, or size drift from fee-hurdle mult change).
        for oid, mo in list(self.state.open_entries.items()):
            d = want.get(mo.pair)
            if d is None or d.side != mo.side:
                self._cancel_entry(oid)
                continue
            if mo.size > 0 and abs(d.size - mo.size) > self._size_tolerance(mo.pair):
                log.info(
                    "size drift cancel oid=%s pair=%s resting=%.8g desired=%.8g",
                    oid,
                    mo.pair,
                    mo.size,
                    d.size,
                )
                self._cancel_entry(oid)
                continue
            # Replace if limit drifted
            if mo.price > 0 and abs(d.limit - mo.price) / mo.price * 1e4 >= self.price_replace_bps:
                self._cancel_entry(oid)

        # Orphan guard: stink resting on desired pair not tracked locally.
        tracked_oids = set(self.state.open_entries)
        for o in self._cached_orders:
            if not self._is_stink_exchange_order(o):
                continue
            sym = str(o.get("symbol") or o.get("instrument") or "")
            if not sym.startswith("PF_"):
                continue
            d = want.get(sym)
            if d is None:
                continue
            oid = str(o.get("order_id") or o.get("orderId") or "")
            if not oid or oid in tracked_oids:
                continue
            if self._cancel_suppressed(oid):
                continue
            ex_side = str(o.get("side") or "").lower()
            if ex_side.startswith("b"):
                ex_side = "buy"
            elif ex_side.startswith("s"):
                ex_side = "sell"
            ex_size = abs(float(o.get("size") or o.get("quantity") or 0.0))
            ex_limit = float(
                o.get("limitPrice") or o.get("limit_price") or o.get("price") or 0.0
            )
            cli = str(o.get("cliOrdId") or o.get("cli_ord_id") or "")
            side_bad = ex_side != d.side
            size_bad = ex_size > 0 and abs(d.size - ex_size) > self._size_tolerance(sym)
            price_bad = (
                ex_limit > 0
                and abs(d.limit - ex_limit) / ex_limit * 1e4 >= self.price_replace_bps
            )
            if side_bad or size_bad or price_bad:
                log.warning(
                    "orphan entry cancel oid=%s pair=%s side=%s/%s size=%.8g/%.8g "
                    "limit=%.6g/%.6g",
                    oid,
                    sym,
                    ex_side,
                    d.side,
                    ex_size,
                    d.size,
                    ex_limit,
                    d.limit,
                )
                self._cancel_orphan_order(oid, pair=sym, cli_ord_id=cli)
                return

        # Place missing (at most one global; hard cap on stink resting count).
        if len(self._resting_entries()) >= self.max_resting_orders:
            return
        if self.state.open_entries:
            return
        if not desired:
            return
        if self._wrong_pair_stink_resting(target_pair):
            if n_stale:
                log.info(
                    "defer place desired=%s — cancelled %d stale, book sync pending",
                    target_pair,
                    n_stale,
                )
            return
        if self._inventory_full():
            return
        d = desired[0]
        now = time.time()
        block = self.engine.entry_rearm_block_reason(d.pair, side=d.side, now=now)
        if block:
            log.info("skip entry pair=%s reason=%s", d.pair, block)
            return
        # Never stack onto a symbol still open on exchange / awaiting flat.
        if d.pair in self._inventory_slot_pairs():
            log.info(
                "skip entry pair=%s — inventory occupied slots=%s",
                d.pair,
                sorted(self._inventory_slot_pairs()),
            )
            return
        self._place_entry(d)

    def _size_tolerance(self, pair: str) -> float:
        """One contract step at instrument ``size_decimals``."""
        meta = self.engine.meta.get(pair)
        if meta is None:
            return 1e-9
        return 10 ** (-int(meta.size_decimals))

    def _cancel_orphan_order(
        self, order_id: str, *, pair: str, cli_ord_id: str = ""
    ) -> bool:
        if self.dry_run:
            log.info("dry_run cancel orphan oid=%s pair=%s", order_id, pair)
            return True
        if self._cancel_suppressed(order_id):
            return False
        try:
            if self._router is not None:
                resp = self._router.cancel_order(
                    order_id=order_id, cli_ord_id=cli_ord_id or None
                )
            else:
                resp = self.client.cancel_order(
                    order_id=order_id,
                    cli_ord_id=cli_ord_id or None,
                )
            status = self._cancel_status(resp)
            self._note_cancel_attempt(order_id, status=status)
            if status.lower() in ("notfound", "noorderstocancel"):
                log.warning(
                    "cancel orphan notFound oid=%s pair=%s cli=%s — WS ghost; suppress",
                    order_id,
                    pair,
                    cli_ord_id or "-",
                )
            else:
                log.info(
                    "cancel orphan entry oid=%s pair=%s status=%s",
                    order_id,
                    pair,
                    status or "-",
                )
            self._drop_cached_order(order_id)
            return True
        except Exception:
            self._note_cancel_attempt(order_id)
            log.warning(
                "cancel orphan failed oid=%s pair=%s — exchange may still be occupied",
                order_id,
                pair,
                exc_info=True,
            )
            return False

    def _cancel_entry(self, order_id: str) -> None:
        mo = self.state.open_entries.get(order_id)
        if mo is None:
            return
        if self.dry_run:
            self.state.open_entries.pop(order_id, None)
            return
        try:
            if self._router is not None:
                resp = self._router.cancel_order(
                    order_id=order_id,
                    cli_ord_id=mo.cli_ord_id or None,
                )
            else:
                resp = self.client.cancel_order(
                    order_id=order_id,
                    cli_ord_id=mo.cli_ord_id or None,
                )
            status = self._cancel_status(resp)
            self._note_cancel_attempt(order_id, status=status)
            self.state.open_entries.pop(order_id, None)
            self._drop_cached_order(order_id)
            if status.lower() in ("notfound", "noorderstocancel"):
                log.warning(
                    "cancel entry notFound oid=%s pair=%s — treating as gone",
                    order_id,
                    mo.pair,
                )
            else:
                log.info(
                    "cancel entry oid=%s pair=%s status=%s",
                    order_id,
                    mo.pair,
                    status or "-",
                )
        except Exception:
            self._note_cancel_attempt(order_id)
            log.warning(
                "cancel entry failed oid=%s pair=%s — retaining local tracking",
                order_id,
                mo.pair,
                exc_info=True,
            )

    def _place_entry(self, d: FutDesiredOrder) -> None:
        if self.dry_run:
            log.info(
                "DRY entry side=%s pair=%s limit=%.6g size=%.8g",
                d.side,
                d.pair,
                d.limit,
                d.size,
            )
            return
        cli = self._cli_id()
        arm_ts = time.time()
        try:
            if self._router is not None:
                from stink_quoter.futures.portfolio.router import OrderIntent

                marks = (
                    {d.pair: float(d.mid)}
                    if math.isfinite(d.mid) and d.mid > 0
                    else None
                )
                resp = self._router.submit(
                    OrderIntent(
                        strategy="stink",
                        pair=d.pair,
                        side=d.side,
                        size=d.size,
                        price=d.limit,
                        order_type="lmt",
                        post_only=True,
                        reduce_only=False,
                        cli_ord_id=cli,
                    ),
                    marks=marks,
                )
                if resp.get("result") == "error" or resp.get("error"):
                    log.warning(
                        "entry router reject pair=%s error=%s",
                        d.pair,
                        resp.get("error"),
                    )
                    return
            else:
                resp = self.client.send_order(
                    orderType="lmt",
                    symbol=d.pair,
                    side=d.side,
                    size=d.size,
                    limitPrice=d.limit,
                    postOnly="true",
                    cliOrdId=cli,
                )
            st = resp.get("sendStatus") or {}
            status = str(st.get("status") or "")
            oid = str(st.get("order_id") or "")
            log.info(
                "ENTRY side=%s pair=%s limit=%.6g size=%.8g status=%s oid=%s "
                "mid_at_arm=%.6g depth=%.4f placement=%s post_only=1",
                d.side,
                d.pair,
                d.limit,
                d.size,
                status,
                oid,
                d.mid if math.isfinite(d.mid) else float("nan"),
                d.depth,
                getattr(d, "placement", "") or "-",
            )
            if status == "placed" and oid:
                self.state.open_entries[oid] = ManagedFutOrder(
                    order_id=oid,
                    cli_ord_id=cli,
                    pair=d.pair,
                    side=d.side,
                    price=d.limit,
                    size=d.size,
                    arm_ts=arm_ts,
                    mid_at_arm=float(d.mid) if math.isfinite(d.mid) else float("nan"),
                    depth=float(d.depth),
                )
            elif status:
                log.warning("entry not placed: %s", st)
        except Exception:
            log.exception("entry place failed pair=%s", d.pair)
        self.persist()


__all__ = [
    "DEFAULT_STATE",
    "DEFAULT_TRADES_LOG",
    "EXIT_FEE_REST_AFTER",
    "EXIT_FEE_WAIT_CYCLES",
    "FuturesLiveBroker",
    "funding_usd_from_account_log",
]
