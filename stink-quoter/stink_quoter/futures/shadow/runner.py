"""Observe-only forward shadow validation runner.

Modes
-----
``market_only``
    Binance UM (aggTrade/bookTicker/L2 depth) + Kraken PF public mids/trades.
    No gateway, no private order endpoints, no trading units started.

``full_shadow``
    Same as market_only, plus optional attach of private arm/quote/fill journals
    when ``stink-quoter-futures-live`` is already running. Never places orders.

Hard rules: never call sendorder/cancel; never restart live/gateway units.
Kill-switch: ``STINK_SHADOW_KILL=1``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

log = logging.getLogger("stink_quoter.futures.shadow.runner")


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


def _setup_logging(verbose: bool, log_file: str | None) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(path))
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def _kill_set() -> bool:
    return os.environ.get("STINK_SHADOW_KILL", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PF_ futures forward shadow (observe only)")
    p.add_argument(
        "--mode",
        default="market_only",
        choices=("market_only", "full_shadow"),
        help="market_only=public feeds; full_shadow=+private journals if live running",
    )
    p.add_argument("--pairs", default=None, help="Comma-separated PF_ symbols")
    p.add_argument("--equity", type=float, default=100.0)
    p.add_argument("--poll", type=float, default=3.0)
    p.add_argument("--warmup-ohlc", type=int, default=200)
    p.add_argument("--cycles", type=int, default=0)
    p.add_argument(
        "--log-dir",
        default=None,
        help="Shadow storage root (default logs/shadow)",
    )
    p.add_argument("--log-file", default=None)
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument(
        "--shadow",
        action="store_true",
        default=True,
        help="Observe-only (always true; accepted for CLI clarity)",
    )
    p.add_argument(
        "--observe-only",
        action="store_true",
        default=True,
        help="Alias of --shadow",
    )
    return p


def _public_meta(pairs: list[str]):
    """Build FutInstrumentMeta from public instruments endpoint (no private)."""
    from stink_quoter.futures.live_market import FuturesPublicMarket
    from stink_quoter.futures.rest import FutInstrumentMeta

    pub = FuturesPublicMarket()
    payload = pub._get(  # noqa: SLF001 — intentional public reuse
        "https://futures.kraken.com/derivatives/api/v3/instruments"
    )
    out: dict[str, FutInstrumentMeta] = {}
    want = set(pairs)
    for row in payload.get("instruments") or []:
        sym = str(row.get("symbol") or "")
        if sym not in want:
            continue
        if not bool(row.get("tradeable", True)):
            continue
        levels = row.get("retailMarginLevels") or row.get("marginLevels") or []
        im = float(levels[0]["initialMargin"]) if levels else 0.01
        prec = row.get("contractValueTradePrecision")
        out[sym] = FutInstrumentMeta(
            symbol=sym,
            tick_size=float(row.get("tickSize") or 0.01),
            size_decimals=int(prec) if prec is not None else 4,
            contract_size=float(row.get("contractSize") or 1.0),
            initial_margin=im,
            tradeable=True,
        )
    return out, pub


def _tail_jsonl(path: Path, *, offset: int) -> tuple[list[dict[str, Any]], int]:
    if not path.is_file():
        return [], offset
    rows: list[dict[str, Any]] = []
    size = path.stat().st_size
    if offset > size:
        offset = 0
    with path.open("r", encoding="utf-8") as fh:
        fh.seek(offset)
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        offset = fh.tell()
    return rows, offset


def journal_realized_net_usd(row: dict[str, Any]) -> float:
    """Live trade journal net PnL (``futures_trades.jsonl`` uses ``net_pnl``)."""
    for key in ("net_pnl", "net_pnl_usd", "pnl_usd"):
        if key not in row or row[key] is None:
            continue
        try:
            return float(row[key])
        except (TypeError, ValueError):
            continue
    return 0.0


def _score_side(score: Any) -> str:
    side = getattr(score, "side", None)
    if side is None and isinstance(score, dict):
        side = score.get("side")
    return str(side or "").strip().lower()


def _score_ts(score: Any) -> float:
    ts = getattr(score, "ts", None)
    if ts is None and isinstance(score, dict):
        ts = score.get("ts")
    try:
        return float(ts or 0.0)
    except (TypeError, ValueError):
        return 0.0


def append_pending_score(pending: list[Any], score: Any) -> None:
    """Keep at most one pending shadow score per side (latest arm wins)."""
    side = _score_side(score)
    if side:
        pending[:] = [s for s in pending if _score_side(s) != side]
    pending.append(score)


def _live_parity_arm_feats(engine: Any, od: Any) -> dict[str, Any] | None:
    """Build completed-bar fee-hurdle features matching live ``entry_size_mult``."""
    try:
        from types import SimpleNamespace

        from stink_quoter.futures.sim import (
            _compute_short_features,
            completed_arm_context_features,
        )
        from stink_quoter.strategy.sim import DenseBars, _compute_features

        market = engine.markets.get(od.pair)
        if market is None:
            return None
        arr = market.to_arrays()
        n = len(arr["ts"])
        if n < 3:
            return None
        bars = DenseBars(
            pair=od.pair,
            ts=arr["ts"],
            open=arr["open"],
            high=arr["high"],
            low=arr["low"],
            close=arr["close"],
            volume=arr["volume"],
            sell_vol=arr["sell_vol"],
            buy_vol=arr["buy_vol"],
            bar_minutes=1,
        )
        p = engine.params
        feat_long = _compute_features(bars, p)
        feat_short = _compute_short_features(bars, p)
        st = SimpleNamespace(
            pair=od.pair, bars=bars, feat_long=feat_long, feat_short=feat_short
        )
        side = "long" if od.side == "buy" else "short"
        return completed_arm_context_features(
            st, side=side, j=n - 1, depth=float(od.depth)
        )
    except Exception:
        log.exception("live-parity arm feats failed pair=%s", getattr(od, "pair", "?"))
        return None


def pick_pending_score_for_trade(
    pending: list[Any],
    *,
    trade_side: str,
    target_ts: float = 0.0,
) -> tuple[Any | None, list[Any]]:
    """Pick a pending score for a closed live trade.

    Prefer same-side scores (avoids long-vs-short join); among matches, prefer
    closest to ``arm_ts`` / ``entry_ts``. Returns ``(score, remaining)``.
    """
    side = str(trade_side or "").strip().lower()
    matched = [(i, s) for i, s in enumerate(pending) if not side or _score_side(s) == side]
    if not matched:
        return None, list(pending)
    if target_ts > 0.0:
        idx, score = min(matched, key=lambda t: abs(_score_ts(t[1]) - float(target_ts)))
    else:
        idx, score = matched[-1]
    remaining = pending[:idx] + pending[idx + 1 :]
    return score, remaining


def run_loop(args: argparse.Namespace) -> int:
    from stink_quoter.futures.live_engine import (
        DEFAULT_LIVE_PF,
        FuturesLiveEngine,
        futures_live_params,
    )
    from stink_quoter.futures.shadow.binance_um_feed import BinanceUmFeed, pf_to_um
    from stink_quoter.futures.shadow.scorer import ShadowScorer
    from stink_quoter.futures.shadow.storage import ShadowStore
    from stink_quoter.futures.ws_market import FuturesWsMarketFeed

    mode = str(args.mode)
    pairs = (
        [x.strip() for x in args.pairs.split(",") if x.strip()]
        if args.pairs
        else list(DEFAULT_LIVE_PF)
    )
    bad = [p for p in pairs if not p.startswith("PF_")]
    if bad:
        log.error("Only PF_ symbols allowed (got %s)", bad)
        return 2

    log_dir = Path(
        args.log_dir
        or os.environ.get("STINK_SHADOW_LOG_DIR")
        or (_ROOT / "logs" / "shadow")
    )
    store = ShadowStore(log_dir)
    scorer = ShadowScorer()

    meta, market_client = _public_meta(pairs)
    pairs = [p for p in pairs if p in meta]
    if not pairs:
        log.error("No tradeable PF_ pairs from public instruments")
        return 3

    params = futures_live_params(equity_usd=float(args.equity))
    # Observe-only engine: same entry-pack params as live, but no fee-hurdle
    # size filter in decide() so we still score skipped arms. Scorer's
    # ``deployed`` applies the frozen fee hurdle (live baseline).
    engine = FuturesLiveEngine(params, pairs, mode="both", meta=meta)
    log.info(
        "shadow entry_pack sell_flow_arm=%s min_depth=%.4f max_depth=%.4f "
        "(deployed baseline = fee_hurdle; um_toxicity + fee_tox_mix/mix_c observe-only)",
        params.sell_flow_arm,
        params.profile_min_depth,
        params.profile_max_depth,
    )

    kraken_ws = FuturesWsMarketFeed(
        pairs,
        stale_after_s=_env_float("STINK_SHADOW_KRAKEN_STALE_S", 8.0),
        bars_stale_after_s=_env_float("STINK_SHADOW_BARS_STALE_S", 120.0),
    )
    binance = BinanceUmFeed(
        pairs,
        stale_after_s=_env_float("STINK_SHADOW_BINANCE_STALE_S", 8.0),
    )
    kraken_ws.start()
    binance.start()

    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline and not (
        kraken_ws.connected() and binance.is_healthy(max_age_s=30.0)
    ):
        time.sleep(0.1)

    try:
        binance.refresh_clock_offset()
    except Exception:
        log.exception("binance clock probe failed")

    for pair in pairs:
        try:
            market = engine.market(pair)
            market_client.seed_market(market, warmup_ohlc=int(args.warmup_ohlc))
            if market.bars:
                kraken_ws.seed_bars(pair, list(market.bars))
            log.info("seeded %s bars=%d", pair, len(market.bars))
        except Exception:
            log.exception("seed failed %s", pair)

    log.info(
        "SHADOW START mode=%s pairs=%d log_dir=%s kraken=%s binance=%s "
        "(observe-only; no orders)",
        mode,
        len(pairs),
        log_dir,
        kraken_ws.status(),
        binance.status(),
    )

    fills_path = _ROOT / "logs" / "futures_trades.jsonl"
    fill_offset = fills_path.stat().st_size if fills_path.is_file() else 0
    pending_scores: dict[str, list[Any]] = {p: [] for p in pairs}
    last_flow_pair_mono: dict[str, float] = {}
    flow_refresh_s = max(30.0, _env_float("STINK_SHADOW_FLOW_REFRESH_S", 90.0))

    cycle = 0
    last_metrics_mono = 0.0
    last_market_log_mono = 0.0
    poll_s = max(1.0, float(args.poll))
    try:
        while True:
            cycle += 1
            now = time.time()
            now_mono = time.monotonic()

            if _kill_set():
                log.error("STINK_SHADOW_KILL=1 — exiting cleanly (no cancels needed)")
                break

            # Ingest Kraken public trades → engine bars.
            for pair, ticks in kraken_ws.drain_trades().items():
                if ticks:
                    try:
                        engine.market(pair).ingest_trades(ticks)
                    except Exception:
                        log.exception("kraken trade ingest %s", pair)

            # Sync WS bars into rolling market when healthy.
            tickers = kraken_ws.tickers(pairs)
            for pair in pairs:
                if not kraken_ws.bars_healthy(pair):
                    continue
                bars = kraken_ws.bars(pair)
                if not bars:
                    continue
                try:
                    engine.market(pair).ingest_ohlc(list(bars))
                except Exception:
                    log.exception("ws bar ingest %s", pair)

            # Spot-proxy flow for LVN/sell-flow gates (public REST, ≤1 pair/cycle).
            for pair in pairs:
                last_p = last_flow_pair_mono.get(pair, 0.0)
                if last_p > 0.0 and (now_mono - last_p) < flow_refresh_s:
                    continue
                try:
                    market_client.poll_flow(engine.market(pair))
                    last_flow_pair_mono[pair] = now_mono
                except Exception:
                    log.exception("flow poll failed %s", pair)
                break

            if not tickers:
                try:
                    tickers = market_client.tickers(pairs)
                except Exception:
                    log.exception("REST tickers failed")
                    tickers = {}

            # Optional full_shadow journal attach (read-only).
            if mode == "full_shadow":
                new_fills, fill_offset = _tail_jsonl(fills_path, offset=fill_offset)
                for row in new_fills:
                    pair = str(row.get("pair") or "")
                    trade_side = str(row.get("side") or "").strip().lower()
                    net = journal_realized_net_usd(row)
                    fill_ts = float(row.get("exit_ts") or row.get("ts") or now)
                    try:
                        target_ts = float(row.get("arm_ts") or row.get("entry_ts") or 0.0)
                    except (TypeError, ValueError):
                        target_ts = 0.0
                    scored = pending_scores.get(pair) or []
                    score, remaining = pick_pending_score_for_trade(
                        scored, trade_side=trade_side, target_ts=target_ts
                    )
                    pending_scores[pair] = remaining
                    if score is not None:
                        annotated = scorer.annotate_fill_counterfactual(
                            score, realized_net_usd=net, fill_ts=fill_ts
                        )
                        store.write_fill(annotated.as_dict())
                    else:
                        store.write_fill(
                            {
                                "ts": now,
                                "pair": pair,
                                "side": trade_side or None,
                                "realized_net_usd": net,
                                "winner": bool(net > 0.0),
                                "fill_ts": fill_ts,
                                "note": "fill_without_matching_shadow_score",
                                "raw": row,
                            }
                        )

            # Same arm decision as live — never sent to exchange.
            desired = []
            try:
                desired = engine.decide(tickers, now=now)
            except Exception:
                log.exception("decide failed")

            um_tickers = binance.book_tickers()
            for od in desired:
                um = pf_to_um(od.pair)
                bt = um_tickers.get(um)
                mid_b = float(bt.mid) if bt is not None else binance.mid(um)
                decision_ms = int(now * 1000)
                tox = binance.toxicity_snapshot(um, decision_ms)
                bands = binance.band_depths(um)
                feed_meta = {
                    "mode": mode,
                    "kraken_ws": {
                        "healthy": kraken_ws.is_healthy(),
                        "bars_healthy": kraken_ws.bars_healthy(od.pair),
                    },
                    "binance": {
                        "healthy": binance.is_healthy(),
                        "book_synced": binance.book_top(um).get("synced"),
                        "tox_valid": bool(tox.get("valid")),
                        "latency_ms": bt.latency_ms if bt is not None else None,
                    },
                }
                arm_feats = _live_parity_arm_feats(engine, od)
                score = scorer.score_order(
                    od,
                    mid_binance=mid_b,
                    tox_row=tox,
                    book_row=bands if bands.get("valid") else None,
                    now=now,
                    feed_meta=feed_meta,
                    arm_feats=arm_feats,
                )
                store.write_score(score.as_dict())
                append_pending_score(pending_scores.setdefault(od.pair, []), score)
                mix = score.models["fee_tox_mix"]
                log.info(
                    "SHADOW_ARM pair=%s side=%s depth=%.4f deployed=%.1f fee=%.1f tox=%.1f "
                    "mix=%.1f mix_action=%s mix_reason=%s edge=%.2f tox_score=%s basis=%s",
                    od.pair,
                    score.side,
                    score.depth,
                    score.models["deployed"].size_mult,
                    score.models["fee_hurdle"].size_mult,
                    score.models["um_toxicity"].size_mult,
                    mix.size_mult,
                    mix.action,
                    mix.skip_reason or "-",
                    score.models["fee_hurdle"].predicted_edge_bps,
                    score.models["um_toxicity"].toxicity_score,
                    f"{score.basis_bps:.2f}" if score.basis_bps is not None else "na",
                )

            # Basis map every cycle (cheap); persist market snapshot periodically.
            basis_map: dict[str, float] = {}
            for pair in pairs:
                kt = tickers.get(pair)
                um = pf_to_um(pair)
                bt = um_tickers.get(um)
                if kt is None or bt is None:
                    continue
                if kt.mid > 0 and bt.mid == bt.mid and bt.mid > 0:
                    basis_map[pair] = (bt.mid / kt.mid - 1.0) * 1e4

            if now_mono - last_market_log_mono >= 30.0:
                last_market_log_mono = now_mono
                store.write_market(
                    {
                        "ts": now,
                        "cycle": cycle,
                        "basis_bps": basis_map,
                        "kraken": kraken_ws.status(),
                        "binance": binance.status(),
                        "latency_hist": binance.latency_histogram(),
                        "concentration": scorer.concentration(),
                    }
                )

            if now_mono - last_metrics_mono >= 15.0:
                last_metrics_mono = now_mono
                b_status = binance.status()
                store.update_health(
                    mode=mode,
                    feed_health={
                        "kraken": kraken_ws.status(),
                        "binance": b_status,
                    },
                    latency={
                        "binance_hist": binance.latency_histogram(),
                        "binance_status": {
                            "p50": b_status.get("latency_ms_p50"),
                            "p95": b_status.get("latency_ms_p95"),
                            "clock_offset_ms": b_status.get("server_time_offset_ms"),
                        },
                    },
                    basis={"last": basis_map},
                    extra={"concentration": scorer.concentration(), "cycle": cycle},
                )
                store.flush_metrics()
                if cycle % 40 == 0:
                    try:
                        store.roll_parquet_scores()
                    except Exception:
                        log.exception("parquet roll failed")

            # Sleep / wake on either feed.
            woken = kraken_ws.wait(min(0.5, poll_s * 0.25))
            if not woken:
                binance.wait(max(0.1, poll_s - 0.5))
            else:
                time.sleep(max(0.0, poll_s - 0.5))

            if args.cycles and cycle >= int(args.cycles):
                break
    finally:
        store.flush_metrics()
        try:
            store.roll_parquet_scores()
        except Exception:
            pass
        store.close()
        kraken_ws.stop()
        binance.stop()
        log.info("SHADOW STOP cycles=%d metrics=%s", cycle, log_dir / "metrics.json")
    return 0


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    args = build_parser().parse_args(argv)
    env_mode = os.environ.get("STINK_SHADOW_MODE", "").strip()
    if env_mode in ("market_only", "full_shadow") and (
        argv is None or "--mode" not in (argv or [])
    ):
        # Prefer explicit CLI; otherwise honor unit Environment.
        if argv is None and "--mode" not in sys.argv[1:]:
            args.mode = env_mode
    log_file = args.log_file or str(_ROOT / "logs" / "stink-shadow.log")
    _setup_logging(args.verbose, log_file)
    # Hard assert: never enable live order latches from this process.
    if os.environ.get("STINK_FUTURES_LIVE_ORDERS", "").strip() == "1":
        log.warning(
            "STINK_FUTURES_LIVE_ORDERS=1 is set in env but shadow runner ignores it "
            "and never places orders"
        )
    return run_loop(args)


if __name__ == "__main__":
    raise SystemExit(main())
