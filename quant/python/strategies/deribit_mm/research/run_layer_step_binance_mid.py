#!/usr/bin/env python3
"""Sim-only experiments: AS layer_step sweep + Binance USDM fair-mid.

Does **not** touch LIVE systemd / drop-ins / orders.

Usage:
  cd /home/dev/dev/lab/quant/python/strategies/deribit_mm
  PYTHONPATH=/home/dev/dev/lab/quant/python/strategies \\
    /home/dev/.venvs/dev/bin/python research/run_layer_step_binance_mid.py

Prefer this script over nbconvert (less hang risk).
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/home/dev/dev/lab/quant/python/strategies/deribit_mm").resolve()
QUANT_STRATEGIES = Path("/home/dev/dev/lab/quant/python/strategies")
if str(QUANT_STRATEGIES) not in sys.path:
    sys.path.insert(0, str(QUANT_STRATEGIES))
if str(REPO / "research") not in sys.path:
    sys.path.insert(0, str(REPO / "research"))

from deribit_mm.strategy.engine import (  # noqa: E402
    MKT_IMPACT,
    EngineConfig,
    InstrumentMeta,
    MarketMakerEngine,
)
from deribit_mm.strategy.fees import FeeSchedule  # noqa: E402
from deribit_mm.strategy import inventory as AS_INVENTORY  # noqa: E402
from deribit_mm.strategy import ladder as AS_LADDER  # noqa: E402
from deribit_mm.strategy.sim_fair_mid import asof_mid, blend_fair_mid  # noqa: E402
from deribit_mm.strategy.sim_fills import (  # noqa: E402
    aggressor_hits_quote,
    default_fee_floor_slack_ticks,
)

# ---------------------------------------------------------------------------
# Frozen knobs (Experiment A) — sim only; BTC default, ETH via configure_sim_currency
# ---------------------------------------------------------------------------
_BTC_INSTRUMENTS = [
    ("future:BTC-PERPETUAL", "BTC-PERPETUAL"),
    ("future:BTC-25SEP26", "BTC-25SEP26"),
    ("future:BTC-25DEC26", "BTC-25DEC26"),
]
INSTRUMENTS = list(_BTC_INSTRUMENTS)
WINDOW_HOURS = 24.0
BOOK_STRIDE_MS = 200
REQUOTE_MS = 400
FILL_SLACK_MODE = "fee_floor"
FILL_SLACK_BPS = 2.0
FILL_SLACK_PAD_TICKS = 5.0
VOL_SPOT_NAME = "BTC-PERPETUAL"
TICK_SIZE = 0.5
CONTRACT_SIZE = 10.0
MIN_ORDER_USD = 10.0
SIM_CURRENCY = "BTC"
SIM_DATABASE = "deribit_btc"
INDEX_NAME = "btc_usd"
ENV_PATH = Path.home() / ".env"

AS_LAYERS = 3
AS_EQUITY = 0.05
AS_GAMMA = 1.0
AS_KAPPA = 5000.0
AS_HORIZON_S = 7.0 * 86400.0
AS_SIZE_GROWTH = 1.5
AS_HARD_FRAC_OF_EQUITY = 0.35
AS_SOFT_FRAC_OF_HARD = 0.6
AS_HOLDOUT_FRAC = 0.5
AS_MARKOUT_HORIZONS_S = (1.0, 5.0)
LAYER_STEPS = (1.0, 2.0, 2.5)
BINANCE_ALPHAS = (0.0, 0.5, 1.0)  # 0 = Deribit mid baseline
BINANCE_SYMBOL = "BTCUSDT"
BINANCE_STRIDE_MS = 200


def tick_size_for(instrument_name: str) -> float:
    """Default tick for current SIM_CURRENCY (ETH: perp 0.05 / dated 0.25)."""
    if SIM_CURRENCY == "ETH":
        import eth_venue as _EV

        return float(_EV.tick_size_for(instrument_name))
    return float(TICK_SIZE)


def configure_sim_currency(
    currency: str | None = None,
    *,
    database: str | None = None,
) -> str:
    """Mutate module knobs for BTC (default) or ETH research sims.

    Resolution order:
      1. Explicit ``currency`` / ``database`` args
      2. ``DERIBIT_SIM_CURRENCY`` / ``DERIBIT_SIM_DATABASE`` env
      3. BTC / ``deribit_btc``

    ETH pulls instruments + sizing from ``eth_venue`` (min_order=$1, contract=1,
    ~$70 equity as ETH Δ). Does not touch LIVE deribit-mm.
    """
    global INSTRUMENTS, VOL_SPOT_NAME, TICK_SIZE, CONTRACT_SIZE, MIN_ORDER_USD
    global SIM_CURRENCY, SIM_DATABASE, INDEX_NAME, AS_EQUITY, BINANCE_SYMBOL
    global AS_HARD_FRAC_OF_EQUITY, AS_SOFT_FRAC_OF_HARD

    env_cur = (os.environ.get("DERIBIT_SIM_CURRENCY") or "").strip().upper()
    env_db = (os.environ.get("DERIBIT_SIM_DATABASE") or "").strip()
    cur = (currency or env_cur or "BTC").strip().upper()
    db_arg = (database or env_db or "").strip()
    if not currency and not env_cur and db_arg == "deribit_eth":
        cur = "ETH"
    if cur not in ("BTC", "ETH"):
        raise ValueError(f"unsupported sim currency {cur!r} (want BTC|ETH)")

    if cur == "ETH":
        import eth_venue as _EV

        INSTRUMENTS = list(_EV.INSTRUMENTS)
        VOL_SPOT_NAME = _EV.VOL_SPOT_NAME
        TICK_SIZE = float(_EV.TICK_SIZE_PERP)
        CONTRACT_SIZE = float(_EV.CONTRACT_SIZE)
        MIN_ORDER_USD = float(_EV.MIN_ORDER_USD)
        SIM_CURRENCY = "ETH"
        SIM_DATABASE = db_arg or _EV.DATABASE
        INDEX_NAME = _EV.INDEX_NAME
        AS_EQUITY = float(_EV.AS_EQUITY)
        AS_HARD_FRAC_OF_EQUITY = float(_EV.AS_HARD_FRAC_OF_EQUITY)
        AS_SOFT_FRAC_OF_HARD = float(_EV.AS_SOFT_FRAC_OF_HARD)
        BINANCE_SYMBOL = _EV.BINANCE_SYMBOL
    else:
        INSTRUMENTS = list(_BTC_INSTRUMENTS)
        VOL_SPOT_NAME = "BTC-PERPETUAL"
        TICK_SIZE = 0.5
        CONTRACT_SIZE = 10.0
        MIN_ORDER_USD = 10.0
        SIM_CURRENCY = "BTC"
        SIM_DATABASE = db_arg or "deribit_btc"
        INDEX_NAME = "btc_usd"
        AS_EQUITY = 0.05
        AS_HARD_FRAC_OF_EQUITY = 0.35
        AS_SOFT_FRAC_OF_HARD = 0.6
        BINANCE_SYMBOL = "BTCUSDT"

    os.environ["DERIBIT_SIM_CURRENCY"] = SIM_CURRENCY
    os.environ["DERIBIT_SIM_DATABASE"] = SIM_DATABASE
    return SIM_CURRENCY


# Auto-configure when env already points at ETH (import-time for shared loaders).
if (os.environ.get("DERIBIT_SIM_CURRENCY") or "").strip().upper() == "ETH" or (
    os.environ.get("DERIBIT_SIM_DATABASE") or ""
).strip() == "deribit_eth":
    configure_sim_currency()


def load_dotenv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def parse_bbo(bids_json: str, asks_json: str) -> tuple[float, float] | None:
    try:
        bids = json.loads(bids_json)
        asks = json.loads(asks_json)
    except (TypeError, json.JSONDecodeError):
        return None
    if not bids or not asks:
        return None
    return float(bids[0]["price"]), float(asks[0]["price"])


def _ch_client(database: str = "deribit_btc"):
    from clickhouse_driver import Client

    env = load_dotenv(ENV_PATH)
    return Client(
        host=env["CLICKHOUSE_HOST"],
        port=int(env.get("CLICKHOUSE_PORT", "9000")),
        user=env["CLICKHOUSE_USER"],
        password=env["CLICKHOUSE_PASSWORD"],
        database=database,
        connect_timeout=5,
        settings={"receive_timeout": 600},
    )


def load_deribit(
    window_hours: float,
    *,
    database: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load Deribit BBO + trades. Default DB ``deribit_btc``; ETH → ``deribit_eth``."""
    db = (database or SIM_DATABASE or os.environ.get("DERIBIT_SIM_DATABASE") or "deribit_btc").strip()
    client = _ch_client(db)
    keys = [k for k, _ in INSTRUMENTS]
    key_to_name = dict(INSTRUMENTS)
    mx = client.execute(
        "SELECT max(received_at_ms) FROM book_snapshots "
        f"WHERE instrument_key IN {tuple(keys)}"
    )[0][0]
    if mx is None or int(mx) <= 0:
        raise RuntimeError(f"no book_snapshots for instruments in {db}")
    t0 = int(mx) - int(window_hours * 3600 * 1000)
    in_list = ", ".join(f"'{k}'" for k in keys)

    t_load = time.time()
    book_rows = client.execute(
        f"""
        SELECT
            instrument_key,
            intDiv(coalesce(exchange_ts_ms, received_at_ms), {BOOK_STRIDE_MS})
                * {BOOK_STRIDE_MS} AS ts,
            argMax(bids_json, coalesce(exchange_ts_ms, received_at_ms)) AS bids_json,
            argMax(asks_json, coalesce(exchange_ts_ms, received_at_ms)) AS asks_json
        FROM book_snapshots
        WHERE instrument_key IN ({in_list})
          AND received_at_ms > {t0}
          AND received_at_ms <= {int(mx)}
        GROUP BY instrument_key, ts
        ORDER BY ts
        """
    )
    trade_rows = client.execute(
        f"""
        SELECT instrument_key,
               coalesce(exchange_ts_ms, received_at_ms) AS ts,
               toFloat64(price) AS price,
               toFloat64(size) AS size,
               side
        FROM trades
        WHERE instrument_key IN ({in_list})
          AND received_at_ms > {t0}
          AND received_at_ms <= {int(mx)}
        ORDER BY ts
        """
    )
    books = []
    for ikey, ts, bj, aj in book_rows:
        name = key_to_name.get(str(ikey))
        if not name:
            continue
        bbo = parse_bbo(bj, aj)
        if bbo is None:
            continue
        bid, ask = bbo
        books.append(
            {
                "ts_ms": int(ts),
                "instrument": name,
                "bid": bid,
                "ask": ask,
                "mid": 0.5 * (bid + ask),
            }
        )
    trades = [
        {
            "ts_ms": int(ts),
            "instrument": key_to_name.get(str(ikey), str(ikey)),
            "price": float(px),
            "size": float(sz),
            "side": str(side),
        }
        for ikey, ts, px, sz, side in trade_rows
        if str(ikey) in key_to_name
    ]
    meta = {
        "t0_ms": t0,
        "t1_ms": int(mx),
        "window_hours": window_hours,
        "load_s": time.time() - t_load,
        "database": db,
        "currency": SIM_CURRENCY,
        "source": (
            f"ClickHouse {db} ({len(INSTRUMENTS)} names, last {window_hours:g}h)"
        ),
    }
    books_df = pd.DataFrame(books)
    trades_df = pd.DataFrame(trades)
    if books_df.empty:
        books_df = pd.DataFrame(columns=["ts_ms", "instrument", "bid", "ask", "mid"])
    if trades_df.empty:
        trades_df = pd.DataFrame(
            columns=["ts_ms", "instrument", "price", "size", "side"]
        )
    if books_df.empty:
        raise RuntimeError(
            f"no parseable book rows in {db} for window ending at {int(mx)}"
        )
    return books_df, trades_df, meta


def load_binance_mids(t0_ms: int, t1_ms: int) -> tuple[pd.DataFrame, dict]:
    """Downsampled Binance USDM mid (BTCUSDT default; ETHUSDT when currency=ETH)."""
    client = _ch_client("binance")
    t_load = time.time()
    sym = BINANCE_SYMBOL
    try:
        rows = client.execute(
            f"""
            SELECT
                intDiv(coalesce(exchange_ts_ms, received_at_ms), {BINANCE_STRIDE_MS})
                    * {BINANCE_STRIDE_MS} AS ts,
                avg(
                    (
                        JSONExtractFloat(bids_json, 1, 'price')
                        + JSONExtractFloat(asks_json, 1, 'price')
                    ) / 2
                ) AS mid
            FROM book_snapshots
            WHERE symbol = '{sym}'
              AND received_at_ms > {int(t0_ms)}
              AND received_at_ms <= {int(t1_ms)}
            GROUP BY ts
            HAVING mid > 0
            ORDER BY ts
            """
        )
    except Exception as exc:  # noqa: BLE001
        return pd.DataFrame(columns=["ts_ms", "mid"]), {
            "status": "blocked",
            "blocker": f"{type(exc).__name__}: {exc}",
            "load_s": time.time() - t_load,
        }
    if not rows:
        return pd.DataFrame(columns=["ts_ms", "mid"]), {
            "status": "blocked",
            "blocker": f"no {sym} book_snapshots in [{t0_ms},{t1_ms}]",
            "load_s": time.time() - t_load,
        }
    df = pd.DataFrame({"ts_ms": [int(r[0]) for r in rows], "mid": [float(r[1]) for r in rows]})
    return df, {
        "status": "ok",
        "symbol": sym,
        "n": len(df),
        "load_s": time.time() - t_load,
        "source": f"ClickHouse binance.book_snapshots ({sym} mid)",
    }


@dataclass
class GridFill:
    ts_ms: int
    instrument: str
    side: str
    price: float
    size_usd: float
    size_btc: float
    layer: int
    position_btc: float
    portfolio_net_delta: float
    mid: float
    hedge: bool


def _scaled_bands(equity_btc: float) -> tuple[float, float]:
    hard = max(1e-9, float(equity_btc) * AS_HARD_FRAC_OF_EQUITY)
    soft = hard * AS_SOFT_FRAC_OF_HARD
    return soft, hard


def _mid_at(books_by_name: dict[str, pd.DataFrame], name: str, ts_ms: int) -> float | None:
    df = books_by_name.get(name)
    if df is None or df.empty:
        return None
    sub = df.loc[df["ts_ms"] <= ts_ms, "mid"]
    if sub.empty:
        return float(df["mid"].iloc[0])
    return float(sub.iloc[-1])


def _as_quote_layers(
    *,
    mid: float,
    fair_mid: float,
    bid: float,
    ask: float,
    tick: float,
    local_btc: float,
    net_delta: float,
    equity_btc: float,
    soft_btc: float,
    lim_long: float,
    lim_short: float,
    n_layers: int,
    sigma: float,
    fee_floor_bps: float,
    layer_step_bps: float,
) -> tuple[list[tuple[int, float, float]], list[tuple[int, float, float]]]:
    params = AS_INVENTORY.ReservationParams(
        gamma=AS_GAMMA, kappa=AS_KAPPA, horizon_s=AS_HORIZON_S
    )
    q = AS_INVENTORY.combined_inventory_q(local_btc, net_delta, equity_btc, soft_btc)
    T = float(params.horizon_years())
    r = AS_INVENTORY.reservation_price(fair_mid, q, sigma, T, params)
    half_bps = float(AS_INVENTORY.optimal_half_spread(sigma, T, fee_floor_bps, params))
    half_abs = abs(float(r if r else fair_mid)) * half_bps * 1e-4
    cfg = AS_LADDER.LadderConfig(
        max_layers=n_layers,
        layer_step_bps=layer_step_bps,
        size_growth=AS_SIZE_GROWTH,
        min_usd=10.0,
        contract_step=CONTRACT_SIZE,
    )
    qty0 = max(10.0 / mid, 1e-8)
    bids_raw = AS_LADDER.build_ladder(
        "buy", r, half_abs, tick, qty0, n_layers, lim_long, cfg
    )
    asks_raw = AS_LADDER.build_ladder(
        "sell", r, half_abs, tick, qty0, n_layers, lim_short, cfg
    )

    def _norm(layers, side: str) -> list[tuple[int, float, float]]:
        out: list[tuple[int, float, float]] = []
        for i, ly in enumerate(layers or []):
            px = float(ly.price)
            amt = float(getattr(ly, "amount", 10.0))
            layer_i = int(getattr(ly, "layer", i))
            if px <= 0 or amt <= 0:
                continue
            if side == "buy" and px > bid + 1e-9:
                px = min(px, bid)
            if side == "sell" and px < ask - 1e-9:
                px = max(px, ask)
            out.append((layer_i, px, amt))
        return out

    return _norm(bids_raw, "buy"), _norm(asks_raw, "sell")


def run_mm_sim_grid(
    books: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    quote_model: str = "as",
    max_layers: int = AS_LAYERS,
    equity_btc: float = AS_EQUITY,
    layer_step_bps: float = 1.0,
    requote_ms: int = REQUOTE_MS,
    binance_alpha: float = 0.0,
    bn_ts: np.ndarray | None = None,
    bn_mid: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    def _slack(mid: float) -> float:
        if FILL_SLACK_MODE == "off":
            return 0.0
        return default_fee_floor_slack_ticks(
            mid, TICK_SIZE, half_spread_bps=FILL_SLACK_BPS, pad_ticks=FILL_SLACK_PAD_TICKS
        )

    soft, hard = _scaled_bands(equity_btc)
    names = sorted(set(books["instrument"].unique()) | set(trades["instrument"].unique()))
    n_inst = max(1, len(names))
    quote_model = quote_model.lower().strip()

    fees = FeeSchedule()
    cfg = EngineConfig(
        max_net_delta_btc=hard,
        max_position_btc=0.0,
        max_layers=max(1, int(max_layers)),
        fees=fees,
        mkt_impact=fees.effective_half_spread(MKT_IMPACT),
    )
    eng = MarketMakerEngine(cfg)
    metas = {
        n: InstrumentMeta(instrument_name=n, tick_size=TICK_SIZE, contract_size=CONTRACT_SIZE)
        for n in names
    }
    eng.ensure_symbols(names)
    for n in names:
        seed = float(books.loc[books["instrument"] == n, "mid"].iloc[0])
        for _ in range(cfg.bb_window + 5):
            eng._bb[n].update(seed)

    events: list[tuple] = []
    for r in books.itertuples(index=False):
        events.append((int(r.ts_ms), 0, str(r.instrument), float(r.bid), float(r.ask), float(r.mid)))
    for r in trades.itertuples(index=False):
        events.append((int(r.ts_ms), 1, str(r.instrument), float(r.price), float(r.size), str(r.side)))
    events.sort(key=lambda e: (e[0], e[1], e[2]))

    pos = {n: 0.0 for n in names}
    cash = 0.0
    last_quote_ts = {n: -10**18 for n in names}
    q_bids: dict[str, list[tuple[int, float, float]]] = {n: [] for n in names}
    q_asks: dict[str, list[tuple[int, float, float]]] = {n: [] for n in names}
    last_mid = {n: float(books.loc[books["instrument"] == n, "mid"].iloc[0]) for n in names}
    last_reason = {n: "" for n in names}
    last_mode = "ok"
    fills: list[GridFill] = []
    path = []
    n_quote_attempts = 0
    n_hard_fuse = 0
    n_bn_used = 0

    def net_delta() -> float:
        return float(sum(pos.values()))

    fee_floor_bps = float(
        getattr(cfg.fees, "min_half_spread_bps", None)
        or getattr(cfg.fees, "maker_fee_bps", 0.0)
        or 0.0
    )
    has_bn = bn_ts is not None and bn_mid is not None and len(bn_ts) > 0

    for ev in events:
        ts, kind, name = ev[0], ev[1], ev[2]
        if name not in metas:
            continue
        if kind == 0:
            _, _, _, bid, ask, mid = ev
            last_mid[name] = mid
            if ts - last_quote_ts[name] >= requote_ms:
                n_quote_attempts += 1
                now = datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
                mids = {n: last_mid[n] for n in names}
                vol_spot = float(last_mid.get(VOL_SPOT_NAME, mid))
                eng.update_vol_from_mids(spot=vol_spot, mids=mids, now=now)
                net = net_delta()
                intent = eng.compute_quotes(
                    metas[name],
                    bid=bid,
                    ask=ask,
                    spot=mid,
                    equity_btc=equity_btc,
                    position_size=pos[name],
                    n_instruments=n_inst,
                    portfolio_net_delta_btc=net,
                    now=now,
                )
                last_quote_ts[name] = ts
                last_reason[name] = intent.reason
                last_mode = intent.reason
                if intent.reason in ("max_net_delta",) or intent.flatten_required:
                    n_hard_fuse += 1
                if intent.no_trade or intent.cancel_all or intent.flatten_required:
                    q_bids[name] = []
                    q_asks[name] = []
                elif quote_model == "as":
                    sigma = float(eng.vols.get("btc", eng.vols.get(name, cfg.vol_prior)))
                    lim_l = max(0.0, equity_btc / n_inst - max(0.0, pos[name]))
                    lim_s = max(0.0, equity_btc / n_inst + min(0.0, pos[name]))
                    bn = None
                    if has_bn and float(binance_alpha) > 0.0:
                        bn = asof_mid(ts, bn_ts, bn_mid)  # type: ignore[arg-type]
                        if bn is not None:
                            n_bn_used += 1
                    fair = blend_fair_mid(mid, bn, alpha=float(binance_alpha))
                    qb, qa = _as_quote_layers(
                        mid=mid,
                        fair_mid=fair,
                        bid=bid,
                        ask=ask,
                        tick=TICK_SIZE,
                        local_btc=pos[name],
                        net_delta=net,
                        equity_btc=equity_btc,
                        soft_btc=soft,
                        lim_long=lim_l,
                        lim_short=lim_s,
                        n_layers=cfg.max_layers,
                        sigma=sigma,
                        fee_floor_bps=fee_floor_bps,
                        layer_step_bps=layer_step_bps,
                    )
                    if intent.reason == "hedge_mode":
                        if not intent.bids:
                            qb = []
                        if not intent.asks:
                            qa = []
                    q_bids[name], q_asks[name] = qb, qa
                else:
                    q_bids[name] = [
                        (int(ly.layer), float(ly.price), float(ly.amount)) for ly in intent.bids
                    ]
                    q_asks[name] = [
                        (int(ly.layer), float(ly.price), float(ly.amount)) for ly in intent.asks
                    ]
            net = net_delta()
            path.append(
                {
                    "ts_ms": ts,
                    "instrument": name,
                    "mid": mid,
                    "portfolio_net_delta": net,
                    "pnl_usd": cash + sum(pos[n] * last_mid[n] for n in names),
                    "reason": last_reason[name],
                    "mode": last_mode,
                }
            )
        else:
            _, _, _, px, sz, side = ev
            net_before = net_delta()
            if side == "buy" and q_asks[name]:
                rem = float(sz)
                new_asks: list[tuple[int, float, float]] = []
                for layer_i, qpx, qamt in sorted(q_asks[name], key=lambda x: x[1]):
                    if rem <= 1e-12:
                        new_asks.append((layer_i, qpx, qamt))
                        continue
                    if not aggressor_hits_quote(
                        trade_side=side,
                        trade_px=px,
                        quote_px=qpx,
                        tick=TICK_SIZE,
                        slack_ticks=_slack(last_mid[name]),
                    ):
                        new_asks.append((layer_i, qpx, qamt))
                        continue
                    fill_usd = min(rem, qamt)
                    btc = fill_usd / qpx
                    pos[name] -= btc
                    cash += fill_usd
                    rem -= fill_usd
                    fills.append(
                        GridFill(
                            ts,
                            name,
                            "sell",
                            qpx,
                            fill_usd,
                            btc,
                            layer_i,
                            pos[name],
                            net_delta(),
                            last_mid[name],
                            net_before > 0,
                        )
                    )
                    left = qamt - fill_usd
                    if left > 1e-9:
                        new_asks.append((layer_i, qpx, left))
                q_asks[name] = new_asks
            elif side == "sell" and q_bids[name]:
                rem = float(sz)
                new_bids: list[tuple[int, float, float]] = []
                for layer_i, qpx, qamt in sorted(q_bids[name], key=lambda x: -x[1]):
                    if rem <= 1e-12:
                        new_bids.append((layer_i, qpx, qamt))
                        continue
                    if not aggressor_hits_quote(
                        trade_side=side,
                        trade_px=px,
                        quote_px=qpx,
                        tick=TICK_SIZE,
                        slack_ticks=_slack(last_mid[name]),
                    ):
                        new_bids.append((layer_i, qpx, qamt))
                        continue
                    fill_usd = min(rem, qamt)
                    btc = fill_usd / qpx
                    pos[name] += btc
                    cash -= fill_usd
                    rem -= fill_usd
                    fills.append(
                        GridFill(
                            ts,
                            name,
                            "buy",
                            qpx,
                            fill_usd,
                            btc,
                            layer_i,
                            pos[name],
                            net_delta(),
                            last_mid[name],
                            net_before < 0,
                        )
                    )
                    left = qamt - fill_usd
                    if left > 1e-9:
                        new_bids.append((layer_i, qpx, left))
                q_bids[name] = new_bids

    path_df = pd.DataFrame(path)
    fill_df = pd.DataFrame([f.__dict__ for f in fills])
    summary = {
        "status": "ok",
        "quote_model": quote_model,
        "max_layers": int(max_layers),
        "equity_btc": float(equity_btc),
        "layer_step_bps": float(layer_step_bps),
        "binance_alpha": float(binance_alpha),
        "n_bn_fair_lookups": n_bn_used,
        "soft_band": soft,
        "hard_band": hard,
        "n_names": n_inst,
        "n_fills": len(fills),
        "final_net_delta": net_delta(),
        "final_pnl_usd": cash + sum(pos[n] * last_mid[n] for n in names),
        "n_quote_attempts": n_quote_attempts,
        "n_hard_fuse": n_hard_fuse,
        "hard_fuse_rate": (n_hard_fuse / n_quote_attempts) if n_quote_attempts else 0.0,
    }
    return path_df, fill_df, summary


def compute_grid_metrics(
    path_df: pd.DataFrame,
    fill_df: pd.DataFrame,
    books: pd.DataFrame,
    summary: dict,
    horizons_s: tuple[float, ...] = AS_MARKOUT_HORIZONS_S,
) -> dict:
    out = dict(summary)
    if summary.get("status") != "ok":
        return out
    out["maker_pnl_usd"] = float(summary.get("final_pnl_usd", 0.0))
    if path_df is None or path_df.empty:
        out.update(
            {
                "max_abs_net_delta": 0.0,
                "inventory_tw_abs": 0.0,
                "fills_by_layer": {},
                "markout_5s_by_layer": {},
                "markout_5s_usd": float("nan"),
                "markout_adj_pnl_usd": float(summary.get("final_pnl_usd", 0.0)),
                "l_ge1_share": 0.0,
            }
        )
        return out

    net = path_df.sort_values("ts_ms")["portfolio_net_delta"].astype(float)
    out["max_abs_net_delta"] = float(net.abs().max()) if len(net) else 0.0
    ts = path_df.sort_values("ts_ms")["ts_ms"].astype(int).values
    abs_net = net.values
    if len(ts) >= 2:
        dt = np.diff(ts.astype(float))
        dt = np.clip(dt, 0.0, None)
        tw = float(np.sum(np.abs(abs_net[:-1]) * dt) / max(dt.sum(), 1.0))
    else:
        tw = float(np.abs(abs_net[0])) if len(abs_net) else 0.0
    out["inventory_tw_abs"] = tw

    fills_by_layer: dict[int, int] = {}
    if fill_df is not None and len(fill_df) and "layer" in fill_df.columns:
        fills_by_layer = {
            int(k): int(v) for k, v in fill_df["layer"].value_counts().to_dict().items()
        }
    out["fills_by_layer"] = dict(sorted(fills_by_layer.items()))
    n_fills = int(len(fill_df)) if fill_df is not None else 0
    n_deep = sum(v for k, v in fills_by_layer.items() if int(k) >= 1)
    out["l_ge1_share"] = (n_deep / n_fills) if n_fills else 0.0

    books_by_name = {n: g.sort_values("ts_ms") for n, g in books.groupby("instrument")}
    markouts: dict[float, list[float]] = {h: [] for h in horizons_s}
    markouts_by_layer: dict[int, list[float]] = {}
    if fill_df is not None and len(fill_df):
        for r in fill_df.itertuples(index=False):
            for h in horizons_s:
                mid_h = _mid_at(books_by_name, str(r.instrument), int(r.ts_ms + h * 1000))
                if mid_h is None:
                    continue
                if r.side == "buy":
                    m = (mid_h - float(r.price)) * float(r.size_btc)
                else:
                    m = (float(r.price) - mid_h) * float(r.size_btc)
                markouts[h].append(m)
                if abs(h - 5.0) < 1e-12:
                    markouts_by_layer.setdefault(int(r.layer), []).append(m)

    def _mean(xs: list[float]) -> float:
        return float(np.mean(xs)) if xs else float("nan")

    out["markout_1s_usd"] = _mean(markouts.get(1.0, []))
    out["markout_5s_usd"] = _mean(markouts.get(5.0, []))
    out["markout_5s_by_layer"] = {
        int(k): _mean(v) for k, v in sorted(markouts_by_layer.items())
    }
    adj = float(out["maker_pnl_usd"])
    if fill_df is not None and len(fill_df) and markouts.get(5.0):
        adj = adj - float(np.sum(markouts[5.0]))
    out["markout_adj_pnl_usd"] = adj
    return out


def _split_holdout(
    books: pd.DataFrame, trades: pd.DataFrame, frac: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if books is None or books.empty or "ts_ms" not in books.columns:
        raise RuntimeError("holdout split requires non-empty books with ts_ms")
    t_min = int(books["ts_ms"].min())
    t_max = int(books["ts_ms"].max())
    if trades is not None and not trades.empty and "ts_ms" in trades.columns:
        t_min = int(min(t_min, trades["ts_ms"].min()))
        t_max = int(max(t_max, trades["ts_ms"].max()))
    cut = t_min + int((t_max - t_min) * frac)
    return (
        books[books["ts_ms"] < cut],
        trades[trades["ts_ms"] < cut] if (trades is not None and not trades.empty and "ts_ms" in trades.columns) else trades.iloc[0:0],
        books[books["ts_ms"] >= cut],
        trades[trades["ts_ms"] >= cut] if (trades is not None and not trades.empty and "ts_ms" in trades.columns) else trades.iloc[0:0],
    )


def evaluate_layer_step_gate(rows: list[dict]) -> dict:
    """Prefer step 2.0 vs 1.0 under written criteria."""
    by_step = {float(r["layer_step_bps"]): r for r in rows}
    base = by_step.get(1.0)
    cand = by_step.get(2.0)
    if base is None or cand is None:
        return {"decision": "pending", "reason": "missing step 1.0 or 2.0 row"}

    pnl_ok = float(cand["markout_adj_pnl_usd"]) >= float(base["markout_adj_pnl_usd"])
    # L≥1 markout improves (lower adverse = better) OR L≥1 share drops w/o fills -25%
    base_l1_mo = (base.get("markout_5s_by_layer") or {}).get(1)
    cand_l1_mo = (cand.get("markout_5s_by_layer") or {}).get(1)
    markout_improves = False
    if base_l1_mo is not None and cand_l1_mo is not None:
        if np.isfinite(base_l1_mo) and np.isfinite(cand_l1_mo):
            markout_improves = float(cand_l1_mo) < float(base_l1_mo)

    share_drop = float(cand.get("l_ge1_share", 0.0)) < float(base.get("l_ge1_share", 0.0))
    fills_ok = float(cand.get("n_fills", 0)) >= 0.75 * float(base.get("n_fills", 0))
    depth_ok = markout_improves or (share_drop and fills_ok)

    inv_ok = float(cand.get("inventory_tw_abs", 0.0)) <= 1.2 * float(
        base.get("inventory_tw_abs", 0.0)
    )

    prefer_2 = bool(pnl_ok and depth_ok and inv_ok)
    reasons = [
        f"adj_pnl 2.0 {cand['markout_adj_pnl_usd']:.4f} "
        f"{'≥' if pnl_ok else '<'} 1.0 {base['markout_adj_pnl_usd']:.4f}",
        f"L≥1 markout improve={markout_improves} share_drop={share_drop} "
        f"fills_ok={fills_ok} → depth_ok={depth_ok}",
        f"inv_TW 2.0 {cand['inventory_tw_abs']:.6g} "
        f"{'≤' if inv_ok else '>'} 1.2× 1.0 {base['inventory_tw_abs']:.6g}",
    ]
    # Also report 2.5 diagnostically
    s25 = by_step.get(2.5)
    note_25 = None
    if s25 is not None:
        note_25 = (
            f"step 2.5 adj={s25['markout_adj_pnl_usd']:.4f} "
            f"fills={s25['n_fills']} inv_TW={s25['inventory_tw_abs']:.6g}"
        )
    return {
        "decision": "PASS" if prefer_2 else "FAIL",
        "prefer_step": 2.0 if prefer_2 else 1.0,
        "reason": "; ".join(reasons),
        "note_2_5": note_25,
        "base": base,
        "cand": cand,
    }


def _fmt_row(r: dict) -> str:
    return (
        f"step={r.get('layer_step_bps')} α={r.get('binance_alpha')} "
        f"adj={r.get('markout_adj_pnl_usd'):.4f} pnl={r.get('maker_pnl_usd'):.4f} "
        f"fills={r.get('n_fills')} by_L={r.get('fills_by_layer')} "
        f"mo5_L={r.get('markout_5s_by_layer')} "
        f"L≥1%={r.get('l_ge1_share'):.3f} "
        f"inv_TW={r.get('inventory_tw_abs'):.6g} max|net|={r.get('max_abs_net_delta'):.6g} "
        f"fuse={r.get('hard_fuse_rate'):.4f}"
    )


def main() -> int:
    print("=== Deribit MM sim experiments (LIVE untouched) ===")
    print("loading deribit…")
    books, trades, dmeta = load_deribit(WINDOW_HOURS)
    assert len(books) and len(trades)
    t0 = datetime.fromtimestamp(books["ts_ms"].iloc[0] / 1000, tz=timezone.utc)
    t1 = datetime.fromtimestamp(books["ts_ms"].iloc[-1] / 1000, tz=timezone.utc)
    print(
        f"DATA: {dmeta['source']} books={len(books):,} trades={len(trades):,} "
        f"window {t0} → {t1} load={dmeta['load_s']:.1f}s"
    )

    _, _, b_hold, t_hold = _split_holdout(books, trades, AS_HOLDOUT_FRAC)
    print(f"holdout books={len(b_hold):,} trades={len(t_hold):,}")

    print("loading binance BTCUSDT mids…")
    bn_df, bn_meta = load_binance_mids(dmeta["t0_ms"], dmeta["t1_ms"])
    print("binance:", bn_meta)
    bn_ts = bn_df["ts_ms"].to_numpy(dtype=np.int64) if len(bn_df) else None
    bn_mid_arr = bn_df["mid"].to_numpy(dtype=float) if len(bn_df) else None
    bn_ok = bn_meta.get("status") == "ok"

    # ---- Experiment A: layer_step sweep (Deribit mid, α=0) ----
    print("\n=== Experiment A: layer_step sweep ===")
    a_rows: list[dict] = []
    for step in LAYER_STEPS:
        t0r = time.time()
        path_h, fill_h, summ = run_mm_sim_grid(
            b_hold,
            t_hold,
            quote_model="as",
            max_layers=AS_LAYERS,
            equity_btc=AS_EQUITY,
            layer_step_bps=step,
            binance_alpha=0.0,
        )
        met = compute_grid_metrics(path_h, fill_h, b_hold, summ)
        met["split"] = "holdout"
        met["experiment"] = "A"
        a_rows.append(met)
        print(f"  [{time.time()-t0r:.1f}s] {_fmt_row(met)}")

    gate_a = evaluate_layer_step_gate(a_rows)
    print("LAYER STEP GATE:", gate_a["decision"], "| prefer", gate_a["prefer_step"])
    print(" ", gate_a["reason"])
    if gate_a.get("note_2_5"):
        print(" ", gate_a["note_2_5"])

    winner_step = float(gate_a["prefer_step"])

    # ---- Experiment B: Binance fair mid ----
    print("\n=== Experiment B: Binance USDM fair mid ===")
    b_rows: list[dict] = []
    if not bn_ok:
        print("BLOCKED:", bn_meta.get("blocker"))
        b_verdict = "blocked"
    else:
        for alpha in BINANCE_ALPHAS:
            label = {0.0: "deribit_mid", 0.5: "blend_0.5", 1.0: "binance_mid"}[alpha]
            t0r = time.time()
            path_h, fill_h, summ = run_mm_sim_grid(
                b_hold,
                t_hold,
                quote_model="as",
                max_layers=AS_LAYERS,
                equity_btc=AS_EQUITY,
                layer_step_bps=winner_step,
                binance_alpha=alpha,
                bn_ts=bn_ts,
                bn_mid=bn_mid_arr,
            )
            met = compute_grid_metrics(path_h, fill_h, b_hold, summ)
            met["split"] = "holdout"
            met["experiment"] = "B"
            met["fair_mid_label"] = label
            b_rows.append(met)
            print(f"  [{time.time()-t0r:.1f}s] {label}: {_fmt_row(met)}")

        by_label = {r["fair_mid_label"]: r for r in b_rows}
        base = by_label["deribit_mid"]
        bn = by_label["binance_mid"]
        bl = by_label["blend_0.5"]
        best = max(b_rows, key=lambda r: float(r["markout_adj_pnl_usd"]))
        if best["fair_mid_label"] == "deribit_mid":
            b_verdict = "worse"  # neither BN mode beats baseline
            # refine: if both worse
            if (
                float(bn["markout_adj_pnl_usd"]) <= float(base["markout_adj_pnl_usd"])
                and float(bl["markout_adj_pnl_usd"]) <= float(base["markout_adj_pnl_usd"])
            ):
                b_verdict = "worse"
            else:
                b_verdict = "better"
        else:
            b_verdict = "better"
        print(
            f"VERDICT Binance mid: {b_verdict} "
            f"(best={best['fair_mid_label']} adj={best['markout_adj_pnl_usd']:.4f}; "
            f"baseline deribit adj={base['markout_adj_pnl_usd']:.4f})"
        )

    # ---- Write docs ----
    out_md = REPO / "research" / "LAYER_STEP_SWEEP.md"
    lines = [
        "# Layer step sweep + Binance fair mid (sim only)",
        "",
        f"**Run:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} "
        f"(script `research/run_layer_step_binance_mid.py`; no nbconvert).",
        "",
        "**LIVE unchanged** — no systemd / live drop-in / live order changes.",
        "",
        "## Data",
        "",
        f"- {dmeta['source']}",
        f"- Window: `{t0}` → `{t1}` (UTC)",
        f"- books={len(books):,} trades={len(trades):,}; holdout frac={AS_HOLDOUT_FRAC}",
        f"- holdout books={len(b_hold):,} trades={len(t_hold):,}",
        f"- Binance: {bn_meta}",
        "",
        "## Freeze (A + B)",
        "",
        f"- `QUOTE_MODEL=as`, layers={AS_LAYERS}, equity={AS_EQUITY}, "
        f"γ={AS_GAMMA}, κ={AS_KAPPA}, T=7d",
        f"- `FILL_SLACK_MODE={FILL_SLACK_MODE}` ({FILL_SLACK_BPS} bps + pad)",
        "",
        "## Experiment A — `AS_LAYER_STEP_BPS` ∈ {1.0, 2.0, 2.5}",
        "",
        "| step | markout_adj_pnl | maker_pnl | fills | fills_by_layer | "
        "mean 5s mo by layer | L≥1 share | inv_TW | max\\|net\\| | fuse |",
        "|------|-----------------|-----------|-------|----------------|"
        "---------------------|----------|--------|-----------|------|",
    ]
    for r in a_rows:
        lines.append(
            f"| {r['layer_step_bps']} | {r['markout_adj_pnl_usd']:.4f} | "
            f"{r['maker_pnl_usd']:.4f} | {r['n_fills']} | `{r['fills_by_layer']}` | "
            f"`{r['markout_5s_by_layer']}` | {r['l_ge1_share']:.3f} | "
            f"{r['inventory_tw_abs']:.6g} | {r['max_abs_net_delta']:.6g} | "
            f"{r['hard_fuse_rate']:.4f} |"
        )
    lines += [
        "",
        f"**Gate (prefer 2.0 vs 1.0):** **{gate_a['decision']}** — prefer step "
        f"**{gate_a['prefer_step']}**",
        "",
        f"- {gate_a['reason']}",
    ]
    if gate_a.get("note_2_5"):
        lines.append(f"- Diagnostic: {gate_a['note_2_5']}")
    lines += [
        "",
        "## Experiment B — Binance USDM mid as fair / reservation mid",
        "",
        "Sim-only: reservation uses `blend_fair_mid(deribit, binance, α)` via "
        "`deribit_mm.strategy.sim_fair_mid`. Deribit BBO still used for fill matching "
        f"and quote clamps. Layer step = winner of A ({winner_step}).",
        "",
    ]
    if not bn_ok:
        lines += [
            f"**Verdict: blocked** — {bn_meta.get('blocker')}",
            "",
            "Loader stub: `load_binance_mids()` in this script; no invented mids.",
            "",
        ]
    else:
        lines += [
            "| fair mid | α | markout_adj_pnl | maker_pnl | fills | fills_by_layer | "
            "inv_TW | max\\|net\\| | fuse | bn lookups |",
            "|----------|---|-----------------|-----------|-------|----------------|"
            "--------|-----------|------|------------|",
        ]
        for r in b_rows:
            lines.append(
                f"| {r['fair_mid_label']} | {r['binance_alpha']} | "
                f"{r['markout_adj_pnl_usd']:.4f} | {r['maker_pnl_usd']:.4f} | "
                f"{r['n_fills']} | `{r['fills_by_layer']}` | "
                f"{r['inventory_tw_abs']:.6g} | {r['max_abs_net_delta']:.6g} | "
                f"{r['hard_fuse_rate']:.4f} | {r.get('n_bn_fair_lookups', 0)} |"
            )
        lines += [
            "",
            f"**Verdict: {b_verdict}** (holdout markout-adj PnL vs Deribit-mid AS).",
            "",
        ]

    lines += [
        "## Code",
        "",
        "- Helper: `lab/quant/.../deribit_mm/strategy/sim_fair_mid.py`",
        "- Runner: `research/run_layer_step_binance_mid.py`",
        "- Tests: `tests/test_sim_fair_mid.py`",
        "",
        "## Explicit non-goals",
        "",
        "- LIVE `QUOTE_MODEL` / `MAX_LAYERS` / systemd drop-ins",
        "- Commits unless requested",
        "",
    ]
    out_md.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {out_md}")

    # Append short pointer to AS_MULTILEVEL_SIM.md
    as_doc = REPO / "research" / "AS_MULTILEVEL_SIM.md"
    pointer = (
        "\n## Follow-up: layer step + Binance fair mid\n\n"
        f"See [`LAYER_STEP_SWEEP.md`](LAYER_STEP_SWEEP.md) "
        f"({datetime.now(timezone.utc).date()}). "
        f"Layer-step gate **{gate_a['decision']}** (prefer {gate_a['prefer_step']}); "
        f"Binance mid **{b_verdict}**. **LIVE unchanged.**\n"
    )
    text = as_doc.read_text()
    if "LAYER_STEP_SWEEP.md" not in text:
        as_doc.write_text(text.rstrip() + "\n" + pointer)
        print(f"Appended pointer to {as_doc}")

    print("\nDONE. LIVE unchanged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
