"""Tick-bin naked POC / HVN tracker (research core).

Builds a volume profile on **venue tick-size bins** (not equal-width price
ranges, not time klines).  POC = max-volume tick; HVNs = significant local
volume maxima.  Nodes stay **naked** (unmitigated) until price tags them,
then emit lifecycle events.

Design notes
------------
- Adapted from ``stink_quoter.strategy.profile`` local-maxima HVN logic and
  the nPOC fill semantics in tv_research ``untested_zones`` (point zone hit
  when price intersects the level).  Deliberately **no** Cython /
  ``tv_research`` import — that VP is bar-lookback + equal ``n_bins``.
- Pure functions + a small streaming tracker.  No I/O, no ClickHouse.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Callable, Iterable, Literal, Sequence

NodeKind = Literal["poc", "hvn"]
EventKind = Literal["born", "mitigated"]


class TouchMode(str, Enum):
    """How a naked node becomes mitigated."""

    TRADE = "trade"
    """Aggressor trade price lands on the node's tick bin."""

    MID_WITHIN_1TICK = "mid_within_1tick"
    """Reference mid within one tick of the node price."""


@dataclass(frozen=True, slots=True)
class TradeTick:
    """One public trade print."""

    ts: float
    price: float
    size: float
    side: str | None = None  # "buy" / "sell" / None — unused by core, kept for feeds


@dataclass(frozen=True, slots=True)
class TickBin:
    """One tick-aligned volume node in a profile snapshot."""

    tick_index: int
    price: float
    volume: float


@dataclass(frozen=True, slots=True)
class TickVolumeProfile:
    """Histogram of volume by tick index (sorted ascending by price)."""

    tick_size: float
    bins: tuple[TickBin, ...]
    total_volume: float

    def volume_at_tick(self, tick_index: int) -> float:
        for b in self.bins:
            if b.tick_index == tick_index:
                return b.volume
        return 0.0


@dataclass(frozen=True, slots=True)
class VolumeNode:
    """Identified POC or HVN inside a profile."""

    tick_index: int
    price: float
    volume: float
    kind: NodeKind


@dataclass(frozen=True, slots=True)
class NakedNode:
    """A live naked (or recently mitigated) POC/HVN level."""

    node_id: int
    tick_index: int
    price: float
    volume: float
    kind: NodeKind
    born_ts: float
    mitigated: bool = False
    mitigated_ts: float | None = None


@dataclass(frozen=True, slots=True)
class NodeEvent:
    """Lifecycle event for a naked node."""

    kind: EventKind
    node: NakedNode
    ts: float
    hit_price: float | None = None


@dataclass(frozen=True, slots=True)
class NakedPocConfig:
    """Knobs for tick-profile + naked lifecycle."""

    tick_size: float
    lookback_trades: int = 200
    """Rolling trade count used to build each profile snapshot."""

    top_hvn: int = 3
    """Max HVNs kept in addition to the POC (POC always included once)."""

    hvn_min_frac_of_poc: float = 0.25
    """Local peak must have volume ≥ this × POC volume to count as HVN."""

    touch_mode: TouchMode = TouchMode.TRADE
    snapshot_every_trades: int = 200
    """Mint naked nodes from the rolling profile every N trades (≥ lookback)."""

    def __post_init__(self) -> None:
        ts = float(self.tick_size)
        if not math.isfinite(ts) or ts <= 0.0:
            raise ValueError(f"tick_size must be > 0, got {self.tick_size!r}")
        lb = max(1, int(self.lookback_trades))
        top = max(0, int(self.top_hvn))
        frac = float(self.hvn_min_frac_of_poc)
        if not math.isfinite(frac) or frac < 0.0:
            frac = 0.0
        every = max(1, int(self.snapshot_every_trades))
        object.__setattr__(self, "tick_size", ts)
        object.__setattr__(self, "lookback_trades", lb)
        object.__setattr__(self, "top_hvn", top)
        object.__setattr__(self, "hvn_min_frac_of_poc", frac)
        object.__setattr__(self, "snapshot_every_trades", every)
        if not isinstance(self.touch_mode, TouchMode):
            object.__setattr__(self, "touch_mode", TouchMode(str(self.touch_mode)))


# ---------------------------------------------------------------------------
# Pure tick-bin helpers
# ---------------------------------------------------------------------------


def price_to_tick_index(price: float, tick_size: float) -> int:
    """Nearest tick index for ``price`` (half-up via floor(x+0.5))."""
    return int(math.floor(float(price) / float(tick_size) + 0.5))


def tick_index_to_price(tick_index: int, tick_size: float) -> float:
    return float(tick_index) * float(tick_size)


def tags_node(
    *,
    node_price: float,
    tick_size: float,
    trade_price: float | None,
    mid: float | None,
    mode: TouchMode,
) -> bool:
    """Return True if the reference print/mid mitigates ``node_price``."""
    ts = float(tick_size)
    if ts <= 0.0:
        return False
    if mode is TouchMode.TRADE:
        if trade_price is None or not math.isfinite(float(trade_price)):
            return False
        return price_to_tick_index(float(trade_price), ts) == price_to_tick_index(
            float(node_price), ts
        )
    # MID_WITHIN_1TICK
    if mid is None or not math.isfinite(float(mid)):
        return False
    return abs(float(mid) - float(node_price)) <= ts + 1e-12


def build_tick_volume_profile(
    prices: Sequence[float],
    volumes: Sequence[float] | None = None,
    *,
    tick_size: float,
) -> TickVolumeProfile:
    """Accumulate volume into tick-size bins.

    Parameters
    ----------
    prices, volumes
        Parallel trade arrays.  If ``volumes`` is None, each print counts as 1.
    tick_size
        Venue minimum price increment (bin width).
    """
    ts = float(tick_size)
    if ts <= 0.0:
        raise ValueError("tick_size must be > 0")
    if not prices:
        return TickVolumeProfile(tick_size=ts, bins=(), total_volume=0.0)

    if volumes is None:
        vols: list[float] = [1.0] * len(prices)
    else:
        vols = [max(0.0, float(v)) for v in volumes]
        n = min(len(prices), len(vols))
        prices = list(prices)[:n]
        vols = vols[:n]

    hist: dict[int, float] = {}
    total = 0.0
    for p, v in zip(prices, vols):
        if p is None or not math.isfinite(float(p)) or float(p) <= 0.0:
            continue
        if v <= 0.0 or not math.isfinite(v):
            continue
        idx = price_to_tick_index(float(p), ts)
        hist[idx] = hist.get(idx, 0.0) + v
        total += v

    if not hist:
        return TickVolumeProfile(tick_size=ts, bins=(), total_volume=0.0)

    # Contiguous tick span so local-maxima HVNs are spatial (empty ticks = 0).
    lo_i = min(hist)
    hi_i = max(hist)
    bins = tuple(
        TickBin(
            tick_index=i,
            price=tick_index_to_price(i, ts),
            volume=hist.get(i, 0.0),
        )
        for i in range(lo_i, hi_i + 1)
    )
    return TickVolumeProfile(tick_size=ts, bins=bins, total_volume=total)


def _local_maxima_indices(volumes: Sequence[float]) -> list[int]:
    """Indices of local peaks (strict left, weak right); mirrors stink_quoter.

    Endpoints count as peaks when they dominate their single neighbor — needed
    for HVNs that sit at the edge of the occupied tick span.
    """
    n = len(volumes)
    if n == 0:
        return []
    if n == 1:
        return [0] if volumes[0] > 0.0 else []
    if n == 2:
        if volumes[0] >= volumes[1] and volumes[0] > 0.0:
            return [0]
        if volumes[1] > volumes[0] and volumes[1] > 0.0:
            return [1]
        return [int(max(range(n), key=lambda i: volumes[i]))]

    out: list[int] = []
    if volumes[0] > volumes[1] and volumes[0] > 0.0:
        out.append(0)
    for i in range(1, n - 1):
        if volumes[i] > volumes[i - 1] and volumes[i] >= volumes[i + 1] and volumes[i] > 0.0:
            out.append(i)
    if volumes[n - 1] > volumes[n - 2] and volumes[n - 1] > 0.0:
        out.append(n - 1)
    if not out:
        return [int(max(range(n), key=lambda i: volumes[i]))]
    return out


def identify_poc_hvns(
    profile: TickVolumeProfile,
    *,
    top_hvn: int = 3,
    hvn_min_frac_of_poc: float = 0.25,
) -> tuple[VolumeNode | None, tuple[VolumeNode, ...]]:
    """Return ``(poc, hvns)`` from a tick profile.

    POC is always the max-volume bin.  HVNs are local maxima ranked by volume,
    excluding the POC bin, capped at ``top_hvn`` and filtered by
    ``hvn_min_frac_of_poc * poc.volume``.
    """
    if not profile.bins:
        return None, ()

    bins = profile.bins
    vols = [b.volume for b in bins]
    poc_i = int(max(range(len(bins)), key=lambda i: bins[i].volume))
    poc_bin = bins[poc_i]
    poc = VolumeNode(
        tick_index=poc_bin.tick_index,
        price=poc_bin.price,
        volume=poc_bin.volume,
        kind="poc",
    )

    peaks = _local_maxima_indices(vols)
    min_vol = float(hvn_min_frac_of_poc) * poc.volume
    candidates: list[tuple[float, int]] = []
    for i in peaks:
        if i == poc_i:
            continue
        if bins[i].volume < min_vol:
            continue
        candidates.append((bins[i].volume, i))
    candidates.sort(reverse=True)
    k = max(0, int(top_hvn))
    hvns = tuple(
        VolumeNode(
            tick_index=bins[i].tick_index,
            price=bins[i].price,
            volume=bins[i].volume,
            kind="hvn",
        )
        for _, i in candidates[:k]
    )
    return poc, hvns


# ---------------------------------------------------------------------------
# Streaming naked tracker
# ---------------------------------------------------------------------------


OnHitCallback = Callable[[NodeEvent], None]


@dataclass
class NakedPocTracker:
    """Streaming tick → rolling tick-VP → naked POC/HVN lifecycle.

    Typical use::

        tr = NakedPocTracker(NakedPocConfig(tick_size=0.5))
        for t in trades:
            for ev in tr.update(t):
                if ev.kind == \"mitigated\":
                    ...
        naked = tr.naked_nodes()

    Parameters
    ----------
    config
        Tick size + lookback / HVN / touch knobs.
    on_hit
        Optional callback invoked for every ``mitigated`` event (in addition to
        returning it from ``update``).
    """

    config: NakedPocConfig
    on_hit: OnHitCallback | None = None
    _trades: deque[TradeTick] = field(default_factory=deque, repr=False)
    _trades_since_snap: int = field(default=0, repr=False)
    _next_id: int = field(default=1, repr=False)
    _nodes: dict[int, NakedNode] = field(default_factory=dict, repr=False)
    # tick_index → node_id for live (unmitigated) levels
    _live_by_tick: dict[int, int] = field(default_factory=dict, repr=False)
    _last_profile: TickVolumeProfile | None = field(default=None, repr=False)
    _last_poc: VolumeNode | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.config, NakedPocConfig):
            raise TypeError("config must be NakedPocConfig")

    # -- queries ------------------------------------------------------------

    def naked_nodes(self) -> tuple[NakedNode, ...]:
        """Currently unmitigated nodes, POC first then HVNs by price."""
        live = [n for n in self._nodes.values() if not n.mitigated]
        live.sort(key=lambda n: (0 if n.kind == "poc" else 1, n.price))
        return tuple(live)

    def all_nodes(self) -> tuple[NakedNode, ...]:
        return tuple(sorted(self._nodes.values(), key=lambda n: n.node_id))

    @property
    def last_profile(self) -> TickVolumeProfile | None:
        return self._last_profile

    @property
    def last_poc(self) -> VolumeNode | None:
        return self._last_poc

    # -- mutations ----------------------------------------------------------

    def update(
        self,
        tick: TradeTick | None = None,
        *,
        ts: float | None = None,
        price: float | None = None,
        size: float | None = None,
        side: str | None = None,
        mid: float | None = None,
    ) -> list[NodeEvent]:
        """Ingest one trade tick; maybe snapshot; check mitigations.

        Accepts either a ``TradeTick`` or ``(ts, price, size, side?)`` kwargs.
        ``mid`` is only required for ``TouchMode.MID_WITHIN_1TICK``.
        """
        if tick is None:
            if ts is None or price is None or size is None:
                raise TypeError("update requires TradeTick or ts/price/size")
            tick = TradeTick(ts=float(ts), price=float(price), size=float(size), side=side)
        else:
            tick = TradeTick(
                ts=float(tick.ts),
                price=float(tick.price),
                size=float(tick.size),
                side=tick.side if side is None else side,
            )

        events: list[NodeEvent] = []
        self._push_trade(tick)
        self._trades_since_snap += 1

        if (
            len(self._trades) >= self.config.lookback_trades
            and self._trades_since_snap >= self.config.snapshot_every_trades
        ):
            events.extend(self._snapshot_birth(ref_ts=tick.ts, trade_price=tick.price, mid=mid))
            self._trades_since_snap = 0

        events.extend(self._check_hits(ts=tick.ts, trade_price=tick.price, mid=mid))
        return events

    def force_snapshot(self, *, ts: float, trade_price: float | None = None, mid: float | None = None) -> list[NodeEvent]:
        """Build profile from the current window and birth naked nodes (tests / session close)."""
        if len(self._trades) < 1:
            return []
        events = self._snapshot_birth(ref_ts=ts, trade_price=trade_price, mid=mid)
        self._trades_since_snap = 0
        events.extend(self._check_hits(ts=ts, trade_price=trade_price, mid=mid))
        return events

    def reset(self) -> None:
        self._trades.clear()
        self._trades_since_snap = 0
        self._next_id = 1
        self._nodes.clear()
        self._live_by_tick.clear()
        self._last_profile = None
        self._last_poc = None

    # -- internals ----------------------------------------------------------

    def _push_trade(self, tick: TradeTick) -> None:
        self._trades.append(tick)
        lb = self.config.lookback_trades
        while len(self._trades) > lb:
            self._trades.popleft()

    def _window_profile(self) -> TickVolumeProfile:
        prices = [t.price for t in self._trades]
        vols = [t.size for t in self._trades]
        return build_tick_volume_profile(prices, vols, tick_size=self.config.tick_size)

    def _snapshot_birth(
        self,
        *,
        ref_ts: float,
        trade_price: float | None,
        mid: float | None,
    ) -> list[NodeEvent]:
        profile = self._window_profile()
        self._last_profile = profile
        poc, hvns = identify_poc_hvns(
            profile,
            top_hvn=self.config.top_hvn,
            hvn_min_frac_of_poc=self.config.hvn_min_frac_of_poc,
        )
        self._last_poc = poc
        events: list[NodeEvent] = []
        if poc is None:
            return events

        for node in (poc, *hvns):
            # Already tracking this tick as live naked → keep, do not re-birth.
            if node.tick_index in self._live_by_tick:
                continue
            # Currently tagged → not naked (price never left / already testing).
            if tags_node(
                node_price=node.price,
                tick_size=self.config.tick_size,
                trade_price=trade_price,
                mid=mid,
                mode=self.config.touch_mode,
            ):
                continue
            nid = self._next_id
            self._next_id += 1
            naked = NakedNode(
                node_id=nid,
                tick_index=node.tick_index,
                price=node.price,
                volume=node.volume,
                kind=node.kind,
                born_ts=float(ref_ts),
            )
            self._nodes[nid] = naked
            self._live_by_tick[node.tick_index] = nid
            events.append(NodeEvent(kind="born", node=naked, ts=float(ref_ts)))
        return events

    def _check_hits(
        self,
        *,
        ts: float,
        trade_price: float | None,
        mid: float | None,
    ) -> list[NodeEvent]:
        events: list[NodeEvent] = []
        # Copy ids — mutate while iterating
        for tick_idx, nid in list(self._live_by_tick.items()):
            node = self._nodes.get(nid)
            if node is None or node.mitigated:
                self._live_by_tick.pop(tick_idx, None)
                continue
            if not tags_node(
                node_price=node.price,
                tick_size=self.config.tick_size,
                trade_price=trade_price,
                mid=mid,
                mode=self.config.touch_mode,
            ):
                continue
            hit_px = float(trade_price) if trade_price is not None else (
                float(mid) if mid is not None else node.price
            )
            mitigated = replace(node, mitigated=True, mitigated_ts=float(ts))
            self._nodes[nid] = mitigated
            self._live_by_tick.pop(tick_idx, None)
            ev = NodeEvent(kind="mitigated", node=mitigated, ts=float(ts), hit_price=hit_px)
            events.append(ev)
            if self.on_hit is not None:
                self.on_hit(ev)
        return events


def update_from_trades(
    trades: Iterable[TradeTick | tuple[float, float, float] | tuple[float, float, float, str | None]],
    *,
    tick_size: float,
    lookback_trades: int = 200,
    top_hvn: int = 3,
    hvn_min_frac_of_poc: float = 0.25,
    touch_mode: TouchMode = TouchMode.TRADE,
    snapshot_every_trades: int | None = None,
    mids: Sequence[float | None] | None = None,
) -> tuple[NakedPocTracker, list[NodeEvent]]:
    """Convenience: replay a trade list through a fresh tracker."""
    every = lookback_trades if snapshot_every_trades is None else int(snapshot_every_trades)
    tr = NakedPocTracker(
        NakedPocConfig(
            tick_size=tick_size,
            lookback_trades=lookback_trades,
            top_hvn=top_hvn,
            hvn_min_frac_of_poc=hvn_min_frac_of_poc,
            touch_mode=touch_mode,
            snapshot_every_trades=every,
        )
    )
    all_events: list[NodeEvent] = []
    for i, raw in enumerate(trades):
        mid = mids[i] if mids is not None and i < len(mids) else None
        if isinstance(raw, TradeTick):
            all_events.extend(tr.update(raw, mid=mid))
        else:
            ts, price, size = float(raw[0]), float(raw[1]), float(raw[2])
            side = raw[3] if len(raw) > 3 else None  # type: ignore[index]
            all_events.extend(tr.update(ts=ts, price=price, size=size, side=side, mid=mid))
    return tr, all_events
