"""Local jsonl + parquet storage for forward shadow validation."""

from __future__ import annotations

import json
import threading
import time
from collections import Counter, defaultdict
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


def _jsonable(obj: Any) -> Any:
    if is_dataclass(obj):
        return {k: _jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(x) for x in obj]
    if isinstance(obj, float):
        if obj != obj or obj in (float("inf"), float("-inf")):
            return None
        return obj
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    return str(obj)


class ShadowStore:
    """Append-only logs under ``logs/shadow/`` with periodic metrics + parquet."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "scores").mkdir(exist_ok=True)
        (self.root / "market").mkdir(exist_ok=True)
        (self.root / "fills").mkdir(exist_ok=True)
        self._lock = threading.Lock()
        self._day = ""
        self._score_fp = None
        self._market_fp = None
        self._fill_fp = None
        self.metrics: dict[str, Any] = {
            "started_ts": time.time(),
            "arms_scored": 0,
            "skips_by_model": Counter(),
            "arms_by_pair": Counter(),
            "would_arm_by_model": Counter(),
            # Nested: model → {skip, half, full} counts (incl. fee_tox_mix).
            "size_action_by_model": defaultdict(Counter),
            "feed_health": {},
            "latency": {},
            "basis": {},
            "last_score_ts": None,
        }
        self._rotate(force=True)

    def close(self) -> None:
        with self._lock:
            for fp in (self._score_fp, self._market_fp, self._fill_fp):
                if fp is not None:
                    try:
                        fp.close()
                    except Exception:
                        pass
            self._score_fp = self._market_fp = self._fill_fp = None

    def _rotate(self, *, force: bool = False) -> None:
        day = datetime.now(timezone.utc).strftime("%Y%m%d")
        if not force and day == self._day:
            return
        for fp in (self._score_fp, self._market_fp, self._fill_fp):
            if fp is not None:
                try:
                    fp.close()
                except Exception:
                    pass
        self._day = day
        self._score_fp = (self.root / "scores" / f"scores_{day}.jsonl").open("a", encoding="utf-8")
        self._market_fp = (self.root / "market" / f"market_{day}.jsonl").open("a", encoding="utf-8")
        self._fill_fp = (self.root / "fills" / f"fills_{day}.jsonl").open("a", encoding="utf-8")

    def write_score(self, row: Mapping[str, Any]) -> None:
        with self._lock:
            self._rotate()
            assert self._score_fp is not None
            self._score_fp.write(json.dumps(_jsonable(row), separators=(",", ":")) + "\n")
            self._score_fp.flush()
            self.metrics["arms_scored"] += 1
            self.metrics["last_score_ts"] = row.get("ts") or time.time()
            pair = str(row.get("pair") or "?")
            self.metrics["arms_by_pair"][pair] += 1
            models = row.get("models") or {}
            if isinstance(models, Mapping):
                for name, m in models.items():
                    if not isinstance(m, Mapping):
                        continue
                    mult = float(m.get("size_mult") or 0.0)
                    action = str(m.get("action") or "").strip().lower()
                    if action not in ("skip", "half", "full"):
                        if mult <= 0.0:
                            action = "skip"
                        elif mult < 1.0:
                            action = "half"
                        else:
                            action = "full"
                    self.metrics["size_action_by_model"][str(name)][action] += 1
                    if mult <= 0.0:
                        self.metrics["skips_by_model"][str(name)] += 1
                    else:
                        self.metrics["would_arm_by_model"][str(name)] += 1

    def write_market(self, row: Mapping[str, Any]) -> None:
        with self._lock:
            self._rotate()
            assert self._market_fp is not None
            self._market_fp.write(json.dumps(_jsonable(row), separators=(",", ":")) + "\n")
            self._market_fp.flush()

    def write_fill(self, row: Mapping[str, Any]) -> None:
        with self._lock:
            self._rotate()
            assert self._fill_fp is not None
            self._fill_fp.write(json.dumps(_jsonable(row), separators=(",", ":")) + "\n")
            self._fill_fp.flush()

    def update_health(self, **kwargs: Any) -> None:
        with self._lock:
            self.metrics["feed_health"] = _jsonable(kwargs.get("feed_health", {}))
            if "latency" in kwargs:
                self.metrics["latency"] = _jsonable(kwargs["latency"])
            if "basis" in kwargs:
                self.metrics["basis"] = _jsonable(kwargs["basis"])
            if "mode" in kwargs:
                self.metrics["mode"] = kwargs["mode"]
            if "extra" in kwargs and isinstance(kwargs["extra"], Mapping):
                self.metrics.update(_jsonable(kwargs["extra"]))

    def flush_metrics(self) -> Path:
        with self._lock:
            path = self.root / "metrics.json"
            size_actions = {
                str(model): dict(counts)
                for model, counts in self.metrics["size_action_by_model"].items()
            }
            # Convenience rates for mix / fee / tox (skip/half/full fractions).
            action_rates: dict[str, dict[str, float]] = {}
            for model, counts in size_actions.items():
                total = float(sum(counts.values()) or 1)
                action_rates[model] = {
                    k: float(counts.get(k, 0)) / total
                    for k in ("skip", "half", "full")
                }
            payload = {
                **{
                    k: v
                    for k, v in self.metrics.items()
                    if not isinstance(v, (Counter, defaultdict))
                },
                "skips_by_model": dict(self.metrics["skips_by_model"]),
                "arms_by_pair": dict(self.metrics["arms_by_pair"]),
                "would_arm_by_model": dict(self.metrics["would_arm_by_model"]),
                "size_action_by_model": size_actions,
                "size_action_rates_by_model": action_rates,
                "written_ts": time.time(),
            }
            path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            return path

    def roll_parquet_scores(self, *, max_rows: int = 50_000) -> Path | None:
        """Convert today's score jsonl to parquet (best-effort)."""
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            return None
        day = datetime.now(timezone.utc).strftime("%Y%m%d")
        src = self.root / "scores" / f"scores_{day}.jsonl"
        if not src.exists():
            return None
        rows: list[dict[str, Any]] = []
        with src.open("r", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if i >= max_rows:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        if not rows:
            return None
        # Flatten top-level fields only for a compact dashboard table.
        flat: list[dict[str, Any]] = []
        for r in rows:
            models = r.get("models") or {}
            flat.append(
                {
                    "ts": r.get("ts"),
                    "pair": r.get("pair"),
                    "side": r.get("side"),
                    "depth": r.get("depth"),
                    "limit": r.get("limit"),
                    "mid_kraken": r.get("mid_kraken"),
                    "mid_binance": r.get("mid_binance"),
                    "basis_bps": r.get("basis_bps"),
                    "deployed_mult": (models.get("deployed") or {}).get("size_mult"),
                    "fee_hurdle_mult": (models.get("fee_hurdle") or {}).get("size_mult"),
                    "toxicity_mult": (models.get("um_toxicity") or {}).get("size_mult"),
                    "fee_tox_mix_mult": (models.get("fee_tox_mix") or {}).get("size_mult"),
                    "fee_tox_mix_action": (models.get("fee_tox_mix") or {}).get("action"),
                    "fee_pred_bps": (models.get("fee_hurdle") or {}).get("predicted_edge_bps"),
                    "toxicity_score": (models.get("um_toxicity") or {}).get("toxicity_score"),
                    "skip_reason": r.get("skip_reason"),
                }
            )
        table = pa.Table.from_pylist(flat)
        out = self.root / "scores" / f"scores_{day}.parquet"
        pq.write_table(table, out, compression="zstd")
        return out
