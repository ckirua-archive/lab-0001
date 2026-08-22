"""Optional best-effort CH sink for HYPE paper quotes/fills (off by default)."""

from __future__ import annotations

import logging
import os
from typing import Any, Mapping

log = logging.getLogger("hype_mm.clickhouse")


class HypeClickHouseSink:
    def __init__(self) -> None:
        self.enabled = False
        self._client = None
        host = os.environ.get("CLICKHOUSE_HOST", "").strip()
        if not host:
            return
        if os.environ.get("HYPE_MM_CLICKHOUSE", "").strip().lower() in (
            "0",
            "false",
            "no",
            "off",
            "",
        ):
            # Default off unless explicitly 1/true — empty means off when called
            # from runner with clickhouse=False we also force disable.
            if os.environ.get("HYPE_MM_CLICKHOUSE", "").strip().lower() not in (
                "1",
                "true",
                "yes",
                "on",
            ):
                return
        try:
            import clickhouse_connect  # type: ignore

            self._client = clickhouse_connect.get_client(
                host=host,
                port=int(os.environ.get("CLICKHOUSE_PORT", "8123")),
                username=os.environ.get("CLICKHOUSE_USER", "default"),
                password=os.environ.get("CLICKHOUSE_PASSWORD", ""),
                database=os.environ.get("HYPE_MM_CLICKHOUSE_DATABASE", "hype_mm"),
            )
            self.enabled = True
            log.info("ClickHouse sink enabled db=hype_mm")
        except Exception as exc:  # noqa: BLE001
            log.warning("ClickHouse sink disabled: %s", exc)

    def insert_quote(self, row: Mapping[str, Any]) -> None:
        if not self.enabled or self._client is None:
            return
        try:
            self._client.insert(
                "quote_snapshots",
                [
                    [
                        row.get("ts"),
                        row.get("coin", "HYPE"),
                        float(row.get("bid") or 0),
                        float(row.get("ask") or 0),
                        float(row.get("mid") or 0),
                        float(row.get("q_bid") or 0),
                        float(row.get("q_ask") or 0),
                        float(row.get("position_coin") or 0),
                        str(row.get("reason") or ""),
                    ]
                ],
                column_names=[
                    "ts",
                    "coin",
                    "bid",
                    "ask",
                    "mid",
                    "q_bid",
                    "q_ask",
                    "position_coin",
                    "reason",
                ],
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("quote insert failed: %s", exc)

    def insert_fill(self, row: Mapping[str, Any]) -> None:
        if not self.enabled or self._client is None:
            return
        try:
            self._client.insert(
                "paper_fills",
                [
                    [
                        row.get("ts"),
                        "HYPE",
                        str(row.get("side") or ""),
                        float(row.get("price") or 0),
                        float(row.get("size") or 0),
                        float(row.get("mid") or 0),
                        float(row.get("position_coin") or 0),
                        str(row.get("fill_id") or ""),
                    ]
                ],
                column_names=[
                    "ts",
                    "coin",
                    "side",
                    "price",
                    "size",
                    "mid",
                    "position_coin",
                    "fill_id",
                ],
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("fill insert failed: %s", exc)
