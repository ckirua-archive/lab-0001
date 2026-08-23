"""Binance Vision download, parse, and store."""

from .client import VisionArchive, VisionArchiveStatus, fetch_archive
from .symbols import cm_symbol_for_um

__all__ = [
    "VisionArchive",
    "VisionArchiveStatus",
    "cm_symbol_for_um",
    "fetch_archive",
    "ingest_day",
    "ingest_range",
]


def __getattr__(name: str):
    if name in {"ingest_day", "ingest_range"}:
        from .ingest import ingest_day, ingest_range

        return {"ingest_day": ingest_day, "ingest_range": ingest_range}[name]
    raise AttributeError(name)
