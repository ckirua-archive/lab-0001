#!/usr/bin/env python3
"""Validate finalized RWA WAL segments and emit normalized raw-event NDJSON.

The WAL is the source of truth. This tool checks its header, length prefixes, and
CRC32 records before exposing any event to feature construction.
"""
from __future__ import annotations

import argparse
import binascii
import json
import statistics
import struct
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator

MAGIC = b"RWAWAL\0\0"
HEADER_LEN = 10
VENUES = {1: "kraken_futures", 2: "hyperliquid"}
CHANNELS = {1: "book", 2: "trades", 3: "control"}


@dataclass(frozen=True)
class Event:
    schema_version: int
    venue: str
    channel: str
    instrument: str
    exchange_time_ns: int
    received_time_ns: int
    sequence: int | None
    payload: bytes


def decompressed(path: Path) -> BinaryIO:
    process = subprocess.Popen(["zstd", "--quiet", "--decompress", "--stdout", str(path)], stdout=subprocess.PIPE)
    if process.stdout is None:
        raise RuntimeError("could not open zstd output")
    return process.stdout


def exact(stream: BinaryIO, length: int) -> bytes:
    data = stream.read(length)
    if len(data) != length:
        raise ValueError("truncated WAL record")
    return data


def parse_event(body: bytes) -> Event:
    cursor = 0
    schema_version, venue_tag, channel_tag = struct.unpack_from(">HBB", body, cursor)
    cursor += 4
    instrument_len = struct.unpack_from(">I", body, cursor)[0]
    cursor += 4
    instrument = body[cursor:cursor + instrument_len].decode("utf-8")
    cursor += instrument_len
    exchange_time_ns, received_time_ns = struct.unpack_from(">QQ", body, cursor)
    cursor += 16
    sequence_flag = body[cursor]
    cursor += 1
    sequence = None
    if sequence_flag == 1:
        sequence = struct.unpack_from(">Q", body, cursor)[0]
        cursor += 8
    elif sequence_flag != 0:
        raise ValueError(f"invalid sequence flag {sequence_flag}")
    payload_len = struct.unpack_from(">I", body, cursor)[0]
    cursor += 4
    payload = body[cursor:cursor + payload_len]
    cursor += payload_len
    if cursor != len(body):
        raise ValueError("trailing WAL bytes")
    try:
        venue = VENUES[venue_tag]
        channel = CHANNELS[channel_tag]
    except KeyError as error:
        raise ValueError(f"unknown WAL tag {error.args[0]}") from error
    return Event(schema_version, venue, channel, instrument, exchange_time_ns, received_time_ns, sequence, payload)


def events(path: Path) -> Iterator[Event]:
    stream = decompressed(path)
    try:
        header = exact(stream, HEADER_LEN)
        if header[:8] != MAGIC or struct.unpack(">H", header[8:])[0] != 1:
            raise ValueError(f"unsupported WAL header: {path}")
        while prefix := stream.read(4):
            if len(prefix) != 4:
                raise ValueError("truncated WAL length prefix")
            body = exact(stream, struct.unpack(">I", prefix)[0])
            crc = struct.unpack(">I", exact(stream, 4))[0]
            if binascii.crc32(body) & 0xFFFFFFFF != crc:
                raise ValueError("WAL CRC mismatch")
            yield parse_event(body)
    finally:
        stream.close()


def percentile(values: list[int], quantile: float) -> int | None:
    if not values:
        return None
    values.sort()
    return values[round((len(values) - 1) * quantile)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="+", type=Path, help="finalized .wal.zst segment(s)")
    parser.add_argument("--ndjson", type=Path, help="write checked normalized events")
    args = parser.parse_args()

    counts: Counter[str] = Counter()
    latencies: defaultdict[str, list[int]] = defaultdict(list)
    timestamps: dict[str, list[int]] = {}
    previous_sequences: dict[str, int] = {}
    sequence_gaps: Counter[str] = Counter()
    output = args.ndjson.open("w", encoding="utf-8") if args.ndjson else None
    try:
        for path in args.input:
            for event in events(path):
                stream = f"{event.venue}/{event.instrument}/{event.channel}"
                counts[stream] += 1
                if event.exchange_time_ns:
                    timestamps.setdefault(stream, [event.exchange_time_ns, event.exchange_time_ns])
                    timestamps[stream][0] = min(timestamps[stream][0], event.exchange_time_ns)
                    timestamps[stream][1] = max(timestamps[stream][1], event.exchange_time_ns)
                    latency = event.received_time_ns - event.exchange_time_ns
                    if latency >= 0:
                        latencies[stream].append(latency)
                if event.venue == "kraken_futures" and event.channel == "book" and event.sequence is not None:
                    previous = previous_sequences.get(event.instrument)
                    if previous is not None and event.sequence != previous + 1:
                        sequence_gaps[event.instrument] += 1
                    previous_sequences[event.instrument] = event.sequence
                if output:
                    try:
                        payload: object = json.loads(event.payload)
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        payload = {"raw_hex": event.payload.hex()}
                    output.write(json.dumps({
                        "schema_version": event.schema_version,
                        "venue": event.venue,
                        "channel": event.channel,
                        "instrument": event.instrument,
                        "exchange_time_ns": event.exchange_time_ns,
                        "received_time_ns": event.received_time_ns,
                        "sequence": event.sequence,
                        "payload": payload,
                    }, separators=(",", ":")) + "\n")
    finally:
        if output:
            output.close()

    summary = {
        "segments": [str(path) for path in args.input],
        "stream_counts": dict(sorted(counts.items())),
        "kraken_book_sequence_gaps": dict(sorted(sequence_gaps.items())),
        "exchange_time_ranges_ns": {key: value for key, value in sorted(timestamps.items())},
        "nonnegative_receive_minus_exchange_ns": {
            key: {"p50": percentile(values, 0.5), "p95": percentile(values, 0.95), "p99": percentile(values, 0.99)}
            for key, values in sorted(latencies.items())
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
