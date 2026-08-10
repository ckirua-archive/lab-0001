#!/usr/bin/env python3
"""Upload finalized RWA WAL segments to Hetzner S3-compatible object storage.

Only immutable `.wal.zst` segments and content-addressed manifest snapshots are
uploaded. Active `.partial` files are never read, uploaded, or deleted.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Iterator

import boto3
from botocore.exceptions import ClientError

REQUIRED_S3_KEYS = (
    "S3_URL",
    "S3_REGION",
    "S3_ACCESS_KEY",
    "S3_SECRET_KEY",
)


def load_s3_config(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    with path.open(encoding="utf-8") as env_file:
        for line in env_file:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key in REQUIRED_S3_KEYS:
                values[key] = value.strip()
    missing = [key for key in REQUIRED_S3_KEYS if not values.get(key)]
    if missing:
        raise RuntimeError(f"missing S3 configuration keys in {path}: {', '.join(missing)}")
    return values


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def upload_candidates(root: Path) -> Iterator[tuple[Path, str]]:
    for path in sorted(root.rglob("*.wal.zst")):
        yield path, path.relative_to(root).as_posix()
    for path in sorted(root.rglob("session-manifest.json")):
        digest = sha256(path)
        relative = path.relative_to(root).with_name(f"session-manifest.{digest}.json")
        yield path, relative.as_posix()


def remote_matches(client: object, bucket: str, key: str, digest: str) -> bool:
    try:
        response = client.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response["Error"].get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return False
        raise
    return response.get("Metadata", {}).get("sha256") == digest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("/home/dev/.local/share/rwa/raw"))
    parser.add_argument("--env-file", type=Path, default=Path.home() / ".env")
    parser.add_argument("--bucket", default="rwa-test")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = load_s3_config(args.env_file)
    client = boto3.client(
        "s3",
        endpoint_url=config["S3_URL"],
        region_name=config["S3_REGION"],
        aws_access_key_id=config["S3_ACCESS_KEY"],
        aws_secret_access_key=config["S3_SECRET_KEY"],
    )
    uploaded = skipped = 0
    for path, key in upload_candidates(args.data_dir):
        digest = sha256(path)
        if remote_matches(client, args.bucket, key, digest):
            skipped += 1
            continue
        if not args.dry_run:
            client.upload_file(
                str(path),
                args.bucket,
                key,
                ExtraArgs={"Metadata": {"sha256": digest}},
            )
        uploaded += 1
    mode = "dry-run" if args.dry_run else "uploaded"
    print(f"{mode}: candidates={uploaded} skipped={skipped} bucket={args.bucket}")


if __name__ == "__main__":
    main()
