"""boto3 settings for XNS, and a demo that runs them against your bucket.

Import the settings into your own code:

    from xns_boto3 import client, UPLOAD, READ
    s3 = client()
    s3.upload_file("model.safetensors", "my-bucket", "models/model.safetensors", Config=UPLOAD)
    s3.download_file("my-bucket", "models/model.safetensors", "model.safetensors", Config=READ)

Or run the demo:

    python xns_boto3.py demo --bucket my-bucket

Credentials resolve from XNS_ENDPOINT / XNS_ACCESS_KEY_ID / XNS_SECRET_ACCESS_KEY,
or from ~/.xns/credentials.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config

MiB = 1024 * 1024

# One XNS block: 80 data pieces of 4 MiB. A read that asks for a whole block lets the
# Relayer fetch from all 120 stored pieces (80 data + 40 parity) and keep the first 80.
BLOCK = 320 * MiB

# Downloads: ask for whole blocks.
READ = TransferConfig(multipart_threshold=BLOCK, multipart_chunksize=BLOCK, max_concurrency=4)

# Uploads: ordinary part sizes, a few at a time. A Relayer takes 32 uploads at once.
UPLOAD = TransferConfig(multipart_threshold=64 * MiB, multipart_chunksize=64 * MiB, max_concurrency=8)


def client_config(max_pool_connections: int = 64) -> Config:
    """The botocore settings that hold up under many threads.

    - SigV4 and path-style addressing: what the gateway speaks.
    - Adaptive retries, 10 attempts: past 32 concurrent uploads a Relayer answers
      503 SlowDown with Retry-After. boto3's default (standard, 3 attempts) can give
      up under heavy fan-out; adaptive mode slows the client down and keeps going.
    - Checksums are left at boto3's defaults. XNS accepts them; you do not need
      AWS_REQUEST_CHECKSUM_CALCULATION=WHEN_REQUIRED.
    """
    return Config(
        signature_version="s3v4",
        s3={"addressing_style": "path"},
        retries={"mode": "adaptive", "max_attempts": 10},
        max_pool_connections=max_pool_connections,
    )


def resolve_config() -> dict:
    """Endpoint and credentials: environment first, then ~/.xns/credentials."""
    cfg = {
        "endpoint": os.environ.get("XNS_ENDPOINT"),
        "access_key_id": os.environ.get("XNS_ACCESS_KEY_ID"),
        "secret_access_key": os.environ.get("XNS_SECRET_ACCESS_KEY"),
        "region": os.environ.get("XNS_REGION", "us-east-1"),
    }
    if all(cfg[k] for k in ("endpoint", "access_key_id", "secret_access_key")):
        return cfg

    path = Path(os.environ.get("XNS_CREDENTIALS_FILE", "~/.xns/credentials")).expanduser()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        profile = raw["profiles"][os.environ.get("XNS_PROFILE") or raw.get("active_profile", "default")]
    except (OSError, ValueError, KeyError):
        sys.exit(
            "No XNS configuration found. Either export XNS_ENDPOINT, "
            "XNS_ACCESS_KEY_ID and XNS_SECRET_ACCESS_KEY, or let the XNS MCP "
            f"server write {path}."
        )
    for field in ("endpoint", "access_key_id", "secret_access_key"):
        cfg[field] = cfg[field] or profile.get(field)
    cfg["region"] = profile.get("region") or cfg["region"]
    return cfg


def client(max_pool_connections: int = 64):
    cfg = resolve_config()
    return boto3.client(
        "s3",
        endpoint_url=cfg["endpoint"],
        aws_access_key_id=cfg["access_key_id"],
        aws_secret_access_key=cfg["secret_access_key"],
        region_name=cfg["region"],
        config=client_config(max_pool_connections),
    )


class SlowDownCounter:
    """Counts SlowDown answers that boto3 retried, so you can see the back-pressure."""

    def __init__(self) -> None:
        self.count = 0

    def __call__(self, response=None, **_) -> None:
        if response and response[1].get("Error", {}).get("Code") == "SlowDown":
            self.count += 1

    def attach(self, s3) -> "SlowDownCounter":
        s3.meta.events.register("needs-retry.s3", self)
        return self


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(MiB), b""):
            h.update(chunk)
    return h.hexdigest()


def demo(bucket: str, small: int, size_mib: int, keep: bool) -> None:
    s3 = client()
    slow = SlowDownCounter().attach(s3)
    prefix = f"boto3-at-scale/{uuid.uuid4().hex[:8]}"
    try:
        s3.head_bucket(Bucket=bucket)
    except s3.exceptions.ClientError:
        s3.create_bucket(Bucket=bucket)

    # 1. Many small objects from 64 threads.
    bodies = {f"{prefix}/small/{i:06d}": os.urandom(16 * 1024) for i in range(small)}
    t = time.time()
    with ThreadPoolExecutor(64) as ex:
        list(ex.map(lambda kv: s3.put_object(Bucket=bucket, Key=kv[0], Body=kv[1]), bodies.items()))
    put_s = time.time() - t
    t = time.time()
    with ThreadPoolExecutor(64) as ex:
        got = dict(ex.map(lambda k: (k, s3.get_object(Bucket=bucket, Key=k)["Body"].read()), bodies))
    get_s = time.time() - t
    assert got == bodies, "a small object came back different"
    print(f"small objects : {small} x 16 KiB, 64 threads: put {small / put_s:.0f}/s, get {small / get_s:.0f}/s, "
          f"SlowDown retries absorbed: {slow.count}")

    # 2. A large file: multipart upload, whole-block download, SHA-256 compare.
    work = Path(f".xns-boto3-{uuid.uuid4().hex[:8]}")
    work.mkdir()
    src, back = work / "src.bin", work / "back.bin"
    with src.open("wb") as f:
        for _ in range(size_mib):
            f.write(os.urandom(MiB))
    key = f"{prefix}/large.bin"
    t = time.time()
    s3.upload_file(str(src), bucket, key, Config=UPLOAD)
    up_s = time.time() - t
    t = time.time()
    s3.download_file(bucket, key, str(back), Config=READ)
    down_s = time.time() - t
    assert sha256_file(src) == sha256_file(back), "large file came back different"
    print(f"large file    : {size_mib} MiB: upload {size_mib / up_s:.1f} MiB/s, download {size_mib / down_s:.1f} MiB/s, "
          "SHA-256 matches")

    # 3. A presigned URL anyone can fetch for 15 minutes, no keys needed.
    url = s3.generate_presigned_url("get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=900)
    h = hashlib.sha256()
    with urllib.request.urlopen(url) as r:
        for chunk in iter(lambda: r.read(MiB), b""):
            h.update(chunk)
    assert h.hexdigest() == sha256_file(src), "presigned download differs"
    print("presigned GET : fetched with plain HTTP, SHA-256 matches")

    # 4. Paged listing.
    n = sum(len(p.get("Contents", [])) for p in s3.get_paginator("list_objects_v2").paginate(
        Bucket=bucket, Prefix=prefix, PaginationConfig={"PageSize": 100}))
    print(f"paged listing : {n} keys under {prefix}/")

    for p in (src, back):
        p.unlink()
    work.rmdir()
    if not keep:
        keys = [k for k in bodies] + [key]
        for i in range(0, len(keys), 1000):
            s3.delete_objects(Bucket=bucket, Delete={"Objects": [{"Key": k} for k in keys[i:i + 1000]]})
        print("cleaned up    : demo objects deleted")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run the settings against a bucket")
    d.add_argument("--bucket", default=os.environ.get("XNS_BUCKET", "xns-cookbook-boto3"))
    d.add_argument("--small", type=int, default=500, help="number of 16 KiB objects (default 500)")
    d.add_argument("--size-mib", type=int, default=64, help="size of the large file in MiB (default 64)")
    d.add_argument("--keep", action="store_true", help="leave the demo objects in the bucket")
    a = p.parse_args()
    demo(a.bucket, a.small, a.size_mib, a.keep)


if __name__ == "__main__":
    main()
