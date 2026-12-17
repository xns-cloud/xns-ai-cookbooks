"""Hugging Face datasets on XNS, and a demo that checks every way datasets reads and writes it.

Point datasets at XNS in your own code:

    from hf_xns import storage_options
    opts = storage_options()
    ds.save_to_disk("s3://my-bucket/my-dataset", storage_options=opts())
    ds = load_dataset("parquet", data_files="s3://my-bucket/shards/*.parquet",
                      storage_options=opts(), split="train")

Or run the demo:

    python hf_xns.py demo --bucket my-bucket

Credentials resolve from XNS_ENDPOINT / XNS_ACCESS_KEY_ID / XNS_SECRET_ACCESS_KEY,
or from ~/.xns/credentials.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path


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


def storage_options(cfg: dict | None = None) -> dict:
    """The storage_options every datasets call takes for an s3:// path.

    datasets reaches S3 through s3fs, which passes client_kwargs to the client
    and config_kwargs to its botocore Config. Path-style addressing keeps the
    bucket in the path, which a Relayer on a plain host name needs. Retries let
    a burst of shard uploads ride out the 503 SlowDown a Relayer sends past 32
    uploads at once.
    """
    cfg = cfg or resolve_config()
    return {
        "key": cfg["access_key_id"],
        "secret": cfg["secret_access_key"],
        "client_kwargs": {"endpoint_url": cfg["endpoint"], "region_name": cfg["region"]},
        "config_kwargs": {
            "s3": {"addressing_style": "path"},
            "retries": {"max_attempts": 10, "mode": "standard"},
        },
    }


def demo(bucket: str, rows: int, shards: int, keep: bool) -> None:
    import s3fs
    from datasets import Dataset, load_dataset, load_from_disk

    cfg = resolve_config()

    def opts() -> dict:
        # load_dataset adds an "hf" entry to the dict it is given, which s3fs
        # then rejects, so every call gets a fresh one.
        return storage_options(cfg)

    fs = s3fs.S3FileSystem(**opts())
    if not fs.exists(bucket):
        fs.mkdir(bucket)
    root = f"{bucket}/hf-cookbook-{int(time.time())}"
    want = rows * (rows - 1) // 2
    ds = Dataset.from_dict({"id": list(range(rows)), "text": [f"example {i}" for i in range(rows)]})
    checks = []

    def check(ok: bool) -> str:
        checks.append(ok)
        return "ok" if ok else "FAILED"

    try:
        t = time.perf_counter()
        ds.save_to_disk(f"s3://{root}/saved", storage_options=opts(), num_shards=shards)
        save_rate = rows / (time.perf_counter() - t)
        t = time.perf_counter()
        back = load_from_disk(f"s3://{root}/saved", storage_options=opts())
        load_rate = rows / (time.perf_counter() - t)
        ok = len(back) == rows and sum(back["id"]) == want
        print(f"save_to_disk    : {rows} rows in {shards} shards at {save_rate:,.0f} rows/s")
        print(f"load_from_disk  : {load_rate:,.0f} rows/s, {len(back)} rows, ids {check(ok)}")

        size = rows // shards
        for i in range(shards):
            ds.shard(shards, i, contiguous=True).to_parquet(
                f"s3://{root}/parquet/part-{i:03d}.parquet", storage_options=opts())
        def parquet(**kwargs):
            return load_dataset("parquet", data_files=f"s3://{root}/parquet/*.parquet",
                                storage_options=opts(), split="train", **kwargs)

        cache = tempfile.mkdtemp(prefix="xns-hf-cache-")
        loaded = parquet(cache_dir=cache)
        ok = len(loaded) == rows and sum(loaded["id"]) == want
        print(f"load_dataset    : {shards} Parquet shards, {len(loaded)} rows, ids {check(ok)}")

        t = time.perf_counter()
        n = total = 0
        for row in parquet(streaming=True):
            n += 1
            total += row["id"]
        stream_rate = rows / (time.perf_counter() - t)
        print(f"streaming       : {stream_rate:,.0f} rows/s, {n} rows, ids {check(n == rows and total == want)}")

        # Overwrite the first shard in place with new ids, then load it twice:
        # once with the cache from before, once with a fresh cache folder.
        Dataset.from_dict({"id": [i + 10 * rows for i in range(size)],
                           "text": [f"updated {i}" for i in range(size)]}).to_parquet(
            f"s3://{root}/parquet/part-000.parquet", storage_options=opts())
        new_want = want + 10 * rows * size
        stale = sum(parquet(cache_dir=cache)["id"]) == want
        ok = sum(parquet(cache_dir=tempfile.mkdtemp(prefix="xns-hf-cache-"))["id"]) == new_want
        print(f"after overwrite : old cache returns {'the OLD rows' if stale else 'the new rows'}; "
              f"fresh cache returns the new rows, {check(ok)}")
    finally:
        if not keep:
            fs.rm(root, recursive=True)
            fs.invalidate_cache()
            print(f"cleanup         : {len(fs.find(root))} objects left under {root}")

    if not all(checks):
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="save, load, stream and overwrite a dataset in a bucket")
    d.add_argument("--bucket", required=True)
    d.add_argument("--rows", type=int, default=200_000)
    d.add_argument("--shards", type=int, default=8)
    d.add_argument("--keep", action="store_true", help="leave the demo's objects in the bucket")
    args = parser.parse_args()
    demo(args.bucket, args.rows, args.shards, args.keep)


if __name__ == "__main__":
    main()
