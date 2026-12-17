"""DuckDB reading and writing partitioned Parquet in an XNS bucket, and a demo that checks it.

Point DuckDB at XNS in your own code:

    from query import connect
    con = connect()                        # httpfs loaded, XNS secret created
    con.sql("SELECT count(*) FROM read_parquet('s3://my-bucket/ds/*/*.parquet')")

Or run the demo:

    python query.py demo --bucket my-bucket

Credentials resolve from XNS_ENDPOINT / XNS_ACCESS_KEY_ID / XNS_SECRET_ACCESS_KEY,
or from ~/.xns/credentials.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

PARTITIONS = 97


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


def _quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def secret_sql(cfg: dict, name: str = "xns") -> str:
    """The CREATE SECRET statement for XNS. It holds your keys: run it, never print or log it.

    DuckDB wants the endpoint as host:port with SSL as a separate switch, and
    path-style URLs (s3://bucket/key goes to https://relayer/bucket/key).
    """
    url = urlparse(cfg["endpoint"])
    if url.scheme not in ("http", "https") or not url.netloc:
        raise ValueError(f"XNS endpoint must look like https://host:port, got {cfg['endpoint']!r}")
    return (
        f"CREATE OR REPLACE SECRET {name} (TYPE s3, "
        f"KEY_ID {_quote(cfg['access_key_id'])}, SECRET {_quote(cfg['secret_access_key'])}, "
        f"ENDPOINT {_quote(url.netloc)}, URL_STYLE 'path', "
        f"USE_SSL {'true' if url.scheme == 'https' else 'false'}, REGION {_quote(cfg['region'])})"
    )


def connect(cfg: dict | None = None):
    """A DuckDB connection with httpfs loaded and the XNS secret in place."""
    import duckdb

    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute(secret_sql(cfg or resolve_config()))
    return con


def expected_scan(rows: int) -> tuple[int, int, int]:
    """count(*), sum(v), count(DISTINCT g) for the demo table, where v = 3 * id."""
    return rows, 3 * rows * (rows - 1) // 2, min(rows, PARTITIONS)


def s3_client(cfg: dict):
    import boto3

    return boto3.client("s3", endpoint_url=cfg["endpoint"], region_name=cfg["region"],
                        aws_access_key_id=cfg["access_key_id"], aws_secret_access_key=cfg["secret_access_key"])


def ensure_bucket(s3, bucket: str) -> None:
    try:
        s3.head_bucket(Bucket=bucket)
    except s3.exceptions.ClientError:
        s3.create_bucket(Bucket=bucket)


def list_keys(s3, bucket: str, prefix: str) -> list[str]:
    pages = s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
    return [o["Key"] for page in pages for o in page.get("Contents", [])]


def delete_prefix(s3, bucket: str, prefix: str) -> None:
    keys = list_keys(s3, bucket, prefix)
    for i in range(0, len(keys), 1000):
        s3.delete_objects(Bucket=bucket, Delete={"Objects": [{"Key": k} for k in keys[i:i + 1000]], "Quiet": True})


def demo(bucket: str, rows: int, keep: bool) -> None:
    cfg = resolve_config()
    s3 = s3_client(cfg)
    ensure_bucket(s3, bucket)
    run = f"duckdb-cookbook-{int(time.time())}/"
    prefix = run + "ds"
    glob = f"s3://{bucket}/{prefix}/*/*.parquet"
    failures = []

    def check(ok: bool, what: str) -> None:
        if not ok:
            failures.append(what)

    try:
        t = time.time()
        connect(cfg).execute(f"""
            COPY (SELECT i AS id, i % {PARTITIONS} AS g, i * 3 AS v, repeat('x', 64) AS pad FROM range({rows}) t(i))
            TO 's3://{bucket}/{prefix}' (FORMAT parquet, PARTITION_BY (g))""")
        write_s = time.time() - t
        files = len(list_keys(s3, bucket, prefix + "/"))
        check(files >= min(rows, PARTITIONS), f"expected at least {min(rows, PARTITIONS)} files, found {files}")
        print(f"write           : {rows:,} rows in {write_s:.1f} s ({rows / write_s:,.0f} rows/s), {files} Parquet files")

        scan = f"SELECT count(*), sum(v), count(DISTINCT g) FROM read_parquet('{glob}', hive_partitioning = true)"
        want = expected_scan(rows)
        for label in ("first scan", "repeat scan"):
            t = time.time()
            got = tuple(connect(cfg).execute(scan).fetchone())  # a new connection each time, so DuckDB starts cold
            check(got == want, f"{label} returned {got}, expected {want}")
            print(f"{label:<16}: {time.time() - t:.2f} s, count/sum/groups {'match' if got == want else 'DIFFER'}")

        target = min(5 + PARTITIONS * 1000, rows - 1)
        t = time.time()
        got = connect(cfg).execute(
            f"SELECT v FROM read_parquet('{glob}', hive_partitioning = true) WHERE g = {target % PARTITIONS} AND id = {target}"
        ).fetchone()
        ok = got == (3 * target,)
        check(ok, f"point lookup returned {got}, expected {(3 * target,)}")
        print(f"point lookup    : id {target} in {time.time() - t:.2f} s, value {'matches' if ok else 'DIFFERS'}")
    finally:
        if keep:
            print(f"kept            : s3://{bucket}/{prefix}/")
        else:
            delete_prefix(s3, bucket, run)
            left = len(list_keys(s3, bucket, run))
            check(left == 0, f"{left} objects left after cleanup")
            print(f"cleanup         : {left} objects left")

    if failures:
        sys.exit("FAILED: " + "; ".join(failures))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("demo", help="write partitioned Parquet to XNS, query it in place, check every result")
    d.add_argument("--bucket", required=True)
    d.add_argument("--rows", type=int, default=2_000_000)
    d.add_argument("--keep", action="store_true", help="leave the Parquet files in the bucket")
    args = parser.parse_args()
    demo(args.bucket, args.rows, args.keep)


if __name__ == "__main__":
    main()
