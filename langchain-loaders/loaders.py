"""Load documents from XNS into LangChain, and compare with the stock S3 loaders.

Use the loader in your own code:

    from langchain_xns import XNSLoader
    docs = XNSLoader("my-bucket", prefix="docs/", suffixes=(".txt", ".md")).load()

Or run the demo against your bucket:

    python loaders.py demo --bucket my-bucket            # XNSLoader only
    python loaders.py demo --bucket my-bucket --compare  # also the stock LangChain and LlamaIndex S3 loaders

Credentials resolve from XNS_ENDPOINT / XNS_ACCESS_KEY_ID / XNS_SECRET_ACCESS_KEY,
or from ~/.xns/credentials.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import boto3
from botocore.config import Config
from langchain_xns import XNSLoader, resolve_config

WORDS = "storage relayer shard parity bucket object agent corpus retrieval vector index chunk".split()
MEDIA_FILES = 20


def document_text(i: int) -> str:
    """A few paragraphs of filler text, different for every document."""
    seed = hashlib.sha256(str(i).encode()).digest()
    return "\n\n".join(
        " ".join(WORDS[b % len(WORDS)] for b in seed * 3) + f" Document {i}, paragraph {p}."
        for p in range(6)
    )


def corpus(n: int) -> dict[str, str]:
    return {f"docs/{i % 10}/doc-{i:05d}.txt": document_text(i) for i in range(n)}


def client(cfg) -> "boto3.client":
    return boto3.client(
        "s3",
        endpoint_url=cfg.endpoint,
        aws_access_key_id=cfg.access_key_id,
        aws_secret_access_key=cfg.secret_access_key,
        region_name=cfg.region or "us-east-1",
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            retries={"mode": "adaptive", "max_attempts": 10},
            max_pool_connections=32,
        ),
    )


class GetCounter:
    """Counts GetObject calls a client makes, to show which files were downloaded."""

    def __init__(self) -> None:
        self.count = 0

    def __call__(self, **_) -> None:
        self.count += 1

    def attach(self, s3) -> None:
        s3.meta.events.register("after-call.s3.GetObject", self)


def seed(s3, bucket: str, docs: dict[str, str]) -> None:
    try:
        s3.head_bucket(Bucket=bucket)
    except s3.exceptions.ClientError:
        s3.create_bucket(Bucket=bucket)
    uploads = [(k, v.encode(), "text/plain") for k, v in docs.items()]
    # Files the loader should skip: a suffix filter keeps them from being downloaded.
    uploads += [(f"media/clip-{i:02d}.bin", os.urandom(1024 * 1024), "application/octet-stream")
                for i in range(MEDIA_FILES)]
    # 16 at a time stays well under the 32 uploads a Relayer takes at once.
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda u: s3.put_object(Bucket=bucket, Key=u[0], Body=u[1], ContentType=u[2]), uploads))


def timed(load):
    start = time.perf_counter()
    docs = load()
    return docs, time.perf_counter() - start


def run_xns_loader(cfg, bucket: str, docs: dict[str, str]) -> None:
    s3 = client(cfg)
    gets = GetCounter()
    gets.attach(s3)
    # The whole bucket, filtered to .txt: the media files are listed but never fetched.
    loader = XNSLoader(bucket, suffixes=(".txt",), client=s3)
    loaded, secs = timed(loader.load)

    exact = sum(1 for d in loaded if docs.get(d.metadata["key"]) == d.page_content)
    print(f"XNSLoader:           {len(loaded)} documents in {secs:.1f} s ({len(loaded) / secs:.1f} docs/s)")
    print(f"  text identical to what was uploaded: {exact} of {len(docs)}")
    print(f"  files downloaded: {gets.count} (the {MEDIA_FILES} media files were skipped by the listing filter)")
    print(f"  document id: {loaded[0].id}  (stable, so a vector store upsert replaces instead of duplicating)")
    if exact != len(docs) or gets.count != len(docs):
        sys.exit("XNSLoader check failed")


def run_stock_langchain(cfg, bucket: str, docs: dict[str, str]) -> None:
    from langchain_community.document_loaders import S3DirectoryLoader

    loader = S3DirectoryLoader(
        bucket, prefix="docs/", endpoint_url=cfg.endpoint, region_name=cfg.region or "us-east-1",
        aws_access_key_id=cfg.access_key_id, aws_secret_access_key=cfg.secret_access_key,
    )
    loaded, secs = timed(loader.load)
    exact = sum(1 for d in loaded if docs.get(d.metadata["source"].split(f"{bucket}/", 1)[-1]) == d.page_content)
    print(f"S3DirectoryLoader:   {len(loaded)} documents in {secs:.1f} s ({len(loaded) / secs:.1f} docs/s)")
    print(f"  text identical to what was uploaded: {exact} of {len(docs)}")


def run_stock_llamaindex(cfg, bucket: str, docs: dict[str, str]) -> None:
    from llama_index.readers.s3 import S3Reader

    reader = S3Reader(
        bucket=bucket, prefix="docs/", s3_endpoint_url=cfg.endpoint,
        aws_access_id=cfg.access_key_id, aws_access_secret=cfg.secret_access_key,
    )
    loaded, secs = timed(reader.load_data)
    texts = set(docs.values())
    exact = sum(1 for d in loaded if d.text in texts)
    print(f"LlamaIndex S3Reader: {len(loaded)} documents in {secs:.1f} s ({len(loaded) / secs:.1f} docs/s)")
    print(f"  text identical to what was uploaded: {exact} of {len(docs)}")


def cleanup(s3, bucket: str) -> None:
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket):
        keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
        if keys:
            s3.delete_objects(Bucket=bucket, Delete={"Objects": keys, "Quiet": True})


def demo(bucket: str, n: int, compare: bool, keep: bool) -> None:
    cfg = resolve_config()
    s3 = client(cfg)
    docs = corpus(n)
    print(f"Uploading {n} text documents and {MEDIA_FILES} media files to {bucket} ...")
    seed(s3, bucket, docs)
    try:
        run_xns_loader(cfg, bucket, docs)
        if compare:
            run_stock_langchain(cfg, bucket, docs)
            run_stock_llamaindex(cfg, bucket, docs)
    finally:
        if not keep:
            cleanup(s3, bucket)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("demo", help="upload a corpus, load it, check every document, clean up")
    d.add_argument("--bucket", default=os.environ.get("XNS_BUCKET", "xns-cookbook-loaders"))
    d.add_argument("--docs", type=int, default=500, help="number of text documents (default 500)")
    d.add_argument("--compare", action="store_true",
                   help="also run the stock LangChain and LlamaIndex S3 loaders (pip install -r requirements-compare.txt)")
    d.add_argument("--keep", action="store_true", help="leave the files in the bucket")
    args = parser.parse_args(argv)
    demo(args.bucket, args.docs, args.compare, args.keep)


if __name__ == "__main__":
    main()
