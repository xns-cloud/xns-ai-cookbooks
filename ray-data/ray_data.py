"""Ray Data and Ray Tune on XNS, and a demo that proves both.

Point Ray at XNS in your own code:

    from ray_data import xns_filesystem
    fs = xns_filesystem()
    ray.data.read_parquet("my-bucket/train", filesystem=fs)

Or run the demo:

    python ray_data.py demo --bucket my-bucket

Credentials resolve from XNS_ENDPOINT / XNS_ACCESS_KEY_ID / XNS_SECRET_ACCESS_KEY,
or from ~/.xns/credentials.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

MiB = 1024 * 1024
STEPS = 6  # checkpoints the demo trial writes
KILL_AT = 2  # the step after which the demo kills its own worker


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


def filesystem_args(cfg: dict) -> dict:
    """Keyword arguments for pyarrow.fs.S3FileSystem.

    PyArrow wants the host and port in endpoint_override and the scheme on
    its own, so the Relayer's URL is split here.
    """
    url = urlsplit(cfg["endpoint"] if "://" in cfg["endpoint"] else f"https://{cfg['endpoint']}")
    return {
        "endpoint_override": url.netloc,
        "scheme": url.scheme,
        "access_key": cfg["access_key_id"],
        "secret_key": cfg["secret_access_key"],
        "region": cfg["region"],
        "allow_bucket_creation": True,
    }


def xns_filesystem(cfg: dict | None = None):
    """A PyArrow S3 filesystem on XNS, for Ray Data reads/writes and Ray Tune storage.

    The retry strategy rides out the 503 SlowDown a Relayer sends past
    32 uploads at once, which many Ray workers writing together can reach.
    """
    import pyarrow.fs as pafs

    return pafs.S3FileSystem(
        **filesystem_args(cfg or resolve_config()),
        retry_strategy=pafs.AwsStandardS3RetryStrategy(max_attempts=10),
    )


def entries_under(fs, path: str, files_only: bool = False) -> list:
    """Everything under a prefix, including the empty folder markers PyArrow writes."""
    import pyarrow.fs as pafs

    infos = fs.get_file_info(pafs.FileSelector(path, recursive=True, allow_not_found=True))
    infos += [i for i in fs.get_file_info([path]) if i.type != pafs.FileType.NotFound]
    return [i for i in infos if i.type == pafs.FileType.File or not files_only]


def save_weights(directory: str, size: int, step: int) -> None:
    body = os.urandom(size)
    Path(directory, "weights.bin").write_bytes(body)
    Path(directory, "sha").write_text(hashlib.sha256(body).hexdigest())
    Path(directory, "step").write_text(str(step))


def weights_intact(directory: str) -> bool:
    body = Path(directory, "weights.bin").read_bytes()
    return hashlib.sha256(body).hexdigest() == Path(directory, "sha").read_text()


def demo(bucket: str, rows: int, weights_mib: int) -> int:
    import ray
    from ray import tune

    try:  # Ray 2.43+
        from ray.tune import Checkpoint, CheckpointConfig, FailureConfig, RunConfig
    except ImportError:
        from ray.train import Checkpoint, CheckpointConfig, FailureConfig, RunConfig

    fs = xns_filesystem()
    fs.create_dir(bucket)  # no-op when the bucket exists
    root = f"{bucket}/ray-cookbook-{int(time.time())}"
    failures = []

    def check(ok: bool, what: str) -> None:
        if not ok:
            failures.append(what)
            print(f"FAIL: {what}")

    ray.init(num_cpus=4, object_store_memory=1_000_000_000, include_dashboard=False, log_to_driver=False)
    try:
        # 1. Ray Data writes a training set as Parquet files in the bucket.
        ds = ray.data.range(rows).map_batches(
            lambda b: {"id": b["id"], "x": b["id"] * 2, "g": b["id"] % 16}, batch_format="numpy"
        )
        t = time.time()
        ds.write_parquet(f"{root}/train", filesystem=fs)
        write_s = time.time() - t
        parquet = len(entries_under(fs, f"{root}/train", files_only=True))
        print(f"write parquet   : {rows:,} rows in {parquet} files, {rows / write_s:,.0f} rows/s")

        # 2. Workers read it back in parallel, twice; every row is accounted for.
        for attempt in ("first", "repeat"):
            t = time.time()
            back = ray.data.read_parquet(f"{root}/train", filesystem=fs)
            total = back.sum("x")
            read_s = time.time() - t
            check(total == rows * (rows - 1), f"{attempt} read sum {total}")
            print(f"read ({attempt:6}) : {rows / read_s:,.0f} rows/s, sum of x matches")
        check(back.count() == rows, "row count")

        # 3. A Tune trial checkpoints to XNS each step; its worker dies after
        #    step 2 and the restarted trial resumes from the last checkpoint.
        def trainable(config):
            start = 0
            ckpt = tune.get_checkpoint()
            if ckpt:
                with ckpt.as_directory() as d:
                    if not weights_intact(d):
                        raise RuntimeError("restored weights differ")
                    start = int(Path(d, "step").read_text()) + 1
            for i in range(start, STEPS):
                d = tempfile.mkdtemp()
                save_weights(d, config["weights"], i)
                tune.report({"step": i, "resumed_from": start}, checkpoint=Checkpoint.from_directory(d))
                if i == KILL_AT and start == 0:
                    os._exit(1)  # the worker dies without warning

        result = tune.Tuner(
            trainable,
            param_space={"weights": weights_mib * MiB},
            run_config=RunConfig(
                name="ckpt",
                storage_path=f"{root}/runs",
                storage_filesystem=fs,
                failure_config=FailureConfig(max_failures=2),
                checkpoint_config=CheckpointConfig(num_to_keep=2),
            ),
        ).fit()[0]
        check(result.error is None, f"trial error {result.error}")
        resumed = result.metrics.get("resumed_from", 0)
        check(result.metrics.get("step") == STEPS - 1 and resumed > 0, f"trial metrics {result.metrics}")
        with result.checkpoint.as_directory() as d:
            check(weights_intact(d), "final checkpoint weights")
        print(
            f"kill + resume   : worker killed after step {KILL_AT}, trial resumed at step {resumed} "
            f"from XNS, finished step {STEPS - 1}, {weights_mib} MiB weights intact"
        )
    finally:
        ray.shutdown()
        # delete_dir, not delete_dir_contents: the latter keeps the folder marker.
        if entries_under(fs, root):
            fs.delete_dir(root)
        left = len(entries_under(fs, root))
        check(left == 0, f"{left} objects left under {root}")
        print(f"cleanup         : {left} objects left")

    if failures:
        print(f"{len(failures)} check(s) failed")
        return 1
    print("all checks passed")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="write, read and checkpoint against your bucket, then clean up")
    d.add_argument("--bucket", required=True)
    d.add_argument("--rows", type=int, default=2_000_000)
    d.add_argument("--weights-mib", type=int, default=32)
    args = p.parse_args()
    return demo(args.bucket, args.rows, args.weights_mib)


if __name__ == "__main__":
    sys.exit(main())
