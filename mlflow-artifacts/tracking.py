"""MLflow with its artifact store on XNS, and a demo that runs a full model lifecycle.

Point MLflow at XNS in your own code:

    from tracking import use_xns
    use_xns()                                   # sets MLFLOW_S3_ENDPOINT_URL and keys
    mlflow.create_experiment("my-exp", artifact_location="s3://my-bucket/mlflow")

Or run the demo:

    python tracking.py demo --bucket my-bucket

Credentials resolve from XNS_ENDPOINT / XNS_ACCESS_KEY_ID / XNS_SECRET_ACCESS_KEY,
or from ~/.xns/credentials.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MiB = 1024 * 1024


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


def use_xns(cfg: dict | None = None) -> dict:
    """Set the environment MLflow's S3 artifact store reads.

    MLflow talks to S3 through boto3, which takes its endpoint from
    MLFLOW_S3_ENDPOINT_URL and its keys and retry settings from the standard
    AWS variables. Adaptive retries ride out the 503 SlowDown a Relayer sends
    past 32 uploads at once, which log_artifacts on a big folder can reach.
    """
    cfg = cfg or resolve_config()
    os.environ["MLFLOW_S3_ENDPOINT_URL"] = cfg["endpoint"]
    os.environ["AWS_ACCESS_KEY_ID"] = cfg["access_key_id"]
    os.environ["AWS_SECRET_ACCESS_KEY"] = cfg["secret_access_key"]
    os.environ["AWS_DEFAULT_REGION"] = cfg["region"]
    os.environ.setdefault("AWS_RETRY_MODE", "adaptive")
    os.environ.setdefault("AWS_MAX_ATTEMPTS", "10")
    return cfg


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(MiB), b""):
            h.update(block)
    return h.hexdigest()


def write_random(path: str, size: int) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        left = size
        while left:
            n = min(left, 8 * MiB)
            f.write(os.urandom(n))
            left -= n
    return path


def s3_client(cfg: dict):
    import boto3

    return boto3.client("s3", endpoint_url=cfg["endpoint"], region_name=cfg["region"],
                        aws_access_key_id=cfg["access_key_id"], aws_secret_access_key=cfg["secret_access_key"])


def ensure_bucket(cfg: dict, bucket: str) -> None:
    s3 = s3_client(cfg)
    try:
        s3.head_bucket(Bucket=bucket)
    except s3.exceptions.ClientError:
        s3.create_bucket(Bucket=bucket)


def delete_prefix(cfg: dict, bucket: str, prefix: str) -> None:
    s3 = s3_client(cfg)
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
        if keys:
            s3.delete_objects(Bucket=bucket, Delete={"Objects": keys, "Quiet": True})


def count_keys(cfg: dict, bucket: str, prefix: str) -> int:
    pages = s3_client(cfg).get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
    return sum(page.get("KeyCount", 0) for page in pages)


def demo(bucket: str, checkpoint_mib: int, small: int) -> None:
    cfg = use_xns()
    ensure_bucket(cfg, bucket)
    import mlflow
    import pandas as pd

    class Echo(mlflow.pyfunc.PythonModel):
        def predict(self, context, model_input, params=None):
            return model_input

    work = tempfile.mkdtemp(prefix="xns-mlflow-")
    tracking = f"sqlite:///{work}/mlflow.db"
    mlflow.set_tracking_uri(tracking)
    stamp = int(time.time())
    model_name = f"xns-cookbook-model-{stamp}"
    exp = mlflow.create_experiment(f"xns-cookbook-{stamp}", artifact_location=f"s3://{bucket}/mlflow")

    ckpt = write_random(f"{work}/ckpt/model.safetensors", checkpoint_mib * MiB)
    for i in range(small):
        write_random(f"{work}/eval/shard-{i % 10:02d}/case-{i:05d}.json", 2048)
    weights = write_random(f"{work}/weights.bin", 8 * MiB)
    df = pd.DataFrame({"id": range(10_000), "label": [i % 3 for i in range(10_000)]})
    df.to_parquet(f"{work}/train.parquet")

    with mlflow.start_run(experiment_id=exp) as run:
        run_id = run.info.run_id
        t = time.perf_counter()
        mlflow.log_artifact(ckpt, "checkpoints")
        up = checkpoint_mib / (time.perf_counter() - t)
        t = time.perf_counter()
        mlflow.log_artifacts(f"{work}/eval", "eval")
        files_per_s = small / (time.perf_counter() - t)
        mlflow.log_artifact(f"{work}/train.parquet", "data")
        source = f"s3://{bucket}/mlflow/{run_id}/artifacts/data/train.parquet"
        mlflow.log_input(mlflow.data.from_pandas(df, source=source, name="train"), context="training")
        info = mlflow.pyfunc.log_model(name="model", python_model=Echo(), artifacts={"weights": weights},
                                pip_requirements=[], registered_model_name=model_name)
    print(f"logged run      : {checkpoint_mib} MiB checkpoint at {up:.1f} MiB/s, "
          f"{small} eval files at {files_per_s:.1f} files/s, dataset, registered model")

    t = time.perf_counter()
    got = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="checkpoints", dst_path=f"{work}/back")
    down = checkpoint_mib / (time.perf_counter() - t)
    same = sha256(f"{got}/model.safetensors") == sha256(ckpt)
    print(f"checkpoint back : {down:.1f} MiB/s, SHA-256 {'matches' if same else 'DIFFERS'}")

    got = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="eval", dst_path=f"{work}/back-eval")
    back = glob.glob(f"{got}/**/*.json", recursive=True)
    print(f"eval files back : {len(back)} of {small}")

    dataset = mlflow.get_run(run_id).inputs.dataset_inputs[0].dataset
    rows = len(pd.read_parquet(mlflow.data.get_source(dataset).load()))
    print(f"dataset lineage : '{dataset.name}' loads from its s3:// source, {rows} rows")

    version = mlflow.MlflowClient().search_model_versions(f"name='{model_name}'")[0].version
    model_dir = mlflow.artifacts.download_artifacts(f"models:/{model_name}/{version}", dst_path=f"{work}/model")
    found = glob.glob(f"{model_dir}/**/weights.bin", recursive=True)
    loaded = mlflow.pyfunc.load_model(f"models:/{model_name}/{version}")
    model_ok = bool(found) and sha256(found[0]) == sha256(weights) and loaded is not None
    print(f"registry        : {model_name} v{version} loads, weights {'match' if model_ok else 'DIFFER'}")

    before = count_keys(cfg, bucket, f"mlflow/{run_id}/")
    mlflow.delete_run(run_id)
    subprocess.run([sys.executable, "-m", "mlflow", "gc", "--backend-store-uri", tracking, "--run-ids", run_id],
                   check=True, capture_output=True)
    after = count_keys(cfg, bucket, f"mlflow/{run_id}/")
    print(f"delete + gc     : {before} objects under the run, {after} left")

    # The registered model keeps its own files; remove the demo's model too.
    mlflow.MlflowClient().delete_registered_model(model_name)
    model_prefix = f"mlflow/models/{info.model_id}/"
    delete_prefix(cfg, bucket, model_prefix)
    left = count_keys(cfg, bucket, model_prefix)
    print(f"model removed   : registry entry deleted, {left} model files left")

    if not (same and len(back) == small and rows == 10_000 and model_ok and after == 0 and left == 0):
        sys.exit("MLflow check failed")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("demo", help="log a run, read it all back, delete it")
    d.add_argument("--bucket", default=os.environ.get("XNS_BUCKET", "xns-cookbook-mlflow"))
    d.add_argument("--checkpoint-mib", type=int, default=256, help="checkpoint size in MiB (default 256)")
    d.add_argument("--small", type=int, default=200, help="number of small eval files (default 200)")
    args = parser.parse_args(argv)
    demo(args.bucket, args.checkpoint_mib, args.small)


if __name__ == "__main__":
    main()
