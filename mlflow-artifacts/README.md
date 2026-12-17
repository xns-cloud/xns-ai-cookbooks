# MLflow Artifacts on XNS

Keep MLflow's artifacts (checkpoints, eval outputs, datasets and
registered models) in an XNS bucket. Tracking data (runs, parameters,
metrics) stays in whatever backend you use now; only artifacts go to
object storage. The demo runs a whole model lifecycle against your bucket
and checks every step.

> **Cost boundary:** on the XNS $12 plan, reads carry no download or request
> fee. Stored capacity and your own compute and transfer time still apply.
> See [xns.tech/pricing](https://xns.tech/pricing) for rates.

```yaml
recipe:
  name: mlflow-artifacts
  mlflow: ">= 3.0"
  artifact_location: s3://<bucket>/mlflow
  environment:
    MLFLOW_S3_ENDPOINT_URL: your Relayer address
    AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY: your XNS keys
    AWS_RETRY_MODE: adaptive
    AWS_MAX_ATTEMPTS: "10"
```

## Quickstart

1. A running XNS Relayer with `~/.xns/credentials` written. See the
   [prerequisites](../README.md#prerequisites).
2. Install and run:

```bash
pip install -r requirements.txt
python tracking.py demo --bucket my-bucket
```

The demo keeps its tracking data in a temporary SQLite file, logs a run to
XNS, reads everything back, then deletes the run and its model.
`--checkpoint-mib` and `--small` change the sizes. Example output, client
on the Relayer's own machine:

```
logged run      : 256 MiB checkpoint at 167.6 MiB/s, 200 eval files at 9.7 files/s, dataset, registered model
checkpoint back : 305.7 MiB/s, SHA-256 matches
eval files back : 200 of 200
dataset lineage : 'train' loads from its s3:// source, 10000 rows
registry        : xns-cookbook-model-1797532439 v1 loads, weights match
delete + gc     : 202 objects under the run, 0 left
model removed   : registry entry deleted, 0 model files left
```

Your numbers depend on your network and on where the Relayer runs.

## Setup in your own code

MLflow reaches S3 through boto3. Give it the Relayer's address and your
keys through the environment, and put the experiment's artifacts in your
bucket:

```bash
export MLFLOW_S3_ENDPOINT_URL=https://<your Relayer>:9443
export AWS_ACCESS_KEY_ID=...  AWS_SECRET_ACCESS_KEY=...
export AWS_RETRY_MODE=adaptive AWS_MAX_ATTEMPTS=10
```

```python
import mlflow

exp = mlflow.create_experiment("my-exp", artifact_location="s3://my-bucket/mlflow")
with mlflow.start_run(experiment_id=exp):
    mlflow.log_artifact("model.safetensors", "checkpoints")
```

Or call `use_xns()` from [`tracking.py`](tracking.py), which sets the same
variables from `XNS_*` or `~/.xns/credentials`.

## What the demo checks

| Step | What it proves |
|---|---|
| Checkpoint upload and download | A large file round-trips byte for byte |
| Eval folder | `log_artifacts` on a folder of small files, all of them back |
| Dataset lineage | A dataset logged with an `s3://` source loads back from XNS |
| Model registry | A registered model loads by `models:/name/version`, weights intact |
| `mlflow gc` | Deleting a run removes its artifacts from the bucket |

## Notes

- **Retries.** A Relayer takes 32 uploads at a time and answers
  `503 SlowDown` past that. `AWS_RETRY_MODE=adaptive` and
  `AWS_MAX_ATTEMPTS=10` let boto3 back off and finish when several
  training jobs log at once.
- **Folders of small files.** MLflow's S3 store uploads a folder one file
  at a time, so `log_artifacts` on thousands of small files is bound by
  round trips, not bandwidth. Zip a large folder of small files and log
  the archive if upload time matters.
- **Registered models keep their own files.** In MLflow 3 a logged model
  is stored under `mlflow/models/<model id>/`, separate from the run.
  `mlflow gc` on the run does not remove it; deleting the registered model
  and that prefix does, as the demo shows.

## Tests

`python test_tracking.py` checks credential resolution and the environment
MLflow reads, without reaching a Relayer. CI runs it.
