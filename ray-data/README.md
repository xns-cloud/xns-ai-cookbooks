# Ray Data and Ray Tune on XNS

Keep Ray's training data and Tune checkpoints in an XNS bucket. Ray Data
writes and reads Parquet through PyArrow's S3 filesystem, and Ray Tune
stores each trial's checkpoints there, so a trial whose worker dies picks
up from its last checkpoint instead of starting over. The demo runs both
against your bucket and checks every step.

> **Cost boundary:** on the XNS $12 plan, reads carry no download or request
> fee, so every epoch that re-reads the training set and every restore from a
> checkpoint costs nothing on the storage side. Stored capacity and your own
> compute and transfer time still apply. See
> [xns.tech/pricing](https://xns.tech/pricing) for rates.

```yaml
recipe:
  name: ray-data
  ray: ">= 2.40"
  filesystem: pyarrow.fs.S3FileSystem
  settings:
    endpoint_override: host:port of your Relayer
    scheme: http or https
    retry_strategy: AwsStandardS3RetryStrategy(max_attempts=10)
  paths: bucket/prefix, no s3:// when a filesystem is passed
```

## Quickstart

1. A running XNS Relayer with `~/.xns/credentials` written. See the
   [prerequisites](../README.md#prerequisites).
2. Install and run:

```bash
pip install -r requirements.txt
python ray_data.py demo --bucket my-bucket
```

The demo starts a local Ray instance with 4 CPUs, works under a new
`ray-cookbook-<time>/` prefix, and deletes it at the end. `--rows` and
`--weights-mib` change the sizes. Example output, client on the Relayer's
own machine:

```
write parquet   : 2,000,000 rows in 16 files, 497,920 rows/s
read (first ) : 538,654 rows/s, sum of x matches
read (repeat) : 683,163 rows/s, sum of x matches
kill + resume   : worker killed after step 2, trial resumed at step 3 from XNS, finished step 5, 32 MiB weights intact
cleanup         : 0 objects left
all checks passed
```

Ray also prints a "worker died" error during the demo. That is the planned
kill in step 3, and the trial recovering from it is what the demo checks.
Your numbers depend on your network, your CPU and where the Relayer runs.

## Architecture

```
  Ray cluster (your machines)                      XNS
  ┌──────────────────────────┐             ┌──────────────────────┐
  │ Ray Data  write_parquet ─┼── PUT ─────▶│ bucket/train/*.parquet│
  │ Ray Data  read_parquet  ◀┼── GET ──────┤   (read every epoch)  │
  │                          │             │                      │
  │ Ray Tune trial ──────────┼── PUT ─────▶│ bucket/runs/<trial>/ │
  │   worker dies            │             │   checkpoint_00000N  │
  │ restarted trial ◀────────┼── GET ──────┤                      │
  └──────────────────────────┘             └──────────────────────┘
        PyArrow S3FileSystem ──▶ your Relayer (S3 gateway)
```

## Setup in your own code

Build one PyArrow filesystem and pass it to Ray wherever a path goes:

```python
import pyarrow.fs as pafs
import ray
from ray import tune

fs = pafs.S3FileSystem(
    endpoint_override="relayer.example.com:9443",
    scheme="https",
    access_key="...", secret_key="...", region="us-east-1",
    retry_strategy=pafs.AwsStandardS3RetryStrategy(max_attempts=10),
)

ds = ray.data.read_parquet("my-bucket/train", filesystem=fs)

tuner = tune.Tuner(
    train_fn,
    run_config=tune.RunConfig(
        storage_path="my-bucket/runs",
        storage_filesystem=fs,
        failure_config=tune.FailureConfig(max_failures=2),
    ),
)
```

Or call `xns_filesystem()` from [`ray_data.py`](ray_data.py), which builds
the same filesystem from `XNS_*` or `~/.xns/credentials`.

## What the demo checks

| Step | What it proves |
|---|---|
| Write Parquet | Ray Data writes a dataset to the bucket as Parquet files |
| Read twice | Workers read it back in parallel; the sum over every row matches both times |
| Kill and resume | A Tune trial checkpoints to XNS, its worker is killed, and the restarted trial resumes from the last checkpoint with its weights byte for byte |
| Cleanup | Nothing is left under the demo's prefix |

## Notes

- **Endpoint format.** PyArrow takes the Relayer's host and port in
  `endpoint_override` and the scheme in `scheme`, not one URL.
  `filesystem_args()` in the script splits the URL for you.
- **Retries.** A Relayer takes 32 uploads at a time and answers
  `503 SlowDown` past that. A large cluster writing at once can get there;
  the retry strategy lets PyArrow back off and finish.
- **Paths.** When you pass `filesystem=` or `storage_filesystem=`, paths
  are `bucket/prefix`, without `s3://`.
- **Deleting a prefix.** PyArrow keeps an empty folder marker after
  `delete_dir_contents`. Use `delete_dir` to remove a prefix completely.

## Tests

`python test_ray_data.py` checks credential resolution, the filesystem
arguments and the checkpoint integrity check, without reaching a Relayer
or installing Ray. CI runs it.
