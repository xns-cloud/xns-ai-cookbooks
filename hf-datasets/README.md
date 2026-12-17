# Hugging Face Datasets on XNS

Keep Hugging Face datasets in an XNS bucket: `save_to_disk` and
`load_from_disk` on an `s3://` path, Parquet shards loaded with
`load_dataset`, and the same shards streamed without downloading them
first. The demo runs each one against your bucket and checks every row.

> **Cost boundary:** on the XNS $12 plan, reads carry no download or request
> fee, so re-reading a dataset every epoch or every run adds nothing to the
> storage bill. Stored capacity and your own compute and transfer time still
> apply. See [xns.tech/pricing](https://xns.tech/pricing) for rates.

```yaml
recipe:
  name: hf-datasets
  datasets: ">= 3.0"
  filesystem: s3fs
  storage_options:
    key / secret: your XNS keys
    client_kwargs: { endpoint_url: your Relayer address }
    config_kwargs: { s3: { addressing_style: path } }
```

## Quickstart

1. A running XNS Relayer with `~/.xns/credentials` written. See the
   [prerequisites](../README.md#prerequisites).
2. Install and run:

```bash
pip install -r requirements.txt
python hf_xns.py demo --bucket my-bucket
```

The demo writes 200,000 rows under a new prefix, reads them back every
way, overwrites one shard, then deletes everything it wrote. `--rows` and
`--shards` change the sizes; `--keep` leaves the objects in place. Example
output, with datasets 5.2.0 and the client on the Relayer's own machine:

```
save_to_disk    : 200000 rows in 8 shards at 184,907 rows/s
load_from_disk  : 590,470 rows/s, 200000 rows, ids ok
load_dataset    : 8 Parquet shards, 200000 rows, ids ok
streaming       : 76,589 rows/s, 200000 rows, ids ok
after overwrite : old cache returns the OLD rows; fresh cache returns the new rows, ok
cleanup         : 0 objects left under my-bucket/hf-cookbook-1797536089
```

Your numbers depend on your network and on where the Relayer runs.

## Setup in your own code

`datasets` reaches S3 through s3fs. Every call that takes an `s3://` path
also takes `storage_options`:

```python
from datasets import load_dataset, load_from_disk

opts = {
    "key": "...", "secret": "...",
    "client_kwargs": {"endpoint_url": "https://<your Relayer>:9443"},
    "config_kwargs": {"s3": {"addressing_style": "path"},
                      "retries": {"max_attempts": 10, "mode": "standard"}},
}

ds.save_to_disk("s3://my-bucket/my-dataset", storage_options=opts)
ds = load_from_disk("s3://my-bucket/my-dataset", storage_options=opts)

train = load_dataset("parquet", data_files="s3://my-bucket/shards/*.parquet",
                     storage_options=opts, split="train")
```

Or call `storage_options()` from [`hf_xns.py`](hf_xns.py), which builds
the same dict from `XNS_*` or `~/.xns/credentials`.

## What the demo checks

| Step | What it proves |
|---|---|
| `save_to_disk` / `load_from_disk` | A sharded dataset round-trips, every id back |
| `load_dataset("parquet", …)` | Parquet shards in the bucket load as one split |
| `streaming=True` | The same shards stream row by row with no download first |
| Overwrite in place | What the local cache does when a shard changes (below) |

## Notes

- **Overwriting a shard in place.** `load_dataset` keeps a local cache
  of what it loaded. After a shard is overwritten under the same key,
  loading again with that cache returns the old rows, even though the
  bucket holds the new file; the demo shows it. Either write changed data
  under a new key (`part-000-v2.parquet`), or load it with a fresh
  `cache_dir`.
- **Pass a new `storage_options` dict to each call.** `load_dataset` adds
  an `"hf"` entry to the dict you give it. Reusing that dict for a later
  write fails in s3fs with `unexpected keyword argument 'hf'`. Build the
  dict in a function and call it each time, as `hf_xns.py` does.
- **Retries.** A Relayer takes 32 uploads at a time and answers
  `503 SlowDown` past that. The retry setting lets a large `save_to_disk`
  back off and finish.

## Tests

`python test_hf_xns.py` checks credential resolution and the options
s3fs receives, without reaching a Relayer. CI runs it.
