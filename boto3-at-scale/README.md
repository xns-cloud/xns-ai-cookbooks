# boto3 at Scale on XNS

The boto3 settings that hold up when an AI pipeline fans out: many threads
writing small files, multi-gigabyte checkpoints, presigned hand-offs and
long listings. Copy `client()`, `UPLOAD` and `READ` from
[`xns_boto3.py`](xns_boto3.py) into your own code, or run the demo to see
them work against your bucket.

> **Cost boundary:** on the XNS $12 plan, reads carry no download or request
> fee. Stored capacity and your own compute and transfer time still apply.
> See [xns.tech/pricing](https://xns.tech/pricing) for rates.

```yaml
recipe:
  name: boto3-at-scale
  client: boto3 >= 1.36 with its default checksum settings
  addressing: path-style, SigV4
  retries: adaptive, 10 attempts
  upload: 64 MiB parts, 8 at a time
  download: 320 MiB parts (one XNS block), 4 at a time
  do_not:
    - set AWS_REQUEST_CHECKSUM_CALCULATION=WHEN_REQUIRED (not needed on XNS)
    - run more than 32 uploads at once per Relayer without adaptive retries
    - write credentials to logs, images, or source control
```

## Quickstart

1. A running XNS Relayer with `~/.xns/credentials` written. See the
   [prerequisites](../README.md#prerequisites).
2. Install and run:

```bash
pip install -r requirements.txt
python xns_boto3.py demo --bucket my-bucket
```

The demo writes 500 small objects from 64 threads, round-trips a 64 MiB
file, fetches it through a presigned URL, lists the prefix page by page,
and deletes what it wrote. `--small`, `--size-mib` and `--keep` change
that. Example output from a 1 GiB run, client on the Relayer's own machine:

```
small objects : 2000 x 16 KiB, 64 threads: put 52/s, get 76/s, SlowDown retries absorbed: 18
large file    : 1024 MiB: upload 189.5 MiB/s, download 574.6 MiB/s, SHA-256 matches
presigned GET : fetched with plain HTTP, SHA-256 matches
paged listing : 2001 keys under boto3-at-scale/f16c83f7/
cleaned up    : demo objects deleted
```

Your numbers depend on your network and on where the Relayer runs.

## The settings, and why

### Retries: adaptive, 10 attempts

A Relayer takes 32 uploads at a time. Past that it answers
`503 SlowDown` with a `Retry-After` header instead of queueing without
limit. boto3's default retry mode (standard, 3 attempts) can give up when
64 threads hit that at once. Adaptive mode backs the client off and keeps
going. The demo counts the retries it absorbed so you can see the back
pressure instead of guessing at it.

### Checksums: leave the defaults alone

Since boto3 1.36, uploads send a CRC checksum by default. Several
S3-compatible stores reject those requests, and the common workaround is
`AWS_REQUEST_CHECKSUM_CALCULATION=WHEN_REQUIRED` or pinning an old boto3.
XNS accepts the default checksums (CRC32, CRC32C, CRC64NVME, SHA-1 and
SHA-256), so neither workaround is needed.

### Downloads: ask for whole 320 MiB blocks

XNS stores every 320 MiB block as 120 pieces on independent hosts, and any
80 of them rebuild it. When a read asks for a whole block, the Relayer
requests all 120 and keeps the first 80 that arrive, so one slow host does
not hold the read back. Smaller ranged reads fetch only the pieces they
need. `READ` sets boto3's part size to one block.

This matters for data the Relayer has not cached yet: the first epoch,
a model loaded on a new node, a restore. Data the Relayer has read recently
comes from its local cache whatever the part size.

### Uploads: ordinary parts, a few at a time

`UPLOAD` uses 64 MiB parts, 8 at a time, which keeps one large upload well
under the Relayer's 32-upload limit and leaves room for other writers.

## Architecture

```
   ┌─────────────────────────────────────────────────────┐
   │  Your code (training job, RAG indexer, agent)       │
   │  boto3 client: SigV4, path-style, adaptive retries  │
   └──────────┬──────────────────────────────▲───────────┘
              │ PUT: 64 MiB parts            │ GET: 320 MiB parts
              ▼                              │
   ┌─────────────────────────────────────────────────────┐
   │  XNS Relayer (S3 gateway), run next to your compute │
   │  32 uploads at once, then 503 SlowDown + Retry-After│
   │  local read cache                                   │
   └──────────┬──────────────────────────────▲───────────┘
              │ each 320 MiB block → 120 pieces          │ first 80 of 120
              ▼                              │
   ┌─────────────────────────────────────────────────────┐
   │  XNS storage network: independent hosts             │
   └─────────────────────────────────────────────────────┘
```

## Limits of this recipe

- One process. For many processes writing at once, keep the total under 32
  concurrent uploads per Relayer, or keep adaptive retries on everywhere.
- `READ` holds up to four 320 MiB parts in flight; lower `max_concurrency`
  on small machines.
- Conditional writes (`If-None-Match`, `If-Match`) are not used here. Do
  not rely on them to arbitrate between concurrent writers yet.

## Tests

`python test_xns_boto3.py` checks the settings and the retry counter
without reaching a gateway.
