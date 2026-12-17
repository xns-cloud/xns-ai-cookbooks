# DuckDB and Parquet on XNS

Write partitioned Parquet into an XNS bucket with DuckDB and query it where
it sits, with no download step and no database server. The demo writes a
table, scans it twice, looks up one row and checks every answer.

> **Cost boundary:** on the XNS $12 plan, reads carry no download or request
> fee, so scanning the same Parquet again does not add to the storage bill.
> Stored capacity and your own compute and transfer time still apply.
> See [xns.tech/pricing](https://xns.tech/pricing) for rates.

```yaml
recipe:
  name: duckdb-parquet
  duckdb: ">= 1.1"
  extension: httpfs
  secret:
    TYPE: s3
    ENDPOINT: <relayer host>:<port>   # no scheme
    USE_SSL: true                     # false for a plain-http Relayer
    URL_STYLE: path
  data: s3://<bucket>/<prefix>/g=<n>/*.parquet
```

## Quickstart

1. A running XNS Relayer with `~/.xns/credentials` written. See the
   [prerequisites](../README.md#prerequisites).
2. Install and run:

```bash
pip install -r requirements.txt
python query.py demo --bucket my-bucket
```

The demo writes 2,000,000 rows as Parquet split into 97 partition folders,
runs the same aggregate twice on fresh connections, looks up one row by id,
then deletes what it wrote. `--rows` changes the size and `--keep` leaves the
files in place. Example output with `--rows 20000000`, client on the
Relayer's own machine:

```
write           : 20,000,000 rows in 6.9 s (2,911,887 rows/s), 97 Parquet files
first scan      : 3.00 s, count/sum/groups match
repeat scan     : 2.31 s, count/sum/groups match
point lookup    : id 97005 in 0.14 s, value matches
cleanup         : 0 objects left
```

Your numbers depend on your network, your machine and where the Relayer runs.

## Setup in your own code

```sql
INSTALL httpfs;
LOAD httpfs;
CREATE SECRET xns (
    TYPE s3,
    KEY_ID '...',
    SECRET '...',
    ENDPOINT 'relayer.example.com:9443',
    USE_SSL true,
    URL_STYLE 'path',
    REGION 'us-east-1'
);

COPY (SELECT * FROM my_table) TO 's3://my-bucket/events' (FORMAT parquet, PARTITION_BY (day));
SELECT day, count(*) FROM read_parquet('s3://my-bucket/events/*/*.parquet', hive_partitioning = true) GROUP BY day;
```

Or in Python, `connect()` from [`query.py`](query.py) loads httpfs and
creates the secret from `XNS_*` or `~/.xns/credentials`:

```python
from query import connect

con = connect()
con.sql("SELECT count(*) FROM read_parquet('s3://my-bucket/events/*/*.parquet')").show()
```

## What the demo checks

| Step | What it proves |
|---|---|
| Partitioned write | `COPY ... PARTITION_BY` writes one folder per partition value, all listed back |
| First and repeat scan | `count(*)`, `sum(v)` and the partition count match the values computed from the data |
| Point lookup | A filtered read on the partition column and id returns the exact row |
| Cleanup | Every object the demo wrote is gone |

## Notes

- **Path-style URLs.** `URL_STYLE 'path'` is required. Without it DuckDB
  puts the bucket in the host name and reads
  fail with `Malformed S3 list response`.
- **Endpoint format.** DuckDB's `ENDPOINT` is `host:port` with no
  `https://`; the scheme goes in `USE_SSL`.
- **Keys in SQL.** `CREATE SECRET` holds your keys in plain text. Run it,
  but keep it out of logs, notebooks you share and query history you export.
- **Writing into an existing folder.** `COPY ... PARTITION_BY` refuses a
  target that already has files (`Directory ... is not empty`) unless you
  add `OVERWRITE` or `APPEND`. The demo writes to a new prefix each run.

## Tests

`python test_query.py` checks credential resolution and the secret DuckDB
receives, without reaching a Relayer. CI runs it.
