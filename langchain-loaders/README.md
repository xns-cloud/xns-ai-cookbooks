# LangChain and LlamaIndex Loaders on XNS

Load the documents in an XNS bucket into LangChain with `XNSLoader` from
[langchain-xns](https://pypi.org/project/langchain-xns/), or into
LlamaIndex with its stock S3 reader. The demo uploads a corpus, loads it,
checks every document against what was uploaded, and, with `--compare`,
runs the stock LangChain and LlamaIndex S3 loaders over the same files.

> **Cost boundary:** on the XNS $12 plan, reads carry no download or request
> fee. Stored capacity and your own compute and transfer time still apply.
> See [xns.tech/pricing](https://xns.tech/pricing) for rates.

```yaml
recipe:
  name: langchain-loaders
  langchain: langchain-xns >= 0.1.2 (XNSLoader)
  llamaindex: llama-index-readers-s3 (S3Reader with s3_endpoint_url)
  credentials: XNS_* environment variables or ~/.xns/credentials
  filter: prefix on the server, suffixes and glob on the listing
  document_id: s3://bucket/key
```

## Quickstart

1. A running XNS Relayer with `~/.xns/credentials` written. See the
   [prerequisites](../README.md#prerequisites).
2. Install and run:

```bash
pip install -r requirements.txt
python loaders.py demo --bucket my-bucket

# Also run the stock LangChain and LlamaIndex S3 loaders on the same files:
pip install -r requirements-compare.txt
python loaders.py demo --bucket my-bucket --compare
```

The demo uploads 500 text documents and 20 one-MiB media files, loads the
text, and deletes what it wrote. `--docs` and `--keep` change that.
Example output, client on the Relayer's own machine:

```
XNSLoader:           500 documents in 12.9 s (38.8 docs/s)
  text identical to what was uploaded: 500 of 500
  files downloaded: 500 (the 20 media files were skipped by the listing filter)
  document id: s3://my-bucket/docs/0/doc-00000.txt  (stable, so a vector store upsert replaces instead of duplicating)
S3DirectoryLoader:   500 documents in 51.1 s (9.8 docs/s)
  text identical to what was uploaded: 500 of 500
LlamaIndex S3Reader: 500 documents in 13.6 s (36.7 docs/s)
  text identical to what was uploaded: 500 of 500
```

Your numbers depend on your network and on where the Relayer runs.

## Architecture

```
  XNS bucket                               your app
  ----------                               --------
  docs/**/*.txt  --list (prefix)-->  XNSLoader  --suffix/glob filter-->  GET only matching files
  media/*.bin    (listed, never fetched)       |
                                               v
                                   Documents, id = s3://bucket/key
                                               |
                          splitter -> embeddings -> vector store (upsert by id)
```

## LangChain: `XNSLoader`

```python
from langchain_xns import XNSLoader

docs = XNSLoader("my-bucket", prefix="docs/", suffixes=(".txt", ".md")).load()
```

What it does that the stock `S3DirectoryLoader` does not:

- **No connection settings in your code.** It reads the endpoint and keys
  from `XNS_ENDPOINT`, `XNS_ACCESS_KEY_ID` and `XNS_SECRET_ACCESS_KEY`, or
  from `~/.xns/credentials`, which `xns auth login` writes.
- **Filters before downloading.** `prefix` goes to the server; `suffixes`
  and `glob` are checked against the listing, so a file that does not match
  is never downloaded. In the demo, the 20 media files cost a listing entry
  each and no download.
- **Stable document ids.** Each document's id is `s3://bucket/key`, so
  re-indexing a changed file replaces its vectors in a store that upserts
  by id instead of adding a second copy.
- **Text as stored.** It streams the file and decodes it; there is no
  parsing step. Use `XNSBlobLoader` with a parser for PDFs and other binary
  formats.

Why the stock LangChain loader is slower: `S3DirectoryLoader` downloads
each file to a temporary folder and runs it through the Unstructured
library before returning it. That work is the difference in the demo, not
the storage. If you need Unstructured's parsing, keep the stock loader and
pass `endpoint_url`:

```python
from langchain_community.document_loaders import S3DirectoryLoader

loader = S3DirectoryLoader(
    "my-bucket", prefix="docs/", endpoint_url=XNS_ENDPOINT, region_name="us-east-1",
    aws_access_key_id=XNS_ACCESS_KEY_ID, aws_secret_access_key=XNS_SECRET_ACCESS_KEY,
)
```

## LlamaIndex: `S3Reader`

The stock reader works with XNS once it has the endpoint:

```python
from llama_index.readers.s3 import S3Reader

reader = S3Reader(
    bucket="my-bucket", prefix="docs/", s3_endpoint_url=XNS_ENDPOINT,
    aws_access_id=XNS_ACCESS_KEY_ID, aws_access_secret=XNS_SECRET_ACCESS_KEY,
)
docs = reader.load_data()
```

It downloads the prefix to a temporary folder and reads it with
LlamaIndex's `SimpleDirectoryReader`, so each file type is read the way
that reader reads it.

## Limits

- `XNSLoader` reads one file at a time. For very large corpora, run
  several loaders over different prefixes in parallel.
- `XNSLoader` refuses files over 64 MiB by default, before downloading
  them. Pass `on_oversize="skip"` to skip them or `max_bytes=None` to lift
  the limit.
- The demo's own uploads run 16 at a time, under the 32 uploads a Relayer
  takes at once.

## Tests

`python test_loaders.py` checks the corpus, the client settings and the
download counter without reaching a Relayer. CI runs it.
