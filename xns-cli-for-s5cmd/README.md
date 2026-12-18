# Looking for s5cmd? Use xns-cli

xns-cli is the XNS command-line tool (the command is `xns`), built from
[s5cmd](https://github.com/peak/s5cmd) 2.3.0 (MIT, credited in its `NOTICE`
file). It keeps s5cmd's commands, wildcards, `run` files and output, and
its flags apart from the AWS-only ones listed below, and passes the test suite it inherited from s5cmd. On top of that it adds
the XNS steps: signing in with your Relayer keys, saved profiles, and
connecting Claude Desktop.

If your pipelines already call s5cmd against XNS, they keep working. If
you are starting fresh, use xns-cli.

> **Cost boundary:** on the XNS $12 plan, reads carry no download or request
> fee. Stored capacity and your own compute and transfer time still apply.
> See [xns.tech/pricing](https://xns.tech/pricing) for rates.

```yaml
recipe:
  name: xns-cli-for-s5cmd
  replaces: s5cmd 2.3.0
  same: cp, ls, du, cat, head, pipe, mv, rm, sync, run, presign, mb, rb, --json, wildcards
  noted: AWS-only flags (storage class, Glacier, regions, requester pays) run with a note
  refused: KMS options and select
  added: auth login, profiles, register, mcp install
```

## Install

Downloads come from `releases.xns.tech`, one file per platform, each with a
SHA-256 file beside it. Linux, Intel/AMD:

```bash
curl -fLO https://releases.xns.tech/xns-cli/release/linux-amd64/xns
curl -fLO https://releases.xns.tech/xns-cli/release/linux-amd64/xns.sha256
sha256sum -c xns.sha256
chmod +x xns
./xns version
```

Other platforms (`linux-arm64`, `darwin-amd64`, `darwin-arm64`,
`windows-amd64`) use the same path with their name in place of
`linux-amd64`.

## Switch

The same command line works with either name:

```bash
s5cmd --endpoint-url "$XNS_ENDPOINT" cp './data/*' s3://my-bucket/data/
xns   --endpoint-url "$XNS_ENDPOINT" cp './data/*' s3://my-bucket/data/
```

Both read `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`. With `xns` you
can instead sign in once and drop the endpoint flag:

```bash
xns auth login --endpoint <your Relayer address> --access-key <your access key>
xns cp './data/*' s3://my-bucket/data/
```

`xns auth login` saves the keys to `~/.xns/credentials`, which the other
recipes here read too. Note that when `AWS_ACCESS_KEY_ID` is set, `xns`
uses it and skips the saved profile, unless you pass `--profile`.

## Check it yourself

[`compare.sh`](compare.sh) runs the same commands through both tools against
your Relayer and compares the output, with bucket names and dates masked:

```bash
export XNS_ENDPOINT=https://<your Relayer>:9443
export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=...
./compare.sh my-test        # makes my-test-s5cmd and my-test-xns, empties them at the end
```

Output against a Relayer, s5cmd v2.3.0 and xns v0.3.0:

```
PASS  cp-upload       same output (53 lines)
PASS  ls              same output (53 lines)
PASS  du              same output (1 lines)
PASS  cat             same output (1 lines)
PASS  head-json       same output (1 lines)
PASS  pipe-then-cat   same output (1 lines)
PASS  mv              same output (1 lines)
PASS  cp-server-side  same output (1 lines)
PASS  sync            same output (53 lines)
PASS  sync-again      same output (0 lines)
PASS  run-file        same output (2 lines)
PASS  cp-download     same output (53 lines)
PASS  rm-wildcard     same output (50 lines)
PASS  ls-after-rm     same output (3 lines)
PASS  bytes-s5cmd     downloaded files match the source
PASS  presign-s5cmd   presigned URL returns the same bytes
PASS  bytes-xns       downloaded files match the source
PASS  presign-xns     presigned URL returns the same bytes
All steps: same output from s5cmd and xns.
```

## What is different

Some s5cmd options only mean something on AWS. From `xns` v0.3.1, most of
them no longer stop a script: the command runs and prints a one-line note
on standard error saying what XNS does instead. They are left out of
`--help`. Only the KMS options and `select` stop the command.

| s5cmd option or command | Where | What `xns` does |
|---|---|---|
| `--storage-class` | cp, mv, sync, pipe | Runs and notes that XNS has no storage classes: every file stays online, with no archive tier or restore wait |
| `--force-glacier-transfer`, `--ignore-glacier-warnings` | cp, mv, sync | Runs and notes that XNS has no Glacier or archive tier; every file reads back right away |
| `--source-region`, `--destination-region` | cp, mv, sync | Runs and notes that XNS has no regions; your Relayer reaches the whole network |
| `--request-payer` | global | Runs and notes that XNS has no requester-pays buckets |
| `--sse-kms-key-id`, `--sse aws:kms` | cp, mv, sync, pipe | Stops with a message that XNS does not use AWS KMS keys; `--sse AES256` is the encryption option |
| `select` | command | Stops: XNS storage does not support S3 Select, and `xns select` says so |

And it adds:

| Command | What it does |
|---|---|
| `xns auth login` / `xns auth status` | Save and check Relayer keys, several profiles side by side |
| `xns register` | Create an XNS account from the terminal |
| `xns mcp install` | Connect Claude Desktop |

## Tests

CI runs `shellcheck` on `compare.sh`. The comparison itself needs a Relayer
and both tools, so it runs where you run it.
