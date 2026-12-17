# XNS AI Cookbooks

Working recipes for AI pipelines on [XNS](https://xns.tech) — S3-compatible
storage with a $6 plan and a $12 plan. Every recipe runs on either one. On the
$12 plan, reads carry no download or request fee; the $6 plan starts with a
100 GB free tier.

Every time a RAG pipeline re-reads a corpus, a training job pulls a checkpoint,
or an agent fetches a shared artifact,
on the $12 plan the storage side of that read carries no download or request fee —
compute and model API costs are yours as usual. These recipes target the
workflows where repeated reads dominate the storage bill.

Each recipe states its limitations explicitly. These are starter recipes —
single-process, happy-path — and each one says exactly where that stops
being enough. The first four build their index in memory and lose it at
exit; [Persistent Index](persistent-index/) is the one that does not, and
is where to go when re-embedding on every run stops being acceptable.

## Recipes

| Recipe | Pipeline | Status |
|--------|----------|--------|
| [Multimodal RAG](multimodal-rag/) | Video speech + frames → transcripts + vision captions cached in XNS → query | Ready |
| [Agentic Document Parsing](agentic-doc-parsing/) | PDFs/spreadsheets → local Docling parse → structured JSON, cached per document | Ready |
| [Fine-Tune Checkpointing](finetune-checkpointing/) | Model weights ↔ GPU clusters via S3 multipart | Ready |
| [Agent Workspace](agent-workspace/) | CrewAI agents exchanging artifacts through a shared bucket | Ready |
| [Persistent Index](persistent-index/) | Qdrant collection snapshotted to XNS; a cold container restores and queries without re-embedding | Ready |
| [boto3 at Scale](boto3-at-scale/) | boto3 settings for 64-thread writers, large checkpoints, presigned hand-offs and paged listings | Ready |
| [xns-cli for s5cmd Users](xns-cli-for-s5cmd/) | The s5cmd command line, run through `xns`, with a script that compares both against your Relayer | Ready |
| [LangChain and LlamaIndex Loaders](langchain-loaders/) | Bucket → `XNSLoader` or LlamaIndex `S3Reader` → Documents with stable ids, checked against the stock S3 loaders | Ready |
| [MLflow Artifacts](mlflow-artifacts/) | MLflow run → checkpoints, eval files, dataset lineage and registered models in XNS → read back, delete, `mlflow gc` | Ready |
| [DuckDB and Parquet](duckdb-parquet/) | DuckDB → partitioned Parquet in XNS → aggregate scans and point lookups in place, every answer checked | Ready |
| [Hugging Face Datasets](hf-datasets/) | `datasets` → `save_to_disk`, Parquet shards and streaming on `s3://` paths → every row checked, plus what the cache does after an overwrite | Ready |
| [Ray Data and Ray Tune](ray-data/) | Ray Data Parquet in XNS → parallel reads; Tune checkpoints in XNS → a killed trial resumes from its last checkpoint | Ready |

Each recipe includes three things:

1. **Architecture blueprint** — a text diagram showing where XNS sits in the
   pipeline and why it matters there that reads on the $12 plan carry no
   download or request fee.
2. **Runnable script** — Python, under 60 seconds on a laptop once prerequisites
   are in place.
3. **Config block** — JSON to wire XNS into Claude Desktop, Cursor, or any MCP
   client.

## Prerequisites

You need a running XNS Relayer (the S3 gateway). Two paths:

**Docker Compose** (if you have a Linux host with Docker):

```bash
git clone https://github.com/xns-cloud/relayer-quickstart
cd relayer-quickstart
docker compose up -d
```

**AI-assisted setup** (the MCP server walks you through it):

```bash
claude mcp add relayer -- npx @xns-cloud/relayer-mcp@latest
```

Then ask the agent to *"set up XNS storage."* It asks which plan you
want, then handles prerequisites, account registration, install, and credential
provisioning. Either path writes `~/.xns/credentials`, which every recipe reads
automatically.

## Links

- [XNS](https://xns.tech) — S3-compatible cloud object storage with two plans. The $6 plan: $6.00 per TB per month (1 TB = 1024 GB), with a 100 GB free tier for new accounts. 30-day minimum retention, no early-delete fee. The $12 plan: $12.00 per TB per month (1 TB = 1024 GB). Unlimited downloads. No request fees. 30-day minimum retention, no early-delete fee. Downloads are unlimited for ordinary use. If one account's traffic ever puts service to other customers at risk, we'll contact you and may limit it. Choose the $6 plan for backups, archives and trying XNS out. Choose the $12 plan for data you read often, such as AI agents and RAG. See [xns.tech/pricing](https://xns.tech/pricing) for pricing and [xns.tech/ai-agent-storage](https://xns.tech/ai-agent-storage) for the $12 plan.
- [relayer-quickstart](https://github.com/xns-cloud/relayer-quickstart) — Docker Compose setup
- [relayer-mcp](https://github.com/xns-cloud/relayer-mcp) — MCP server for AI code assistants
- [langchain-xns](https://github.com/xns-cloud/langchain-xns) — LangChain loaders and stores
- [S3 compatibility](https://xns.tech/s3-compatibility) — conformance test results

## License

[Apache-2.0](LICENSE)
