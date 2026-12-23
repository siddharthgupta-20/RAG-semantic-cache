# RAG + Semantic Cache — Ingestion Layer

```
ai_papers/<NN_Category>/*.pdf
   └─ scan → registry (dedupe by arXiv id / hash) → Docling parse (once)
        ├─ text   → section-aware chunks (+ "Table 2"/"Fig 3" mentions)
        ├─ table  → markdown + LLM summary
        └─ figure → PNG + VLM summary
      → embed (Ollama) → Postgres (pgvector HNSW + BM25) in 1 txn
      → evict related semantic-cache entries
```

## Setup (one time)
Needs: Python 3.10+, Docker Desktop running, Ollama (optional on host — uses GPU).
```bash
./setup.sh                      # checks, starts Postgres+Redis, pulls models, venv, schema
./setup.sh --skip-models
```

## Run
```bash
python -m ingestion.pipeline ingest --root ./ai_papers --dry-run   # preview
python -m ingestion.pipeline ingest --root ./ai_papers             # ingest
python -m ingestion.pipeline status                                # per category/status
```
Re-running only processes new/changed papers. Failed papers retry up to `MAX_ATTEMPTS` (default 3); force with `--retry-failed`.

## Paper identity
- arXiv id in filename (`1706.03762v5.pdf`) → `arxiv:1706.03762`, version-aware.
- Otherwise filename slug → `file:<slug>` (renaming a file = new paper).
- Category = subfolder name without the number prefix (`02_Computer_Vision` → `Computer_Vision`).

## Config (env vars)
See `ingestion/config.py`: `PG_DSN`, `OLLAMA_URL`, `EMBED_MODEL`, `EMBED_DIM`, `LLM_MODEL`, `VLM_MODEL`, `REDIS_URL`, `CACHE_INDEX`, ...
Changing `EMBED_DIM` requires a fresh DB.

## Chunking
Docling `HybridChunker`: splits on document structure (sections/paragraphs), max `CHUNK_MAX_TOKENS` (512)
measured with the embedding model's tokenizer, merges small siblings, prefixes heading path.
Skips References/Acknowledgements and pure-table chunks (tables have their own summary chunks).
After changing chunking: `python -m ingestion.pipeline ingest --root ... --force`

## Evaluation
```bash
python -m evaluation ingestion                    # failed rate, time/paper, chunks/paper, VLM coverage
python -m evaluation make-golden --n 100          # LLM questions -> eval/golden.jsonl (review it!)
python -m evaluation retrieval --note "baseline"  # Hit@k, MRR, nDCG@10, paper_hit@5, latency
python -m evaluation history                      # compare runs
```
Every run is stored in the `eval_runs` table; misses go to `eval/run_<id>_misses.jsonl`.

## Query
```bash
python -m rag "What BLEU does the Transformer reach on WMT14?"
python -m rag "..." --category RAG --no-rerank
python -m rag --chat
```

## Semantic cache
```bash
python -m cache stats                          # hit rate (L1/L2), entries, skips
python -m cache check "q1" "q2"                # why two questions hit/miss
python -m cache clear
python -m evaluation make-cache-set --n 50     # paraphrase + near-miss per golden question
python -m evaluation cache                     # threshold sweep -> recommended .env values
```
