# RAG + Semantic Cache over AI research papers

Ask questions about 98 AI research papers (text, tables and figures) and get cited answers, fully local.
A semantic cache in front reuses answers for reworded questions.

```
ai_papers/<NN_Category>/*.pdf
   └─ scan → registry (dedupe by arXiv id / hash) → Docling parse (once)
        ├─ text   → section-aware chunks (+ "Table 2"/"Fig 3" mentions)
        ├─ table  → markdown + LLM summary
        └─ figure → PNG + VLM summary
      → embed (Ollama) → Postgres (pgvector HNSW + BM25) in 1 txn
      → evict related semantic-cache entries

question → semantic cache (Redis) ──hit──► cached answer (~6 s)
              │ miss
              ▼
           BM25 + vector → RRF top-20 → reranker → top-5 (max 3 per paper)
           → linked tables/figures → LLM (or VLM if figures) → cited answer
           → store in cache if answerable and confident
```

Stack: Python 3.13, ParadeDB Postgres (pgvector + pg_search), Redis Stack, Ollama
(`nomic-embed-text`, `qwen2.5:7b`, `qwen2.5vl:7b`), Docling, `BAAI/bge-reranker-v2-m3`.

## Results

Full report: [`findings.md`](findings.md) / [`findings.pdf`](findings.pdf).

| Area | Result |
|---|---|
| Ingestion | 98 / 98 papers, 0 failures, 7,436 chunks |
| Retrieval (user-style questions, 89) | hit@5 0.933, MRR 0.838; relevant chunk in top 5 for 97.8% (LLM-judged) |
| Retrieval (hand-written, 35) | all expected papers in top 5 for 91-97% |
| Answers (qwen2.5:7b, 75 answerable) | correctness 0.92, faithfulness 0.75 |
| Out-of-scope questions | correct "I don't know" 95% |
| Semantic cache | precision 0.95; 0% false hits on different questions about the same paper, 4.4% on one-word near-misses; hit answers in ~6 s vs ~80 s |

## Setup (one time)
Needs: Python 3.10+, Docker Desktop running, Ollama on the host.
```bash
./setup.sh                      # checks, starts Postgres+Redis, pulls models, venv, schema
./setup.sh --skip-models
cp .env.example .env            # then adjust; .env is git-ignored
```

### GPU
- **NVIDIA:** Ollama uses CUDA automatically.
- **Intel / AMD integrated GPU (no CUDA):** Ollama ≥ 0.12 with the Vulkan backend. Set user env vars
  `OLLAMA_VULKAN=1` and `OLLAMA_IGPU_ENABLE=1`, restart Ollama, check `ollama ps` shows `100% GPU`.
- **Reranker:** `RERANKER_DEVICE=GPU` runs it with OpenVINO on an Intel GPU (export cached in `data/models/`,
  ~5x faster than torch CPU); falls back to CPU if unavailable.
- Docling parsing stays on CPU unless PyTorch supports your GPU.

## Ingest
```bash
python -m ingestion.pipeline ingest --root ./ai_papers --dry-run   # preview
python -m ingestion.pipeline ingest --root ./ai_papers             # ingest
python -m ingestion.pipeline status                                # per category/status
```
Re-running only processes new/changed papers. Failed papers retry up to `MAX_ATTEMPTS` (default 3); force with `--retry-failed`.
On a laptop, ingest with `LLM_MODEL=qwen2.5:3b VLM_MODEL=qwen2.5vl:3b` and `--workers 2` (~10.5 h for 98 papers on an iGPU).

### Paper identity
- arXiv id in filename (`1706.03762v5.pdf`) → `arxiv:1706.03762`, version-aware.
- Otherwise filename slug → `file:<slug>` (renaming a file = new paper).
- Category = subfolder name without the number prefix (`02_Computer_Vision` → `Computer_Vision`).

### Chunking
Docling `HybridChunker`: splits on document structure (sections/paragraphs), max `CHUNK_MAX_TOKENS` (512)
measured with the embedding model's tokenizer, merges small siblings, prefixes heading path.
Skips References/Acknowledgements and pure-table chunks (tables have their own summary chunks).
After changing chunking: `python -m ingestion.pipeline ingest --root ... --force`

## Query
```bash
python -m rag "What BLEU does the Transformer reach on WMT14?"
python -m rag "..." --category RAG --no-rerank --no-cache
python -m rag --chat --warmup        # keeps models loaded (~3 s rerank instead of ~25 s cold)
```
Answers cite sources inline (`[1]`). If the top rerank score is below `MIN_ANSWER_CONF` (0.3) or the
sources do not contain the answer, it replies "I don't know based on the indexed papers."

## Semantic cache
Lookup: exact match → candidates (vector KNN + BM25 on cached questions) → rule guard (numbers, model sizes,
names, negations, opposite words) → similarity thresholds → one-word LLM check (`CACHE_VERIFY`) that both
questions need the same answer.
```bash
python -m cache stats                          # hit rate (L1/L2), entries, skips
python -m cache check "q1" "q2"                # why two questions hit/miss
python -m cache clear
```

## Evaluation
Every run is stored in the `eval_runs` table; per-question details go to `eval/run_<id>_*.jsonl`.
```bash
python -m evaluation ingestion                                   # failed rate, time/paper, chunks, VLM coverage
python -m evaluation history                                     # compare runs

# retrieval: hit@k, MRR, nDCG@10, paper_hit@5, latency
python -m evaluation make-golden --n 100                         # LLM questions -> review before use!
python -m evaluation make-golden --per-category 14 --rewrite --out eval/golden_v2_raw.jsonl   # user-style wording
python -m evaluation retrieval --golden eval/golden_v2.jsonl,eval/manual.jsonl --judge --note "..."

# answers: correctness, faithfulness, citation rate, refusals (LLM judge)
python -m evaluation generation --models "qwen2.5:7b/qwen2.5vl:7b,qwen2.5:3b/qwen2.5vl:3b"
python -m evaluation generation --resume                         # continue after a crash/restart

# cache: hit rate vs false hits (Wilson 95% bounds) + threshold sweep
python -m evaluation make-cache-set --n 50                       # paraphrase + near-miss per question
python -m evaluation cache --pairs eval/cache_pairs.jsonl,eval/cache_pairs_holdout.jsonl,eval/cache_pairs_v2.jsonl \
    --same-paper eval/golden.jsonl,eval/golden_v2.jsonl
```
Test sets in `eval/`: `golden.jsonl` (71), `golden_v2.jsonl` (89, user-style), `manual.jsonl` (35, hand-written
with reference answers), `unanswerable.jsonl` (19), `cache_pairs*.jsonl` (90 triples). `*_raw.jsonl` are before review.

## Config
All settings are env vars read in `ingestion/config.py`; `.env.example` lists the tuned values.
Main ones: `PG_DSN`, `REDIS_URL`, `OLLAMA_URL`, `LLM_MODEL`, `VLM_MODEL`, `EMBED_MODEL`, `RERANKER_MODEL`,
`RERANKER_DEVICE`, `MAX_PER_PAPER`, `MIN_ANSWER_CONF`, `OLLAMA_NUM_CTX`, `VLM_MAX_SIDE`,
`CACHE_HIT_HIGH`, `CACHE_HIT_LOW`, `CACHE_MIN_OVERLAP`, `CACHE_VERIFY`.
Changing `EMBED_DIM` requires a fresh DB.

## Tests
```bash
python -m pytest -q
```
