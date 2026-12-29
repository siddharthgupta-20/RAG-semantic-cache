# RAG + Semantic Cache over AI research papers

Personal project. Owner prefers short, concise answers.

## Goal
RAG over research-paper PDFs (`ai_papers/<NN_Category>/*.pdf`, e.g. `02_Computer_Vision`) with a
hybrid semantic cache in front of it. Multimodal: text + tables + figures.

## Stack
Python 3.13, Postgres via ParadeDB image (pgvector HNSW + pg_search BM25), Redis Stack (semantic cache),
Ollama on host (`nomic-embed-text` 768-dim, `qwen2.5:7b` LLM, `qwen2.5vl:7b` VLM), Docling parser.
Windows dev machine. Docker Postgres on port **5433** (local Postgres occupies 5432). Config via `.env`.

## Status
- ✅ Ingestion layer (`ingestion/`) — built, being tested on a few PDFs
- ✅ Evaluation (`evaluation.py`) — ingestion report, golden set, retrieval metrics
- ✅ Semantic cache (`cache.py`) — wired into `rag.answer()` + ingestion invalidation
- ✅ Query layer (`rag.py`) — rewrite → embed → hybrid → rerank → link tables/figs → LLM/VLM
- ✅ Generation eval (`evaluation generation`: correctness, faithfulness, refusals; LLM judge) + cache eval
- ❌ FastAPI endpoints

## Ingestion design (built)
- scan → registry (`papers` table; dedupe by arXiv id from filename + file hash; status/retries)
- ONE Docling layout parse (OCR off by default) → 3 branches:
  - text: HybridChunker, max 512 tokens (nomic tokenizer), heading path prefixed,
    skips References/Acknowledgements and pure-table chunks
  - table: markdown + LLM summary → embed summary, keep markdown in `raw_ref`
  - figure: PNG in `data/figures/` + VLM summary → embed summary, PNG path in `raw_ref`
- "Table 2"/"Fig. 3" mentions linked (`mentions` / `label` columns)
- embed (nomic, `search_document: ` prefix) → one transaction per paper into `chunks`
- paper-level `summary_embedding` (title+abstract) used to evict related semantic-cache entries
- incremental: only new/changed papers processed; `--force` re-ingests; `--retry-failed`
- CLI: `python -m ingestion.pipeline init-db | ingest --root ... [--dry-run|--force] | status`

Files: config.py (settings + models + .env loader), scanner.py, parser.py, llm.py,
repository.py (schema, registry, writes, search_bm25/vector/hybrid with RRF), pipeline.py (pipeline + CLI).

## Semantic cache (built: `cache.py`)
- Redis Stack index `idx:semcache`, entries `semcache:e:<sha1>` (query TEXT, embedding VECTOR cosine,
  scope TAG, paper_ids TAG, answer, sources JSON, confidence, hits) + TTL 7d. Stats in `semcache_stats`.
- Keyed on the STANDALONE (rewritten) question; scope = hash(embed/llm/vlm model, PROMPT_VERSION, category)
- Lookup: L1 exact normalized key → L2 candidates (KNN top5 ∪ BM25 top5 on cached queries)
  → `decide()`: guard (entities/numbers/sizes, capitalized names, negation, opposite words on non-shared
  words, un-/in-/dis- prefixes) → sim ≥ 0.98 HIT, or sim ≥ 0.88 & word-overlap ≥ 0.3 HIT, else MISS
  → L2 hits confirmed by LLM YES/NO `verify()` (`CACHE_VERIFY`, ~1 s; errors = miss).
  Embeddings alone can't separate near-misses (sim 0.95-0.99); rules alone leaked 33% on held-out set.
  BM25 only finds candidates (scores unbounded).
- Store only if answerable and rerank confidence ≥ 0.5. Redis failures never break answering.
- Invalidation on ingest: entries tagged with the paper_id + entries similar to its abstract (≥ 0.75).
- CLI: `python -m cache stats | clear | check "q1" "q2"`; `python -m rag "q" --no-cache`

## Query layer (built: `rag.py`)
`answer(question, history, category, rerank)` → `Answer(text, sources, answerable, confidence, timings_ms)`
1. rewrite follow-up → standalone (only with history)  2. embed once (`search_query: `)
3. hybrid BM25+vector (50 each) → RRF top-20 → bge-reranker-v2-m3 → top-5 (max 3 per paper) (optional category filter)
4. link: text chunk mentions "Table 2" → add that table/figure chunk (max 2)
5. prompt with numbered sources (tables = raw markdown); figures in context → PNGs to VLM, else LLM
6. "I don't know based on the indexed papers." when unsupported or top rerank score < MIN_ANSWER_CONF (0.3); citations [n] tracked
Cache hooks are marked in `answer()` (lookup after embed, store at end if answerable+confident).
CLI: `python -m rag "q" [--category X] [--no-rerank]` | `python -m rag --chat`

## Eval
`python -m evaluation ingestion | make-golden --n N | retrieval --note X | history`
`make-golden --per-category N --rewrite` (user-style set), `retrieval --golden a,b --judge` (LLM-judged relevance;
manual questions scored by paper_hit@5), `generation` (correctness, faithfulness, citation rate, refusals;
qwen2.5:7b judge; `--resume`), `make-cache-set` + `cache --pairs a,b --same-paper golden files`
(hit vs false-hit with Wilson 95% bounds, threshold sweep). Runs stored in `eval_runs`.
Sets in `eval/`: golden (71), golden_v2 (89), manual (35), unanswerable (19), cache_pairs* (90 triples).

## Hardware / GPU (this machine)
Intel Iris Xe iGPU only (no CUDA). Ollama ≥0.12 with user env `OLLAMA_VULKAN=1`, `OLLAMA_IGPU_ENABLE=1`
→ models 100% on iGPU (~2x prefill vs CPU). Reranker via OpenVINO on iGPU (`RERANKER_DEVICE=GPU`,
export cached in `data/models/`, ~5x vs torch CPU). Docling stays on CPU. Ingest with 3b models +
`--workers 2` (~10.5 h for 98 papers). Results: `findings.md` / `findings.pdf`.

## Decisions / rationale
- pgvector over Pinecone: one DB, transactional writes, hybrid in SQL, local; fine to ~10M vectors.
  At scale: halfvec, partition by category, then Qdrant. Ingestion throughput (GPU workers + queue) is the real bottleneck.
- No embedding-model change planned; if ever: versioned column + background backfill + flag flip.
- Keep the file count small (owner preference).
