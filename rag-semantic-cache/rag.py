"""
Query layer: rewrite -> embed -> hybrid retrieve -> rerank -> link tables/figs -> generate (LLM/VLM).

python -m rag "What BLEU score does the Transformer reach on WMT14 En-De?"
python -m rag "..." --category RAG --no-rerank
python -m rag --chat                     # multi-turn (follow-ups get rewritten)
python -m rag "..." --no-cache
python -m rag --warmup                   # preload models (stay loaded OLLAMA_KEEP_ALIVE=30m)
"""
import argparse
import sys
import re
import time
from dataclasses import dataclass, field

import cache
from ingestion import repository as repo
from ingestion.config import settings
from ingestion.llm import Ollama

IDK = "I don't know based on the indexed papers."

REWRITE_PROMPT = """Rewrite the follow-up question as a standalone question, using the conversation
for context (resolve "it", "that model", "the second one", etc.). Return only the question.

Conversation:
{history}

Follow-up: {question}
Standalone question:"""

ANSWER_PROMPT = """You are a research assistant answering questions about AI papers using ONLY the sources below.
Rules:
- Every factual sentence must cite its source inline like [1] or [2][3].
- Use exact numbers from tables when relevant.
- Do NOT add a references/bibliography list and do NOT cite papers that are not in the sources.
- If the sources do not contain the answer, reply exactly: "{idk}"
- Be concise.
{image_note}
Sources:
{sources}

Question: {question}
Answer:"""


@dataclass
class Answer:
    question: str                 # as asked
    standalone: str               # after rewrite (== question if no history)
    text: str
    sources: list[dict]
    answerable: bool
    confidence: float | None      # top rerank score (0-1); used later to decide what to cache
    timings_ms: dict = field(default_factory=dict)
    model: str = ""
    cache: dict | None = None     # set on cache hit: level, reason, sim, matched_query


# ---------------- reranker ----------------
_reranker = None


def _get_reranker():
    """RERANKER_DEVICE=GPU|CPU -> OpenVINO (Intel iGPU ~5x faster than torch CPU); 'torch' -> plain torch.
    The OpenVINO export is saved once under data/models/ and reused. Any failure falls back to torch."""
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        dev = settings.reranker_device.upper()
        if dev != "TORCH":
            try:
                from pathlib import Path
                local = Path("data/models") / (settings.reranker_model.replace("/", "__") + "-ov")
                kw = {"device": dev, "ov_config": {"CACHE_DIR": "data/models/ov_cache"}}
                src = str(local) if local.exists() else settings.reranker_model
                _reranker = CrossEncoder(src, max_length=512, backend="openvino", model_kwargs=kw)
                if not local.exists():
                    _reranker.save_pretrained(str(local))
                return _reranker
            except Exception as e:  # no openvino / no GPU -> torch CPU
                print(f"[rag] OpenVINO reranker on {dev} unavailable ({e}); using torch CPU")
        _reranker = CrossEncoder(settings.reranker_model, max_length=512)
    return _reranker


def _rerank_text(c: dict) -> str:
    head = f"{c['title']} | {c['label'] or c['section'] or ''}"
    return f"{head}\n{c['content']}"[:2000]


# ---------------- retrieval ----------------
def retrieve(conn, question: str, query_emb: list[float], category: str | None = None,
             rerank: bool | None = None, k: int | None = None) -> list[dict]:
    """Hybrid (BM25 + vector, RRF) -> optional cross-encoder rerank. Returns chunk dicts with 'score'."""
    ids = repo.search_hybrid(conn, question, query_emb, k=settings.rerank_candidates,
                             fetch=settings.retrieve_fetch, category=category)
    return rerank_chunks(question, repo.fetch_chunks(conn, ids), rerank, k)


def rerank_chunks(question: str, chunks: list[dict], rerank: bool | None = None,
                  k: int | None = None) -> list[dict]:
    rerank = settings.rerank_enabled if rerank is None else rerank
    k = k or settings.context_k
    if rerank and chunks:
        scores = _get_reranker().predict([(question, _rerank_text(c)) for c in chunks])
        for c, s in zip(chunks, scores):
            c["score"] = float(s)
        chunks.sort(key=lambda c: c["score"], reverse=True)
    else:
        for rank, c in enumerate(chunks, 1):
            c["score"] = None
            c["rrf_rank"] = rank
    return diversify(chunks, k, settings.max_per_paper)


def diversify(chunks: list[dict], k: int, cap: int) -> list[dict]:
    """Keep ranking order but allow at most `cap` chunks per paper in the top-k (0 = off), so
    "X vs Y" questions get both papers; skipped chunks refill the end if there is room."""
    if cap <= 0:
        return chunks[:k]
    seen: dict[str, int] = {}
    top, rest = [], []
    for c in chunks:
        (top if seen.get(c["paper_id"], 0) < cap else rest).append(c)
        seen[c["paper_id"]] = seen.get(c["paper_id"], 0) + 1
    return (top + rest)[:k]


def link_referenced(conn, chunks: list[dict], max_extra: int) -> list[dict]:
    """Text chunk says 'see Table 2' -> pull that table chunk in too (same paper)."""
    have = {c["chunk_id"] for c in chunks}
    extra: list[dict] = []
    for c in chunks:
        if c["type"] != "text" or not c["mentions"] or len(extra) >= max_extra:
            continue
        for linked in repo.fetch_by_labels(conn, c["paper_id"], c["mentions"]):
            if linked["chunk_id"] not in have and len(extra) < max_extra:
                linked["score"], linked["linked_from"] = None, c["chunk_id"]
                extra.append(linked)
                have.add(linked["chunk_id"])
    return chunks + extra


# ---------------- prompt ----------------
def format_sources(chunks: list[dict]) -> tuple[str, list[str]]:
    """Numbered source blocks + list of figure PNGs to send to the VLM."""
    blocks, images = [], []
    lim = settings.max_source_chars
    for i, c in enumerate(chunks, 1):
        where = c["label"] or c["section"] or "body"
        page = f", p.{c['page']}" if c["page"] else ""
        header = f'[{i}] ({c["type"]}) "{c["title"]}" — {where}{page}'
        if c["type"] == "table" and c["raw_ref"]:
            body = f"Caption: {c['caption'] or ''}\n{c['raw_ref'][:lim]}"   # raw table keeps exact numbers
        elif c["type"] == "figure":
            body = c["content"][:lim]
            if c["raw_ref"] and len(images) < settings.max_images:
                images.append((i, c["raw_ref"]))
        else:
            body = c["content"][:lim]
        blocks.append(f"{header}\n{body}")
    return "\n\n".join(blocks), images


def build_prompt(question: str, chunks: list[dict]) -> tuple[str, list[str]]:
    sources, images = format_sources(chunks)
    note = ""
    if images:
        refs = ", ".join(f"[{i}]" for i, _ in images)
        note = f"- Attached images are the figures for sources {refs}, in that order.\n"
    prompt = ANSWER_PROMPT.format(idk=IDK, image_note=note, sources=sources, question=question)
    return prompt, [path for _, path in images]


REFS_RE = re.compile(r"\n\s*(\*\*)?(references|bibliography|sources)(\*\*)?\s*:?\s*\n.*$", re.I | re.S)


def strip_reference_list(text: str) -> str:
    """Safety net: drop any trailing reference list the LLM invents anyway."""
    return REFS_RE.sub("", text).strip()


def is_answerable(text: str) -> bool:
    return not text.strip().lower().startswith(IDK.lower()[:20])


def cited_indices(text: str) -> set[int]:
    """[1], [2][3] and [1, 2] styles."""
    return {int(n) for g in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text) for n in g.split(",")}


# ---------------- main entry ----------------
def answer(question: str, history: list[tuple[str, str]] | None = None,
           category: str | None = None, rerank: bool | None = None,
           llm: Ollama | None = None, use_cache: bool | None = None) -> Answer:
    llm = llm or Ollama()
    use_cache = settings.cache_enabled if use_cache is None else use_cache
    t: dict[str, float] = {}
    t0 = time.perf_counter()

    def lap(name: str, start: float) -> float:
        now = time.perf_counter()
        t[name] = round((now - start) * 1000, 1)
        return now

    # 1. rewrite follow-ups into standalone questions (needed for retrieval AND the cache key)
    standalone, s = question, t0
    if history:
        hist = "\n".join(f"User: {q}\nAssistant: {a[:500]}" for q, a in history[-3:])
        standalone = llm.chat(settings.llm_model, REWRITE_PROMPT.format(history=hist, question=question))
        standalone = standalone.strip().splitlines()[0].strip('"') or question
        s = lap("rewrite", s)

    # 2. BM25 needs no embedding -> start it NOW, in parallel with embedding (+ cache lookup).
    #    Wasted only on a cache hit (a few ms of DB work).
    fetch = settings.retrieve_fetch
    bm25_fut = repo.EXEC.submit(repo.with_pool, repo.search_bm25, standalone, fetch, category)

    # 3. embed once (reused by cache + vector search)
    emb = llm.embed([standalone], prefix=settings.embed_query_prefix)[0]
    s = lap("embed", s)

    # 4. semantic cache (keyed on the STANDALONE question)
    if use_cache:
        hit = cache.lookup(standalone, emb, category)
        s = lap("cache_lookup", s)
        if hit:
            t["total"] = round((time.perf_counter() - t0) * 1000, 1)
            return Answer(question, standalone, hit["answer"], hit["sources"], True,
                          hit["confidence"], t, hit["model"], cache=hit["cache"])

    # 5. vector search (BM25 is already running/finished) -> RRF -> rerank
    with repo.pooled() as conn:
        vec_ids = repo.search_vector(conn, emb, fetch, category)
        ids = repo.rrf([bm25_fut.result(), vec_ids], settings.rerank_candidates)
        candidates = repo.fetch_chunks(conn, ids)
        s = lap("retrieve", s)
        chunks = rerank_chunks(standalone, candidates, rerank)
        s = lap("rerank", s)
        # 6. pull in tables/figures that the retrieved text refers to
        chunks = link_referenced(conn, chunks, settings.max_linked)

    # nothing relevant -> answer instantly, skip the (slow) LLM call
    top = max((c["score"] for c in chunks if c.get("score") is not None), default=None)
    if not chunks or (top is not None and top < settings.min_answer_conf):
        t["total"] = round((time.perf_counter() - t0) * 1000, 1)
        srcs = [{"n": i, "chunk_id": c["chunk_id"], "title": c["title"], "type": c["type"], "label": c["label"],
                 "section": c["section"], "page": c["page"], "score": c.get("score"), "cited": False,
                 "raw_ref": None} for i, c in enumerate(chunks, 1)]
        return Answer(question, standalone, IDK, srcs, False, top, t, model="skipped (low confidence)")

    # 7. generate (VLM when figures are in context)
    prompt, images = build_prompt(standalone, chunks)
    model = settings.vlm_model if images else settings.llm_model
    text = strip_reference_list(llm.chat(model, prompt, images or None))
    lap("generate", s)
    t["total"] = round((time.perf_counter() - t0) * 1000, 1)

    cited = cited_indices(text)
    sources = [{"n": i, "chunk_id": c["chunk_id"], "title": c["title"], "type": c["type"],
                "label": c["label"], "section": c["section"], "page": c["page"],
                "score": c.get("score"), "cited": i in cited, "raw_ref": c["raw_ref"] if c["type"] == "figure" else None}
               for i, c in enumerate(chunks, 1)]
    scores = [c["score"] for c in chunks if c.get("score") is not None]

    ans = Answer(question, standalone, text, sources, is_answerable(text),
                 max(scores) if scores else None, t, model)
    # 8. cache only answerable + confident answers
    if use_cache:
        cache.store(standalone, emb, ans.text, ans.sources, ans.answerable, ans.confidence, model, category)
    return ans


def warmup(llm: Ollama | None = None, vlm: bool = False) -> dict:
    """Preload everything so the first question isn't slow: Ollama models, reranker, DB pool."""
    llm, t = llm or Ollama(), {}
    for name, fn in [
        ("ollama", lambda: llm.warmup([settings.embed_model, settings.llm_model]
                                      + ([settings.vlm_model] if vlm else []))),
        ("reranker", lambda: settings.rerank_enabled and _get_reranker().predict([("warm", "up")])),
        ("db_pool", lambda: repo.pool().wait()),
    ]:
        s = time.perf_counter()
        fn()
        t[name] = round((time.perf_counter() - s) * 1000)
    return t


# ---------------- CLI ----------------
def _print(a: Answer) -> None:
    if a.standalone != a.question:
        print(f"(rewritten: {a.standalone})")
    print(f"\n{a.text}\n")
    print("Sources:")
    for s in a.sources:
        mark = "*" if s["cited"] else " "
        score = f"{s['score']:.2f}" if s["score"] is not None else "  - "
        where = s["label"] or (s["section"] or "")[:40]
        page = f" p.{s['page']}" if s["page"] else ""
        print(f" {mark}[{s['n']}] {score} {s['type']:<6} {(s['title'] or '')[:50]} — {where}{page}")
    if a.cache:
        c = a.cache
        print(f"\n⚡ CACHE {c['level']} hit ({c['reason']}, sim={c['sim']}) "
              f"matched: {c.get('matched_query', a.standalone)!r}")
    conf = f"{a.confidence:.2f}" if a.confidence is not None else "n/a"
    print(f"\nmodel={a.model} confidence={conf} answerable={a.answerable} timings_ms={a.timings_ms}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows console (cp1252)
    p = argparse.ArgumentParser(prog="rag")
    p.add_argument("question", nargs="?")
    p.add_argument("--category", help="e.g. RAG, LLMs, Computer_Vision")
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--chat", action="store_true", help="interactive multi-turn mode")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--warmup", action="store_true",
                   help=f"preload models (kept {settings.ollama_keep_alive} in Ollama)")
    p.add_argument("--warmup-vlm", action="store_true", help="also preload the VLM (needs more RAM)")
    args = p.parse_args()
    rerank = False if args.no_rerank else None
    use_cache = False if args.no_cache else None
    llm = Ollama()

    if args.warmup or args.warmup_vlm:
        print(f"warmup ms: {warmup(llm, vlm=args.warmup_vlm)}")
        if not args.question and not args.chat:
            return

    if not args.chat:
        if not args.question:
            p.error("question required (or use --chat)")
        _print(answer(args.question, category=args.category, rerank=rerank, llm=llm, use_cache=use_cache))
        return

    history: list[tuple[str, str]] = []
    print("Chat mode — empty line to quit.")
    while q := input("\n> ").strip():
        a = answer(q, history=history, category=args.category, rerank=rerank, llm=llm, use_cache=use_cache)
        _print(a)
        history.append((a.standalone, a.text))


if __name__ == "__main__":
    main()
