"""
Semantic cache (Redis Stack): L1 exact -> L2 hybrid (vector KNN + BM25 on cached queries) -> guarded decision.

python -m cache stats              # hit rate, counts
python -m cache clear              # drop all cached answers
python -m cache check "q1" "q2"    # explain hit/miss decision between two questions
"""
import argparse
import sys
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass

import numpy as np

from ingestion.config import settings

log = logging.getLogger("cache")

KEY_PREFIX = "semcache:e:"
STATS_KEY = "semcache_stats"   # deliberately outside KEY_PREFIX (not indexed)

# ======================= text helpers (pure, unit-tested) =======================
STOPWORDS = set("""a an the of in on at to for from by with and or is are was were be been being do does did
what which who whom whose how why when where that this these those it its as into about than then so such
can could would should will shall may might must there their they them we our you your i me my""".split())
NEGATIONS = {"not", "no", "never", "without", "cannot", "cant", "doesnt", "isnt", "dont", "wont",
             "arent", "didnt", "nor", "neither", "fails", "fail"}
# opposite meanings: regex for side A vs side B (matched only on words the two questions do NOT share)
POLARITY = [
    (r"increas\w*|higher|highest|more|most|larger|largest|bigger|faster|fastest|accelerat\w*|improv\w*|better"
     r"|best|max|maximum|maximi\w*|top|stronger|strongest",
     r"decreas\w*|lower|lowest|less|least|fewer|fewest|smaller|smallest|slower|slowest|slow\w*|degrad\w*"
     r"|worse|worsen\w*|worst|min|minimum|minimi\w*|bottom|weaker|weakest"),
    (r"enabl\w*|activat\w*", r"disabl\w*|deactivat\w*"),
    (r"converg\w*", r"diverg\w*"),
    (r"outperform\w*|beats?", r"underperform\w*"),
    (r"experts?|professionals?", r"amateurs?|novices?|beginners?"),
    (r"train|training|trained", r"validation|test|testing|held"),
    (r"incoming|inputs?", r"outgoing|outputs?"),
    (r"encoders?", r"decoders?"), (r"positive", r"negative"), (r"first", r"last"),
    (r"success\w*", r"fail\w*"), (r"before", r"after"), (r"pros", r"cons"),
    (r"strengths?", r"weakness\w*"), (r"zero", r"few|one"),
]
NEG_PREFIXES = ("un", "in", "im", "ir", "il", "dis", "non", "de")  # effective/ineffective, supervised/unsupervised
# capitalized words that are just sentence starters, not names
NAME_STOP = STOPWORDS | {"provide", "according", "compared", "describe", "explain", "list", "give", "after",
                         "during", "using", "based", "given", "considering", "table", "figure", "fig", "section",
                         "appendix", "eq", "equation", "paper"}
ENTITY_RE = re.compile(
    r"\b(?:\d+(?:\.\d+)?[A-Za-z]*%?"              # numbers, 28.4, 95%, 70B, 7b
    r"|[A-Za-z]+-?\d[\w.-]*"                       # GPT-4, T5, WMT14, ResNet50, LLaMA-2
    r"|[A-Z]{2,}[\w-]*"                            # BERT, RAG, BLEU
    r"|[a-z]+[A-Z][\w-]*|[A-Z][a-z]+[A-Z][\w-]*)\b"  # LoRA, RoBERTa, DeBERTa
)


def normalize(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower()).rstrip(" ?.!")


def tokens(q: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", q.lower().replace("'", "")) if w not in STOPWORDS and len(w) > 1}


def entities(q: str) -> set[str]:
    return {e.lower().rstrip(".") for e in ENTITY_RE.findall(q)}


def overlap(a: str, b: str) -> float:
    """Overlap coefficient of content words: |A∩B| / min(|A|,|B|)."""
    ta, tb = tokens(a), tokens(b)
    return len(ta & tb) / min(len(ta), len(tb)) if ta and tb else 0.0


def names(q: str) -> set[str]:
    """Capitalized names (Vicuna, Claude, Breakout, Llama) — any position, minus sentence starters."""
    return {w.lower() for w in re.findall(r"\b[A-Z][a-z][\w-]*", q) if w.lower() not in NAME_STOP}


def _opposite(only_a: set[str], only_b: set[str]) -> str | None:
    for x, y in POLARITY:
        rx, ry = re.compile(rf"^(?:{x})$"), re.compile(rf"^(?:{y})$")
        hit = lambda r, ws: next((w for w in ws if r.match(w)), None)  # noqa: E731
        for wa, wb in ((hit(rx, only_a), hit(ry, only_b)), (hit(ry, only_a), hit(rx, only_b))):
            if wa and wb:
                return f"polarity mismatch ({wa}/{wb})"
    for w1, w2 in ((x, y) for x in only_a for y in only_b):
        for s, l in ((w1, w2), (w2, w1)):
            if len(s) > 3 and any(l == p + s for p in NEG_PREFIXES):
                return f"polarity mismatch ({s}/{l})"
    return None


def guard(a: str, b: str) -> str | None:
    """Return a reason if two questions must NOT share an answer."""
    if entities(a) != entities(b):
        return f"entity mismatch {sorted(entities(a) ^ entities(b))}"
    if names(a) != names(b):
        return f"name mismatch {sorted(names(a) ^ names(b))}"
    wa = set(re.findall(r"[a-z]+", a.lower().replace("'", "")))
    wb = set(re.findall(r"[a-z]+", b.lower().replace("'", "")))
    if bool(wa & NEGATIONS) != bool(wb & NEGATIONS):
        return "negation mismatch"
    return _opposite(wa - wb, wb - wa)  # only words the questions don't share


def cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


@dataclass
class Decision:
    hit: bool
    reason: str
    sim: float
    overlap: float


def decide(q: str, q_emb, cand_q: str, cand_emb, high: float | None = None,
           low: float | None = None, min_overlap: float | None = None, use_guard: bool = True) -> Decision:
    high = settings.cache_hit_high if high is None else high
    low = settings.cache_hit_low if low is None else low
    min_overlap = settings.cache_min_overlap if min_overlap is None else min_overlap
    sim, ov = cosine(q_emb, cand_emb), overlap(q, cand_q)
    if use_guard and (why := guard(q, cand_q)):
        return Decision(False, why, sim, ov)
    if sim >= high:
        return Decision(True, f"sim≥{high}", sim, ov)
    if sim >= low and ov >= min_overlap:
        return Decision(True, f"sim≥{low} & overlap≥{min_overlap}", sim, ov)
    return Decision(False, "below thresholds", sim, ov)


# ======================= scope / keys =======================
def scope_id(category: str | None = None) -> str:
    """Answers are only reusable under the same models + prompt + filter."""
    raw = "|".join([settings.embed_model, settings.llm_model, settings.vlm_model,
                    settings.prompt_version, category or "all"])
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def entry_key(question: str, scope: str) -> str:
    return KEY_PREFIX + hashlib.sha1(f"{scope}|{normalize(question)}".encode()).hexdigest()


def tag_escape(v: str) -> str:
    return re.sub(r"([^A-Za-z0-9_])", r"\\\1", v)


# ======================= redis =======================
_client = None


def client():
    global _client
    if _client is None:
        import redis
        _client = redis.from_url(settings.redis_url, socket_timeout=2)
        ensure_index(_client)
    return _client


def ensure_index(r) -> None:
    from redis.commands.search.field import NumericField, TagField, TextField, VectorField
    try:
        from redis.commands.search.index_definition import IndexDefinition, IndexType
    except ImportError:  # redis-py < 6
        from redis.commands.search.indexDefinition import IndexDefinition, IndexType
    try:
        r.ft(settings.cache_index).info()
    except Exception:
        r.ft(settings.cache_index).create_index(
            [TextField("query"),
             TagField("scope"),
             TagField("paper_ids", separator=","),
             NumericField("created_at"),
             VectorField("embedding", "HNSW", {"TYPE": "FLOAT32", "DIM": settings.embed_dim,
                                               "DISTANCE_METRIC": "COSINE"})],
            definition=IndexDefinition(prefix=[KEY_PREFIX], index_type=IndexType.HASH),
        )
        log.info("Created cache index %s", settings.cache_index)


def _bump(field: str, n: int = 1) -> None:
    try:
        client().hincrby(STATS_KEY, field, n)
    except Exception:
        pass


def _s(v) -> str:
    return v.decode() if isinstance(v, bytes) else (v or "")


def _candidates(r, question: str, emb, scope: str, k: int) -> list[str]:
    """Union of vector KNN and BM25 (on cached query text) within scope."""
    from redis.commands.search.query import Query
    ft, keys = r.ft(settings.cache_index), []
    vec = np.asarray(emb, dtype=np.float32).tobytes()
    knn = (Query(f"(@scope:{{{scope}}})=>[KNN {k} @embedding $vec AS dist]")
           .sort_by("dist").return_fields("dist").paging(0, k).dialect(2))
    keys += [d.id for d in ft.search(knn, query_params={"vec": vec}).docs]
    words = sorted(tokens(question))
    if words:
        bm25 = (Query(f"@scope:{{{scope}}} @query:({'|'.join(words)})")
                .scorer("BM25").no_content().paging(0, k).dialect(2))
        keys += [d.id for d in ft.search(bm25).docs]
    return list(dict.fromkeys(keys))  # dedupe, keep order


# ======================= LLM verification (L2 hits only) =======================
VERIFY_PROMPT = """Two questions about AI research papers. Would the SAME answer correctly answer both?
Answer NO if anything that changes the answer differs: a model, dataset, number, setting, metric, task,
direction (e.g. increase/decrease, best/worst, forward/reverse), or negation.
Answer YES if they only differ in wording.

Q1: {a}
Q2: {b}

Reply with exactly one word: YES or NO."""
_llm = None


def verify(question: str, cached_question: str) -> bool:
    """Embeddings can't tell 'increase' from 'reduce' (sim ~0.97); a short LLM yes/no can (~1 s).
    Any error -> False (miss): a wrong cached answer is worse than a slow fresh one."""
    global _llm
    try:
        if _llm is None:
            from ingestion.llm import Ollama
            _llm = Ollama()
        reply = _llm.chat(settings.cache_verify_model or settings.llm_model,
                          VERIFY_PROMPT.format(a=cached_question, b=question))
        return reply.strip().upper().startswith("YES")
    except Exception as e:
        log.warning("cache verify failed (treated as miss): %s", e)
        return False


# ======================= public API =======================
def lookup(question: str, emb, category: str | None = None) -> dict | None:
    """Return cached entry dict (+ 'cache' info) or None. Never raises."""
    t0 = time.perf_counter()
    try:
        r, scope = client(), scope_id(category)
        _bump("lookups")

        # L1: exact normalized match
        key = entry_key(question, scope)
        if r.exists(key):
            return _hit(r, key, {"level": "L1", "reason": "exact", "sim": 1.0, "overlap": 1.0}, t0)

        # L2: hybrid candidates -> guarded decision -> (optional) LLM verify, most similar first
        passed = []
        for ck in _candidates(r, question, emb, scope, settings.cache_candidates):
            cq, ce = r.hmget(ck, ["query", "embedding"])
            if not cq or not ce:
                continue
            d = decide(question, emb, _s(cq), np.frombuffer(ce, dtype=np.float32))
            if d.hit:
                passed.append((ck, d, _s(cq)))
        for ck, d, cq in sorted(passed, key=lambda x: x[1].sim, reverse=True)[:2]:
            if settings.cache_verify and not verify(question, cq):
                _bump("verify_rejected")
                continue
            return _hit(r, ck, {"level": "L2", "reason": d.reason + (" + verified" if settings.cache_verify else ""),
                                "sim": round(d.sim, 4), "overlap": round(d.overlap, 3), "matched_query": cq}, t0)
        _bump("misses")
        return None
    except Exception as e:
        log.warning("cache lookup failed (treated as miss): %s", e)
        return None


def _hit(r, key, info: dict, t0: float) -> dict:
    raw = {_s(k): v for k, v in r.hgetall(key).items()}
    r.hincrby(key, "hits", 1)
    _bump(f"hits_{info['level']}")
    info["lookup_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    info["key"] = _s(key) if isinstance(key, bytes) else key
    return {"answer": _s(raw.get("answer")), "sources": json.loads(_s(raw.get("sources")) or "[]"),
            "confidence": float(_s(raw.get("confidence")) or 0) or None,
            "model": _s(raw.get("model")), "cache": info}


def store(question: str, emb, answer_text: str, sources: list[dict], answerable: bool,
          confidence: float | None, model: str, category: str | None = None) -> bool:
    """Cache only trustworthy answers. Never raises."""
    if not answerable:
        _bump("store_skipped_unanswerable")
        return False
    if confidence is not None and confidence < settings.cache_store_min_conf:
        _bump("store_skipped_low_conf")
        return False
    try:
        r, scope = client(), scope_id(category)
        key = entry_key(question, scope)
        paper_ids = sorted({s["chunk_id"].rsplit(":", 2)[0] for s in sources})
        r.hset(key, mapping={
            "query": question, "embedding": np.asarray(emb, dtype=np.float32).tobytes(),
            "answer": answer_text, "sources": json.dumps(sources), "model": model,
            "confidence": "" if confidence is None else str(confidence),
            "paper_ids": ",".join(paper_ids), "scope": scope,
            "created_at": int(time.time()), "hits": 0,
        })
        r.expire(key, settings.cache_ttl_s)
        _bump("stores")
        return True
    except Exception as e:
        log.warning("cache store failed: %s", e)
        return False


def invalidate_for_paper(paper_id: str, summary_emb) -> int:
    """On (re)ingest: drop entries citing this paper + entries semantically close to it."""
    try:
        from redis.commands.search.query import Query
        r, ft = client(), client().ft(settings.cache_index)
        keys = set()
        q = Query(f"@paper_ids:{{{tag_escape(paper_id)}}}").no_content().paging(0, 10000).dialect(2)
        keys |= {d.id for d in ft.search(q).docs}
        knn = (Query("*=>[KNN 50 @embedding $vec AS dist]").sort_by("dist")
               .return_fields("dist").paging(0, 50).dialect(2))
        vec = np.asarray(summary_emb, dtype=np.float32).tobytes()
        keys |= {d.id for d in ft.search(knn, query_params={"vec": vec}).docs
                 if 1 - float(d.dist) >= settings.invalidate_threshold}
        if keys:
            r.delete(*keys)
            _bump("invalidated", len(keys))
        return len(keys)
    except Exception as e:
        log.info("cache invalidation skipped: %s", e)
        return 0


def stats() -> dict:
    r = client()
    s = {_s(k): int(v) for k, v in r.hgetall(STATS_KEY).items()}
    hits = s.get("hits_L1", 0) + s.get("hits_L2", 0)
    s["entries"] = int(r.ft(settings.cache_index).info().get("num_docs", 0))
    s["hit_rate"] = round(hits / s["lookups"], 3) if s.get("lookups") else 0.0
    return s


def clear() -> int:
    r = client()
    keys = list(r.scan_iter(f"{KEY_PREFIX}*", count=1000))
    if keys:
        r.delete(*keys)
    r.delete(STATS_KEY)
    return len(keys)


# ======================= CLI =======================
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows console (cp1252)
    p = argparse.ArgumentParser(prog="cache")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stats")
    sub.add_parser("clear")
    c = sub.add_parser("check", help="explain the decision between two questions")
    c.add_argument("q1")
    c.add_argument("q2")
    args = p.parse_args()

    if args.cmd == "stats":
        print(json.dumps(stats(), indent=2))
    elif args.cmd == "clear":
        print(f"Deleted {clear()} cache entries")
    else:
        from ingestion.llm import Ollama
        e1, e2 = Ollama().embed([args.q1, args.q2], prefix=settings.embed_query_prefix)
        d = decide(args.q1, e1, args.q2, e2)
        print(f"{'HIT' if d.hit else 'MISS'}: {d.reason} | sim={d.sim:.4f} overlap={d.overlap:.3f}")
        print(f"entities: {sorted(entities(args.q1))} vs {sorted(entities(args.q2))}")


if __name__ == "__main__":
    main()
