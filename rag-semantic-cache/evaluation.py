"""
Evaluation — results stored in `eval_runs` so runs can be compared.

python -m evaluation ingestion                       # ingestion quality report
python -m evaluation make-golden --n 100             # LLM-generated (question -> chunk) set
python -m evaluation retrieval --note "chunk512"     # Hit@k, MRR, nDCG for bm25/vector/hybrid/rerank
python -m evaluation make-cache-set --n 50           # paraphrases (should hit) + near-misses (should miss)
python -m evaluation cache                           # hit rate vs false-hit rate, threshold sweep
python -m evaluation history                         # compare past runs
"""
import argparse
import sys
import hashlib
import json
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from math import log2
from pathlib import Path

from psycopg.types.json import Jsonb

from ingestion import repository as repo
from ingestion.config import settings
from ingestion.llm import Ollama

EVAL_DIR = Path("eval")
GOLDEN = EVAL_DIR / "golden.jsonl"
KS = (1, 3, 5, 10)


def save_run(suite: str, config: dict, metrics: dict) -> int:
    with repo.connect() as conn:
        run_id = conn.execute(
            "INSERT INTO eval_runs (suite, config, metrics) VALUES (%s, %s, %s) RETURNING run_id",
            (suite, Jsonb(config), Jsonb(metrics)),
        ).fetchone()[0]
    print(f"\nSaved as eval run #{run_id}")
    return run_id


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


# ============================ 1. INGESTION ============================
def cmd_ingestion(_: argparse.Namespace) -> None:
    with repo.connect() as conn:
        q = lambda sql: conn.execute(sql).fetchall()  # noqa: E731
        status = dict(q("SELECT status, count(*) FROM papers GROUP BY 1"))
        durations = [r[0] for r in q("SELECT duration_s FROM papers WHERE duration_s IS NOT NULL")]
        by_type = {t: (n, round(avg)) for t, n, avg in
                   q("SELECT type, count(*), avg(length(content)) FROM chunks GROUP BY 1")}
        per_paper = q("""SELECT count(*) FILTER (WHERE type='text'), count(*) FILTER (WHERE type='table'),
                                count(*) FILTER (WHERE type='figure') FROM chunks GROUP BY paper_id""")
        fig_no_summary = q("SELECT count(*) FROM chunks WHERE type='figure' AND position(E'\\n' in content)=0")[0][0]
        no_text = q("""SELECT count(*) FROM papers p WHERE status='done' AND NOT EXISTS
                       (SELECT 1 FROM chunks c WHERE c.paper_id=p.paper_id AND c.type='text')""")[0][0]
        with_mentions = q("SELECT avg((mentions <> '{}')::int) FROM chunks WHERE type='text'")[0][0] or 0

    total = sum(status.values()) or 1
    n_fig = by_type.get("figure", (0, 0))[0]
    m = {
        "papers": status,
        "failed_rate": round(status.get("failed", 0) / total, 3),
        "duration_s": {"avg": round(statistics.mean(durations), 1) if durations else 0,
                       "p50": round(pct(durations, 50), 1), "p95": round(pct(durations, 95), 1)},
        "chunks": {t: {"count": n, "avg_chars": a} for t, (n, a) in by_type.items()},
        "per_paper_avg": {t: round(statistics.mean(c[i] for c in per_paper), 1) if per_paper else 0
                          for i, t in enumerate(("text", "table", "figure"))},
        "figures_without_vlm_summary": round(fig_no_summary / n_fig, 3) if n_fig else 0,
        "done_papers_without_text": no_text,
        "text_chunks_with_mentions": round(float(with_mentions), 3),
    }
    print(json.dumps(m, indent=2))
    save_run("ingestion", {"embed_model": settings.embed_model, "chunk_tokenizer": settings.chunk_tokenizer,
                           "chunk_max_tokens": settings.chunk_max_tokens}, m)


# ============================ 2. GOLDEN SET ============================
QUESTION_PROMPT = """From the research paper "{title}", here is a passage ({kind}):

{content}

Write ONE specific question that this passage answers.
Rules: self-contained (name the method/model/dataset; never say "this paper", "the table", "the figure"),
paraphrase instead of copying phrases, answerable from the passage alone.
Return only the question."""


USER_REWRITE_PROMPT = """A student who has NOT read the paper wants to ask this in a chat assistant.
Rewrite it the way they would type it: short, casual, everyday words and synonyms instead of the paper's phrasing,
different sentence structure. Keep model, method and dataset names and all numbers exactly; keep the same meaning.

Question: {q}

Return only the rewritten question."""
VAGUE_RE = re.compile(r"\b(passage|this paper|the paper|the table|the figure|the authors|described|mentioned"
                      r"|the study|the document|the text)\b", re.I)
JUNK_SECTION_RE = re.compile(r"contribut|author|acknowledg|reference|bibliograph", re.I)


def _clean_question(text: str) -> str | None:
    line = text.strip().splitlines()[0] if text.strip() else ""
    line = re.sub(r"^(question\s*:\s*|\d+[.)]\s*)", "", line, flags=re.I).strip().strip('"\'')
    return line if len(line) > 15 and line.endswith("?") else None


def _junk_chunk(content: str, section: str | None) -> bool:
    """Garbled glyph tables (LeNet), author lists, acknowledgements -> no real question."""
    chars = [c for c in content if not c.isspace()]
    alpha = sum(c.isalpha() for c in chars) / (len(chars) or 1)
    return alpha < 0.6 or bool(section and JUNK_SECTION_RE.search(section))


def lexical_overlap(question: str, content: str) -> float:
    """Share of the question's content words that literally appear in the source chunk."""
    import cache
    q, c = cache.tokens(question), cache.tokens(content)
    return round(len(q & c) / len(q), 3) if q else 0.0


def cmd_make_golden(args: argparse.Namespace) -> None:
    mix = {"text": 0.6, "table": 0.2, "figure": 0.2}
    sql = """SELECT c.chunk_id, c.paper_id, c.type, c.category, c.content, c.raw_ref, p.title, c.section
             FROM chunks c JOIN papers p USING (paper_id)
             WHERE c.type = %s AND length(c.content) > 200 AND (%s::text IS NULL OR c.category = %s::text)
             ORDER BY md5(c.chunk_id || %s) LIMIT %s"""

    def sample(conn, n: int, cat: str | None) -> list:
        rows = []
        for t, frac in mix.items():  # 3x oversample: junk chunks / bad questions get dropped below
            rows += [r for r in conn.execute(sql, (t, cat, cat, str(args.seed), 3 * max(1, round(n * frac))))
                     .fetchall() if not _junk_chunk(r[4], r[7])][: max(1, round(n * frac)) * 2]
        return rows

    with repo.connect() as conn:
        if args.per_category:  # stratified: same number of questions for every category
            cats = [r[0] for r in conn.execute("SELECT DISTINCT category FROM chunks ORDER BY 1").fetchall()]
            groups = {c: sample(conn, args.per_category, c) for c in cats}
            target = args.per_category
        else:
            groups, target = {None: sample(conn, args.n, None)}, args.n

    llm, out, skipped = Ollama(), [], Counter()
    for cat, rows in groups.items():
        random.Random(args.seed).shuffle(rows)
        kept_by_type: Counter = Counter()
        quota = {t: max(1, round(target * f)) for t, f in mix.items()}
        for cid, pid, typ, cat_, content, raw_ref, title, _ in rows:
            if sum(kept_by_type.values()) >= target:
                break
            if kept_by_type[typ] >= quota[typ] and any(kept_by_type[t] < quota[t] for t in mix):
                continue  # keep the text/table/figure mix
            body = content + (f"\n\nRaw table:\n{raw_ref[:2000]}" if typ == "table" and raw_ref else "")
            q = _clean_question(llm.chat(settings.llm_model,
                                         QUESTION_PROMPT.format(title=title, kind=typ, content=body[:4000])))
            if not q or VAGUE_RE.search(q):
                skipped["vague"] += 1
                continue
            row = {"qid": f"q{len(out) + 1:04d}", "question": q, "chunk_id": cid, "paper_id": pid,
                   "type": typ, "category": cat_, "lex_overlap_raw": lexical_overlap(q, body)}
            if args.rewrite:  # user-style wording, less copied from the chunk -> harder for BM25
                r2 = _clean_question(llm.chat(settings.llm_model, USER_REWRITE_PROMPT.format(q=q)))
                if not r2 or VAGUE_RE.search(r2):
                    skipped["rewrite_failed"] += 1
                    continue
                row.update(question=r2, question_raw=q, lex_overlap=lexical_overlap(r2, body))
                if row["lex_overlap"] > args.max_overlap:
                    skipped["too_lexical"] += 1
                    continue
            out.append(row)
            kept_by_type[typ] += 1
            print(f"[{len(out)}] ({cat_}/{typ}) {row['question']}", flush=True)

    EVAL_DIR.mkdir(exist_ok=True)
    Path(args.out).write_text("\n".join(json.dumps(r) for r in out) + "\n", encoding="utf-8")
    ov = [r.get("lex_overlap", r["lex_overlap_raw"]) for r in out]
    print(f"\n{len(out)} questions -> {args.out} (skipped {dict(skipped)}); "
          f"mean lexical overlap with source chunk: {statistics.mean(ov) if ov else 0:.3f}. "
          f"Review it: delete bad/vague questions before running retrieval eval.")


# ============================ 3. RETRIEVAL ============================
def _paper_of(chunk_id: str) -> str:
    return chunk_id.rsplit(":", 2)[0]  # "<paper_id>:<type>:<i>"


JUDGE_RELEVANT_PROMPT = """Question: {q}

Passage from "{title}":
{text}

Does this passage contain information that answers the question (fully or a key part of it)?
Reply with exactly one word: YES or NO."""


def _expected_papers(g: dict) -> set[str]:
    return set(g.get("paper_ids") or [g["paper_id"]])


def _judge_relevant(llm: Ollama, q: str, chunks: list[dict]) -> list[bool]:
    out = []
    for c in chunks:
        text = c["content"] + (f"\n{c['raw_ref'][:1500]}" if c["type"] == "table" and c["raw_ref"] else "")
        r = llm.chat(settings.llm_model, JUDGE_RELEVANT_PROMPT.format(q=q, title=c["title"], text=text[:2500]))
        out.append(r.strip().upper().startswith("YES"))
    return out


def _metrics(rows: list[dict], k: int) -> dict:
    """Chunk metrics only for questions with a gold chunk; paper/judged metrics for all."""
    n = len(rows) or 1
    chunk_rows = [r for r in rows if "paper_ids" not in r]  # manual questions have papers, no gold chunk
    nc = len(chunk_rows) or 1
    ranks = [r["rank"] for r in chunk_rows]
    m = {f"hit@{x}": round(sum(1 for r in ranks if r and r <= x) / nc, 3) for x in KS if x <= k} if chunk_rows else {}
    if chunk_rows:
        m["mrr"] = round(sum(1 / r for r in ranks if r) / nc, 3)
        m[f"ndcg@{k}"] = round(sum(1 / log2(r + 1) for r in ranks if r) / nc, 3)  # 1 relevant chunk
    m["paper_hit@5"] = round(sum(r["paper_hit5"] for r in rows) / n, 3)
    judged = [r for r in rows if "judged" in r]
    if judged:  # LLM says a top-5 chunk answers the question (any relevant chunk counts, not just the gold one)
        m["judged_hit@5"] = round(sum(any(r["judged"]) for r in judged) / len(judged), 3)
        m["judged_precision@5"] = round(statistics.mean(sum(r["judged"]) / len(r["judged"]) for r in judged), 3)
    lats = [r["latency_ms"] for r in rows]
    m["p50_ms"], m["p95_ms"] = round(pct(lats, 50), 1), round(pct(lats, 95), 1)
    m["n"] = len(rows)
    return m


def cmd_retrieval(args: argparse.Namespace) -> None:
    golden = [json.loads(l) for f in args.golden.split(",")
              for l in Path(f).read_text(encoding="utf-8").splitlines() if l.strip()]
    methods = args.methods.split(",")
    llm, k = Ollama(), args.k
    results: dict[str, list[dict]] = defaultdict(list)
    misses: list[dict] = []
    embed_lat: list[float] = []

    with repo.connect() as conn:
        for g in golden:
            t0 = time.perf_counter()
            emb = llm.embed([g["question"]], prefix=settings.embed_query_prefix)[0]
            embed_lat.append((time.perf_counter() - t0) * 1000)
            for m in methods:
                t0 = time.perf_counter()
                if m == "bm25":
                    ranked = repo.search_bm25(conn, g["question"], k)
                elif m == "vector":
                    ranked = repo.search_vector(conn, emb, k)
                elif m == "hybrid":
                    ranked = repo.search_hybrid(conn, g["question"], emb, k)
                elif m == "rerank":  # hybrid top-20 -> cross-encoder
                    import rag
                    ranked = [c["chunk_id"] for c in rag.retrieve(conn, g["question"], emb, rerank=True, k=k)]
                else:
                    raise SystemExit(f"unknown method {m}")
                lat = (time.perf_counter() - t0) * 1000
                gold = g.get("chunk_id")
                rank = ranked.index(gold) + 1 if gold in ranked else None
                row = {**g, "rank": rank, "latency_ms": lat,  # all expected papers in the top-5 chunks
                       "paper_hit5": _expected_papers(g) <= {_paper_of(c) for c in ranked[:5]}}
                if args.judge and m == methods[-1]:
                    row["judged"] = _judge_relevant(llm, g["question"], repo.fetch_chunks(conn, ranked[:5]))
                results[m].append(row)
                if m == methods[-1] and not (rank if gold else row["paper_hit5"]):
                    misses.append({"question": g["question"], "expected": gold or sorted(_expected_papers(g)),
                                   "got": ranked[:3], "judged": row.get("judged")})

    report: dict = {"embed_p50_ms": round(pct(embed_lat, 50), 1), "methods": {}}
    for m, rows in results.items():
        by = lambda key: {v: _metrics([r for r in rows if r[key] == v], k)  # noqa: E731
                          for v in sorted({r[key] for r in rows})}
        report["methods"][m] = {"overall": _metrics(rows, k), "by_type": by("type"), "by_category": by("category")}

    # ---- print ----
    cols = ["hit@1", "hit@5", f"hit@{k}", "mrr", f"ndcg@{k}", "paper_hit@5", "p50_ms"]
    if args.judge:
        cols += ["judged_hit@5", "judged_precision@5"]
    print(f"\nRetrieval eval: {len(golden)} queries, k={k}, embed p50={report['embed_p50_ms']}ms")
    print(f"{'method':<8}" + "".join(f"{c:>12}" for c in cols))
    for m in methods:
        o = report["methods"][m]["overall"]
        print(f"{m:<8}" + "".join(f"{o.get(c, '-'):>12}" for c in cols))
    print(f"\nhit@5 by chunk type:")
    types = sorted({g["type"] for g in golden})
    print(f"{'method':<8}" + "".join(f"{t:>10}" for t in types))
    for m in methods:
        bt = report["methods"][m]["by_type"]
        print(f"{m:<8}" + "".join(f"{bt.get(t, {}).get('hit@5', bt.get(t, {}).get('paper_hit@5', '-')):>10}" for t in types))

    config = {"note": args.note, "k": k, "methods": methods, "n_queries": len(golden),
              "golden": args.golden, "judge": args.judge,
              "golden_sha": hashlib.sha256(b"".join(Path(f).read_bytes() for f in args.golden.split(","))).hexdigest()[:12],
              "embed_model": settings.embed_model, "chunk_tokenizer": settings.chunk_tokenizer,
              "chunk_max_tokens": settings.chunk_max_tokens}
    run_id = save_run("retrieval", config, report)
    EVAL_DIR.mkdir(exist_ok=True)
    miss_file = EVAL_DIR / f"run_{run_id}_misses.jsonl"
    miss_file.write_text("\n".join(json.dumps(x) for x in misses) + "\n", encoding="utf-8")
    print(f"{len(misses)} misses ({methods[-1]}) -> {miss_file}")


# ============================ 3b. GENERATION ============================
SUPPORT_PROMPT = """Sources:
{sources}

Statement: {claim}

Is the statement fully supported by the sources above? Reply with exactly one word: YES or NO."""

CORRECT_PROMPT = """Question: {q}

Reference ({kind}):
{ref}

Answer to grade:
{ans}

Grade the answer against the reference. CORRECT = answers the question and agrees with the reference;
PARTIAL = partly right or incomplete; WRONG = wrong, contradicts the reference, or does not answer
(e.g. says it does not know). Extra correct detail is fine.
Reply with exactly one word: CORRECT, PARTIAL or WRONG."""
GRADE = {"CORRECT": 1.0, "PARTIAL": 0.5, "WRONG": 0.0}


def _load_sets(spec: str, seed: int) -> list[dict]:
    """'eval/golden_v2.jsonl:5,eval/manual.jsonl' -> items; ':N' = N random questions per category."""
    items = []
    for part in spec.split(","):
        path, _, per_cat = part.partition(":")
        rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        if per_cat:
            random.Random(seed).shuffle(rows)
            seen: Counter = Counter()
            kept = []
            for r in rows:
                seen[r["category"]] += 1
                if seen[r["category"]] <= int(per_cat):
                    kept.append(r)
            rows = kept
        items += [{**r, "set": Path(path).stem} for r in rows]
    return items


def _source_text(c: dict) -> str:
    if c["type"] == "table" and c["raw_ref"]:
        return f"{c['caption'] or ''}\n{c['raw_ref'][:2500]}"
    return c["content"][:2500]


def _sentences(text: str) -> list[str]:
    """Split into sentences; citations written after the period ("... text. [1]") stay with their sentence."""
    parts = re.split(r"(?<=[.!?])\s*((?:\[[\d,\s]+\])*)\s+(?=[A-Z(])|\n+", text)
    out, i = [], 0
    while i < len(parts):  # re.split interleaves captured trailing citations
        sent = (parts[i] or "") + (" " + parts[i + 1] if i + 1 < len(parts) and parts[i + 1] else "")
        out.append(sent.strip())
        i += 2
    return [p for p in out if len(CITE_RE.sub("", p).strip()) > 15]


CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def _cites(s: str) -> list[int]:
    return [int(n) for g in CITE_RE.findall(s) for n in g.split(",")]


def _judge(llm: Ollama, model: str, prompt: str) -> str:
    return llm.chat(model, prompt).strip().upper()


def cmd_generation(args: argparse.Namespace) -> None:
    """End-to-end answers (cache off), graded by an LLM judge: faithfulness, correctness, abstention."""
    import rag
    items = _load_sets(args.sets, args.seed)
    llm, rows = Ollama(), []
    partial = EVAL_DIR / "generation_partial.jsonl"  # one row per question, so a crash/sleep loses nothing
    done = {}
    if args.resume and partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[(r["model"], r["set"], r["qid"])] = r
        print(f"resuming: {len(done)} rows already done")
    elif partial.exists():
        partial.unlink()
    with repo.connect() as conn:
        for spec in args.models.split(","):
            llm_m, _, vlm_m = spec.partition("/")
            object.__setattr__(settings, "llm_model", llm_m)        # settings is a frozen dataclass
            object.__setattr__(settings, "vlm_model", vlm_m or settings.vlm_model)
            for i, g in enumerate(items, 1):
                if (llm_m, g["set"], g["qid"]) in done:
                    rows.append(done[(llm_m, g["set"], g["qid"])])
                    continue
                try:
                    a = rag.answer(g["question"], llm=llm, use_cache=False)
                except Exception as e:  # one failure must not kill a multi-hour run; counts as not answered
                    print(f"[{llm_m} {i}/{len(items)}] ERROR {type(e).__name__}: {e}", flush=True)
                    a = rag.Answer(g["question"], g["question"], f"ERROR: {e}", [], False, None, {}, "error")
                row = {"qid": g["qid"], "set": g["set"], "type": g["type"], "category": g["category"],
                       "model": llm_m, "question": g["question"], "answer": a.text, "answered": a.answerable,
                       "expect_answer": g["type"] != "unanswerable", "latency_ms": a.timings_ms.get("total"),
                       "used_model": a.model}
                if a.answerable:  # faithfulness: each sentence supported by its cited sources (uncited: by any source)
                    by_n = {s["n"]: s["chunk_id"] for s in a.sources}
                    chunks = {c["chunk_id"]: c for c in repo.fetch_chunks(conn, list(by_n.values()))}
                    sents, sup, cited = _sentences(a.text), 0, 0
                    for s in sents:
                        ns = [n for n in _cites(s) if n in by_n]
                        cited += bool(ns)
                        src = "\n\n".join(f"[{n}] {_source_text(chunks[by_n[n]])[:2500 if ns else 1200]}"
                                          for n in (dict.fromkeys(ns) if ns else by_n) if by_n[n] in chunks)
                        sup += _judge(llm, args.judge_model, SUPPORT_PROMPT.format(
                            sources=src, claim=CITE_RE.sub("", s))).startswith("YES")
                    row.update(n_sentences=len(sents), faithfulness=round(sup / len(sents), 3) if sents else 0.0,
                               citation_rate=round(cited / len(sents), 3) if sents else 0.0)
                if row["expect_answer"]:  # correctness vs reference answer (manual) or gold chunk (golden)
                    if g.get("reference"):
                        ref, kind = g["reference"], "reference answer"
                    else:
                        c = repo.fetch_chunks(conn, [g["chunk_id"]])[0]
                        ref, kind = _source_text(c), "source passage that contains the answer"
                    grade = "WRONG" if not a.answerable else _judge(llm, args.judge_model, CORRECT_PROMPT.format(
                        q=g["question"], kind=kind, ref=ref, ans=a.text)).split()[0].strip(".:")
                    row.update(grade=grade, correctness=GRADE.get(grade, 0.0))
                rows.append(row)
                with partial.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"[{llm_m} {i}/{len(items)}] {g['set']:<14} answered={a.answerable!s:<5} "
                      f"grade={row.get('grade', '-'):<8} faith={row.get('faithfulness', '-')} "
                      f"{row['latency_ms']}ms | {g['question'][:70]}", flush=True)

    def agg(rs: list[dict]) -> dict:
        ans = [r for r in rs if r["expect_answer"]]
        una = [r for r in rs if not r["expect_answer"]]
        answered = [r for r in rs if r["answered"] and "faithfulness" in r]
        lat = [r["latency_ms"] for r in rs if r["latency_ms"]]
        m = {"n": len(rs)}
        if ans:
            m |= {"answer_rate": round(sum(r["answered"] for r in ans) / len(ans), 3),
                  "correctness": round(statistics.mean(r["correctness"] for r in ans), 3),
                  "correct_strict": round(sum(r["grade"] == "CORRECT" for r in ans) / len(ans), 3)}
        if una:
            m["abstain_rate"] = round(sum(not r["answered"] for r in una) / len(una), 3)
        if answered:
            m |= {"faithfulness": round(statistics.mean(r["faithfulness"] for r in answered), 3),
                  "citation_rate": round(statistics.mean(r["citation_rate"] for r in answered), 3)}
        m |= {"p50_ms": round(pct(lat, 50)), "p95_ms": round(pct(lat, 95))}
        return m

    report = {}
    for model in dict.fromkeys(r["model"] for r in rows):
        rs = [r for r in rows if r["model"] == model]
        report[model] = {"overall": agg(rs), "by_set": {s: agg([r for r in rs if r["set"] == s])
                                                        for s in dict.fromkeys(r["set"] for r in rs)}}
    cols = ["n", "answer_rate", "correctness", "correct_strict", "faithfulness", "citation_rate",
            "abstain_rate", "p50_ms"]
    print(f"\nGeneration eval ({len(items)} questions, judge={args.judge_model})")
    print(f"{'model / set':<30}" + "".join(f"{c:>15}" for c in cols))
    for model, rep in report.items():
        for name, m in [("ALL", rep["overall"]), *rep["by_set"].items()]:
            print(f"{model + ' / ' + name:<30}" + "".join(f"{m.get(c, '-'):>15}" for c in cols))
    run_id = save_run("generation", {"sets": args.sets, "models": args.models, "judge_model": args.judge_model,
                                     "note": args.note}, report)
    out = EVAL_DIR / f"run_{run_id}_generation.jsonl"
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(f"per-question results -> {out}")


# ============================ 4. SEMANTIC CACHE ============================
CACHE_PAIRS = EVAL_DIR / "cache_pairs.jsonl"
VARIANT_PROMPT = """Original question: "{q}"

Write two variants and return ONLY JSON: {{"paraphrase": "...", "near_miss": "..."}}
- paraphrase: same meaning and same answer, different wording.
- near_miss: wording very similar, but change exactly ONE detail so the correct answer differs:
  a number, a model/dataset name, a table/figure number, or flip/negate the meaning
  (e.g. increase -> decrease, "does" -> "does not")."""


def _as_str(v) -> str | None:
    """Small LLMs sometimes wrap the string: {"text": "..."} -> "..."; anything else -> None."""
    if isinstance(v, dict) and len(v) == 1:
        v = next(iter(v.values()))
    return v.strip() if isinstance(v, str) and v.strip() else None


def cmd_make_cache_set(args: argparse.Namespace) -> None:
    golden = [json.loads(l) for l in Path(args.golden).read_text(encoding="utf-8").splitlines() if l.strip()]
    random.Random(args.seed).shuffle(golden)
    llm, out = Ollama(), []
    for g in golden[: args.n]:
        raw = llm.chat(settings.llm_model, VARIANT_PROMPT.format(q=g["question"]))
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            v = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            v = {}
        para, near = _as_str(v.get("paraphrase")), _as_str(v.get("near_miss"))
        if para and near and len({g["question"], para, near}) == 3:
            out.append({"base": g["question"], "paraphrase": para, "near_miss": near})
            print(f"- {g['question']}\n  ≈ {v['paraphrase']}\n  ≠ {v['near_miss']}")
    EVAL_DIR.mkdir(exist_ok=True)
    Path(args.out).write_text("\n".join(json.dumps(r) for r in out) + "\n", encoding="utf-8")
    print(f"\n{len(out)} triples -> {args.out}. Review: near_miss must truly need a different answer.")


def wilson_upper(k: int, n: int, z: float = 1.96) -> float:
    """95% upper confidence bound of a rate k/n (0 errors in n still allows up to ~3.8/n)."""
    if not n:
        return 1.0
    p = k / n
    centre = p + z * z / (2 * n)
    margin = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5
    return round((centre + margin) / (1 + z * z / n), 3)


class _Verdicts(dict):
    """Lazy cache.verify(asked, cached): the LLM is only called for pairs that pass the rules somewhere."""
    def __missing__(self, key):
        import cache
        self[key] = cache.verify(*key)
        return self[key]


def _score(pairs, embs, high, low, ov, use_guard, verdicts: dict | None = None) -> dict:
    """verdicts: {(asked, cached): bool} from cache.verify (LLM check after the rules), None = rules only.
    Pairs with kind='same_paper' have no paraphrase: a different question about the same paper (must miss)."""
    import cache
    tp = fp = fp_sp = 0
    false_hits = []
    hit = lambda q, b: (cache.decide(q, embs[q], b, embs[b], high, low, ov, use_guard).hit  # noqa: E731
                        and (verdicts is None or verdicts[(q, b)]))
    trip = [p for p in pairs if p.get("paraphrase")]
    same = [p for p in pairs if not p.get("paraphrase")]
    for p in trip:
        if hit(p["paraphrase"], p["base"]):
            tp += 1
        if hit(p["near_miss"], p["base"]):
            fp += 1
            false_hits.append({"cached": p["base"], "asked": p["near_miss"]})
    for p in same:
        if hit(p["near_miss"], p["base"]):
            fp_sp += 1
            false_hits.append({"cached": p["base"], "asked": p["near_miss"], "kind": "same_paper"})
    n, ns = len(trip) or 1, len(same)
    m = {"high": high, "low": low, "min_overlap": ov, "guard": use_guard, "verify": verdicts is not None,
         "hit_rate": round(tp / n, 3), "false_hit_rate": round(fp / n, 3),
         "false_hit_upper95": wilson_upper(fp, len(trip)),
         "precision": round(tp / (tp + fp), 3) if tp + fp else 1.0, "false_hits": false_hits}
    if ns:
        m |= {"same_paper_false_hit_rate": round(fp_sp / ns, 3), "same_paper_upper95": wilson_upper(fp_sp, ns),
              "n_same_paper": ns}
    return m


def _same_paper_pairs(files: str, n: int, seed: int) -> list[dict]:
    """Different questions about the SAME paper (different chunks) -> realistic cache false-hit risk."""
    qs = [json.loads(l) for f in files.split(",") for l in Path(f).read_text(encoding="utf-8").splitlines()
          if l.strip()]
    by_paper = defaultdict(list)
    for q in qs:
        if q.get("paper_id"):
            by_paper[q["paper_id"]].append(q)
    pairs = [{"base": a["question"], "paraphrase": None, "near_miss": b["question"], "kind": "same_paper"}
             for g in by_paper.values() for i, a in enumerate(g) for b in g[i + 1:]
             if a.get("chunk_id") != b.get("chunk_id")]
    random.Random(seed).shuffle(pairs)
    return pairs[:n]


def cmd_cache(args: argparse.Namespace) -> None:
    """Offline: tests the cache DECISION logic on paraphrase / near-miss pairs (no Redis needed)."""
    pairs = [json.loads(l) for f in args.pairs.split(",")
             for l in Path(f).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.same_paper:
        pairs += _same_paper_pairs(args.same_paper, args.n_same_paper, 42)
    texts = sorted({x for p in pairs for x in (p["base"], p["paraphrase"], p["near_miss"]) if x})
    embs = dict(zip(texts, Ollama().embed(texts, prefix=settings.embed_query_prefix)))

    verdicts = _Verdicts() if settings.cache_verify else None  # LLM check, memoized across the grid

    cur = dict(high=settings.cache_hit_high, low=settings.cache_hit_low, ov=settings.cache_min_overlap)
    current = _score(pairs, embs, cur["high"], cur["low"], cur["ov"], True, verdicts)
    rules_only = _score(pairs, embs, cur["high"], cur["low"], cur["ov"], True)
    no_guard = _score(pairs, embs, cur["high"], cur["low"], cur["ov"], False)

    grid = [_score(pairs, embs, h, l, o, True, verdicts)
            for h in (0.90, 0.92, 0.94, 0.95, 0.96, 0.98)
            for l in (0.80, 0.84, 0.86, 0.88, 0.90, 0.92) if l <= h
            for o in (0.3, 0.4, 0.5, 0.6, 0.7)]
    ok = [g for g in grid if g["false_hit_rate"] <= args.max_false_hit
          and g.get("same_paper_false_hit_rate", 0) <= args.max_false_hit]
    best = max(ok, key=lambda g: (g["hit_rate"], g["high"], g["low"])) if ok else None

    row = lambda g: (f"high={g['high']:.2f} low={g['low']:.2f} overlap={g['min_overlap']:.1f} "  # noqa: E731
                     f"guard={'on ' if g['guard'] else 'off'} verify={'on ' if g['verify'] else 'off'} | "
                     f"hit={g['hit_rate']:.3f} false_hit={g['false_hit_rate']:.3f} (95% <= {g['false_hit_upper95']:.3f}) "
                     f"precision={g['precision']:.3f}"
                     + (f" | same-paper false_hit={g['same_paper_false_hit_rate']:.3f} (95% <= {g['same_paper_upper95']:.3f})"
                        if "same_paper_false_hit_rate" in g else ""))
    n_sp = sum(1 for p in pairs if not p.get("paraphrase"))
    print(f"\nCache eval on {len(pairs) - n_sp} triples (paraphrase should HIT, near-miss should MISS)"
          f" + {n_sp} same-paper pairs (should MISS)")
    print("current   ", row(current))
    print("rules only", row(rules_only))
    print("no guard  ", row(no_guard))
    print("best      ", row(best) if best else f"none with false_hit ≤ {args.max_false_hit}")
    if best:
        print(f"\n-> set in .env: CACHE_HIT_HIGH={best['high']} CACHE_HIT_LOW={best['low']} "
              f"CACHE_MIN_OVERLAP={best['min_overlap']}")
    for fh in current["false_hits"][:5]:
        print(f"  false hit: cached={fh['cached']!r}  asked={fh['asked']!r}")

    strip = lambda g: {k: v for k, v in g.items() if k != "false_hits"}  # noqa: E731
    save_run("cache", {"n_triples": len(pairs) - n_sp, "n_same_paper": n_sp, "pairs": args.pairs,
                       "max_false_hit": args.max_false_hit,
                       "embed_model": settings.embed_model, "note": args.note},
             {"current": strip(current), "rules_only": strip(rules_only), "no_guard": strip(no_guard),
              "best": strip(best) if best else None})


# ============================ HISTORY ============================
def cmd_history(args: argparse.Namespace) -> None:
    with repo.connect() as conn:
        rows = conn.execute(
            "SELECT run_id, created_at, suite, config, metrics FROM eval_runs "
            "WHERE %s::text IS NULL OR suite = %s::text ORDER BY run_id DESC LIMIT %s",
            (args.suite, args.suite, args.limit),
        ).fetchall()
    for run_id, ts, suite, cfg, met in rows:
        head = f"#{run_id:<4} {ts:%Y-%m-%d %H:%M} {suite:<10} {cfg.get('note') or '':<20}"
        if suite == "retrieval":
            parts = [f"{m}: hit@5={v['overall'].get('hit@5', '-')} mrr={v['overall'].get('mrr', '-')} paper_hit@5={v['overall'].get('paper_hit@5', '-')}"
                     for m, v in met["methods"].items()]
            print(head, " | ".join(parts))
        elif suite == "cache":
            c, b = met["current"], met.get("best")
            best = f"high={b['high']} low={b['low']} hit={b['hit_rate']}" if b else "none"
            print(head, f"hit={c['hit_rate']} false_hit={c['false_hit_rate']} | best: {best}")
        elif suite == "ingestion":
            print(head, f"failed={met['failed_rate']} dur_p50={met['duration_s']['p50']}s "
                        f"per_paper={met['per_paper_avg']}")
        else:
            print(head, json.dumps(met)[:150])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows console (cp1252)
    p = argparse.ArgumentParser(prog="evaluation")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingestion").set_defaults(fn=cmd_ingestion)

    g = sub.add_parser("make-golden")
    g.add_argument("--n", type=int, default=100)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--out", default=str(GOLDEN))
    g.add_argument("--per-category", type=int, default=0, help="stratified: N questions per category")
    g.add_argument("--rewrite", action="store_true", help="rewrite questions in user-style wording")
    g.add_argument("--max-overlap", type=float, default=0.75, help="drop rewritten questions copying the chunk")
    g.set_defaults(fn=cmd_make_golden)

    r = sub.add_parser("retrieval")
    r.add_argument("--golden", default=str(GOLDEN))
    r.add_argument("--methods", default="bm25,vector,hybrid,rerank")
    r.add_argument("--k", type=int, default=10)
    r.add_argument("--note", default="", help="label for this run, e.g. 'chunk512'")
    r.add_argument("--judge", action="store_true", help="LLM judges if top-5 chunks answer (last method)")
    r.set_defaults(fn=cmd_retrieval)

    ge = sub.add_parser("generation")
    ge.add_argument("--sets", default="eval/golden_v2.jsonl:5,eval/manual.jsonl,eval/unanswerable.jsonl",
                    help="comma list; 'file:N' = N random questions per category")
    ge.add_argument("--models", default="qwen2.5:7b/qwen2.5vl:7b", help="comma list of llm/vlm pairs")
    ge.add_argument("--judge-model", default="qwen2.5:7b")
    ge.add_argument("--seed", type=int, default=42)
    ge.add_argument("--note", default="")
    ge.add_argument("--resume", action="store_true", help="skip questions already in eval/generation_partial.jsonl")
    ge.set_defaults(fn=cmd_generation)

    cs = sub.add_parser("make-cache-set")
    cs.add_argument("--n", type=int, default=50)
    cs.add_argument("--seed", type=int, default=42)
    cs.add_argument("--golden", default=str(GOLDEN))
    cs.add_argument("--out", default=str(CACHE_PAIRS))
    cs.set_defaults(fn=cmd_make_cache_set)

    ce = sub.add_parser("cache")
    ce.add_argument("--pairs", default=str(CACHE_PAIRS))
    ce.add_argument("--max-false-hit", type=float, default=0.02)
    ce.add_argument("--note", default="")
    ce.add_argument("--same-paper", default="", help="golden files -> different-question-same-paper negatives")
    ce.add_argument("--n-same-paper", type=int, default=150)
    ce.set_defaults(fn=cmd_cache)

    h = sub.add_parser("history")
    h.add_argument("--suite")
    h.add_argument("--limit", type=int, default=20)
    h.set_defaults(fn=cmd_history)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
