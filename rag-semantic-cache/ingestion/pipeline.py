"""Per-paper pipeline + mention linking + cache invalidation + CLI.

python -m ingestion.pipeline init-db
python -m ingestion.pipeline ingest --root ./ai_papers [--workers 2] [--dry-run] [--retry-failed] [--force]
python -m ingestion.pipeline status
"""
import argparse
import logging
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from . import repository as repo
from .config import Chunk, PaperFile, settings
from .llm import FIGURE_PROMPT, TABLE_PROMPT, Ollama
from .parser import ParsedPaper, parse_pdf
from .scanner import scan

log = logging.getLogger("ingestion")

# ---------- mention linking ('Table 2', 'Fig. 3') ----------
REF_RE = re.compile(r"\b(Table|Tab\.|Figure|Fig\.)\s*(\d+)", re.IGNORECASE)

def _norm(kind: str, num: str) -> str:
    return f"{'Table' if kind.lower().startswith('tab') else 'Figure'} {int(num)}"

def find_mentions(text: str) -> list[str]:
    return sorted({_norm(k, n) for k, n in REF_RE.findall(text)})

def label_from_caption(caption: str, kind: str, index: int) -> str:
    """'Table 2: BLEU scores...' -> 'Table 2'. Fallback: document order."""
    m = REF_RE.match(caption.strip()) if caption else None
    return _norm(*m.groups()) if m else f"{kind} {index + 1}"

# ---------- semantic cache invalidation ----------
def invalidate_related(paper_id: str, summary_embedding: list[float]) -> int:
    try:
        import cache  # project-root module; optional at ingest time
        return cache.invalidate_for_paper(paper_id, summary_embedding)
    except Exception as e:
        log.info("Cache invalidation skipped: %s", e)
        return 0

# ---------- pipeline ----------

@dataclass
class Result:
    paper_id: str
    status: str            # done | failed
    n_text: int = 0
    n_table: int = 0
    n_figure: int = 0
    evicted: int = 0
    error: str | None = None

def _safe(paper_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", paper_id)

def build_chunks(pf: PaperFile, parsed: ParsedPaper, llm: Ollama) -> list[Chunk]:
    chunks: list[Chunk] = []

    # TEXT
    for i, t in enumerate(parsed.texts):
        chunks.append(Chunk(
            f"{pf.paper_id}:text:{i}", pf.paper_id, "text", pf.category,
            t.section, t.page, t.text, mentions=find_mentions(t.text),
        ))

    # TABLE: embed summary, keep raw markdown for generation
    for i, tb in enumerate(parsed.tables):
        label = label_from_caption(tb.caption, "Table", i)
        md = tb.markdown[: settings.max_table_chars]
        try:
            summary = llm.chat(settings.llm_model,
                               TABLE_PROMPT.format(title=parsed.title, caption=tb.caption, table=md))
        except Exception as e:
            log.warning("%s %s summary failed, using raw: %s", pf.paper_id, label, e)
            summary = md[:1500]
        chunks.append(Chunk(
            f"{pf.paper_id}:table:{i}", pf.paper_id, "table", pf.category, None, tb.page,
            f"{label}: {tb.caption}\n{summary}", raw_ref=tb.markdown, caption=tb.caption, label=label,
        ))

    # FIGURE: save PNG, VLM summary, embed summary
    fig_dir = settings.artifacts_dir / _safe(pf.paper_id)
    fig_dir.mkdir(parents=True, exist_ok=True)
    for i, fg in enumerate(parsed.figures):
        label = label_from_caption(fg.caption, "Figure", i)
        png = fig_dir / f"figure_{i}.png"
        fg.image.save(png)
        try:
            summary = llm.chat(settings.vlm_model,
                               FIGURE_PROMPT.format(title=parsed.title, caption=fg.caption), [png])
        except Exception as e:
            log.warning("%s %s VLM failed, caption only: %s", pf.paper_id, label, e)
            summary = ""
        if not (fg.caption or summary):
            continue
        chunks.append(Chunk(
            f"{pf.paper_id}:figure:{i}", pf.paper_id, "figure", pf.category, None, fg.page,
            f"{label}: {fg.caption}\n{summary}".strip(), raw_ref=str(png), caption=fg.caption, label=label,
        ))
    return chunks

def process_paper(pf: PaperFile) -> Result:
    with repo.connect() as conn:
        repo.mark_processing(conn, pf.paper_id)

    llm = Ollama()
    t0 = time.perf_counter()
    try:
        parsed = parse_pdf(pf.path, fallback_title=pf.path.stem)
        chunks = build_chunks(pf, parsed, llm)
        if not chunks:
            raise ValueError("no content extracted")

        embeddings = llm.embed([c.content for c in chunks])
        summary_emb = llm.embed([f"{parsed.title}\n{parsed.abstract}"])[0]

        with repo.connect() as conn:
            repo.write_paper(conn, pf.paper_id, parsed.title, chunks, embeddings, summary_emb,
                             duration_s=time.perf_counter() - t0)

        evicted = invalidate_related(pf.paper_id, summary_emb)
        counts = {t: sum(c.type == t for c in chunks) for t in ("text", "table", "figure")}
        log.info("✓ %s [%s] text=%d table=%d fig=%d evicted=%d", pf.paper_id, pf.category,
                 counts["text"], counts["table"], counts["figure"], evicted)
        return Result(pf.paper_id, "done", counts["text"], counts["table"], counts["figure"], evicted)

    except Exception as e:
        log.exception("✗ %s failed", pf.paper_id)
        with repo.connect() as conn:
            repo.mark_failed(conn, pf.paper_id, f"{type(e).__name__}: {e}")
        return Result(pf.paper_id, "failed", error=str(e))
    finally:
        llm.close()

# ---------- CLI ----------

def cmd_ingest(args: argparse.Namespace) -> None:
    root = Path(args.root or settings.data_root).resolve()
    jobs, actions = [], Counter()

    with repo.connect() as conn:
        for pf in scan(root):
            # --force: re-process even unchanged papers (e.g. after chunking changes)
            action = "force" if args.force else repo.decide(conn, pf, retry_failed=args.retry_failed)
            actions[action] += 1
            if action in ("skip", "duplicate"):
                continue
            jobs.append(pf)
            if not args.dry_run:
                repo.upsert_queued(conn, pf)

    log.info("Scan: %s -> %d to process", dict(actions), len(jobs))
    if args.dry_run:
        for pf in jobs:
            print(f"{pf.category:<25} {pf.paper_id:<40} {pf.path.name}")
        return

    if args.workers <= 1:
        results = [process_paper(pf) for pf in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(process_paper, jobs))

    done = [r for r in results if r.status == "done"]
    failed = [r for r in results if r.status == "failed"]
    log.info("Done=%d Failed=%d | text=%d table=%d figure=%d | cache evicted=%d",
             len(done), len(failed), sum(r.n_text for r in done), sum(r.n_table for r in done),
             sum(r.n_figure for r in done), sum(r.evicted for r in done))
    for r in failed:
        log.error("FAILED %s: %s", r.paper_id, r.error)

def cmd_status(_: argparse.Namespace) -> None:
    with repo.connect() as conn:
        rows = conn.execute(
            "SELECT category, status, count(*) FROM papers GROUP BY 1, 2 ORDER BY 1, 2"
        ).fetchall()
    for cat, status, n in rows:
        print(f"{cat:<25} {status:<12} {n}")

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(prog="ingestion.pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init-db").set_defaults(fn=lambda _: repo.init_db())

    ing = sub.add_parser("ingest")
    ing.add_argument("--root")
    ing.add_argument("--workers", type=int, default=1, help="Docling is RAM-heavy; keep low")
    ing.add_argument("--dry-run", action="store_true")
    ing.add_argument("--retry-failed", action="store_true")
    ing.add_argument("--force", action="store_true", help="re-ingest all papers under --root")
    ing.set_defaults(fn=cmd_ingest)

    sub.add_parser("status").set_defaults(fn=cmd_status)

    args = p.parse_args()
    args.fn(args)

if __name__ == "__main__":
    main()
