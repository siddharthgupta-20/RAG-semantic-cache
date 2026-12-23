"""Postgres: schema, connections, paper registry, atomic chunk writes."""
import atexit
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Literal

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from .config import Chunk, PaperFile, settings


# ---------- schema / connection ----------
SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_search;

CREATE TABLE IF NOT EXISTS papers (
    paper_id          TEXT PRIMARY KEY,
    arxiv_id          TEXT,
    version           TEXT,
    title             TEXT,
    category          TEXT,
    source_path       TEXT NOT NULL,
    file_hash         TEXT NOT NULL,
    status            TEXT NOT NULL DEFAULT 'queued',   -- queued|processing|done|failed
    attempts          INT  NOT NULL DEFAULT 0,
    error             TEXT,
    embed_model       TEXT,
    summary_embedding vector({dim}),                    -- abstract emb, for cache invalidation
    ingested_at       TIMESTAMPTZ,
    updated_at        TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id   TEXT PRIMARY KEY,
    paper_id   TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
    type       TEXT NOT NULL CHECK (type IN ('text','table','figure')),
    category   TEXT,
    section    TEXT,
    page       INT,
    content    TEXT NOT NULL,
    raw_ref    TEXT,
    caption    TEXT,
    label      TEXT,
    mentions   TEXT[] DEFAULT '{{}}',
    embedding  vector({dim}) NOT NULL
);

CREATE INDEX IF NOT EXISTS chunks_paper_idx ON chunks (paper_id);
CREATE INDEX IF NOT EXISTS chunks_hnsw_idx  ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_bm25_idx  ON chunks USING bm25 (chunk_id, content, category)
    WITH (key_field = 'chunk_id');

ALTER TABLE papers ADD COLUMN IF NOT EXISTS duration_s REAL;

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id     SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ DEFAULT now(),
    suite      TEXT NOT NULL,            -- ingestion | retrieval | generation | cache
    config     JSONB NOT NULL,
    metrics    JSONB NOT NULL
)
"""


def init_db() -> None:
    with psycopg.connect(settings.pg_dsn, autocommit=True) as conn:
        for stmt in SCHEMA.format(dim=settings.embed_dim).split(";"):
            if stmt.strip():
                conn.execute(stmt)


def connect() -> psycopg.Connection:
    conn = psycopg.connect(settings.pg_dsn)
    register_vector(conn)
    return conn


# ---------- registry ----------
Action = Literal["new", "update", "retry", "skip", "duplicate"]


def decide(conn: psycopg.Connection, pf: PaperFile, retry_failed: bool = False) -> Action:
    row = conn.execute(
        "SELECT file_hash, status, attempts FROM papers WHERE paper_id = %s", (pf.paper_id,)
    ).fetchone()
    if row is None:
        # same bytes already stored under another id (renamed / copied file)
        dup = conn.execute(
            "SELECT 1 FROM papers WHERE file_hash = %s AND paper_id <> %s", (pf.file_hash, pf.paper_id)
        ).fetchone()
        return "duplicate" if dup else "new"
    old_hash, status, attempts = row
    if old_hash != pf.file_hash:
        return "update"                      # new version / changed file
    if status == "done":
        return "skip"
    if status == "failed" and attempts >= settings.max_attempts and not retry_failed:
        return "skip"
    return "retry"                           # queued/processing (crashed) or failed < max


def upsert_queued(conn: psycopg.Connection, pf: PaperFile) -> None:
    conn.execute(
        """
        INSERT INTO papers (paper_id, arxiv_id, version, category, source_path, file_hash, status)
        VALUES (%s, %s, %s, %s, %s, %s, 'queued')
        ON CONFLICT (paper_id) DO UPDATE SET
            arxiv_id = EXCLUDED.arxiv_id, version = EXCLUDED.version,
            category = EXCLUDED.category, source_path = EXCLUDED.source_path,
            attempts = CASE WHEN papers.file_hash = EXCLUDED.file_hash THEN papers.attempts ELSE 0 END,
            file_hash = EXCLUDED.file_hash,
            status = 'queued', error = NULL, updated_at = now()
        """,
        (pf.paper_id, pf.arxiv_id, pf.version, pf.category, str(pf.path), pf.file_hash),
    )


def mark_processing(conn: psycopg.Connection, paper_id: str) -> None:
    conn.execute(
        "UPDATE papers SET status='processing', attempts=attempts+1, updated_at=now() WHERE paper_id=%s",
        (paper_id,),
    )


def mark_failed(conn: psycopg.Connection, paper_id: str, error: str) -> None:
    conn.execute(
        "UPDATE papers SET status='failed', error=%s, updated_at=now() WHERE paper_id=%s",
        (error[:2000], paper_id),
    )


# ---------- store ----------
INSERT_SQL = """
INSERT INTO chunks (chunk_id, paper_id, type, category, section, page,
                    content, raw_ref, caption, label, mentions, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


def write_paper(
    conn: psycopg.Connection,
    paper_id: str,
    title: str,
    chunks: list[Chunk],
    embeddings: list[list[float]],
    summary_embedding: list[float],
    duration_s: float | None = None,
) -> None:
    with conn.transaction():
        # replaces old version's chunks if the paper was updated
        conn.execute("DELETE FROM chunks WHERE paper_id = %s", (paper_id,))
        with conn.cursor() as cur:
            cur.executemany(
                INSERT_SQL,
                [
                    (c.chunk_id, c.paper_id, c.type, c.category, c.section, c.page,
                     c.content, c.raw_ref, c.caption, c.label, c.mentions,
                     np.asarray(e, dtype=np.float32))
                    for c, e in zip(chunks, embeddings, strict=True)
                ],
            )
        conn.execute(
            """
            UPDATE papers SET status='done', title=%s, error=NULL, embed_model=%s,
                   summary_embedding=%s, duration_s=%s, ingested_at=now(), updated_at=now()
            WHERE paper_id=%s
            """,
            (title, settings.embed_model, np.asarray(summary_embedding, dtype=np.float32),
             duration_s, paper_id),
        )


# ---------- search (used by query layer + eval) ----------
def search_vector(conn: psycopg.Connection, query_emb: list[float], k: int = 10,
                  category: str | None = None) -> list[str]:
    vec = np.asarray(query_emb, dtype=np.float32)
    where, params = ("WHERE category = %s", [category]) if category else ("", [])
    rows = conn.execute(
        f"SELECT chunk_id FROM chunks {where} ORDER BY embedding <=> %s LIMIT %s", (*params, vec, k)
    ).fetchall()
    return [r[0] for r in rows]


def search_bm25(conn: psycopg.Connection, query: str, k: int = 10,
                category: str | None = None) -> list[str]:
    # paradedb.match tokenizes plain text -> no query-syntax injection issues
    extra, params = ("AND category = %s", [category]) if category else ("", [])
    rows = conn.execute(
        f"""
        SELECT chunk_id FROM chunks
        WHERE chunk_id @@@ paradedb.match('content', %s) {extra}
        ORDER BY paradedb.score(chunk_id) DESC LIMIT %s
        """,
        (query, *params, k),
    ).fetchall()
    return [r[0] for r in rows]


def rrf(rankings: list[list[str]], k: int = 10, c: int = 60) -> list[str]:
    """Reciprocal Rank Fusion: score = sum 1/(c + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (c + rank)
    return sorted(scores, key=scores.get, reverse=True)[:k]


# ---------- connection pool + parallel search (query path) ----------
_pool = None
EXEC = ThreadPoolExecutor(max_workers=4, thread_name_prefix="search")


def _configure(conn: psycopg.Connection) -> None:
    conn.autocommit = True          # read-only query connections
    register_vector(conn)


def pool():
    """Shared pool: parallel searches each need their own connection (a connection isn't thread-safe)."""
    global _pool
    if _pool is None:
        from psycopg_pool import ConnectionPool
        _pool = ConnectionPool(settings.pg_dsn, min_size=2, max_size=8, configure=_configure, open=True)
        atexit.register(_pool.close)
    return _pool


@contextmanager
def pooled():
    with pool().connection() as conn:
        yield conn


def with_pool(fn, *args):
    """Run fn(conn, *args) on a pooled connection — safe to submit to EXEC."""
    with pool().connection() as conn:
        return fn(conn, *args)


def search_hybrid(conn: psycopg.Connection, query: str, query_emb: list[float],
                  k: int = 10, fetch: int = 50, category: str | None = None,
                  parallel: bool | None = None) -> list[str]:
    """BM25 + vector -> RRF. parallel=True runs both concurrently on pooled connections."""
    parallel = settings.parallel_search if parallel is None else parallel
    if parallel:
        fb = EXEC.submit(with_pool, search_bm25, query, fetch, category)
        fv = EXEC.submit(with_pool, search_vector, query_emb, fetch, category)
        return rrf([fb.result(), fv.result()], k)
    return rrf([search_bm25(conn, query, fetch, category),
                search_vector(conn, query_emb, fetch, category)], k)


CHUNK_COLS = """c.chunk_id, c.paper_id, p.title, c.type, c.category, c.section, c.page,
                c.content, c.raw_ref, c.caption, c.label, c.mentions"""


def _rows_to_dicts(cur_rows, cur) -> list[dict]:
    names = [d.name for d in cur.description]
    return [dict(zip(names, r)) for r in cur_rows]


def fetch_chunks(conn: psycopg.Connection, chunk_ids: list[str]) -> list[dict]:
    """Full chunk rows (+ paper title), in the same order as chunk_ids."""
    if not chunk_ids:
        return []
    cur = conn.execute(
        f"SELECT {CHUNK_COLS} FROM chunks c JOIN papers p USING (paper_id) WHERE c.chunk_id = ANY(%s)",
        (chunk_ids,),
    )
    by_id = {d["chunk_id"]: d for d in _rows_to_dicts(cur.fetchall(), cur)}
    return [by_id[i] for i in chunk_ids if i in by_id]


def fetch_by_labels(conn: psycopg.Connection, paper_id: str, labels: list[str]) -> list[dict]:
    """Tables/figures of a paper by label, e.g. ['Table 2', 'Figure 3']."""
    if not labels:
        return []
    cur = conn.execute(
        f"""SELECT {CHUNK_COLS} FROM chunks c JOIN papers p USING (paper_id)
            WHERE c.paper_id = %s AND c.label = ANY(%s) AND c.type IN ('table','figure')""",
        (paper_id, labels),
    )
    return _rows_to_dicts(cur.fetchall(), cur)
