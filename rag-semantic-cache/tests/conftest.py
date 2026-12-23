import contextlib

import pytest


@pytest.fixture
def fake_db(monkeypatch):
    """Replace the query-path DB layer: pooled conns, searches, chunk fetch."""
    import rag
    state = {"chunks": [], "calls": []}

    @contextlib.contextmanager
    def pooled():
        yield None

    def with_pool(fn, *args):
        return fn(None, *args)

    monkeypatch.setattr(rag.repo, "pooled", pooled)
    monkeypatch.setattr(rag.repo, "with_pool", with_pool)
    monkeypatch.setattr(rag.repo, "search_bm25", lambda c, q, k, cat=None: state["calls"].append("bm25") or
                        [ch["chunk_id"] for ch in state["chunks"]])
    monkeypatch.setattr(rag.repo, "search_vector", lambda c, e, k, cat=None: state["calls"].append("vector") or
                        [ch["chunk_id"] for ch in state["chunks"]])
    monkeypatch.setattr(rag.repo, "fetch_chunks", lambda c, ids: [dict(ch) for ch in state["chunks"]])
    monkeypatch.setattr(rag, "link_referenced", lambda c, ch, n: ch)
    return state
