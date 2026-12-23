import rag


def _c(cid, typ="text", label=None, mentions=(), raw_ref=None, paper="arxiv:1"):
    return {"chunk_id": cid, "paper_id": paper, "title": "Attention Is All You Need", "type": typ,
            "category": "NLP", "section": "6 Results", "page": 8, "content": f"content {cid}",
            "raw_ref": raw_ref, "caption": "Table 2: BLEU", "label": label, "mentions": list(mentions)}


def test_prompt_uses_raw_table_and_collects_figure_images():
    chunks = [_c("a"), _c("t", "table", "Table 2", raw_ref="| model | BLEU |\n| T | 28.4 |"),
              _c("f", "figure", "Figure 1", raw_ref="data/figures/f.png")]
    prompt, images = rag.build_prompt("q?", chunks)
    assert "| T | 28.4 |" in prompt                    # raw markdown, not the summary
    assert images == ["data/figures/f.png"]
    assert "figures for sources [3]" in prompt
    assert '[1] (text) "Attention Is All You Need" — 6 Results, p.8' in prompt


def test_link_referenced(monkeypatch):
    table = _c("t", "table", "Table 2")
    monkeypatch.setattr(rag.repo, "fetch_by_labels", lambda conn, pid, labels: [table] if "Table 2" in labels else [])
    out = rag.link_referenced(None, [_c("a", mentions=["Table 2"]), _c("b", mentions=["Table 2"])], max_extra=2)
    assert [c["chunk_id"] for c in out] == ["a", "b", "t"]   # added once
    assert out[-1]["linked_from"] == "a"


def test_answerable_and_citations():
    assert not rag.is_answerable(rag.IDK)
    assert rag.is_answerable("The Transformer reaches 28.4 BLEU [2].")
    assert rag.cited_indices("x [1] y [2][3] z [2]") == {1, 2, 3}


def test_strip_reference_list():
    text = "Attention lets tokens attend [1].\n\nReferences:\n- Dai et al. (2019) Transformer-XL"
    assert rag.strip_reference_list(text) == "Attention lets tokens attend [1]."
    assert rag.strip_reference_list("No refs here [2].") == "No refs here [2]."


def test_low_confidence_skips_llm(monkeypatch, fake_db):
    class NoGenLLM:
        def embed(self, texts, prefix=None): return [[0.1] * 768]
        def chat(self, *a, **k): raise AssertionError("LLM must not be called")
    fake_db["chunks"] = [_c("a")]
    monkeypatch.setattr(rag, "rerank_chunks", lambda q, ch, r=None, k=None: [dict(ch[0], score=0.01)])
    a = rag.answer("what is attention?", llm=NoGenLLM(), use_cache=False)
    assert a.text == rag.IDK and not a.answerable and a.confidence == 0.01


def test_bm25_runs_concurrently_with_embedding(monkeypatch, fake_db):
    """BM25 is submitted before embedding: total ≈ max(embed, bm25), not the sum."""
    import time
    fake_db["chunks"] = [_c("a")]
    monkeypatch.setattr(rag.repo, "search_bm25",
                        lambda c, q, k, cat=None: (time.sleep(0.3), ["a"])[1])
    monkeypatch.setattr(rag, "rerank_chunks", lambda q, ch, r=None, k=None: [dict(ch[0], score=0.9)])
    class SlowEmbedLLM:
        def embed(self, texts, prefix=None):
            time.sleep(0.3); return [[0.1] * 768]
        def chat(self, *a, **k): return "ok [1]"
    s = time.perf_counter()
    rag.answer("q?", llm=SlowEmbedLLM(), use_cache=False)
    assert time.perf_counter() - s < 0.5          # sequential would be >= 0.6 s


def test_parallel_hybrid_uses_both_searches(monkeypatch):
    import time
    from ingestion import repository as repo
    monkeypatch.setattr(repo, "with_pool", lambda fn, *a: fn(None, *a))
    monkeypatch.setattr(repo, "search_bm25", lambda c, q, k, cat=None: (time.sleep(0.2), ["a", "b"])[1])
    monkeypatch.setattr(repo, "search_vector", lambda c, e, k, cat=None: (time.sleep(0.2), ["b", "c"])[1])
    s = time.perf_counter()
    out = repo.search_hybrid(None, "q", [0.1], k=3, parallel=True)
    assert time.perf_counter() - s < 0.35 and out[0] == "b"   # b is in both lists
