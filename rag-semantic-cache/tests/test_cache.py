import contextlib

import numpy as np

import cache
import rag
from ingestion.config import settings


def test_normalize_and_entities():
    assert cache.normalize("  What is LoRA?  ") == "what is lora"
    assert cache.entities("BLEU of GPT-4 on WMT14 in Table 2, LoRA vs RoBERTa at 95%") == \
        {"bleu", "gpt-4", "wmt14", "2", "lora", "roberta", "95"}


def test_guard_blocks_near_misses():
    base = "What BLEU does the Transformer get in Table 2?"
    assert cache.guard(base, "Which BLEU score does the Transformer reach in Table 2?") is None
    assert "entity" in cache.guard(base, "What BLEU does the Transformer get in Table 3?")
    assert "entity" in cache.guard("Is GPT-3 better than BERT?", "Is GPT-4 better than BERT?")
    assert "negation" in cache.guard("Does LoRA add inference latency?", "Does LoRA not add inference latency?")
    assert "polarity" in cache.guard("Why does dropout increase accuracy?", "Why does dropout decrease accuracy?")


def test_guard_v2_rules():
    g = cache.guard
    assert "entity" in g("pass@1 of Llama 2-70B on MBPP?", "pass@1 of Llama 2-13B on MBPP?")          # sizes
    assert "name" in g("OASST1 score on Vicuna benchmarks?", "OASST1 score on Claude benchmarks?")    # names
    assert "polarity" in g("Is the QA tool enabled?", "Is the QA tool disabled?")
    assert "polarity" in g("Where was SW-MSA found effective?", "Where was SW-MSA found ineffective?")  # prefix
    assert "polarity" in g("DQN vs an expert human player?", "DQN vs an amateur human player?")
    # words present in BOTH questions must not trigger polarity (old bug)
    assert g("How does training loss relate to validation loss?",
             "What is the relation between validation loss and training loss?") is None
    assert g("Which model gets the best accuracy?", "What model achieves the best accuracy?") is None


def test_verify_failure_is_a_miss(monkeypatch):
    class Boom:
        def chat(self, *a, **k):
            raise RuntimeError("ollama down")
    monkeypatch.setattr(cache, "_llm", Boom())
    assert cache.verify("q1?", "q2?") is False


def _vec(sim):  # unit vectors with a given cosine to e1
    return np.array([1.0, 0.0]), np.array([sim, np.sqrt(1 - sim**2)])


def test_decide_thresholds():
    a, b = _vec(0.97)
    assert cache.decide("what is lora", a, "explain lora", b).hit                     # high sim
    a, b = _vec(0.90)
    assert cache.decide("how does lora reduce trainable parameters", a,
                        "how lora reduces number of trainable parameters", b).hit     # grey + overlap
    assert not cache.decide("how does lora work", a, "what datasets evaluate summarization", b).hit
    a, b = _vec(0.99)
    d = cache.decide("BLEU in Table 2?", a, "BLEU in Table 3?", b)
    assert not d.hit and "entity" in d.reason                                         # guard beats sim


def test_scope_and_keys():
    assert cache.scope_id(None) != cache.scope_id("RAG")
    assert cache.entry_key("What is LoRA?", "s") == cache.entry_key("what is   lora", "s")
    assert cache.tag_escape("arxiv:1706.03762") == r"arxiv\:1706\.03762"


class FakeLLM:
    calls = 0
    def chat(self, model, prompt, images=None):
        FakeLLM.calls += 1
        return "It reaches 28.4 BLEU [1]."
    def embed(self, texts, prefix=None):
        return [[0.1] * 768]


def test_rag_cache_hit_skips_retrieval(monkeypatch, fake_db):
    monkeypatch.setattr(cache, "lookup", lambda q, e, c: {
        "answer": "cached!", "sources": [], "confidence": 0.9, "model": "m",
        "cache": {"level": "L2", "reason": "sim", "sim": 0.96}})
    monkeypatch.setattr(rag, "rerank_chunks", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no rerank on hit")))
    a = rag.answer("q?", llm=FakeLLM(), use_cache=True)
    assert a.text == "cached!" and a.cache["level"] == "L2"


def test_rag_miss_stores(monkeypatch, fake_db):
    from tests.test_rag import _c
    stored = {}
    monkeypatch.setattr(cache, "lookup", lambda *a: None)
    monkeypatch.setattr(cache, "store", lambda *a: stored.setdefault("args", a))
    fake_db["chunks"] = [_c("a")]
    monkeypatch.setattr(rag, "rerank_chunks", lambda q, ch, r=None, k=None: [dict(ch[0], score=0.8)])
    a = rag.answer("q?", llm=FakeLLM(), use_cache=True)
    assert a.answerable and stored["args"][0] == "q?" and stored["args"][5] == 0.8
    assert sorted(fake_db["calls"]) == ["bm25", "vector"]
    assert {"embed", "retrieve", "rerank", "generate"} <= set(a.timings_ms)
