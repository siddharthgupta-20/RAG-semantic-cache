from evaluation import _clean_question, _metrics, _paper_of
from ingestion.repository import rrf


def test_rrf_prefers_items_in_both_lists():
    assert rrf([["a", "b", "c"], ["c", "d", "a"]], k=2) == ["a", "c"]


def test_paper_of():
    assert _paper_of("arxiv:1706.03762:table:3") == "arxiv:1706.03762"


def test_clean_question():
    assert _clean_question('Question: "What BLEU does Transformer get on WMT14?"\nextra') \
        == "What BLEU does Transformer get on WMT14?"
    assert _clean_question("Not a question") is None


def test_metrics():
    rows = [{"rank": 1, "latency_ms": 5, "paper_hit5": True},
            {"rank": 4, "latency_ms": 7, "paper_hit5": True},
            {"rank": None, "latency_ms": 9, "paper_hit5": False}]
    m = _metrics(rows, 10)
    assert m["hit@1"] == 0.333 and m["hit@5"] == 0.667 and m["mrr"] == round((1 + 0.25) / 3, 3)
    assert m["paper_hit@5"] == 0.667 and m["n"] == 3
