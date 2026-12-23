from pathlib import Path

from ingestion.pipeline import find_mentions, label_from_caption
from ingestion.scanner import category_from, identify, scan


def test_identify_arxiv():
    assert identify(Path("1706.03762v5_attention.pdf")) == ("arxiv:1706.03762", "1706.03762", "v5")
    assert identify(Path("2005.11401.pdf")) == ("arxiv:2005.11401", "2005.11401", "v1")


def test_identify_fallback():
    assert identify(Path("Attention Is All You Need.pdf"))[0] == "file:attention-is-all-you-need"


def test_category():
    root = Path("/x/ai_papers")
    assert category_from(root / "02_Computer_Vision/a.pdf", root) == "Computer_Vision"
    assert category_from(root / "a.pdf", root) == "Uncategorized"


def test_mentions_and_labels():
    assert find_mentions("As shown in Fig. 3 and Table 2 (see tab. 2)") == ["Figure 3", "Table 2"]
    assert label_from_caption("Table 4: BLEU scores", "Table", 0) == "Table 4"
    assert label_from_caption("", "Figure", 2) == "Figure 3"


def test_scan_dedupe(tmp_path):
    for sub in ("01_Foundations", "06_RAG"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "2005.11401.pdf").write_bytes(b"%PDF same")
    (tmp_path / "06_RAG" / "other.pdf").write_bytes(b"%PDF other")
    (tmp_path / "INDEX.md").write_text("ignored")
    files = list(scan(tmp_path))
    assert [f.paper_id for f in files] == ["arxiv:2005.11401", "file:other"]
    assert files[0].category == "Foundations"


def test_scan_skips_identical_copy(tmp_path):
    (tmp_path / "06_RAG").mkdir()
    (tmp_path / "06_RAG" / "lost_in_the_middle.pdf").write_bytes(b"%PDF same")
    (tmp_path / "06_RAG" / "lost_in_the_middle copy.pdf").write_bytes(b"%PDF same")
    assert [f.path.name for f in scan(tmp_path)] == ["lost_in_the_middle.pdf"]
