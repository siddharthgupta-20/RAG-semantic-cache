"""Walk ai_papers/<NN_Category>/*.pdf and identify each paper."""
import hashlib
import logging
import re
from pathlib import Path
from typing import Iterator

from .config import PaperFile

log = logging.getLogger(__name__)

ARXIV_RE = re.compile(r"(?<!\d)(\d{4}\.\d{4,5})(v\d+)?(?!\d)")
ORDER_PREFIX_RE = re.compile(r"^\d+_")


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def category_from(path: Path, root: Path) -> str:
    parts = path.relative_to(root).parts
    return ORDER_PREFIX_RE.sub("", parts[0]) if len(parts) > 1 else "Uncategorized"


def identify(path: Path) -> tuple[str, str | None, str | None]:
    """Return (paper_id, arxiv_id, version). arXiv id from filename if present."""
    m = ARXIV_RE.search(path.stem)
    if m:
        return f"arxiv:{m.group(1)}", m.group(1), m.group(2) or "v1"
    slug = re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")
    return f"file:{slug}", None, None


def scan(root: Path) -> Iterator[PaperFile]:
    seen: dict[str, Path] = {}       # paper_id -> path
    seen_hash: dict[str, Path] = {}  # file_hash -> path (catches "paper copy.pdf")
    # originals before "x copy.pdf" / "x (1).pdf" so duplicates drop the copy
    is_copy = lambda p: bool(re.search(r"(\scopy(\s\d+)?|\s\(\d+\))$", p.stem, re.I))  # noqa: E731
    for path in sorted(root.rglob("*.pdf"), key=lambda p: (is_copy(p), str(p))):
        paper_id, arxiv_id, version = identify(path)
        if paper_id in seen:
            log.warning("Duplicate %s: %s (keeping %s)", paper_id, path, seen[paper_id])
            continue
        h = file_hash(path)
        if h in seen_hash:
            log.warning("Duplicate content: %s is identical to %s — skipped", path, seen_hash[h])
            continue
        seen[paper_id], seen_hash[h] = path, path
        yield PaperFile(path, category_from(path, root), paper_id, arxiv_id, version, h)
