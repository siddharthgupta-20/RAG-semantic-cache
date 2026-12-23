"""One Docling layout parse -> text chunks, tables, figures."""
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image

from .config import settings


@dataclass
class TextBlock:
    section: str
    page: Optional[int]
    text: str  # contextualized (headings + body)


@dataclass
class TableBlock:
    markdown: str
    caption: str
    page: Optional[int]


@dataclass
class FigureBlock:
    image: Image.Image
    caption: str
    page: Optional[int]


@dataclass
class ParsedPaper:
    title: str
    abstract: str
    texts: list[TextBlock]
    tables: list[TableBlock]
    figures: list[FigureBlock]


_converter = None


def _get_converter():
    """Lazy + cached per process (Docling models are heavy to load)."""
    global _converter
    if _converter is None:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        opts = PdfPipelineOptions()
        opts.do_ocr = settings.docling_ocr
        opts.do_table_structure = True
        opts.generate_picture_images = True
        opts.images_scale = 2.0
        _converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
        )
    return _converter


_chunker = None

# sections that add noise to retrieval (citation lists etc.)
SKIP_SECTION_RE = re.compile(r"^\s*([\dA-Z]+\.?\s+)?(references|bibliography|acknowledge?ments?)\s*$", re.I)


def _get_chunker():
    """HybridChunker sized with the EMBEDDING model's tokenizer (not Docling's MiniLM default)."""
    global _chunker
    if _chunker is None:
        from docling.chunking import HybridChunker
        from transformers import AutoTokenizer
        hf_tok = AutoTokenizer.from_pretrained(settings.chunk_tokenizer)
        try:  # docling-core >= 2.8 API
            from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
            tok = HuggingFaceTokenizer(tokenizer=hf_tok, max_tokens=settings.chunk_max_tokens)
            _chunker = HybridChunker(tokenizer=tok, merge_peers=True)
        except ImportError:  # older docling
            _chunker = HybridChunker(tokenizer=hf_tok, max_tokens=settings.chunk_max_tokens,
                                     merge_peers=True)
    return _chunker


def _skip_chunk(ch, table_label) -> bool:
    headings = ch.meta.headings or []
    if any(SKIP_SECTION_RE.match(h) for h in headings):
        return True  # references / acknowledgements
    items = ch.meta.doc_items or []
    # pure-table chunks: tables get their own summary chunk already
    return bool(items) and all(getattr(it, "label", None) == table_label for it in items)


def _page(item) -> Optional[int]:
    prov = getattr(item, "prov", None)
    return prov[0].page_no if prov else None


def parse_pdf(path: Path, fallback_title: str) -> ParsedPaper:
    from docling_core.types.doc import DocItemLabel

    doc = _get_converter().convert(str(path)).document

    title = next(
        (it.text for it, _ in doc.iterate_items() if getattr(it, "label", None) == DocItemLabel.TITLE),
        fallback_title,
    )

    # TEXT branch: structure-aware chunks (section boundaries, <= chunk_max_tokens)
    chunker = _get_chunker()
    texts: list[TextBlock] = []
    for ch in chunker.chunk(dl_doc=doc):
        if _skip_chunk(ch, DocItemLabel.TABLE):
            continue
        section = " > ".join(ch.meta.headings or [])
        page = _page(ch.meta.doc_items[0]) if ch.meta.doc_items else None
        texts.append(TextBlock(section, page, chunker.contextualize(chunk=ch)))

    abstract = next(
        (t.text for t in texts if "abstract" in t.section.lower()),
        texts[0].text if texts else title,
    )

    # TABLE branch
    tables = [
        TableBlock(t.export_to_markdown(doc=doc), t.caption_text(doc) or "", _page(t))
        for t in doc.tables
    ]

    # FIGURE branch (skip tiny images: logos, icons)
    figures: list[FigureBlock] = []
    for pic in doc.pictures:
        img = pic.get_image(doc)
        if img is None or min(img.size) < settings.min_figure_px:
            continue
        figures.append(FigureBlock(img, pic.caption_text(doc) or "", _page(pic)))

    return ParsedPaper(title, abstract, texts, tables, figures)
