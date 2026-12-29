"""Settings (env vars) + data models."""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


def _load_dotenv(path: Path = Path(__file__).resolve().parent.parent / ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines). Real env vars take priority."""
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"\''))


_load_dotenv()


@dataclass(frozen=True)
class Settings:
    data_root: Path = Path(os.getenv("DATA_ROOT", "./ai_papers"))
    artifacts_dir: Path = Path(os.getenv("ARTIFACTS_DIR", "./data/figures"))

    pg_dsn: str = os.getenv("PG_DSN", "postgresql://postgres:postgres@localhost:5433/rag")  # Docker Postgres on 5433
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    cache_index: str = os.getenv("CACHE_INDEX", "idx:semcache")

    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    ollama_timeout: float = float(os.getenv("OLLAMA_TIMEOUT", "600"))  # CPU generation is slow
    ollama_keep_alive: str = os.getenv("OLLAMA_KEEP_ALIVE", "30m")     # keep models loaded in Ollama
    ollama_num_ctx: int = int(os.getenv("OLLAMA_NUM_CTX", "8192"))     # answer prompt (5 sources + tables) ~5-6k tokens
    parallel_search: bool = os.getenv("PARALLEL_SEARCH", "true").lower() == "true"  # BM25 || vector
    embed_model: str = os.getenv("EMBED_MODEL", "nomic-embed-text")
    embed_dim: int = int(os.getenv("EMBED_DIM", "768"))
    embed_doc_prefix: str = os.getenv("EMBED_DOC_PREFIX", "search_document: ")  # nomic needs this
    embed_query_prefix: str = os.getenv("EMBED_QUERY_PREFIX", "search_query: ")
    embed_batch: int = int(os.getenv("EMBED_BATCH", "32"))
    llm_model: str = os.getenv("LLM_MODEL", "qwen2.5:7b")
    vlm_model: str = os.getenv("VLM_MODEL", "qwen2.5vl:7b")

    # chunking: tokenizer should match the embedding model
    chunk_tokenizer: str = os.getenv("CHUNK_TOKENIZER", "nomic-ai/nomic-embed-text-v1.5")
    chunk_max_tokens: int = int(os.getenv("CHUNK_MAX_TOKENS", "512"))

    # arXiv PDFs are born-digital (text layer exists) -> OCR is slow + useless. Enable for scans.
    docling_ocr: bool = os.getenv("DOCLING_OCR", "false").lower() == "true"

    # query layer
    retrieve_fetch: int = int(os.getenv("RETRIEVE_FETCH", "50"))          # per method, before RRF
    rerank_candidates: int = int(os.getenv("RERANK_CANDIDATES", "20"))    # RRF output -> reranker
    context_k: int = int(os.getenv("CONTEXT_K", "5"))                     # chunks sent to the LLM
    min_answer_conf: float = float(os.getenv("MIN_ANSWER_CONF", "0.3"))  # top rerank score below -> instant "don't know" (eval: answerable >= 0.397)
    max_linked: int = int(os.getenv("MAX_LINKED", "2"))                   # extra tables/figs via mentions
    max_per_paper: int = int(os.getenv("MAX_PER_PAPER", "0"))             # cap chunks/paper in top-k (0=off)
    reranker_model: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
    rerank_enabled: bool = os.getenv("RERANK_ENABLED", "true").lower() == "true"
    reranker_device: str = os.getenv("RERANKER_DEVICE", "GPU")  # GPU|CPU (OpenVINO) or torch
    max_images: int = int(os.getenv("MAX_IMAGES", "2"))                   # figures sent to VLM
    vlm_max_side: int = int(os.getenv("VLM_MAX_SIDE", "768"))             # downscale images sent to VLM
    max_source_chars: int = int(os.getenv("MAX_SOURCE_CHARS", "3000"))

    min_figure_px: int = int(os.getenv("MIN_FIGURE_PX", "150"))  # skip logos/icons
    max_table_chars: int = int(os.getenv("MAX_TABLE_CHARS", "6000"))
    max_attempts: int = int(os.getenv("MAX_ATTEMPTS", "3"))
    invalidate_threshold: float = float(os.getenv("INVALIDATE_THRESHOLD", "0.75"))

    # semantic cache
    cache_enabled: bool = os.getenv("CACHE_ENABLED", "true").lower() == "true"
    cache_ttl_s: int = int(os.getenv("CACHE_TTL_S", str(7 * 24 * 3600)))
    cache_hit_high: float = float(os.getenv("CACHE_HIT_HIGH", "0.95"))      # cosine: hit on its own
    cache_hit_low: float = float(os.getenv("CACHE_HIT_LOW", "0.88"))        # cosine: hit if overlap ok
    cache_min_overlap: float = float(os.getenv("CACHE_MIN_OVERLAP", "0.6")) # lexical overlap (0-1)
    cache_store_min_conf: float = float(os.getenv("CACHE_STORE_MIN_CONF", "0.5"))  # rerank score
    cache_candidates: int = int(os.getenv("CACHE_CANDIDATES", "5"))
    cache_verify: bool = os.getenv("CACHE_VERIFY", "true").lower() == "true"  # LLM yes/no on L2 hits
    cache_verify_model: str = os.getenv("CACHE_VERIFY_MODEL", "")           # "" -> LLM_MODEL
    prompt_version: str = os.getenv("PROMPT_VERSION", "v1")  # bump when prompts change -> new cache scope


settings = Settings()


@dataclass(frozen=True)
class PaperFile:
    path: Path
    category: str          # from subfolder, e.g. "Computer_Vision"
    paper_id: str          # "arxiv:1706.03762" or "file:<slug>"
    arxiv_id: Optional[str]
    version: Optional[str]
    file_hash: str


@dataclass
class Chunk:
    chunk_id: str
    paper_id: str
    type: str              # text | table | figure
    category: str
    section: Optional[str]
    page: Optional[int]
    content: str           # what gets embedded + BM25 indexed
    raw_ref: Optional[str] = None   # table markdown / figure png path
    caption: Optional[str] = None
    label: Optional[str] = None     # "Table 2" / "Figure 3"
    mentions: list[str] = field(default_factory=list)  # refs found in text chunks
