"""Thin Ollama client: chat (LLM/VLM) + batch embeddings."""
import base64
import io
from pathlib import Path

import httpx

from .config import settings

TABLE_PROMPT = """You are indexing the research paper "{title}" for search.
Summarize this table: what is compared, datasets, metrics, and the best results with exact numbers.
Max 120 words, plain text.

Caption: {caption}

{table}"""

FIGURE_PROMPT = """You are indexing the research paper "{title}" for search.
Describe this figure: type (plot/diagram/architecture/etc.), axes or components, what is compared,
the key trend or takeaway, and any readable numbers. Max 120 words, plain text.

Caption: {caption}"""


def _encode_image(path: Path) -> str:
    """PNG -> base64, downscaled to VLM_MAX_SIDE (VLM cost grows with pixels; file on disk keeps full res)."""
    from PIL import Image
    img = Image.open(path).convert("RGB")
    if max(img.size) > settings.vlm_max_side:
        img.thumbnail((settings.vlm_max_side, settings.vlm_max_side))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


class Ollama:
    def __init__(self) -> None:
        self.http = httpx.Client(base_url=settings.ollama_url, timeout=settings.ollama_timeout)

    def chat(self, model: str, prompt: str, image_paths: list[Path] | None = None) -> str:
        msg: dict = {"role": "user", "content": prompt}
        if image_paths:
            msg["images"] = [_encode_image(Path(p)) for p in image_paths]
        r = self.http.post(
            "/api/chat",
            json={"model": model, "messages": [msg], "stream": False, "options": {"temperature": 0, "num_ctx": settings.ollama_num_ctx},
                  "keep_alive": settings.ollama_keep_alive},
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()

    def embed(self, texts: list[str], prefix: str | None = None) -> list[list[float]]:
        """prefix: doc prefix by default; pass settings.embed_query_prefix for queries."""
        prefix = settings.embed_doc_prefix if prefix is None else prefix
        out: list[list[float]] = []
        bs = settings.embed_batch
        for i in range(0, len(texts), bs):
            batch = [prefix + t for t in texts[i : i + bs]]
            r = self.http.post("/api/embed", json={"model": settings.embed_model, "input": batch,
                                                   "keep_alive": settings.ollama_keep_alive})
            r.raise_for_status()
            out.extend(r.json()["embeddings"])
        if out and len(out[0]) != settings.embed_dim:
            raise ValueError(f"Embedding dim {len(out[0])} != EMBED_DIM {settings.embed_dim}")
        return out

    def warmup(self, models: list[str]) -> None:
        """Load models into Ollama memory now (an empty request loads without generating)."""
        for m in models:
            if m == settings.embed_model:
                self.embed(["warmup"], prefix="")
            else:
                self.http.post("/api/generate", json={"model": m, "keep_alive": settings.ollama_keep_alive}
                               ).raise_for_status()

    def close(self) -> None:
        self.http.close()
