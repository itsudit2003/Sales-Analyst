"""RAG ingestion and search: PDFs -> chunks -> embeddings -> Chroma -> nearest chunks."""
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import chromadb
from pypdf import PdfReader

from src.config import ROOT, settings
from src.logger import get_logger

log = get_logger(__name__)
DOCS_DIR = ROOT / "data" / "docs"
CHROMA_DIR = ROOT / "data" / "chroma"
COLLECTION = "policies"

Embedder = Callable[[list[str]], list[list[float]]]


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str  # file name, used in citations
    page: int
    score: float = 0.0  # similarity 0..1, higher is closer


def local_embedder(model_name: str) -> Embedder:
    """Local model, free, no API. Downloads about 90 MB on first use."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    return lambda texts: model.encode(texts, normalize_embeddings=True).tolist()


def api_embedder(base_url: str, api_key: str, model_name: str, http_client=None) -> Embedder:
    """Any OpenAI-compatible /embeddings endpoint, such as the company model."""
    from openai import OpenAI
    client = OpenAI(base_url=base_url, api_key=api_key, http_client=http_client)

    def embed(texts: list[str]) -> list[list[float]]:
        vectors = []
        for i in range(0, len(texts), 64):  # batches keep each request small
            response = client.embeddings.create(model=model_name, input=texts[i:i + 64])
            vectors += [item.embedding for item in response.data]
        return vectors

    return embed


def embedder_from_settings() -> Embedder:
    if settings.embed_provider == "api":
        return api_embedder(settings.embed_base_url, settings.embed_api_key, settings.embed_model)
    return local_embedder(settings.embed_model or "all-MiniLM-L6-v2")


def chunk_text(text: str, max_chars: int = 500, overlap_sentences: int = 1) -> list[str]:
    """Pack whole sentences into chunks of about max_chars; repeat the last sentence(s) in the next chunk."""
    sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    chunks, current = [], []
    for sentence in sentences:
        if current and len(" ".join(current + [sentence])) > max_chars:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[Chunk]:
    chunks = []
    for pdf in sorted(docs_dir.glob("*.pdf")):
        for number, page in enumerate(PdfReader(pdf).pages, start=1):
            chunks += [Chunk(t, pdf.name, number) for t in chunk_text(page.extract_text() or "")]
    return chunks


class PolicyIndex:
    def __init__(self, embedder: Embedder | None = None, path: Path | str = CHROMA_DIR,
                 model_name: str | None = None):
        self._embedder = embedder
        self.model_name = model_name or settings.embed_model
        self._db = chromadb.PersistentClient(path=str(path))

    @property
    def embed(self) -> Embedder:
        if self._embedder is None:
            self._embedder = embedder_from_settings()
        return self._embedder

    def ingest(self, docs_dir: Path = DOCS_DIR) -> int:
        """Rebuild the index from scratch, so running it twice never duplicates chunks."""
        chunks = load_chunks(docs_dir)
        if not chunks:
            raise FileNotFoundError(f"No PDF text found in {docs_dir}")
        try:
            self._db.delete_collection(COLLECTION)
        except Exception:
            pass  # first run: nothing to delete
        col = self._db.create_collection(COLLECTION, metadata={"hnsw:space": "cosine", "embed_model": self.model_name})
        col.add(
            ids=[f"{c.source}-p{c.page}-{i}" for i, c in enumerate(chunks)],
            documents=[c.text for c in chunks],
            embeddings=self.embed([c.text for c in chunks]),
            metadatas=[{"source": c.source, "page": c.page} for c in chunks],
        )
        log.info("Ingested %d chunks from %s", len(chunks), docs_dir)
        return len(chunks)

    def search(self, question: str, k: int = 4) -> list[Chunk]:
        col = self._db.get_collection(COLLECTION)
        built_with = (col.metadata or {}).get("embed_model")
        if built_with != self.model_name:  # vectors from different models cannot be compared
            raise RuntimeError(f"Index was built with '{built_with}' but '{self.model_name}' is configured; run ingest again")
        r = col.query(query_embeddings=self.embed([question]), n_results=k)
        return [Chunk(doc, meta["source"], meta["page"], round(1 - dist, 3))
                for doc, meta, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]
