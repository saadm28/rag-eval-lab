"""Dense retrieval with local embedding models, plus an on-disk embedding cache."""

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from rag_eval_lab.chunk.base import Chunk
from rag_eval_lab.retrieve.base import Ranking, top_k


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_queries(self, texts: list[str]) -> np.ndarray: ...


@dataclass(frozen=True)
class EmbedderSpec:
    model_id: str
    revision: str  # pinned commit, so results are reproducible
    query_prompt_name: str | None = None  # named prompt defined by the model
    query_prefix: str = ""  # literal instruction for models without named prompts
    max_seq_length: int = 1024  # longer chunks are truncated (reported in limitations)


EMBEDDERS = {
    "qwen3-0.6b": EmbedderSpec(
        "Qwen/Qwen3-Embedding-0.6B",
        "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        query_prompt_name="query",
    ),
    # BGE-M3's main branch only ships pickle weights (pytorch_model.bin). We pin the
    # commit of Hugging Face's official safetensors conversion (refs/pr/130, opened by
    # SFconvertbot), so the weights load from safetensors at a known version.
    "bge-m3": EmbedderSpec("BAAI/bge-m3", "9a0624b896d81da7492a910ffa53731274b6cf3d"),
    "bge-small": EmbedderSpec(
        "BAAI/bge-small-en-v1.5",
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        query_prefix="Represent this sentence for searching relevant passages: ",
        max_seq_length=512,
    ),
}


def best_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


class SentenceTransformerEmbedder:
    def __init__(self, name: str, batch_size: int = 16):
        self.name = name
        self.spec = EMBEDDERS[name]
        self.batch_size = batch_size
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self.spec.model_id, revision=self.spec.revision, device=best_device()
            )
            self._model.max_seq_length = self.spec.max_seq_length
        return self._model

    def _encode(self, texts: list[str], **kwargs) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 1000,
            **kwargs,
        ).astype(np.float32)
        # Normalise in float32: some models run in half precision on Apple GPUs, and
        # normalising there leaves norms ~1e-3 off, so dot products aren't exact cosines.
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True).clip(min=1e-12)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        if self.spec.query_prompt_name:
            return self._encode(texts, prompt_name=self.spec.query_prompt_name)
        return self._encode([self.spec.query_prefix + t for t in texts])


class CachedEmbedder:
    """Caches document embeddings on disk, keyed by model, version and the exact texts.

    Queries are never cached, so measured query latency is always real. The time
    spent computing document embeddings is stored next to the vectors, so a cached
    run still reports the true indexing cost in `doc_embed_seconds`.
    """

    def __init__(self, inner: Embedder, cache_dir: Path, version: str = ""):
        self.inner = inner
        self.name = inner.name
        self.cache_dir = cache_dir
        self.version = version
        self.doc_embed_seconds = 0.0

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        h = hashlib.sha256(f"{self.name}\0{self.version}\0docs".encode())
        for t in texts:
            h.update(t.encode())
            h.update(b"\0")
        path = self.cache_dir / self.name / f"docs-{h.hexdigest()[:20]}.npy"
        timing = path.with_suffix(".seconds")
        if path.exists() and timing.exists():
            self.doc_embed_seconds = float(timing.read_text())
            return np.load(path)
        start = time.perf_counter()
        vecs = self.inner.embed_documents(texts)
        self.doc_embed_seconds = time.perf_counter() - start
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vecs)
        timing.write_text(f"{self.doc_embed_seconds:.3f}")
        return vecs

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self.inner.embed_queries(texts)


class DenseRetriever:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.name = f"dense:{embedder.name}"
        self._vectors: np.ndarray | None = None

    def index(self, chunks: list[Chunk]) -> None:
        self._vectors = self.embedder.embed_documents([c.text for c in chunks])

    def search(self, queries: list[str], k: int) -> list[Ranking]:
        assert self._vectors is not None, "call index() first"
        scores = self.embedder.embed_queries(queries) @ self._vectors.T  # cosine: unit vectors
        return [top_k(row, k) for row in scores]
