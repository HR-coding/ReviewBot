"""Turn text into vectors for the retrieval index.

`Embedder` is the interface the index and retrieval code use, so tests can pass
a fake one and never load a model. `BgeEmbedder` is the real one: BAAI's
bge-small-en-v1.5 through sentence-transformers, on the CPU.

Vectors are normalised to length 1, so cosine similarity and dot product give
the same ranking. The model reads at most 512 tokens of each text and drops the
rest without warning; the chunker keeps chunks under that.

Embedding is CPU-bound and blocking: async callers run it in a thread.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

BGE_SMALL = "BAAI/bge-small-en-v1.5"
BGE_SMALL_DIMENSION = 384
BATCH_SIZE = 32


class Embedder(Protocol):
    @property
    def model_name(self) -> str:
        """Identifies the vector space: vectors from different models can't be compared."""
        ...

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in order."""
        ...

    def embed_query(self, text: str) -> list[float]: ...


class BgeEmbedder:
    """bge-small-en-v1.5 on the CPU. The model is loaded on first use (about 130 MB, cached by Hugging Face)."""

    def __init__(self, model_name: str = BGE_SMALL, *, dimension: int = BGE_SMALL_DIMENSION, query_prefix: str = "") -> None:
        self._model_name = model_name
        self._dimension = dimension
        # bge v1.5 suggests an instruction before SHORT queries; whether our diff-based
        # queries need it is for the retrieval eval to decide, so it's off by default.
        self._query_prefix = query_prefix
        self._model: SentenceTransformer | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._load().encode(list(texts), batch_size=BATCH_SIZE, normalize_embeddings=True)
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._load().encode(self._query_prefix + text, normalize_embeddings=True).tolist()

    def load(self) -> None:
        """Load the model now (a server does this at startup, so no review waits for it)."""
        self._load()

    def _load(self) -> "SentenceTransformer":
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # slow import (torch): only when needed

            model = SentenceTransformer(self._model_name, device="cpu")
            actual = model.get_embedding_dimension()
            if actual != self._dimension:
                raise ValueError(f"{self._model_name} makes {actual}-dimensional vectors, expected {self._dimension}")
            self._model = model
        return self._model
