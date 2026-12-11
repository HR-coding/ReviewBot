"""Re-score retrieved chunks against the query with a cross-encoder.

The embedding model compares a query vector with chunk vectors made separately;
a cross-encoder reads the query and one chunk TOGETHER and scores how well the
chunk answers it. Slower (one model pass per pair), so it only re-scores the
vector search's top candidates.

`BgeReranker` is BAAI's bge-reranker-base through sentence-transformers, on the
CPU. Its scores are passed through a sigmoid, so they are 0–1, but they are not
comparable with cosine similarities: the cut-off is its own setting.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

BGE_RERANKER = "BAAI/bge-reranker-base"
BATCH_SIZE = 16


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """One score per passage, in order: higher means more relevant to `query`."""
        ...


class BgeReranker:
    """bge-reranker-base on the CPU, loaded on first use (about 1.1 GB, cached by Hugging Face)."""

    def __init__(self, model_name: str = BGE_RERANKER) -> None:
        self.model_name = model_name
        self._model: CrossEncoder | None = None

    def load(self) -> None:
        self._load()

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        scores = self._load().predict([(query, p) for p in passages], batch_size=BATCH_SIZE)
        return [float(s) for s in scores]

    def _load(self) -> "CrossEncoder":
        if self._model is None:
            from sentence_transformers import CrossEncoder  # slow import (torch): only when needed

            self._model = CrossEncoder(self.model_name, device="cpu")
        return self._model
