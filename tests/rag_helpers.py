"""Shared test doubles for the retrieval index."""

import hashlib
import math
from collections.abc import Sequence

FAKE_DIMENSION = 8


class FakeEmbedder:
    """Deterministic vectors from a hash of the text: no model, instant, same text → same vector."""

    def __init__(self, model_name: str = "fake-model", dimension: int = FAKE_DIMENSION) -> None:
        self.model_name = model_name
        self.dimension = dimension
        self.documents_embedded: list[str] = []

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.documents_embedded.extend(texts)
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        raw = [b - 127.5 for b in digest[: self.dimension]]
        norm = math.sqrt(sum(x * x for x in raw))
        return [x / norm for x in raw]
