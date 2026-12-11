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


class KeywordEmbedder:
    """Vectors from topic keywords, so texts on the same topic really score higher.

    One dimension per topic (the count of its keywords) plus a small constant one
    (no zero vectors). Two SQL texts point the same way; SQL and logging texts
    are nearly orthogonal; a text with no keywords is close to nothing.
    """

    TOPICS = (
        ("sql", "select", "execute", "query"),
        ("log",),  # also counts "logger", "logging"
        ("test", "assert"),  # also counts "pytest"
    )

    def __init__(self, model_name: str = "keyword-model") -> None:
        self.model_name = model_name
        self.dimension = len(self.TOPICS) + 1
        self.queries: list[str] = []

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        lower = text.lower()
        raw = [float(sum(lower.count(k) for k in topic)) for topic in self.TOPICS] + [0.1]
        norm = math.sqrt(sum(x * x for x in raw))
        return [x / norm for x in raw]
