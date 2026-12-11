"""Keyword (BM25) vectors for hybrid search.

Dense vectors blur exact words; code and guidelines often share them exactly
(`execute`, `innerHTML`, `except`, `WHERE`, `http.Get`). Each chunk also gets a
SPARSE vector: one entry per distinct token, weighted by BM25's term-frequency
part. Qdrant multiplies in the inverse document frequency itself (the `IDF`
modifier on the sparse vector), so rare words count more without us keeping
corpus statistics.

Tokens are code-aware: lowercase; split on anything that isn't a letter or digit;
identifiers are also split into their parts (`search_by_author` → search, by,
author; `innerHTML` → inner, html) while the whole identifier is kept as well.
The same tokenizer runs on docs and on diffs, so a match means the same word.
"""

import hashlib
import re
from collections import Counter

from qdrant_client import models

# BM25's usual constants: k1 caps how much repeating a word helps, b how much
# long chunks are penalised.
K1 = 1.2
B = 0.75

STOPWORDS = frozenset(
    """
    a an and are as at be by for from has have if in into is it its of on or so that the their then there these this
    to was we were will with you your not no do does can should must may use used using
    self def return none true false import from class let const var func fn
    """.split()
)
MIN_TOKEN_LENGTH = 2

_WORDS = re.compile(r"[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*")
_CAMEL_PARTS = re.compile(r"[A-Z]+(?=[A-Z][a-z0-9])|[A-Z]?[a-z0-9]+|[A-Z]+")


def tokenize(text: str) -> list[str]:
    """Lowercase tokens: each identifier, plus its snake_case and camelCase parts."""
    tokens: list[str] = []
    for word in _WORDS.findall(text):
        parts = [p for piece in word.split("_") for p in _CAMEL_PARTS.findall(piece)]
        candidates = [word] if len(parts) <= 1 else [word, *parts]
        for candidate in candidates:
            token = candidate.lower()
            if len(token) >= MIN_TOKEN_LENGTH and token not in STOPWORDS and not token.isdigit():
                tokens.append(token)
    return tokens


def token_id(token: str) -> int:
    """A stable 32-bit index for a token (Python's hash() changes between runs)."""
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "big")


def document_vector(text: str, *, average_length: float) -> models.SparseVector:
    """BM25 term-frequency weights for a stored chunk."""
    counts = Counter(tokenize(text))
    length = sum(counts.values())
    norm = K1 * (1 - B + B * length / average_length) if average_length > 0 else K1
    return _vector({token: count * (K1 + 1) / (count + norm) for token, count in counts.items()})


def query_vector(text: str) -> models.SparseVector:
    """Each distinct query token once, weight 1: Qdrant's IDF decides how much it matters."""
    return _vector(dict.fromkeys(tokenize(text), 1.0))


def average_length(texts: list[str]) -> float:
    lengths = [len(tokenize(t)) for t in texts]
    return sum(lengths) / len(lengths) if lengths else 0.0


def _vector(weights: dict[str, float]) -> models.SparseVector:
    merged: dict[int, float] = {}
    for token, weight in weights.items():
        index = token_id(token)
        merged[index] = merged.get(index, 0.0) + weight  # two tokens with one id (rare): add up
    indices = sorted(merged)
    return models.SparseVector(indices=indices, values=[merged[i] for i in indices])
