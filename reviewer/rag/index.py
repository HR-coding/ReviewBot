"""Store and refresh repo doc chunks in Qdrant.

Layout: ONE collection per embedding model (vectors from different models can't
be compared), named after the model. Every point carries `repo` in its payload,
and every read filters on it: one repo's docs never answer another repo's search.

Each repo has one MARKER point (no vector) saying which default-branch commit
its chunks come from and how many there are. It is written LAST, so:
- no marker        → never indexed, or the first index stopped part way;
- marker count ≠ the chunks actually stored for that sha → treated as not indexed.

A re-index never empties the repo first. Chunk ids depend on the chunk (repo,
path, start line, text), not on the commit, so an unchanged chunk is overwritten
in place with the new sha; afterwards the repo's chunks still tagged with any
OTHER sha are deleted. A search during the rebuild sees old or new chunks, never none.
"""

import asyncio
import hashlib
import logging
import re
import uuid
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass

from qdrant_client import AsyncQdrantClient, models

from reviewer.github import is_valid_repo, is_valid_sha
from reviewer.rag import sparse
from reviewer.rag.chunker import Chunk
from reviewer.rag.embedder import Embedder

logger = logging.getLogger(__name__)

# v2: chunks also carry a BM25 sparse vector, so v1 collections can't be reused.
COLLECTION_PREFIX = "repo_docs_v2"
VECTOR_NAME = "text"
SPARSE_VECTOR_NAME = "bm25"
# Reciprocal rank fusion: score = sum over both rankings of 1 / (RRF_K + rank), ranks from 0.
# 60 is the constant from the original RRF paper; Qdrant's default is 2.
RRF_K = 60
UPSERT_BATCH = 256

KIND_CHUNK = "chunk"
KIND_MARKER = "marker"

# Fixed namespace for uuid5 point ids: the same chunk always gets the same id.
POINT_NAMESPACE = uuid.UUID("99f4412e-b9c0-4b38-9609-96547a152c72")

KEYWORD_FIELDS = ("repo", "kind", "sha")


def collection_name(model_name: str, *, prefix: str = COLLECTION_PREFIX) -> str:
    """`BAAI/bge-small-en-v1.5` → `repo_docs_v2__BAAI-bge-small-en-v1-5`."""
    return f"{prefix}__{re.sub(r'[^A-Za-z0-9_-]+', '-', model_name)}"


def chunk_id(repo: str, chunk: Chunk) -> str:
    digest = hashlib.sha256(chunk.text.encode()).hexdigest()
    return str(uuid.uuid5(POINT_NAMESPACE, f"{KIND_CHUNK}\0{repo}\0{chunk.path}\0{chunk.start_line}\0{digest}"))


def marker_id(repo: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, f"{KIND_MARKER}\0{repo}"))


@dataclass(frozen=True, slots=True)
class DocHit:
    """One stored chunk that matched a search, with its cosine similarity."""

    id: str
    score: float
    path: str
    heading_path: str
    text: str
    start_line: int
    end_line: int


class IndexMismatchError(Exception):
    """The collection exists but was made for vectors of another size."""


class DocIndex:
    def __init__(self, client: AsyncQdrantClient, embedder: Embedder, *, prefix: str = COLLECTION_PREFIX) -> None:
        self._client = client
        self._embedder = embedder
        self.collection = collection_name(embedder.model_name, prefix=prefix)  # another prefix keeps tests apart
        # One rebuild per repo at a time in this process: two rebuilds for different
        # shas would each delete the other's chunks as stale.
        self._locks: dict[str, asyncio.Lock] = {}

    @asynccontextmanager
    async def lock(self, repo: str) -> AsyncGenerator[None, None]:
        """Hold while checking and rebuilding one repo's index."""
        async with self._locks.setdefault(repo, asyncio.Lock()):
            yield

    async def ensure_collection(self) -> None:
        """Create the collection and its payload indexes if missing; refuse one with the wrong vector size."""
        if await self._client.collection_exists(self.collection):
            info = await self._client.get_collection(self.collection)
            vectors = info.config.params.vectors
            params = vectors.get(VECTOR_NAME) if isinstance(vectors, dict) else None
            sparse = info.config.params.sparse_vectors or {}
            if params is None or params.size != self._embedder.dimension or SPARSE_VECTOR_NAME not in sparse:
                raise IndexMismatchError(
                    f"collection {self.collection} needs a {self._embedder.dimension}-dimensional {VECTOR_NAME!r}"
                    f" vector and a {SPARSE_VECTOR_NAME!r} sparse vector"
                )
            return
        await self._client.create_collection(
            self.collection,
            vectors_config={
                VECTOR_NAME: models.VectorParams(size=self._embedder.dimension, distance=models.Distance.COSINE)
            },
            # Qdrant applies the inverse document frequency, per collection, at query time.
            sparse_vectors_config={SPARSE_VECTOR_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        for field in KEYWORD_FIELDS:
            await self._client.create_payload_index(self.collection, field, models.PayloadSchemaType.KEYWORD)

    async def indexed_sha(self, repo: str) -> str | None:
        """The commit `repo`'s chunks come from, or None if the index is missing or incomplete."""
        records = await self._client.retrieve(self.collection, [marker_id(repo)], with_payload=True)
        if not records or not records[0].payload:
            return None
        marker = records[0].payload
        sha, expected = marker.get("sha"), marker.get("chunks")
        if marker.get("model") != self._embedder.model_name or not isinstance(sha, str) or not isinstance(expected, int):
            return None
        stored = await self._client.count(self.collection, count_filter=_chunks_of(repo, sha=sha), exact=True)
        if stored.count != expected:
            logger.warning("Index of %s@%s has %d chunks, marker says %d: rebuilding", repo, sha[:7], stored.count, expected)
            return None
        return sha

    async def index_repo(self, repo: str, sha: str, chunks: Sequence[Chunk]) -> int:
        """Make `chunks` the whole index of `repo` at `sha`. Call under `lock(repo)`. Returns the chunk count."""
        if not is_valid_repo(repo):
            raise ValueError(f"not an owner/name repo: {repo!r}")
        if not is_valid_sha(sha):
            raise ValueError(f"not a full 40-character commit sha: {sha!r}")

        texts = [c.embed_text for c in chunks]
        vectors = await asyncio.to_thread(self._embedder.embed_documents, texts)
        average = sparse.average_length(texts)
        points = [
            models.PointStruct(
                id=chunk_id(repo, chunk),
                vector={VECTOR_NAME: vector, SPARSE_VECTOR_NAME: sparse.document_vector(text, average_length=average)},
                payload=_payload(repo, sha, chunk),
            )
            for chunk, text, vector in zip(chunks, texts, vectors, strict=True)
        ]
        for start in range(0, len(points), UPSERT_BATCH):
            await self._client.upsert(self.collection, points[start : start + UPSERT_BATCH], wait=True)

        stale = models.Filter(
            must=[_match("repo", repo), _match("kind", KIND_CHUNK)],
            must_not=[_match("sha", sha)],
        )
        await self._client.delete(self.collection, points_selector=models.FilterSelector(filter=stale), wait=True)

        marker = {"kind": KIND_MARKER, "repo": repo, "sha": sha, "model": self._embedder.model_name, "chunks": len(points)}
        await self._client.upsert(
            self.collection, [models.PointStruct(id=marker_id(repo), vector={}, payload=marker)], wait=True
        )
        logger.info("Indexed %s@%s: %d chunks", repo, sha[:7], len(points))
        return len(points)


    async def search(
        self,
        repo: str,
        queries: Sequence[str],
        *,
        limit: int,
        score_threshold: float | None,
        query_prefix: str = "",
        hybrid: bool = False,
        keyword_queries: Sequence[str] | None = None,
    ) -> list[list[DocHit]]:
        """For each query, `repo`'s best chunks (at most `limit`), scoring at least `score_threshold` if given.

        Dense: cosine similarity of `query_prefix + query`. Hybrid: the dense and
        the keyword (BM25) rankings, `limit` candidates each, fused with RRF; the
        score is then the fused score (a different scale from cosine). The prefix
        is for the embedding model only: the keyword side reads the bare query,
        or `keyword_queries` (one per query) when given.
        """
        if not queries:
            return []
        vectors = await asyncio.to_thread(lambda: [self._embedder.embed_query(query_prefix + q) for q in queries])
        only_this_repo = models.Filter(must=[_match("repo", repo), _match("kind", KIND_CHUNK)])
        if hybrid:
            keyword_texts = list(queries if keyword_queries is None else keyword_queries)
            if len(keyword_texts) != len(queries):
                raise ValueError("keyword_queries needs one text per query")
            requests = [
                models.QueryRequest(
                    prefetch=[
                        models.Prefetch(query=vector, using=VECTOR_NAME, filter=only_this_repo, limit=limit),
                        models.Prefetch(
                            query=sparse.query_vector(query), using=SPARSE_VECTOR_NAME, filter=only_this_repo, limit=limit
                        ),
                    ],
                    query=models.RrfQuery(rrf=models.Rrf(k=RRF_K)),
                    limit=limit,
                    score_threshold=score_threshold,
                    with_payload=True,
                )
                for query, vector in zip(keyword_texts, vectors, strict=True)
            ]
        else:
            requests = [
                models.QueryRequest(
                    query=vector,
                    using=VECTOR_NAME,
                    filter=only_this_repo,
                    limit=limit,
                    score_threshold=score_threshold,
                    with_payload=True,
                )
                for vector in vectors
            ]
        responses = await self._client.query_batch_points(self.collection, requests=requests)
        return [[_hit(point) for point in response.points if point.payload] for response in responses]


def _hit(point: models.ScoredPoint) -> DocHit:
    payload = point.payload or {}
    return DocHit(
        id=str(point.id),
        score=point.score,
        path=payload["path"],
        heading_path=payload["heading_path"],
        text=payload["text"],
        start_line=payload["start_line"],
        end_line=payload["end_line"],
    )


def _payload(repo: str, sha: str, chunk: Chunk) -> dict:
    return {
        "kind": KIND_CHUNK,
        "repo": repo,
        "sha": sha,
        "path": chunk.path,
        "headings": list(chunk.headings),
        "heading_path": chunk.heading_path,
        "text": chunk.text,
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
    }


def _match(key: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def _chunks_of(repo: str, *, sha: str) -> models.Filter:
    return models.Filter(must=[_match("repo", repo), _match("kind", KIND_CHUNK), _match("sha", sha)])
