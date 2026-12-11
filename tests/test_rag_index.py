"""Tests for storing repo doc chunks in Qdrant (in-memory mode: no server)."""

from collections.abc import AsyncGenerator

import pytest
from qdrant_client import AsyncQdrantClient, models

from reviewer.rag.chunker import Chunk
from reviewer.rag import sparse
from reviewer.rag.index import (
    SPARSE_VECTOR_NAME,
    VECTOR_NAME,
    DocIndex,
    IndexMismatchError,
    chunk_id,
    collection_name,
    marker_id,
)
from tests.rag_helpers import FakeEmbedder

# In-memory Qdrant ignores payload indexes and says so on every create_payload_index.
pytestmark = [pytest.mark.anyio, pytest.mark.filterwarnings("ignore:Payload indexes have no effect")]

REPO = "octo-org/sample-repo"
OTHER_REPO = "octo-org/other-repo"
SHA_1 = "1f0e9d8c7b6a5f4e3d2c1b0a9f8e7d6c5b4a3f2e"
SHA_2 = "2a1b0c9d8e7f6a5b4c3d2e1f0a9b8c7d6e5f4a3b"


def chunk(path: str = "docs/a.md", text: str = "## A\n\nText.", start_line: int = 1) -> Chunk:
    return Chunk(path=path, headings=("A",), text=text, start_line=start_line, end_line=start_line + 2)


@pytest.fixture
async def client() -> AsyncGenerator[AsyncQdrantClient, None]:
    qdrant = AsyncQdrantClient(":memory:")
    yield qdrant
    await qdrant.close()


@pytest.fixture
async def index(client: AsyncQdrantClient) -> DocIndex:
    doc_index = DocIndex(client, FakeEmbedder())
    await doc_index.ensure_collection()
    return doc_index


async def stored_chunks(client: AsyncQdrantClient, index: DocIndex, repo: str = REPO) -> dict[str, dict]:
    """Chunk points of `repo`, keyed by text."""
    points, _ = await client.scroll(
        index.collection,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(key="repo", match=models.MatchValue(value=repo)),
                models.FieldCondition(key="kind", match=models.MatchValue(value="chunk")),
            ]
        ),
        limit=1000,
        with_payload=True,
    )
    return {p.payload["text"]: {"id": p.id, **p.payload} for p in points if p.payload}


class TestNames:
    def test_collection_name_is_safe_and_names_the_model(self) -> None:
        assert collection_name("BAAI/bge-small-en-v1.5") == "repo_docs_v2__BAAI-bge-small-en-v1-5"

    def test_chunk_id_ignores_the_commit_but_not_the_chunk(self) -> None:
        base = chunk_id(REPO, chunk())
        assert chunk_id(REPO, chunk()) == base
        assert chunk_id(REPO, chunk(text="other")) != base
        assert chunk_id(REPO, chunk(path="docs/b.md")) != base
        assert chunk_id(REPO, chunk(start_line=5)) != base
        assert chunk_id(OTHER_REPO, chunk()) != base

    def test_marker_ids_differ_per_repo_and_from_chunks(self) -> None:
        assert marker_id(REPO) != marker_id(OTHER_REPO)
        assert marker_id(REPO) != chunk_id(REPO, chunk())


class TestCollection:
    async def test_ensure_collection_is_idempotent(self, client: AsyncQdrantClient, index: DocIndex) -> None:
        await index.ensure_collection()
        assert await client.collection_exists(index.collection)

    async def test_a_collection_with_another_vector_size_is_refused(self, client: AsyncQdrantClient) -> None:
        await client.create_collection(
            collection_name("fake-model"),
            vectors_config={VECTOR_NAME: models.VectorParams(size=3, distance=models.Distance.COSINE)},
        )
        with pytest.raises(IndexMismatchError):
            await DocIndex(client, FakeEmbedder()).ensure_collection()

    async def test_a_collection_without_the_keyword_vector_is_refused(self, client: AsyncQdrantClient) -> None:
        await client.create_collection(
            collection_name("fake-model"),
            vectors_config={VECTOR_NAME: models.VectorParams(size=8, distance=models.Distance.COSINE)},
        )
        with pytest.raises(IndexMismatchError, match="bm25"):
            await DocIndex(client, FakeEmbedder()).ensure_collection()

    async def test_each_model_gets_its_own_collection(self, client: AsyncQdrantClient) -> None:
        a = DocIndex(client, FakeEmbedder("model-a"))
        b = DocIndex(client, FakeEmbedder("model-b", dimension=4))
        assert a.collection != b.collection


class TestIndexRepo:
    async def test_not_indexed_yet(self, index: DocIndex) -> None:
        assert await index.indexed_sha(REPO) is None

    async def test_index_then_read_back(self, client: AsyncQdrantClient, index: DocIndex) -> None:
        chunks = [chunk(text="one"), chunk(text="two", start_line=10)]
        assert await index.index_repo(REPO, SHA_1, chunks) == 2

        assert await index.indexed_sha(REPO) == SHA_1
        stored = await stored_chunks(client, index)
        assert set(stored) == {"one", "two"}
        assert stored["two"]["sha"] == SHA_1
        assert stored["two"]["path"] == "docs/a.md"
        assert stored["two"]["heading_path"] == "docs/a.md > A"
        assert (stored["two"]["start_line"], stored["two"]["end_line"]) == (10, 12)

    async def test_each_chunk_also_gets_a_keyword_vector_of_its_embed_text(
        self, client: AsyncQdrantClient, index: DocIndex
    ) -> None:
        stored = chunk(text="## Logging\n\nCall logger.error once.")
        await index.index_repo(REPO, SHA_1, [stored])
        (point,) = await client.retrieve(index.collection, [chunk_id(REPO, stored)], with_vectors=True)
        assert isinstance(point.vector, dict)
        vector = point.vector[SPARSE_VECTOR_NAME]
        assert isinstance(vector, models.SparseVector)
        expected = {sparse.token_id(t) for t in sparse.tokenize(stored.embed_text)}
        assert set(vector.indices) == expected

    async def test_embeds_the_embed_text(self, client: AsyncQdrantClient) -> None:
        embedder = FakeEmbedder()
        index = DocIndex(client, embedder)
        await index.ensure_collection()
        await index.index_repo(REPO, SHA_1, [chunk(text="body")])
        assert embedder.documents_embedded == ["docs/a.md > A\n\nbody"]

    async def test_reindex_keeps_unchanged_replaces_changed_and_drops_removed(
        self, client: AsyncQdrantClient, index: DocIndex
    ) -> None:
        await index.index_repo(REPO, SHA_1, [chunk(text="same"), chunk(text="old", start_line=5), chunk(text="gone", start_line=9)])
        before = await stored_chunks(client, index)

        await index.index_repo(REPO, SHA_2, [chunk(text="same"), chunk(text="new", start_line=5)])

        after = await stored_chunks(client, index)
        assert set(after) == {"same", "new"}
        assert after["same"]["id"] == before["same"]["id"]  # overwritten in place, not deleted and re-added
        assert {c["sha"] for c in after.values()} == {SHA_2}
        assert await index.indexed_sha(REPO) == SHA_2

    async def test_reindexing_one_repo_leaves_other_repos_alone(self, client: AsyncQdrantClient, index: DocIndex) -> None:
        await index.index_repo(OTHER_REPO, SHA_1, [chunk(text="theirs")])
        await index.index_repo(REPO, SHA_1, [chunk(text="ours")])
        await index.index_repo(REPO, SHA_2, [chunk(text="ours, changed")])

        assert set(await stored_chunks(client, index, OTHER_REPO)) == {"theirs"}
        assert await index.indexed_sha(OTHER_REPO) == SHA_1

    async def test_a_repo_with_no_docs_is_indexed_as_empty(self, client: AsyncQdrantClient, index: DocIndex) -> None:
        await index.index_repo(REPO, SHA_1, [chunk(text="one")])
        assert await index.index_repo(REPO, SHA_2, []) == 0
        assert await stored_chunks(client, index) == {}
        assert await index.indexed_sha(REPO) == SHA_2

    @pytest.mark.parametrize(("repo", "sha"), [("../etc", SHA_1), (REPO, "main"), (REPO, SHA_1[:7])])
    async def test_bad_repo_or_sha_writes_nothing(self, client: AsyncQdrantClient, index: DocIndex, repo: str, sha: str) -> None:
        with pytest.raises(ValueError):
            await index.index_repo(repo, sha, [chunk()])
        assert (await client.count(index.collection)).count == 0

    async def test_the_marker_is_never_a_search_result(self, client: AsyncQdrantClient, index: DocIndex) -> None:
        await index.index_repo(REPO, SHA_1, [chunk(text="one")])
        result = await client.query_points(index.collection, query=FakeEmbedder().embed_query("x"), using=VECTOR_NAME, limit=10)
        assert [p.payload["kind"] for p in result.points if p.payload] == ["chunk"]


class TestIncompleteIndex:
    """A marker that doesn't match the stored chunks means the index can't be trusted."""

    async def test_missing_chunks_mean_not_indexed(self, client: AsyncQdrantClient, index: DocIndex) -> None:
        await index.index_repo(REPO, SHA_1, [chunk(text="one"), chunk(text="two", start_line=5)])
        await client.delete(index.collection, points_selector=models.PointIdsList(points=[chunk_id(REPO, chunk(text="one"))]))
        assert await index.indexed_sha(REPO) is None

    async def test_chunks_without_a_marker_mean_not_indexed(self, client: AsyncQdrantClient, index: DocIndex) -> None:
        await index.index_repo(REPO, SHA_1, [chunk(text="one")])
        await client.delete(index.collection, points_selector=models.PointIdsList(points=[marker_id(REPO)]))
        assert await index.indexed_sha(REPO) is None

    async def test_a_marker_from_another_model_means_not_indexed(self, client: AsyncQdrantClient, index: DocIndex) -> None:
        await index.index_repo(REPO, SHA_1, [chunk(text="one")])
        await client.set_payload(index.collection, payload={"model": "other-model"}, points=[marker_id(REPO)])
        assert await index.indexed_sha(REPO) is None
