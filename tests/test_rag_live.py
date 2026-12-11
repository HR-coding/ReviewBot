"""Live tests for the docs index: the real embedding model, a real Qdrant server, real GitHub.

Marked `docker` (deselected by default). Needs the Qdrant container:
    docker run -d --name pr-reviewer-qdrant -p 127.0.0.1:6333:6333 \\
        -v pr-reviewer-qdrant:/qdrant/storage qdrant/qdrant:v1.20.3
Writes only to a separate `test_repo_docs` collection, deleted afterwards.
"""

from collections.abc import AsyncGenerator

import httpx
import pytest
from qdrant_client import AsyncQdrantClient

from reviewer.config import settings
from reviewer.diff.parser import parse_diff
from reviewer.github import GitHubClient
from reviewer.rag.chunker import chunk_markdown
from reviewer.rag.embedder import BgeEmbedder
from reviewer.rag.index import VECTOR_NAME, DocIndex
from reviewer.rag.refresh import ensure_indexed
from reviewer.rag.retrieve import RetrievalSettings, find_docs
from tests.sandbox_helpers import E2E_REPO, e2e_target, real_github_token


def qdrant_ready() -> bool:
    try:
        return httpx.get(f"{settings.qdrant_url}/readyz", timeout=2).is_success
    except httpx.HTTPError:
        return False


pytestmark = [
    pytest.mark.docker,
    pytest.mark.anyio,
    pytest.mark.skipif(not qdrant_ready(), reason=f"needs Qdrant at {settings.qdrant_url}"),
]

TEST_PREFIX = "test_repo_docs"
REPO = "octo-org/sample-repo"
SHA = "1f0e9d8c7b6a5f4e3d2c1b0a9f8e7d6c5b4a3f2e"

DOCS = {
    "docs/security.md": """# Security

## SQL queries

Never build SQL with f-strings or string concatenation. Pass values as query
parameters, e.g. `cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))`.
""",
    "docs/logging.md": """# Logging

## Log levels

Use logger.info for normal events and logger.error with exc_info for failures.
Never log tokens or passwords.
""",
    "CONTRIBUTING.md": """# Contributing

## Tests

Every change needs a pytest test. Run `uv run pytest` before opening a pull request.
""",
}


@pytest.fixture(scope="module")
def embedder() -> BgeEmbedder:
    return BgeEmbedder()


@pytest.fixture
async def index(embedder: BgeEmbedder) -> AsyncGenerator[DocIndex, None]:
    client = AsyncQdrantClient(url=settings.qdrant_url)
    doc_index = DocIndex(client, embedder, prefix=TEST_PREFIX)
    await client.delete_collection(doc_index.collection)
    await doc_index.ensure_collection()
    yield doc_index
    await client.delete_collection(doc_index.collection)
    await client.close()


async def test_sql_code_finds_the_sql_section_first(index: DocIndex, embedder: BgeEmbedder) -> None:
    chunks = [c for path, text in DOCS.items() for c in chunk_markdown(path, text)]
    await index.index_repo(REPO, SHA, chunks)
    assert await index.indexed_sha(REPO) == SHA

    query = embedder.embed_query('rows = db.execute(f"SELECT * FROM scores WHERE user = {name}")')
    result = await index._client.query_points(index.collection, query=query, using=VECTOR_NAME, limit=3, with_payload=True)  # pyright: ignore[reportPrivateUsage]
    ranked = [p.payload["heading_path"] for p in result.points if p.payload]
    assert ranked[0] == "docs/security.md > Security > SQL queries"


SQL_ONLY_DIFF = """diff --git a/app/db.py b/app/db.py
--- a/app/db.py
+++ b/app/db.py
@@ -1,1 +1,5 @@
 import sqlite3
+def get_scores(conn, name):
+    cur = conn.cursor()
+    cur.execute(f"SELECT score FROM scores WHERE user = '{name}'")
+    return cur.fetchall()
"""


async def test_an_sql_only_diff_ranks_the_sql_section_first(index: DocIndex) -> None:
    chunks = [c for path, text in DOCS.items() for c in chunk_markdown(path, text)]
    await index.index_repo(REPO, SHA, chunks)
    found = await find_docs(index, REPO, parse_diff(SQL_ONLY_DIFF))
    assert found[0].heading_path == "docs/security.md > Security > SQL queries"


async def test_the_cosine_threshold_keeps_only_the_sql_section(index: DocIndex) -> None:
    chunks = [c for path, text in DOCS.items() for c in chunk_markdown(path, text)]
    await index.index_repo(REPO, SHA, chunks)
    found = await find_docs(index, REPO, parse_diff(SQL_ONLY_DIFF), limits=RetrievalSettings(hybrid=False))
    assert [h.heading_path for h in found] == ["docs/security.md > Security > SQL queries"]


@pytest.mark.skipif(real_github_token() is None or e2e_target() is None, reason="needs GITHUB_TOKEN and E2E_REPO in .env")
async def test_indexes_the_real_default_branch(index: DocIndex) -> None:
    token = real_github_token()
    assert token is not None
    async with GitHubClient(token) as gh:
        head = await ensure_indexed(E2E_REPO, gh=gh, index=index)
        assert await index.indexed_sha(E2E_REPO) == head
        assert await ensure_indexed(E2E_REPO, gh=gh, index=index) == head  # second call: nothing to rebuild
