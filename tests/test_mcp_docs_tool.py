"""The find_repo_docs tool: index the default branch's docs, retrieve, and never fail a review."""

import io
import logging
import tarfile
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from qdrant_client import AsyncQdrantClient

from mcp import Client
from reviewer.agent.mcp_host import ReviewServer
from reviewer.github import GitHubClient
from reviewer.mcp_server.server import create_server
from reviewer.rag.index import DocIndex
from reviewer.rag.models import RepoDocs
from tests.rag_helpers import KeywordEmbedder

pytestmark = [pytest.mark.anyio, pytest.mark.filterwarnings("ignore:Payload indexes have no effect")]

REPO = "octo-org/sample-repo"
HEAD = "1f0e9d8c7b6a5f4e3d2c1b0a9f8e7d6c5b4a3f2e"
SQL_DIFF = (
    "diff --git a/app/db.py b/app/db.py\n--- a/app/db.py\n+++ b/app/db.py\n@@ -1,1 +1,2 @@\n import sqlite3\n"
    '+cur.execute(f"SELECT * FROM t WHERE id = {i}")\n'
)
DOCS = {
    "docs/security.md": "# Security\n\n## SQL\n\nNever build an SQL query with f-strings; execute with parameters.\n",
    "CONTRIBUTING.md": "# Contributing\n\n## Tests\n\nEvery change needs a pytest test.\n",
}


def tarball(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(f"octo-org-sample-repo-1f0e9d8/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class FakeGitHub:
    """The default branch, its head commit and its tarball. `fail` makes every request a 502."""

    def __init__(self) -> None:
        self.fail = False
        self.paths: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.paths.append(request.url.path)
        if self.fail:
            return httpx.Response(502, json={"message": "Bad Gateway"})
        if request.url.path == f"/repos/{REPO}":
            return httpx.Response(200, json={"default_branch": "main"})
        if request.url.path == f"/repos/{REPO}/commits/main":
            return httpx.Response(200, text=HEAD)
        if request.url.path == f"/repos/{REPO}/tarball/{HEAD}":
            return httpx.Response(200, content=tarball(DOCS))
        return httpx.Response(404, json={"message": "Not Found"})


class FakeDocs:
    """Opens an in-memory index with a keyword embedder; records that it was closed."""

    def __init__(self) -> None:
        self.closed = False

    @asynccontextmanager
    async def open(self) -> AsyncGenerator[DocIndex, None]:
        client = AsyncQdrantClient(":memory:")
        try:
            yield DocIndex(client, KeywordEmbedder())
        finally:
            await client.close()
            self.closed = True


@pytest.fixture
def github() -> FakeGitHub:
    return FakeGitHub()


def server(github: FakeGitHub, tmp_path: Path, docs: FakeDocs | None):
    return create_server(
        lambda: GitHubClient("test-token", transport=httpx.MockTransport(github), max_attempts=1),
        work_base=tmp_path / "base",
        sweep_containers=lambda: 0,
        open_docs=docs.open if docs else None,
    )


async def find(client: Client, diff: str = SQL_DIFF, repo: str = REPO, **extra: int) -> RepoDocs:
    result = await client.call_tool("find_repo_docs", {"repo": repo, "diff": diff, **extra})
    assert not result.is_error, result
    return RepoDocs.model_validate(result.structured_content)


async def test_finds_the_sql_section_for_an_sql_diff(github: FakeGitHub, tmp_path: Path) -> None:
    async with Client(server(github, tmp_path, FakeDocs())) as client:
        found = await find(client)
    # Hybrid search returns its top hits even when they barely match: the SQL section comes first.
    assert found.docs[0].heading_path == "docs/security.md > Security > SQL"
    doc = found.docs[0]
    assert doc.text.startswith("## SQL")
    assert (doc.start_line, doc.end_line) == (3, 5)


async def test_the_index_is_built_once_per_default_branch_head(github: FakeGitHub, tmp_path: Path) -> None:
    async with Client(server(github, tmp_path, FakeDocs())) as client:
        await find(client)
        await find(client)
    assert github.paths.count(f"/repos/{REPO}/tarball/{HEAD}") == 1


async def test_without_a_docs_index_there_are_no_docs(github: FakeGitHub, tmp_path: Path) -> None:
    async with Client(server(github, tmp_path, None)) as client:
        assert (await find(client)).docs == []
    assert github.paths == []


async def test_github_failure_means_no_docs_and_a_log_line(
    github: FakeGitHub, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    github.fail = True
    async with Client(server(github, tmp_path, FakeDocs())) as client:
        with caplog.at_level(logging.ERROR):
            assert (await find(client)).docs == []
    assert "Repo docs unavailable" in caplog.text


async def test_an_unparsable_diff_means_no_docs(github: FakeGitHub, tmp_path: Path) -> None:
    async with Client(server(github, tmp_path, FakeDocs())) as client:
        assert (await find(client, diff="diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,5 +1,5 @@\n+only one line\n")).docs == []


async def test_a_bad_repo_name_is_refused_before_anything_runs(github: FakeGitHub, tmp_path: Path) -> None:
    async with Client(server(github, tmp_path, FakeDocs())) as client:
        result = await client.call_tool("find_repo_docs", {"repo": "../etc", "diff": SQL_DIFF})
    assert result.is_error
    assert github.paths == []


async def test_the_docs_index_is_closed_at_shutdown(github: FakeGitHub, tmp_path: Path) -> None:
    docs = FakeDocs()
    async with Client(server(github, tmp_path, docs)) as client:
        await find(client)
        assert not docs.closed
    assert docs.closed


async def test_the_host_receives_the_docs_as_models(github: FakeGitHub, tmp_path: Path) -> None:
    async with Client(server(github, tmp_path, FakeDocs())) as client:
        docs = await ReviewServer(client).find_repo_docs(REPO, SQL_DIFF)
    assert (docs[0].path, docs[0].heading_path) == ("docs/security.md", "docs/security.md > Security > SQL")


async def test_limit_caps_the_sections_returned(github: FakeGitHub, tmp_path: Path) -> None:
    async with Client(server(github, tmp_path, FakeDocs())) as client:
        assert len((await find(client, limit=1)).docs) == 1
        assert len((await find(client, limit=20)).docs) == len(DOCS)  # every section there is
        for bad in (0, 21):
            result = await client.call_tool("find_repo_docs", {"repo": REPO, "diff": SQL_DIFF, "limit": bad})
            assert result.is_error
