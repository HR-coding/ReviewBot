"""Tests for re-indexing a repo's docs lazily, when its default branch moves."""

import asyncio
import io
import logging
import tarfile
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import cast

import pytest
from qdrant_client import AsyncQdrantClient

from reviewer.github import GitHubAPIError, GitHubClient
from reviewer.rag.corpus import DocLimits
from reviewer.rag.index import DocIndex
from reviewer.rag.refresh import ensure_indexed
from tests.rag_helpers import FakeEmbedder

pytestmark = [pytest.mark.anyio, pytest.mark.filterwarnings("ignore:Payload indexes have no effect")]

REPO = "octo-org/sample-repo"
SHA_1 = "1f0e9d8c7b6a5f4e3d2c1b0a9f8e7d6c5b4a3f2e"
SHA_2 = "2a1b0c9d8e7f6a5b4c3d2e1f0a9b8c7d6e5f4a3b"


def tarball(files: dict[str, str]) -> bytes:
    """A GitHub-shaped tarball: every file under one top-level directory."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(f"octo-org-sample-repo-1f0e9d8/{name}")
            info.size = len(data)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class FakeGitHub:
    """The two calls ensure_indexed makes: the default branch head, and its tarball."""

    def __init__(self, head: str, files: dict[str, str]) -> None:
        self.head = head
        self.files = files
        self.downloads: list[str] = []
        self.gate: asyncio.Event | None = None  # when set, downloads wait for it

    async def get_default_branch_sha(self, repo: str) -> str:
        return self.head

    async def download_tarball(self, repo: str, sha: str, *, max_bytes: int) -> bytes:
        self.downloads.append(sha)
        if self.gate is not None:
            await self.gate.wait()
        return tarball(self.files)


DOCS = {
    "README.md": "# Sample\n\nIntro.\n\n## Install\n\nRun it.\n",
    "docs/security.md": "# Security\n\n## SQL\n\nUse query parameters.\n",
    "node_modules/pkg/README.md": "# Vendored\n\nIgnore me.\n",
    "main.py": "print('not a doc')\n",
}


@pytest.fixture
async def index() -> AsyncGenerator[DocIndex, None]:
    client = AsyncQdrantClient(":memory:")
    doc_index = DocIndex(client, FakeEmbedder())
    await doc_index.ensure_collection()
    yield doc_index
    await client.close()


async def indexed_paths(index: DocIndex) -> list[str]:
    points, _ = await index._client.scroll(index.collection, limit=1000, with_payload=True)  # pyright: ignore[reportPrivateUsage]
    return sorted(p.payload["heading_path"] for p in points if p.payload and p.payload["kind"] == "chunk")


async def run(gh: FakeGitHub, index: DocIndex, tmp_path: Path, **limits: int) -> str:
    return await ensure_indexed(REPO, gh=cast(GitHubClient, gh), index=index, tmp_root=tmp_path, limits=DocLimits(**limits))


async def test_first_call_indexes_the_default_branch_docs(index: DocIndex, tmp_path: Path) -> None:
    gh = FakeGitHub(SHA_1, DOCS)
    assert await run(gh, index, tmp_path) == SHA_1
    assert gh.downloads == [SHA_1]
    assert await index.indexed_sha(REPO) == SHA_1
    assert await indexed_paths(index) == [
        "README.md > Sample",
        "README.md > Sample > Install",
        "docs/security.md > Security > SQL",
    ]


async def test_same_head_is_not_downloaded_again(index: DocIndex, tmp_path: Path) -> None:
    gh = FakeGitHub(SHA_1, DOCS)
    await run(gh, index, tmp_path)
    await run(gh, index, tmp_path)
    assert gh.downloads == [SHA_1]


async def test_a_new_head_rebuilds_the_index(index: DocIndex, tmp_path: Path) -> None:
    gh = FakeGitHub(SHA_1, DOCS)
    await run(gh, index, tmp_path)

    gh.head, gh.files = SHA_2, {"CONTRIBUTING.md": "# Contributing\n\nOpen a PR.\n"}
    assert await run(gh, index, tmp_path) == SHA_2
    assert gh.downloads == [SHA_1, SHA_2]
    assert await indexed_paths(index) == ["CONTRIBUTING.md > Contributing"]


async def test_the_temporary_checkout_is_deleted(index: DocIndex, tmp_path: Path) -> None:
    await run(FakeGitHub(SHA_1, DOCS), index, tmp_path)
    assert list(tmp_path.iterdir()) == []


async def test_chunk_limit_keeps_the_first_chunks(index: DocIndex, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        await run(FakeGitHub(SHA_1, DOCS), index, tmp_path, max_chunks=2)
    assert await indexed_paths(index) == ["README.md > Sample", "README.md > Sample > Install"]
    assert "3 doc chunks" in caplog.text


async def test_concurrent_calls_build_the_index_once(index: DocIndex, tmp_path: Path) -> None:
    gh = FakeGitHub(SHA_1, DOCS)
    gh.gate = asyncio.Event()
    first = asyncio.create_task(run(gh, index, tmp_path))
    second = asyncio.create_task(run(gh, index, tmp_path))
    while not gh.downloads:  # the first call is now inside the lock, waiting on the download
        await asyncio.sleep(0)
    gh.gate.set()
    assert await asyncio.gather(first, second) == [SHA_1, SHA_1]
    assert gh.downloads == [SHA_1]


async def test_github_errors_propagate_and_leave_the_index_alone(index: DocIndex, tmp_path: Path) -> None:
    gh = FakeGitHub(SHA_1, DOCS)
    await run(gh, index, tmp_path)

    async def fail(repo: str, sha: str, *, max_bytes: int) -> bytes:
        raise GitHubAPIError("boom", 502)

    gh.head = SHA_2
    gh.download_tarball = fail  # type: ignore[method-assign]
    with pytest.raises(GitHubAPIError):
        await run(gh, index, tmp_path)
    assert await index.indexed_sha(REPO) == SHA_1
    assert list(tmp_path.iterdir()) == []
