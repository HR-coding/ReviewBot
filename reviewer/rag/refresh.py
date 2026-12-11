"""Keep a repo's doc index in step with its default branch, lazily.

Called at review time: if the default branch's head commit is the one already
indexed, nothing happens (one or two small GitHub requests plus one Qdrant
lookup). Otherwise the branch is downloaded as a tarball, its Markdown files
are chunked and the index is rebuilt before the review goes on.

Errors are not caught here (GitHubAPIError, SandboxError for an unsafe archive,
Qdrant errors): the caller decides whether a review goes ahead without docs.
"""

import asyncio
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

from reviewer.github import GitHubClient
from reviewer.rag.chunker import chunk_markdown
from reviewer.rag.corpus import DEFAULT_DOC_LIMITS, DocLimits, collect_docs
from reviewer.rag.index import DocIndex
from reviewer.sandbox.download_source import fetch_source

logger = logging.getLogger(__name__)


async def ensure_indexed(
    repo: str,
    *,
    gh: GitHubClient,
    index: DocIndex,
    tmp_root: Path | None = None,
    limits: DocLimits = DEFAULT_DOC_LIMITS,
) -> str:
    """Make sure `repo`'s default-branch docs are indexed. Returns the indexed commit sha."""
    head = await gh.get_default_branch_sha(repo)
    async with index.lock(repo):
        if await index.indexed_sha(repo) == head:
            return head
        with TemporaryDirectory(prefix="docs-", dir=tmp_root) as tmp:
            src = Path(tmp)
            await fetch_source(repo, head, src, gh=gh)
            docs = await asyncio.to_thread(collect_docs, src, limits=limits)
        chunks = [chunk for doc in docs for chunk in chunk_markdown(doc.path, doc.text)]
        if len(chunks) > limits.max_chunks:
            logger.warning("%s has %d doc chunks; indexing the first %d", repo, len(chunks), limits.max_chunks)
            chunks = chunks[: limits.max_chunks]
        await index.index_repo(repo, head, chunks)
    return head
