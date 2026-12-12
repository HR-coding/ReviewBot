"""The find_repo_docs tool: the repo's own docs that matter for a pull request.

For the host only (it is not in the model's allowlist). The host sends the diff
it already has (the reviewed files only); the server makes sure the index matches
the repo's default branch, then retrieves.

Repo docs are an extra, never a reason to fail a review: anything that goes
wrong here (GitHub, an unsafe tarball, Qdrant down, a diff that won't parse) is
logged and answered with no docs.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.types import ToolAnnotations
from pydantic import Field
from qdrant_client import AsyncQdrantClient

from reviewer.config import settings
from reviewer.diff.parser import parse_diff
from reviewer.mcp_server.arguments import Repo
from reviewer.mcp_server.context import AppContext
from reviewer.rag.embedder import BgeEmbedder
from reviewer.rag.index import DocIndex
from reviewer.rag.models import RepoDoc, RepoDocs
from reviewer.rag.refresh import ensure_indexed
from reviewer.rag.retrieve import DEFAULT_RETRIEVAL_SETTINGS, MAX_RESULTS, find_docs, with_limit

logger = logging.getLogger(__name__)

# The host refuses to review diffs over 100,000 characters; leave some room.
MAX_DOCS_DIFF_CHARS = 200_000
DiffText = Annotated[str, Field(max_length=MAX_DOCS_DIFF_CHARS, description="Unified diff of the reviewed files")]

# Writes to the index (not read-only), changes nothing on GitHub, same answer when repeated.
UPDATES_INDEX = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=True)


@asynccontextmanager
async def open_docs_index() -> AsyncGenerator[DocIndex, None]:
    """The production index: Qdrant at settings.qdrant_url and bge-small, loaded now.

    A model that can't load stops the server at startup. Qdrant isn't contacted
    here: if it is down, reviews go on without docs until it is back.
    """
    embedder = BgeEmbedder()
    await asyncio.to_thread(embedder.load)  # ~4 s (torch + model), off the event loop
    client = AsyncQdrantClient(url=settings.qdrant_url)
    try:
        yield DocIndex(client, embedder)
    finally:
        await client.close()


MAX_DOC_LIMIT = 20
DocLimit = Annotated[int, Field(ge=1, le=MAX_DOC_LIMIT, description="How many sections to return at most")]


def register_docs_tools(mcp: MCPServer[AppContext]) -> None:
    @mcp.tool(annotations=UPDATES_INDEX)
    async def find_repo_docs(repo: Repo, diff: DiffText, ctx: Context[AppContext], limit: DocLimit = MAX_RESULTS) -> RepoDocs:
        """Sections of the repo's Markdown docs (default branch) relevant to this diff, best first.

        `limit` above the default asks for candidates for the host to choose from;
        the character budget grows with it.
        """
        app = ctx.request_context.lifespan_context
        if app.docs is None:
            return RepoDocs()
        try:
            files = parse_diff(diff)
            await app.docs.ensure_collection()
            await ensure_indexed(repo, gh=app.gh, index=app.docs, tmp_root=app.work_dir)
            hits = await find_docs(app.docs, repo, files, limits=with_limit(DEFAULT_RETRIEVAL_SETTINGS, limit))
        except Exception:
            logger.exception("Repo docs unavailable for %s; reviewing without them", repo)
            return RepoDocs()
        logger.info("Found %d repo doc sections for %s", len(hits), repo)
        return RepoDocs(
            docs=[
                RepoDoc(
                    path=h.path,
                    heading_path=h.heading_path,
                    start_line=h.start_line,
                    end_line=h.end_line,
                    text=h.text,
                    score=h.score,
                )
                for h in hits
            ]
        )
