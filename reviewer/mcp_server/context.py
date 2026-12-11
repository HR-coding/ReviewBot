"""What the server holds for its whole life (`AppContext`), and the lifespan that builds and cleans it up."""

import asyncio
from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from mcp.server import MCPServer
from reviewer.github import GitHubClient
from reviewer.mcp_server.workspaces import PrepareFn, WorkspaceCache
from reviewer.rag.index import DocIndex
from reviewer.sandbox.work_dir import WorkDir, remove_abandoned_work_dirs

# Test containers running at once. Each may use 1 CPU and 512 MB (see Limits).
MAX_TEST_CONTAINERS = 2

# Opens the repo-docs index for the server's life (loads the embedding model).
OpenDocsFn = Callable[[], AbstractAsyncContextManager[DocIndex]]


@dataclass
class AppContext:
    """Objects that live as long as the server and are shared by every tool call."""

    gh: GitHubClient
    work_dir: Path  # this server's own directory; sandbox files go inside it
    container_slots: asyncio.Semaphore  # take one before starting a test container
    workspaces: WorkspaceCache  # prepared source + dependencies per (repo, sha)
    docs: DocIndex | None = None  # None: the server runs without repo docs


def make_lifespan(
    make_github: Callable[[], GitHubClient],
    base: Path,
    sweep_containers: Callable[[], int],
    make_prepare: Callable[[GitHubClient], PrepareFn],
    open_docs: OpenDocsFn | None = None,
) -> Callable[[MCPServer[AppContext]], AbstractAsyncContextManager[AppContext]]:
    """The server's lifespan: clean up after dead servers, create our own state, remove it at shutdown."""

    @asynccontextmanager
    async def lifespan(_server: MCPServer[AppContext]) -> AsyncGenerator[AppContext, None]:
        # Runs once, before the first request. The cleanup calls block (filesystem,
        # Docker), so they run in a thread. Docker being down is not fatal here:
        # the GitHub tools still work, and run_check reports "sandbox unavailable".
        await asyncio.to_thread(remove_abandoned_work_dirs, base)
        await asyncio.to_thread(sweep_containers)
        work_dir = await asyncio.to_thread(WorkDir.create, base)
        try:
            async with make_github() as gh, _maybe(open_docs) as docs:
                workspaces = WorkspaceCache(work_dir.path / "workspaces", make_prepare(gh))
                try:
                    yield AppContext(
                        gh=gh,
                        work_dir=work_dir.path,
                        container_slots=asyncio.Semaphore(MAX_TEST_CONTAINERS),
                        workspaces=workspaces,
                        docs=docs,
                    )
                finally:
                    await workspaces.close()
        finally:
            # Shutdown, also after an error. A crash or kill -9 skips this; the
            # next server's startup sweep removes what was left.
            await asyncio.to_thread(work_dir.close)

    return lifespan


@asynccontextmanager
async def _maybe(open_docs: OpenDocsFn | None) -> AsyncGenerator[DocIndex | None, None]:
    if open_docs is None:
        yield None
        return
    async with open_docs() as docs:
        yield docs
