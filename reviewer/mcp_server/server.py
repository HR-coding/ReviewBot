"""MCP server exposing the reviewer's GitHub and sandbox operations as tools.

Run it in the MCP Inspector:

    uv run mcp dev reviewer/mcp_server/server.py

Over stdio, stdout carries the protocol itself: never print() here. Logging goes
to stderr, which the client shows but does not parse.

Tool arguments are untrusted: the model chose them after reading the PR. Every
argument is validated by its type annotation before the tool body runs.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, Field

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from reviewer.config import settings
from reviewer.ingest.github_client import GitHubAPIError, GitHubClient, is_valid_repo
from reviewer.sandbox.docker_helpers import remove_stale_containers
from reviewer.sandbox.work_dir import WorkDir, default_base, remove_abandoned_work_dirs

logger = logging.getLogger(__name__)

# Test containers running at once. Each may use 1 CPU and 512 MB (see Limits).
MAX_TEST_CONTAINERS = 2


def _check_repo(repo: str) -> str:
    if not is_valid_repo(repo):
        raise ValueError("must be a GitHub repository as owner/name")
    return repo


# The description is shown to the model in the tool's schema; the validator enforces it.
Repo = Annotated[str, Field(description="GitHub repository, owner/name"), AfterValidator(_check_repo)]
PRNumber = Annotated[int, Field(gt=0)]


@dataclass
class AppContext:
    """Objects that live as long as the server and are shared by every tool call."""

    gh: GitHubClient
    work_dir: Path  # this server's own directory; sandbox files go inside it
    container_slots: asyncio.Semaphore  # take one before starting a test container


def _default_github() -> GitHubClient:
    return GitHubClient(settings.github_token.get_secret_value())


def create_server(
    make_github: Callable[[], GitHubClient] = _default_github,
    *,
    work_base: Path | None = None,
    sweep_containers: Callable[[], int] = remove_stale_containers,
) -> MCPServer[AppContext]:
    """Build the server.

    Tests inject a fake GitHub client (`make_github`), a temporary `work_base`
    instead of <tmp>/pr-reviewer-<uid>, and a `sweep_containers` that leaves Docker alone.
    """
    base = work_base or default_base()

    @asynccontextmanager
    async def lifespan(_server: MCPServer[AppContext]) -> AsyncGenerator[AppContext, None]:
        # Runs once, before the first request. The cleanup calls block (filesystem,
        # Docker), so they run in a thread. Docker being down is not fatal here:
        # the GitHub tools still work, and run_check reports "sandbox unavailable".
        await asyncio.to_thread(remove_abandoned_work_dirs, base)
        await asyncio.to_thread(sweep_containers)
        work_dir = await asyncio.to_thread(WorkDir.create, base)
        try:
            async with make_github() as gh:
                yield AppContext(gh=gh, work_dir=work_dir.path, container_slots=asyncio.Semaphore(MAX_TEST_CONTAINERS))
        finally:
            # Shutdown, also after an error. A crash or kill -9 skips this; the
            # next server's startup sweep removes what was left.
            await asyncio.to_thread(work_dir.close)

    mcp = MCPServer("pr-reviewer", lifespan=lifespan)

    # A plain string has no fields to structure; with structured output on, the
    # diff would be sent twice (as text and as {"result": ...}).
    @mcp.tool(structured_output=False)
    async def get_pr_diff(repo: Repo, pr_number: PRNumber, ctx: Context[AppContext]) -> str:
        """Return the unified diff of a pull request, as GitHub produces it."""
        gh = ctx.request_context.lifespan_context.gh
        try:
            return await gh.get_pr_diff(repo, pr_number)
        except GitHubAPIError as err:
            # The model (or host) chose these arguments, so tell it what failed.
            raise ToolError(f"could not fetch the diff of {repo}#{pr_number}: {err}") from err

    return mcp


mcp = create_server()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)  # basicConfig writes to stderr
    mcp.run()  # stdio
