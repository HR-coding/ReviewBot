"""MCP server exposing the reviewer's GitHub and sandbox operations as tools.

Run it in the MCP Inspector:

    uv run mcp dev reviewer/mcp_server/server.py

Over stdio, stdout carries the protocol itself: never print() here. Logging goes
to stderr, which the client shows but does not parse.

The pieces:
- `context.py`: `AppContext` (shared by every call) and the startup/shutdown lifespan.
- `arguments.py`: validated argument types (`Repo`, `Sha`, `RepoPath`, ...).
- `github_tools.py`: `get_pr_diff`, `get_file_content`.
"""

import logging
from collections.abc import Callable
from pathlib import Path

from mcp.server import MCPServer
from reviewer.config import settings
from reviewer.github import GitHubClient
from reviewer.mcp_server.context import AppContext, make_lifespan
from reviewer.mcp_server.github_tools import register_github_tools
from reviewer.sandbox.docker_helpers import remove_stale_containers
from reviewer.sandbox.work_dir import default_base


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
    lifespan = make_lifespan(make_github, work_base or default_base(), sweep_containers)
    mcp = MCPServer("pr-reviewer", lifespan=lifespan)
    register_github_tools(mcp)
    return mcp


mcp = create_server()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)  # basicConfig writes to stderr
    mcp.run()  # stdio
