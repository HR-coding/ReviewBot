"""MCP server exposing the reviewer's GitHub, sandbox and repo-docs operations as tools.

A long-lived process: start it once, and every review connects to it, so the
embedding model and the prepared workspaces stay warm between reviews.

    uv run python -m reviewer.mcp_server.server

It listens on settings.mcp_url (http://127.0.0.1:8100/mcp) over Streamable
HTTP. It holds the GitHub token and can post comments, so:
- it binds to 127.0.0.1 only;
- every request needs `Authorization: Bearer <MCP_SERVER_TOKEN>` (from .env);
- Host and Origin headers are checked (the SDK's DNS-rebinding protection), so a
  web page in a local browser can't reach it either.

To use the MCP Inspector: `npx @modelcontextprotocol/inspector`, transport
"Streamable HTTP", the URL above, and the Authorization header.

The pieces:
- `context.py`: `AppContext` (shared by every call) and the startup/shutdown lifespan.
- `arguments.py`: validated argument types (`Repo`, `Sha`, `RepoPath`, ...).
- `github_tools.py`: `get_pr_diff`, `get_file_content`, `post_review_comment`, and the
  host's `post_review`, `reply_to_review_comment`, `get_compare_diff`.
- `sandbox_tools.py`: `run_check`.
- `docs_tools.py`: `find_repo_docs`.
- `workspaces.py`: `WorkspaceCache`, prepared source + dependencies per commit.
"""

import hmac
import logging
from collections.abc import Callable
from functools import partial
from pathlib import Path

import uvicorn
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from mcp.server import MCPServer
from reviewer.config import settings
from reviewer.github import GitHubClient
from reviewer.mcp_server.context import AppContext, OpenDocsFn, make_lifespan
from reviewer.mcp_server.docs_tools import open_docs_index, register_docs_tools
from reviewer.mcp_server.github_tools import register_github_tools, register_review_tools
from reviewer.mcp_server.sandbox_tools import RunTestFn, register_sandbox_tools, run_test_in_container
from reviewer.mcp_server.workspaces import PrepareFn
from reviewer.sandbox.docker_helpers import remove_stale_containers
from reviewer.sandbox.run_check import prepare_workspace
from reviewer.sandbox.work_dir import default_base

logger = logging.getLogger(__name__)


def _default_github() -> GitHubClient:
    return GitHubClient(settings.github_token.get_secret_value())


def _default_prepare(gh: GitHubClient) -> PrepareFn:
    return partial(prepare_workspace, gh=gh)


def create_server(
    make_github: Callable[[], GitHubClient] = _default_github,
    *,
    work_base: Path | None = None,
    sweep_containers: Callable[[], int] = remove_stale_containers,
    make_prepare: Callable[[GitHubClient], PrepareFn] = _default_prepare,
    run_test: RunTestFn = run_test_in_container,
    open_docs: OpenDocsFn | None = None,
) -> MCPServer[AppContext]:
    """Build the server.

    Tests inject a fake GitHub client (`make_github`), a temporary `work_base`
    instead of <tmp>/pr-reviewer-<uid>, a `sweep_containers` that leaves Docker
    alone, and fakes for preparing a workspace, running a test and the docs
    index. Without `open_docs`, find_repo_docs answers with no docs.
    """
    lifespan = make_lifespan(make_github, work_base or default_base(), sweep_containers, make_prepare, open_docs)
    mcp = MCPServer("pr-reviewer", lifespan=lifespan)
    register_github_tools(mcp)
    register_review_tools(mcp)
    register_sandbox_tools(mcp, run_test)
    register_docs_tools(mcp)
    return mcp


class BearerTokenMiddleware:
    """Refuse every HTTP request that doesn't carry `Authorization: Bearer <token>`.

    Plain ASGI, so it also covers the streamed responses. Non-HTTP scopes (the
    lifespan) pass through. compare_digest: the check takes the same time
    however much of the token a caller guessed right.
    """

    def __init__(self, app: ASGIApp, token: str) -> None:
        if len(token) < 32:
            raise ValueError("the MCP server token must be at least 32 characters")
        self._app = app
        self._expected = f"Bearer {token}".encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            supplied = b""
            for name, value in scope["headers"]:
                if name == b"authorization":
                    supplied = value
            if not hmac.compare_digest(supplied, self._expected):
                response = JSONResponse({"error": "unauthorized"}, status_code=401, headers={"WWW-Authenticate": "Bearer"})
                await response(scope, receive, send)
                return
        await self._app(scope, receive, send)


def build_app(mcp: MCPServer[AppContext], *, token: str, host: str) -> ASGIApp:
    """The server as an ASGI app: Streamable HTTP at /mcp behind the bearer check.

    For 127.0.0.1 the SDK turns on its Host/Origin checks by itself.
    """
    return BearerTokenMiddleware(mcp.streamable_http_app(host=host), token)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    mcp = create_server(open_docs=open_docs_index)
    app = build_app(mcp, token=settings.mcp_server_token.get_secret_value(), host=settings.mcp_host)
    logger.info("MCP server listening on %s", settings.mcp_url)
    uvicorn.run(app, host=settings.mcp_host, port=settings.mcp_port, log_level="info")


if __name__ == "__main__":
    main()
