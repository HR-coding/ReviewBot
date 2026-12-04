"""Tools that read from GitHub.

Everything they return was written by the PR author: untrusted, like the diff.
A failure the model can act on is a ToolError, so the model sees the message
and can try again.
"""

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from reviewer.github import GitHubAPIError
from reviewer.mcp_server.arguments import PRNumber, Repo
from reviewer.mcp_server.context import AppContext


def register_github_tools(mcp: MCPServer[AppContext]) -> None:
    # A plain string has no fields to structure; with structured output on, the
    # text would be sent twice (as text and as {"result": ...}).

    @mcp.tool(structured_output=False)
    async def get_pr_diff(repo: Repo, pr_number: PRNumber, ctx: Context[AppContext]) -> str:
        """Return the unified diff of a pull request, as GitHub produces it."""
        gh = ctx.request_context.lifespan_context.gh
        try:
            return await gh.get_pr_diff(repo, pr_number)
        except GitHubAPIError as err:
            # The model (or host) chose these arguments, so tell it what failed.
            raise ToolError(f"could not fetch the diff of {repo}#{pr_number}: {err}") from err
