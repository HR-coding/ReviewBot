"""Tools that read from GitHub: the PR's diff and its files at the head commit.

Everything they return was written by the PR author: untrusted, like the diff.
A failure the model can act on (wrong path, bad range, file too large) is a
ToolError, so the model sees the message and can try again.
"""

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from reviewer.github import FileNotFoundInRepoError, FileTooLargeError, GitHubAPIError, NotAFileError
from reviewer.mcp_server.arguments import EndLine, PRNumber, Repo, RepoPath, Sha, StartLine
from reviewer.mcp_server.context import AppContext

# Largest file get_file_content returns (about 5,000 lines of code). Bigger files
# cost the model too much context; GitHub's JSON form also stops at 1 MB.
MAX_FILE_BYTES = 200_000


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

    @mcp.tool(structured_output=False)
    async def get_file_content(
        repo: Repo,
        head_sha: Sha,
        path: RepoPath,
        ctx: Context[AppContext],
        start_line: StartLine = None,
        end_line: EndLine = None,
    ) -> str:
        """Return the text of a file in the repository at the given commit.

        Use it to see code the diff doesn't show: whole functions, imports,
        helpers, and existing tests. Give start_line/end_line to read part of a file.
        Binary files and files over 200 KB are refused.
        """
        if start_line is not None and end_line is not None and start_line > end_line:
            raise ToolError(f"start_line {start_line} is after end_line {end_line}")

        gh = ctx.request_context.lifespan_context.gh
        try:
            data = await gh.get_file(repo, head_sha, path, max_bytes=MAX_FILE_BYTES)
        except (FileNotFoundInRepoError, NotAFileError, FileTooLargeError) as err:
            raise ToolError(err.message) from err
        except GitHubAPIError as err:
            raise ToolError(f"could not fetch {path} from {repo}@{head_sha[:7]}: {err}") from err

        return select_lines(decode_text(data, path), start_line, end_line)


def decode_text(data: bytes, path: str) -> str:
    """`data` as UTF-8 text; a ToolError if it's binary (invalid UTF-8, or NUL bytes)."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ToolError(f"{path} is a binary file, not UTF-8 text") from None
    if "\x00" in text:
        raise ToolError(f"{path} is a binary file (it contains NUL bytes)")
    return text


def select_lines(text: str, start: int | None, end: int | None) -> str:
    """Lines start..end (1-based, inclusive) of `text`, line endings kept.

    Split on "\\n" only: splitlines() also breaks on \\f, \\v, \\x1c and U+2028,
    which would make our line numbers disagree with GitHub's and the diff's.
    """
    if start is None and end is None:
        return text
    pieces = text.split("\n")
    lines = [piece + "\n" for piece in pieces[:-1]]
    if pieces[-1]:  # the last line has no final newline
        lines.append(pieces[-1])
    first = start or 1
    if first > len(lines):
        raise ToolError(f"start_line {first} is past the end of the file ({len(lines)} lines)")
    return "".join(lines[first - 1 : end])  # an end past the last line is clamped by the slice
