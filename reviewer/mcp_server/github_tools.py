"""Tools that talk to GitHub: read the PR's diff and files, and post the review.

Everything the read tools return was written by the PR author: untrusted, like
the diff. A failure the model can act on (wrong path, bad range, file too
large) is a ToolError, so the model sees the message and can try again.

post_review_comment, post_review and reply_to_review_comment write to GitHub;
get_compare_diff serves the host's incremental reviews. They are on the server
for the host's own use and never offered to the model: the host's allowlist
decides that, because a prompt injection in the diff could otherwise make the
model post "LGTM" or anything else in the bot's name.
"""

from pydantic import BaseModel

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from reviewer.github import FileNotFoundInRepoError, FileTooLargeError, GitHubAPIError, NotAFileError
from reviewer.github.client import ReviewCommentDraft
from reviewer.mcp_server.arguments import (
    CommentBody,
    CommentId,
    EndLine,
    InlineComments,
    PRNumber,
    Repo,
    RepoPath,
    Sha,
    StartLine,
)
from reviewer.mcp_server.context import AppContext

# Largest file get_file_content returns (about 5,000 lines of code). Bigger files
# cost the model too much context; GitHub's JSON form also stops at 1 MB.
MAX_FILE_BYTES = 200_000

# Hints for clients, not enforcement: the read tools change nothing, and posting
# replaces the bot's earlier review on the PR (destructive) but gives the same
# result when repeated (idempotent).
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=True)
POSTS_TO_GITHUB = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=True
)
# A review is added, never replaced, and repeating it returns the same review.
POSTS_REVIEW = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=True)
# A reply is added each time it is called.
POSTS_TO_GITHUB_ONCE = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=True
)


class PostedComment(BaseModel):
    """Where the review comment is on GitHub."""

    url: str


class PostedReviewResult(BaseModel):
    """The posted review, and each inline comment's id in the order sent (None if unknown)."""

    url: str
    comment_ids: list[int | None]


class CompareDiff(BaseModel):
    """GitHub's comparison status ("ahead", "identical", "behind", "diverged"), whether a commit
    after base is a merge, and the diff."""

    status: str
    includes_merge: bool
    diff: str


def register_github_tools(mcp: MCPServer[AppContext]) -> None:
    # A plain string has no fields to structure; with structured output on, the
    # text would be sent twice (as text and as {"result": ...}).

    @mcp.tool(structured_output=False, annotations=READ_ONLY)
    async def get_pr_diff(repo: Repo, pr_number: PRNumber, ctx: Context[AppContext]) -> str:
        """Return the unified diff of a pull request, as GitHub produces it."""
        gh = ctx.request_context.lifespan_context.gh
        try:
            return await gh.get_pr_diff(repo, pr_number)
        except GitHubAPIError as err:
            # The model (or host) chose these arguments, so tell it what failed.
            raise ToolError(f"could not fetch the diff of {repo}#{pr_number}: {err}") from err

    @mcp.tool(structured_output=False, annotations=READ_ONLY)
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

    @mcp.tool(annotations=POSTS_TO_GITHUB)
    async def post_review_comment(
        repo: Repo, pr_number: PRNumber, body: CommentBody, ctx: Context[AppContext]
    ) -> PostedComment:
        """Post the review as the bot's comment on the pull request, replacing its previous review.

        Host only: never offered to the model.
        """
        gh = ctx.request_context.lifespan_context.gh
        try:
            url = await gh.upsert_comment(repo, pr_number, body)
        except GitHubAPIError as err:
            raise ToolError(f"could not post the review on {repo}#{pr_number}: {err}") from err
        return PostedComment(url=url)


def register_review_tools(mcp: MCPServer[AppContext]) -> None:
    @mcp.tool(annotations=POSTS_REVIEW)
    async def post_review(
        repo: Repo,
        pr_number: PRNumber,
        head_sha: Sha,
        body: CommentBody,
        comments: InlineComments,
        ctx: Context[AppContext],
    ) -> PostedReviewResult:
        """Post a review (comment only, never approve) with inline comments on head_sha.

        Repeating it for the same commit returns the review already posted. Host only.
        """
        gh = ctx.request_context.lifespan_context.gh
        drafts = [ReviewCommentDraft(path=c.path, line=c.line, body=c.body) for c in comments]
        try:
            posted = await gh.create_review(repo, pr_number, commit_id=head_sha, body=body, comments=drafts)
        except GitHubAPIError as err:
            raise ToolError(f"could not post the review on {repo}#{pr_number}: {err}") from err
        return PostedReviewResult(url=posted.html_url, comment_ids=posted.comment_ids)

    @mcp.tool(annotations=POSTS_TO_GITHUB_ONCE)
    async def reply_to_review_comment(
        repo: Repo, pr_number: PRNumber, comment_id: CommentId, body: CommentBody, ctx: Context[AppContext]
    ) -> PostedComment:
        """Reply in the thread of one of the PR's review comments. Host only."""
        gh = ctx.request_context.lifespan_context.gh
        try:
            url = await gh.reply_to_review_comment(repo, pr_number, comment_id, body)
        except GitHubAPIError as err:
            raise ToolError(f"could not reply to comment {comment_id} on {repo}#{pr_number}: {err}") from err
        return PostedComment(url=url)

    @mcp.tool(annotations=READ_ONLY)
    async def get_compare_diff(repo: Repo, base_sha: Sha, head_sha: Sha, ctx: Context[AppContext]) -> CompareDiff:
        """The diff of the commits after base_sha up to head_sha, and how the two relate. Host only."""
        gh = ctx.request_context.lifespan_context.gh
        try:
            comparison = await gh.compare(repo, base_sha, head_sha)
        except GitHubAPIError as err:
            raise ToolError(f"could not compare {base_sha[:7]}...{head_sha[:7]} in {repo}: {err}") from err
        return CompareDiff(status=comparison.status, includes_merge=comparison.includes_merge, diff=comparison.diff)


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
