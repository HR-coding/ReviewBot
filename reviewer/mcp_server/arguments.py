"""Types for tool arguments.

Tool arguments are untrusted: the model chose them after reading the PR. Each
type is validated before the tool body runs, and its description is shown to
the model in the tool's schema.
"""

from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field

from reviewer.github import is_valid_repo, is_valid_repo_path, is_valid_sha
from reviewer.sandbox.run_repro_test import MAX_TEST_CODE_BYTES


def _check_repo(repo: str) -> str:
    if not is_valid_repo(repo):
        raise ValueError("must be a GitHub repository as owner/name")
    return repo


def _check_sha(sha: str) -> str:
    if not is_valid_sha(sha):
        raise ValueError("must be a full 40-character lowercase commit sha")
    return sha


def _check_path(path: str) -> str:
    if not is_valid_repo_path(path):
        raise ValueError('must be a relative path inside the repository, like "src/app.py" (no "..", no leading "/")')
    return path


Repo = Annotated[str, Field(description="GitHub repository, owner/name"), AfterValidator(_check_repo)]
PRNumber = Annotated[int, Field(gt=0)]
Sha = Annotated[str, Field(description="Full 40-character commit sha"), AfterValidator(_check_sha)]
RepoPath = Annotated[
    str, Field(description="File path relative to the repository root, e.g. src/app.py"), AfterValidator(_check_path)
]
StartLine = Annotated[int | None, Field(ge=1, description="First line to return (1-based). Omit for line 1.")]
EndLine = Annotated[int | None, Field(ge=1, description="Last line to return (inclusive). Omit for the last line.")]

# GitHub refuses comment bodies over 65,536 characters; the hidden marker the
# client adds needs a little room.
MAX_COMMENT_CHARS = 65_000
MAX_REVIEW_COMMENTS = 50  # inline comments in one review (the host sends at most 10)
CommentBody = Annotated[str, Field(min_length=1, max_length=MAX_COMMENT_CHARS, description="Markdown body of the review")]

# Length in characters here; the byte cap and the compile check run in the tool.
TestCode = Annotated[
    str,
    Field(min_length=1, max_length=MAX_TEST_CODE_BYTES, description="The complete pytest file (test_repro.py)"),
]


class InlineComment(BaseModel):
    """One inline review comment: on `line` of the new version of `path` (side RIGHT)."""

    path: RepoPath
    line: Annotated[int, Field(ge=1)]
    body: CommentBody


InlineComments = Annotated[list[InlineComment], Field(max_length=MAX_REVIEW_COMMENTS)]
CommentId = Annotated[int, Field(ge=1, description="Id of a review comment on the pull request")]
