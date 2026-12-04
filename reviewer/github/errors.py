"""Errors raised by the GitHub client.

Every failure is a `GitHubAPIError`; the subclasses let a caller react to the
cases it can explain (a missing file, a directory, a file over the cap).
"""

import httpx


class GitHubAPIError(Exception):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        self.status_code = status_code
        self.message = message
        prefix = f"GitHub API Error ({self.status_code})" if self.status_code else "GitHub API Network Error"
        super().__init__(f"{prefix} : {message}")


class ResponseTooLargeError(GitHubAPIError):
    """A download went over its byte cap and was abandoned (nothing is returned)."""


class FileTooLargeError(ResponseTooLargeError):
    """A repository file is bigger than the caller's cap (its content is not decoded)."""


class FileNotFoundInRepoError(GitHubAPIError):
    """No such path at that commit (or the token can't see the repository)."""


class NotAFileError(GitHubAPIError):
    """The path is a directory, a submodule, or a symlink pointing outside the repository."""


def api_error(response: httpx.Response | None, error: httpx.RequestError | None) -> GitHubAPIError:
    """The GitHubAPIError for a failed attempt (chain it with `raise ... from error`)."""
    if error is not None:
        return GitHubAPIError(f"Request Error: {error}")
    assert response is not None
    return GitHubAPIError(message=response.text[:500], status_code=response.status_code)
